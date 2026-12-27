# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""An index of a VLM meta dataset's samples: where each one is, and how many tokens it has.

Packing needs every sample's token count before the first step. Counting at startup reads,
parses and tokenizes the whole dataset at every start of a job, and keeps it in memory. The
index is built once instead, on CPUs. Each rank then loads only its own part of the index and
reads records from disk as training uses them. The index does not depend on the number of ranks.

Build it with the recipe that will use it, whose dataset section names it::

    dataset:
      _target_: nemo_automodel.components.datasets.vlm.datasets.make_meta_dataset
      path_or_dataset: /data/meta.json
      shard_data: true
      index_dir: /data/index

    python -m nemo_automodel.recipes.vlm.sample_index recipe.yaml

To spread a large dataset over nodes, run ``--part I --parts N`` once for each part and then
``--merge``. A finished part is kept, so a part that failed can be run again on its own.

An index directory holds ``index.json`` (the sources, a checksum of each data file, and what the
counts depend on) and three arrays with one entry per sample, in the order a sharded load keeps
them: sources by name, lines in file order, and the copies that ``sample_ratio`` makes of a line
next to each other.
"""

import dataclasses
import gc
import hashlib
import json
import logging
import multiprocessing
import os
import tempfile
import time
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import IO

import numpy as np

from nemo_automodel.components.datasets.vlm.conversation import ConversationSample
from nemo_automodel.components.datasets.vlm.datasets import (
    MetaSource,
    _iter_jsonl_byte_range,
    _line_copies,
)
from nemo_automodel.components.datasets.vlm.neat_packing_vlm import LengthEstimator, SavedTokenCounts

logger = logging.getLogger(__name__)

_VERSION = 2
# The arrays of an index, one entry per sample.
_ARRAYS = {"offsets": np.int64, "total_tokens": np.int32, "media_tokens": np.int32}
# Files are indexed in pieces of about this size, small enough to keep all processes busy to the end.
_PIECE_BYTES = 64 << 20
# Open data files kept per process, and the bytes first read for a record.
_MAX_OPEN_FILES = 256
_FIRST_READ_BYTES = 256 << 10
# A data file's checksum covers this many blocks of this size, spread evenly from its first byte to its last.
_CHECKSUM_BLOCKS, _CHECKSUM_BLOCK_BYTES = 16, 4096
_CHECKSUM_THREADS = 16


def _content_checksum(path: str) -> tuple[int, str]:
    """Return a data file's size and a checksum of evenly spread blocks of it, or of all of a small file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size <= _CHECKSUM_BLOCKS * _CHECKSUM_BLOCK_BYTES:
            digest.update(f.read())
        else:
            for block in range(_CHECKSUM_BLOCKS):
                offset = (size - _CHECKSUM_BLOCK_BYTES) * block // (_CHECKSUM_BLOCKS - 1)
                digest.update(os.pread(f.fileno(), _CHECKSUM_BLOCK_BYTES, offset))
    return size, digest.hexdigest()


def _content_checksums(sources: Sequence[MetaSource]) -> list[tuple[int, str]]:
    """Return :func:`_content_checksum` of every source's file."""
    with ThreadPoolExecutor(_CHECKSUM_THREADS) as executor:
        return list(executor.map(_content_checksum, [source.file_name for source in sources]))


def check_replaceable(index_dir: str | Path) -> None:
    """Raise unless ``index_dir`` is missing, empty, or holds a sample index and nothing else.

    Overwriting an index removes its directory, which must not remove anything besides an index.
    """
    folder = Path(index_dir)
    if not folder.exists() and not folder.is_symlink():
        return
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"'{folder}' is not a directory, so it cannot be replaced by a sample index")
    names = {path.name for path in folder.iterdir()}
    if not names:
        return
    others = sorted(names - {"index.json", *(f"{name}.npy" for name in _ARRAYS)})
    if others:
        raise ValueError(f"'{folder}' holds more than a sample index, such as '{others[0]}'; it is not overwritten")
    try:
        manifest = json.loads((folder / "index.json").read_text())
        valid = manifest.keys() >= {"version", "fingerprint", "sources"}
    except (OSError, ValueError, AttributeError):
        valid = False
    if not valid:
        raise ValueError(f"'{folder}' has no valid index.json, so it may not be a sample index; it is not overwritten")


def _remove_index(folder: Path) -> None:
    """Delete an index's own files and then its directory, which fails if anything else is in it."""
    for name in ("index.json", *(f"{name}.npy" for name in _ARRAYS)):
        (folder / name).unlink(missing_ok=True)
    folder.rmdir()


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


class IndexedSamples(Sequence[ConversationSample]):
    """A rank's samples of a meta dataset, each read from its file when it is indexed."""

    def __init__(
        self,
        sources: Sequence[MetaSource],
        source_ids: np.ndarray,
        offsets: np.ndarray,
        copies: np.ndarray,
        counts: SavedTokenCounts,
    ) -> None:
        """Describe the samples; all arrays have shape ``[samples]``.

        Args:
            sources: The meta file's sources.
            source_ids: Index into ``sources`` of each sample.
            offsets: Byte offset of each sample's line in its source's file.
            copies: Which copy of its line each sample is, from 0.
            counts: Every sample's saved token counts.
        """
        self.sources = sources
        self._source_ids = source_ids
        self._offsets = offsets
        self._copies = copies
        self.counts = counts
        self._files: OrderedDict[str, IO[bytes]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._offsets)

    def __getitem__(self, index: int) -> ConversationSample:  # ty: ignore[invalid-method-override]
        """Read, parse and convert one sample."""
        source = self.sources[self._source_ids[index]]
        offset = int(self._offsets[index])
        sample = source.convert(json.loads(self._read_line(source.file_name, offset)))
        if source.data_augment:
            sample["augment_key"] = _augment_key(source.name, offset, int(self._copies[index]))
        return sample

    def __reduce__(
        self,
    ) -> tuple[
        type["IndexedSamples"], tuple[Sequence[MetaSource], np.ndarray, np.ndarray, np.ndarray, SavedTokenCounts]
    ]:
        """Rebuild from the arrays when a dataloader worker is spawned, leaving open files behind."""
        return IndexedSamples, (self.sources, self._source_ids, self._offsets, self._copies, self.counts)

    def _read_line(self, path: str, offset: int) -> bytes:
        file = self._files.pop(path, None)
        if file is None:
            file = open(path, "rb", buffering=0)
            if len(self._files) >= _MAX_OPEN_FILES:
                self._files.popitem(last=False)
        self._files[path] = file  # Most recently used last.
        # pread leaves the file position alone, which forked workers would share.
        line, size = b"", _FIRST_READ_BYTES
        while chunk := os.pread(file.fileno(), size, offset + len(line)):
            end = chunk.find(b"\n")
            if end >= 0:
                return line + chunk[:end]
            line += chunk
            size = min(2 * size, 64 << 20)
        return line


def _augment_key(source: str, offset: int, copy: int) -> int:
    """Return the seed of one copy of one line, the same at any number of ranks."""
    digest = hashlib.sha256(f"augment:{source}:{offset}:{copy}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def load_indexed_samples(
    index_dir: str, sources: Sequence[MetaSource], *, rank: int, world_size: int
) -> IndexedSamples:
    """Load one rank's part of a sample index.

    A rank gets the samples whose line starts in its contiguous ``1/world_size`` of a file's bytes,
    exactly the samples ``make_meta_dataset`` keeps with ``shard_data`` on more than one rank.

    Args:
        index_dir: The index directory.
        sources: The meta file's sources, in name order. The index must hold each with the same settings.
        rank: Data-parallel rank.
        world_size: Data-parallel world size.
    """
    folder = Path(index_dir)
    manifest_path = folder / "index.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"No sample index in '{index_dir}'; build it with python -m nemo_automodel.recipes.vlm.sample_index RECIPE"
        )
    manifest = json.loads(manifest_path.read_text())
    if manifest["version"] != _VERSION:
        raise ValueError(f"Sample index '{index_dir}' has version {manifest['version']}, not {_VERSION}; rebuild it")
    indexed = {entry["source"]["name"]: entry for entry in manifest["sources"]}
    if rank == 0:  # One rank checks the data files, so that a large job does not read them all from every rank.
        known = [source for source in sources if source.name in indexed]
        for source, (size, checksum) in zip(known, _content_checksums(known)):
            if (size, checksum) != (indexed[source.name]["bytes"], indexed[source.name]["checksum"]):
                raise ValueError(f"'{source.file_name}' changed after sample index '{index_dir}' was built; rebuild it")
    # Maps pages in as they are touched, so a rank reads only its own part.
    arrays = {name: np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in _ARRAYS}
    parts: dict[str, list[np.ndarray]] = {name: [] for name in ("source_ids", "copies", *_ARRAYS)}
    for source_id, source in enumerate(sources):
        entry = indexed.get(source.name)
        if entry is None or entry["source"] != dataclasses.asdict(source):
            raise ValueError(f"Dataset '{source.name}' changed after sample index '{index_dir}' was built; rebuild it")
        begin, end = entry["first_sample"], entry["first_sample"] + entry["samples"]
        offsets = arrays["offsets"][begin:end]
        first, last = np.searchsorted(offsets, [entry["bytes"] * r // world_size for r in (rank, rank + 1)])
        mine = np.array(offsets[first:last])
        parts["source_ids"].append(np.full(len(mine), source_id, dtype=np.int32))
        # Copies of a line are neighbours with the same offset, and all of them belong to one rank.
        parts["copies"].append((np.arange(len(mine)) - np.searchsorted(mine, mine)).astype(np.int32))
        parts["offsets"].append(mine)
        for name in ("total_tokens", "media_tokens"):
            parts[name].append(np.array(arrays[name][begin + first : begin + last]))
    joined = {name: np.concatenate(values) if values else np.zeros(0, np.int64) for name, values in parts.items()}
    logger.info(
        "Rank %d/%d: %d of %d samples from sample index '%s' (%d sources)",
        rank,
        world_size,
        len(joined["offsets"]),
        sum(indexed[source.name]["samples"] for source in sources),
        index_dir,
        len(sources),
    )
    counts = SavedTokenCounts(joined["total_tokens"], joined["media_tokens"], manifest["fingerprint"])
    return IndexedSamples(sources, joined["source_ids"], joined["offsets"], joined["copies"], counts)


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Piece:
    """The lines of one source that start in one of ``pieces`` equal byte ranges of its file."""

    source: MetaSource
    piece: int
    pieces: int


def _index_piece(piece: _Piece, estimator: LengthEstimator) -> dict[str, np.ndarray]:
    """Return a piece's index arrays, each of shape ``[samples]``."""
    source = piece.source
    offsets, totals, media = [], [], []
    for offset, line in _iter_jsonl_byte_range(source.file_name, piece.piece, piece.pieces):
        copies = _line_copies(source.name, offset, source.sample_ratio)
        if copies == 0:
            continue
        try:
            sample = source.convert(json.loads(line))
            # An augmented copy has its own image sizes; other copies are all alike.
            for copy in range(copies if source.data_augment else 1):
                if source.data_augment:
                    sample["augment_key"] = _augment_key(source.name, offset, copy)
                estimate = estimator.estimate(sample)
                repeats = 1 if source.data_augment else copies
                offsets += [offset] * repeats
                totals += [estimate.total_tokens] * repeats
                media += [estimate.media_tokens] * repeats
        except Exception as error:
            raise ValueError(f"'{source.file_name}': cannot index the line at byte {offset}: {error}") from error
    return {name: np.array(values, dtype=_ARRAYS[name]) for name, values in zip(_ARRAYS, (offsets, totals, media))}


# The estimator of an index-building worker process, set when the worker starts.
_worker_estimator: LengthEstimator | None = None


def _start_worker(estimator: LengthEstimator) -> None:
    global _worker_estimator
    gc.freeze()
    _worker_estimator = estimator


def _index_in_worker(piece: _Piece) -> dict[str, np.ndarray]:
    assert _worker_estimator is not None
    return _index_piece(piece, _worker_estimator)


class SampleIndexBuilder:
    """Builds a sample index, whole or in parts."""

    def __init__(
        self,
        index_dir: str,
        sources: Sequence[MetaSource],
        estimator: LengthEstimator,
        *,
        piece_bytes: int = _PIECE_BYTES,
    ) -> None:
        """Plan the index.

        Args:
            index_dir: Where the index goes. Its parts go next to it, in ``<index_dir>.parts``.
            sources: The meta file's sources, in name order; their files must be JSONL.
            estimator: Counts one sample's tokens as packing would.
            piece_bytes: Approximate file bytes indexed at a time by one process.
        """
        fingerprint = estimator.fingerprint()
        if fingerprint is None:
            raise ValueError(
                "A sample index needs a processor with exact token counts: estimate_packed_tokens and "
                "packing_fingerprint, as Inkling2Processor has"
            )
        other = [source.name for source in sources if not source.file_name.endswith(".jsonl")]
        if other:
            raise ValueError(f"A sample index needs JSONL sources; these are not: {other[:5]}")
        self.index_dir = Path(index_dir)
        self.parts_dir = self.index_dir.with_name(self.index_dir.name + ".parts")
        self.sources = sources
        self.estimator = estimator
        checksums = _content_checksums(sources)
        self.sizes = [size for size, _ in checksums]
        self.pieces = [
            _Piece(source, piece, pieces)
            for source, size in zip(sources, self.sizes)
            for pieces in [max(1, -(-size // piece_bytes))]
            for piece in range(pieces)
        ]
        self.manifest = {
            "version": _VERSION,
            "fingerprint": fingerprint,
            "sources": [
                {"source": dataclasses.asdict(source), "bytes": size, "checksum": checksum}
                for source, (size, checksum) in zip(sources, checksums)
            ],
        }
        # Parts of another plan, such as an earlier recipe's or of data that changed since, must not be
        # merged into this one.
        plan = json.dumps([self.manifest, piece_bytes], sort_keys=True)
        self.plan_id = hashlib.sha256(plan.encode()).hexdigest()[:16]

    def _part_path(self, part: int, parts: int) -> Path:
        return self.parts_dir / f"{self.plan_id}-{part:05d}-of-{parts:05d}.npz"

    def build_part(self, part: int, parts: int, workers: int) -> None:
        """Index every ``parts``-th piece, starting at ``part``, and save the result.

        Args:
            part: Index of this part, from 0.
            parts: Number of parts.
            workers: Processes to use, forked from this one.
        """
        if not 0 <= part < parts:
            raise ValueError(f"part must be in [0, {parts}), got {part}")
        path = self._part_path(part, parts)
        if path.exists():
            logger.info("Part %d/%d is already done: %s", part, parts, path)
            return
        pieces = self.pieces[part::parts]
        results: list[dict[str, np.ndarray]] = []
        start = logged = time.monotonic()
        with ProcessPoolExecutor(
            max(1, min(workers, len(pieces))),
            mp_context=multiprocessing.get_context("fork"),
            initializer=_start_worker,
            initargs=(self.estimator,),
        ) as executor:
            for result in executor.map(_index_in_worker, pieces):
                results.append(result)
                if time.monotonic() - logged > 60 or len(results) == len(pieces):
                    logged = time.monotonic()
                    logger.info(
                        "Part %d/%d: %d of %d pieces, %.0f s", part, parts, len(results), len(pieces), logged - start
                    )
        arrays = {
            name: np.concatenate([result[name] for result in results] or [np.zeros(0, dtype)])
            for name, dtype in _ARRAYS.items()
        }
        counts = np.array([len(result["offsets"]) for result in results], dtype=np.int64)
        self.parts_dir.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        with open(partial, "wb") as f:
            np.savez(f, counts=counts, **arrays)
        partial.replace(path)

    def merge(self, parts: int, *, overwrite: bool = False) -> None:
        """Join finished parts into the index directory and remove them.

        Args:
            parts: Number of parts the index was built in.
            overwrite: Replace an index that is already there. A directory that holds anything
                besides an index is never replaced.
        """
        if parts < 1:
            raise ValueError(f"parts must be at least 1, got {parts}")
        if self.index_dir.exists() and not overwrite:
            raise FileExistsError(f"'{self.index_dir}' already exists; pass --overwrite to replace it")
        check_replaceable(self.index_dir)
        missing = [part for part in range(parts) if not self._part_path(part, parts).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} of {parts} parts are missing, for example {missing[:10]}")
        counts = np.zeros(len(self.pieces), dtype=np.int64)
        for part in range(parts):
            with np.load(self._part_path(part, parts), allow_pickle=False) as saved:
                counts[part::parts] = saved["counts"]
        ends = np.cumsum(counts)
        total = int(ends[-1]) if len(ends) else 0
        arrays = {name: np.zeros(total, dtype) for name, dtype in _ARRAYS.items()}
        for part in range(parts):
            with np.load(self._part_path(part, parts), allow_pickle=False) as saved:
                values = {name: saved[name] for name in _ARRAYS}
            at = 0
            for end, count in zip(ends[part::parts], counts[part::parts]):
                for name in _ARRAYS:
                    arrays[name][end - count : end] = values[name][at : at + count]
                at += count
        first = piece = 0
        for entry, source in zip(self.manifest["sources"], self.sources):
            begin = piece
            while piece < len(self.pieces) and self.pieces[piece].source is source:
                piece += 1
            entry["first_sample"], entry["samples"] = first, int(counts[begin:piece].sum())
            first += entry["samples"]
        # Written next to the index and renamed, so that the old index stays until the new one is complete.
        self.index_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f"{self.index_dir.name}.new-", dir=self.index_dir.parent))
        try:
            for name in _ARRAYS:
                np.save(staging / f"{name}.npy", arrays[name], allow_pickle=False)
            (staging / "index.json").write_text(json.dumps(self.manifest))
            staging.chmod(self.parts_dir.stat().st_mode)  # mkdtemp's directories are private.
            if self.index_dir.exists():
                check_replaceable(self.index_dir)
                old = Path(tempfile.mkdtemp(prefix=f"{self.index_dir.name}.old-", dir=self.index_dir.parent))
                self.index_dir.rename(old)
                try:
                    staging.rename(self.index_dir)
                except OSError:
                    old.rename(self.index_dir)
                    raise
                _remove_index(old)
            else:
                staging.rename(self.index_dir)
        finally:
            if staging.exists():
                _remove_index(staging)
        for part in range(parts):
            self._part_path(part, parts).unlink()
        if not any(self.parts_dir.iterdir()):
            self.parts_dir.rmdir()
        logger.info(
            "Sample index '%s': %d samples of %d sources, %d tokens, %d of them media",
            self.index_dir,
            total,
            len(self.sources),
            arrays["total_tokens"].sum(dtype=np.int64),
            arrays["media_tokens"].sum(dtype=np.int64),
        )
