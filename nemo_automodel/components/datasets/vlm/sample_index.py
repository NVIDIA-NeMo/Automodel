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

    python -m nemo_automodel.components.datasets.vlm.sample_index recipe.yaml

To spread a large dataset over nodes, run ``--part I --parts N`` once for each part and then
``--merge``. A finished part is kept, so a part that failed can be run again on its own.

An index directory holds ``index.json`` (the sources and what the counts depend on) and three
arrays with one entry per sample, in the order a sharded load keeps them: sources by name, lines
in file order, and the copies that ``sample_ratio`` makes of a line next to each other.
"""

import argparse
import dataclasses
import gc
import hashlib
import json
import logging
import multiprocessing
import os
import shutil
import time
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import numpy as np

from nemo_automodel.components.datasets.vlm.conversation import ConversationSample
from nemo_automodel.components.datasets.vlm.datasets import (
    MetaDatasetConfig,
    MetaSource,
    _iter_jsonl_byte_range,
    _line_copies,
    read_meta_sources,
)
from nemo_automodel.components.datasets.vlm.neat_packing_vlm import LengthEstimator

if TYPE_CHECKING:
    from nemo_automodel.components.config.loader import ConfigNode

logger = logging.getLogger(__name__)

_VERSION = 1
# The arrays of an index, one entry per sample.
_ARRAYS = {"offsets": np.int64, "total_tokens": np.int32, "media_tokens": np.int32}
# Files are indexed in pieces of about this size, small enough to keep all processes busy to the end.
_PIECE_BYTES = 64 << 20
# Open data files kept per process, and the bytes first read for a record.
_MAX_OPEN_FILES = 256
_FIRST_READ_BYTES = 256 << 10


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
        total_tokens: np.ndarray,
        media_tokens: np.ndarray,
        fingerprint: str,
    ) -> None:
        """Describe the samples; all arrays have shape ``[samples]``.

        Args:
            sources: The meta file's sources.
            source_ids: Index into ``sources`` of each sample.
            offsets: Byte offset of each sample's line in its source's file.
            copies: Which copy of its line each sample is, from 0.
            total_tokens: Each sample's token count before the label shift.
            media_tokens: The media tokens within it.
            fingerprint: What the counts depend on; see ``LengthEstimator.fingerprint``.
        """
        self.sources = sources
        self._source_ids = source_ids
        self._offsets = offsets
        self._copies = copies
        self._total_tokens = total_tokens
        self._media_tokens = media_tokens
        self._fingerprint = fingerprint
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

    def __getstate__(self) -> dict[str, Any]:
        """Leave open files behind when a dataloader worker is spawned."""
        return self.__dict__ | {"_files": OrderedDict()}

    def token_counts(self, fingerprint: str | None) -> tuple[list[int], list[int]]:
        """Return every sample's total and media token counts.

        Args:
            fingerprint: What the caller's own counts would depend on.

        Raises:
            ValueError: The index was built with other settings, so its counts may be wrong.
        """
        if fingerprint != self._fingerprint:
            raise ValueError(
                "The sample index was built with another processor, chat template, effort level or image "
                "setting than this recipe uses, so its token counts may be wrong. Rebuild it with "
                "python -m nemo_automodel.components.datasets.vlm.sample_index RECIPE --overwrite"
            )
        return self._total_tokens.tolist(), self._media_tokens.tolist()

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
            f"No sample index in '{index_dir}'; build it with "
            "python -m nemo_automodel.components.datasets.vlm.sample_index RECIPE"
        )
    manifest = json.loads(manifest_path.read_text())
    if manifest["version"] != _VERSION:
        raise ValueError(f"Sample index '{index_dir}' has version {manifest['version']}, not {_VERSION}; rebuild it")
    indexed = {entry["source"]["name"]: entry for entry in manifest["sources"]}
    # Maps pages in as they are touched, so a rank reads only its own part.
    arrays = {name: np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in _ARRAYS}
    parts: dict[str, list[np.ndarray]] = {name: [] for name in ("source_ids", "copies", *_ARRAYS)}
    for source_id, source in enumerate(sources):
        entry = indexed.get(source.name)
        if entry is None or entry["source"] != dataclasses.asdict(source):
            raise ValueError(f"Dataset '{source.name}' changed after sample index '{index_dir}' was built; rebuild it")
        # One rank checks, so that a large job does not stat every file from every rank.
        if rank == 0 and os.path.getsize(source.file_name) != entry["bytes"]:
            raise ValueError(f"'{source.file_name}' changed after sample index '{index_dir}' was built; rebuild it")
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
    return IndexedSamples(sources, **joined, fingerprint=manifest["fingerprint"])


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
        self.sizes = [os.path.getsize(source.file_name) for source in sources]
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
                {"source": dataclasses.asdict(source), "bytes": size} for source, size in zip(sources, self.sizes)
            ],
        }
        # Parts of another plan, such as an earlier recipe's, must not be merged into this one.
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
            overwrite: Replace an index that is already there.
        """
        if self.index_dir.exists() and not overwrite:
            raise FileExistsError(f"'{self.index_dir}' already exists; pass --overwrite to replace it")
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
        staging = self.index_dir.with_name(self.index_dir.name + ".partial")
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        for name in _ARRAYS:
            np.save(staging / f"{name}.npy", arrays[name], allow_pickle=False)
        (staging / "index.json").write_text(json.dumps(self.manifest))
        if self.index_dir.exists():
            shutil.rmtree(self.index_dir)
        staging.rename(self.index_dir)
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


def load_recipe(recipe: str, overrides: Sequence[str] = ()) -> "ConfigNode":
    """Load a recipe YAML with command-line overrides, as the training command does."""
    from nemo_automodel.components.config._arg_parser import parse_args_and_load_config

    return parse_args_and_load_config(argv=["--config", recipe, *overrides])


def builder_from_recipe(recipe: str, overrides: Sequence[str] = ()) -> SampleIndexBuilder:
    """Plan the index that a VLM recipe's ``dataset.index_dir`` names.

    Args:
        recipe: Path to the recipe YAML.
        overrides: Command-line overrides, as the training command takes them.
    """
    from nemo_automodel.recipes._typed_config import RecipeConfig
    from nemo_automodel.recipes.vlm.finetune import _get_model_name

    cfg = RecipeConfig(load_recipe(recipe, overrides))
    loader = cfg.vlm_dataloader
    dataset = loader.dataset_config if loader is not None else None
    if not isinstance(dataset, MetaDatasetConfig) or dataset.index_dir is None:
        raise ValueError(f"'{recipe}' needs a make_meta_dataset dataset section with index_dir")
    if loader.packing is None or loader.pretokenization is None:
        raise ValueError(f"'{recipe}' does not pack its samples, so it has no use for a sample index")
    processor = loader.build_processor(pretrained_model_name_or_path=_get_model_name(cfg.model))
    estimator = LengthEstimator.for_processor(
        processor,
        inject_fake_images=loader.pretokenization.inject_fake_images,
        raw_image_token_budget=loader.packing.raw_image_token_budget,
    )
    return SampleIndexBuilder(
        dataset.index_dir, read_meta_sources(dataset.path_or_dataset, dataset.dataset_names), estimator
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Build a sample index from the command line."""
    parser = argparse.ArgumentParser(
        prog="python -m nemo_automodel.components.datasets.vlm.sample_index",
        description="Index a VLM recipe's meta dataset, so that training starts without counting tokens.",
        allow_abbrev=False,
        epilog="Other arguments override recipe settings, as in the training command.",
    )
    parser.add_argument("recipe", help="the training recipe; its dataset section names the index_dir")
    parser.add_argument("--part", type=int, help="build only this part, from 0, and do not merge")
    parser.add_argument("--parts", type=int, default=1, help="number of parts (default 1)")
    parser.add_argument("--merge", action="store_true", help="join parts built before")
    parser.add_argument("--workers", type=int, default=0, help="processes; 0 uses every available CPU")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing index")
    args, overrides = parser.parse_known_args(argv)
    if args.merge and args.part is not None:
        parser.error("--part and --merge are separate steps")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    builder = builder_from_recipe(args.recipe, overrides)
    if builder.index_dir.exists() and not args.overwrite:
        parser.error(f"'{builder.index_dir}' already exists; pass --overwrite to replace it")
    if not args.merge:
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        workers = args.workers or available
        for part in range(args.parts) if args.part is None else [args.part]:
            builder.build_part(part, args.parts, workers)
    if args.part is None:
        builder.merge(args.parts, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
