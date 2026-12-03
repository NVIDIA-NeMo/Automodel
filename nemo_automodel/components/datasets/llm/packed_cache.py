# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Reuse packed datasets across runs from a directory of content-keyed entries.

Each entry is a ``Dataset.save_to_disk`` directory named by :func:`packed_dataset_key`. A run
that finds its key loads the entry memory-mapped; otherwise it packs, saves the result under a
temporary name and renames it into place, so readers never see a partial entry.
"""

import contextlib
import hashlib
import importlib.metadata
import importlib.resources
import json
import logging
import os
import shutil
import socket
from collections.abc import Callable, Mapping
from pathlib import Path

import pyarrow as pa
import torch
from datasets import Dataset

from nemo_automodel.components.datasets.llm.packed_sequence import tokenize_dataset_parallel

logger = logging.getLogger(__name__)

# Bump when packed output changes for a reason the key below does not capture.
_CACHE_FORMAT = 1
# Samples tokenized to fingerprint the dataset, its tokenizer and its chat template.
_SAMPLED_ROWS = 64
# Modules whose code produces the packed rows from tokenized samples.
_PACKING_MODULES = ("neat_packing.py", "packed_sequence.py", "packed_cache.py")
# Libraries that tokenize the samples or store the packs.
_LIBRARIES = ("datasets", "pyarrow", "tokenizers", "transformers")


def _table_digest(table: pa.Table) -> str:
    """Hash an Arrow table's schema and values through its IPC stream encoding."""
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest()


def packed_dataset_key(
    dataset: "torch.utils.data.Dataset | Dataset",
    description: Mapping[str, str | int | bool | list[str] | None],
    samples_read: int | None = None,
) -> str:
    """Return the cache key of packing ``dataset`` as ``description`` says.

    The key covers the description (strategy, sizes, build arguments and the settings that built
    the dataset), the number of samples, the token IDs, labels and optional loss masks of up to
    ``_SAMPLED_ROWS`` evenly spaced samples, the source of the packing modules and the versions
    of the libraries that tokenize and store the samples.

    Args:
        dataset: Map-style dataset of tokenized samples, indexed for the sampled rows.
        description: Every setting that changes the packed output, as JSON-serializable values.
        samples_read: How many leading samples packing surely reads when it can stop before the
            last one. Only these are sampled, so the key reads no sample that packing skips.
            ``None`` samples the whole dataset.

    Returns:
        A 32-character hexadecimal key.
    """
    n = len(dataset)
    sampled = n if samples_read is None else min(n, samples_read)
    indices = sorted({round(i * (sampled - 1) / (_SAMPLED_ROWS - 1)) for i in range(_SAMPLED_ROWS)}) if sampled else []
    rows = [
        {field: row[field] for field in ("input_ids", "labels", "loss_mask") if field in row}
        for row in (dataset[index] for index in indices)
    ]
    table = tokenize_dataset_parallel(rows, num_proc=1).data.table
    package = importlib.resources.files("nemo_automodel.components.datasets.llm")
    code = hashlib.sha256(b"".join(package.joinpath(name).read_bytes() for name in _PACKING_MODULES)).hexdigest()
    payload = {
        "format": _CACHE_FORMAT,
        "description": dict(description),
        "samples": n,
        "sampled_rows": _table_digest(table),
        "code": code,
        "libraries": {name: importlib.metadata.version(name) for name in _LIBRARIES},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:32]


def _is_published(entry: Path) -> bool:
    """Whether ``entry`` exists, reading a failed status check as no entry.

    Args:
        entry: Entry directory to look up.

    Returns:
        False also when its status cannot be read, as in a cache directory without search
        permission: such a directory can neither serve an entry nor take a new one.
    """
    try:
        return entry.is_dir()
    except OSError:
        return False


def _load_cached_dataset(entry: Path) -> Dataset | None:
    """Read a disposable cache entry without letting malformed manifests fail training.

    Args:
        entry: Published Dataset.save_to_disk directory.

    Returns:
        Memory-mapped dataset, or None when its files or metadata cannot be read.
    """
    try:
        # None follows IN_MEMORY_MAX_SIZE; False is required for mmap even when that
        # setting asks datasets to copy small datasets into RAM.
        return Dataset.load_from_disk(str(entry), keep_in_memory=False)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        logger.warning("Cannot load packed dataset %s (%s); continuing without the cache.", entry, error)
        return None


def load_or_pack(cache_dir: str, key: str, pack: Callable[[], Dataset]) -> Dataset:
    """Load the packed dataset saved under ``key``, or pack it and save it there.

    A hit refreshes the entry's modification time, so external pruning can drop entries that no
    run has used for a while. A miss calls ``pack``, saves the result as ``.<key>.<host>.<pid>.tmp``
    and renames it to ``key``; when another run publishes the same key first, its entry wins. If
    the directory cannot be searched, the entry cannot be read or the result cannot be saved, the
    run continues with ``pack()``'s in-memory result and logs a warning; ``pack`` runs once.

    Args:
        cache_dir: Directory holding the entries; shared by all ranks so that one rank's entry
            serves the others.
        key: Entry name from :func:`packed_dataset_key`.
        pack: Produces the packed dataset on a miss.

    Returns:
        The packed dataset, memory-mapped from the entry when one could be read or written.
    """
    root = Path(cache_dir)
    entry = root / key
    if _is_published(entry):
        dataset = _load_cached_dataset(entry)
        if dataset is None:
            return pack()
        with contextlib.suppress(OSError):  # a read-only cache still serves hits
            os.utime(entry)
        logger.info("Loaded packed dataset from %s", entry)
        return dataset

    packed = pack()
    # Some supported datasets versions save empty results without an Arrow shard
    # and cannot reload them. Keep their schema in memory instead.
    if len(packed) == 0:
        return packed
    staging = root / f".{key}.{socket.gethostname()}.{os.getpid()}.tmp"
    try:
        root.mkdir(parents=True, exist_ok=True)
        packed.save_to_disk(str(staging))
        staging.rename(entry)
        logger.info("Saved packed dataset to %s", entry)
    except OSError as error:
        shutil.rmtree(staging, ignore_errors=True)
        if not _is_published(entry):
            logger.warning("Cannot save packed dataset to %s (%s); continuing without the cache.", entry, error)
            return packed
        logger.info("Packed dataset %s was published by another run; using it.", entry)
    dataset = _load_cached_dataset(entry)
    return dataset if dataset is not None else packed
