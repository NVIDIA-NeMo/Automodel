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

:func:`dataset_cache_dir` gives each dataset configuration its own directory. Inside it, each entry is a
``Dataset.save_to_disk`` directory named by :func:`packed_dataset_key`. A run that finds its key loads the entry
memory-mapped; otherwise it packs, saves the result under a temporary name and renames it into place, so readers
never see a partial entry.
"""

import contextlib
import hashlib
import importlib.metadata
import importlib.resources
import json
import logging
import os
import re
import shutil
import socket
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypedDict
from uuid import uuid4

import pyarrow as pa
from datasets import Dataset, DatasetDict

from nemo_automodel.components.datasets.llm.packed_sequence import tokenize_dataset_parallel

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase, ProcessorMixin

logger = logging.getLogger(__name__)

# Bump when packed output changes for a reason the key below does not capture.
_CACHE_FORMAT = 1
# Samples tokenized to fingerprint the dataset's records, its tokenizer and its chat template.
_SAMPLED_ROWS = 64
# Packages whose modules turn dataset records into tokenized samples and packs. A change to any of their modules
# changes every key.
_CODE_PACKAGES = ("nemo_automodel.components.datasets", "nemo_automodel.components.datasets.llm")
# Libraries that tokenize the samples or store the packs.
_LIBRARIES = ("datasets", "pyarrow", "tokenizers", "transformers")
# The default repr of a function, or of an object without its own repr, shows a memory address.
_ADDRESS_REPR = re.compile(r"<(?:[^<>\r\n]|<locals>)+ at 0x[0-9a-fA-F]+>")


class TokenizedSample(TypedDict, total=False):
    """Fields read by packing, including an optional per-sample channel ID.

    The cache fingerprints only fields present in the row. Shifted examples
    carry labels, while unshifted examples can carry a loss mask instead.
    """

    input_ids: list[int]
    labels: list[int]
    loss_mask: list[int]
    attention_mask: list[int]
    ___PAD_TOKEN_IDS___: dict[str, int]
    channel_id: int


class TokenizedSamples(Protocol):
    """Map-style dataset of tokenized samples: a length, and the sample at each index."""

    def __len__(self) -> int: ...

    def __getitem__(self, index: int, /) -> Mapping[str, list[int]] | TokenizedSample: ...


def _require_process_independent(description: str) -> None:
    """Raise if ``description`` shows a memory address, which differs between processes.

    Args:
        description: Settings rendered for a cache name.

    Raises:
        ValueError: If ``description`` holds the default repr of a function or object. Every process would get
            its own name for the same settings, so no other rank or run could reuse an entry.
    """
    match = _ADDRESS_REPR.search(description)
    if match is not None:
        raise ValueError(
            "packed_sequence.cache_dir: the settings hold a function or object whose repr differs between processes "
            f"({match[0]}), so no other rank or run could reuse the packs. "
            "Unset cache_dir for this dataset."
        )


def dataset_cache_dir(cache_dir: str, dataset_settings: str) -> str:
    """Return the directory under ``cache_dir`` that holds the packed entries of one dataset configuration.

    Dataset settings, such as a maximum sequence length, can change samples that the key does not sample. Each
    configuration therefore keeps its entries in its own directory, named by a digest of ``dataset_settings``.

    Args:
        cache_dir: Root of the packing cache.
        dataset_settings: The dataset configuration, rendered the same way in every process, such as the repr of
            a dataclass config.

    Returns:
        ``cache_dir`` joined with a 16-character digest of ``dataset_settings``.

    Raises:
        ValueError: If ``dataset_settings`` shows a memory address.
    """
    _require_process_independent(dataset_settings)
    return os.path.join(cache_dir, hashlib.sha256(dataset_settings.encode()).hexdigest()[:16])


def tokenizer_cache_key(tokenizer: "PreTrainedTokenizerBase | ProcessorMixin | None") -> str | None:
    """Fingerprint text tokenizer settings that can change unsampled rows.

    Args:
        tokenizer: Runtime tokenizer or processor supplied to the loader.

    Returns:
        A digest of the Hugging Face text tokenizer's type, source, vocabulary, special tokens and chat template.
        Other processors continue to be identified by sampled output.
    """
    from transformers import PreTrainedTokenizerBase

    # The Transformers processor interface does not guarantee the text tokenizer's vocabulary API.
    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        return None
    tokenizer_type = type(tokenizer)
    settings = {
        "type": f"{tokenizer_type.__module__}.{tokenizer_type.__qualname__}",
        "source": tokenizer.name_or_path,
        "vocabulary": tokenizer.get_vocab(),
        "special_tokens": tokenizer.special_tokens_map,
        "chat_template": tokenizer.chat_template,
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def _table_digest(table: pa.Table) -> str:
    """Hash an Arrow table's schema and values through its IPC stream encoding."""
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest()


def _code_digest() -> str:
    """Hash the source of every module in the packages that build tokenized samples and packs."""
    digest = hashlib.sha256()
    for package in _CODE_PACKAGES:
        for module in sorted(importlib.resources.files(package).iterdir(), key=lambda path: path.name):
            if module.name.endswith(".py"):
                digest.update(module.name.encode())
                digest.update(module.read_bytes())
    return digest.hexdigest()


def packed_dataset_key(
    dataset: TokenizedSamples | DatasetDict,
    settings: Mapping[str, str | int | bool | list[str] | None],
    *,
    split: str | list[str] | None = None,
) -> str:
    """Return the cache key of packing ``dataset`` with ``settings``.

    The key covers ``settings``, the number of samples, the token IDs, labels, optional loss masks and channel IDs of up to
    ``_SAMPLED_ROWS`` evenly spaced samples, the source of the dataset packages that build samples and packs, and
    the versions of the libraries that tokenize and store them. It does not cover the dataset's configuration:
    each configuration keeps its entries in its own directory, from :func:`dataset_cache_dir`.

    Args:
        dataset: The dataset that packing reads, after any shuffle.
        settings: Every packing setting and build argument that changes the packed output, as JSON values.
        split: The split the packer reads when given a Hugging Face dataset dictionary.

    Returns:
        A 32-character hexadecimal key.

    Raises:
        TypeError: If ``dataset`` has no length, as a streaming dataset does.
        ValueError: If ``settings`` show a memory address or a dataset dictionary has no selected split.
    """
    # Hugging Face DatasetDict accepts names as keys. Only its selected Dataset supports row indices.
    if isinstance(dataset, DatasetDict):
        if not isinstance(split, str) or split not in dataset:
            raise ValueError(f"packed_sequence.cache_dir needs a dataset split from {list(dataset)}, got {split!r}")
        samples = dataset[split]
    else:
        samples = dataset
    try:
        n = len(samples)
    except TypeError as error:
        raise TypeError(
            "packed_sequence.cache_dir needs a map-style dataset to key; unset cache_dir to pack a streaming dataset"
        ) from error
    indices = sorted({round(i * (n - 1) / (_SAMPLED_ROWS - 1)) for i in range(_SAMPLED_ROWS)}) if n else []
    # Only the fields that packing reads, so metadata that Arrow cannot store does not fail the key.
    rows = [
        {field: row[field] for field in ("input_ids", "labels", "loss_mask", "channel_id") if field in row}
        for row in (samples[index] for index in indices)
    ]
    rendered_settings = json.dumps(dict(settings), sort_keys=True)
    _require_process_independent(rendered_settings)
    payload = {
        "format": _CACHE_FORMAT,
        "settings": rendered_settings,
        "samples": n,
        # The Arrow table that packing would read for these samples.
        "sampled_rows": _table_digest(tokenize_dataset_parallel(rows, num_proc=1).data.table),
        "code": _code_digest(),
        "libraries": {name: importlib.metadata.version(name) for name in _LIBRARIES},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:32]


def _load(entry: Path) -> Dataset | None:
    """Load a published entry memory-mapped.

    Args:
        entry: ``Dataset.save_to_disk`` directory.

    Returns:
        The dataset, or ``None`` with a warning when its files cannot be read.
    """
    logger.info("Loading packed dataset from %s", entry)
    try:
        # False maps the files even when datasets.config.IN_MEMORY_MAX_SIZE asks for a copy in memory.
        return Dataset.load_from_disk(str(entry), keep_in_memory=False)
    except OSError as error:
        logger.warning("Cannot read packed dataset %s (%s); continuing without the cache.", entry, error)
        return None


def load_or_pack(cache_dir: str, key: str, pack: Callable[[], Dataset]) -> Dataset:
    """Load the packed dataset saved under ``key``, or pack it and save it there.

    A hit refreshes the entry's modification time, so external pruning can drop entries that no run has used for a
    while. A miss calls ``pack``, saves the result in a unique staging directory and renames it to ``key``; when
    another run publishes the same key first, its entry wins. When the directory cannot be searched or written, or
    the entry's files cannot be read, the run continues with ``pack()``'s in-memory result and logs a warning;
    ``pack`` runs once.

    Args:
        cache_dir: Directory holding the entries; shared by all ranks so that one rank's entry serves the others.
        key: Entry name from :func:`packed_dataset_key`.
        pack: Produces the packed dataset on a miss.

    Returns:
        The packed dataset, memory-mapped from the entry when one could be read or written.
    """
    entry = Path(cache_dir) / key
    # os.path.isdir, unlike Path.is_dir, reads a failed status check, as in a directory without search permission,
    # as no entry.
    if os.path.isdir(entry):
        dataset = _load(entry)
        if dataset is None:
            return pack()
        with contextlib.suppress(OSError):  # a read-only cache still serves hits
            os.utime(entry)
        return dataset

    packed = pack()
    if len(packed) == 0:
        # datasets 5.1 saves an empty dataset without an Arrow file and cannot load it back.
        return packed
    staging = entry.with_name(f".{key}.{socket.gethostname()}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        entry.parent.mkdir(parents=True, exist_ok=True)
        packed.save_to_disk(str(staging))
        staging.rename(entry)  # fails when another run has published the key
        logger.info("Saved packed dataset to %s", entry)
    except OSError as error:
        shutil.rmtree(staging, ignore_errors=True)
        if not os.path.isdir(entry):
            logger.warning("Cannot save packed dataset to %s (%s); continuing without the cache.", entry, error)
            return packed
        logger.info("Packed dataset %s was published by another run; using it.", entry)
    dataset = _load(entry)
    return packed if dataset is None else dataset
