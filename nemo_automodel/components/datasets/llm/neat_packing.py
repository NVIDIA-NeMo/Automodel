# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Neat packing (greedy knapsack) for LLM datasets.

This module provides an alternative packing strategy that uses a greedy
knapsack algorithm (min-heap) for better bin-packing utilization compared
to the sequential first-fit approach in ``packed_sequence.py``.

The packed output uses an **indexed attention mask** (1, 2, 3, ... per
sub-sequence, 0 for padding) and **reset position IDs** so that it works
with eager / SDPA attention backends — no Transformer Engine dependency.
"""

import heapq
import itertools
import logging
import time
from collections.abc import Iterable

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from datasets import Dataset, DatasetDict
from datasets.fingerprint import generate_random_fingerprint

from nemo_automodel.components.datasets.llm.packed_sequence import tokenize_dataset_parallel

logger = logging.getLogger(__name__)

CROSS_ENTROPY_IGNORE_IDX = -100

# Packs assembled per NumPy pass; bounds the scratch arrays to a few hundred MB at 8K tokens.
_PACKS_PER_CHUNK = 1024


def greedy_knapsack(lengths: list[int], max_length: int) -> list[list[int]]:
    """Bin-pack sample indices using a greedy knapsack (min-heap) algorithm.

    Samples are sorted by length in descending order.  Each sample is
    assigned to the bin with the smallest current total that can still
    accommodate it.  If no bin fits, a new bin is created.

    Args:
        lengths: Length of each sample.
        max_length: Maximum capacity of each bin.

    Returns:
        A list of bins, where each bin is a list of sample indices.
    """
    N = len(lengths)
    # Sort indices by descending length for better packing
    sorted_indices = sorted(range(N), key=lambda i: -lengths[i])

    # Min-heap of (current_fill, bin_index)
    heap: list[tuple[int, int]] = []
    bins: list[list[int]] = []

    log_interval = max(1, N // 10)
    t0 = time.perf_counter()

    for count, idx in enumerate(sorted_indices):
        length = lengths[idx]
        if length > max_length:
            continue  # handled by caller (drop or raise)

        # Min-heap: the least-filled bin is at the top.
        # If even that bin can't fit the sample, no bin can — open a new one.
        if heap and heap[0][0] + length <= max_length:
            fill, bin_idx = heapq.heappop(heap)
            bins[bin_idx].append(idx)
            heapq.heappush(heap, (fill + length, bin_idx))
        else:
            new_bin_idx = len(bins)
            bins.append([idx])
            heapq.heappush(heap, (length, new_bin_idx))

        if (count + 1) % log_interval == 0:
            elapsed = time.perf_counter() - t0
            logger.info(
                "  Greedy knapsack: %d/%d (%.0f%%) | %d bins | %.1fs",
                count + 1,
                N,
                100.0 * (count + 1) / N,
                len(bins),
                elapsed,
            )

    elapsed = time.perf_counter() - t0
    logger.info(
        "  Greedy knapsack: done %d samples -> %d bins in %.1fs",
        N,
        len(bins),
        elapsed,
    )

    return bins


def _packed_schema(token_min: int, token_max: int, max_documents: int) -> pa.Schema:
    """Return the column types of a NEAT-packed dataset.

    ``Dataset.from_dict`` narrows ``input_ids`` to int32 and ``attention_mask`` to int8 when
    every value fits (``datasets.arrow_writer.OptimizedTypedSequence``), and stores the other
    columns as int64. Packed datasets keep exactly those types.

    Args:
        token_min: Smallest value stored in ``input_ids``, padding included.
        token_max: Largest value stored in ``input_ids``, padding included.
        max_documents: Largest number of documents in one pack.

    Returns:
        A schema with list columns ``input_ids``, ``labels``, ``attention_mask`` and ``position_ids``.
    """
    int32 = np.iinfo(np.int32)
    ids_type = pa.int32() if int32.min <= token_min and token_max <= int32.max else pa.int64()
    mask_type = pa.int8() if max_documents <= np.iinfo(np.int8).max else pa.int64()
    return pa.schema(
        [
            ("input_ids", pa.list_(ids_type)),
            ("labels", pa.list_(pa.int64())),
            ("attention_mask", pa.list_(mask_type)),
            ("position_ids", pa.list_(pa.int64())),
        ]
    )


def _pack_chunk(
    input_ids: pa.ListArray,
    labels: pa.ListArray,
    loss_mask: pa.ListArray | None,
    lengths: np.ndarray,
    order: np.ndarray,
    per_pack: np.ndarray,
    pack_size: int,
    padding_idx: int,
    schema: pa.Schema,
) -> pa.RecordBatch:
    """Lay out consecutive packs: concatenate each pack's samples and pad it to ``pack_size``.

    Args:
        input_ids: Token ids of every sample, one list per sample.
        labels: Labels of every sample, one list per sample, aligned with ``input_ids``.
        loss_mask: Optional per-token mask of every sample; labels where it is 0 become -100.
        lengths: int64 array of shape [samples], the token count of every sample.
        order: int64 array of shape [chunk_samples], the samples of these packs in pack order,
            as indices into ``input_ids``.
        per_pack: int64 array of shape [chunk_packs], how many consecutive entries of ``order``
            each pack holds.
        pack_size: Length of every packed row.
        padding_idx: ``input_ids`` value of the padding after a pack's last document.
        schema: Column types of the packed rows.

    Returns:
        One row per pack. ``input_ids``, ``labels``, ``attention_mask`` and ``position_ids``
        each hold ``pack_size`` values: the documents in order, then padding (``padding_idx``,
        -100, 0, 0). ``attention_mask`` is the 1-based document index within the pack and
        ``position_ids`` restart at 0 for every document.
    """
    seq_len = lengths[order]
    first = np.cumsum(per_pack) - per_pack  # entry of ``order`` holding each pack's first document
    start = np.cumsum(seq_len) - seq_len  # each document's offset in the concatenated documents
    token = np.arange(int(seq_len.sum()), dtype=np.int64)
    document_of_token = np.repeat(np.arange(order.size), seq_len)
    pack_of_document = np.repeat(np.arange(per_pack.size), per_pack)
    pack_of_token = pack_of_document[document_of_token]
    dest = pack_of_token * pack_size + (token - start[first][pack_of_token])

    rows = pa.array(order)
    id_values = pc.list_flatten(input_ids.take(rows)).to_numpy(zero_copy_only=False)
    label_values = pc.list_flatten(labels.take(rows)).to_numpy(zero_copy_only=False)
    if loss_mask is not None:
        mask_values = pc.list_flatten(loss_mask.take(rows)).to_numpy(zero_copy_only=False)
        label_values = np.where(mask_values != 0, label_values, CROSS_ENTROPY_IGNORE_IDX)

    size = per_pack.size * pack_size
    values = {
        "input_ids": np.full(size, padding_idx, dtype=schema.field("input_ids").type.value_type.to_pandas_dtype()),
        "labels": np.full(size, CROSS_ENTROPY_IGNORE_IDX, dtype=np.int64),
        "attention_mask": np.zeros(size, dtype=schema.field("attention_mask").type.value_type.to_pandas_dtype()),
        "position_ids": np.zeros(size, dtype=np.int64),
    }
    values["input_ids"][dest] = id_values
    values["labels"][dest] = label_values
    values["attention_mask"][dest] = (np.arange(order.size) - first[pack_of_document] + 1)[document_of_token]
    values["position_ids"][dest] = token - start[document_of_token]
    offsets = pa.array(np.arange(0, size + 1, pack_size, dtype=np.int32))
    return pa.record_batch(
        [pa.ListArray.from_arrays(offsets, pa.array(values[field.name])) for field in schema], schema=schema
    )


def neat_pack_dataset(
    dataset: "Dataset | DatasetDict | torch.utils.data.Dataset | Iterable[dict]",
    split: str,
    pack_size: int,
    max_packs: int | None = None,
    padding_idx: int = 0,
    drop_long_samples: bool = False,
    num_proc: int = 1,
) -> Dataset:
    """Pack tokenized samples into fixed-length rows with a greedy knapsack.

    The samples are first materialized into one Arrow table (``tokenize_dataset_parallel``,
    which tokenizes a lazy dataset). Sample lengths then come from the list offsets, and the
    packs are assembled with NumPy, ``_PACKS_PER_CHUNK`` packs at a time.

    Args:
        dataset: Samples with list fields ``input_ids`` and ``labels`` of equal length and an
            optional ``loss_mask`` of the same length, which sets labels to -100 where it is 0.
            A HuggingFace ``Dataset``, a ``DatasetDict`` holding ``split``, or a dataset that
            tokenizes each sample on access (e.g. ``ChatDataset``).
        split: Dataset split key (e.g. ``"train"``).
        pack_size: Target packed sequence length.
        max_packs: Optional cap on number of packs to create.
        padding_idx: Token ID for padding.
        drop_long_samples: If ``True``, silently drop samples longer than
            ``pack_size``; otherwise raise ``ValueError``.
        num_proc: Worker processes that tokenize the samples; values above 1 need an
            indexable dataset (see ``tokenize_dataset_parallel``).

    Returns:
        A HuggingFace ``Dataset`` with one row per pack and list columns ``input_ids``,
        ``labels``, ``attention_mask`` and ``position_ids`` of length ``pack_size``. Documents
        appear in knapsack order followed by padding (``padding_idx``, -100, 0, 0);
        ``attention_mask`` is the 1-based document index within the pack and ``position_ids``
        restart at 0 for every document.

    Raises:
        ValueError: If a sample is longer than ``pack_size`` and ``drop_long_samples`` is
            ``False``, if a sample's ``labels`` or ``loss_mask`` length differs from its
            ``input_ids`` length, or if no sample remains.
    """
    try:
        dataset = dataset[split]
    except Exception:
        logger.warning("Dataset split '%s' not found. Using entire dataset.", split)

    # A single-chunk table, so the column reads below are zero-copy.
    table = tokenize_dataset_parallel(dataset, num_proc=num_proc).with_format("arrow")[:]
    if table.num_rows == 0:
        raise ValueError("No samples remaining after filtering.")
    input_ids = table.column("input_ids").chunk(0)
    labels = table.column("labels").chunk(0)
    loss_mask = table.column("loss_mask").chunk(0) if "loss_mask" in table.column_names else None
    if loss_mask is not None and loss_mask.null_count:
        # A missing per-row mask means full supervision. Arrow represents absent keys
        # as null lists; fill those before checking lengths and flattening the masks.
        unmasked = pa.ListArray.from_arrays(
            input_ids.offsets,
            pa.array(np.ones(len(input_ids.values), dtype=loss_mask.type.value_type.to_pandas_dtype())),
        )
        loss_mask = pc.if_else(pc.is_null(loss_mask), unmasked, loss_mask)
    lengths = pc.list_value_length(input_ids).to_numpy().astype(np.int64)
    for name, column in (("labels", labels), ("loss_mask", loss_mask)):
        if column is not None and not np.array_equal(lengths, pc.list_value_length(column).to_numpy()):
            raise ValueError(f"Every sample needs as many {name} values as input_ids.")

    too_long = lengths > pack_size
    if too_long.any():
        if not drop_long_samples:
            raise ValueError(
                f"Sample is too long ({lengths[too_long][0]} > {pack_size}). "
                "Set drop_long_samples=True or increase pack_size."
            )
        logger.info("Dropped %d samples exceeding pack_size=%d.", too_long.sum(), pack_size)
    kept = np.flatnonzero(~too_long)
    if kept.size == 0:
        raise ValueError("No samples remaining after filtering.")

    bins = greedy_knapsack(lengths[kept].tolist(), pack_size)
    logger.info(
        "Greedy knapsack: %d samples -> %d packs (avg utilization: %.1f%%)",
        kept.size,
        len(bins),
        100.0 * lengths[kept].sum() / (len(bins) * pack_size),
    )
    if max_packs is not None:
        bins = bins[:max_packs]

    per_pack = np.fromiter((len(b) for b in bins), dtype=np.int64, count=len(bins))
    order = kept[np.fromiter(itertools.chain.from_iterable(bins), dtype=np.int64, count=int(per_pack.sum()))]
    first = np.cumsum(per_pack) - per_pack
    # min_max is null when every sample is empty; padding is always a candidate value.
    stored_ids = [padding_idx, *(v for v in pc.min_max(pc.list_flatten(input_ids)).as_py().values() if v is not None)]
    schema = _packed_schema(
        token_min=min(stored_ids),
        token_max=max(stored_ids),
        max_documents=int(per_pack.max()) if bins else 0,
    )

    # Keep each chunk's list offsets within int32.
    packs_per_chunk = max(1, min(_PACKS_PER_CHUNK, (np.iinfo(np.int32).max - 1) // pack_size))
    batches = []
    for pack_start in range(0, len(bins), packs_per_chunk):
        pack_stop = min(pack_start + packs_per_chunk, len(bins))
        doc_stop = first[pack_stop] if pack_stop < len(bins) else order.size
        batches.append(
            _pack_chunk(
                input_ids,
                labels,
                loss_mask,
                lengths,
                order[first[pack_start] : doc_stop],
                per_pack[pack_start:pack_stop],
                pack_size,
                padding_idx,
                schema,
            )
        )

    logger.info("Total number of packs created: %d", len(bins))
    # An explicit fingerprint: without one, Dataset() pickles and hashes the whole packed table.
    packed = pa.Table.from_batches(batches, schema=schema)
    if "channel_id" in table.column_names:
        # The knapsack reorders documents and may drop long samples.
        channels = table.column("channel_id").take(order).combine_chunks()
        offsets = np.concatenate(([0], per_pack.cumsum()))
        packed = packed.append_column("channel_ids", pa.LargeListArray.from_arrays(offsets, channels))
    return Dataset(packed, fingerprint=generate_random_fingerprint())
