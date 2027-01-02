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

import itertools
import logging
import math
import multiprocessing
import os
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor

import pyarrow as pa
import torch
from datasets import Dataset, DatasetDict
from datasets.fingerprint import generate_random_fingerprint
from torch.nn import functional as F

from nemo_automodel.components.datasets.utils import channel_id_or_zero

logger = logging.getLogger(__name__)

CROSS_ENTROPY_IGNORE_IDX = -100
PACK_TYPE = dict[str, torch.Tensor | list[int]]

# Rows converted to Arrow at a time; with num_proc > 1 also the unit of work sent to a worker.
_TOKENIZE_CHUNK_ROWS = 1024

# The dataset a tokenize_dataset_parallel worker indexes. Only _init_tokenize_worker sets it, inside
# a forked worker, so the parent's module state never changes. The pool forks, so each worker
# inherits the dataset once instead of unpickling it (tokenizer included) with every task.
_WORKER_DATASET: "torch.utils.data.Dataset | None" = None


def _init_tokenize_worker(dataset: "torch.utils.data.Dataset") -> None:
    """Pool initializer: keep the dataset a forked worker inherited for its tasks.

    Args:
        dataset: The map-style dataset the parent passed to ``tokenize_dataset_parallel``.
    """
    global _WORKER_DATASET
    # A tokenizer may have used Rayon threads before the fork. Keep encoding serial in
    # workers, as Dataset.map does, without changing the parent's environment.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _WORKER_DATASET = dataset


def _rows_to_table(rows: list[dict]) -> pa.Table:
    """Convert tokenized sample dicts to an Arrow table.

    ``Dataset.from_dict`` picks the column types, so ``input_ids`` becomes int32 and
    ``attention_mask`` int8 whenever the values fit, as ``datasets.Dataset.map`` stores them.

    Args:
        rows: Tokenized samples, each value a list of ints or a mapping. Missing keys
            are represented as nulls rather than dropping fields absent from the first row.

    Returns:
        A table with one row per sample and one column per key.
    """
    keys = dict.fromkeys(key for row in rows for key in row)
    columns = {key: [row.get(key) for row in rows] for key in keys}
    if "channel_id" in columns:
        columns["channel_id"] = [channel_id_or_zero(value) for value in columns["channel_id"]]
    return Dataset.from_dict(columns).data.table


def _tokenize_index_range(bounds: tuple[int, int]) -> pa.Table:
    """Worker task: tokenize ``dataset[i]`` for ``i`` in ``range(*bounds)`` into one Arrow table.

    Args:
        bounds: ``(start, stop)`` indices into the worker's dataset.

    Returns:
        The tokenized rows of that range, in index order.
    """
    start, stop = bounds
    return _rows_to_table([_WORKER_DATASET[i] for i in range(start, stop)])


def tokenize_dataset_parallel(dataset: "torch.utils.data.Dataset | Iterable[dict]", num_proc: int) -> Dataset:
    """Materialize a lazily tokenizing dataset into an Arrow-backed ``Dataset``.

    Iterating a lazily tokenizing dataset (e.g. ``ChatDataset``) tokenizes each sample
    serially in a single process, which dominates the cost of preparing a packed dataset.
    With ``num_proc > 1``, worker processes call the dataset's own ``__getitem__`` on
    contiguous index ranges and return each range as an Arrow table; with ``num_proc == 1``
    the dataset is iterated in this process, as serial packing does. Either way the rows
    come back in order, in one contiguous Arrow table that :func:`pack_dataset` and
    ``neat_pack_dataset`` consume unchanged.

    Caveats:

    - With ``num_proc > 1``, ``dataset`` must be indexable (``__len__`` + ``__getitem__``)
      and its ``__getitem__`` must be a deterministic pure function of the index. Rows
      are produced in separate processes, so a ``__getitem__`` that consults
      process-global state (RNG-driven augmentation, counters) would diverge from
      serial iteration. The caller in ``PackingConfig`` gates on indexability.
    - Workers are forked: they inherit ``dataset`` without pickling it and must not use
      CUDA. Each tokenized range is pickled back to this process as an Arrow table.
    - Tokenizes the whole dataset, so it does not stop early at ``max_packs``.
    - Runs independently on each data-parallel rank; ``dp_local_ranks * num_proc``
      should not oversubscribe the node's CPUs. Nothing is cached between runs.

    Args:
        dataset: A dataset whose items are tokenized dicts (``input_ids``, ``labels``
            and, optionally, ``loss_mask``), each a ``list[int]``. Must be indexable
            when ``num_proc > 1``.
        num_proc: Number of worker processes used for tokenization; ``1`` tokenizes
            in this process.

    Returns:
        A HuggingFace ``Dataset`` of the tokenized rows in original order, backed by a
        single-chunk Arrow table.
    """
    tables: list[pa.Table] = []
    if num_proc > 1:
        n = len(dataset)
        bounds = [(start, min(start + _TOKENIZE_CHUNK_ROWS, n)) for start in range(0, n, _TOKENIZE_CHUNK_ROWS)]
        # No more workers than chunks; a dataset of a single chunk is tokenized in this process.
        num_proc = min(num_proc, len(bounds))
    if num_proc > 1:
        context = multiprocessing.get_context("fork")
        pool = ProcessPoolExecutor(num_proc, mp_context=context, initializer=_init_tokenize_worker, initargs=(dataset,))
        try:
            tables.extend(pool.map(_tokenize_index_range, bounds))
        finally:
            pool.shutdown(cancel_futures=True)
    else:
        rows = iter(dataset)
        while chunk := list(itertools.islice(rows, _TOKENIZE_CHUNK_ROWS)):
            tables.append(_rows_to_table(chunk))
    if not tables:
        return Dataset.from_list([])
    # One contiguous chunk: Arrow take() on a chunked list column concatenates every chunk on
    # each call, which makes per-pack gathers quadratic in the number of chunks.
    # Chunks can infer null/list<null> from missing values or empty lists, and integer
    # widths can differ. Reconcile these schemas instead of requiring identical inference.
    table = pa.concat_tables(tables, promote_options="permissive").combine_chunks()
    del tables
    # An explicit fingerprint: without one, Dataset() pickles and hashes the whole in-memory table,
    # a transient of about three times its size.
    return Dataset(table, fingerprint=generate_random_fingerprint())


# based on https://github.com/pytorch/torchtune/blob/v0.6.1/torchtune/datasets/_packed.py#L17


def _fill_labels_with_cross_entropy_ignore_idx(labels: list[int], loss_mask: list[int]) -> list[int]:
    for i, mask in enumerate(loss_mask):
        if mask == 0:
            labels[i] = CROSS_ENTROPY_IGNORE_IDX
    return labels


def _pad_pack(
    pack: PACK_TYPE,
    padding_idx: int,
    packed_sequence_size: int,
    cross_entropy_ignore_idx: int = CROSS_ENTROPY_IGNORE_IDX,
    cp_size: int = 1,
    pad_to_multiple_of: int = 1,
) -> PACK_TYPE:
    """Pad an aligned pack to its fixed token budget.

    Args:
        pack: Token tensors input_ids, labels and position_ids [tokens], plus
            real document lengths seq_lens [documents].
        padding_idx: Input padding token.
        packed_sequence_size: Physical token budget, including alignment padding.
        cross_entropy_ignore_idx: Label value excluded from loss.
        cp_size: CP geometry used by generic THD packing.
        pad_to_multiple_of: Additional per-document alignment independent of CP.

    Returns:
        Tensor mapping with token fields [packed_sequence_size], real seq_lens
        and physical seq_lens_padded [documents]. Trailing padding belongs to the
        final span; real document lengths are unchanged.
    """
    # Pad tokens
    num_padding_tokens = packed_sequence_size - len(pack["input_ids"])
    padded_tokens = F.pad(
        pack["input_ids"],
        (0, num_padding_tokens),
        value=padding_idx,
    )

    # Pad labels
    padded_labels = F.pad(
        pack["labels"],
        (0, packed_sequence_size - len(pack["labels"])),
        value=cross_entropy_ignore_idx,
    )

    # seq_lens contains original sequence lengths
    original_seq_lens = pack["seq_lens"].clone()

    # seq_lens_padded: apply CP padding to each sequence, then add pack padding to last
    cp_divisibility_factor = math.lcm(2 * cp_size if cp_size > 1 else 1, pad_to_multiple_of)
    if cp_divisibility_factor > 1:
        # Apply CP padding to each sequence length
        cp_padded_lens = []
        for seq_len in pack["seq_lens"]:
            cp_padded_len = ((seq_len + cp_divisibility_factor - 1) // cp_divisibility_factor) * cp_divisibility_factor
            cp_padded_lens.append(cp_padded_len)

        # Convert to tensor
        padded_seq_lens = torch.tensor(cp_padded_lens, dtype=pack["seq_lens"].dtype, device=pack["seq_lens"].device)

        # Add pack-level padding to the last sequence
        if num_padding_tokens > 0 and len(padded_seq_lens) > 0:
            padded_seq_lens[-1] = padded_seq_lens[-1] + num_padding_tokens
    else:
        # No CP padding, just add pack-level padding to last sequence
        if num_padding_tokens > 0 and len(pack["seq_lens"]) > 0:
            padded_seq_lens = pack["seq_lens"].clone()
            padded_seq_lens[-1] = padded_seq_lens[-1] + num_padding_tokens
        else:
            padded_seq_lens = pack["seq_lens"].clone()

    # Pad position_ids continuing the sequence from last value
    # in position_ids
    # e.g. [0 1 2] -> [0 1 2 3 4 5] for packed_sequence_size = 6
    num_range = torch.arange(
        pack["position_ids"][-1] + 1,
        pack["position_ids"][-1] + packed_sequence_size - len(pack["position_ids"]) + 1,
    )
    # Clamp to packed_sequence_size - 1 to avoid out of bounds error
    clamped_num_range = torch.clamp(num_range, 0, packed_sequence_size - 1)
    padded_position_ids = torch.cat([pack["position_ids"], clamped_num_range])

    padded_pack = {
        "input_ids": padded_tokens,
        "labels": padded_labels,
        "position_ids": padded_position_ids,
        "seq_lens": original_seq_lens,
        "seq_lens_padded": padded_seq_lens,
    }
    if "channel_ids" in pack:
        padded_pack["channel_ids"] = torch.as_tensor(pack["channel_ids"], dtype=torch.long).clone()

    return padded_pack


def _convert_to_tensors(pack: PACK_TYPE) -> PACK_TYPE:
    """
    Converts a pack into tensors. Pack comes in as a dict of lists and is converted to tensors.
    """
    tensor_pack = {
        "input_ids": torch.tensor(pack["input_ids"], dtype=torch.long),
        "labels": torch.tensor(pack["labels"], dtype=torch.long),
        "position_ids": torch.tensor(pack["position_ids"], dtype=torch.long),
        "seq_lens": torch.tensor(pack["seq_lens"], dtype=torch.long),
    }
    if "channel_ids" in pack:
        tensor_pack["channel_ids"] = torch.tensor(pack["channel_ids"], dtype=torch.long)
    return tensor_pack


def _tensorize_and_pad_pack(
    pack: PACK_TYPE,
    padding_idx: int,
    packed_sequence_size: int,
    cross_entropy_ignore_idx: int = CROSS_ENTROPY_IGNORE_IDX,
    cp_size: int = 1,
    pad_to_multiple_of: int = 1,
) -> PACK_TYPE:
    """Tensorize and pad one pack using the layout documented by _pad_pack.

    Args:
        pack: Lists of token fields [tokens] and document lengths [documents].
        padding_idx: Input padding token.
        packed_sequence_size: Fixed physical token budget.
        cross_entropy_ignore_idx: Padding label.
        cp_size: Generic THD context-parallel size.
        pad_to_multiple_of: Additional document alignment.

    Returns:
        Tensor mapping with token fields [packed_sequence_size] and lengths [documents].
    """
    pack = _convert_to_tensors(pack)
    pack = _pad_pack(
        pack,
        padding_idx=padding_idx,
        packed_sequence_size=packed_sequence_size,
        cross_entropy_ignore_idx=cross_entropy_ignore_idx,
        cp_size=cp_size,
        pad_to_multiple_of=pad_to_multiple_of,
    )
    return pack


def _should_stop_packing(max_packs: int, packs: list[PACK_TYPE]) -> bool:
    """
    If max packs is set, stop packing when we reach that number.
    """
    if max_packs is not None and len(packs) == max_packs:
        return True
    return False


def _split_and_add_pack(
    current_pack: PACK_TYPE,
    packs: list[PACK_TYPE],
    previous_sample_boundary: int,
    packed_sequence_size: int,
    padding_idx: int,
    cross_entropy_ignore_idx=CROSS_ENTROPY_IGNORE_IDX,
    cp_size: int = 1,
    pad_to_multiple_of: int = 1,
) -> PACK_TYPE:
    """Finalize complete documents and carry the last document into the next pack.

    Args:
        current_pack: Lists of tokens [tokens] and real lengths [documents].
        packs: Output list receiving one tensorized, padded pack.
        previous_sample_boundary: Physical token offset before the last document.
        packed_sequence_size: Fixed physical token budget, including alignment.
        padding_idx: Input padding token.
        cross_entropy_ignore_idx: Padding label.
        cp_size: Generic THD context-parallel size.
        pad_to_multiple_of: Additional document alignment.

    Returns:
        List-valued token fields and lengths for the remaining document, preserving order.
    """
    pack = {
        "input_ids": current_pack["input_ids"][:previous_sample_boundary],
        "labels": current_pack["labels"][:previous_sample_boundary],
        "position_ids": current_pack["position_ids"][:previous_sample_boundary],
        "seq_lens": current_pack["seq_lens"][:-1],
    }
    if "channel_ids" in current_pack:
        pack["channel_ids"] = current_pack["channel_ids"][:-1]

    # Process and add the pack
    packs.append(
        _tensorize_and_pad_pack(
            pack,
            padding_idx=padding_idx,
            packed_sequence_size=packed_sequence_size,
            cross_entropy_ignore_idx=cross_entropy_ignore_idx,
            cp_size=cp_size,
            pad_to_multiple_of=pad_to_multiple_of,
        )
    )

    # Return the length of the last sample in the current pack
    next_seq_len = current_pack["seq_lens"][-1]

    output_dict = {
        "input_ids": current_pack["input_ids"][previous_sample_boundary:],
        "labels": current_pack["labels"][previous_sample_boundary:],
        "position_ids": current_pack["position_ids"][previous_sample_boundary:],
        "seq_lens": [next_seq_len],
    }
    if "channel_ids" in current_pack:
        output_dict["channel_ids"] = current_pack["channel_ids"][-1:]
    return output_dict


def pack_dataset(
    dataset: torch.utils.data.Dataset | Dataset | DatasetDict | list[dict[str, list[int]]],
    split: str | None,
    packed_sequence_size: int,
    max_packs: int | None = None,
    padding_idx: int = 0,
    drop_long_samples: bool = True,
    cp_size: int = 1,
    *,
    pad_to_multiple_of: int = 1,
) -> Dataset:
    """
    Pack the dataset to defined length.

    In particular, it will iterate through the dataset. Use a buffer to hold samples until
    packed_sequence_size, then append the buffer to packs as a single "packed" sample.
    Continue until max_packs or end of dataset.

    Args:
        dataset: Actual dataset (can be 'train', 'val' or 'test')
        split (str): Whether the dataset is 'train', 'val' or 'test'
        packed_sequence_size (int): Number of tokens in a pack
        max_packs (int): Maximum number of packs. Default: None
        drop_long_samples (bool): If True, drop samples whose length, including alignment padding, is longer
            than packed_sequence_size. Otherwise such a sample raises ValueError.
        cp_size (int): Context parallel size. When > 1, each sequence will be padded to be
            divisible by 2*cp_size for context parallel processing. Default: 1 (no CP).
        pad_to_multiple_of (int): Align each document's physical span to this many tokens,
            including this padding in the pack budget. Real lengths and shifted labels are preserved.
            Default: 1. This alignment is independent of context-parallel size.

    Returns:
        Arrow dataset of fixed-length input_ids, already-shifted labels and position_ids
        [packed_sequence_size], plus real seq_lens and physical seq_lens_padded [documents]
        per row. Position IDs restart for each document; padded labels equal -100.
    """
    packs: list[PACK_TYPE] = []
    if isinstance(dataset, DatasetDict):
        if split in dataset:
            dataset = dataset[split]
        else:
            logger.warning(f"Dataset {split} not found. Using entire dataset.")

    # Buffer to hold samples until they are long enough to be added to packs
    current_pack = {
        "input_ids": [],
        "labels": [],
        "position_ids": [],
        "seq_lens": [],
    }
    previous_sample_boundary: int = 0
    logged_drop_long_samples = False

    # Calculate CP divisibility factor
    if pad_to_multiple_of < 1 or packed_sequence_size % pad_to_multiple_of:
        raise ValueError("packed_sequence_size must be divisible by positive pad_to_multiple_of")
    cp_divisibility_factor = math.lcm(2 * cp_size if cp_size > 1 else 1, pad_to_multiple_of)

    for sample in dataset:
        input_ids, labels = sample["input_ids"], sample["labels"]
        if loss_mask := sample.pop("loss_mask", None):
            labels = _fill_labels_with_cross_entropy_ignore_idx(labels, loss_mask)
        # If the dataset outputs samples that are larger than the specified
        # packed_sequence_size and we're unable to split it, user needs to modify
        # one of the two parameters
        seq_len = len(input_ids)
        # Alignment padding counts toward the pack budget, so measure the padded length.
        cp_padded_len = ((seq_len + cp_divisibility_factor - 1) // cp_divisibility_factor) * cp_divisibility_factor
        if drop_long_samples and cp_padded_len > packed_sequence_size:
            if not logged_drop_long_samples:
                logged_drop_long_samples = True
                logger.info(f"Dataset has sampels longer than {packed_sequence_size}, will be skipped")
            continue

        if cp_padded_len > packed_sequence_size:
            raise ValueError(
                f"Dataset sample is too long ({cp_padded_len} > {packed_sequence_size}). "
                "Please increase `packed_sequence_size`.",
            )

        # Apply CP padding if needed
        if cp_divisibility_factor > 1:
            # Pad sequence to be divisible by 2*cp_size
            cp_padding_amount = cp_padded_len - seq_len

            if cp_padding_amount > 0:
                # Add padding tokens
                input_ids = input_ids + [padding_idx] * cp_padding_amount
                labels = labels + [CROSS_ENTROPY_IGNORE_IDX] * cp_padding_amount

        # Update the current pack
        # "position_ids" is the pos ids, "seq_lens" is the len of each seq within the pack
        current_pack["input_ids"] += input_ids
        current_pack["labels"] += labels
        # Position IDs should continue for the actual length (including CP padding)
        current_pack["position_ids"] += [x % packed_sequence_size for x in range(len(input_ids))]
        # Always store original length in seq_lens
        current_pack["seq_lens"] += [seq_len]
        # The first channel can appear after several completed packs. Backfill
        # once, keeping the original schema when no sample has channel metadata.
        if "channel_id" in sample and "channel_ids" not in current_pack:
            for previous in packs:
                previous["channel_ids"] = torch.zeros(len(previous["seq_lens"]), dtype=torch.long)
            current_pack["channel_ids"] = [0] * (len(current_pack["seq_lens"]) - 1)
        if "channel_ids" in current_pack:
            current_pack["channel_ids"].append(channel_id_or_zero(sample.get("channel_id")))

        # If the current pack is over the packed_sequence_size, add it to packs and
        # retain any truncated or bumped samples for next pack
        while len(current_pack["input_ids"]) > packed_sequence_size and not _should_stop_packing(max_packs, packs):
            current_pack = _split_and_add_pack(
                current_pack,
                packs=packs,
                previous_sample_boundary=previous_sample_boundary,
                packed_sequence_size=packed_sequence_size,
                padding_idx=padding_idx,
                cross_entropy_ignore_idx=CROSS_ENTROPY_IGNORE_IDX,
                cp_size=cp_size,
                pad_to_multiple_of=pad_to_multiple_of,
            )

        # Keep track of previous sample boundary
        previous_sample_boundary = len(current_pack["input_ids"])

        if _should_stop_packing(max_packs, packs):
            break

    # Handle the last pack if there's leftover and we haven't filled up the max packs
    if len(current_pack["input_ids"]) > 0 and (max_packs is None or len(packs) < max_packs):
        # No need to handle splitting at this point so we can just add the current pack
        packs.append(
            _tensorize_and_pad_pack(
                current_pack,
                padding_idx=padding_idx,
                packed_sequence_size=packed_sequence_size,
                cross_entropy_ignore_idx=CROSS_ENTROPY_IGNORE_IDX,
                cp_size=cp_size,
                pad_to_multiple_of=pad_to_multiple_of,
            )
        )

    # After packing all samples, convert packs to a Dataset object
    logger.info("Total number of packs created: {}".format(len(packs)))
    if not packs:
        raise ValueError(
            f"No packs were produced: every sample was longer than packed_sequence_size={packed_sequence_size} "
            "and was dropped (drop_long_samples=True), or the input dataset was empty. "
            "Increase `packed_sequence_size` or provide samples that fit."
        )
    return Dataset.from_dict({key: [pack[key] for pack in packs] for key in packs[0].keys()})


def create_block_causal_mask(seq_lens: list[torch.Tensor]) -> torch.Tensor:
    """
    Creates causal mask block for specified lengths.

    In particular, given a batch tensor of seq lens defining the lengths of samples in each pack,
    Construct a 2D block causal mask for each pack in the batch. For example, if
    a single sample's seq_lens is [3, 2, 1], the mask would be::
        mask = [
            [1, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 1, 1, 0],
            [0, 0, 0, 0, 0, 1],
        ]

    Args:
        seq_lens (List[torch.Tensor]): Sequence lengths of samples in each pack in the batch,
            shape (batch_size, n), where n is the max number of sequences in a pack and can vary
            across packs.

    Returns:
        Tensor: Block causal mask of shape (batch_size, packed_sequence_size, packed_sequence_size).
    """
    batch_block_attn_masks = []
    batch_size = len(seq_lens)
    for sample_idx in range(batch_size):
        block_attn_masks = [
            torch.tril(
                torch.ones(
                    seq_len,
                    seq_len,
                    dtype=torch.bool,
                ),
            )
            for i, seq_len in enumerate(seq_lens[sample_idx])
        ]

        batch_block_attn_masks.append(torch.block_diag(*block_attn_masks))
    # Transformers expects the attn_mask to be 4d [bs, 1, packed_sequence_size, packed_sequence_size], hence adding
    # singleton (size 1) dimension at position 1.
    return torch.stack(batch_block_attn_masks).unsqueeze(1)


def packed_block_causal_mask(seq_lens: list[torch.Tensor]):
    """
    Create a 2D block causal document mask for a batch of packed sequences.

    Args:
        seq_lens (List[torch.Tensor]): Sequence lengths of samples in each pack in the batch,
            shape (batch_size, n), where n is the max number of sequences in a pack and can vary
            across packs.

    Returns:
        _MaskType: BlockMask or Tensor if torch version < 2.5.0.
    """
    return create_block_causal_mask(seq_lens=seq_lens)


def build_block_causal_additive_mask(
    seq_lens: torch.Tensor,
    *,
    seq_length: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Build a ``[B, 1, T, T]`` additive block-causal mask directly on ``device``.

    In-document causal attention is allowed (``0``); cross-document and padding
    positions are ``finfo(dtype).min``. ``seq_lens`` is the ``[B, max_docs]``
    0-padded per-document length tensor; each row's non-zero entries sum to
    ``seq_length`` (trailing pad folded into the final document).

    Raises ``ValueError`` if ``seq_lens`` is not 2D or any row does not sum to
    ``seq_length`` -- a malformed row would otherwise silently misbucket the
    boundary ``cumsum`` (e.g. isolating the final token into a phantom document)
    and train the draft on wrong-context supervision with no error. This mirrors
    the fail-loud sum check the FlashAttention varlen path already performs in
    ``_seq_lens_to_cu_seqlens``.
    """
    if seq_lens.dim() != 2:
        raise ValueError(
            f"build_block_causal_additive_mask expects a 2D [B, max_docs] seq_lens tensor, "
            f"got shape {tuple(seq_lens.shape)}."
        )
    row_sums = seq_lens.sum(dim=1)
    if not bool(torch.all(row_sums == seq_length)):
        raise ValueError(
            f"Packed seq_lens rows must each sum to seq_length={seq_length} (trailing pad folded "
            f"into the last document), got row sums {row_sums.tolist()}."
        )
    min_value = torch.finfo(dtype).min
    seq_lens = seq_lens.to(device)
    positions = torch.arange(seq_length, device=device)
    # Per-position document id: the count of document boundaries at or before the
    # position. 0-length padding entries leave the cumulative boundary unchanged,
    # so they never split a real document. ``[B, T]``.
    boundaries = seq_lens.cumsum(dim=1)  # [B, max_docs]
    doc_id = (boundaries.unsqueeze(1) <= positions.view(1, -1, 1)).sum(dim=2)  # [B, T]
    same_doc = doc_id.unsqueeze(2) == doc_id.unsqueeze(1)  # [B, T, T]
    causal = torch.tril(torch.ones(seq_length, seq_length, dtype=torch.bool, device=device))
    # In-document lower-triangular attention is allowed; everything else is masked.
    allowed = same_doc & causal
    mask = torch.where(allowed, torch.zeros((), dtype=dtype, device=device), min_value)
    return mask.unsqueeze(1)
