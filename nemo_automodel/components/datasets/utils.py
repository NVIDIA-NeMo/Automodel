# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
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

import math
from numbers import Integral
from typing import Any

import numpy as np
import torch

from nemo_automodel.components.datasets.packing import (
    DEFAULT_PACKED_SEQUENCE_CONTRACT,
    PackedSequenceContract,
    build_packed_sequence_metadata,
    resolve_packing_contract,
)


def batchify(tensor, default_tensor_cls=torch.LongTensor):
    """
    Ensures that the input tensor has at least two dimensions by adding an extra batch dimension if necessary.

    Args:
        tensor (torch.Tensor): The input tensor to be batchified.

    Returns:
        torch.Tensor:  The tensor with an extra dimension added if it was originally 1-dimensional.
        Otherwise, the tensor is returned as-is.

    Warning:
        A 1-D tensor is unsqueezed **in place** and returned as the same object, so the
        caller's tensor is reshaped from ``[S]`` to ``[1, S]`` as a side effect. Do not
        pass a tensor owned by someone else -- add the batch axis with ``unsqueeze(0)``
        instead.
    """
    if not isinstance(tensor, torch.Tensor):
        tensor = default_tensor_cls(tensor)
    if tensor.ndim == 1:
        return tensor.unsqueeze_(0)
    return tensor


def extract_key_from_dicts(batch, key):
    """
    Extracts the value of the given key from each dictionary in a list of dictionaries.

    Args:
        batch (List[dict]): A list of dictionaries.
        key (str): The key whose values are to be extracted from each dictionary.

    Returns:
        List: A list of values associated with the specified key, in the same order as
        the dictionaries in the input batch.
    """
    return list(map(lambda x: x[key], batch))


def is_scalar_field(value) -> bool:
    """Return whether a batch field holds one scalar per example.

    Blended pretraining datasets attach per-sample provenance (``dataset_id``)
    as a bare numpy/Python scalar alongside sequence-valued fields. Such a field
    must be stacked to ``[B]``, not padded as a ragged sequence -- ``len()`` of a
    numpy scalar raises ``TypeError``.
    """
    if isinstance(value, torch.Tensor):
        return value.ndim == 0
    if isinstance(value, (str, bytes)):
        return False
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    return getattr(value, "ndim", None) == 0


def pad_within_micro(batch, pad_token_id, pad_seq_len_divisible=None):
    """
    Pads each list in a batch of lists to the same length with a specified token.

    Args:
        batch (List[List[int]]): A batch of sequences (e.g., token IDs), where each sequence
            is a list of integers.
        pad_token_id (int): The token ID to use for padding shorter sequences.
        pad_seq_len_divisible (int): The value to use for padding sequence length so that it is
            divisible by pad_seq_len_divisible.

    Returns:
        List[List[int]]: A batch of sequences where each inner list has been padded with the pad
        token to match the length of the longest sequence in the batch.
    """
    max_len = max(map(len, batch))
    if pad_seq_len_divisible:
        max_len = math.ceil(max_len / pad_seq_len_divisible) * pad_seq_len_divisible
    if pad_token_id is None:
        # if it's none, extend the last token
        pad_token_id = batch[0][-1]
    return [item + [pad_token_id] * (max_len - len(item)) for item in batch]


def find_last_non_pad_token(lst: list[int], value: int) -> int | None:
    """Return the last non-padding index before a trailing padding run."""
    # lst = [optional-value .., non-value, ..., non-value, value, ...]
    # return the index of the last non-value token
    i = len(lst) - 1
    found = False
    while i >= 0:
        if lst[i] == value:
            i -= 1
            found = True
        else:
            if found:
                return i
            else:
                return None
    return None


def get_pad_token_from_key(val: str, pad_token_ids: dict[str, int] | None = None) -> int | None:
    """Return the default pad token id for a batch field name."""
    PAD_TOKEN_IDS = {
        "labels": -100,
        "attention_mask": 0,
        "loss_mask": 0,
        "channel_ids": 0,
        "input_ids": 0,
    }
    if pad_token_ids is None:
        pad_token_ids = {}
    ans = pad_token_ids.get(val, PAD_TOKEN_IDS.get(val, None))
    return ans


def make_attention_mask_from_labels(ids: list[int], ignore_token: int = -100) -> list[int]:
    """Build an attention mask from labels with trailing ignored positions."""
    # if the last token is not an ignore token, then the attention mask is all 1s
    if len(ids) == 0:
        return []
    if ids[-1] != ignore_token:
        ans = [1] * len(ids)
    else:
        # otherwise, find the last non-pad token and set the attention mask to 1s up to that point
        last_non_pad_token_pos = find_last_non_pad_token(ids, ignore_token)
        if last_non_pad_token_pos is None:
            ans = [1] * len(ids)
        else:
            ans = [1] * (last_non_pad_token_pos + 1)
        ans = ans + [0] * (len(ids) - len(ans))
    assert len(ans) == len(ids)
    return ans


def channel_id_or_zero(value: Any) -> int:
    """Keep valid positive integer channel IDs and map malformed values to ``0``.

    Validate before Arrow or tensor construction can promote booleans to integers
    or truncate floats. Zero is safe on padding and fails on supervised tokens
    after all ranks have reduced their counters.

    Args:
        value: Scalar integer or scalar ``int32``/``int64`` tensor of shape ``[]``.

    Returns:
        Positive 1-based channel ID in ``1..2**63 - 1``, or ``0`` if invalid.
    """
    if isinstance(value, torch.Tensor):
        if value.ndim or value.dtype not in (torch.int32, torch.int64):
            return 0
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, Integral):
        return 0
    number = int(value)
    return number if 0 < number < 2**63 else 0


def _channel_row(values: Any) -> list[int]:
    """Validate a single row of per-document channel IDs before padding or indexing.

    Args:
        values: 1-D ``torch.Tensor`` or ``np.ndarray`` of shape ``[num_docs]``,
            or a list/tuple of scalar integer channel IDs.

    Returns:
        List of validated non-negative integer channel IDs (``[0]`` if malformed).
    """
    if isinstance(values, (torch.Tensor, np.ndarray)) and values.ndim != 1:
        return [0]
    if not isinstance(values, (list, tuple, torch.Tensor, np.ndarray)):
        return [0]
    return [channel_id_or_zero(item) for item in values]


def default_collater(
    batch: list[dict[str, list[int] | torch.Tensor]],
    pad_seq_len_divisible: int | None = None,
    *,
    omit_empty_padding_mask: bool = False,
) -> dict[str, torch.Tensor]:
    """
    Default batch collator that handles padding and batching.

    Sequence-list fields are padded and stacked. Pre-batched tensor fields are concatenated along their first
    axis, preserving all trailing axes, dtype, and device.

    Args:
        batch: Local examples. A list-valued field has shape ``[S_i]`` for example ``i``, where ``S_i`` is its
            sequence length, and becomes ``[B, S]`` after padding, where ``B`` is the number of examples and
            ``S`` is the padded maximum. A tensor-valued field is already batched as ``[B_i, ...]`` with
            arbitrary trailing axes and becomes ``[sum_i(B_i), ...]``. The optional
            ``___PAD_TOKEN_IDS___`` entry of the first example maps field names to pad values and is not
            part of the output. The input examples and their tensors are left unmodified.
        pad_seq_len_divisible: If set, round padded ``S`` up to a multiple of this value.
        omit_empty_padding_mask: Omit ``padding_mask`` when it excludes no tokens. This opt-in check
            runs during collation, normally on CPU, so models can use their implicit unpadded-input
            path without a device synchronization in every forward. Masks containing padding remain.

    Returns:
        Mapping of fields to tensors. List-valued inputs become ``torch.int64`` tensors shaped ``[B, S]``;
        tensor-valued inputs preserve dtype/device and trailing layout. When ``attention_mask`` or
        ``input_ids`` is present with shape ``[B, S]``, ``padding_mask`` is a boolean ``[B, S]`` tensor,
        unless ``omit_empty_padding_mask`` is enabled and the mask is entirely false.
    """
    # Read, never pop: datasets such as LazyMappedDataset hand back the same dicts in the next epoch.
    pad_token_ids = batch[0].get("___PAD_TOKEN_IDS___")
    # ans contains a dict with:
    # key: str (e.g., "input_ids", "attention_mask", "labels", "loss_mask")
    # value: list[list[int]] (e.g., [[1, 2, 3], [4, 5, 6]])
    ans = {}
    scalar_keys = set()
    # A custom dataset may omit channel metadata on the first sample.
    keys = list(batch[0])
    for field in ("channel_id", "channel_ids"):
        if field not in batch[0] and any(field in row for row in batch[1:]):
            keys.append(field)
    for key in keys:
        if key == "___PAD_TOKEN_IDS___":
            continue
        if key in ("channel_id", "channel_ids"):
            values = [row.get(key) for row in batch]
            if all(isinstance(v, torch.Tensor) and v.ndim > 0 for v in values):
                # Validate before cat can promote a boolean tensor to an integer one.
                values = [
                    v if v.dtype in (torch.int32, torch.int64) else torch.zeros_like(v, dtype=torch.long)
                    for v in values
                ]
                if key == "channel_id" and all(v.ndim == 1 for v in values):
                    # Each vector already indexes the rows of one prebatched record.
                    # Keep the concatenated IDs flat through the final batchify pass.
                    # A short vector must not shift IDs across record boundaries
                    # when another record happens to supply extra IDs.
                    for i, (row, vector) in enumerate(zip(batch, values, strict=True)):
                        labels = row.get("labels")
                        if isinstance(labels, torch.Tensor):
                            size = labels.shape[0] if labels.ndim > 1 else 1
                            if vector.numel() != size:
                                values[i] = vector.new_zeros(size)
                    ans[key] = torch.cat(values)
                    scalar_keys.add(key)
                    continue
            elif key == "channel_id":
                values = [channel_id_or_zero(v) for v in values]
            else:
                values = [_channel_row(row) for row in values]
        else:
            values = extract_key_from_dicts(batch, key)
        if all(isinstance(v, torch.Tensor) and v.ndim > 0 for v in values):
            # Pre-batched fields: each value is a [batch_size, seq_len] tensor; concatenate along the
            # batch dim rather than treating it as a ragged list[int] to be padded.
            # These tensors belong to the caller's examples, so add the batch axis
            # out-of-place: ``batchify`` unsqueezes 1-D input in place, which would
            # reshape the dataset's own sample from [S] to [1, S] as a side effect.
            ans[key] = torch.cat([v.unsqueeze(0) if v.ndim == 1 else v for v in values], dim=0)
        elif all(is_scalar_field(v) for v in values):
            # One scalar per example (e.g. dataset_id from a blended dataset):
            # stack to [B]. Padding this as a ragged sequence raises, and
            # batchify would turn [B] into [1, B].
            ans[key] = torch.as_tensor(np.asarray(values))
            scalar_keys.add(key)
        else:
            ans[key] = pad_within_micro(
                values,
                get_pad_token_from_key(key, pad_token_ids),
                pad_seq_len_divisible,
            )

    # convert to tensors (already-tensor fields are passed through batchify unchanged)
    result = {
        k: v if k in scalar_keys else batchify(v if isinstance(v, torch.Tensor) else torch.LongTensor(v))
        for k, v in ans.items()
    }

    # Add padding_mask. Prefer the real attention_mask: matching the pad token *value*
    # (input_ids == pad_token_id) misclassifies real tokens as padding whenever pad_token_id
    # collides with a content token (e.g. pad_token_id == eos_token_id), which masks real
    # eos/separator tokens out of the MoE experts -> near-random outputs on chat data.
    if "attention_mask" in result:
        result["padding_mask"] = ~result["attention_mask"].bool()
    elif "input_ids" in result:
        input_ids_pad_token = get_pad_token_from_key("input_ids", pad_token_ids) or 0
        result["padding_mask"] = (result["input_ids"] == input_ids_pad_token).bool()

    padding_mask = result.get("padding_mask")
    if omit_empty_padding_mask and padding_mask is not None and not padding_mask.any():
        del result["padding_mask"]

    return result


def packed_sequence_thd_collater(batch):
    """
    Collater for packed sequences in THD (total, hidden, depth) format.

    This collater is designed for THD format, where multiple variable-length
    sequences are concatenated with/without padding tokens between them. The THD format represents
    sequences as (total_tokens, hidden_dim, depth) where total_tokens is the sum of all sequence
    lengths in the batch.

    Unlike traditional padding-based approaches (BSHD/SBHD formats), this THD format:
    - Concatenates sequences directly: [a a a b b c c c c]
    - Uses seq_lens to identify sequence boundaries for attention computation
    - Supports optional identifier or padding tokens between sequences via seq_lens_padded

    This collater supports both pipeline parallelism (PP) and non-PP use cases by:
    - Stacking token-level tensors (input_ids, labels, position_ids) along batch dimension
    - Padding and stacking seq_lens and seq_lens_padded with sentinel value -1000
    - Including 'qkv_format': 'thd' in the output to indicate THD format

    When batch items lack packed-sequence metadata (seq_lens, seq_lens_padded, position_ids),
    such as samples from ChatDataset, this collater synthesizes the missing fields so that each
    sample is treated as a single-sequence "pack". Variable-length sequences are padded to the
    longest length in the batch. This enables using THD format with TE context parallelism
    without requiring the dataset to perform actual sequence packing.

    Args:
        batch (List[dict]): A list of dictionaries, where each dictionary represents one example.

            For pre-packed data, each dictionary should contain:
            - 'input_ids': List[int] - Token IDs for all packed sequences (must be same length across batch)
            - 'labels': List[int] - Labels for all packed sequences (must be same length across batch)
            - 'position_ids': List[int] - Position IDs for all tokens (must be same length across batch)
            - 'seq_lens': List[int] - Actual sequence lengths for each packed sequence
            - 'seq_lens_padded': List[int] - Sequence lengths including identifier/padding tokens

            For non-packed data (e.g. ChatDataset), each dictionary needs only:
            - 'input_ids': List[int] - Token IDs (variable length across batch)
            - 'labels': List[int] - Labels (same length as input_ids)
            - 'attention_mask': List[int] - (optional) 1 for real tokens, 0 for padding

            Example batch with 2 packed examples, both with 6 total tokens:
            [
                {
                    'input_ids': [1, 2, 3, 99, 4, 5],  # Two sequences: [1,2,3] and [4,5] with sep token 99
                    'labels': [1, 2, 3, -100, 4, 5],
                    'position_ids': [0, 1, 2, 0, 0, 1],
                    'seq_lens': [3, 2],  # Actual sequence lengths (excluding separator)
                    'seq_lens_padded': [4, 2]  # Including separator token
                },
                {
                    'input_ids': [6, 7, 99, 8, 9, 10],  # Two sequences with separator
                    'labels': [6, 7, -100, 8, 9, 10],
                    'position_ids': [0, 1, 0, 0, 1, 2],
                    'seq_lens': [2, 3],
                    'seq_lens_padded': [3, 3]
                }
            ]

    Returns:
        dict: A dictionary with batched tensors:
            - 'input_ids': tensor of shape [batch_size, seq_len] - stacked token sequences
            - 'labels': tensor of shape [batch_size, seq_len] - stacked labels
            - 'position_ids': tensor of shape [batch_size, seq_len] - stacked position IDs
            - 'seq_lens': tensor of shape [batch_size, max_num_packs] - padded sequence lengths
            - 'seq_lens_padded': tensor of shape [batch_size, max_num_packs] - padded lengths with separators
            - 'qkv_format': str - Always 'thd' to indicate THD format

        Note: seq_lens and seq_lens_padded are padded with -1000 to handle variable number of
        packed sequences per example. These sentinel values should be filtered out before use.
    """
    if len(batch) == 0:
        return {}

    # Datasets such as LazyMappedDataset cache their samples and hand back the same dicts on
    # every visit, so the collater reads the samples and never edits them: the next epoch
    # groups them with other samples and must see the original fields.
    pad_token_ids = batch[0].get("___PAD_TOKEN_IDS___")

    # If batch items lack packed-sequence metadata (e.g. from ChatDataset),
    # synthesize seq_lens, seq_lens_padded, and position_ids so that each
    # sample is treated as a single-sequence "pack".
    if "seq_lens" not in batch[0]:
        input_ids_pad = get_pad_token_from_key("input_ids", pad_token_ids) or 0
        max_len = max(len(item["input_ids"]) for item in batch)

        unpacked = []
        for item in batch:
            cur_len = len(item["input_ids"])
            actual_len = sum(item["attention_mask"]) if "attention_mask" in item else cur_len
            pad_amount = max_len - cur_len
            input_ids, labels = item["input_ids"], item["labels"]
            if pad_amount > 0:
                input_ids = list(input_ids) + [input_ids_pad] * pad_amount
                labels = list(labels) + [-100] * pad_amount
            entry = {
                "input_ids": input_ids,
                "labels": labels,
                # seq_lens_padded must cover the full padded length so that
                # cu_seqlens_padded[-1] == total_tokens in the downstream THD pipeline.
                "seq_lens": [actual_len],
                "seq_lens_padded": [max_len],
                "position_ids": list(range(max_len)),
            }
            if "channel_id" in item:
                entry["channel_ids"] = [item["channel_id"]]
            unpacked.append(entry)
        batch = unpacked

    tokens = batchify(torch.stack([torch.tensor(x["input_ids"]) for x in batch]))
    labels = batchify(torch.stack([torch.tensor(x["labels"]) for x in batch]))
    position_ids = batchify(torch.stack([torch.tensor(x["position_ids"]) for x in batch]))

    seq_lens = batchify(torch.LongTensor(pad_within_micro([x["seq_lens"] for x in batch], -1000)))
    seq_lens_padded = batchify(torch.LongTensor(pad_within_micro([x["seq_lens_padded"] for x in batch], -1000)))

    out = {
        "input_ids": tokens,
        "labels": labels,
        "position_ids": position_ids,
        "seq_lens": seq_lens,
        "seq_lens_padded": seq_lens_padded,
        "qkv_format": "thd",
    }
    if any("channel_ids" in row for row in batch):
        channels = [_channel_row(row.get("channel_ids", [0] * len(row["seq_lens"]))) for row in batch]
        out["channel_ids"] = batchify(torch.LongTensor(pad_within_micro(channels, 0)))
    return out


def pack_features_for_thd(features: list[dict], *, ignore_index: int = -100) -> dict:
    """Concatenate loose single-sequence features into one pre-packed THD record.

    Each input feature holds one unpadded variable-length sequence
    (``input_ids`` and optionally ``labels``). The output is a single record in
    the pre-packed schema :func:`packed_sequence_thd_collater` accepts: flat
    ``input_ids``/``labels``, ``position_ids`` restarting at every sequence
    boundary, and per-sequence ``seq_lens``/``seq_lens_padded`` (no separator
    tokens, so the two are equal).

    Deciding *which* sequences share a pack is the caller's job (the sampler,
    or an RL framework's microbatcher); this helper only executes the
    concatenation.

    Args:
        features: per-example dicts with ``input_ids`` and optional ``labels``
            (``list[int]`` or 1-D tensors). An example without ``labels``
            contributes ``ignore_index`` at every position (no loss).
        ignore_index: label fill value for examples without labels.

    Returns:
        One pre-packed feature record (plain lists), suitable as a batch item
        for :func:`packed_sequence_thd_collater`.
    """
    if not features:
        raise ValueError("pack_features_for_thd requires at least one feature")
    input_ids: list[int] = []
    labels: list[int] = []
    position_ids: list[int] = []
    seq_lens: list[int] = []
    for feature in features:
        ids = list(feature["input_ids"])
        if not ids:
            raise ValueError("cannot pack an empty sequence")
        example_labels = list(feature["labels"]) if "labels" in feature else [ignore_index] * len(ids)
        if len(example_labels) != len(ids):
            raise ValueError(f"labels length {len(example_labels)} does not match input_ids length {len(ids)}")
        input_ids.extend(ids)
        labels.extend(example_labels)
        position_ids.extend(range(len(ids)))
        seq_lens.append(len(ids))
    return {
        "input_ids": input_ids,
        "labels": labels,
        "position_ids": position_ids,
        "seq_lens": seq_lens,
        "seq_lens_padded": list(seq_lens),
    }


def packed_sequence_thd_collater_vlm(examples, processor=None, **kwargs):
    """THD collater adapter for the VLM recipe's ``(examples, processor)`` call convention.

    ``recipes/vlm/finetune.py:build_dataloader`` invokes the configured collate as
    ``collate_cfg.instantiate(examples=examples, processor=processor)``, whereas
    :func:`packed_sequence_thd_collater` takes only ``batch``. This thin adapter accepts
    (and ignores) ``processor`` and any extra kwargs so pre-tokenized ``ChatDataset``
    samples can use THD / context-parallel batching inside the VLM recipe.

    Args:
        examples: Batch of samples, forwarded to :func:`packed_sequence_thd_collater`.
        processor: Unused; accepted only for VLM-recipe call-convention compatibility.

    Returns:
        dict: THD-format batch (see :func:`packed_sequence_thd_collater`).
    """
    return packed_sequence_thd_collater(examples)


def neat_packed_collater(
    batch: list[dict],
    attn_implementation: str | None = None,
    *,
    packing: PackedSequenceContract = DEFAULT_PACKED_SEQUENCE_CONTRACT,
) -> dict:
    """Collater for neat-packed LLM sequences.

    Stacks ``input_ids``, ``labels``, ``position_ids`` and converts the
    indexed ``attention_mask`` to the representation requested by ``packing``.

    ``document_ids`` keeps the indexed 2D mask ``[B, S]`` and
    ``block_causal`` converts the mask to ``[B, 1, S, S]``. Models may
    independently request flat-token metadata through the same contract.
    ``flash_varlen`` keeps CPU ``_packed_seq_ids`` for the hooks installed by
    ``configure_packing`` to convert to HF varlen kwargs at model entry. This
    applies with or without pipeline parallelism. Direct callers using a model
    without those hooks must explicitly convert the IDs with the model contract's
    ``prepare_attention_inputs`` and transfer the resulting public Flash kwargs.

    Args:
        batch: Sample mappings from ``neat_pack_dataset``. Each holds
            ``input_ids``, ``labels``, ``position_ids``, and indexed
            ``attention_mask`` tensors or lists of shape [sequence].
        attn_implementation: Deprecated attention-backend name retained for
            Python-call compatibility during the packing-contract migration.
        packing: Structural model contract selecting the packed mask representation.
            Native mask collation requires a model-derived contract supplying
            the attention conversion; recipes provide it automatically.

    Returns:
        Mapping with ``input_ids``, ``labels``, and ``position_ids`` of shape
        [batch, sequence], plus a boolean ``padding_mask`` of the same shape
        where True marks padding for token routing. ``attention_mask`` has shape
        [batch, sequence] for document IDs or [batch, 1, sequence, sequence]
        for block-causal masking.
        For ``flash_varlen``, neither a mask nor flattened offsets are emitted.
        ``_packed_seq_ids`` [batch, sequence] is always retained, so document
        boundaries split with tokens before model-entry offset construction.
        A contract requiring native packed-sequence metadata additionally adds
        int64 ``packed_token_indices`` of shape [batch, sequence], containing
        row-local token positions and -1 padding; int32 ``cu_seqlens`` of shape
        [batch, max_documents + 1], containing row-local cumulative lengths
        and -1 after each row's last boundary; and a Python int ``max_seqlen``.
        Model entry flattens these into [tokens] indices into batch * sequence
        and [documents + 1] boundaries over the unpadded token stream. These
        are not physical offsets for pre-packed THD buffers.
        When any input pack supplies ``channel_ids``, also emits int64
        ``channel_ids`` of shape [batch, sequence] holding 1-based channel IDs
        on document tokens and 0 on padding or out-of-range document slots.
    """
    packing = resolve_packing_contract(packing, attn_implementation)
    if not batch:
        return {}

    input_ids = batchify(torch.stack([torch.as_tensor(x["input_ids"]) for x in batch]))
    labels = batchify(torch.stack([torch.as_tensor(x["labels"]) for x in batch]))
    position_ids = batchify(torch.stack([torch.as_tensor(x["position_ids"]) for x in batch]))
    attention_mask = batchify(torch.stack([torch.as_tensor(x["attention_mask"]) for x in batch]))
    packed_mask_type = packing.packed_mask_type

    if packed_mask_type not in ("document_ids", "flash_varlen", "block_causal"):
        raise ValueError(f"Unsupported packed_mask_type: {packed_mask_type!r}")
    result = {
        "input_ids": input_ids,
        "labels": labels,
        "position_ids": position_ids,
        # Token routing needs one padding bit per token, independently of the
        # attention backend's document mask or varlen representation.
        "padding_mask": attention_mask == 0,
    }
    # Flat Flash offsets cannot be split along the batch axis; model entry builds them.
    if packed_mask_type != "flash_varlen":
        prepare_attention = packing.prepare_attention_inputs
        if prepare_attention is None:
            raise ValueError("Native packed collation requires a model-derived packing contract")
        result.update(prepare_attention(attention_mask))
    if packing.return_packed_sequence_metadata:
        result.update(build_packed_sequence_metadata(attention_mask))
    # Original boundaries are data, including when a pack contains one document.
    if any("channel_ids" in row for row in batch):
        # Document IDs are one-based and zero denotes padding, including internal THD gaps.
        mapped_channels = []
        for row, doc_ids in zip(batch, attention_mask, strict=True):
            lookup = torch.tensor([0, *_channel_row(row.get("channel_ids"))], dtype=torch.long)
            indices = doc_ids.long()
            safe_indices = indices.masked_fill((indices < 0) | (indices >= lookup.numel()), 0)
            mapped_channels.append(lookup[safe_indices])
        result["channel_ids"] = torch.stack(mapped_channels)
    result["_packed_seq_ids"] = attention_mask
    return result


def thd_packs_batched_collater(
    batch: list[dict[str, list[int]]],
    packing: PackedSequenceContract = DEFAULT_PACKED_SEQUENCE_CONTRACT,
) -> dict[str, torch.Tensor | int]:
    """Collate THD packs into the batched format of :func:`neat_packed_collater`.

    Args:
        batch: Packs from ``pack_dataset``. Each holds ``input_ids``, ``labels`` and ``position_ids`` of
            shape [sequence], the real document lengths ``seq_lens`` [documents] and the physical spans
            ``seq_lens_padded`` [documents], which include the padding after each document.
        packing: Structural model contract selecting the packed mask representation.

    Returns:
        The mapping of :func:`neat_packed_collater`. Its document IDs of shape [batch, sequence] number the
        documents of a pack from one on their real tokens and are zero on the padding inside and after the pack.
    """
    rows = []
    for pack in batch:
        document_ids = torch.zeros(len(pack["input_ids"]), dtype=torch.long)
        start = 0
        for document, (real, span) in enumerate(zip(pack["seq_lens"], pack["seq_lens_padded"], strict=True), start=1):
            document_ids[start : start + real] = document
            start += span
        rows.append({**pack, "attention_mask": document_ids})
    return neat_packed_collater(rows, packing=packing)


def neat_packs_thd_collater(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor | str]:
    """Collate NEAT packs into the THD format of :func:`packed_sequence_thd_collater`.

    Args:
        batch: Packs from ``neat_pack_dataset``. Each holds ``input_ids``, ``labels``, ``position_ids`` and the
            document IDs ``attention_mask`` of shape [sequence]: the documents in order, numbered from one,
            then padding with ID zero.

    Returns:
        The mapping of :func:`packed_sequence_thd_collater`. ``seq_lens`` of shape [batch, documents] holds
        the tokens of each document and ``seq_lens_padded`` adds the padding after the pack to its last document.
    """
    rows = []
    for pack in batch:
        seq_lens = torch.bincount(torch.as_tensor(pack["attention_mask"]))[1:].tolist()
        seq_lens_padded = [*seq_lens[:-1], len(pack["input_ids"]) - sum(seq_lens[:-1])]
        rows.append({**pack, "seq_lens": seq_lens, "seq_lens_padded": seq_lens_padded})
    return packed_sequence_thd_collater(rows)


class SFTSingleTurnPreprocessor:
    """
    Generic single-turn text-to-text SFT (supervised-fine-tuning) pre-processor.

    Args:
        tokenizer: Pre-trained tokenizer (HF).
    """

    def __init__(self, tokenizer):
        """
        SFTSingleTurnPreprocessor constructor.

        Args:
            tokenizer: Pretrained tokenizer.
        """
        self.tokenizer = tokenizer
        self.block_size = None
        self.preprocessing_num_workers = 1
        self.overwrite_cache = False
        self.pad_to_max_length = True

    def joins_with_space(self) -> bool:
        """Whether texts that are tokenized separately already join as separate words, as with Llama 2 or Phi-3."""
        word, two_words = self.tokenizer(["a", "a a"], add_special_tokens=False)["input_ids"]
        return word + word == two_words

    def _tokenize_function(self, examples, dataset):
        ctx = dataset.get_context(examples)
        tgt = dataset.get_target(examples)

        ctx_tok = self.tokenizer(ctx)
        tgt_tok = self.tokenizer(tgt)

        # strip trailing special token from context
        if len(ctx_tok["input_ids"][0]) > 0 and ctx_tok["input_ids"][0][-1] in self.tokenizer.all_special_ids:
            ctx_tok["input_ids"] = [ids[:-1] for ids in ctx_tok["input_ids"]]
            ctx_tok["attention_mask"] = [m[:-1] for m in ctx_tok["attention_mask"]]

        # strip leading special token from target
        if len(tgt_tok["input_ids"][0]) > 0 and tgt_tok["input_ids"][0][0] in self.tokenizer.all_special_ids:
            tgt_tok["input_ids"] = [ids[1:] for ids in tgt_tok["input_ids"]]
            tgt_tok["attention_mask"] = [m[1:] for m in tgt_tok["attention_mask"]]

        out = {}
        out["input_ids"] = [
            c_ids + t_ids for c_ids, t_ids in zip(ctx_tok["input_ids"], tgt_tok["input_ids"], strict=False)
        ]
        out["attention_mask"] = [
            c_m + t_m for c_m, t_m in zip(ctx_tok["attention_mask"], tgt_tok["attention_mask"], strict=False)
        ]
        # label: -100 for ctx, true ids for tgt
        out["labels"] = [
            [-100] * (len(c_ids) - 1) + t_ids + [-100]
            for c_ids, t_ids in zip(ctx_tok["input_ids"], tgt_tok["input_ids"], strict=False)
        ]

        out["loss_mask"] = [[1 if t != -100 else 0 for t in lbl] for lbl in out["labels"]]
        return out

    def _compute_dataset_max_len(self, tokenized_ds):
        max_len = max(map(lambda x: len(x["input_ids"]), tokenized_ds))
        # make multiple of 8
        max_len = math.ceil(max_len / 8) * 8
        # respect model block size
        if self.block_size is not None:
            max_len = min(max_len, self.block_size)
        return max_len

    def _pad_function(self, max_len):
        tk = self.tokenizer

        def _pad(examples):
            pad_id = tk.pad_token_id or 0
            examples["input_ids"] = [
                (ids[:max_len] + [pad_id] * max(0, max_len - len(ids))) for ids in examples["input_ids"]
            ]
            examples["attention_mask"] = [
                ([1] * min(len(ids), max_len) + [0] * max(0, max_len - len(ids))) for ids in examples["attention_mask"]
            ]
            examples["labels"] = [(lbl[:max_len] + [-100] * max(0, max_len - len(lbl))) for lbl in examples["labels"]]
            examples["loss_mask"] = [(lm[:max_len] + [0] * max(0, max_len - len(lm))) for lm in examples["loss_mask"]]
            # return dictionary with sequences all exactly `max_len` long
            return examples

        return _pad

    def process(self, raw_dataset, ds):
        """
        Main processor entry.

        Args:
            raw_dataset (datasets.DatasetDict): the dataset (e.g. returned by load_dataset)
            ds (dataset): the dataset with get_target method.

        Returns:
            datasets.DatasetDict: tokenized + optionally padded datasets (all splits preserved).
        """
        if not hasattr(self.tokenizer, "pad_token") and hasattr(self.tokenizer, "bos_token"):
            self.tokenizer.pad_token = self.tokenizer.bos_token

        # 1. tokenise
        tokenized = raw_dataset.map(
            lambda x: self._tokenize_function(x, dataset=ds),
            batched=True,
            num_proc=self.preprocessing_num_workers,
            remove_columns=raw_dataset.column_names,
            load_from_cache_file=not self.overwrite_cache,
            desc="Running tokenizer on dataset",
        )

        # 2. pad (optional)
        if self.pad_to_max_length:
            # 2a. compute global max len
            max_len = self._compute_dataset_max_len(tokenized)

            # 2b. pad to max len
            pad_fn = self._pad_function(max_len)
            tokenized = tokenized.map(
                pad_fn,
                batched=True,
                num_proc=self.preprocessing_num_workers,
                load_from_cache_file=not self.overwrite_cache,
                desc=f"Padding dataset to max length {max_len}",
            )

        return tokenized
