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

"""Typed packed-sequence metadata for neat sequence packing.

NeMo AutoModel's neat packing encodes document boundaries in an indexed map
``[B, S]`` where each position holds the 1-based document index it belongs to
(``0`` = padding), e.g. ``[1, 1, 2, 2, 2, 0]``. This module turns that map into
typed metadata that drives HuggingFace's varlen FlashAttention path via
:class:`transformers.modeling_flash_attention_utils.FlashAttentionKwargs`
(``cu_seq_lens_q``/``cu_seq_lens_k``/``max_length_q``/``max_length_k``).

The varlen path reshapes ``[B, S, ...]`` to ``[B * S, ...]`` without unpadding
(see the ``is_fa_with_varlen_kwargs`` branch in
``transformers.modeling_flash_attention_utils._flash_attention_forward``).
``cu_seqlens`` therefore spans the whole flattened batch, including padding runs,
and a boundary is forced at every row start so a document that fills one row
cannot merge with the first document of the next row once the batch is flattened.
"""

from dataclasses import dataclass

import torch

FLASH_VARLEN_KWARGS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")

__all__ = [
    "FLASH_VARLEN_KWARGS",
    "PackedSeqParams",
    "convert_bool_4d_mask_to_additive",
    "guard_empty_rows",
    "indexed_mask_to_4d_block_causal",
    "packed_seq_params_from_doc_ids",
    "restrict_4d_mask_to_sliding_window",
    "to_flash_attention_kwargs",
]


@dataclass
class PackedSeqParams:
    """Packed-sequence metadata derived from a neat-packing document map.

    Attributes:
        cu_seqlens: Int32 tensor of shape ``[num_segments + 1]``. Cumulative token
            counts over the flattened ``[batch * sequence]`` axis, including
            trailing padding runs, so ``cu_seqlens[-1] == batch * sequence``.
            Segment ``k`` spans flattened positions
            ``[cu_seqlens[k], cu_seqlens[k + 1])``.
        max_seqlen: Length of the longest segment, sized for the varlen
            flash-attention kernel.
        doc_ids: Int tensor of shape ``[batch, sequence]`` with the 1-based
            document index per token (``0`` = padding). Preserved unchanged for
            loss functions and context-parallel consumers.
    """

    cu_seqlens: torch.Tensor
    max_seqlen: int
    doc_ids: torch.Tensor


def convert_bool_4d_mask_to_additive(attention_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Convert a boolean attention keep-mask to an additive attention bias.

    Args:
        attention_mask: Tensor of shape [batch, heads, query, key], where True
            allows attention. Other ranks and non-boolean tensors pass through.
        dtype: Floating-point dtype for the additive bias.

    Returns:
        A new tensor on the same device and of the same shape, with zero for
        allowed keys and the most negative finite value of ``dtype`` elsewhere.
        Non-target inputs are returned by identity. The input is never modified.
    """
    if attention_mask.ndim != 4 or attention_mask.dtype != torch.bool:
        return attention_mask
    return torch.where(attention_mask, attention_mask.new_zeros((), dtype=dtype), torch.finfo(dtype).min)


def packed_seq_params_from_doc_ids(doc_ids: torch.Tensor) -> PackedSeqParams:
    """Build packed-sequence metadata from a neat-packing document map.

    Segments are maximal runs of an identical document index within a row, plus a
    forced boundary at every row start. Padding runs (index ``0``) become their
    own segments so ``cu_seqlens`` covers the full flattened ``[batch * sequence]``
    axis that the varlen flash-attention path consumes without unpadding. Padding
    tokens therefore attend only among themselves, which is harmless because their
    labels are ignored by the loss.

    Args:
        doc_ids: Int tensor of shape ``[batch, sequence]`` where each position
            holds the 1-based document index it belongs to (``0`` = padding).

    Returns:
        PackedSeqParams carrying ``cu_seqlens``, ``max_seqlen``, and the original
        ``doc_ids``.
    """
    if doc_ids.dim() != 2:
        raise ValueError(f"doc_ids must be 2D [batch, sequence], got shape {tuple(doc_ids.shape)}")

    batch, seq = doc_ids.shape
    # Comparing within each row leaves its first token as a boundary, even when
    # adjacent batch documents use the same ID. Scan these flags without an
    # integer index/modulo tensor over the flattened batch.
    is_start = torch.ones_like(doc_ids, dtype=torch.bool)
    torch.ne(doc_ids[:, 1:], doc_ids[:, :-1], out=is_start[:, 1:])
    starts = torch.nonzero(is_start.reshape(-1), as_tuple=False).flatten()
    # cu_seqlens is the segment start offsets with the flattened total appended;
    # starts[0] is already 0, so this begins at 0 and ends at batch * sequence.
    cu_seqlens = torch.cat([starts, starts.new_tensor([batch * seq])]).to(torch.int32)
    seglens = cu_seqlens[1:] - cu_seqlens[:-1]
    max_seqlen = int(seglens.max().item()) if seglens.numel() > 0 else 0

    return PackedSeqParams(cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, doc_ids=doc_ids)


def to_flash_attention_kwargs(params: PackedSeqParams) -> dict[str, torch.Tensor | int]:
    """Convert packed-sequence params to HuggingFace ``FlashAttentionKwargs``.

    The returned mapping matches ``transformers`` ``FlashAttentionKwargs`` so a
    packed batch drives ``flash_attn_varlen_func`` directly. Query and key share
    one layout (self-attention), so the ``q`` and ``k`` entries are equal.

    Args:
        params: Packed-sequence metadata. ``params.cu_seqlens`` is an int32 tensor
            of shape ``[num_segments + 1]``.

    Returns:
        Mapping with ``cu_seq_lens_q``/``cu_seq_lens_k`` (the int32 ``cu_seqlens``
        tensor of shape ``[num_segments + 1]``) and ``max_length_q``/
        ``max_length_k`` (the ``max_seqlen`` int).
    """
    return {
        "cu_seq_lens_q": params.cu_seqlens,
        "cu_seq_lens_k": params.cu_seqlens,
        "max_length_q": params.max_seqlen,
        "max_length_k": params.max_seqlen,
    }


def _extract_disjoint_positive_runs(attention_mask: torch.Tensor) -> list[tuple[int, int, int]] | None:
    """Find contiguous positive document spans when each row's IDs are disjoint.

    Args:
        attention_mask: Integer or boolean tensor of shape [batch, sequence]
            where positive values mark document membership and non-positive
            values mark padding. Input is not mutated.

    Returns:
        List of ``(row, start, end)`` spans for every contiguous positive run
        when no positive document ID repeats across separate runs in any row,
        or ``None`` when a document ID is split across non-adjacent runs.
    """
    batch_size, sequence_length = attention_mask.shape
    is_change = torch.empty((batch_size, sequence_length), dtype=torch.bool, device=attention_mask.device)
    is_change[:, 0] = True
    if sequence_length > 1:
        torch.ne(attention_mask[:, 1:], attention_mask[:, :-1], out=is_change[:, 1:])

    rows, starts = is_change.nonzero(as_tuple=True)
    values = attention_mask[rows, starts]
    rows_list = rows.tolist()
    starts_list = starts.tolist()
    values_list = values.tolist()

    spans: list[tuple[int, int, int]] = []
    seen_in_row: set[int | bool] = set()
    prev_row = -1
    num_runs = len(rows_list)
    for idx in range(num_runs):
        row = rows_list[idx]
        value = values_list[idx]
        if row != prev_row:
            seen_in_row.clear()
            prev_row = row
        if value <= 0:
            continue
        if value in seen_in_row:
            return None
        seen_in_row.add(value)
        start = starts_list[idx]
        end = starts_list[idx + 1] if (idx + 1 < num_runs and rows_list[idx + 1] == row) else sequence_length
        spans.append((row, start, end))
    return spans


def restrict_4d_mask_to_sliding_window(attention_mask: torch.Tensor, sliding_window: int) -> torch.Tensor:
    """Limit a 4D mask to the tokens a causal sliding-window layer may see.

    Transformers' ``create_sliding_window_causal_mask`` returns a supplied 4D mask
    unchanged, so a block-causal document mask reaches sliding-window layers without
    their window. Distances inside one document do not depend on its place in the pack.

    Args:
        attention_mask: Tensor of shape [batch, heads_or_one, query, key], boolean or integer
            with nonzero where attention is allowed, or additive with zero where it is allowed.
            Queries are the last ``query`` key positions. Input is not mutated.
        sliding_window: Number of most recent tokens visible to a query, itself included.

    Returns:
        New mask of the same shape that also blocks later keys and keys ``sliding_window``
        or more tokens before the query. Additive masks keep their dtype and their values inside
        the window, and get ``-inf`` outside it. A query that loses its last visible key gets
        ``-inf`` for every key. Other masks are boolean.
    """
    query_length, key_length = attention_mask.shape[-2:]
    keys = torch.arange(key_length, device=attention_mask.device)
    queries = keys[key_length - query_length :, None]
    outside_window = (keys > queries) | (keys <= queries - sliding_window)
    if not attention_mask.is_floating_point():
        return attention_mask.bool().masked_fill(outside_window, False)

    windowed = attention_mask.masked_fill(outside_window, float("-inf"))
    # Softmax ignores a value that all keys share. So a finite minimum does not hide the keys of a query that
    # loses its last visible key. Padding queries have no visible key from the start and keep their finite values.
    lowest = torch.finfo(attention_mask.dtype).min
    emptied = (attention_mask > lowest).any(dim=-1, keepdim=True) & (windowed <= lowest).all(dim=-1, keepdim=True)
    return windowed.masked_fill_(emptied, float("-inf"))


def guard_empty_rows(mask: torch.Tensor, *, eager: bool) -> torch.Tensor:
    """Prevent an empty packed query from attending to other tokens.

    Args:
        mask: Boolean SDPA mask or additive bias [batch, heads_or_one, sequence, sequence].
        eager: Whether the consumer applies an ordinary softmax to the biased scores.

    Returns:
        Mask of the same shape and dtype. Boolean masks already encode empty rows
        for SDPA and pass through unchanged. The input is never modified.
    """
    if not mask.is_floating_point():
        return mask
    # A finite minimum across a whole row gives uniform attention. SDPA
    # handles -inf rows, whereas ordinary softmax needs one finite score.
    empty = mask.amax(dim=-1) <= torch.finfo(mask.dtype).min
    safe = mask.masked_fill(empty.unsqueeze(-1), float("-inf"))
    if eager:
        safe.diagonal(offset=mask.size(-1) - mask.size(-2), dim1=-2, dim2=-1).masked_fill_(empty, 0.0)
    return safe


def indexed_mask_to_4d_block_causal(attention_mask: torch.Tensor) -> torch.Tensor:
    """Convert an indexed attention mask to a 4D block-causal mask.

    Args:
        attention_mask: Integer or boolean tensor of shape [batch, sequence]
            where each position contains the 1-based index of the sub-sequence
            it belongs to (0 = padding). Input is not mutated.

    Returns:
        Bool tensor of shape [batch, 1, sequence, sequence] on the input device
        for SDPA. ``True`` means the position is **allowed** to attend. Eager
        consumers require an additive floating-point conversion.
    """
    batch_size, sequence_length = attention_mask.shape
    device = attention_mask.device
    if batch_size == 0 or sequence_length == 0:
        return torch.zeros((batch_size, 1, sequence_length, sequence_length), dtype=torch.bool, device=device)

    if device.type == "cpu" and not torch.compiler.is_compiling():
        spans = _extract_disjoint_positive_runs(attention_mask)
        if spans is not None:
            mask_4d = torch.zeros(
                (batch_size, 1, sequence_length, sequence_length),
                dtype=torch.bool,
                device=device,
            )
            for row, start, end in spans:
                mask_4d[row, 0, start:end, start:end].fill_(True).tril_()
            return mask_4d

    mask_3d = attention_mask.unsqueeze(2) == attention_mask.unsqueeze(1)
    mask_3d.tril_()
    mask_3d.logical_and_((attention_mask > 0).unsqueeze(2))
    return mask_3d.unsqueeze(1)
