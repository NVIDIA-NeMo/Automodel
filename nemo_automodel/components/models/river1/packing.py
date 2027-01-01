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

"""Normalize document boundaries for every sequence-dependent River1 module."""

import torch
from torch.nn import functional as F


def thd_document_layout(
    tokens: torch.Tensor,
    seq_lens: torch.Tensor | None,
    seq_lens_padded: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_padded: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map each physical token to a document or padding span using row lengths or cumulative offsets."""
    indices = torch.arange(tokens.size(1), device=tokens.device).expand_as(tokens)
    if seq_lens is not None:
        real = torch.atleast_2d(seq_lens).clamp_min(0)
        physical = real if seq_lens_padded is None else torch.atleast_2d(seq_lens_padded).clamp_min(0)
        ends = physical.cumsum(-1)
        offsets = indices
    else:
        if cu_seqlens is None:
            raise ValueError("River1 requires THD lengths or cumulative offsets")
        physical_cu = cu_seqlens if cu_seqlens_padded is None else cu_seqlens_padded
        ends = torch.atleast_2d(physical_cu)[..., 1:]
        ends = ends.masked_fill(ends < 0, tokens.numel())
        real = torch.atleast_2d(cu_seqlens).diff()
        offsets = indices if physical_cu.ndim == 2 else torch.arange(tokens.numel(), device=tokens.device)[None]
    slots = torch.searchsorted(ends.contiguous(), offsets.contiguous(), right=True)
    starts = F.pad(ends, (1, 0))
    within = offsets - starts.gather(1, slots)
    valid = within < F.pad(real, (0, 1)).gather(1, slots)
    padding = (~valid).reshape_as(tokens)
    return 2 * slots.reshape_as(tokens) + padding.long(), padding


def prepare_inputs(
    input_ids: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
    seq_lens_padded: torch.Tensor | None = None,
    cu_seqlens_padded: torch.Tensor | None = None,
    padding_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return rotary positions and contiguous document IDs of shape [batch, sequence].

    THD offsets address the physical token buffer. NEAT supplies a document-indexed
    or block-causal mask. An explicit position tensor may start at a nonzero offset.
    """
    tokens = torch.atleast_2d(input_ids)
    indices = torch.arange(tokens.size(1), device=tokens.device).expand_as(tokens)
    positions = None if position_ids is None else torch.atleast_2d(position_ids).long().expand_as(tokens)
    if seq_idx is not None:
        groups = seq_idx.reshape_as(tokens)
    elif attention_mask is not None and attention_mask.ndim == 4:
        if attention_mask.shape != (tokens.size(0), 1, tokens.size(1), tokens.size(1)):
            raise ValueError("River1 requires a block-causal mask [batch, 1, sequence, sequence]")
        previous = attention_mask[:, 0].diagonal(offset=-1, dim1=-2, dim2=-1)
        allowed = previous == 0 if previous.is_floating_point() else previous.bool()
        groups = F.pad(~allowed, (1, 0), value=False).cumsum(-1)
    elif seq_lens is not None or cu_seqlens is not None:
        groups, _ = thd_document_layout(tokens, seq_lens, seq_lens_padded, cu_seqlens, cu_seqlens_padded)
    elif attention_mask is not None:
        if attention_mask.ndim != 2:
            raise ValueError("River1 expects a document-indexed 2D or block-causal 4D mask")
        groups = attention_mask.expand_as(tokens)
    else:
        groups = torch.zeros_like(tokens)
    boundary = groups[:, 1:] != groups[:, :-1]
    if positions is not None:
        boundary = boundary | (positions[:, 1:] <= positions[:, :-1])
    if padding_mask is not None:
        padding = padding_mask.reshape_as(tokens)
        boundary = boundary | (padding[:, 1:] != padding[:, :-1])
    starts = F.pad(boundary, (1, 0), value=True)
    docs = starts.cumsum(-1) - 1
    if positions is None:
        positions = indices - torch.where(starts, indices, 0).cummax(-1).values
    return positions, docs
