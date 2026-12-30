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


"""Local mixed-depth layout for packed, independent documents."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate, groupby

import torch

from nemo_automodel.components.models.dory2.streams import _Stream


@dataclass(frozen=True)
class _DepthGroup:
    """A contiguous group of documents with the same recurrence depth."""

    loops: int
    documents: int
    tokens: int
    max_seqlen: int


@dataclass(frozen=True)
class _MixedDepth:
    """Group unsharded THD rows by depth while preserving source positions.

    Attributes:
        stream: Layout in grouped row order. Its int32 offsets have shape [sequences + 1]
            on the token device. The original stream is reused if already grouped, otherwise
            the layout owns new offsets.
        groups: Groups in decreasing recurrence depth, with stable source document order within a group.
        order: Owned int64 indices of shape [tokens] on the token device. For each grouped row,
            the index identifies its source row. None when the rows are already grouped.
        inverse_order: Owned int64 indices of shape [tokens] on the token device. For each
            source row, the index identifies its grouped row. None when no reorder is needed.
    """

    stream: _Stream
    groups: tuple[_DepthGroup, ...]
    order: torch.Tensor | None = None
    inverse_order: torch.Tensor | None = None

    @property
    def sizes(self) -> tuple[int, ...]:
        """Return the row counts of the depth groups in grouped order."""
        return tuple(group.tokens for group in self.groups)

    def prefix_stream(self, groups: int) -> _Stream:
        """Return the stream of the first ``groups`` active groups.

        Args:
            groups: Number of leading groups to include, at least one.

        Returns:
            A stream with a read-only view of the first [active sequences + 1]
            int32 offsets in the grouped stream, on the same device.
        """
        active = self.groups[:groups]
        documents = sum(group.documents for group in active)
        sizes = self.sizes[:groups]
        workspace_tokens = self.stream.gdp_workspace_tokens
        return _Stream(
            self.stream.cu_seqlens[: documents + 1],
            max(group.max_seqlen for group in active),
            conditioning_group_sizes=sizes,
            gdp_workspace_tokens=workspace_tokens if workspace_tokens < sum(sizes) else 0,
        )

    @classmethod
    def from_documents(cls, stream: _Stream, loop_counts: Sequence[int]) -> _MixedDepth:
        """Build a local layout from physical document offsets in source row order.

        Args:
            stream: Read-only int32 offsets of shape [sequences + 1] on the token device.
            loop_counts: Positive Python integers in source document order, excluding any implicit tail.

        Returns:
            A layout over the same tokens. Any implicit padding tail forms a one-loop sequence.

        Raises:
            ValueError: For invalid depths, offsets, or a mismatch between documents and depths.
        """
        offsets = stream.host_cu_seqlens
        lengths = [end - start for start, end in zip(offsets, offsets[1:])]
        if len(loop_counts) != len(lengths) - int(stream.padded_tail) or not loop_counts:
            raise ValueError("document_num_loops needs one loop count per packed document")
        if any(type(count) is not int or count < 1 for count in loop_counts):
            raise ValueError("document_num_loops must contain positive integers")
        if offsets[0] != 0 or any(length < 1 for length in lengths):
            raise ValueError("Mixed-depth document offsets must start at zero and increase")
        counts = (*loop_counts, 1) if stream.padded_tail else tuple(loop_counts)
        indices = sorted(range(len(counts)), key=counts.__getitem__, reverse=True)
        groups = []
        for depth, docs in groupby(indices, key=counts.__getitem__):
            sizes = [lengths[index] for index in docs]
            groups.append(_DepthGroup(depth, len(sizes), sum(sizes), max(sizes)))

        if indices == list(range(len(counts))):
            return cls(stream, tuple(groups))

        ordered_lengths = [lengths[index] for index in indices]
        offsets_tensor = stream.cu_seqlens.new_tensor([0, *accumulate(ordered_lengths)])
        starts = offsets_tensor.new_tensor([offsets[index] for index in indices], dtype=torch.long)
        tokens = offsets[-1]
        rows = torch.arange(tokens, device=offsets_tensor.device)
        order = rows + torch.repeat_interleave(
            starts - offsets_tensor[:-1], offsets_tensor.diff().long(), output_size=tokens
        )
        inverse = torch.empty_like(order).scatter_(0, order, rows)
        ordered_stream = _Stream(offsets_tensor, stream.max_seqlen, gdp_workspace_tokens=stream.gdp_workspace_tokens)
        return cls(ordered_stream, tuple(groups), order, inverse)
