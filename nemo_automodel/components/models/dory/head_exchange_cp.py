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

"""Packed attention on contiguous token blocks with document-local sliding windows."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.distributed as dist
from torch import Tensor


class _ExchangeContext(Protocol):
    group: dist.ProcessGroup


class _HaloContext(Protocol):
    halo: Halo


def _exchange(group: dist.ProcessGroup, parts: tuple[Tensor, ...], to_heads: bool) -> tuple[Tensor, ...]:
    """Transpose token and head ownership in one all-to-all.

    Args:
        group: CP ranks in token order. Let P be the group size.
        parts: One output or a Q/K/V tuple on the same device and of the same dtype.
            Each tensor is [local_tokens, heads, head_dim] for a forward head exchange
            or [global_tokens, heads / P, head_dim] for its inverse. Head counts can differ.
        to_heads: True to gather tokens and shard heads, False for the inverse.

    Returns:
        New tensors in the opposite layout, in the same order as the inputs.
    """
    p = group.size()
    n = parts[0].size(0) if to_heads else parts[0].size(0) // p
    d = parts[0].size(-1)
    heads = [x.size(1) // p if to_heads else x.size(1) for x in parts]
    send = parts[0].new_empty(p, n, sum(heads), d)
    for src, dst in zip(parts, send.split(heads, dim=2), strict=True):
        dst.copy_(src.unflatten(1, (p, -1)).transpose(0, 1) if to_heads else src.unflatten(0, (p, n)))
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send, group=group)
    del send
    if to_heads:
        return tuple(x.contiguous() for x in received.flatten(0, 1).split(heads, dim=1))
    return tuple(x.transpose(0, 1).contiguous().flatten(1, 2) for x in received.split(heads, dim=2))


class HeadExchange(torch.autograd.Function):
    """Exchange local Q/K/V rows for global rows of this rank's heads.

    Inputs have shape [owned_tokens, heads, head_dim] with all query or KV heads
    on a common device and dtype. Outputs own new storage of shape
    [global_tokens, heads / group_size, head_dim]. Backward reverses the exchange.
    """

    @staticmethod
    def forward(ctx: _ExchangeContext, group: dist.ProcessGroup, q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, ...]:
        ctx.group = group
        return _exchange(group, (q, k, v), True)

    @staticmethod
    def backward(ctx: _ExchangeContext, *grads: Tensor) -> tuple[None, Tensor, Tensor, Tensor]:
        q, k, v = _exchange(ctx.group, grads, False)
        return None, q, k, v


class TokenExchange(torch.autograd.Function):
    """Return all output heads to the rank holding their residual and gate.

    The input is [global_tokens, local_query_heads, head_dim]. The result is a new
    [owned_tokens, query_heads, head_dim] tensor of the same dtype and device.
    Backward returns gradients to the head owners.
    """

    @staticmethod
    def forward(ctx: _ExchangeContext, group: dist.ProcessGroup, output: Tensor) -> Tensor:
        ctx.group = group
        return _exchange(group, (output,), False)[0]

    @staticmethod
    def backward(ctx: _ExchangeContext, *grads: Tensor) -> tuple[None, Tensor]:
        return None, _exchange(ctx.group, grads, True)[0]


@dataclass(frozen=True)
class _Span:
    """Rows sent or received at the left (K/V) or right (Q/K/V and dOut) boundary."""

    start: int
    length: int
    right: bool


class Halo:
    """Exchange only the overlap of adjacent sliding windows within each document.

    The left halo supplies keys and values. The right halo repeats queries with their
    output gradients so each owner computes complete K/V gradients in one attention
    backward, without summing rounded partials across ranks. Plans are immutable
    across recurrent visits and checkpoint replay.
    """

    def __init__(self, group: dist.ProcessGroup, offsets: list[int], window: int, device: torch.device) -> None:
        """Plan a contiguous block of the global pack.

        Args:
            group: CP ranks in token order, each owning the same number of rows and all heads.
            offsets: Global cumulative document lengths including padding. Read only during planning.
            window: Number of preceding keys visible to each query.
            device: Device of the local projections and the new int32 cumulative lengths.
        """
        p, rank = group.size(), group.rank()
        if window < 0 or len(offsets) < 2 or offsets[0] != 0 or any(a >= b for a, b in zip(offsets, offsets[1:])):
            raise ValueError("Expected increasing packed document offsets and a nonnegative window")
        self.rows, tail = divmod(offsets[-1], p)
        if tail:
            raise ValueError("The packed token count must be divisible by the CP size")
        self.group = group
        self.active = False
        self.send: list[list[_Span]] = [[] for _ in range(p)]
        self.recv: list[list[_Span]] = [[] for _ in range(p)]
        for dst in range(p):
            start, stop = dst * self.rows, (dst + 1) * self.rows
            first, last = bisect_right(offsets, start) - 1, bisect_left(offsets, stop)
            left = max(start - window, offsets[first])
            if window == 1024:
                # Keep the unsplit Hopper kernel's 32, 64 and 80 row tile origins.
                left -= (left - offsets[first]) % 320
            right = min(stop + window, offsets[last])
            if dst == rank:
                self.prefix = start - left
                self.total = right - left
                local = [0, *(end - left for end in offsets[first + 1 : last]), self.total]
                self.longest = max(b - a for a, b in zip(local, local[1:]))
                if window == 1024:
                    # FA3 otherwise switches to a different causal tile on short shards.
                    # Offsets still determine the number of real attention rows.
                    self.longest = max(self.longest, window + 2)
                host = torch.tensor(local, device="cpu", dtype=torch.int32, pin_memory=device.type == "cuda")
                self.offsets = host.to(device, non_blocking=True)
            # A window can span multiple peers, including peers with no overlap of their own.
            for suffix, pos, end in ((False, left, start), (True, stop, right)):
                while pos < end:
                    self.active = True
                    src, row = divmod(pos, self.rows)
                    n = min(end - pos, self.rows - row)
                    if src == rank:
                        self.send[dst].append(_Span(row, n, suffix))
                    if dst == rank:
                        self.recv[src].append(_Span(pos - left, n, suffix))
                    pos += n

    def _pad(self, x: Tensor, *, zeros: bool = False) -> Tensor:
        """Embed [owned_tokens, ...] in [expanded_tokens, ...], aliasing x if no rows are added."""
        if self.total == self.rows:
            return x
        y = x.new_empty(self.total, *x.shape[1:])
        if zeros:
            y[: self.prefix].zero_()
        y[self.prefix : self.prefix + self.rows].copy_(x)
        return y

    def _trim(self, x: Tensor) -> Tensor:
        """View the [owned_tokens, ...] region of an [expanded_tokens, ...] tensor."""
        return x[self.prefix : self.prefix + self.rows]

    def _transfer(self, q: Tensor, k: Tensor | None = None, v: Tensor | None = None) -> tuple[Tensor, ...]:
        """Exchange boundary rows while copying owned rows.

        Args:
            q: Local queries as in ``expand``, or [owned_tokens, query_heads * head_dim]
                output gradients if both K and V are absent.
            k: Optional local keys, matching the queries in device and dtype.
            v: Optional local values with the same layout as the keys.

        Returns:
            The inputs with leading dimension expanded to include document overlap.
            Tensors with no added rows alias their inputs. Inputs are never modified.
        """
        backward = k is None
        row = q if k is None else k
        ratio = q.size(1) // row.size(1)

        def sizes(peers: list[list[_Span]]) -> list[int]:
            return [sum(s.length * (int(s.right) if backward else 2 + s.right * ratio) for s in peer) for peer in peers]

        pieces = []
        for peer in self.send:
            for span in peer:
                rows = slice(span.start, span.start + span.length)
                if k is not None and v is not None:
                    pieces.extend((k[rows], v[rows]))
                if span.right:
                    pieces.append(q[rows].reshape(-1, *row.shape[1:]))
        send = torch.cat(pieces) if pieces else row.new_empty(0, *row.shape[1:])
        splits = sizes(self.recv)
        recv = row.new_empty(sum(splits), *row.shape[1:])
        work = dist.all_to_all_single(recv, send, splits, sizes(self.send), group=self.group, async_op=True)
        query = self._pad(q, zeros=True)
        kv = () if k is None or v is None else (self._pad(k), self._pad(v))
        work.wait()
        pos = 0
        for peer in self.recv:
            for span in peer:
                n = span.length
                rows = slice(span.start, span.start + n)
                for dest in kv:
                    dest[rows].copy_(recv[pos : pos + n])
                    pos += n
                if span.right:
                    query[rows].copy_(recv[pos : pos + n * ratio].view_as(query[rows]))
                    pos += n * ratio
        return query, *kv

    def expand(self, q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Add the document-local overlap to the contiguous block owned by this rank.

        Args:
            q: Queries [owned_tokens, query_heads, head_dim] with all query heads.
            k: Keys [owned_tokens, kv_heads, head_dim] on the same device and dtype as q.
            v: Values [owned_tokens, kv_heads, head_dim] on the same device and dtype as q.

        Returns:
            Q/K/V with the leading axis extended to expanded_tokens. Inputs are read-only.
            An inactive plan returns the original tensors. Ranks with no local overlap
            can alias their inputs even when peers exchange rows.
        """
        if q.size(0) != self.rows or k.size(0) != self.rows or k.shape != v.shape or q.size(1) % k.size(1):
            raise ValueError("Projection shapes disagree with the sliding-window CP plan")
        return _Expand.apply(self, q, k, v) if self.active else (q, k, v)

    def trim(self, output: Tensor) -> Tensor:
        """Keep owned rows and request their remote gradients during backward.

        Args:
            output: Local attention result [expanded_tokens, query_heads * head_dim].

        Returns:
            A view of shape [owned_tokens, query_heads * head_dim] sharing storage
            with output, or output itself for an inactive plan.
        """
        if output.size(0) != self.total:
            raise ValueError("Unexpected number of rows in sliding attention output")
        return _Trim.apply(self, output) if self.active else output


class _Expand(torch.autograd.Function):
    @staticmethod
    def forward(ctx: _HaloContext, halo: Halo, q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, ...]:
        ctx.halo = halo
        return halo._transfer(q, k, v)

    @staticmethod
    def backward(ctx: _HaloContext, *grads: Tensor) -> tuple[None, Tensor, Tensor, Tensor]:
        dq, dk, dv = grads
        return None, ctx.halo._trim(dq), ctx.halo._trim(dk), ctx.halo._trim(dv)


class _Trim(torch.autograd.Function):
    @staticmethod
    def forward(ctx: _HaloContext, halo: Halo, output: Tensor) -> Tensor:
        ctx.halo = halo
        return halo._trim(output)

    @staticmethod
    def backward(ctx: _HaloContext, *grads: Tensor) -> tuple[None, Tensor]:
        return None, ctx.halo._transfer(grads[0])[0]
