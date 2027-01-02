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


"""A single-compute-stream bridge from AM expert matrices to UltraEP 1.1."""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING

import torch
from torch.distributed.tensor import DTensor
from torch.utils._python_dispatch import _disable_current_modes

from nemo_automodel.shared.import_utils import safe_import_from

if TYPE_CHECKING:
    import torch.distributed as dist
    from ultra_ep.event import EventHandle
    from ultra_ep.manager import Placement

Pair = tuple[torch.Tensor, torch.Tensor]
Shape = tuple[int, int]


def _expert_addresses(matrix: torch.Tensor) -> list[int]:
    """Return one pointer per contiguous expert in a local [experts, K, N] matrix."""
    start = matrix.data_ptr()
    step = matrix.stride(0) * matrix.element_size()
    return [start + i * step for i in range(matrix.size(0))]


def _touched_addresses(rows: torch.Tensor, owners: tuple[int, ...], local: int, fallback: int) -> list[int]:
    """Map compact FP32 accumulation rows back to the rank's original expert order."""
    entries = [fallback] * local
    for expert, ptr in zip(owners, _expert_addresses(rows), strict=True):
        entries[expert] = ptr
    return entries


def _upload_addresses(entries: list[list[int]], device: torch.device) -> Pair:
    """Upload both projection tables together without waiting for prior GPU work.

    UltraEP accepts contiguous int64 device vectors. FSDP may replace the backing
    storage on every visit, so derive the pointers from the current tensors.
    PyTorch keeps the pinned allocation alive until this stream finishes its copy.
    """
    host = torch.tensor(entries, dtype=torch.int64, device="cpu", pin_memory=True)
    pair = host.to(device, non_blocking=True)
    return pair[0], pair[1]


class WeightPointers:
    """Reuse a layer's two address tables while its validated contiguous storage is unchanged.

    This object belongs to one balancer and one fixed-shape, fixed-device Transfer.
    No model tensors, routing decisions or weight values are cached. An optimizer
    may update weights in place. A reshard or storage offset change gets new tables.
    """

    def __init__(self) -> None:
        self._bases: tuple[int, int] | None = None
        self._tables: Pair | None = None

    def resolve(self, up: torch.Tensor, down: torch.Tensor) -> Pair:
        """Return device addresses for this invocation's two contiguous projections."""
        bases = up.data_ptr(), down.data_ptr()
        if self._bases != bases or self._tables is None:
            self._tables = _upload_addresses([_expert_addresses(up), _expert_addresses(down)], up.device)
            self._bases = bases
        return self._tables


class _Ready:
    def __init__(self, bridge: Transfer, event: EventHandle, keepalive: tuple[torch.Tensor, ...]) -> None:
        self.bridge = bridge
        self.event: EventHandle | None = event
        self.keepalive = keepalive

    def wait(self) -> None:
        """Enqueue a caller-stream wait, then release the raw-pointer sources."""
        if self.event is None:
            return
        self.bridge._check_stream()
        self.event.current_stream_wait()
        self.event = None
        self.keepalive = ()
        self.bridge._pending = None


class GradReturn:
    """Keep raw buffers alive until owner gradients can be handed back to autograd."""

    def __init__(
        self,
        bridge: Transfer,
        event: EventHandle,
        refs: tuple[torch.Tensor, ...],
        staged: Pair,
        touched: tuple[int, ...],
    ) -> None:
        self._bridge = bridge
        self._event: EventHandle | None = event
        self._refs = refs
        self._staged = staged
        self._touched = touched

    def wait(self) -> None:
        """Order a subsequent operation on the same stream before storage reuse."""
        if self._event is not None:
            self._bridge._check_stream()
            self._event.current_stream_wait()
            self._event = None
            self._refs = ()
            self._bridge._returning = None

    def finish(self, gradients: Pair) -> Pair:
        """Publish the reduced rows at the join shared by both weight gradients."""
        self.wait()
        with torch.no_grad(), _disable_current_modes():
            if not self._touched:
                return gradients[0].contiguous(), gradients[1].contiguous()
            # A gradient at the join can alias another consumer.
            out = []
            for dw, rows in zip(gradients, self._staged, strict=True):
                result = dw.clone(memory_format=torch.contiguous_format)
                torch._foreach_copy_([result[j] for j in self._touched], list(rows.unbind()))
                out.append(result)
            return out[0], out[1]


class Transfer:
    """Share a training Manager across serialized visits with identical expert shapes.

    The caller owns independent per-visit copies of the three placement maps and
    retains live replica weight rows before any subsequent prefetch. Input producers
    must already be ordered on the constructing CUDA stream. Every EP rank calls
    both collectives in the same order, including send-only and receive-only ranks.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        local: int,
        slots: int,
        up_shape: Shape,
        down_shape: Shape,
    ) -> None:
        available, manager = safe_import_from("ultra_ep", "Manager")
        if not available:
            raise ImportError("eplb_transport='ultraep' requires UltraEP with the training Manager API")

        missing = [name for name in ("weight_sync", "grad_reduce") if not callable(getattr(manager, name, None))]
        if missing:
            raise ImportError(f"UltraEP training Manager requires callable methods: {', '.join(missing)}")

        self.local = local
        self.slots = slots
        self.shapes = (tuple(up_shape), tuple(down_shape))
        if (
            local <= 0
            or not 0 < slots <= local
            or any(len(s) != 2 or min(s) < 1 or prod(s) * 2 % 16 for s in self.shapes)
        ):
            raise ValueError("Expected positive 2D expert matrices with 16-byte-aligned BF16 shard sizes")
        self.manager = manager(
            group,
            local,
            slots,
            prod(up_shape),
            prod(down_shape),
            is_train=True,
            explicitly_destroy=True,
            weight_data_dtype=torch.bfloat16,
            grad_dtype=torch.float32,
        )
        if self.manager.nvl_domain_size != group.size() or self.manager.rank != group.rank():
            self.manager.destroy()
            raise ValueError("UltraEP and the AM group must share one NVLink domain and rank order")
        self.weights = (
            self.manager.local_replica_fc1_weight_buffer.view(slots, *up_shape),
            self.manager.local_replica_fc2_weight_buffer.view(slots, *down_shape),
        )
        self._grads = (
            self.manager.local_replica_fc1_grad_buffer.view(slots, *up_shape),
            self.manager.local_replica_fc2_grad_buffer.view(slots, *down_shape),
        )
        self._stream = self._current_stream()
        self._pending: _Ready | None = None
        self._returning: GradReturn | None = None
        self._dummy: list[torch.Tensor | None] = [None, None]
        with torch.no_grad(), _disable_current_modes():
            self.manager.local_replica_grad_buffer.zero_()

    def _current_stream(self) -> torch.cuda.Stream:
        return torch.cuda.current_stream(self.weights[0].device)

    def _check_stream(self):
        if self._current_stream() != self._stream:
            raise RuntimeError("Use one serialized AM compute stream per UltraEP Manager")

    def _keep(self, tensors: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        # An event wait orders the consumer. record_stream also prevents recycling
        # allocations created on a different, already synchronized producer stream.
        for t in tensors:
            if t.is_cuda:
                t.record_stream(self._stream)
        return tuple(tensors)

    def _matrix(self, t: torch.Tensor, projection: int, count: int, dtypes: tuple[torch.dtype, ...]) -> None:
        if (
            isinstance(t, DTensor)
            or t.device != self.weights[0].device
            or t.shape != (count, *self.shapes[projection])
            or t.dtype not in dtypes
        ):
            raise ValueError(f"Wrong local tensor for projection {projection}: {t.shape}, {t.dtype}, {t.device}")

    def prefetch(
        self, plan: Placement, up: torch.Tensor, down: torch.Tensor, pointers: WeightPointers | None = None
    ) -> _Ready:
        """Enqueue one native paired FC1/FC2 sync; preserve AM's logical [K,N] ordering."""
        self._check_stream()
        if self._returning is not None:
            self._returning.wait()
        if self._pending is not None:
            raise RuntimeError("Previous UltraEP prefetch was not consumed")
        with torch.no_grad(), _disable_current_modes():
            rows = []
            for i, w in enumerate((up, down)):
                self._matrix(w, i, self.local, (torch.bfloat16,))
                # Whole aligned matrices share one storage per projection. Avoid
                # constructing a Python tensor view for each expert.
                if not w.is_contiguous() or w.data_ptr() % 16:
                    w = w.clone(memory_format=torch.contiguous_format)
                rows.append(w)
            # The layer owns the table. The shared transport still synchronizes
            # fresh weights for this visit even when all addresses match.
            ptrs = (pointers or WeightPointers()).resolve(rows[0], rows[1])
            refs = self._keep([*plan.maps, *ptrs, *rows])
            event = self.manager.weight_sync(plan, *ptrs, async_finish=True)
            self._pending = _Ready(self, event, refs)
            return self._pending

    def begin_reduce(
        self,
        plan: Placement,
        gradients: Pair,
        deltas: tuple[torch.Tensor | None, torch.Tensor | None],
        touched: tuple[int, ...],
        assigned: int,
    ) -> GradReturn:
        """Start returning both sets of replica contributions in FP32.

        touched contains exactly the local owners with replicas in plan. assigned is
        the local live slot prefix, including assigned experts that received no tokens.
        A missing delta explicitly denotes zero contribution for that projection.
        """
        self._check_stream()
        if self._returning is not None:
            self._returning.wait()
        if self._pending is not None:
            raise RuntimeError("Wait for the prefetch before reducing gradients")
        if len(set(touched)) != len(touched) or not all(0 <= e < self.local for e in touched):
            raise ValueError("Invalid touched owner indices")
        if not 0 <= assigned <= self.slots:
            raise ValueError("Invalid assigned prefix")
        if len(gradients) != 2 or len(deltas) != 2:
            raise ValueError("Both projections are required")
        with torch.no_grad(), _disable_current_modes():
            staged = []
            addresses = []
            for i, (dw, delta) in enumerate(zip(gradients, deltas)):
                self._matrix(dw, i, self.local, (torch.bfloat16, torch.float32))
                produced = 0
                if delta is not None:
                    if delta.ndim != 3 or delta.size(0) > assigned:
                        raise ValueError("Replica dW must cover a prefix of assigned slots")
                    produced = delta.size(0)
                    self._matrix(delta, i, produced, (torch.bfloat16, torch.float32))
                    if produced:
                        self._grads[i][:produced].copy_(delta)
                if produced < assigned:
                    self._grads[i][produced:assigned].zero_()
                rows = torch.empty(
                    (len(touched), *self.shapes[i]),
                    dtype=torch.float32,
                    device=dw.device,
                )
                if touched:
                    torch._foreach_copy_(list(rows.unbind()), [dw[j] for j in touched])
                # The public API demands a valid FP32 address for every owner. The
                # native task builder only dereferences owners with at least one replica.
                fallback = 0
                if len(touched) < self.local:
                    dummy = self._dummy[i]
                    if dummy is None:
                        dummy = self._dummy[i] = torch.empty(self.shapes[i], dtype=torch.float32, device=dw.device)
                    fallback = dummy.data_ptr()
                staged.append(rows)
                addresses.append(_touched_addresses(rows, touched, self.local, fallback))
            ptrs = _upload_addresses(addresses, gradients[0].device)
            refs = self._keep([*plan.maps, *ptrs, *staged])
            event = self.manager.grad_reduce(plan, *ptrs, async_finish=True)
            self._returning = GradReturn(self, event, refs, (staged[0], staged[1]), touched)
            return self._returning
