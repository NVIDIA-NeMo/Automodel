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


"""Training-time expert replication using DeepEP or UltraEP, independent of token dispatch."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from math import prod
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.distributed as dist
from numpy.typing import NDArray
from torch.autograd.function import FunctionCtx
from torch.utils._python_dispatch import _disable_current_modes

from nemo_automodel.components.moe import eplb
from nemo_automodel.components.moe.config import (
    DEFAULT_EPLB_MIN_ROUTES_PER_RANK,
    DEFAULT_EPLB_PLANNER,
    DEFAULT_EPLB_TRANSPORT,
)
from nemo_automodel.shared.import_utils import safe_import, safe_import_from

if TYPE_CHECKING:
    from deep_ep import EPBuffer
    from deep_ep.utils.event import EventOverlap
    from ultra_ep import Manager
    from ultra_ep import Placement as UltraPlacement

    from nemo_automodel.components.moe.eplb_transfer import GradReturn, WeightPointers


class EPLBEventGuard:
    """Order an outstanding replica transfer before unwinding its compute stream."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self.stream = torch.cuda.current_stream(tensor.device) if tensor.is_cuda else None
        self.event: eplb.EPLBEvent | None = None

    def wait(self) -> None:
        """Consume the ticket once, preserving the usual caller-stream wait."""
        if self.event is not None:
            self.event.wait()
            self.event = None

    def wait_on_error(self) -> None:
        """Enqueue the dependency on the launch stream before dropping the ticket."""
        if self.event is not None:
            with torch.cuda.stream(self.stream), _disable_current_modes():
                self.wait()


# DeepEP 009ee50, layout/ep/eplb.cuh, LBPrepareSignals. The workspace is
# indexed by raw routes (including padding), rank x expert and block x expert.
_MAX_ROUTES = 262144
_MAX_EXPERTS = 2048
_ROUTES_PER_BLOCK = 1024  # launch_lb_get_redundancy_mapping uses 32 warps per block.


def plan_routes(
    buffer: EPBuffer, logical: torch.Tensor, local: int, ranks: int, slots: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Make one collective decision, even if some ranks exceed the planner workspace.

    For long sequences, plan on evenly spaced complete tokens from the current
    invocation. All remaining tokens keep their original experts, translated to
    the padded physical layout. No assignments or router probabilities are dropped.
    """
    experts = local * ranks
    capacity = min(_MAX_ROUTES, (_MAX_ROUTES // experts) * _ROUTES_PER_BLOCK)
    # The torch_mm path dispatches exact row counts. Rounding every expert up
    # can make a lightly loaded rank with many small experts look overloaded.
    if logical.numel() <= capacity:
        return buffer.lb_get_redundancy_mapping(logical, experts, slots, token_alignment=1)
    size = capacity // logical.shape[1]
    sample = torch.arange(size, device=logical.device) * logical.shape[0] // size
    selected, mapping = buffer.lb_get_redundancy_mapping(
        logical.index_select(0, sample), experts, slots, token_alignment=1
    )
    owners = torch.where(logical < 0, logical, logical + (logical // local) * slots)
    owners.index_copy_(0, sample, selected)
    return owners, mapping


def hot_visits(
    loads: NDArray[np.int32],
    minimum: int | NDArray[np.int64],
    domain: int | None = None,
    min_excess: NDArray[np.int64] | None = None,
) -> list[bool]:
    """Select visits using only the last completed step's unreplicated loads."""
    total = loads.sum(1, dtype=np.int64)
    ranks = loads.shape[1]
    domains = loads.reshape(len(total), -1, domain or ranks)
    peak = domains.max(2).astype(np.int64)
    domain_total = domains.sum(2, dtype=np.int64)
    # Every EP rank must agree to call the planner. An overloaded but
    # internally uniform domain cannot offload anything to a different one.
    # At 1.2x, repeated moderate skew can dominate the few very hot visits.
    # Keep the minimum traffic check so small batches do not pay for copies.
    movable = (domain_total > 0) & (5 * domains.shape[2] * peak >= 6 * domain_total)
    if min_excess is not None:
        # Test both bounds in the same domain. Keep fractional means exact.
        movable &= domains.shape[2] * peak - domain_total >= domains.shape[2] * min_excess[:, None]
    return ((total > ranks * minimum) & movable.any(1)).tolist()


def compact_indices(
    grid: list[list[int]], local: int, rank: int, *, build_remap: bool = True
) -> tuple[list[list[int]], list[int], int]:
    """Number only the owners that receive gradients, once per logical expert.

    Args:
        grid: Domain-local replica owners by destination and slot. Negative slots are unused.
        local: Number of original experts per rank.
        rank: Local rank inside the NVLink domain.
        build_remap: Build compact logical IDs for the DeepEP reduction.

    Returns:
        Remapped reduction IDs (the original grid when omitted), touched owner offsets and common compact stride.
    """
    owners: list[set[int]] = [set() for _ in grid]
    for row in grid:
        for expert in row:
            if expert >= 0:
                owners[expert // local].add(expert % local)
    width = max(map(len, owners))
    if width == 0:
        return grid, [], 0
    width = 1 << (width - 1).bit_length()
    if not build_remap:
        return grid, sorted(owners[rank]), width
    keys = {
        owner * local + expert: owner * width + slot
        for owner, experts in enumerate(owners)
        for slot, expert in enumerate(sorted(experts))
    }
    return [[keys.get(e, -1) for e in row] for row in grid], sorted(owners[rank]), width


class _UltraEPPlanner:
    """Share only the solver across serialized visits. The transport owns replica buffers."""

    def __init__(self, group: dist.ProcessGroup, local: int, slots: int) -> None:
        # UltraEP 1.1, csrc/kernels/placement.cu. Quota solver workspace per domain.
        if group.size() > 72 or group.size() * max(local, slots) > 512:
            raise ValueError("UltraEP requires at most 72 ranks, 512 experts and 512 slots per NVLink domain")
        available, manager = safe_import_from("ultra_ep", "Manager")
        if not available or not {"solve_placement_sparse", "reroute_sparse", "empty_placement"}.issubset(vars(manager)):
            raise ImportError("eplb_planner='ultraep' requires UltraEP with sparse quota routing (tested with 1.1.0)")
        # Only histogram and quota operations run on this manager. Zero FC sizes
        # request empty weight views. Keep their byte dtype because zero-width
        # tensors can have stride 1 and cannot be reinterpreted as BF16.
        self.manager: Manager = manager(
            group, local, slots, 0, 0, is_train=False, explicitly_destroy=True, weight_data_dtype=torch.uint8
        )
        if self.manager.nvl_domain_size != group.size() or self.manager.rank != group.rank():
            self.manager.destroy()
            raise ValueError("UltraEP and the transport must share the same single NVLink domain and EP rank order")
        self.scratch = self.manager.empty_placement()
        self.local = local
        self.slots = slots

    def route(self, logical: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reroute a private int64 ID tensor and snapshot the inverse map needed by backward."""
        plan = self.manager.solve_placement_sparse(logical, out=self.scratch)
        self.manager.reroute_sparse(plan, logical)
        grid = plan.physical_to_logical_map.view(-1, self.local + self.slots)[:, self.local :]
        return logical, grid.clone(memory_format=torch.contiguous_format)

    def close(self) -> None:
        self.manager.destroy()


class _PluginPlanner:
    """Keep plugin workspaces private across layers, AC and delayed backward."""

    def __init__(self, name: str, group: dist.ProcessGroup, local: int, slots: int) -> None:
        self.shape = (group.size(), slots)
        self.plugin = eplb._PLANNERS[name](group, local, slots)

    def route(self, logical: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        physical, mapping = self.plugin.route(logical)
        if (
            physical.shape != logical.shape
            or physical.device != logical.device
            or physical.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("EPLB planner must return an integer physical ID for each route on its original device")
        if mapping.shape != self.shape or mapping.dtype != torch.int32 or mapping.device != logical.device:
            raise ValueError("EPLB planner must return an int32 [group_size, slots] placement on the route device")
        # An extension may retain even its first private input as scratch. AC and
        # backward must still see that visit's IDs after later visits run.
        physical = physical.clone(memory_format=torch.contiguous_format)
        return physical, mapping.clone(memory_format=torch.contiguous_format)

    def close(self) -> None:
        self.plugin.close()


class _PluginBuffer:
    """Connect a registered transport to the compact gradient and weight staging code."""

    def __init__(self, backend: eplb.EPLBTransport) -> None:
        self.backend = backend

    def lb_prefetch_weights(
        self, destinations: eplb.WeightPair, owners: eplb.WeightPair, mapping: torch.Tensor
    ) -> eplb.EPLBEvent:
        return self.backend.prefetch_weights(owners, mapping)

    def lb_reduce_grads(self, staging: torch.Tensor, scratch: torch.Tensor, mapping: torch.Tensor) -> eplb.EPLBEvent:
        return self.backend.reduce_grads(staging, scratch, mapping)

    def destroy(self) -> None:
        self.backend.close()


class _PluginPool:
    """Own one custom transport per EP group and staging shape."""

    def __init__(
        self, name: str, group: dist.ProcessGroup, slots: int, up: eplb.ProjectionShape, down: eplb.ProjectionShape
    ) -> None:
        self.rank = self.group_rank = group.rank()
        self.domain = group.size()
        self.planners: dict[tuple[str, int], eplb.EPLBPlanner] = {}
        self.host = torch.empty((self.domain, slots), dtype=torch.int32, device="cpu", pin_memory=True)
        self.ready = torch.cuda.Event()
        backend = eplb._TRANSPORTS[name](group, slots, up, down)
        try:
            self.index_dtype = backend.index_dtype
            self.weights, self.grads = backend.weights, backend.grads
            if self.index_dtype not in (torch.int32, torch.int64):
                raise ValueError("EPLB transport index_dtype must be int32 or int64")
            device = torch.device(torch.cuda.current_device())
            for shape, weight, grad in zip((up, down), self.weights, self.grads, strict=True):
                if (
                    weight.shape != (slots, *shape)
                    or weight.dtype != torch.bfloat16
                    or not weight.is_contiguous()
                    or grad.shape != (slots, prod(shape))
                    or grad.dtype != torch.float32
                    or not grad.is_contiguous()
                    or grad.device != weight.device
                    or weight.device != device
                ):
                    raise ValueError("Invalid EPLB transport staging tensors")
            self.buffer = _PluginBuffer(backend)
        except BaseException:
            backend.close()
            raise


class _UltraPool:
    """Single-domain native UltraEP manager shared by solver and both projections."""

    def __init__(self, group: dist.ProcessGroup, local: int, slots: int, up: tuple[int, int], down: tuple[int, int]):
        from nemo_automodel.components.moe.eplb_transfer import Transfer

        self.transfer = Transfer(group, local, slots, up, down)
        self.manager = self.transfer.manager
        self.weights = self.transfer.weights
        self.local, self.slots = local, slots
        self.domain = group.size()
        self.group_rank = self.rank = group.rank()
        self.index_dtype = torch.int32
        # Copy the contiguous physical table once. Copying just the strided
        # replica suffix would require an extra pack on the GPU before D2H.
        self.host = torch.empty((self.domain, local + slots), dtype=torch.int32, device="cpu", pin_memory=True)
        self.ready = torch.cuda.Event()

    def place(self, logical: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, UltraPlacement]:
        """Keep this visit's three solver outputs without retaining its quota workspaces."""
        # With no out=, UltraEP allocates caller-owned maps. Later solves do not
        # overwrite these tensors. Recompute and both gradient returns can reuse them.
        plan = self.manager.solve_placement_sparse(logical)
        self.manager.reroute_sparse(plan, logical)
        saved = type(plan)(*plan.maps)
        grid = saved.physical_to_logical_map.view(-1, self.local + self.slots)[:, self.local :]
        return logical, grid, saved


class ReplicaPool:
    """One reusable symmetric staging area per EP group, slot count and pair of projection shapes."""

    def __init__(self, group: dist.ProcessGroup, slots: int, up: tuple[int, int], down: tuple[int, int]) -> None:
        available, deep_ep = safe_import("deep_ep")
        supported, buffer_type = safe_import_from("deep_ep", "EPBuffer")
        required = {"lb_prefetch_weights", "lb_reduce_grads"}
        if not available or not supported or not required.issubset(vars(buffer_type)):
            raise ImportError("DeepEP EPLB transport requires DeepEP 2.6 with EPBuffer and BufferAllocator")
        self.planners: dict[tuple[str, int], eplb.EPLBPlanner] = {}
        self._warmed_grad_width = 0
        self._warmed_prefetch_width = 0
        missing = {"BufferAllocator", "topk_idx_t", "get_num_allocation_alignment"}.difference(vars(deep_ep))
        if missing:
            raise ImportError(f"DeepEP 2.6 EPLB transport is missing {', '.join(sorted(missing))}")
        self.index_dtype = deep_ep.topk_idx_t
        plan = deep_ep.BufferAllocator()
        self.weights = tuple(plan.allocate((slots, *shape), torch.bfloat16) for shape in (up, down))
        self.grads = tuple(plan.allocate((slots, prod(shape)), torch.float32) for shape in (up, down))
        dist.barrier(group=group, device_ids=[torch.cuda.current_device()])
        self.buffer: EPBuffer = deep_ep.EPBuffer(
            group,
            num_bytes=deep_ep.get_num_allocation_alignment(),
            lb_allocation_plan_or_num_bytes=plan,
            explicitly_destroy=True,
        )
        self.domain = self.buffer.num_nvlink_ranks
        self.group_rank = group.rank()
        self.rank = group.rank() % self.domain
        self.host = torch.empty((self.domain, slots), dtype=torch.int32, device="cpu", pin_memory=True)
        self.ready = torch.cuda.Event()

    @staticmethod
    def require_planner() -> None:
        """Check the optional DeepEP solver only when it was selected, even on a pool cache hit."""
        supported, buffer_type = safe_import_from("deep_ep", "EPBuffer")
        if not supported or "lb_get_redundancy_mapping" not in vars(buffer_type):
            raise ImportError("eplb_planner='deepep' requires EPBuffer.lb_get_redundancy_mapping")

    def warmup_compact_prefetch(self, local: int) -> None:
        """Compile the two-projection prefetch for compact TE source widths once per shared pool."""
        slots = self.weights[0].shape[0]
        limit = 1 << (min(local, self.domain * slots) - 1).bit_length()
        if limit <= self._warmed_prefetch_width:
            return
        # The DeepEP specialization includes the source width and weight count,
        # but not bytes per row. Use aligned views of the existing LB region.
        destinations = tuple(t.view(-1)[: slots * 16].view(slots, 16) for t in self.weights)
        mapping = torch.full((self.domain, slots), -1, dtype=torch.int32, device=self.weights[0].device)
        width = max(1, self._warmed_prefetch_width * 2)
        while width <= limit:
            sources = tuple(t.new_empty((width, 16)) for t in destinations)
            self.buffer.lb_prefetch_weights(destinations, sources, mapping).wait()
            self._warmed_prefetch_width = width
            width *= 2

    def warmup_grad_reductions(self, local: int) -> None:
        """Collectively compile compact owner widths without moving expert gradients."""
        staging = self.grads[0]
        slots, full_hidden = staging.shape
        # compact_indices rounds the number of distinct assigned owner experts up to a power of two.
        max_width = 1 << (min(local, self.domain * slots) - 1).bit_length()
        if max_width <= self._warmed_grad_width:
            return
        # DeepEP requires 32-byte aligned rows. Its reduce JIT key is independent of row length.
        hidden = min(full_hidden, 256) // 8 * 8
        if hidden == 0:
            raise ValueError("DeepEP gradient prewarm needs at least eight FP32 values per slot")
        source = staging.view(-1)[: slots * hidden].view(slots, hidden)
        mapping = torch.full((self.domain, slots), -1, dtype=torch.int32, device=staging.device)
        width = max(1, 2 * self._warmed_grad_width)
        while width <= max_width:
            scratch = staging.new_zeros((width, hidden))
            self.buffer.lb_reduce_grads(source, scratch, mapping).wait()
            self._warmed_grad_width = width
            width *= 2


_PoolKey = tuple[dist.ProcessGroup, int, tuple[int, int], tuple[int, int]]
_pools: dict[_PoolKey, ReplicaPool] = {}
_plugin_pools: dict[tuple[str, _PoolKey], _PluginPool] = {}
_ultra_pools: dict[tuple[_PoolKey, int], _UltraPool] = {}


def finalize_eplb() -> None:
    """Destroy the shared transport before the associated process group is torn down."""
    # Drop cache ownership before executing any collective teardown. ExitStack
    # runs every close callback even if an earlier extension raises.
    pools = (*_pools.values(), *_plugin_pools.values())
    native_pools = tuple(_ultra_pools.values())
    _pools.clear()
    _plugin_pools.clear()
    _ultra_pools.clear()
    with ExitStack() as cleanup:
        for native in reversed(native_pools):
            cleanup.callback(native.manager.destroy)
        for pool in reversed(pools):
            cleanup.callback(pool.buffer.destroy)
            for planner in reversed(pool.planners.values()):
                cleanup.callback(planner.close)
            pool.planners.clear()


@dataclass
class Placement:
    """A single visit's immutable routing decision and graph-local projection copies."""

    pool: ReplicaPool | _PluginPool | _UltraPool
    mapping: torch.Tensor
    native_plan: UltraPlacement | None = None
    reduction: torch.Tensor | None = None
    touched: tuple[int, ...] = ()
    width: int = 0
    rows: int = 0
    replicas: int = 0
    assigned: int = 0
    copies: tuple[torch.Tensor, ...] | None = None
    offsets: tuple[torch.Tensor, torch.Tensor | None] | None = None
    weight_offsets: torch.Tensor | None = None
    weight_pointers: WeightPointers | None = None

    def resolve(self, local: int, counts: torch.Tensor, loads: list[int] | None) -> None:
        """Attribute replica rows to their logical owners after asynchronous layout download."""
        pool = self.pool
        pool.ready.synchronize()
        grid = (pool.host[:, local:] if self.native_plan is not None else pool.host).tolist()
        rank = pool.rank
        # One domain has the entire EP group on an NVLink fabric. RDMA domains
        # use their own contiguous interval of group-local ranks.
        self.assigned = max((i + 1 for i, e in enumerate(grid[rank]) if e >= 0), default=0)
        if loads is not None:
            self.rows = loads[pool.group_rank]
        if self.assigned:
            received = counts[local : local + len(grid[rank])].tolist()
            self.replicas = max((i + 1 for i, n in enumerate(received) if n), default=0)
            for expert, n in zip(grid[rank], received):
                if n:
                    if expert < 0:
                        raise RuntimeError("Tokens were routed to an unassigned EPLB slot")
                    self.rows -= n
                    if loads is not None:
                        loads[pool.group_rank] -= n
                        loads[pool.group_rank - rank + expert // local] += n
        needs_remap = self.native_plan is None
        remap, touched, self.width = compact_indices(grid, local, rank, build_remap=needs_remap)
        if self.width:
            # These owner indices are already on the host. Keep them here to address
            # the original gradients as views without a GPU gather or a scatter.
            self.touched = tuple(touched)
            if counts.device.type == "cpu":
                # Host counts already delimit both GEMMs. Upload their inclusive ends
                # in the same transfer as the gradient map, once per forward visit.
                size = self.mapping.numel() if needs_remap else 0
                end = size + local + self.replicas
                layout = np.empty(end + self.replicas, dtype=np.int32)
                if needs_remap:
                    layout[:size].reshape(self.mapping.shape)[:] = remap
                # dW consumes the complete activation in one grouped GEMM. The
                # replica-only forward and dX still start their row count at zero.
                np.cumsum(counts.numpy()[: local + self.replicas], dtype=np.int32, out=layout[size:end])
                if self.replicas:
                    np.subtract(layout[size + local : end], self.rows, out=layout[end:])
                device_layout = torch.from_numpy(layout).to(self.mapping.device, non_blocking=True)
                if needs_remap:
                    self.reduction = device_layout[:size].view_as(self.mapping)
                self.weight_offsets = device_layout[size:end] if self.replicas else None
                self.offsets = (
                    device_layout[size : size + local],
                    device_layout[end:] if self.replicas else None,
                )
            elif needs_remap:
                self.reduction = torch.from_numpy(np.asarray(remap, dtype=np.int32)).to(
                    self.mapping.device, non_blocking=True
                )
        else:
            # An empty layout is also a completed decision. Recompute must
            # not start another prefetch when the previous hotspot disappears.
            self.copies = ()

    @torch.no_grad()
    def start_reduction(
        self,
        weight_grad: torch.Tensor,
        replica_grad: torch.Tensor | None,
        projection: int,
    ) -> tuple[torch.Tensor, EPLBEventGuard]:
        """Start a projection's return before computing the input gradient.

        The shared staging tensors must not retain the autograd graph of a
        visit. DeepEP transfers first-order gradients only.
        """
        selected = [weight_grad[i] for i in self.touched]
        return self.reduce_selected(selected, weight_grad.shape[1:], replica_grad, projection)

    @torch.no_grad()
    def reduce_selected(
        self,
        sources: list[torch.Tensor],
        shape: torch.Size,
        replica_grad: torch.Tensor | None,
        projection: int,
    ) -> tuple[torch.Tensor, EPLBEventGuard]:
        """Accumulate remote contributions into the selected local gradients in compact order."""
        if self.reduction is None or len(sources) != len(self.touched):
            raise RuntimeError("Missing EPLB reduction layout")
        staging = self.pool.grads[projection]
        if self.replicas < self.assigned:
            staging[self.replicas : self.assigned].zero_()
        scratch = staging.new_empty((self.width, staging.shape[1]))
        # DeepEP accumulates in FP32. Convert only the touched experts directly
        # into its compact workspace, with no intermediate BF16 buffers.
        rows = scratch[: len(self.touched)].view(len(self.touched), *shape)
        destinations = list(rows.unbind())
        if self.replicas:
            if replica_grad is None:
                raise RuntimeError("Missing EPLB replica gradient")
            destinations.extend(staging[: self.replicas].view_as(replica_grad).unbind())
            sources.extend(replica_grad.unbind())
        if destinations:
            torch._foreach_copy_(destinations, sources)
        done = EPLBEventGuard(staging)
        done.event = self.pool.buffer.lb_reduce_grads(staging, scratch, self.reduction)
        return rows, done

    def prefetch(
        self, up: torch.Tensor, down: torch.Tensor, *, compact: bool = False
    ) -> EventOverlap | EPLBEventGuard | None:
        """Start the two-weight transfer once per forward visit."""
        if self.copies is not None:
            return None
        if up.dtype != torch.bfloat16 or down.dtype != torch.bfloat16:
            raise ValueError("Expert replication requires BF16 computation")
        with _disable_current_modes(), torch.no_grad():
            if self.native_plan is not None:
                return self.pool.transfer.prefetch(self.native_plan, up, down, self.weight_pointers)
            pending = EPLBEventGuard(up)
            mapping = self.reduction if compact else self.mapping
            if mapping is None:
                raise RuntimeError("Compact prefetch requires a resolved gradient map")
            pending.event = self.pool.buffer.lb_prefetch_weights(self.pool.weights, (up, down), mapping)
            return pending

    def compute(
        self,
        x: torch.Tensor,
        probs: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        counts: torch.Tensor,
        activate: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        skip_down: bool,
        pending: EventOverlap | EPLBEventGuard | None,
    ) -> torch.Tensor:
        """Overlap the two-weight prefetch with the owner gate/up GEMM.

        A fresh placement belongs to a single forward visit. Recompute reuses
        that visit's copies, never copies from another layer or optimizer step.
        """
        try:
            if self.offsets is None:
                # Keep device-resident counts on device and outside the selective AC tape.
                with _disable_current_modes():
                    local = up.shape[0]
                    ends = (
                        counts[: local + self.replicas]
                        .to(device=x.device, non_blocking=True)
                        .cumsum(0, dtype=torch.int32)
                    )
                    self.weight_offsets = ends if self.replicas else None
                    self.offsets = (ends[:local], ends[local:] - self.rows if self.replicas else None)
            owner, replica = self.offsets
            pair = None
            if self.native_plan is not None and up.requires_grad:
                pair = _Pair(self)
                up, down = _BothWeights.apply(up, down, pair)
            y = _Projection.apply(x, up, owner, replica, self, 0, pending, False, pair)
        except BaseException:
            if isinstance(pending, EPLBEventGuard):
                pending.wait_on_error()
            raise
        hidden = activate(y, probs)
        return _Projection.apply(hidden, down, owner, replica, self, 1, None, skip_down, pair)


def _projection_rows(
    x: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
    placement: Placement,
    replica_offsets: torch.Tensor | None,
    projection: int,
    pending: EventOverlap | EPLBEventGuard | None = None,
    skip: bool = False,
    *,
    transpose: bool = False,
) -> torch.Tensor:
    """Write owner and replica groups to one activation, retaining their separate weights.

    The last owner offset bounds the prefix. PyTorch grouped_mm returns the
    full row extent, including uninitialized tail rows. Fill those rows before
    returning, except when checkpoint replay already has the combined result.
    """
    n = placement.rows
    differentiable = torch.is_grad_enabled() and replica_offsets is not None
    if skip or not n:
        result = x.new_empty((n if differentiable else x.size(0), w.size(2)))
    else:
        result = torch._grouped_mm(x[:n] if differentiable else x, w, offs=offsets)
    if pending is not None:
        with _disable_current_modes():
            pending.wait()
            if placement.replicas:
                # The staging area may be reused by another layer before
                # backward. Only copy the live prefix outside that area.
                a, b = placement.pool.weights
                count = placement.replicas
                placement.copies = (a[:count].clone(), b[:count].clone())
            else:
                placement.copies = ()
    if skip or replica_offsets is None:
        return result
    if not placement.copies:
        raise RuntimeError("EPLB weights unavailable on a receiving rank")
    weights = placement.copies[projection]
    if transpose:
        weights = weights.mT
    tail = x[n:]
    # Use grouped GEMM for varying CUDA row counts. A one-row slice may
    # still have stride 1 after contiguous(), which grouped GEMM rejects.
    single = weights.size(0) == 1
    if single and not differentiable and (not tail.is_cuda or tail.stride(0) % 8):
        torch.mm(tail, weights[0], out=result[n:])
        return result
    extra = tail @ weights[0] if single and differentiable else torch._grouped_mm(tail, weights, offs=replica_offsets)
    if differentiable:
        return torch.cat((result, extra))
    result[n:].copy_(extra)
    return result


@dataclass
class _Pair:
    """Graph-local replica dW, separate for the original forward and any AC replay."""

    placement: Placement
    deltas: list[torch.Tensor | None] = field(default_factory=lambda: [None, None])
    down_dw: torch.Tensor | None = None
    pending: GradReturn | None = None

    def launch(self, up: torch.Tensor, down: torch.Tensor) -> GradReturn:
        """Launch once on all ranks, including ranks with no helper rows."""
        state = self.placement
        ticket = state.pool.transfer.begin_reduce(
            state.native_plan, (up, down), (self.deltas[0], self.deltas[1]), state.touched, state.assigned
        )
        self.down_dw = None
        self.deltas[:] = [None, None]
        return ticket


class _BothWeights(torch.autograd.Function):
    """Join FC1 and FC2 gradients before FSDP can consume either projection."""

    @staticmethod
    def forward(
        ctx: FunctionCtx, up: torch.Tensor, down: torch.Tensor, pair: _Pair
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.pair = pair
        return up, down

    @staticmethod
    def backward(ctx: FunctionCtx, up: torch.Tensor, down: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        pair = ctx.pair
        ticket, pair.pending = pair.pending, None
        if ticket is None:
            ticket = pair.launch(up, down)
        du, dd = ticket.finish((up, down))
        return du, dd, None


class _Projection(torch.autograd.Function):
    """Keep all token rows together and return replica gradients to their logical owner."""

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        x: torch.Tensor,
        w: torch.Tensor,
        owner: torch.Tensor,
        replica: torch.Tensor | None,
        placement: Placement,
        projection: int,
        pending: EventOverlap | EPLBEventGuard | None,
        skip: bool,
        pair: _Pair | None,
    ) -> torch.Tensor:
        ctx.pair = pair
        ctx.placement = placement
        ctx.projection = projection
        ctx.save_for_backward(x, w, owner, replica)
        return _projection_rows(x, w, owner, placement, replica, projection, pending, skip)

    @staticmethod
    def backward(
        ctx: FunctionCtx, dy: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None, None, None, None]:
        x, w, owner, replica = ctx.saved_tensors
        placement = ctx.placement
        projection = ctx.projection
        dy = dy.contiguous()
        dw = dx = None
        pair = ctx.pair
        # A caller can request dX alone. The weight join is then pruned and
        # must not leave a collective outstanding on any rank.
        launch_early = pair is not None and not torch.is_grad_enabled()
        if ctx.needs_input_grad[1] and (
            not launch_early or torch._C._will_engine_execute_node(ctx.next_functions[1][0])
        ):
            n = placement.rows
            if n and replica is not None and placement.weight_offsets is not None:
                # Owner rows precede replica rows. Split only the output views,
                # leaving the order and precision of the gradient return intact.
                gradients = torch._grouped_mm(x.t(), dy, offs=placement.weight_offsets)
                dw, delta = gradients[: w.size(0)], gradients[w.size(0) :]
            else:
                dw = torch._grouped_mm(x[:n].t(), dy[:n], offs=owner) if n else torch.zeros_like(w)
                delta = None
                if replica is not None:
                    if replica.numel() == 1 and (not x.is_cuda or x.stride(0) % 8 or dy.stride(0) % 8):
                        delta = (x[n:].t() @ dy[n:]).unsqueeze(0)
                    else:
                        delta = torch._grouped_mm(x[n:].t(), dy[n:], offs=replica)
            if ctx.pair is None:
                rows, done = placement.start_reduction(dw, delta, projection)
            else:
                pair.deltas[projection] = delta
                if launch_early:
                    if projection == 1:
                        pair.down_dw = dw
                    elif pair.down_dw is not None:
                        # UltraEP consumes both projections in a single call.
                        # Start it before FC1 dX. Both native dWs stay on the
                        # autograd path until the private weight join.
                        pair.pending = pair.launch(dw, pair.down_dw)
        if ctx.needs_input_grad[0]:
            try:
                dx = _projection_rows(dy, w.mT, owner, placement, replica, projection, transpose=True)
            except BaseException:
                if pair is None and dw is not None:
                    done.wait_on_error()
                if pair is not None:
                    pair.down_dw = None
                    pair.deltas[:] = [None, None]
                    if pair.pending is not None:
                        pair.pending.wait()
                        pair.pending = None
                raise
        if dw is not None and ctx.pair is None:
            done.wait()
            if placement.touched:
                torch._foreach_copy_([dw[i] for i in placement.touched], rows.unbind())
        return dx, dw, None, None, None, None, None, None, None


class VisitBalancer:
    """Record owner loads for gating and place current routes without advance knowledge."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        local: int,
        slots: int,
        up: tuple[int, int],
        down: tuple[int, int],
        *,
        compact_idle: bool,
        alignment: int,
        equal_token_counts: bool = False,
        planner: str = DEFAULT_EPLB_PLANNER,
        transport: str = DEFAULT_EPLB_TRANSPORT,
        use_history: bool = False,
        prewarm_grad_reductions: bool = False,
        compact_weights: bool = False,
        min_routes_per_rank: int = DEFAULT_EPLB_MIN_ROUTES_PER_RANK,
        min_excess: int = 0,
    ) -> None:
        eplb.validate_eplb_backends(planner, transport)
        if planner == "deepep" and (local * group.size() > _MAX_EXPERTS or local * group.size() ** 2 > _MAX_ROUTES):
            raise ValueError("DeepEP planner requires experts <= 2048 and experts * EP <= 262144")
        # DeepEP 2.6 lb_get_redundancy_mapping keeps one int32 histogram
        # per warp in shared memory. Sampling fewer tokens cannot reduce it.
        required_bytes = 32 * local * group.size() * 4
        if planner == "deepep" and required_bytes > torch.cuda.get_device_properties().shared_memory_per_block_optin:
            raise ValueError(f"DeepEP EPLB requires {required_bytes} bytes of shared memory per block")
        if planner == "ultraep" and (group.size() > 72 or group.size() * max(local, slots) > 512):
            raise ValueError("UltraEP requires at most 72 ranks, 512 experts and 512 slots per NVLink domain")
        if slots > local:
            raise ValueError("eplb_replicas must not exceed the owner count per rank")
        if planner == "deepep":
            ReplicaPool.require_planner()
        key = (group, slots, up, down)
        self.weight_pointers: WeightPointers | None = None
        self.planner: eplb.EPLBPlanner | None = None
        self.pool: ReplicaPool | _PluginPool | _UltraPool
        if transport == "ultraep":
            if (key, local) not in _ultra_pools:
                _ultra_pools[key, local] = _UltraPool(group, local, slots, up, down)
            from nemo_automodel.components.moe.eplb_transfer import WeightPointers

            self.pool = _ultra_pools[key, local]
            self.weight_pointers = WeightPointers()
        else:
            deep_pool = None
            if transport == "deepep":
                if key not in _pools:
                    _pools[key] = ReplicaPool(*key)
                deep_pool = _pools[key]
                self.pool = deep_pool
            else:
                if (transport, key) not in _plugin_pools:
                    _plugin_pools[transport, key] = _PluginPool(transport, *key)
                self.pool = _plugin_pools[transport, key]
            if planner != "deepep":
                if self.pool.domain != group.size():
                    raise ValueError(f"Planner {planner!r} requires a single NVLink domain with DeepEP transport")
                plan_key = (planner, local)
                if plan_key not in self.pool.planners:
                    self.pool.planners[plan_key] = (
                        _UltraEPPlanner(group, local, slots)
                        if planner == "ultraep"
                        else _PluginPlanner(planner, group, local, slots)
                    )
                self.planner = self.pool.planners[plan_key]
            if deep_pool is not None and prewarm_grad_reductions:
                deep_pool.warmup_grad_reductions(local)
                if compact_weights:
                    deep_pool.warmup_compact_prefetch(local)
        self.use_history = use_history
        self.min_routes_per_rank = min_routes_per_rank
        self.min_excess = min_excess
        self.group = group
        self.local = local
        self.slots = slots
        self.alignment = alignment
        stride = self.stride = self.physical_width(local)
        self.physical = group.size() * stride
        self.equal_token_counts = equal_token_counts
        self.compact_idle = compact_idle
        self.owners = None
        if not compact_idle:
            ids = torch.arange(local * group.size() + 1, device=self.pool.weights[0].device, dtype=torch.long)
            self.owners = ids + (ids // local) * (stride - local)
            self.owners[-1] = -1
        self.ranks = group.size()
        self.rank = group.rank()
        self.history: list[list[int] | None] = []
        self.enabled: list[bool] = []
        self.layout = None
        if stride != local + slots:
            logical = torch.arange(
                (local + slots) * self.ranks + 1, device=self.pool.weights[0].device, dtype=torch.long
            )
            self.layout = logical + (logical // (local + slots)) * (stride - local - slots)
            self.layout[-1] = -1

    def physical_width(self, owner_count: int) -> int:
        """Round slot capacity to the dispatcher alignment."""
        return (owner_count + self.slots + self.alignment - 1) // self.alignment * self.alignment

    def owner_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """Leave IDs untouched for a compact dispatcher and skip replica slots otherwise."""
        if self.owners is None:
            return ids
        with _disable_current_modes(), torch.no_grad():
            return self.owners[ids.long()]

    def reset(self) -> None:
        """Drop nonpersistent usage history when loading a checkpoint."""
        self.history.clear()
        self.enabled.clear()

    def _short_visit(self, routes: int) -> bool:
        # The fixed top-k and equal source row counts bound the EP-wide mean,
        # including masked tokens. A local bound alone is unsafe for ragged EP.
        return self.equal_token_counts and routes <= self.min_routes_per_rank

    @staticmethod
    def advance(layers: list[VisitBalancer]) -> None:
        """Reduce candidate visits together and restore each layer's original visit order."""
        records = [row for layer in layers for row in layer.history if row is not None]
        flags = iter(())
        if records:
            data = torch.from_numpy(np.asarray(records, dtype=np.int32)).to(
                layers[0].pool.weights[0].device, non_blocking=True
            )
            dist.all_reduce(data, group=layers[0].group)
            limits = None
            if any(layer.min_excess for layer in layers):
                limits = np.fromiter(
                    (layer.min_excess for layer in layers for row in layer.history if row is not None),
                    dtype=np.int64,
                    count=len(records),
                )
            # Keep one collective for the group, including layers with different traffic floors.
            minimum: int | NDArray[np.int64] = layers[0].min_routes_per_rank
            if any(layer.min_routes_per_rank != minimum for layer in layers):
                minimum = np.fromiter(
                    (layer.min_routes_per_rank for layer in layers for row in layer.history if row is not None),
                    dtype=np.int64,
                    count=len(records),
                )
            flags = iter(hot_visits(data.cpu().numpy(), minimum, layers[0].pool.domain, limits))
        for layer in layers:
            layer.enabled = [row is not None and next(flags) for row in layer.history]
            layer.history.clear()

    def should_plan(self, routes: int) -> bool:
        """Check the current visit without consuming its history entry."""
        if not self.use_history:
            return True
        visit = len(self.history)
        return visit < len(self.enabled) and self.enabled[visit] and not self._short_visit(routes)

    def route(self, indices: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, Placement | None]:
        """Use one planner per selected visit, outside the selective-checkpoint operator tape."""
        if not self.should_plan(indices.numel()):
            return self.owner_ids(indices), None
        with _disable_current_modes(), torch.no_grad():
            # UltraEP reroutes in-place. Never modify the router or R3 tensors.
            dtype = (
                torch.int64 if self.planner is not None or isinstance(self.pool, _UltraPool) else self.pool.index_dtype
            )
            logical = indices.masked_fill(~mask.unsqueeze(-1), -1).to(dtype).contiguous()
            native_plan = None
            if isinstance(self.pool, _UltraPool):
                physical, mapping, native_plan = self.pool.place(logical)
                physical = physical.to(self.pool.index_dtype)
            elif self.planner is None:
                physical, mapping = plan_routes(self.pool.buffer, logical, self.local, self.ranks, self.slots)
            else:
                physical, mapping = self.planner.route(logical)
                physical = physical.to(self.pool.index_dtype)
            source = native_plan.physical_to_logical_map.view_as(self.pool.host) if native_plan is not None else mapping
            self.pool.host.copy_(source, non_blocking=True)
            self.pool.ready.record()
            if self.layout is not None:
                physical = self.layout[physical]
            return physical, Placement(
                self.pool, mapping, native_plan=native_plan, weight_pointers=self.weight_pointers
            )

    def observe(self, rows: int, counts: torch.Tensor, placement: Placement | None, source_routes: int) -> None:
        """Recover logical owner loads from counts of shape [physical_experts_per_rank]."""
        if not self.use_history:
            if placement is None:
                raise RuntimeError("Missing placement for an always-on training visit")
            # The current plan already defines the destination of every token. Reconstructing
            # logical owner loads is only useful to gate a future step.
            with _disable_current_modes(), torch.no_grad():
                placement.rows = rows
                placement.resolve(self.local, counts, None)
            return
        if self._short_visit(source_routes):
            self.history.append(None)
            return
        loads = [0] * self.ranks
        loads[self.rank] = rows
        if placement is not None:
            with _disable_current_modes(), torch.no_grad():
                placement.resolve(self.local, counts, loads)
        self.history.append(loads)
