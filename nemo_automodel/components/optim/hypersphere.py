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

"""Weights kept on the unit hypersphere: projected back onto it after every optimizer step.

A model whose weights must keep unit norm along one axis (as in nGPT) implements :class:`UnitHypersphereWeights`.
After every optimizer step each such weight is divided by ``sqrt(sum(w^2, axis)) + eps``, computed on the fp32
optimizer master copy when one exists, and the model (bf16) parameter is refreshed from it. The optimizer configs of
:mod:`~nemo_automodel.components.optim.optimizer` register that projection on every optimizer they build for such a
model; other trainers call :func:`register_hypersphere_projection` once after building theirs. Works with DTensor
parameters of any FSDP2 / tensor-parallel layout: the sum of squares is all-reduced over exactly the mesh dimensions
that shard the reduction axis (e.g. the FSDP2 ``Shard(0)`` dimension for column norms), every other placement keeps
the reduction shard-local.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Shard
from torch.optim.optimizer import Args, Kwargs
from torch.utils.hooks import RemovableHandle

try:  # FSDP2 on top of a dim-0 tensor-parallel shard places _StridedShard(0) on the FSDP mesh dimension.
    from torch.distributed.tensor.placement_types import _StridedShard
except ImportError:  # pragma: no cover
    _StridedShard = Shard

__all__ = [
    "UnitHypersphereWeights",
    "normalize_hypersphere_weight_",
    "normalize_hypersphere_weights",
    "register_hypersphere_projection",
]


@torch.no_grad()
def normalize_hypersphere_weights(
    specs: Iterable[tuple[str, torch.Tensor, int]], optimizer: torch.optim.Optimizer | None = None, eps: float = 1e-6
) -> None:
    """Project trainable canonical weights back onto the unit hypersphere.

    Args:
        specs: ``(name, parameter, axis)`` triples (see :meth:`UnitHypersphereWeights.weight_specs`): 2-D weights
            ``[out, in]`` (plain tensors or DTensors of any FSDP2 / tensor-parallel layout); ``axis`` 1 normalizes
            rows, 0 columns. Parameters with ``requires_grad=False`` are skipped.
        optimizer: The optimizer that owns the parameters. Supported: any optimizer whose state holds no
            separate master copy (the parameters are the master), and Transformer Engine ``FusedAdam`` with
            ``master_weights=True``, either with full fp32 masters or with ``store_param_remainders=True``
            (fp32 master = bf16 parameter + int16 remainder; reconstructed, normalized and split back exactly
            as TE's kernel does).
        eps: Added to the norm.

    Returns:
        None. Each trainable parameter's local shard is updated in place, and so is its optimizer master copy
        (fp32 master, or bf16 parameter plus int16 remainder) when one exists; the norm is computed in fp32.
    """
    entries: list[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, list[dist.ProcessGroup]]
    ] = []
    sq_list: list[torch.Tensor] = []
    group_order: list[dist.ProcessGroup] = []
    seen_groups: set[dist.ProcessGroup] = set()

    for _, param, axis in specs:
        if not param.requires_grad:
            continue
        local_param = param._local_tensor if isinstance(param, DTensor) else param
        master, remainder = _get_master(optimizer, param)
        if remainder is not None:
            work = _combine_bf16_remainder(local_param, remainder)
        elif master is not None:
            work = master
        else:
            work = local_param
        groups = _reduction_groups(param, axis)
        for group in groups:
            if group not in seen_groups:
                seen_groups.add(group)
                group_order.append(group)
        entries.append((local_param, work, master, remainder, groups))
        sq_list.append(_squared_norm(work, axis))

    if not entries:
        return

    if group_order:
        _reduce_squared_norms_grouped(entries, sq_list, group_order)

    fp32_by_device: dict[torch.device, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    remainder_entries: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    copy_buckets: dict[
        tuple[torch.device, torch.dtype, torch.device], tuple[list[torch.Tensor], list[torch.Tensor]]
    ] = {}
    for (local_param, work, master, remainder, _), sq in zip(entries, sq_list, strict=True):
        sq.sqrt_().add_(eps)
        if work.dtype == torch.float32:
            bucket = fp32_by_device.setdefault(work.device, ([], []))
            bucket[0].append(work)
            bucket[1].append(sq)
        else:
            work.copy_((work.float() / sq).to(work.dtype))

        if remainder is not None:
            remainder_entries.append((work, local_param, remainder))
        elif master is not None:
            cbucket = copy_buckets.setdefault((local_param.device, local_param.dtype, master.device), ([], []))
            cbucket[0].append(local_param)
            cbucket[1].append(master)

    for works, norms in fp32_by_device.values():
        if len(works) == 1:
            works[0].div_(norms[0])
        else:
            try:
                torch._foreach_div_(works, norms)
            except RuntimeError:
                for work, norm in zip(works, norms, strict=True):
                    work.div_(norm)

    for work, local_param, remainder in remainder_entries:
        _split_into_bf16_remainder(work, local_param, remainder)

    for dsts, srcs in copy_buckets.values():
        if len(dsts) == 1:
            dsts[0].copy_(srcs[0])
        else:
            try:
                torch._foreach_copy_(dsts, srcs)
            except RuntimeError:
                for dst, src in zip(dsts, srcs, strict=True):
                    dst.copy_(src)


@torch.no_grad()
def normalize_hypersphere_weight_(weight: torch.Tensor, axis: int, eps: float = 1e-6) -> None:
    """Project one weight onto the unit hypersphere along ``axis`` in place.

    The norm is global: for a sharded ``DTensor`` the sum of squares is all-reduced over the mesh dimensions that
    shard ``axis``, and each rank rescales only its local shard. Plain tensors and CPU-offloaded shards work too.

    Args:
        weight: Matrix ``[out, in]`` (plain tensor or ``DTensor``).
        axis: 1 normalizes every row (over the input dimension), 0 every column (over the output dimension).
        eps: Added to the norm.

    Returns:
        None. ``weight`` (its local shard, for a ``DTensor``) is updated in place, in its own dtype (fp32 math).
    """
    _normalize_(weight._local_tensor if isinstance(weight, DTensor) else weight, axis, weight, eps)


class UnitHypersphereWeights:
    """Interface of a module whose weights stay on the unit hypersphere through training.

    Every optimizer that the optimizer configs build for a subclass projects the weights :meth:`weight_specs` lists
    back onto the hypersphere at the end of each step (see :func:`register_hypersphere_projection`).
    """

    def weight_specs(self) -> list[tuple[str, torch.Tensor, int]]:
        """Weights kept on the unit hypersphere.

        Returns:
            ``(name, parameter, axis)`` triples: the parameter's qualified name, the parameter itself (a ``[out, in]``
            plain tensor or DTensor, not a copy) and the normalized axis (1: rows, 0: columns).

        Raises:
            NotImplementedError: Unless a subclass implements it.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement weight_specs()")


def register_hypersphere_projection(
    optimizer: torch.optim.Optimizer, module: UnitHypersphereWeights
) -> RemovableHandle:
    """Make every ``optimizer.step()`` end by projecting ``module``'s unit-hypersphere weights back onto it.

    The projection covers the trainable weights that ``module.weight_specs()`` lists and ``optimizer`` updates, and
    their optimizer master copies (see :func:`normalize_hypersphere_weights`). It runs as a step post-hook of
    ``optimizer``, so it also follows the steps that a wrapper such as Lightning's ``LightningOptimizer`` triggers.

    Args:
        optimizer: Any ``torch.optim.Optimizer``, including Transformer Engine ``FusedAdam``.
        module: The model ``optimizer`` trains (the model itself, not a DDP wrapper).

    Returns:
        The hook's handle; ``handle.remove()`` stops the projection.
    """

    def project(stepped: torch.optim.Optimizer, _args: Args, _kwargs: Kwargs) -> None:
        owned = {id(param) for group in stepped.param_groups for param in group["params"]}
        specs = [(name, param, axis) for name, param, axis in module.weight_specs() if id(param) in owned]
        normalize_hypersphere_weights(specs, stepped)

    return optimizer.register_step_post_hook(project)


def _squared_norm(local: torch.Tensor, axis: int) -> torch.Tensor:
    """Return fp32 squared L2 norms along ``axis`` with ``keepdim=True`` without full-matrix float temporaries."""
    if local.dtype == torch.float64:
        local = local.float()
    return torch.linalg.vector_norm(local, dim=axis, keepdim=True, dtype=torch.float32).square_()


def _comm_device_for_group(group: dist.ProcessGroup, tensor_device: torch.device) -> torch.device:
    """Device used for ``all_reduce`` over ``group`` (CPU-offloaded shards stage through CUDA for NCCL)."""
    if tensor_device.type == "cpu" and dist.get_backend(group) == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return tensor_device


def _reduce_squared_norms_grouped(
    entries: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, list[dist.ProcessGroup]]],
    sq_list: list[torch.Tensor],
    group_order: list[dist.ProcessGroup],
) -> None:
    """Coalesce squared-norm all-reduces into one flat-buffer collective per ``(group, comm_device, dtype)``.

    Note:
        ``sq_list`` is mutated in place as both input and output. Single-item
        buckets may be reduced in place or replaced after device staging, and
        multi-item buckets replace entries with non-overlapping views into one
        flat buffer (or per-item staged copies on heterogeneous devices).
        Callers must pass a freshly owned temporary list and read the updated
        slots after this call returns.
    """
    for group in group_order:
        buckets: dict[tuple[torch.device, torch.dtype], list[tuple[int, torch.Tensor]]] = {}
        for idx, (entry, sq) in enumerate(zip(entries, sq_list, strict=True)):
            if group not in entry[4]:
                continue
            comm_dev = _comm_device_for_group(group, sq.device)
            buckets.setdefault((comm_dev, sq.dtype), []).append((idx, sq))

        for (comm_dev, dtype), items in buckets.items():
            total_numel = sum(sq.numel() for _, sq in items)
            if total_numel == 0:
                continue
            if len(items) == 1:
                idx, sq = items[0]
                if comm_dev == sq.device:
                    dist.all_reduce(sq, group=group)
                else:
                    on_dev = sq.to(comm_dev)
                    dist.all_reduce(on_dev, group=group)
                    sq_list[idx] = on_dev.to(sq.device)
                continue

            all_same_dev = all(sq.device == comm_dev for _, sq in items)
            if all_same_dev:
                flat = torch.empty(total_numel, dtype=dtype, device=comm_dev)
                offset = 0
                slices: list[tuple[int, int, int, torch.Size]] = []
                for idx, sq in items:
                    n = sq.numel()
                    if n > 0:
                        flat[offset : offset + n].copy_(sq.reshape(-1))
                    slices.append((idx, offset, offset + n, sq.shape))
                    offset += n
                dist.all_reduce(flat, group=group)
                for idx, start, end, shape in slices:
                    sq_list[idx] = flat[start:end].view(shape)
                continue

            all_cpu_offload = comm_dev.type == "cuda" and all(sq.device.type == "cpu" for _, sq in items)
            if all_cpu_offload:
                cpu_dev = items[0][1].device
                flat_cpu = torch.empty(total_numel, dtype=dtype, device=cpu_dev)
                offset = 0
                slices = []
                for idx, sq in items:
                    n = sq.numel()
                    if n > 0:
                        flat_cpu[offset : offset + n].copy_(sq.reshape(-1))
                    slices.append((idx, offset, offset + n, sq.shape))
                    offset += n
                flat_dev = flat_cpu.to(comm_dev)
                dist.all_reduce(flat_dev, group=group)
                reduced_cpu = flat_dev.to(cpu_dev)
                for idx, start, end, shape in slices:
                    sq_list[idx] = reduced_cpu[start:end].view(shape)
                continue

            flat = torch.empty(total_numel, dtype=dtype, device=comm_dev)
            offset = 0
            het_slices: list[tuple[int, int, int, torch.Size, torch.device]] = []
            for idx, sq in items:
                n = sq.numel()
                if n > 0:
                    src_flat = sq.reshape(-1)
                    if comm_dev != sq.device:
                        src_flat = src_flat.to(comm_dev)
                    flat[offset : offset + n].copy_(src_flat)
                het_slices.append((idx, offset, offset + n, sq.shape, sq.device))
                offset += n
            dist.all_reduce(flat, group=group)
            for idx, start, end, shape, orig_dev in het_slices:
                reduced = flat[start:end].view(shape)
                if comm_dev != orig_dev:
                    reduced = reduced.to(orig_dev)
                else:
                    reduced = reduced.clone()
                sq_list[idx] = reduced


def _normalize_(local: torch.Tensor, axis: int, param: torch.Tensor, eps: float) -> None:
    """Normalize ``local`` in place to unit L2 norm along ``axis`` of the global parameter.

    Args:
        local: This rank's shard of ``param`` (``param`` itself when it is not a DTensor), or of its master copy;
            any shape. Updated in place.
        axis: Normalized dimension. When ``param`` shards it (``Shard``/``_StridedShard``), the sum of squares is
            all-reduced over those mesh dimensions, so every rank divides by the global norm.
        param: The (possibly DTensor) parameter whose placements define the sharding.
        eps: Added to the norm.

    Returns:
        None. ``local`` is overwritten with ``local / (||local||_axis + eps)`` (fp32 math, ``local``'s dtype).
    """
    sq = _squared_norm(local, axis)
    for group in _reduction_groups(param, axis):
        comm_dev = _comm_device_for_group(group, sq.device)
        if comm_dev != sq.device:
            on_device = sq.to(comm_dev)
            dist.all_reduce(on_device, group=group)
            sq = on_device.to(sq.device)
        else:
            dist.all_reduce(sq, group=group)
    sq.sqrt_().add_(eps)
    if local.dtype == torch.float32:
        local.div_(sq)
    else:
        local.copy_((local.float() / sq).to(local.dtype))


def _reduction_groups(param: torch.Tensor, axis: int) -> list[dist.ProcessGroup]:
    """Process groups across which ``axis`` is sharded (the sum of squares must be reduced over them).

    Args:
        param: Parameter, a plain tensor or a ``DTensor``.
        axis: Tensor dimension of ``param`` that is normalized.

    Returns:
        One process group per mesh dimension whose placement is ``Shard(axis)`` / ``_StridedShard(axis)``; empty for
        a plain tensor or when ``axis`` is not sharded.
    """
    if not isinstance(param, DTensor):
        return []
    return [
        param.device_mesh.get_group(mesh_dim)
        for mesh_dim, placement in enumerate(param.placements)
        if isinstance(placement, (Shard, _StridedShard)) and placement.dim == axis
    ]


def _iter_optimizers(optimizer: torch.optim.Optimizer | None) -> list[torch.optim.Optimizer]:
    """Return the underlying optimizers (unwrapping Lightning and chained optimizers).

    Args:
        optimizer: An optimizer, a wrapper with an ``optimizer`` attribute, a chained optimizer with
            ``chained_optimizers``, or ``None``.

    Returns:
        The optimizers whose ``state`` may hold master copies; empty for ``None``.
    """
    if optimizer is None:
        return []
    inner = getattr(optimizer, "optimizer", optimizer)  # Lightning wraps optimizers
    return list(getattr(inner, "chained_optimizers", [inner]))


def _get_master(
    optimizer: torch.optim.Optimizer | None, param: torch.Tensor
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Find the optimizer master copy of ``param``.

    Only low-precision parameters have a master copy that the optimizer updates: Transformer Engine's FusedAdam
    also creates ``master_param`` for fp32 parameters, but updates those parameters directly and leaves the copy
    stale, so fp32 parameters are their own master.

    Args:
        optimizer: The optimizer (or wrapper, see :func:`_iter_optimizers`), or ``None``.
        param: The parameter (plain tensor or ``DTensor``) used as the optimizer-state key.

    Returns:
        ``(fp32_master, None)``, ``(None, int16_remainder)`` or ``(None, None)``. The tensors are the optimizer's own
        state (local shards with the shape of ``param``'s local shard), returned without copying, so callers that
        write them update the optimizer state.
    """
    if param.dtype == torch.float32:
        return None, None
    for opt in _iter_optimizers(optimizer):
        state = getattr(opt, "state", {}).get(param)
        if not state or not getattr(opt, "master_weights", False) or "master_param" not in state:
            continue
        master = state["master_param"]
        master = master._local_tensor if isinstance(master, DTensor) else master
        if master.dtype == torch.int16:
            return None, master
        return master, None
    return None, None


# Transformer Engine ``store_param_remainders``: a bf16 parameter holds the top 16 bits of its fp32 master
# (rounded to nearest: +1 when the dropped low half is >= 0x8000, i.e. negative as int16) and the optimizer
# state holds the low 16 bits as int16. These helpers mirror TE's multi_tensor_adam_param_remainder kernel.


def _combine_bf16_remainder(param: torch.Tensor, remainder: torch.Tensor) -> torch.Tensor:
    """Rebuild the fp32 master from a bf16 local shard and its int16 remainder.

    Args:
        param: bf16 local shard (any shape) holding the rounded top 16 bits of the master.
        remainder: int16 tensor with the shape of ``param`` holding the low 16 bits.

    Returns:
        New fp32 tensor with the shape of ``param``, bit-exact with the optimizer's master.
    """
    hi = param.view(torch.int16).to(torch.int32)
    rem = remainder.to(torch.int32)
    hi = hi - (rem < 0).to(torch.int32)  # undo the round-up applied when the master was split
    return ((hi << 16) | (rem & 0xFFFF)).view(torch.float32)


def _split_into_bf16_remainder(fp32: torch.Tensor, param: torch.Tensor, remainder: torch.Tensor) -> None:
    """Split fp32 values into a bf16 local shard and its int16 remainder, as TE's kernel does.

    Args:
        fp32: fp32 master values, any shape.
        param: bf16 local shard with the shape of ``fp32``; overwritten in place with the rounded top 16 bits.
        remainder: int16 tensor with the shape of ``fp32``; overwritten in place with the low 16 bits.

    Returns:
        None. ``param`` and ``remainder`` are updated in place.
    """
    bits = fp32.view(torch.int32)
    lo = ((bits & 0xFFFF) ^ 0x8000) - 0x8000  # low half as a signed int16 value
    hi = (bits >> 16) + (lo < 0).to(torch.int32)  # round to nearest
    remainder.copy_(lo.to(torch.int16))
    param.view(torch.int16).copy_(hi.to(torch.int16))
