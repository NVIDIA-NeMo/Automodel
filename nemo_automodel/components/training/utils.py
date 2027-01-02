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

from __future__ import annotations

import gc
import math
from typing import Any, Iterable, Literal, Protocol, runtime_checkable

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Partial, Replicate

from nemo_automodel.components.models.common.utils import set_is_first_microbatch, set_is_optim_step
from nemo_automodel.components.training.triton.grad_norm import (
    HAVE_TRITON as HAVE_FUSED_GRAD_NORM,
)
from nemo_automodel.components.training.triton.grad_norm import multi_tensor_absmax, multi_tensor_sumsq
from nemo_automodel.shared.import_utils import safe_import, safe_import_te

_GradNormBackend = Literal["triton", "te"]


@runtime_checkable
class SketchClippingOptimizer(Protocol):
    """Optimizer that owns gradient synchronization and clipping (e.g. gradient sketch).

    Matched structurally so this component does not import the optim component; plain
    ``torch.optim.Optimizer`` instances have neither member.
    """

    ready: bool

    def synchronize_and_clip(self, process_group: Any, max_norm: float | None) -> torch.Tensor: ...


def _ep_local_expert_param_ids(
    model_parts: list[torch.nn.Module],
    ep_axis_name: str | None,
) -> set[int]:
    """ids of expert params whose grads live on the EP axis without carrying it.

    Modules stamp ``_nemo_ep_local_expert_params`` at construction (TE grouped
    experts, see ``GroupedExpertsTE.__init__``) because their parameters are
    either plain tensors or DTensors sharded only over ``ep_shard`` — so no
    mesh dimension of theirs reflects that gradients differ per EP rank. EP
    grad scaling and the grad-clip EP norm reduction both use this set, and it
    depends only on model structure, so every rank derives the same answer
    (collective participation must be rank-uniform).

    Params whose own mesh already carries the EP axis are excluded: the
    per-mesh-dim reductions handle those, and reducing them again over EP
    would double count.
    """
    ids: set[int] = set()
    for model_part in model_parts:
        for module in model_part.modules():
            if not getattr(module, "_nemo_ep_local_expert_params", False):
                continue
            for p in module.parameters():
                if not p.requires_grad:
                    continue
                if isinstance(p, DTensor) and ep_axis_name and ep_axis_name in (p.device_mesh.mesh_dim_names or ()):
                    continue
                ids.add(id(p))
    return ids


def _combine_norms(norms: list[torch.Tensor], norm_type: float, target_device: torch.device) -> torch.Tensor:
    if len(norms) == 0:
        return torch.tensor(0.0, dtype=torch.float64, device=target_device)

    norm_stack = torch.stack([n.to(device=target_device, dtype=torch.float64) for n in norms])
    if math.isinf(norm_type):
        return norm_stack.max()

    max_norm = norm_stack.abs().max()
    scale = torch.where(torch.isfinite(max_norm) & max_norm.ne(0), max_norm, torch.ones_like(max_norm))
    return max_norm * norm_stack.div(scale).pow(norm_type).sum().pow(1.0 / norm_type)


def _all_reduce_scalar(
    scalar: torch.Tensor,
    op: torch.distributed.ReduceOp.RedOpType | torch.distributed.ReduceOp,
    mesh: DeviceMesh,
    mesh_dim: int | None = None,
) -> torch.Tensor:
    """All-reduce a 0-dim norm accumulator over ``mesh``, communicating on the mesh device.

    The norm math stays on the gradients' own device, which under FSDP2
    ``CPUOffloadPolicy`` is CPU while the mesh's process group is NCCL and has no CPU
    backend. Only the scalar hops to ``mesh.device_type`` for the collective and comes
    straight back, so a genuinely-CPU (gloo) mesh is never forced onto an accelerator.

    Args:
        scalar: 0-dim tensor to reduce, on the gradients' device.
        op: Reduction operation.
        mesh: Device mesh whose process group performs the collective.
        mesh_dim: Mesh dimension to reduce over, or None for the whole mesh.

    Returns:
        The reduced scalar on ``scalar``'s original device. Callers must use the return
        value: when the devices differ the reduction is out-of-place.
    """
    group = mesh.get_group(mesh_dim=mesh_dim)
    if scalar.device.type == mesh.device_type:
        torch.distributed.all_reduce(scalar, op=op, group=group)
        return scalar

    comm_scalar = scalar.to(device=mesh.device_type)
    torch.distributed.all_reduce(comm_scalar, op=op, group=group)
    return comm_scalar.to(device=scalar.device)


@torch.no_grad()
def count_tail_padding(labels: torch.Tensor, ignore_label: int = -100) -> int:
    """Counts the total number of padding token in the tail of labels

    e.g.
        labels = torch.tensor([
            [-100, 1, 1, -100, -100],   # 2 tail -100s
            [-100, -100, 2, 3, 4],      # 0 tail -100s
            [5, 6, -100, -100, -100],   # 3 tail -100s
        ])
        count_tail_padding will return 5. Please do note there's more than 5 ignore labels.
    Args:
        labels (torch.Tensor): the labels
        ignore_label (int, optional): ignore label index. Defaults to -100.

    Returns:
        int: total number of ignored tokens in the `labels` input.
    """
    # Flip along the last dimension (seq_len)
    flipped = labels.flip(dims=[1])
    tail_mask = flipped == ignore_label

    # Compute cumulative product to "break" on first non ignore_label
    prod_mask = torch.cumprod(tail_mask.int(), dim=1)

    # Count tail -100s by summing cumprod mask along the sequence dimension
    return int(prod_mask.view(-1).sum().item())


def _local_gradient(gradient: torch.Tensor) -> torch.Tensor:
    """Return the rank-local storage of a gradient.

    Args:
        gradient: Plain tensor or DTensor of arbitrary shape.

    Returns:
        The tensor itself, or a DTensor's local shard; both alias the gradient's storage.
    """
    return gradient.to_local() if isinstance(gradient, DTensor) else gradient


def _foreach_div_by_device_and_dtype(gradients: list[torch.Tensor], divisor: float) -> None:
    """Divide gradients in place with one ``torch._foreach_div_`` per device and dtype.

    Args:
        gradients: Rank-local gradient tensors of arbitrary shape; no two share storage.
        divisor: Python scalar.
    """
    groups: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for gradient in gradients:
        groups.setdefault((gradient.device, gradient.dtype), []).append(gradient)
    for group in groups.values():
        torch._foreach_div_(group, divisor)


def _use_fused_grad_norm(representative: torch.Tensor, norm_type: float) -> bool:
    """Whether the fused multi-tensor reduction applies to this group.

    Only the 2-norm and inf-norm are implemented by the kernel, and the kernel
    itself is CUDA-only (``_reduce`` routes anything else through its reference
    reduction, so a non-CUDA group would pay the wrapper for nothing).

    The choice is made from the group's representative parameter rather than
    from this rank's gradients. The fused branch issues one collective where the
    fallback issues two, so a group that resolved differently on two ranks would
    mismatch their collectives and hang. Every rank holds the representative for
    every group, including the ranks that contributed no gradients this step, so
    deriving the choice from it keeps the decision identical everywhere.

    Args:
        representative: The group's representative parameter, equal in device and
            layout across ranks by construction.
        norm_type: Norm exponent, including ``inf``.
    """
    if not HAVE_FUSED_GRAD_NORM:
        return False
    if not (math.isinf(norm_type) or norm_type == 2.0):
        return False
    return representative.is_cuda


def _local_te_l2_norm(gradients: list[torch.Tensor], target_device: torch.device) -> torch.Tensor:
    """Reduce local gradients with Transformer Engine where supported.

    Args:
        gradients: Plain local tensors of arbitrary shape, without DTensor placements.
            Contiguous CUDA FP16/BF16/FP32 tensors use TE, grouped by device and dtype.
            Other layouts, devices, and dtypes use PyTorch's FP64 vector norm. Inputs
            are read-only and may alias parameter gradients.
        target_device: Device for the returned scalar; only scalars move between devices.

    Returns:
        Independent scalar FP64 L2 norm on ``target_device``. TE squares and accumulates
        in FP32; PyTorch retries tiny or non-finite TE results in FP64. This check
        synchronizes the CUDA scalar.

    Raises:
        RuntimeError: If eligible CUDA gradients require TE but TE is unavailable.
    """
    norms: list[torch.Tensor] = []
    te_groups: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for gradient in gradients:
        if gradient.numel() == 0:
            continue
        if (
            type(gradient) is torch.Tensor
            and gradient.is_cuda
            and gradient.is_contiguous()
            and gradient.dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            te_groups.setdefault((gradient.device, gradient.dtype), []).append(gradient)
        elif gradient.dtype in (torch.float64, torch.complex128):
            maximum = gradient.abs().max()
            scale = torch.where(torch.isfinite(maximum) & maximum.ne(0), maximum, torch.ones_like(maximum))
            norms.append((maximum * torch.linalg.vector_norm(gradient / scale)).to(target_device))
        else:
            dtype = torch.complex128 if gradient.is_complex() else torch.float64
            norms.append(torch.linalg.vector_norm(gradient, dtype=dtype).to(target_device))

    if te_groups:
        have_te, _ = safe_import_te()
        have_te_optimizers, te_optimizers = (
            safe_import("transformer_engine.pytorch.optimizers") if have_te else (False, None)
        )
        if not (have_te_optimizers and te_optimizers is not None):
            raise RuntimeError("Transformer Engine gradient-norm backend requested but unavailable")
        for (device, _), group in te_groups.items():
            overflow = torch.zeros(1, dtype=torch.int32, device=device)
            norm, _ = te_optimizers.multi_tensor_applier(te_optimizers.multi_tensor_l2norm, overflow, [group], False)
            norm = norm.reshape(()).to(dtype=torch.float64)
            finfo = torch.finfo(torch.float32)
            minimum_squared_norm = sum(g.numel() for g in group) * finfo.tiny / finfo.eps
            if not bool(torch.isfinite(norm) & norm.square().gt(minimum_squared_norm)):
                norm = torch.linalg.vector_norm(
                    torch.stack([torch.linalg.vector_norm(g, dtype=torch.float64) for g in group])
                )
            norms.append(norm.to(target_device))

    return _combine_norms(norms, 2.0, target_device)


@torch.no_grad()
def _clip_grad_norm_impl(
    parameters: torch.Tensor | Iterable[torch.Tensor],
    max_norm: float,
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
    foreach: bool | None = None,
    pp_mesh: DeviceMesh | None = None,
    ep_mesh: DeviceMesh | None = None,
    ep_param_ids: set[int] | None = None,
    *,
    grad_norm_backend: _GradNormBackend = "triton",
) -> torch.Tensor:
    """Compute and clip the norm of local and DTensor gradients.

    Args:
        parameters: One parameter tensor or an iterable of parameter tensors
            with arbitrary shapes. DTensors retain their declared mesh and
            placements.
        max_norm: Maximum allowed global gradient norm.
        norm_type: Norm exponent, including ``inf``.
        error_if_nonfinite: Whether to raise for a non-finite global norm.
        foreach: Optional foreach implementation preference for clipping.
        pp_mesh: Optional pipeline mesh over which the scalar norm is reduced.
        ep_mesh: Optional expert-parallel mesh. Expert parameters live on the
            EP axis without carrying it in their own mesh (TE grouped experts
            are plain tensors, or DTensors on the ep_shard sub-mesh only), so
            their norm contribution must additionally be reduced over this
            mesh or every EP group computes a different "global" norm and
            clips shards of the same logical parameter inconsistently.
        ep_param_ids: ids of the parameters whose gradients differ across the
            EP axis and need the ``ep_mesh`` reduction.
        grad_norm_backend: Local L2 reducer. ``"triton"`` uses the FP64
            multi-tensor kernel; ``"te"`` uses Transformer Engine where eligible.

    Returns:
        Scalar tensor containing the pre-clipping global gradient norm.
    """
    if grad_norm_backend not in ("triton", "te"):
        raise ValueError(f"grad_norm_backend must be 'triton' or 'te', got {grad_norm_backend!r}")
    if grad_norm_backend == "te" and norm_type != 2.0:
        raise ValueError("The TE gradient-norm backend supports only norm_type=2.0")

    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    else:
        parameters = list(parameters)

    # Group parameters by their sharding pattern
    # Key: (device_mesh_id, tuple of placements, is_ep_param)
    #
    # Groups are derived from every parameter, including ones without a grad
    # this step: group membership and iteration order decide which collectives
    # run and in which order, so they must depend only on model structure,
    # never on rank-local gradient state (a rank whose shard of some group has
    # no grads must still join that group's reductions or its peers hang).
    sharding_groups = {}

    for p in parameters:
        # EP-axis parameters get their own groups: their local norms differ
        # per EP rank and need the extra ep_mesh reduction below.
        is_ep_param = ep_mesh is not None and ep_param_ids is not None and id(p) in ep_param_ids
        if isinstance(p, DTensor):
            # Create a hashable key from device_mesh and placements
            mesh_id = id(p.device_mesh)
            placements_tuple = tuple(str(placement) for placement in p.placements)
            key = (mesh_id, placements_tuple, is_ep_param)
        else:
            # Regular tensor - group separately
            key = ("regular", "regular", is_ep_param)

        if key not in sharding_groups:
            # The representative carries mesh/placements even when this rank
            # has no grads in the group; the list holds the contributors.
            sharding_groups[key] = (p, [])
        if p.grad is not None:
            sharding_groups[key][1].append(p)

    target_device = None
    for _, group_params in sharding_groups.values():
        for p in group_params:
            g = p.grad
            if g is None:
                continue
            if isinstance(g, DTensor):
                g = g.to_local()
            target_device = g.device
            break
        if target_device is not None:
            break
    if target_device is None:
        # An all-text step may skip every trainable parameter. Keep its zero
        # norm on the same device as other steps for reductions and logging.
        target_device = parameters[0].device if parameters else torch.device("cpu")

    # Compute norm for each sharding group using a scalar-first reduction:
    # sum(|g_local|^p) locally → single-scalar allreduce per Shard mesh dim.
    # Going through torch.nn.utils.get_total_norm on DTensor grads would stack
    # per-param scalar DTensors into a 1-D DTensor whose local length equals
    # the number of local param tensors in the group. Under EP, that length
    # can differ across ranks, and the vector_norm redistribute (Partial →
    # Replicate) then allreduces with mismatched numel and hangs.
    is_inf = math.isinf(norm_type)
    group_norms = []
    for (_, _, is_ep_group), (representative, group_params) in sharding_groups.items():
        is_dtensor = isinstance(representative, DTensor)
        # Partial placements can't be reduced via sum-of-local-norms; materialize
        # those per-grad (each full_tensor() is a same-shape collective, safe).
        has_partial = is_dtensor and any(isinstance(pl, Partial) for pl in representative.placements)

        def _reduce_group_scalar(
            scalar: torch.Tensor, op: torch.distributed.ReduceOp.RedOpType | torch.distributed.ReduceOp
        ) -> torch.Tensor:
            # The same reductions must run for MAX (before the overflow-guard
            # scale) and SUM (after), and on every rank of each group whether
            # or not this rank contributed grads.
            if isinstance(representative, DTensor) and not has_partial:
                for dim_idx, pl in enumerate(representative.placements):
                    if isinstance(pl, Replicate):
                        continue
                    scalar = _all_reduce_scalar(scalar, op, representative.device_mesh, dim_idx)
            if is_ep_group and ep_mesh is not None:
                # Expert grads differ per EP rank but their own mesh (if any)
                # lacks the EP dim, so fold in the EP-wide reduction too.
                scalar = _all_reduce_scalar(scalar, op, ep_mesh)
            return scalar

        if grad_norm_backend == "te" and not has_partial:
            local_gradients = [
                (p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad).detach() for p in group_params
            ]
            local_norm = _local_te_l2_norm(local_gradients, target_device)
            # Reduce through the group helper so an EP-local expert group folds in the
            # EP axis as well as its own mesh dims. A group that needs no reduction
            # gets its input back and the scale dance collapses to ``local_norm``.
            maximum = _reduce_group_scalar(local_norm.clone(), torch.distributed.ReduceOp.MAX)
            scale = torch.where(torch.isfinite(maximum) & maximum.ne(0), maximum, torch.ones_like(maximum))
            sum_squares = _reduce_group_scalar(local_norm.div(scale).square(), torch.distributed.ReduceOp.SUM)
            group_norms.append(maximum * sum_squares.sqrt())
            continue

        # Fused path: one kernel launch per dtype instead of ~7 per parameter.
        # Restricted to the 2- and inf-norms, the only orders the kernel
        # implements; anything else falls through to the loops below.
        if grad_norm_backend == "triton" and _use_fused_grad_norm(representative, norm_type):
            locals_ = []
            for p in group_params:
                g = p.grad
                if isinstance(g, DTensor):
                    g = g.full_tensor() if has_partial else g.to_local()
                if g.numel():
                    locals_.append(g.detach())

            if is_inf:
                group_val = multi_tensor_absmax(locals_)
                reduce_op = torch.distributed.ReduceOp.MAX
            else:
                # fp64 accumulation removes the need to divide by the max first
                # (that pass exists only to keep BF16 squares from overflowing),
                # so this is a single pass over the gradients.
                group_val = multi_tensor_sumsq(locals_)
                reduce_op = torch.distributed.ReduceOp.SUM

            # multi_tensor_* hands back a CPU zero when the group has no local
            # gradients, so place it before any collective. Same helper as the other
            # paths: an EP-local group is reduced over the EP axis too.
            group_val = _reduce_group_scalar(group_val.to(target_device), reduce_op)

            group_norms.append(group_val if is_inf else group_val.pow(1.0 / norm_type))
            continue

        local_max = torch.zeros((), dtype=torch.float64, device=target_device)
        for p in group_params:
            g = p.grad
            if isinstance(g, DTensor):
                g = g.full_tensor() if has_partial else g.to_local()
            if g.numel() == 0:
                continue
            g_abs_max = g.detach().abs().max().to(device=target_device, dtype=torch.float64)
            local_max = torch.maximum(local_max, g_abs_max)

        local_max = _reduce_group_scalar(local_max, torch.distributed.ReduceOp.MAX)

        if is_inf:
            group_norms.append(local_max)
            continue

        scale = torch.where(torch.isfinite(local_max) & local_max.ne(0), local_max, torch.ones_like(local_max))
        local_val = torch.zeros((), dtype=torch.float64, device=target_device)
        for p in group_params:
            g = p.grad
            if isinstance(g, DTensor):
                g = g.full_tensor() if has_partial else g.to_local()
            if g.numel() == 0:
                continue
            g = g.detach().abs().div(scale)
            if norm_type == 2.0:
                local_val = local_val + g.square().sum(dtype=torch.float64)
            else:
                local_val = local_val + g.pow(norm_type).sum(dtype=torch.float64)

        local_val = _reduce_group_scalar(local_val, torch.distributed.ReduceOp.SUM)

        group_norms.append(local_max * local_val.pow(1.0 / norm_type))

    # Combine norms across groups (all rank-identical scalars after the
    # mesh-dim and EP reductions above, no comm)
    total_norm = _combine_norms(group_norms, norm_type, target_device)

    # Reduce across pipeline parallel mesh if provided
    if pp_mesh is not None:
        if math.isinf(norm_type):
            total_norm = _all_reduce_scalar(total_norm, torch.distributed.ReduceOp.MAX, pp_mesh)
        else:
            pp_max_norm = total_norm.abs().clone()
            pp_max_norm = _all_reduce_scalar(pp_max_norm, torch.distributed.ReduceOp.MAX, pp_mesh)
            scale = torch.where(
                torch.isfinite(pp_max_norm) & pp_max_norm.ne(0), pp_max_norm, torch.ones_like(pp_max_norm)
            )
            total_norm = total_norm.div(scale).pow(norm_type)
            total_norm = _all_reduce_scalar(total_norm, torch.distributed.ReduceOp.SUM, pp_mesh)
            total_norm = pp_max_norm * total_norm.pow(1.0 / norm_type)

    if error_if_nonfinite and torch.logical_or(total_norm.isnan(), total_norm.isinf()):
        raise RuntimeError(
            f"The total norm of order {norm_type} for gradients from `parameters` is non-finite, "
            "so it cannot be clipped."
        )

    # Scale the local tensors with the coefficient of ``torch.nn.utils.clip_grads_with_norm_``. Through DTensor
    # the multiply is dispatched tensor by tensor, and on CUDA an FP64 coefficient makes it run in the
    # broadcasting kernel. CUDA rounds that coefficient to the dtype of the gradient before it multiplies, so
    # casting it here keeps the values and selects the vectorized kernel. CPU multiplies in higher precision
    # and keeps the FP64 coefficient.
    coefficient = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    local_grads: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for _, group_params in sharding_groups.values():
        for p in group_params:
            g = p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
            local_grads.setdefault((g.device, g.dtype), []).append(g)
    for (device, dtype), grads in local_grads.items():
        scale = coefficient.to(device=device, dtype=dtype if device.type == "cuda" else None)
        if foreach is False:
            for g in grads:
                g.mul_(scale)
        else:
            torch._foreach_mul_(grads, scale)

    return total_norm


@torch.no_grad()
def clip_grad_norm(
    max_grad_norm: float | None,
    model_parts: list[torch.nn.Module],
    *,
    norm_type: float = 2.0,
    pp_enabled: bool = False,
    device_mesh: DeviceMesh | None = None,
    pp_axis_name: str | None = None,
    moe_mesh: DeviceMesh | None = None,
    ep_axis_name: str | None = None,
    ep_param_ids: set[int] | None = None,
    foreach: bool = True,
    use_torch_clip_grad_norm: bool = False,
    grad_norm_backend: _GradNormBackend = "triton",
) -> torch.Tensor | float:
    """Apply sharding-aware gradient clipping.

    Handles all parallelism strategies (TP, PP, EP/MoE) with automatic sharding-aware grouping.
    Returns the gradient norm as a scalar tensor on the gradients' device, or 0.0 if clipping is skipped.
    This function does not synchronize TP-replicated gradients; optimizer loops
    must do that exactly once before calling this function.

    This function automatically:
    - Groups parameters by sharding pattern (device mesh + placements)
    - Computes norms correctly across different sharding strategies
    - Handles MoE with separate DP/EP meshes
    - Reduces norms across pipeline parallel stages when enabled

    Args:
        max_grad_norm: Maximum gradient norm. If None, skips clipping.
        model_parts: List of model modules to clip.
        norm_type: Type of norm to use (default: 2.0 for L2).
        pp_enabled: Whether pipeline parallelism is enabled.
        device_mesh: Device mesh for parallelism.
        pp_axis_name: Pipeline parallel axis name.
        moe_mesh: Optional MoE mesh. TE grouped expert parameters don't carry
            the EP axis on their own mesh (they are plain tensors, or DTensors
            sharded only over ep_shard), so without this their norm
            contribution is never reduced across EP and every EP group clips
            with a different "global" norm.
        ep_axis_name: Name of the expert-parallel axis in ``moe_mesh``.
        ep_param_ids: Optional precomputed result of
            ``_ep_local_expert_param_ids`` (callers that already scanned the
            modules pass it to avoid a second walk); derived when omitted.
        foreach: Whether to use foreach implementation for clipping.
        use_torch_clip_grad_norm: Use PyTorch's optimized regular-tensor clipping path when possible.
        grad_norm_backend: Local L2 reducer, either ``"triton"`` or ``"te"``.

    Returns:
        Scalar tensor containing the total gradient norm without synchronizing it to the host,
        or 0.0 when clipping is disabled.
    """
    if max_grad_norm is None:
        return 0.0

    # Collect all parameters
    parameters = [p for m in model_parts for p in m.parameters() if p.requires_grad]

    # Determine pp_mesh if PP is enabled
    pp_mesh = None
    if pp_enabled:
        assert pp_axis_name is not None, "pp_axis_name must be provided when pp_enabled is True"
        pp_mesh = device_mesh[pp_axis_name] if device_mesh is not None else None

    # Identify expert params whose grads differ across the EP axis without
    # carrying it on their own mesh. Structural (module marker), so every EP
    # rank derives the identical answer regardless of this step's grad state:
    # collective participation must be rank-uniform or peers hang.
    ep_mesh = None
    if moe_mesh is not None and ep_axis_name:
        try:
            from nemo_automodel.components.distributed.mesh_utils import get_flat_mesh

            candidate_mesh = get_flat_mesh(moe_mesh, ep_axis_name)
        except KeyError:
            candidate_mesh = None
        # get_flat_mesh can hand a non-member rank another stage's mesh; only
        # members may join its collectives.
        if candidate_mesh is not None and candidate_mesh.size() > 1 and candidate_mesh.get_coordinate() is not None:
            ep_mesh = candidate_mesh
    if ep_mesh is not None:
        if ep_param_ids is None:
            ep_param_ids = _ep_local_expert_param_ids(model_parts, ep_axis_name)
        if not ep_param_ids:
            ep_mesh = None
            ep_param_ids = None
    else:
        ep_param_ids = None

    can_use_torch_clip = (
        use_torch_clip_grad_norm and grad_norm_backend == "triton" and pp_mesh is None and ep_param_ids is None
    )
    if can_use_torch_clip:
        for p in parameters:
            if isinstance(p, DTensor) or isinstance(p.grad, DTensor):
                can_use_torch_clip = False
                break

    if can_use_torch_clip:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            parameters,
            max_grad_norm,
            norm_type=norm_type,
            error_if_nonfinite=False,
            foreach=foreach,
        )
    else:
        # Use the sharding-aware implementation for DTensor, PP, EP, and mixed placement cases.
        grad_norm = _clip_grad_norm_impl(
            parameters=parameters,
            max_norm=max_grad_norm,
            norm_type=norm_type,
            error_if_nonfinite=False,
            foreach=foreach,
            pp_mesh=pp_mesh,
            ep_mesh=ep_mesh,
            ep_param_ids=ep_param_ids,
            grad_norm_backend=grad_norm_backend,
        )

    return grad_norm


def prepare_for_grad_accumulation(model_parts: list[torch.nn.Module], pp_enabled: bool = False) -> None:
    """Prepare model parts before starting gradient accumulation.

    This is typically called once at the start of gradient accumulation to prepare
    FSDP states for the upcoming forward and backward passes.

    Args:
        model_parts: List of model parts (modules) to prepare.
        pp_enabled: Whether pipeline parallelism is enabled.
    """
    set_is_optim_step(False)
    set_is_first_microbatch(True)
    if pp_enabled:
        return

    for mp in model_parts:
        fn = getattr(mp, "prepare_for_grad_accumulation", None)
        if callable(fn):
            fn(pp_enabled=pp_enabled)


def prepare_after_first_microbatch() -> None:
    """Disable first-microbatch flag after the first forward-backward pass.

    Called after the first microbatch in gradient accumulation so that
    subsequent microbatches reuse cached FP8 weights instead of re-quantizing.
    """
    set_is_first_microbatch(False)


def prepare_for_final_backward(model_parts: list[torch.nn.Module], pp_enabled: bool = False) -> None:
    """Prepare model parts before the final backward pass.

    This is typically called before the final gradient accumulation step to prepare
    FSDP states for gradient synchronization and resharding.

    Args:
        model_parts: List of model parts (modules) to prepare.
        pp_enabled: Whether pipeline parallelism is enabled.
    """
    set_is_optim_step(True)
    if pp_enabled:
        return

    for mp in model_parts:
        fn = getattr(mp, "prepare_for_final_backward", None)
        if callable(fn):
            fn(pp_enabled=pp_enabled)


def get_expert_tp_replication_factor(
    model_parts: list[torch.nn.Module],
    device_mesh: DeviceMesh | None,
) -> int:
    """Return the TP token-replication factor for custom-MoE expert gradients.

    The custom-MoE tensor-parallel path keeps the token path (attention,
    router) replicated across TP ranks, so every TP rank feeds the same tokens
    into the expert-parallel all-gather and each expert gradient is accumulated
    ``tp_size`` times. ``scale_grads_and_clip_grad_norm`` divides expert
    gradients by this factor to restore the correct scale.
    """
    if device_mesh is None or "tp" not in (device_mesh.mesh_dim_names or ()):
        return 1
    tp_size = device_mesh["tp"].size()
    if tp_size <= 1:
        return 1
    if any(getattr(part, "_nemo_moe_tp_requires_replica_sync", False) for part in model_parts):
        return int(tp_size)
    return 1


@torch.no_grad()
def scale_grads_and_clip_grad_norm(
    max_grad_norm: float | None,
    model_parts: list[torch.nn.Module],
    *,
    norm_type: float = 2.0,
    pp_enabled: bool = False,
    device_mesh: DeviceMesh | None = None,
    moe_mesh: DeviceMesh | None = None,
    ep_axis_name: str | None = None,
    pp_axis_name: str | None = None,
    foreach: bool = True,
    num_label_tokens: int | None = None,
    dp_group_size: int | None = None,
    expert_tp_replication_factor: int = 1,
    use_torch_clip_grad_norm: bool = False,
    grad_norm_backend: _GradNormBackend = "triton",
) -> torch.Tensor | float:
    """Scale gradients for PP/EP, then clip.

    The caller must synchronize TP-replicated gradients once after accumulation
    and before calling this function. This helper does not synchronize replicas.
    Parameters a model shards itself (for example an Engram table routed over an
    owner group) arrive here already averaged by the model's own backward.

    - PP scaling: divide all local grads by (num_label_tokens / dp_group_size).
    - EP scaling: for parameters on the expert axis, divide grads by
      ``(dp_group_size / ep_shard_size) * expert_tp_replication_factor``.
    - Finally, perform grad clipping with PP/EP-aware reductions.

    Args:
        max_grad_norm: Maximum global gradient norm, or None to skip clipping.
        model_parts: Model modules whose parameters have gradients of arbitrary shape.
            Gradients retain their original local or DTensor layout and are scaled in place.
        norm_type: Norm order.
        pp_enabled: Whether pipeline-parallel normalization is required.
        device_mesh: Training mesh used for gradient norm reductions.
        moe_mesh: Expert-parallel mesh used to normalize expert gradients.
        ep_axis_name: Expert axis in the parameter mesh.
        pp_axis_name: Pipeline axis in the training mesh.
        foreach: Whether to use foreach for in-place clipping.
        num_label_tokens: Global supervised-token count for PP normalization.
        dp_group_size: Data-parallel group size, including CP when configured.
        expert_tp_replication_factor: Number of identical TP copies of expert tokens.
        use_torch_clip_grad_norm: Prefer PyTorch's regular-tensor clipping fast path.
        grad_norm_backend: Local L2 reducer, either ``"triton"`` or ``"te"``.

    Returns:
        Scalar tensor containing the total gradient norm without synchronizing it to the host,
        or 0.0 when clipping is disabled.
    """

    # Precompute scale factors
    pp_divisor: float | None = None
    if pp_enabled and num_label_tokens is not None and dp_group_size is not None:
        if dp_group_size != 0:
            candidate = num_label_tokens / dp_group_size
            pp_divisor = float(candidate) if candidate != 0 else None

    if not isinstance(expert_tp_replication_factor, int) or isinstance(expert_tp_replication_factor, bool):
        raise TypeError("expert_tp_replication_factor must be an integer")
    if expert_tp_replication_factor < 1:
        raise ValueError("expert_tp_replication_factor must be >= 1")

    ep_ratio: float | None = None
    if moe_mesh is not None and dp_group_size is not None:
        mesh_names = getattr(moe_mesh, "mesh_dim_names", None)
        ep_shard_size = moe_mesh["ep_shard"].size() if (mesh_names is not None and "ep_shard" in mesh_names) else 1
        if ep_shard_size > 0:
            ep_ratio = float(dp_group_size) / float(ep_shard_size)
            ep_ratio *= float(expert_tp_replication_factor)

    # One structural scan shared by the EP grad scaling below and the EP norm
    # reduction inside clipping.
    ep_param_ids = _ep_local_expert_param_ids(model_parts, ep_axis_name) if moe_mesh is not None else None

    # Single pass over parameters to collect the gradients each scaling applies to. The
    # divisions themselves run as one torch._foreach_div_ per device and dtype, not one
    # op per gradient: TE grouped experts alone hold thousands of tensors.
    if pp_divisor is not None or ep_ratio is not None:
        pp_scaled_gradients: list[torch.Tensor] = []
        ep_scaled_gradients: list[torch.Tensor] = []
        for mp in model_parts:
            for p in mp.parameters():
                if p.grad is None:
                    continue
                if pp_divisor is not None:
                    pp_scaled_gradients.append(_local_gradient(p.grad))
                if ep_ratio is not None:
                    # Scale expert gradients by the FSDP/EP ratio and by any
                    # identical TP token replicas that were gathered inside EP.
                    # DTensor experts carrying the EP axis: check their mesh.
                    # TE grouped experts (never DTensor-wrapped on EP): the
                    # structural marker set collected above.
                    p_mesh = getattr(p, "device_mesh", None)
                    p_mesh_names = getattr(p_mesh, "mesh_dim_names", None)
                    is_ep_sharded_dtensor = (
                        isinstance(p, DTensor)
                        and isinstance(p.grad, DTensor)
                        and bool(ep_axis_name)
                        and p_mesh_names is not None
                        and ep_axis_name in p_mesh_names
                    )
                    is_expert_param = ep_param_ids is not None and id(p) in ep_param_ids
                    if is_ep_sharded_dtensor or is_expert_param:
                        ep_scaled_gradients.append(_local_gradient(p.grad))
        if pp_divisor is not None:
            _foreach_div_by_device_and_dtype(pp_scaled_gradients, pp_divisor)
        if ep_ratio is not None:
            _foreach_div_by_device_and_dtype(ep_scaled_gradients, ep_ratio)

    # Clip with the existing PP/EP-aware helper
    return clip_grad_norm(
        max_grad_norm,
        model_parts,
        norm_type=norm_type,
        pp_enabled=pp_enabled,
        device_mesh=device_mesh,
        pp_axis_name=pp_axis_name,
        moe_mesh=moe_mesh,
        ep_axis_name=ep_axis_name,
        ep_param_ids=ep_param_ids,
        foreach=foreach,
        use_torch_clip_grad_norm=use_torch_clip_grad_norm,
        grad_norm_backend=grad_norm_backend,
    )


def _reject_presketch_gradient_scaling(model_parts: list[torch.nn.Module], clip_kwargs: dict[str, Any]) -> None:
    """Reject layouts whose gradients ``scale_grads_and_clip_grad_norm`` would pre-scale.

    The sketch path bypasses that helper, so expert-parallel ratio scaling and model-owned
    gradient divisors would be silently skipped.
    """
    moe_mesh = clip_kwargs.get("moe_mesh")
    ep_axis_name = clip_kwargs.get("ep_axis_name")
    mesh_names = getattr(moe_mesh, "mesh_dim_names", None) or ()
    expert_parallel = (
        moe_mesh is not None and bool(ep_axis_name) and ep_axis_name in mesh_names and moe_mesh[ep_axis_name].size() > 1
    )
    owner_scaled = any(
        getattr(parameter, "_nemo_model_owned_grad_divisor", None) is not None
        for model_part in model_parts
        for parameter in model_part.parameters()
    )
    if expert_parallel or owner_scaled:
        raise RuntimeError("gradient sketch does not support expert parallelism or owner-scaled gradients")


def clip_grads_for_optimizers(
    optimizers: list[torch.optim.Optimizer],
    max_grad_norm: float | None,
    model_parts: list[torch.nn.Module],
    *,
    dp_group: Any = None,
    **clip_kwargs: Any,
) -> torch.Tensor | float:
    """Clip gradients the way the configured optimizers require.

    Gradient-sketch optimizers own their gradients (sketches plus native grads) and
    synchronize them as part of clipping; everything else goes through
    :func:`scale_grads_and_clip_grad_norm` with ``clip_kwargs`` forwarded verbatim.

    Args:
        optimizers: Optimizers built for ``model_parts`` (one per part).
        max_grad_norm: Clip threshold, or ``None`` to only measure.
        model_parts: Model parts whose parameters the optimizers update.
        dp_group: Data-parallel process group used by sketch synchronization.
        **clip_kwargs: Keyword arguments for ``scale_grads_and_clip_grad_norm``.

    Returns:
        The pre-clip global norm.

    Raises:
        ValueError: If sketch and non-sketch optimizers are mixed.
        RuntimeError: If sketch optimizers are used with expert parallelism or owner-scaled gradients.
    """
    sketch_optimizers = [o for o in optimizers if isinstance(o, SketchClippingOptimizer)]
    if sketch_optimizers and len(sketch_optimizers) != len(optimizers):
        raise ValueError("Cannot mix gradient-sketch optimizers with other optimizers across model parts")
    if sketch_optimizers:
        _reject_presketch_gradient_scaling(model_parts, clip_kwargs)
        norms = [o.synchronize_and_clip(dp_group, max_grad_norm) for o in sketch_optimizers]
        return torch.stack(norms).square().sum().sqrt() if len(norms) > 1 else norms[0]
    return scale_grads_and_clip_grad_norm(max_grad_norm, model_parts, **clip_kwargs)


def move_to_device(model: torch.nn.Module, device: torch.device | str) -> None:
    """Move a model and its buffers to a device and release stale CUDA cache."""
    # FSDP modules do not move buffers to the device automatically
    for v in model.buffers():
        v.data = v.data.to(device)
    model.to(device)
    gc.collect()
    torch.cuda.empty_cache()


class ScopedModuleOffloading:
    """Context manager that temporarily moves a module between CPU and CUDA."""

    def __init__(self, model: torch.nn.Module, enabled: bool = False) -> None:
        self.model = model
        self.enabled = enabled

    def __enter__(self) -> ScopedModuleOffloading:
        if self.enabled:
            move_to_device(self.model, "cuda")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> bool:
        if self.enabled:
            move_to_device(self.model, "cpu")
        return False  # Re-raise exceptions by default
