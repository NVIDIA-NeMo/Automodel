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

# Track 3 protocol, MIT, Copyright (c) 2024 Keller Jordan.
# https://github.com/KellerJordan/modded-nanogpt/tree/5b957bb4bc594be249c50a70e350e659b32075fb
# records/track_3_optimization/results/{20260430_adamh,20260430_muonh}/*.txt and
# {a63a68d1-24aa-4a22-af9a-224e43209ea4,1bd8db7a-f3a3-4195-856d-cab7e0816443}.txt.
# See examples/llm_pretrain/track3 for the source manifest and MIT notice.

"""Hyperball matrix updates from Wen et al., arXiv:2606.16899, Algorithm 1."""

from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import NotRequired, TypedDict, overload

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.optim.adamw import adamw

from nemo_automodel.shared.import_utils import safe_import
from nemo_automodel.shared.matrix_layout import PackedMatrixModule, RoutingMatrixModule

_HAS_DION, _dion = safe_import("dion")
if _HAS_DION:
    from dion.opt_utils import AsyncTask, create_param_batches

_MuonBase = _dion.Muon if _HAS_DION else torch.optim.Optimizer


# Formula from Wen et al., arXiv:2606.16899v2, Figure 4, modded-nanogpt Track 3
# result 5 at KellerJordan/modded-nanogpt@5b957bb4bc594be249c50a70e350e659b32075fb.
@torch.compile(fullgraph=True)
def track3_newton_schulz(update: Tensor, epsilon: Tensor | float) -> Tensor:
    """Apply the Hyperball Track 3 twelve-step quintic to independent BF16 matrices.

    Args:
        update: Gathered direction, shaped ``[..., out, in]``.
        epsilon: Dion callback argument. The published operator fixes its normalizer at 1e-7.

    Returns:
        Orthogonalized BF16 directions in the input's orientation.
    """
    short_rows = update.shape[-2] <= update.shape[-1]
    matrix = update.bfloat16()
    if not short_rows:
        matrix = matrix.mT
    matrix = matrix / (matrix.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(12):
        gram = matrix @ matrix.mT
        correction = (-1.5 * gram) + (0.5 * gram) @ gram
        matrix = 2 * matrix + correction @ matrix
    return matrix if short_rows else matrix.mT


def _local(value: Tensor) -> Tensor:
    """Return this rank's shard of a DTensor, or a plain tensor unchanged, with the same dtype and device."""
    return value.to_local() if isinstance(value, DTensor) else value


@dataclass
class HyperballLayout:
    """Module-declared exceptions to the one-matrix-per-parameter rule, keyed by ``id(parameter)``.

    Attributes:
        routing: Routing matrices (:class:`RoutingMatrixModule`), which stay on the auxiliary optimizer.
        packed: Number of logical matrices in each packed parameter (:class:`PackedMatrixModule`).
    """

    routing: set[int] = field(default_factory=set)
    packed: dict[int, int] = field(default_factory=dict)


def _check_packed_sharding(weight: Tensor) -> None:
    """Reject a packed DTensor weight of shape ``[..., rows, packed * cols]`` sharded along its last axis.

    Args:
        weight: Packed weight; a plain tensor or a DTensor that is replicated or sharded on another axis passes.

    Raises:
        ValueError: If ``weight`` is a DTensor sharded along its last axis over more than one rank.
    """
    # Narrowing a sharded column axis can produce a replicated copy instead of a writable view.
    if isinstance(weight, DTensor) and any(
        isinstance(placement, Shard)
        and placement.dim % weight.ndim == weight.ndim - 1
        and weight.device_mesh.size(axis) > 1
        for axis, placement in enumerate(weight.placements)
    ):
        raise ValueError(
            "Hyperball cannot update packed matrices sharded along their last axis. "
            "Shard the experts or input rows instead."
        )


def hyperball_layout(model: nn.Module) -> HyperballLayout:
    """Collect the routing and packed matrix parameters that ``model``'s modules declare.

    Args:
        model: Model part whose direct module parameters are inspected.

    Returns:
        The layout exceptions of the trainable parameters with two or more dimensions.
    """
    layout = HyperballLayout()
    for module in model.modules():
        counts = module.packed_matrix_counts() if isinstance(module, PackedMatrixModule) else {}
        for name, param in module.named_parameters(recurse=False):
            if not param.requires_grad or param.ndim < 2:
                continue
            if isinstance(module, RoutingMatrixModule):
                layout.routing.add(id(param))
            elif counts.get(name, 1) > 1:
                _check_packed_sharding(param)
                layout.packed[id(param)] = counts[name]
    return layout


def _matrix_norm(value: Tensor, packed: int = 1) -> Tensor:
    """Compute one Frobenius norm per logical matrix, retaining expert shards.

    Args:
        value: Tensor of shape ``[..., rows, packed * columns]``; a DTensor keeps its global shape.
        packed: Number of logical matrices stored side by side along the last axis.

    Returns:
        Norms of shape ``[..., 1, packed]``.
    """
    if packed > 1:
        width = value.shape[-1] // packed
        return torch.cat([_matrix_norm(value.narrow(-1, i * width, width)) for i in range(packed)], dim=-1)
    # On large CPU matrices FP32 vector_norm can lose more than a warmup step to reduction error.
    # Use the same sum of squares as sharded weights, retaining the allocation-free local GPU norm.
    if isinstance(value, DTensor) or value.device.type == "cpu":
        squares = value.float().square().sum(dim=(-2, -1), keepdim=True)
        if isinstance(squares, DTensor):
            placements = [Replicate() if p.is_partial() else p for p in squares.placements]
            squares = squares.redistribute(placements=placements)
        return squares.sqrt()
    return torch.linalg.vector_norm(value.float(), dim=(-2, -1), keepdim=True)


def _per_column(value: Tensor, width: int) -> Tensor:
    """Repeat local ``[..., 1, packed]`` per-matrix values to ``[..., 1, packed * width]``, one per stored column."""
    local = _local(value)
    return local if local.shape[-1] == 1 else local.repeat_interleave(width, dim=-1)


def _radius(weight: Tensor, packed: int = 1) -> Tensor:
    """Measure the Frobenius norm of every logical matrix of a constrained weight.

    Args:
        weight: FP32 weight of shape ``[..., rows, packed * cols]``; leading axes index experts. A plain
            tensor, or a DTensor whose last axis is not sharded when ``packed > 1``.
        packed: Number of logical matrices stored side by side along the last axis.

    Returns:
        FP32 norms of shape ``[..., 1, packed]`` on ``weight``'s device: a plain tensor for a plain weight, a
        DTensor for a DTensor weight (sharded like the expert axes; replicated after the sum over a sharded
        matrix axis).

    Raises:
        ValueError: If ``weight`` is not FP32, is a packed DTensor sharded along its last axis, has a last
            axis that ``packed`` does not divide, or holds a matrix whose norm is zero or not finite.
    """
    if weight.dtype != torch.float32:
        raise ValueError("Hyperball requires FP32 optimizer weights.")
    if packed > 1:
        # Directly constructed parameter groups bypass model layout discovery.
        _check_packed_sharding(weight)
    if weight.shape[-1] % packed:
        raise ValueError(f"Cannot split the last axis of shape {tuple(weight.shape)} into {packed} packed matrices.")
    radius = _matrix_norm(weight, packed)
    if not (torch.isfinite(_local(radius)) & (_local(radius) > 0)).all():
        raise ValueError("Hyperball requires nonzero initial norm for each constrained matrix.")
    return radius


def _apply_step(weight: Tensor, descent: Tensor, radius: Tensor, lr: float, packed: int = 1) -> None:
    """Apply the signed base direction, then retract each logical matrix onto its initial sphere.

    Args:
        weight: FP32 weight of shape ``[..., rows, packed * cols]``, updated in place; a plain tensor or a
            DTensor, whose local shard is written.
        descent: Direction with the shape, device and placement of ``weight``.
        radius: FP32 initial norms of shape ``[..., 1, packed]`` from :func:`_radius`, placed like its output.
        lr: Step length as a fraction of each matrix's radius.
        packed: Number of logical matrices stored side by side along the last axis.
    """
    if lr == 0:
        return
    width = weight.shape[-1] // packed
    norm = _per_column(_matrix_norm(descent, packed), width)
    r = _per_column(radius, width)
    # A zero direction implies no step. A zero trial (parallel update) keeps the previous weight.
    scale = torch.where(norm != 0, lr * r / norm, 0)
    trial = weight.detach().clone()
    _local(trial).addcmul_(_local(descent), scale)
    trial_norm = _per_column(_matrix_norm(trial, packed), width)
    projected = _local(trial) * (r / trial_norm.clamp_min(torch.finfo(r.dtype).tiny))
    _local(weight).copy_(torch.where((norm != 0) & (trial_norm != 0), projected, _local(weight)))


def materialize_adamh_radii(optimizer: torch.optim.Optimizer) -> None:
    """Fill missing checkpoint radii only for constrained matrices with Adam state.

    AutoModel's DCP wrapper initializes the step and moments before requesting the state dict.
    A plain state_dict() must leave unused parameters lazy because Adam cannot restore a state
    containing only the radius.

    Args:
        optimizer: AdamH optimizer whose initialized states receive the FP32 per-matrix norms
            returned by :func:`_radius` in place.
    """
    for group in optimizer.param_groups:
        if not group.get("hyperball", False):
            continue
        for p in group["params"]:
            state = optimizer.state.get(p)
            if state and "initial_radius" not in state:
                state["initial_radius"] = _radius(p.detach(), group.get("packed_matrices", 1))


class AdamH(torch.optim.AdamW):
    """Adam directions on a fixed Frobenius sphere, with ordinary auxiliary AdamW."""

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @overload
    def step(self, closure: Callable[[], Tensor]) -> Tensor: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float | Tensor] | None = None) -> float | Tensor | None:
        """Run native Adam on zeroed direction buffers for constrained FP32 matrices.

        Constrained parameters are FP32 of shape ``[..., rows, packed * cols]``; other parameters take
        ordinary AdamW updates. Parameters, gradients and moments share shape, device and placement; for
        DTensors Adam runs on the local shards, and each ``initial_radius`` is the FP32 ``[..., 1, packed]``
        output of :func:`_radius`.

        Args:
            closure: Optional callable that recomputes the loss.

        Returns:
            The closure's loss, or None without a closure.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                constrained = group.get("hyperball", p.ndim >= 2)
                packed = group.get("packed_matrices", 1)
                if "step" not in state:
                    state["step"] = torch.zeros((), device=p.device if group["fused"] else "cpu", dtype=torch.float32)
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    if group["amsgrad"]:
                        state["max_exp_avg_sq"] = torch.zeros_like(p)
                if constrained and "initial_radius" not in state:
                    state["initial_radius"] = _radius(p, packed)
                target = torch.zeros_like(p) if constrained else p
                adamw(
                    [_local(target)],
                    [_local(p.grad)],
                    [_local(state["exp_avg"])],
                    [_local(state["exp_avg_sq"])],
                    [_local(state["max_exp_avg_sq"])] if group["amsgrad"] else [],
                    [state["step"]],
                    amsgrad=group["amsgrad"],
                    beta1=beta1,
                    beta2=beta2,
                    lr=1.0 if constrained else group["lr"],
                    weight_decay=0.0 if constrained else group["weight_decay"],
                    eps=group["eps"],
                    maximize=False,
                    foreach=group["foreach"],
                    fused=group["fused"],
                )
                if constrained:
                    _apply_step(p, target, state["initial_radius"], group["lr"], packed)
        return loss


class _MatrixGroup(TypedDict):
    params: list[Tensor]
    lr: float
    weight_decay: float
    matrix_transposed: bool
    packed_matrices: NotRequired[int]


class MuonH(_MuonBase):
    """Reuse Dion momentum, Newton-Schulz and redistribution for Hyperball."""

    def _create_muon_tasks(
        self, param_groups: list[_MatrixGroup], algo_name: str = "muon"
    ) -> Generator["AsyncTask", None, None]:
        for group in param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            for batch in create_param_batches(params, self._world_size):
                yield AsyncTask(self._hyperball_batch(batch, group, algo_name))

    def _hyperball_batch(
        self, params: list[Tensor], group: _MatrixGroup, algo_name: str
    ) -> Generator[None, None, None]:
        """Orthogonalize one Dion batch of directions and apply them on each matrix's initial sphere.

        Args:
            params: FP32 matrix parameters of shape ``[..., rows, packed * cols]`` with gradients of the same
                shape, device and placement; plain tensors or DTensors as Dion batches them.
            group: The parameters' group; ``packed_matrices`` gives ``packed``.
            algo_name: Dion state key of the group's algorithm.

        Yields:
            None at each point where Dion's communication tasks yield.
        """
        # With LR=1, decay=0 and zero target weights Dion writes the signed
        # orthogonalized direction. Bound scratch space by its existing batch size.
        packed = group.get("packed_matrices", 1)
        directions, targets = [], []
        try:
            for p in params:
                grad = p.grad
                assert grad is not None  # _create_muon_tasks selects only parameters with gradients.
                state = self._get_or_initialize_state(p, algo_name)
                if "initial_radius" not in state:
                    state["initial_radius"] = _radius(p, packed)
                direction = torch.zeros_like(p)
                directions.append(direction)
                if packed == 1:
                    direction.grad = grad
                    self.state[direction] = state
                    targets.append(direction)
                    continue
                # Each packed matrix is orthogonalized on its own. The column views write the
                # momentum and the direction through to the full tensors.
                width = p.shape[-1] // packed
                for i in range(packed):
                    target = direction.narrow(-1, i * width, width)
                    target.grad = grad.narrow(-1, i * width, width)
                    self.state[target] = {"momentum": state["momentum"].narrow(-1, i * width, width)}
                    targets.append(target)
            unit_group = dict(group, params=targets, lr=1.0, adjust_lr=None, weight_decay=0.0)
            for task in super()._create_muon_tasks([unit_group], algo_name):
                while task.run():
                    yield
            for p, direction in zip(params, directions, strict=True):
                _apply_step(p, direction, self.state[p]["initial_radius"], group["lr"], packed)
        finally:
            for target in targets:
                del self.state[target]


def materialize_muonh_radii(optimizer: MuonH) -> None:
    """Initialize Dion state and missing radii for every Muon matrix before checkpointing.

    Args:
        optimizer: MuonH optimizer whose matrix states receive the FP32 per-matrix norms
            returned by :func:`_radius` in place. Auxiliary groups are left untouched.
    """
    for group in optimizer.param_groups:
        if group.get("algorithm") != "muon":
            continue
        for p in group["params"]:
            state = optimizer._get_or_initialize_state(p, "muon")
            if "initial_radius" not in state:
                state["initial_radius"] = _radius(p.detach(), group.get("packed_matrices", 1))
