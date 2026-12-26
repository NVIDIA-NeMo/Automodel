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

"""Muon with Polar Express orthogonalization for FSDP2 and expert parallelism.

The update is that of ``Muon`` in NVIDIA's Emerging-Optimizers (v0.4.0) as Megatron-LM configures it with
``muon_coefficient_type: polar_express`` and ``muon_scale_mode: spectral``. For a matrix W with gradient G::

    W <- W - lr * weight_decay * W
    M <- momentum * M + (1 - momentum) * G
    W <- W - lr * update_scale * sqrt(max(rows, columns)) * orthogonalize(M)

Fused projections, such as Q, K and V in one weight, are orthogonalized part by part. Everything that is not
the weight of a linear map (embeddings, the output head, routers, norms, biases, learned tables) is updated
by AdamW at the same learning rate. Master weights and optimizer state are FP32; orthogonalization is BF16.

Orthogonalizing needs whole matrices. A matrix that FSDP2 splits over ranks is sent to one of them, which
orthogonalizes it and sends every rank its slice of the result. Slices may be uneven or empty, so any
number of ranks works.
"""

import logging
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.tensor import DTensor, Shard
from torch.optim import Optimizer
from torch.optim.adamw import adamw

logger = logging.getLogger(__name__)

# Polar Express (https://arxiv.org/abs/2505.16932) with the 1.01 safety factor of its Algorithm 1 folded in.
# The last row is the fixed point and repeats for further steps. These values are from
# https://github.com/NVIDIA-NeMo/Emerging-Optimizers (Apache-2.0), revision
# 925e1bfe32b37f5e3d52afdbeb24cfaf2df85c00 (v0.4.0),
# emerging_optimizers/orthogonalized_optimizers/muon_utils.py.
_POLAR_EXPRESS = (
    (8.2051, -22.9019, 16.4607),
    (4.0664, -2.8612, 0.5184),
    (3.9096, -2.8234, 0.5250),
    (3.2856, -2.4153, 0.4853),
    (2.2779, -1.6198, 0.3985),
    (1.8726, -1.2307, 0.3585),
    (1.8564, -1.2132, 0.3568),
    (1.8750, -1.2500, 0.3750),
)
_NORM_EPS = 1e-15
# Matrices orthogonalized together, and FP32 elements each rank sends in one exchange (1 GiB).
_BATCH = 32
_EXCHANGE_ELEMENTS = 1 << 28


def orthogonalize(matrices: Tensor, steps: int) -> Tensor:
    """Replace each matrix by (nearly) its closest orthogonal matrix.

    Args:
        matrices: FP32 tensor of shape ``[batch, rows, columns]``; not modified.
        steps: Number of Polar Express iterations.

    Returns:
        New BF16 tensor of the same shape. An all-zero matrix stays zero.
    """
    transpose = matrices.shape[-2] > matrices.shape[-1]
    x = matrices.mT if transpose else matrices
    x = torch.nn.functional.normalize(x, p=2, dim=(-2, -1), eps=_NORM_EPS).to(torch.bfloat16)
    for step in range(steps):
        a, b, c = _POLAR_EXPRESS[min(step, len(_POLAR_EXPRESS) - 1)]
        gram = x @ x.mT
        x = torch.baddbmm(x, torch.baddbmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
    return x.mT if transpose else x


def _local(tensor: Tensor) -> Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _matrices(tensor: Tensor) -> Tensor:
    """View a parameter-shaped tensor's local shard as ``[matrices, rows, columns]``; it may be empty."""
    local = _local(tensor)
    return local.view(math.prod(local.shape[:-2]), *local.shape[-2:])


def _like(param: Tensor, local: Tensor) -> Tensor:
    """Give ``local``, a tensor shaped like the parameter's local shard, the parameter's sharding."""
    if not isinstance(param, DTensor):
        return local
    return DTensor.from_local(
        local, param.device_mesh, param.placements, run_check=False, shape=param.shape, stride=param.stride()
    )


class _Sharding(NamedTuple):
    """The one matrix axis of a parameter that is split over ranks, if any."""

    axis: int | None
    """-2 or -1, or None when this rank holds its matrices whole."""
    group: dist.ProcessGroup | None
    rank: int
    ranks: int


def _matrix_sharding(param: Tensor) -> _Sharding:
    """Find how a parameter of shape ``[..., rows, columns]`` splits its matrices over ranks.

    Leading axes (experts) may be split over other ranks as well: each rank updates its own.
    """
    found = _Sharding(None, None, 0, 1)
    if not isinstance(param, DTensor):
        return found
    for mesh_dim, placement in enumerate(param.placements):
        ranks = param.device_mesh.size(mesh_dim)
        if placement.is_partial():
            raise ValueError("PolarMuon parameters must not have partial placements")
        if ranks == 1 or not isinstance(placement, Shard) or placement.dim % param.ndim < param.ndim - 2:
            continue
        if found.axis is not None:
            raise NotImplementedError("PolarMuon supports matrices split along one axis over one mesh dimension")
        axis = placement.dim % param.ndim - param.ndim
        group = param.device_mesh.get_group(mesh_dim)
        found = _Sharding(axis, group, dist.get_rank(group), ranks)
    return found


def _extent(size: int, rank: int, ranks: int) -> tuple[int, int]:
    """Return the ``[start, end)`` that a DTensor shard of an axis of ``size`` covers on ``rank``."""
    chunk = -(-size // ranks)
    return min(rank * chunk, size), min((rank + 1) * chunk, size)


class _Matrix(NamedTuple):
    """One matrix of a parameter: its only one, or one expert's."""

    param: int
    """Index into the parameters updated together."""
    index: int
    """Index among the parameter's local matrices."""


class PolarMuon(Optimizer):
    """Muon for the matrices of a model and AdamW for the rest; see the module docstring.

    Args:
        params: Parameter groups. A group with ``muon`` true holds parameters of shape
            ``[..., rows, columns]``, whose leading axes are independent matrices; others are updated by
            AdamW. Parameters may be DTensors whose matrices are split along one axis.
        lr: Learning rate of every group without its own.
        weight_decay: Decoupled weight decay of every group without its own.
        momentum: Weight of the running average of gradients that Muon orthogonalizes.
        ns_steps: Polar Express iterations.
        update_scale: Factor on Muon's update. 0.2 gives updates about as large as AdamW's.
        betas: AdamW's moment decay rates.
        eps: AdamW's denominator term.
        row_splits: For fused weights, the row counts of the parts to orthogonalize separately.
    """

    def __init__(
        self,
        params: Iterable[dict[str, Any]],
        *,
        lr: float,
        weight_decay: float = 0.0,
        momentum: float = 0.9,
        ns_steps: int = 16,
        update_scale: float = 0.2,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        row_splits: dict[Tensor, tuple[int, ...]] | None = None,
    ) -> None:
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be at least 1, got {ns_steps}")
        if not 0 <= momentum < 1:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "muon": False,
            "momentum": momentum,
            "ns_steps": ns_steps,
            "update_scale": update_scale,
            "beta1": betas[0],
            "beta2": betas[1],
            "eps": eps,
        }
        super().__init__(params, defaults)
        self._row_splits = dict(row_splits or {})
        self._shardings: dict[Tensor, _Sharding] = {}
        for group in self.param_groups:
            for param in group["params"]:
                if group["muon"]:
                    if param.ndim < 2:
                        raise ValueError(f"Muon needs matrices, got a parameter of shape {tuple(param.shape)}")
                    self._shardings[param] = _matrix_sharding(param)
                    splits = self._row_splits.get(param)
                    if splits is not None and sum(splits) != param.shape[-2]:
                        raise ValueError(f"row_splits {splits} do not add up to {param.shape[-2]} rows")

    # ------------------------------------------------------------------ state

    def _state(self, param: Tensor, muon: bool) -> dict[str, Tensor]:
        """Return a parameter's state, created on first use from its current value."""
        state = self.state[param]
        if not state:
            local = _local(param.detach())
            if param.dtype != torch.float32:
                state["master"] = _like(param, local.float())
            for name in ("momentum_buffer",) if muon else ("exp_avg", "exp_avg_sq"):
                state[name] = _like(param, torch.zeros_like(local, dtype=torch.float32))
            if not muon:
                state["step"] = torch.zeros((), dtype=torch.float32, device=local.device)
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load a state dict, keeping FP32 state that the base class would cast to the parameter's dtype."""
        super().load_state_dict(state_dict)
        saved_ids = [index for group in state_dict["param_groups"] for index in group["params"]]
        params = [param for group in self.param_groups for param in group["params"]]
        for index, param in zip(saved_ids, params, strict=True):
            for name, value in state_dict["state"].get(index, {}).items():
                if isinstance(value, Tensor):
                    self.state[param][name] = value.detach().to(device=param.device, dtype=torch.float32, copy=True)

    # ------------------------------------------------------------------- step

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> None:  # ty: ignore[invalid-method-override]
        """Update every parameter that has a gradient on any rank.

        Args:
            closure: Unsupported; must be None.
        """
        if closure is not None:
            raise ValueError("PolarMuon does not support a closure")
        for group in self.param_groups:
            if group["muon"]:
                self._muon_step(group)
            else:
                self._adamw_step(group)

    def _adamw_step(self, group: dict[str, Any]) -> None:
        params = [param for param in group["params"] if param.grad is not None]
        states = [self._state(param, muon=False) for param in params]
        # A rank may hold no rows of a small parameter.
        held = [(p, s) for p, s in zip(params, states) if _local(p).numel()]
        for state in (state for param, state in zip(params, states) if not _local(param).numel()):
            state["step"] += 1
        if not held:
            return
        weights = [_local(state.get("master", param.detach())) for param, state in held]
        adamw(
            params=weights,
            grads=[_local(param.grad).float() for param, _ in held],
            exp_avgs=[_local(state["exp_avg"]) for _, state in held],
            exp_avg_sqs=[_local(state["exp_avg_sq"]) for _, state in held],
            max_exp_avg_sqs=[],
            state_steps=[state["step"] for _, state in held],
            fused=weights[0].is_cuda,
            amsgrad=False,
            beta1=group["beta1"],
            beta2=group["beta2"],
            lr=float(group["lr"]),
            weight_decay=float(group["weight_decay"]),
            eps=group["eps"],
            maximize=False,
        )
        for (param, state), weight in zip(held, weights):
            if "master" in state:
                _local(param.detach()).copy_(weight)

    def _muon_step(self, group: dict[str, Any]) -> None:
        # Parameters split over the same ranks along the same axis share their exchanges. Every rank
        # walks the groups in the same order, so the collectives match.
        together: dict[tuple[int | None, int], list[Tensor]] = defaultdict(list)
        for param in group["params"]:
            sharding = self._shardings[param]
            together[sharding.axis, id(sharding.group)].append(param)
        for params in together.values():
            sharding = self._shardings[params[0]]
            params = self._with_gradient(params, sharding)
            for param in params:
                momentum = _local(self._state(param, muon=True)["momentum_buffer"])
                if param.grad is None:
                    momentum.mul_(group["momentum"])
                else:
                    momentum.lerp_(_local(param.grad).float(), 1 - group["momentum"])
            if float(group["lr"]) == 0:
                continue  # Neither the decay nor the update would change a weight.
            for param in params:
                weight = _local(self.state[param].get("master", param.detach()))
                weight.mul_(1 - float(group["lr"]) * float(group["weight_decay"]))
            if sharding.axis is None:
                self._update_whole(params, group)
            else:
                self._update_split(params, sharding, group)
            for param in params:
                if "master" in self.state[param]:
                    _local(param.detach()).copy_(_local(self.state[param]["master"]))

    def _with_gradient(self, params: list[Tensor], sharding: _Sharding) -> list[Tensor]:
        """Return the parameters with a gradient on any rank that holds a part of them."""
        has_gradient = [param.grad is not None for param in params]
        if sharding.group is not None:
            flags = torch.tensor(has_gradient, dtype=torch.int32, device=_local(params[0]).device)
            dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=sharding.group)
            has_gradient = flags.tolist()
        return [param for param, present in zip(params, has_gradient) if present]

    def _parts(self, param: Tensor) -> list[tuple[int, int]]:
        """Return the ``[start, end)`` rows of each part of a matrix that is orthogonalized by itself."""
        ends = [0]
        for rows in self._row_splits.get(param, (param.shape[-2],)):
            ends.append(ends[-1] + rows)
        return [(start, end) for start, end in zip(ends, ends[1:]) if end > start]

    def _orthogonalize_parts(self, params: Sequence[Tensor], momenta: Sequence[Tensor], steps: int) -> list[Tensor]:
        """Orthogonalize whole matrices part by part, batching parts of equal shape.

        Args:
            params: The parameter each matrix belongs to.
            momenta: FP32 matrices of shape ``[rows, columns]``.
            steps: Polar Express iterations.

        Returns:
            New BF16 matrices of the same shapes.
        """
        results = [torch.empty_like(momentum, dtype=torch.bfloat16) for momentum in momenta]
        by_shape: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
        for i, (param, momentum) in enumerate(zip(params, momenta)):
            for start, end in self._parts(param):
                by_shape[end - start, momentum.shape[1]].append((i, start, end))
        for parts in by_shape.values():
            for at in range(0, len(parts), _BATCH):
                batch = parts[at : at + _BATCH]
                orthogonal = orthogonalize(torch.stack([momenta[i][a:b] for i, a, b in batch]), steps)
                for (i, a, b), part in zip(batch, orthogonal):
                    results[i][a:b] = part
        return results

    def _apply(self, param: Tensor, index: int, update: Tensor, rows: tuple[int, int], group: dict[str, Any]) -> None:
        """Take a step along an orthogonalized slice of one matrix.

        Args:
            param: The parameter.
            index: Which of its local matrices.
            update: BF16 slice of the orthogonalized matrix, shaped like the local one.
            rows: The ``[start, end)`` rows of the whole matrix that the slice covers.
            group: The parameter's group.
        """
        weight = _matrices(self.state[param].get("master", param.detach()))[index]
        for start, end in self._parts(param):
            a, b = max(start, rows[0]) - rows[0], min(end, rows[1]) - rows[0]
            if a < b:
                scale = group["update_scale"] * math.sqrt(max(end - start, param.shape[-1]))
                weight[a:b].add_(update[a:b].float(), alpha=-float(group["lr"]) * scale)

    def _update_whole(self, params: list[Tensor], group: dict[str, Any]) -> None:
        """Update parameters whose matrices this rank holds whole."""
        matrices = []
        for param in params:
            matrices += [(param, i, m) for i, m in enumerate(_matrices(self.state[param]["momentum_buffer"]))]
        for at in range(0, len(matrices), _BATCH):
            batch = matrices[at : at + _BATCH]
            updates = self._orthogonalize_parts([p for p, _, _ in batch], [m for _, _, m in batch], group["ns_steps"])
            for (param, index, _), update in zip(batch, updates):
                self._apply(param, index, update, (0, param.shape[-2]), group)

    def _update_split(self, params: list[Tensor], sharding: _Sharding, group: dict[str, Any]) -> None:
        """Update parameters whose matrices are split over ranks, in exchanges of limited size."""
        exchange: list[_Matrix] = []
        elements = 0
        for i, param in enumerate(params):
            size = param.shape[-2] * param.shape[-1]
            for index in range(len(_matrices(param.detach()))):
                if exchange and elements + size > _EXCHANGE_ELEMENTS * sharding.ranks:
                    self._exchange(params, exchange, sharding, group)
                    exchange, elements = [], 0
                exchange.append(_Matrix(i, index))
                elements += size
        if exchange:
            self._exchange(params, exchange, sharding, group)

    def _exchange(
        self, params: list[Tensor], matrices: list[_Matrix], sharding: _Sharding, group: dict[str, Any]
    ) -> None:
        """Send each matrix to one rank, orthogonalize it there, and update every rank's slice."""
        axis, process_group, rank, ranks = sharding
        assert axis is not None

        def slice_shape(matrix: _Matrix, of_rank: int) -> tuple[int, int]:
            rows, columns = params[matrix.param].shape[-2:]
            start, end = _extent(rows if axis == -2 else columns, of_rank, ranks)
            return (end - start, columns) if axis == -2 else (rows, end - start)

        # Give each matrix, costliest first, to the rank with the least work so far.
        costs = {}
        for matrix in matrices:
            rows, columns = params[matrix.param].shape[-2:]
            costs[matrix] = min(rows, columns) ** 2 * max(rows, columns)
        load = [0] * ranks
        owned: list[list[_Matrix]] = [[] for _ in range(ranks)]
        for matrix in sorted(matrices, key=lambda m: (-costs[m], m)):
            owner = load.index(min(load))
            load[owner] += costs[matrix]
            owned[owner].append(matrix)

        def momentum(matrix: _Matrix) -> Tensor:
            return _matrices(self.state[params[matrix.param]]["momentum_buffer"])[matrix.index]

        device = _local(params[0]).device
        to_owner = [[slice_shape(matrix, rank) for matrix in owned[owner]] for owner in range(ranks)]
        from_ranks = [[slice_shape(matrix, sender) for matrix in owned[rank]] for sender in range(ranks)]
        slices = [momentum(matrix) for owner in range(ranks) for matrix in owned[owner]]
        received = _all_to_all(slices, to_owner, from_ranks, torch.float32, device, process_group)
        whole = [torch.cat([received[q][k] for q in range(ranks)], dim=axis) for k in range(len(owned[rank]))]
        del received, slices
        mine = self._orthogonalize_parts([params[m.param] for m in owned[rank]], whole, group["ns_steps"])
        del whole
        parts = []
        for receiver in range(ranks):
            for matrix, result in zip(owned[rank], mine):
                start, end = _extent(result.shape[axis], receiver, ranks)
                parts.append(result.narrow(axis, start, end - start))
        returned = _all_to_all(parts, from_ranks, to_owner, torch.bfloat16, device, process_group)
        for owner in range(ranks):
            for matrix, update in zip(owned[owner], returned[owner]):
                param = params[matrix.param]
                rows = _extent(param.shape[-2], rank, ranks) if axis == -2 else (0, param.shape[-2])
                self._apply(param, matrix.index, update, rows, group)


def _all_to_all(
    tensors: Sequence[Tensor],
    send: list[list[tuple[int, int]]],
    receive: list[list[tuple[int, int]]],
    dtype: torch.dtype,
    device: torch.device,
    group: dist.ProcessGroup | None,
) -> list[list[Tensor]]:
    """Exchange matrices of known shapes with every rank of a group.

    Args:
        tensors: What this rank sends: the matrices for rank 0, then those for rank 1, and so on.
        send: The shapes of the matrices sent to each rank.
        receive: The shapes of the matrices received from each rank.
        dtype: Data type of all matrices.
        device: Device of the communication buffers.
        group: The process group.

    Returns:
        The matrices received from each rank.
    """
    width = torch.empty((), dtype=dtype).element_size()
    counts = [[sum(rows * columns for rows, columns in shapes) for shapes in side] for side in (send, receive)]
    outgoing = torch.cat([tensor.reshape(-1) for tensor in tensors] or [torch.empty(0, dtype=dtype, device=device)])
    incoming = torch.empty(sum(counts[1]), dtype=dtype, device=device)
    # Bytes, because not every backend exchanges BF16.
    dist.all_to_all_single(
        incoming.view(torch.uint8),
        outgoing.view(torch.uint8),
        output_split_sizes=[count * width for count in counts[1]],
        input_split_sizes=[count * width for count in counts[0]],
        group=group,
    )
    result = []
    for shapes, block in zip(receive, incoming.split(counts[1])):
        sizes = [rows * columns for rows, columns in shapes]
        result.append([part.view(shape) for part, shape in zip(block.split(sizes), shapes)] if shapes else [])
    return result


@dataclass(frozen=True)
class _Routed:
    """A model's trainable parameters by how they are updated."""

    muon: list[Tensor]
    decayed: list[Tensor]
    """AdamW with weight decay: embeddings, the output head, routers and other tables."""
    undecayed: list[Tensor]
    """AdamW without weight decay: vectors and scalars."""
    row_splits: dict[Tensor, tuple[int, ...]]


def route_parameters(model: torch.nn.Module, is_scalar: Callable[[str], bool] = lambda name: False) -> _Routed:
    """Sort a model's trainable parameters into Muon's and AdamW's.

    Muon gets the weights of ``nn.Linear`` modules and of grouped experts, except the output head. Megatron-LM's
    Muon makes the same split, with ``moe_router_skip_muon``. A module may set ``matrix_row_splits`` to the row
    counts of the projections fused in its weight.

    Args:
        model: The model, after sharding.
        is_scalar: Names of further parameters to give to AdamW.
    """
    from nemo_automodel.shared.matrix_layout import TransposedMatrixModule

    routed = _Routed([], [], [], {})
    seen: set[Tensor] = set()
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    for module_name, module in model.named_modules():
        for name, param in module.named_parameters(recurse=False):
            if not param.requires_grad or param in seen:
                continue
            seen.add(param)
            full_name = f"{module_name}.{name}" if module_name else name
            linear = isinstance(module, torch.nn.Linear) and name == "weight" and module is not head
            experts = isinstance(module, TransposedMatrixModule) and param.ndim == 3
            if (linear or experts) and "lm_head" not in full_name and not is_scalar(full_name):
                routed.muon.append(param)
                splits = getattr(module, "matrix_row_splits", None)
                if splits is not None:
                    routed.row_splits[param] = tuple(splits)
            elif param.ndim > 1:
                routed.decayed.append(param)
            else:
                routed.undecayed.append(param)
    return routed
