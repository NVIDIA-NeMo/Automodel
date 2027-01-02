# Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dynamic replicas for Transformer Engine's per-expert GroupedLinear parameters."""

from typing import TYPE_CHECKING

import torch
from torch.autograd.function import FunctionCtx
from torch.distributed.tensor import DTensor
from torch.utils._python_dispatch import _disable_current_modes

from nemo_automodel.components.moe.eplb_deepep import EPLBEventGuard, Placement
from nemo_automodel.shared.import_utils import safe_import_from

_has_grouped_gemm, _gemm = safe_import_from("transformer_engine.pytorch.cpp_extensions.gemm", "general_grouped_gemm")

if TYPE_CHECKING:
    from nemo_automodel.components.moe.experts import _ExpertGroupedLinear


def require_replica_gemm() -> None:
    """Check the optional TE replica operation before constructing experts on any rank."""
    if not _has_grouped_gemm or not callable(_gemm):
        raise ImportError("Dynamic TE expert replicas require Transformer Engine general_grouped_gemm")


def _weight(linear: "_ExpertGroupedLinear", i: int) -> torch.Tensor:
    value = getattr(linear, f"weight{i}")
    return value.to_local() if isinstance(value, DTensor) else value


class Transfer:
    """Keep packed weights alive until their transfer is ordered on the compute stream."""

    def __init__(self, placement: Placement, packed: tuple[torch.Tensor, ...]) -> None:
        self.packed = packed
        ticket = placement.prefetch(packed[0], packed[1], compact=True)
        if not isinstance(ticket, EPLBEventGuard):
            raise RuntimeError("Expected a pending compact expert weight transfer")
        self.ticket = ticket


@torch.no_grad()
def prefetch_selected(
    placement: Placement, first: "_ExpertGroupedLinear", second: "_ExpertGroupedLinear"
) -> Transfer | None:
    """Pack each selected owner once in native TE [out, in] order using the compact dW mapping."""
    if placement.copies is not None:
        return None
    if placement.reduction is None:
        raise RuntimeError("Missing compact mapping for TE expert replicas")
    pool = placement.pool
    with _disable_current_modes():
        packed = tuple(bank.new_empty((placement.width, *bank.shape[1:])) for bank in pool.weights)
        if placement.touched:
            sources = [_weight(layer, i) for layer in (first, second) for i in placement.touched]
            targets = [row for bank in packed for row in bank[: len(placement.touched)].unbind()]
            torch._foreach_copy_(targets, sources)
        return Transfer(placement, packed)


class _Return(torch.autograd.Function):
    """Join remote contributions with TE owner gradients before exposing them to the optimizer."""

    @staticmethod
    def forward(
        ctx: FunctionCtx,
        placement: Placement,
        projection: int,
        copies: torch.Tensor,
        *owners: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        ctx.placement = placement
        ctx.projection = projection
        return (copies, *owners)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: FunctionCtx, delta: torch.Tensor, *owner_grads: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        placement = ctx.placement
        count = len(placement.touched)
        rows, done = placement.reduce_selected(list(owner_grads[:count]), owner_grads[0].shape, delta, ctx.projection)
        done.wait()
        # A rank without outgoing replicas still participates via its first leaf.
        if not count:
            return None, None, None, *owner_grads
        # Do not mutate dW views into a TE allocation shared with other parameters.
        return None, None, None, *rows.to(owner_grads[0].dtype).unbind()


class _ReplicaGemm(torch.autograd.Function):
    """TE list GEMMs on just the borrowed [output, input] matrices."""

    @staticmethod
    def forward(ctx: FunctionCtx, x: torch.Tensor, w: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        require_replica_gemm()
        ctx.save_for_backward(x, w)
        ctx.sizes = sizes
        out = x.new_empty((x.shape[0], w.shape[1]))
        _gemm(
            list(w.unbind()),
            list(x.split(sizes)),
            [out],
            [None] * len(sizes),
            x.dtype,
            layout="TN",
            m_splits=sizes,
            single_output=True,
            accumulate=False,
        )
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: FunctionCtx, dy: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        x, w = ctx.saved_tensors
        sizes = ctx.sizes
        grad = list(dy.contiguous().split(sizes))
        quantizers = [None] * len(sizes)
        dw = dx = None
        if ctx.needs_input_grad[1]:
            dw = torch.empty_like(w)
            blocks = list(dw.unbind())
            for n, block in zip(sizes, blocks, strict=True):
                if n == 0:
                    block.zero_()
            _gemm(
                list(x.split(sizes)),
                grad,
                blocks,
                quantizers,
                x.dtype,
                layout="NT",
                m_splits=sizes,
                single_output=False,
                grad=True,
                accumulate=False,
            )
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x)
            _gemm(
                list(w.unbind()),
                grad,
                [dx],
                quantizers,
                x.dtype,
                layout="NN",
                m_splits=sizes,
                single_output=True,
                grad=True,
                accumulate=False,
            )
        return dx, dw, None


def project(
    linear: "_ExpertGroupedLinear",
    projection: int,
    x: torch.Tensor,
    sizes: list[int],
    placement: Placement,
    pending: Transfer | None = None,
) -> torch.Tensor:
    """Compute the ordinary grouped layer and the replica suffix for one projection."""
    if pending is not None:
        # Alias only. The compute stream must not read staging before the ticket is consumed.
        weights = placement.pool.weights[0][: placement.replicas]
    elif placement.copies is not None:
        weights = placement.copies[projection]
    else:
        raise RuntimeError("Missing TE replica weights")
    # Keep the same collective edge on a rank that received and sent no experts.
    owners = placement.touched or (0,)
    values = [_weight(linear, i) for i in owners]
    # Every rank participates, even when its selected leaves are frozen.
    # This detached input is only an autograd anchor. Backward never returns
    # a gradient for it. Remote owners may still need this rank's replica dW.
    anchor = weights.detach().requires_grad_()
    copies, *views = _Return.apply(placement, projection, anchor, *values)
    overrides = {f"weight{linear.first_expert + i}": view for i, view in zip(owners, views, strict=True)}
    local = linear.num_gemms
    y = torch.func.functional_call(linear, overrides, (x[: placement.rows], sizes[:local]))
    if pending is not None:
        with _disable_current_modes():
            pending.ticket.wait()
            # Preserve the dW edge for this forward while retaining only detached
            # buffers for checkpoint replay. Both storage slots may be reused immediately.
            copies = copies.clone()
            placement.copies = (
                copies.detach(),
                placement.pool.weights[1][: placement.replicas].clone(),
            )
    if not placement.replicas:
        return y
    tail = _ReplicaGemm.apply(x[placement.rows :], copies, sizes[local : local + placement.replicas])
    return torch.cat((y, tail))
