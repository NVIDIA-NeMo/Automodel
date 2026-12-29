# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One packed Dory update with fixed output groups and a single prefix backward."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, auto
from types import TracebackType
from typing import Protocol

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FSDPModule

from ._fixed_output_layout import _build_output_groups, _OutputGroup


class _OutputLossContext(Protocol):
    hidden: tuple[torch.Size, torch.device, torch.dtype] | None


class _OutputLossEdge(torch.autograd.Function):
    @staticmethod
    def forward(ctx: _OutputLossContext, loss: torch.Tensor, hidden: torch.Tensor, needs_zero: bool) -> torch.Tensor:
        """Keep the same loss graph entry point on all output ranks.

        Args:
            ctx: Context holding only hidden-state metadata for an empty group.
            loss: Scalar summed or normalized output loss.
            hidden: Group output states ``[rows, hidden]``.
            needs_zero: True when the loss may omit the hidden gradient.

        Returns:
            Scalar loss with a hidden edge for an all-ignored group.
        """
        ctx.hidden = (hidden.shape, hidden.device, hidden.dtype) if needs_zero else None
        return loss.clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: _OutputLossContext, multiplier: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, None]:
        """Preserve the loss gradient and supply a zero only for an empty group.

        Args:
            ctx: Context with optional hidden shape, device and dtype.
            multiplier: Scalar gradient on the output loss.

        Returns:
            The original scalar gradient and, if needed, a zero ``[rows, hidden]``
            cotangent so all output blocks take their ordinary backward path.
        """
        if ctx.hidden is None:
            return multiplier, None, None
        shape, device, dtype = ctx.hidden
        return multiplier, torch.zeros(shape, device=device, dtype=dtype), None


class _PrefixAdjointContext(Protocol):
    @property
    def saved_tensors(self) -> tuple[torch.Tensor]: ...

    def save_for_backward(self, grad: torch.Tensor, /) -> None: ...


class _PrefixAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: _PrefixAdjointContext, prefix: torch.Tensor, grad: torch.Tensor, loss: torch.Tensor
    ) -> torch.Tensor:
        """Return the measured scalar loss with a custom prefix gradient.

        Args:
            ctx: Context storing the accumulated tail adjoint.
            prefix: Differentiable prefix output ``[tokens, hidden]`` in the original row order.
            grad: Tail adjoint ``[tokens, hidden]`` in the same order.
            loss: Detached FP32 scalar loss already using the training normalization.

        Returns:
            Scalar loss that carries the complete prefix gradient.
        """
        ctx.save_for_backward(grad)
        return loss.clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: _PrefixAdjointContext, multiplier: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        """Return the already-normalized adjoint to the prefix.

        Args:
            ctx: Context holding the adjoint ``[tokens, hidden]``.
            multiplier: Scalar gradient on the displayed loss. It must be one
                because the output groups already applied the loss normalization.

        Returns:
            Prefix adjoint in the original row order and no gradients for the saved values.
        """
        torch._assert_async(multiplier == 1, "Dory fixed output requires a unit outer loss gradient")
        (grad,) = ctx.saved_tensors
        return grad, None, None


@dataclass(frozen=True)
class DoryOutputLoss:
    """Output-only CE sum to report and the normalized loss for the prefix backward."""

    local_loss_sum: torch.Tensor  # detached fp32 scalar
    prefix_loss: torch.Tensor  # differentiable normalized scalar


class _State(Enum):
    NEW = auto()
    FORWARD = auto()
    FULL_READY = auto()
    TAILS_READY = auto()
    TAILS_DONE = auto()
    PREFIX_READY = auto()
    CLOSED = auto()


class DoryFixedOutputStep:
    """Model-owned FSDP boundaries for one strictly unscaled optimizer step.

    Construct with the decoder's ``fixed_output_step()`` method. Enter before its
    wrapped forward and call ``finish_full_forward()`` on a whole-pack fallback.
    Every participating rank enters one session per update, including ranks
    with partial packs or no supervised labels. For an admitted split,
    compute the output group backwards within the scope
    and enter ``outer_backward()`` around the trainer's one prefix backward.
    The trainer owns zeroing, clipping and the optimizer step. Enter only at
    the beginning of a unit-accumulation update, with the FSDP final-backward,
    gradient sync and backward reshard flags enabled. The session owns those
    flags and restores that starting policy, including on exceptions.
    """

    def __init__(
        self,
        root: torch.nn.Module,
        output_units: tuple[FSDPModule, ...],
        run_output: Callable[[torch.Tensor, torch.Tensor, _OutputGroup], torch.Tensor],
        *,
        fsdp_root: FSDPModule | None,
        allow_split: bool,
        group_rows: int,
        group_count: int,
    ) -> None:
        """Construct one model-owned session.

        Args:
            root: Model that owns the session's forward.
            fsdp_root: Root FSDP unit validated by the factory, or None for a single-device model.
            output_units: The separately sharded output blocks and LM head.
            run_output: Output layer callable from group states ``[rows, hidden]``
                and packed attention metadata to hidden states of the same shape.
            allow_split: Whether to propose a split at this update.
            group_rows: Number of packed rows per output group.
            group_count: Number of equal output groups.
        """
        if group_rows < 1 or group_count < 2:
            raise ValueError("Dory fixed output needs positive group rows and at least two groups")
        self._root = root
        self._fsdp_root = fsdp_root
        self._output_units = output_units
        self._run_output = run_output
        self._allow_split = allow_split
        self._group_rows = group_rows
        self._group_count = group_count
        self._groups: tuple[_OutputGroup, ...] | None = None
        self._positions: torch.Tensor | None = None
        self._state = _State.NEW

    def _owns_forward(self, root: torch.nn.Module) -> bool:
        return self._root is root and self._state == _State.FORWARD

    def _admit(
        self,
        rows: torch.Tensor,
        positions: torch.Tensor,
        offsets: torch.Tensor | None,
        padded_offsets: torch.Tensor | None,
        *,
        eligible: bool,
    ) -> bool:
        """Choose a fixed-group schedule for local packed inputs.

        Args:
            rows: Local BF16 or FP32 activations of shape [tokens, hidden].
            positions: Integer document positions of shape [tokens] on the row device.
                The session borrows this tensor through the last output-group backward.
            offsets: Int32 packed document boundaries of shape [documents + 1] on the row device.
            padded_offsets: Optional boundaries with the same shape, dtype and device as offsets.
                Fixed groups require the two boundary arrays to agree when both are supplied.
            eligible: Whether the model's precision and attention path allow a split.

        Returns:
            Whether the fixed schedule is viable. FSDP ranks vote collectively.
        """
        groups = None
        if (
            self._allow_split
            and eligible
            and rows.ndim == 2
            and rows.shape[0] == self._group_rows * self._group_count
            and positions.shape == (rows.shape[0],)
            and offsets is not None
            and offsets.ndim == 1
            and offsets.dtype == torch.int32
            and (padded_offsets is None or torch.equal(offsets, padded_offsets))
        ):
            boundaries = tuple(offsets.tolist())
            if boundaries and boundaries[-1] == rows.shape[0]:
                groups = _build_output_groups(boundaries, self._group_rows, self._group_count)
        if self._fsdp_root is not None:
            # Every shard and replica must take the same sequence of output backwards.
            vote = torch.tensor(
                [int(groups is not None), self._group_rows, -self._group_rows, self._group_count, -self._group_count],
                device=rows.device,
            )
            dist.all_reduce(vote, op=dist.ReduceOp.MIN)
            unanimous, min_rows, neg_max_rows, min_count, neg_max_count = vote.tolist()
            if not unanimous or min_rows != -neg_max_rows or min_count != -neg_max_count:
                groups = None
        if groups is not None:
            self._groups = tuple(group.to(rows.device) for group in groups)
            self._positions = positions
        return groups is not None

    def _record_forward(self, *, split: bool) -> None:
        if self._state != _State.FORWARD:
            raise RuntimeError("A Dory fixed output session owns one forward")
        self._state = _State.TAILS_READY if split else _State.FULL_READY

    def _set_flags(self, final: bool) -> None:
        if self._fsdp_root is not None:
            self._fsdp_root.set_is_last_backward(final)
            self._fsdp_root.set_requires_gradient_sync(final)
            self._fsdp_root.set_reshard_after_backward(final)

    def __enter__(self) -> "DoryFixedOutputStep":
        if self._state != _State.NEW:
            raise RuntimeError("A Dory fixed output session is single use")
        self._set_flags(False)
        self._state = _State.FORWARD
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self._set_flags(True)
        if exc_type is not None:
            self._groups, self._positions = None, None
            self._state = _State.CLOSED
        elif self._state == _State.TAILS_DONE:
            self._state = _State.PREFIX_READY
        elif self._state != _State.CLOSED:
            self._state = _State.CLOSED
            raise RuntimeError("Finish the whole-pack forward or the output groups before leaving the Dory session")

    def finish_full_forward(self) -> None:
        """Restore ordinary FSDP behavior before the fallback loss and backward."""
        if self._state != _State.FULL_READY:
            raise RuntimeError("Finish the full Dory forward once, inside its session")
        self._set_flags(True)
        self._state = _State.CLOSED

    def backward_tails(
        self,
        prefix: torch.Tensor,
        *,
        targets: torch.Tensor,
        scale: torch.Tensor,
        loss_sum: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> DoryOutputLoss:
        """Run the output layers and accumulate the adjoint for the prefix boundary.

        Args:
            prefix: Live prefix states ``[tokens, hidden]`` from the wrapped decoder.
            targets: Shifted targets ``[tokens]`` or ``[1, tokens]`` in the original row order.
                Use -100 for ignored targets.
            scale: Detached scalar multiplier using the global source-label count.
            loss_sum: Callable from one group's hidden states ``[rows, hidden]``
                and targets ``[rows]`` to a scalar summed loss before normalization.
                With supervised labels, it must be differentiable in the hidden states.
                Any head collectives must also participate when all labels are ignored.

        Returns:
            Detached local loss sum for reporting and the differentiable prefix loss
            for the trainer's one outer backward. The output gradients are accumulated
            before returning.
        """
        groups, positions = self._groups, self._positions
        if self._state != _State.TAILS_READY or groups is None or positions is None or not prefix.requires_grad:
            raise RuntimeError("Backward needs an admitted Dory output schedule and a live prefix")
        if prefix.ndim != 2 or prefix.shape[0] != positions.numel() or prefix.device != positions.device:
            raise ValueError("Dory fixed output needs the admitted prefix in its original row order")
        if scale.ndim or scale.requires_grad or scale.device != prefix.device:
            raise ValueError("Dory output groups require a detached loss scalar on the prefix device")

        targets = targets.reshape(-1)
        if targets.numel() != prefix.shape[0] or targets.device != prefix.device:
            raise ValueError("Dory fixed output needs one target per prefix row on the prefix device")
        target_groups = [targets.index_select(0, group.indices) for group in groups]
        has_labels = torch.stack([target.ne(-100).any() for target in target_groups]).tolist()
        grad = torch.empty_like(prefix)
        total = torch.zeros((), device=prefix.device, dtype=torch.float32)
        for index, (group, target, supervised) in enumerate(zip(groups, target_groups, has_labels, strict=True)):
            if index == len(groups) - 1:
                # Only output units synchronize here; the root still awaits its prefix backward.
                for unit in self._output_units:
                    unit.set_requires_gradient_sync(True, recurse=False)
                    unit.set_reshard_after_backward(True, recurse=False)
            rows = prefix.detach().index_select(0, group.indices).requires_grad_()
            hidden = self._run_output(rows, positions.index_select(0, group.indices), group)
            summed = loss_sum(hidden, target)
            # Fully ignored output groups still require the same phase and parameter gradients.
            _OutputLossEdge.apply(summed * scale, hidden, not supervised or not summed.requires_grad).backward()
            total.add_(summed.detach())
            if rows.grad is None:
                raise RuntimeError("The Dory output backward did not return a prefix adjoint")
            grad.index_copy_(0, group.indices, rows.grad)
            del rows, hidden, summed
        self._groups, self._positions = None, None
        self._state = _State.TAILS_DONE
        return DoryOutputLoss(total, _PrefixAdjoint.apply(prefix, grad, total * scale))

    @contextmanager
    def outer_backward(self) -> Iterator[None]:
        """Scope the trainer's single backward of the returned prefix loss."""
        if self._state != _State.PREFIX_READY:
            raise RuntimeError("Dory prefix backward requires a completed output session")
        self._state = _State.CLOSED
        try:
            yield
        finally:
            self._set_flags(True)
