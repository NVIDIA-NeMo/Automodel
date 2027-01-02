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

"""Fused soft-target cross-entropy Triton kernel for EAGLE-3 training."""

from __future__ import annotations

from typing import Protocol
from unittest.mock import MagicMock

import torch

from nemo_automodel.components.loss.triton.te_cross_entropy import MAX_FUSED_SIZE
from nemo_automodel.shared.import_utils import MISSING_TRITON_MSG, null_decorator

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

if not HAVE_TRITON:
    triton = MagicMock()
    triton.jit = null_decorator
    triton.autotune = null_decorator
    triton.heuristics = null_decorator
    tl = MagicMock()


@triton.jit
def _soft_ce_forward_kernel(
    X_ptr: tl.tensor,
    X_stride: tl.tensor,
    P_ptr: tl.tensor,
    P_stride: tl.tensor,
    Loss_ptr: tl.tensor,
    LSE_ptr: tl.tensor,
    Sump_ptr: tl.tensor,
    Mask_ptr: tl.tensor,
    n_cols: tl.tensor,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    """CE = -dot(p, x) + (max + log(sum_exp)) * sum(p), single-pass online softmax.

    One program handles one row. ``X_ptr`` (logits) and ``P_ptr`` (target
    probabilities) address ``[rows, vocab]`` buffers with unit vocab stride and
    row strides ``X_stride`` / ``P_stride``. ``Mask_ptr`` addresses a contiguous
    float ``[rows]`` mask, zero for unsupervised rows. ``Loss_ptr``, ``LSE_ptr``
    and ``Sump_ptr`` address contiguous float32 ``[rows]`` outputs; masked rows
    get zeros.

    ``sum(p)`` is saved per row so the backward can form the exact gradient
    ``sum(p) * softmax(x) - p`` for arbitrary (not necessarily normalized) targets.
    """
    row_id = tl.program_id(0).to(tl.int64)

    if tl.load(Mask_ptr + row_id) == 0.0:
        tl.store(Loss_ptr + row_id, 0.0)
        tl.store(LSE_ptr + row_id, 0.0)
        tl.store(Sump_ptr + row_id, 0.0)
        return

    X_row_ptr = X_ptr + row_id * X_stride
    P_row_ptr = P_ptr + row_id * P_stride

    m = float("-inf")
    d = 0.0
    dot_px = 0.0
    sum_p = 0.0

    for i in tl.range(0, n_cols, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        valid = offsets < n_cols

        x_block = tl.load(X_row_ptr + offsets, mask=valid, other=float("-inf")).to(tl.float32)
        p_block = tl.load(P_row_ptr + offsets, mask=valid, other=0.0).to(tl.float32)

        # Online softmax: rescale running sum when max updates. While every logit
        # seen so far is -inf, m_new is -inf too and exp(-inf - -inf) would make
        # the sum NaN for good; shifting by 0 instead keeps d at 0 until a finite
        # logit arrives.
        block_max = tl.max(x_block)
        m_new = tl.maximum(m, block_max)
        shift = tl.where(m_new == float("-inf"), 0.0, m_new)
        d = d * tl.exp(m - shift) + tl.sum(tl.exp(x_block - shift))
        m = m_new

        # tl.where avoids 0 * (-inf) = NaN at padding positions
        dot_px += tl.sum(tl.where(valid, p_block * x_block, 0.0))
        sum_p += tl.sum(p_block)

    lse = m + tl.log(d)
    tl.store(Loss_ptr + row_id, -dot_px + lse * sum_p)
    tl.store(LSE_ptr + row_id, lse)
    tl.store(Sump_ptr + row_id, sum_p)


@triton.jit
def _soft_ce_backward_kernel(
    X_ptr: tl.tensor,
    X_stride: tl.tensor,
    P_ptr: tl.tensor,
    P_stride: tl.tensor,
    Grad_ptr: tl.tensor,
    Grad_stride: tl.tensor,
    LSE_ptr: tl.tensor,
    Sump_ptr: tl.tensor,
    Mask_ptr: tl.tensor,
    InvCount_ptr: tl.tensor,
    GradOutput_ptr: tl.tensor,
    n_cols: tl.tensor,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    """grad = grad_output * (sum_p * softmax(x) - p) / valid_count, single-pass using saved lse / sum_p.

    One program handles one row. ``X_ptr`` (logits) and ``P_ptr`` (target
    probabilities) address ``[rows, vocab]`` buffers with unit vocab stride
    and row strides ``X_stride`` / ``P_stride``. The gradient goes to
    ``Grad_ptr`` with the same layout and row stride ``Grad_stride``.
    ``Grad_ptr`` may reuse ``X_ptr`` when its rows are disjoint and it shares no
    storage with other inputs. Masked rows get zeros.
    ``LSE_ptr``, ``Sump_ptr`` and ``Mask_ptr`` address contiguous ``[rows]``
    float buffers from the forward. ``InvCount_ptr`` and ``GradOutput_ptr``
    address scalars, read on device so the backward needs no host sync.

    ``sum_p`` (the per-row target mass, == 1 for a normalized distribution) is the
    derivative of the forward's ``lse * sum(p)`` term and keeps the gradient exact
    for arbitrary targets.
    """
    row_id = tl.program_id(0).to(tl.int64)
    Grad_row_ptr = Grad_ptr + row_id * Grad_stride

    if tl.load(Mask_ptr + row_id) == 0.0:
        for i in tl.range(0, n_cols, BLOCK_SIZE):
            offsets = i + tl.arange(0, BLOCK_SIZE)
            tl.store(Grad_row_ptr + offsets, 0.0, mask=offsets < n_cols)
        return

    X_row_ptr = X_ptr + row_id * X_stride
    P_row_ptr = P_ptr + row_id * P_stride
    lse = tl.load(LSE_ptr + row_id).to(tl.float32)
    sum_p = tl.load(Sump_ptr + row_id).to(tl.float32)
    scale = tl.load(GradOutput_ptr).to(tl.float32) * tl.load(InvCount_ptr).to(tl.float32)

    for i in tl.range(0, n_cols, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        valid = offsets < n_cols
        x_block = tl.load(X_row_ptr + offsets, mask=valid, other=float("-inf")).to(tl.float32)
        p_block = tl.load(P_row_ptr + offsets, mask=valid, other=0.0).to(tl.float32)

        grad_block = (sum_p * tl.exp(x_block - lse) - p_block) * scale
        tl.store(Grad_row_ptr + offsets, grad_block.to(Grad_ptr.dtype.element_ty), mask=valid)


def _select_num_warps(V: int) -> int:
    if V <= 1024:
        return 4
    elif V <= 4096:
        return 8
    elif V <= 16384:
        return 16
    return 32


def _launch_config(V: int) -> tuple[int, int]:
    """Return the (BLOCK_SIZE, num_warps) launch config for a vocab size of ``V``."""
    return min(MAX_FUSED_SIZE, triton.next_power_of_2(V)), _select_num_warps(V)


class _SoftCrossEntropyContext(Protocol):
    """The autograd context state that ``SoftCrossEntropyFunction`` keeps between its passes."""

    shape: tuple[int, int, int]
    inplace: bool

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, ...]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class SoftCrossEntropyFunction(torch.autograd.Function):
    """Autograd wrapper around the fused Triton soft cross-entropy kernels.

    The forward saves ``logits`` and ``target_probs`` (aliases when their layout
    allows, so the caller's tensors are not copied) and writes to neither. The
    backward returns a newly allocated gradient unless ``inplace`` is set and
    it can safely reuse the saved logits buffer.
    """

    @staticmethod
    def forward(
        ctx: _SoftCrossEntropyContext,
        logits: torch.Tensor,
        target_probs: torch.Tensor,
        valid_mask: torch.Tensor,
        valid_count: torch.Tensor,
        inplace: bool,
    ) -> torch.Tensor:
        """Compute the masked mean soft cross-entropy.

        Args:
            ctx: Autograd context; saves the inputs, per-row ``lse`` and
                ``sum(p)``, and ``1 / valid_count`` for the backward.
            logits: Tensor of shape [batch, sequence, vocab], any strides. Read
                only here; the backward may overwrite its storage with ``inplace``.
            target_probs: Tensor of shape [batch, sequence, vocab], any strides.
                Read only.
            valid_mask: Float tensor of shape [batch, sequence], any strides,
                with 1 for supervised positions and 0 elsewhere.
            valid_count: Float32 scalar tensor, the number of supervised
                positions clamped to at least 1.
            inplace: Allow the backward to reuse the saved logits buffer.

        Returns:
            Float32 scalar tensor: the per-position soft cross-entropy summed over
            supervised positions and divided by ``valid_count``.
        """
        B, S, V = logits.shape
        n_rows = B * S

        # reshape copies only when (batch, sequence) cannot be flattened as a
        # view; the kernels also need unit vocab stride, and the mask unit stride.
        logits_2d = logits.reshape(n_rows, V)
        if logits_2d.stride(-1) != 1:
            logits_2d = logits_2d.contiguous()
        target_probs_2d = target_probs.reshape(n_rows, V)
        if target_probs_2d.stride(-1) != 1:
            target_probs_2d = target_probs_2d.contiguous()

        mask_1d = valid_mask.reshape(n_rows).contiguous()
        loss_1d = torch.empty(n_rows, dtype=torch.float32, device=logits.device)
        lse_1d = torch.empty(n_rows, dtype=torch.float32, device=logits.device)
        sump_1d = torch.empty(n_rows, dtype=torch.float32, device=logits.device)

        BLOCK_SIZE, num_warps = _launch_config(V)

        _soft_ce_forward_kernel[(n_rows,)](
            logits_2d,
            logits_2d.stride(0),
            target_probs_2d,
            target_probs_2d.stride(0),
            loss_1d,
            lse_1d,
            sump_1d,
            mask_1d,
            V,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )

        scalar_loss = loss_1d.sum() / valid_count
        inv_valid_count = torch.reciprocal(valid_count)

        ctx.save_for_backward(logits_2d.detach(), target_probs_2d, mask_1d, lse_1d, sump_1d, inv_valid_count)
        ctx.shape = (B, S, V)
        ctx.inplace = inplace
        return scalar_loss

    @staticmethod
    def backward(
        ctx: _SoftCrossEntropyContext, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None]:
        """Compute the gradient with respect to ``logits``.

        Args:
            ctx: Autograd context holding the tensors saved by ``forward``.
            grad_output: Float32 scalar tensor, the upstream gradient of the loss.

        Returns:
            Tuple of the ``logits`` gradient, a tensor of shape [batch, sequence,
            vocab] in the logits dtype, and ``None`` for ``target_probs``,
            ``valid_mask``, ``valid_count`` and ``inplace``. The gradient is a new
            contiguous tensor, or the saved logits buffer when it can be reused.
        """
        logits_2d, target_probs_2d, mask_1d, lse_1d, sump_1d, inv_valid_count = ctx.saved_tensors
        B, S, V = ctx.shape
        n_rows = B * S

        # A program writes one unit-stride row. Reuse requires disjoint rows
        # and storage separate from the other operands still read by the kernel.
        # Compiled autograd traces this code without real storage addresses.
        reuse_logits = ctx.inplace and not torch.compiler.is_compiling() and (n_rows <= 1 or logits_2d.stride(0) >= V)
        if reuse_logits:
            # Zero-copy imports can expose overlapping bytes at different storage origins.
            logits_storage = logits_2d.untyped_storage()
            logits_start = logits_storage.data_ptr()
            logits_end = logits_start + logits_storage.nbytes()
            for operand in (target_probs_2d, mask_1d, grad_output):
                storage = operand.untyped_storage()
                start = storage.data_ptr()
                end = start + storage.nbytes()
                if start < logits_end and logits_start < end:
                    reuse_logits = False
                    break
        if reuse_logits:
            grad_logits = logits_2d
        else:
            grad_logits = torch.empty((n_rows, V), dtype=logits_2d.dtype, device=logits_2d.device)

        BLOCK_SIZE, num_warps = _launch_config(V)

        _soft_ce_backward_kernel[(n_rows,)](
            logits_2d,
            logits_2d.stride(0),
            target_probs_2d,
            target_probs_2d.stride(0),
            grad_logits,
            grad_logits.stride(0),
            lse_1d,
            sump_1d,
            mask_1d,
            inv_valid_count,
            grad_output,
            V,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )
        if reuse_logits:
            # Notify autograd so reloading a tensor saved before the write raises.
            torch.autograd.graph.increment_version(logits_2d)

        return grad_logits.view(B, S, V), None, None, None, None


def _normalize_position_mask(position_mask: torch.Tensor, token_shape: tuple[int, ...]) -> torch.Tensor:
    """Validate a mask and return its 2D form.

    Args:
        position_mask: Tensor of shape [batch, sequence] or [batch, sequence, 1].
        token_shape: Expected [batch, sequence] shape from the logits.

    Returns:
        Tensor of shape [batch, sequence] in the input dtype and device.
    """
    if position_mask.shape == (*token_shape, 1):
        return position_mask.squeeze(-1)
    if position_mask.shape != token_shape:
        raise ValueError(
            f"position_mask must have shape {tuple(token_shape)} or {(*token_shape, 1)}, "
            f"got {tuple(position_mask.shape)}"
        )
    return position_mask


def fused_soft_cross_entropy(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    position_mask: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Fused Triton soft cross-entropy, drop-in replacement for the PyTorch path.

    Computes the same loss as ``masked_soft_cross_entropy``'s PyTorch path
    without materializing the log-probabilities. By default the inputs are only
    read and the backward returns a new gradient tensor.

    Args:
        logits: Tensor of shape [batch, sequence, vocab], any strides.
        target_probs: Tensor of shape [batch, sequence, vocab], any strides; the
            target distribution per position. Rows need not sum to 1. Receives
            no gradient.
        position_mask: Tensor of shape [batch, sequence] or [batch, sequence, 1],
            any strides; bool or 0/1 values, true or 1 where supervised.
        inplace: Allow the eager backward to write the gradient over the saved
            logits. It allocates a separate buffer for overlapping rows or
            storage shared with another backward operand, and when compiled.
            If it overwrites the buffer, it bumps its autograd version so
            backward rejects saved tensors that share that version counter.
            Fresh reads can see the overwritten values. Pass True only when
            no code needs the original values through logits or any alias
            after backward.

    Returns:
        Float32 scalar tensor: the soft cross-entropy summed over supervised
        positions and divided by their count (at least 1).

    Raises:
        ImportError: If Triton is not installed.
        ValueError: If the input shapes do not follow the layouts above.
    """
    if not HAVE_TRITON:
        raise ImportError(MISSING_TRITON_MSG)
    if logits.dim() != 3:
        raise ValueError(f"logits must have shape [batch, sequence, vocab], got {tuple(logits.shape)}")
    if target_probs.shape != logits.shape:
        raise ValueError(
            f"target_probs must have the logits shape {tuple(logits.shape)}, got {tuple(target_probs.shape)}"
        )
    valid_mask = _normalize_position_mask(position_mask, logits.shape[:-1]).float()
    valid_count = valid_mask.sum().clamp_min(1.0)
    return SoftCrossEntropyFunction.apply(logits, target_probs, valid_mask, valid_count, inplace)
