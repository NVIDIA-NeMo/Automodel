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
"""Triton kernels for the ReLU squared expert activation.

The routed experts apply ``relu(x) ** 2 * probs`` to the grouped-GEMM output ``x`` (``[rows, inter]``) with
one FP32 routing probability per row; a dense or shared expert applies ``relu(x) ** 2`` alone. The compiled
PyTorch version (``experts.relu2_deepep``) needs Dynamo, and its kernels ran at about a third of HBM
bandwidth on GB200 for a 131072 x 4096 BF16 output (1.7 ms per pass). These kernels do one pass each:

* forward: ``relu(x) ** 2`` rounded to ``x.dtype``, then multiplied by the row's probability in FP32 and
  rounded again, as ``(F.relu(x).pow(2) * probs).to(x.dtype)`` rounds;
* backward: the upstream gradient times the probability, rounded to ``x.dtype``, times ``2 * relu(x)``, and
  the per-row probability gradient ``sum(grad * relu(x) ** 2)`` accumulated in registers.

The square of two values of ``x.dtype`` is exact in FP32, so the results equal the eager PyTorch chain bit for
bit except for the probability gradient, whose FP32 sum is accumulated in another order. In BF16 and FP16 that
chain is not what the compiled ``experts.relu2_deepep`` computes: compiled, the product with the probability
stays in FP32 until the final store, so about one element in eight differs by one unit in the last place. In
FP32, and with probabilities of one, the two agree bit for bit. ``MoEConfig.relu2_kernel`` selects the kernels;
the default keeps the compiled function.
"""

from __future__ import annotations

import torch

from nemo_automodel.shared.import_utils import safe_import

_HAVE_TRITON, triton = safe_import("triton")
_HAVE_TRITON_LANGUAGE, tl = safe_import("triton.language")
HAVE_TRITON: bool = bool(_HAVE_TRITON and _HAVE_TRITON_LANGUAGE)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_FWD_BLOCK_M = 4
_FWD_BLOCK_N = 512
_BWD_BLOCK_M = 4
_BWD_BLOCK_N = 512


if HAVE_TRITON:

    @triton.jit
    def _relu2_fwd_kernel(
        x_ptr,
        probs_ptr,
        y_ptr,
        rows,
        width,
        stride_x,
        HAS_PROBS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """Write ``relu(x) ** 2``, weighted by the row's probability when ``HAS_PROBS``, for one tile.

        Args:
            x_ptr: Input storage of shape [rows, width] with row stride ``stride_x`` and unit column stride.
            probs_ptr: FP32 probability storage of shape [rows]; read only when ``HAS_PROBS``.
            y_ptr: Contiguous output storage of shape [rows, width] in the input dtype, written in place.
            rows: Number of rows.
            width: Number of columns.
            stride_x: Input row stride in elements.
            HAS_PROBS: Multiply every row by its probability.
            BLOCK_M: Rows per program.
            BLOCK_N: Columns per program.
        """
        # Skewed expert routing can make rows * stride_x exceed 2**31.
        row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        row_ok = row < rows
        mask = row_ok[:, None] & (col[None, :] < width)
        x = tl.load(x_ptr + row[:, None] * stride_x + col[None, :], mask=mask, other=0.0).to(tl.float32)
        positive = tl.maximum(x, 0.0)
        y = positive * positive
        if HAS_PROBS:
            probs = tl.load(probs_ptr + row, mask=row_ok, other=0.0).to(tl.float32)
            y = y.to(y_ptr.dtype.element_ty).to(tl.float32) * probs[:, None]
        tl.store(y_ptr + row[:, None] * width + col[None, :], y.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _relu2_bwd_kernel(
        x_ptr,
        probs_ptr,
        grad_y_ptr,
        grad_x_ptr,
        grad_probs_ptr,
        rows,
        width,
        stride_x,
        stride_gy,
        HAS_PROBS: tl.constexpr,
        WANT_GRAD_PROBS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """Write the input gradient and, when requested, the probability gradient of the forward kernel.

        Args:
            x_ptr: Saved input storage of shape [rows, width] with row stride ``stride_x``.
            probs_ptr: FP32 probability storage of shape [rows]; read only when ``HAS_PROBS``.
            grad_y_ptr: Upstream gradient storage of shape [rows, width] with row stride ``stride_gy``.
            grad_x_ptr: Contiguous input-gradient storage of shape [rows, width], written in place.
            grad_probs_ptr: FP32 probability-gradient storage of shape [rows]; written only when
                ``WANT_GRAD_PROBS``.
            rows: Number of rows.
            width: Number of columns.
            stride_x: Input row stride in elements.
            stride_gy: Upstream-gradient row stride in elements.
            HAS_PROBS: The forward multiplied every row by its probability.
            WANT_GRAD_PROBS: Reduce the probability gradient.
            BLOCK_M: Rows per program.
            BLOCK_N: Columns per iteration.
        """
        row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = row < rows
        if HAS_PROBS:
            probs = tl.load(probs_ptr + row, mask=row_ok, other=0.0).to(tl.float32)
        acc = tl.zeros([BLOCK_M], dtype=tl.float32)
        for start in range(0, width, BLOCK_N):
            col = start + tl.arange(0, BLOCK_N)
            mask = row_ok[:, None] & (col[None, :] < width)
            x = tl.load(x_ptr + row[:, None] * stride_x + col[None, :], mask=mask, other=0.0).to(tl.float32)
            grad = tl.load(grad_y_ptr + row[:, None] * stride_gy + col[None, :], mask=mask, other=0.0).to(tl.float32)
            positive = tl.maximum(x, 0.0)
            if HAS_PROBS:
                if WANT_GRAD_PROBS:
                    squared = (positive * positive).to(x_ptr.dtype.element_ty).to(tl.float32)
                    acc += tl.sum(grad * squared, axis=1)
                grad = (grad * probs[:, None]).to(x_ptr.dtype.element_ty).to(tl.float32)
            grad_x = grad * (2.0 * positive)
            tl.store(
                grad_x_ptr + row[:, None] * width + col[None, :], grad_x.to(grad_x_ptr.dtype.element_ty), mask=mask
            )
        if WANT_GRAD_PROBS:
            tl.store(grad_probs_ptr + row, acc, mask=row_ok)


def uses_triton_kernel(x: torch.Tensor, probs: torch.Tensor | None) -> bool:
    """Whether the Triton kernels can take these inputs.

    Args:
        x: Activation input of shape [rows, width].
        probs: Routing probabilities of shape [rows] or [rows, 1], or None.

    Returns:
        True for a 2-D CUDA ``x`` with unit column stride in BF16, FP16 or FP32 and, when given, one
        contiguous FP32 CUDA probability per row.
    """
    return (
        HAVE_TRITON
        and x.is_cuda
        and x.dim() == 2
        and x.stride(1) == 1
        and x.dtype in _SUPPORTED_DTYPES
        and (
            probs is None
            or (
                probs.is_cuda and probs.numel() == x.shape[0] and probs.dtype == torch.float32 and probs.is_contiguous()
            )
        )
    )


class ReLU2Triton(torch.autograd.Function):
    """``relu(x) ** 2``, optionally weighted per row, with the Triton forward and backward kernels."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: torch.Tensor, probs: torch.Tensor | None) -> torch.Tensor:
        """Apply the activation and save its inputs.

        Args:
            ctx: Autograd context; saves ``x`` and ``probs``.
            x: CUDA tensor of shape [rows, width] with unit column stride.
            probs: Contiguous FP32 CUDA tensor of shape [rows] or [rows, 1], or None.

        Returns:
            Contiguous tensor of shape [rows, width] in the dtype of ``x``.
        """
        if probs is None:
            ctx.save_for_backward(x)
        else:
            ctx.save_for_backward(x, probs)
        rows, width = x.shape
        y = torch.empty((rows, width), dtype=x.dtype, device=x.device)
        if rows == 0 or width == 0:
            return y
        _relu2_fwd_kernel[(triton.cdiv(rows, _FWD_BLOCK_M), triton.cdiv(width, _FWD_BLOCK_N))](
            x,
            x if probs is None else probs,
            y,
            rows,
            width,
            x.stride(0),
            HAS_PROBS=probs is not None,
            BLOCK_M=_FWD_BLOCK_M,
            BLOCK_N=_FWD_BLOCK_N,
            num_warps=8,
        )
        return y

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, grad_y: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return the input and probability gradients.

        Args:
            ctx: Autograd context holding ``x`` and, when given, ``probs``.
            grad_y: Upstream gradient of shape [rows, width].

        Returns:
            The gradient of ``x`` (contiguous, shape [rows, width], its dtype) and of ``probs`` (FP32, its
            shape); the latter is None when ``probs`` is absent or needs no gradient.
        """
        x, *rest = ctx.saved_tensors
        probs = rest[0] if rest else None
        rows, width = x.shape
        want_probs = probs is not None and ctx.needs_input_grad[1]
        grad_x = torch.empty((rows, width), dtype=x.dtype, device=x.device)
        grad_probs = torch.empty((rows,), dtype=torch.float32, device=x.device) if want_probs else None
        if rows == 0 or width == 0:
            return grad_x, (grad_probs.zero_().view_as(probs) if want_probs else None)
        if grad_y.stride(1) != 1:
            grad_y = grad_y.contiguous()
        _relu2_bwd_kernel[(triton.cdiv(rows, _BWD_BLOCK_M),)](
            x,
            x if probs is None else probs,
            grad_y,
            grad_x,
            grad_x if grad_probs is None else grad_probs,
            rows,
            width,
            x.stride(0),
            grad_y.stride(0),
            HAS_PROBS=probs is not None,
            WANT_GRAD_PROBS=want_probs,
            BLOCK_M=_BWD_BLOCK_M,
            BLOCK_N=_BWD_BLOCK_N,
            num_warps=8,
        )
        return grad_x, (grad_probs.view_as(probs) if want_probs else None)


def relu2_triton(x: torch.Tensor, probs: torch.Tensor | None = None) -> torch.Tensor:
    """Apply ``relu(x) ** 2`` with the Triton kernels; callers check :func:`uses_triton_kernel` first.

    Args:
        x: CUDA tensor of shape [rows, width] with unit column stride in BF16, FP16 or FP32.
        probs: Optional contiguous FP32 CUDA tensor of shape [rows] or [rows, 1]; every row of the squared
            values is multiplied by its entry after they are rounded to the dtype of ``x``.

    Returns:
        Contiguous tensor of shape [rows, width] in the dtype of ``x``.
    """
    return ReLU2Triton.apply(x, probs)
