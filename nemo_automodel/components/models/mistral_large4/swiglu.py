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
"""Routed-expert SwiGLU of Mistral Large 4, rounded like the released model's eager PyTorch ops.

In eager PyTorch, ``F.silu(gate) * up`` rounds twice to the compute dtype: once for the SiLU and once for the
product. The kernels below perform the same two roundings in one pass over the grouped-GEMM output
``[gate | up]``. The backward pass recomputes them from the saved input:

* forward: ``round(round(silu(gate)) * up)``. SiLU is ATen's ``gate / (1 + exp(-gate))`` in fp32, with
  libdevice ``exp`` and IEEE division;
* backward: ATen's mul and SiLU backward, ``d_up = round(grad * silu)``, ``d_silu = round(grad * up)``,
  ``d_gate = round(d_silu * s * (1 + gate * (1 - s)))`` with ``s = 1 / (1 + exp(-gate))``. The inner multiply-add
  is fused, as nvcc compiles it.

nvcc builds ATen with multiply-add contraction on (``--fmad=true``), also inside the inlined ``expf``. The launches
request the same contraction from Triton, whose default turns it off from Triton 3.10.

``tests/unit_tests/models/mistral_large4/test_swiglu.py`` checks both passes bitwise against the eager ops on a
GPU. Eager autograd also keeps the SiLU output; this function saves only its input.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from nemo_automodel.shared.import_utils import safe_import

_HAVE_TRITON, triton = safe_import("triton")
_HAVE_TL, tl = safe_import("triton.language")
_HAVE_LIBDEVICE, _libdevice = safe_import("triton.language.extra.libdevice")
if not _HAVE_LIBDEVICE:
    _HAVE_LIBDEVICE, _libdevice = safe_import("triton.language.extra.cuda.libdevice")
HAVE_TRITON = _HAVE_TRITON and _HAVE_TL and _HAVE_LIBDEVICE

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_BLOCK_M = 8
_BLOCK_N = 256


if HAVE_TRITON:

    @triton.jit
    def _silu(gate):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """Apply ATen's CUDA SiLU to an FP32 tile [rows, intermediate]."""
        return tl.div_rn(gate, 1.0 + _libdevice.exp(-gate))

    @triton.jit
    def _swiglu_fwd_kernel(
        x_ptr,
        y_ptr,
        rows,
        inter,
        stride_x,
        stride_y,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """Write ``round(round(silu(gate)) * up)`` for a [BLOCK_M, BLOCK_N] tile.

        Args:
            x_ptr: Input storage of shape [rows, 2 * inter], gate followed by up; unit column stride.
            y_ptr: Output storage of shape [rows, inter] in the input dtype.
            rows: Number of routed-token rows.
            inter: Intermediate width per gate/up half.
            stride_x: Input row stride in elements.
            stride_y: Output row stride in elements.
            BLOCK_M: Rows per program.
            BLOCK_N: Columns per program.
        """
        # Expert routing can make rows * stride_x exceed 2**31.
        row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (row < rows)[:, None] & (col < inter)[None, :]
        x_off = row[:, None] * stride_x + col[None, :]
        gate = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(x_ptr + x_off + inter, mask=mask, other=0.0).to(tl.float32)
        dtype = y_ptr.dtype.element_ty
        silu = _silu(gate).to(dtype).to(tl.float32)
        tl.store(y_ptr + row[:, None] * stride_y + col[None, :], (silu * up).to(dtype), mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        x_ptr,
        grad_y_ptr,
        grad_x_ptr,
        rows,
        inter,
        stride_x,
        stride_gy,
        stride_gx,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """Write the eager mul and SiLU gradients for a [BLOCK_M, BLOCK_N] tile into both halves of ``grad_x``.

        Args:
            x_ptr: Input storage of shape [rows, 2 * inter], gate followed by up; unit column stride.
            grad_y_ptr: Upstream-gradient storage of shape [rows, inter]; unit column stride.
            grad_x_ptr: Output-gradient storage of shape [rows, 2 * inter] in the input dtype.
            rows: Number of routed-token rows.
            inter: Intermediate width per gate/up half.
            stride_x: Input row stride in elements.
            stride_gy: Upstream-gradient row stride in elements.
            stride_gx: Output-gradient row stride in elements.
            BLOCK_M: Rows per program.
            BLOCK_N: Columns per program.
        """
        row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (row < rows)[:, None] & (col < inter)[None, :]
        x_off = row[:, None] * stride_x + col[None, :]
        gate = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(x_ptr + x_off + inter, mask=mask, other=0.0).to(tl.float32)
        grad = tl.load(grad_y_ptr + row[:, None] * stride_gy + col[None, :], mask=mask, other=0.0).to(tl.float32)
        dtype = grad_x_ptr.dtype.element_ty
        silu = _silu(gate).to(dtype).to(tl.float32)
        d_up = (grad * silu).to(dtype)
        d_silu = (grad * up).to(dtype).to(tl.float32)
        sig = tl.div_rn(1.0, 1.0 + _libdevice.exp(-gate))
        d_gate = (d_silu * sig) * tl.fma(gate, 1.0 - sig, 1.0)
        gx_off = row[:, None] * stride_gx + col[None, :]
        tl.store(grad_x_ptr + gx_off, d_gate.to(dtype), mask=mask)
        tl.store(grad_x_ptr + gx_off + inter, d_up, mask=mask)


def _grid(rows: int, inter: int) -> tuple[int, int]:
    return triton.cdiv(rows, _BLOCK_M), triton.cdiv(inter, _BLOCK_N)


class _RoundedSwiGLU(torch.autograd.Function):
    """``F.silu(gate) * up`` with the eager roundings, saving only ``[gate | up]``."""

    @staticmethod
    def forward(ctx, projections: torch.Tensor) -> torch.Tensor:
        """Apply rounded SwiGLU to the concatenated expert projections.

        Args:
            ctx: Autograd context that saves the input for backward.
            projections: Tensor [routed_tokens, 2 * intermediate], gate followed by up.

        Returns:
            SwiGLU output [routed_tokens, intermediate] in the input dtype.
        """
        ctx.save_for_backward(projections)
        rows, inter = projections.shape[0], projections.shape[1] // 2
        out = projections.new_empty((rows, inter))
        if rows and inter:
            _swiglu_fwd_kernel[_grid(rows, inter)](
                projections,
                out,
                rows,
                inter,
                projections.stride(0),
                out.stride(0),
                BLOCK_M=_BLOCK_M,
                BLOCK_N=_BLOCK_N,
                num_warps=4,
                enable_fp_fusion=True,
            )
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        """Compute gradients for the concatenated expert projections.

        Args:
            ctx: Autograd context with the saved projections.
            grad: Output gradient [routed_tokens, intermediate].

        Returns:
            Gradient [routed_tokens, 2 * intermediate], gate followed by up.
        """
        (projections,) = ctx.saved_tensors
        rows, inter = projections.shape[0], projections.shape[1] // 2
        grad = grad if grad.stride(-1) == 1 else grad.contiguous()
        grad_projections = torch.empty_like(projections, memory_format=torch.contiguous_format)
        if rows and inter:
            _swiglu_bwd_kernel[_grid(rows, inter)](
                projections,
                grad,
                grad_projections,
                rows,
                inter,
                projections.stride(0),
                grad.stride(0),
                grad_projections.stride(0),
                BLOCK_M=_BLOCK_M,
                BLOCK_N=_BLOCK_N,
                num_warps=4,
                enable_fp_fusion=True,
            )
        return grad_projections


def rounded_swiglu(projections: torch.Tensor) -> torch.Tensor:
    """Apply ``F.silu(gate) * up`` with eager rounding to ``projections = [gate | up]``.

    Args:
        projections: Tensor [rows, 2 * intermediate], gate then up. Rows may be strided. Not modified.

    Returns:
        Independent tensor [rows, intermediate] in ``projections.dtype``. On CUDA with Triton, one fused kernel per
        pass computes it, bitwise equal to the eager ops; otherwise the eager ops do.
    """
    if (
        HAVE_TRITON
        and projections.is_cuda
        and projections.dim() == 2
        and projections.stride(-1) == 1
        and projections.dtype in _SUPPORTED_DTYPES
        and projections.shape[1] % 2 == 0
    ):
        return _RoundedSwiGLU.apply(projections)
    gate, up = projections.chunk(2, dim=-1)
    return F.silu(gate) * up
