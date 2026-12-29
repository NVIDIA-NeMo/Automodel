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

"""Fused nGPT kernels: L2 normalization, scaled L2 normalization and SLERP residual updates.

The normalization kernels accumulate in fp32 and write the input dtype, which reproduces the reference
Triton nGPT kernels' forward numerics.
CPU tensors (and environments without Triton) use the equivalent PyTorch expressions.

Tensor contracts: the public functions and autograd functions document their shapes. The ``@triton.jit`` kernels
and the ``torch.library`` custom ops operate on row-major ``[rows, D]`` views of those tensors (all leading
dimensions flattened into rows, unit stride along ``D``). Per-channel scales are ``[D]`` (``scaled_l2norm``: ``[num_scale_rows, D]``,
indexed by ``row % num_scale_rows``). Callers unwrap DTensor shards before passing local tensors.
"""

from __future__ import annotations

from typing import Protocol

import torch

from nemo_automodel.shared.import_utils import safe_import, safe_import_from

# Triton is optional: without it (and for CPU tensors) every op uses its PyTorch expression.
_HAVE_TRITON_CORE, triton = safe_import("triton")
_HAVE_TL, tl = safe_import("triton.language")
_HAVE_LIBDEVICE, libdevice = safe_import_from("triton.language.extra", "libdevice")
HAVE_TRITON = _HAVE_TRITON_CORE and _HAVE_TL and _HAVE_LIBDEVICE

__all__ = ["l2norm", "scaled_l2norm", "slerp_l2norm", "scaled_swiglu", "scaled_swiglu_split", "gated_l2norm"]

EPS = 1e-6


def l2norm(x: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """``x / sqrt(sum(x^2) + eps)`` over the last dimension (fp32 math, input dtype output).

    Args:
        x: Any shape ``[..., d]``; each row of the last dimension is normalized independently.
        eps: Added to the sum of squares.

    Returns:
        Tensor of the shape and dtype of ``x``.
    """
    if _use_triton(x):
        return _compiled_l2norm(x, eps) if torch.compiler.is_compiling() else _L2Norm.apply(x, eps)
    xf = x.float()
    return (xf * (1.0 / torch.sqrt(xf.square().sum(-1, keepdim=True) + eps))).to(x.dtype)


def scaled_l2norm(x: torch.Tensor, scale: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """``scale^2 * l2norm(x)`` (the nGPT query normalization with its learned scale).

    Args:
        x: ``[..., heads, head_dim]``; normalized over the last dimension.
        scale: Shape of the trailing dims of ``x`` (e.g. ``[heads, head_dim]``), broadcast over the leading ones.
        eps: Added to the sum of squares.

    Returns:
        Tensor of the shape and dtype of ``x``.
    """
    if _use_triton(x):
        if torch.compiler.is_compiling():
            return _compiled_scaled_l2norm(x, scale, eps)
        return _ScaledL2Norm.apply(x, scale, eps)
    xf = x.float()
    y = xf * (1.0 / torch.sqrt(xf.square().sum(-1, keepdim=True) + eps))
    return (scale.float().square() * y).to(x.dtype)


def gated_l2norm(x: torch.Tensor, gate: torch.Tensor, scale: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Gated attention output + nGPT norm: ``l2norm(x * sigmoid(gate * scale))`` over the last dimension.

    Rounds to the input dtype at the same points as the unfused path (``gate * scale`` in the activation dtype,
    the gate multiply as in the ``torch.compile``-d ``x * sigmoid(gate.float())``, then the fp32 L2 norm), so the
    forward and all gradients are bit-identical to it on GPU.

    Args:
        x: Attention output ``[..., d]`` (``d = heads * head_dim``).
        gate: Gate projection, same shape as ``x``.
        scale: Gate scale ``[d]``, broadcast over the leading dimensions.
        eps: Added to the sum of squares.

    Returns:
        Tensor of the shape and dtype of ``x``, unit-normalized over the last dimension.
    """
    if _use_triton(x):
        if torch.compiler.is_compiling():
            return _compiled_gated_l2norm(x, gate, scale, eps)
        return _GatedL2Norm.apply(x, gate, scale, eps)
    g = (gate * scale).to(gate.dtype)
    return l2norm((x * torch.sigmoid(g.float())).to(x.dtype), eps)


def slerp_l2norm(
    a: torch.Tensor, b: torch.Tensor, alpha: torch.Tensor, alpha_scale: float, eps: float = EPS
) -> torch.Tensor:
    """nGPT residual update ``l2norm(l2norm(a) + lr * (l2norm(b) - l2norm(a)))``, ``lr = |alpha * alpha_scale|``.

    Args:
        a: Residual stream ``[..., hidden]``.
        b: Block output, same shape as ``a``.
        alpha: Learned per-channel step ``[hidden]``, broadcast over the leading dimensions.
        alpha_scale: Fixed factor of ``alpha``.
        eps: Added to the sums of squares.

    Returns:
        Tensor of the shape and dtype of ``a``, unit-normalized over the last dimension.
    """
    if _use_triton(a):
        if torch.compiler.is_compiling():
            return _compiled_slerp_l2norm(a, b, alpha, float(alpha_scale), eps)
        return _SlerpL2Norm.apply(a, b, alpha, float(alpha_scale), eps)
    lr = (alpha.float() * alpha_scale).abs()
    ya = l2norm(a.float(), eps)
    yb = l2norm(b.float(), eps)
    return l2norm(ya + lr * (yb - ya), eps).to(a.dtype)


def scaled_swiglu_split(
    gate: torch.Tensor, up: torch.Tensor, scale_gate: torch.Tensor, scale_up: torch.Tensor
) -> torch.Tensor:
    """:func:`scaled_swiglu` with separate gate / up projections, e.g. from FP8 TE linears or adapted linears.

    Args:
        gate: Gate projection ``[..., F]``.
        up: Up projection ``[..., F]``.
        scale_gate: fp32 ``[F]``, broadcast over the leading dimensions.
        scale_up: fp32 ``[F]``, broadcast over the leading dimensions.

    Returns:
        ``silu(scale_gate * gate) * (scale_up * up)``: ``[..., F]`` in the dtype of ``gate``.
    """
    if _use_triton(gate):
        if torch.compiler.is_compiling():
            return _compiled_scaled_swiglu_split(gate, up, scale_gate, scale_up)
        return _ScaledSwiGLUSplit.apply(gate, up, scale_gate, scale_up)
    dtype = gate.dtype
    g = (scale_gate * gate.float()).to(dtype)
    u = (scale_up * up.float()).to(dtype)
    return (torch.nn.functional.silu(g.float()) * u.float()).to(dtype)


def scaled_swiglu(gu: torch.Tensor, scale_gate: torch.Tensor, scale_up: torch.Tensor) -> torch.Tensor:
    """Dory's nGPT SwiGLU activation from the fused ``[gate; up]`` projection ``gu [..., 2F]``.

    Bit-identical to the eager PyTorch expression (one fused kernel instead of ~10 elementwise ops)::

        g = (scale_gate * g.float()).to(dtype); u = (scale_up * u.float()).to(dtype)
        out = (silu(g.float()) * u.float()).to(dtype)

    Gradients match eager autograd; the per-element products for the scale gradients are only formed when a scale
    requires grad.

    Args:
        gu: Fused projection ``[..., 2F]`` (gate first, then up).
        scale_gate: fp32 ``[F]``, broadcast over the leading dimensions.
        scale_up: fp32 ``[F]``, broadcast over the leading dimensions.

    Returns:
        ``[..., F]`` in the dtype of ``gu``.
    """
    if _use_triton(gu):
        if torch.compiler.is_compiling():
            return _compiled_scaled_swiglu(gu, scale_gate, scale_up)
        return _ScaledSwiGLU.apply(gu, scale_gate, scale_up)
    dtype = gu.dtype
    g, u = gu.chunk(2, dim=-1)
    g = (scale_gate * g.float()).to(dtype)
    u = (scale_up * u.float()).to(dtype)
    return (torch.nn.functional.silu(g.float()) * u.float()).to(dtype)


def _use_triton(x: torch.Tensor) -> bool:
    """Whether ``x`` takes the Triton path.

    Args:
        x: Input tensor of a public op (any shape and dtype).

    Returns:
        ``True`` if Triton is importable and ``x`` is a CUDA tensor; CPU tensors use the PyTorch expressions.
    """
    return HAVE_TRITON and x.is_cuda


if HAVE_TRITON:

    @triton.jit
    def _swiglu_fwd(G, U, stride_g, stride_u, SG, SU, OUT, N, F: tl.constexpr, BLOCK: tl.constexpr):
        """``OUT = silu(sg * g) * (su * u)`` elementwise, fp32 math rounded to the output dtype where eager rounds.

        One program per ``BLOCK`` elements of the flattened ``[rows, F]`` output. ``G`` / ``U``: gate and up
        activations ``[rows, F]`` with unit column stride and row strides ``stride_g`` / ``stride_u`` (two halves of
        one fused ``[rows, 2F]`` GEMM output, or two separate projections). ``SG`` / ``SU``: fp32 scales ``[F]``.
        ``OUT``: contiguous ``[rows, F]`` in the activation dtype. ``N = rows * F``. Constexprs: ``F`` (intermediate
        width) and ``BLOCK`` (elements per program).
        """
        idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)  # int64: offsets exceed 2^31
        mask = idx < N
        row = idx // F
        col = idx % F
        g = tl.load(G + row * stride_g + col, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U + row * stride_u + col, mask=mask, other=0.0).to(tl.float32)
        sg = tl.load(SG + col, mask=mask, other=1.0)
        su = tl.load(SU + col, mask=mask, other=1.0)
        gf = (sg * g).to(OUT.dtype.element_ty).to(tl.float32)
        uf = (su * u).to(OUT.dtype.element_ty).to(tl.float32)
        silu = libdevice.div_rn(gf, 1.0 + libdevice.exp(-gf))  # ATen: x / (1 + exp(-x)), precise exp
        tl.store(OUT + idx, (silu * uf).to(OUT.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_bwd(
        DY,
        G,
        U,
        stride_g,
        stride_u,
        SG,
        SU,
        DG,
        DU,
        stride_dg,
        stride_du,
        PG,
        PU,
        N,
        F: tl.constexpr,
        NEED_SG: tl.constexpr,
        NEED_SU: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Backward of :func:`_swiglu_fwd` for ``BLOCK`` elements of the flattened ``[rows, F]`` gradient.

        ``DY``: contiguous incoming gradient ``[rows, F]`` (activation dtype). ``G`` / ``U`` / ``stride_g`` /
        ``stride_u`` / ``SG`` / ``SU`` / ``N``: as in the forward. ``DG`` / ``DU``: gate and up gradients ``[rows, F]``
        (activation dtype, unit column stride, row strides ``stride_dg`` / ``stride_du``; may be the two halves of one
        fused ``[rows, 2F]`` gradient), written in full. ``PG`` / ``PU``: contiguous fp32 ``[rows, F]`` per-element
        scale-gradient partials, written only when the constexpr ``NEED_SG`` / ``NEED_SU`` is set (otherwise any
        unused pointer). ``F`` and ``BLOCK`` as in the forward.
        """
        idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)  # int64: offsets exceed 2^31
        mask = idx < N
        row = idx // F
        col = idx % F
        g0 = tl.load(G + row * stride_g + col, mask=mask, other=0.0).to(tl.float32)
        u0 = tl.load(U + row * stride_u + col, mask=mask, other=0.0).to(tl.float32)
        sg = tl.load(SG + col, mask=mask, other=1.0)
        su = tl.load(SU + col, mask=mask, other=1.0)
        gf = (sg * g0).to(DG.dtype.element_ty).to(tl.float32)
        uf = (su * u0).to(DG.dtype.element_ty).to(tl.float32)
        e = 1.0 + libdevice.exp(-gf)
        silu = libdevice.div_rn(gf, e)
        dy = tl.load(DY + idx, mask=mask, other=0.0).to(tl.float32)
        # mul backward: d silu_out = dy * uf, d uf = dy * silu_out; casts round at the bf16 boundaries.
        d_uf = (dy * silu).to(DG.dtype.element_ty).to(tl.float32)
        # ATen silu backward: dy * s * (1 + x * (1 - s)), s = 1 / (1 + exp(-x)), left to right.
        s = libdevice.div_rn(1.0, e)
        d_gf = ((dy * uf) * s * (1.0 + gf * (1.0 - s))).to(DG.dtype.element_ty).to(tl.float32)
        tl.store(DG + row * stride_dg + col, (d_gf * sg).to(DG.dtype.element_ty), mask=mask)
        tl.store(DU + row * stride_du + col, (d_uf * su).to(DU.dtype.element_ty), mask=mask)
        if NEED_SG:
            tl.store(PG + idx, d_gf * g0, mask=mask)
        if NEED_SU:
            tl.store(PU + idx, d_uf * u0, mask=mask)

    @triton.jit
    def _gated_l2norm_fwd(X, G, S, Y, RNORM, stride_x, stride_g, D: tl.constexpr, eps, BLOCK_D: tl.constexpr):
        """One row of ``Y = l2norm(x * sigmoid(g * s))``, rounded to the output dtype where the unfused path stores.

        ``X``: attention output ``[rows, D]`` with row stride ``stride_x``; ``G``: gate logits ``[rows, D]`` with row
        stride ``stride_g`` (unit column stride); ``S``: gate scale ``[D]`` in the gate dtype; ``Y``: output ``[rows,
        D]`` with row stride ``stride_x``; ``RNORM``: fp32 ``[rows]`` reciprocal norms, saved for backward. ``eps`` is
        added to the sum of squares. Constexprs: ``D`` (row length) and ``BLOCK_D`` (power of two ``>= D``).
        """
        row = tl.program_id(0).to(tl.int64)  # int64: row * stride exceeds 2^31 at >130k tokens
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        g0 = tl.load(G + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(S + cols, mask=mask, other=0.0).to(tl.float32)
        g = (g0 * sc).to(Y.dtype.element_ty).to(tl.float32)
        # Same expression as Inductor's code for ``x * torch.sigmoid(gate.float())``.
        z = (x * tl.sigmoid(g)).to(Y.dtype.element_ty).to(tl.float32)
        rnorm = 1.0 / tl.sqrt(tl.sum(z * z, axis=0) + eps)
        tl.store(Y + row * stride_x + cols, (z * rnorm).to(Y.dtype.element_ty), mask=mask)
        tl.store(RNORM + row, rnorm)

    @triton.jit
    def _gated_l2norm_bwd(
        DY,
        X,
        G,
        S,
        RNORM,
        DX,
        DG,
        PS,
        stride_x,
        stride_g,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        WRITE_PART: tl.constexpr,
    ):
        """Backward of :func:`_gated_l2norm_fwd` for one row (forward recomputed from ``X``, ``G`` and ``RNORM``).

        ``DY`` / ``DX``: incoming and input gradients ``[rows, D]`` with row stride ``stride_x``; ``X`` / ``G`` /
        ``S`` / ``RNORM`` / ``stride_g``: as in the forward. ``DG``: contiguous gate gradient ``[rows, D]`` in the gate
        dtype. ``PS``: contiguous ``[rows, D]`` per-element partials of the scale gradient in the gate dtype, written
        only when the constexpr ``WRITE_PART`` is set. ``D`` / ``BLOCK_D`` as in the forward.
        """
        row = tl.program_id(0).to(tl.int64)  # int64: row * stride exceeds 2^31 at >130k tokens
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        g0 = tl.load(G + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(S + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        rnorm = tl.load(RNORM + row)
        g = (g0 * sc).to(DX.dtype.element_ty).to(tl.float32)
        sig = tl.sigmoid(g)
        z = (x * sig).to(DX.dtype.element_ty).to(tl.float32)
        y = (z * rnorm).to(DX.dtype.element_ty).to(tl.float32)
        # _l2norm_bwd, then Inductor's sigmoid backward (same operation order), rounding where the unfused path stores.
        dz = ((dy - y * tl.sum(dy * y, axis=0)) * rnorm).to(DX.dtype.element_ty).to(tl.float32)
        dg = ((dz * x) * (sig * (1.0 - sig))).to(DX.dtype.element_ty).to(tl.float32)
        tl.store(DX + row * stride_x + cols, (dz * sig).to(DX.dtype.element_ty), mask=mask)
        tl.store(DG + row * D + cols, (dg * sc).to(DG.dtype.element_ty), mask=mask)
        if WRITE_PART:
            tl.store(PS + row * D + cols, (dg * g0).to(PS.dtype.element_ty), mask=mask)

    @triton.jit
    def _l2norm_fwd(X, Y, RNORM, stride, D: tl.constexpr, eps, BLOCK_D: tl.constexpr):
        """One row of ``Y = X / sqrt(sum(X^2) + eps)`` in fp32, stored in ``Y``'s dtype.

        ``X`` / ``Y``: ``[rows, D]`` with the shared row stride ``stride`` (unit column stride); ``RNORM``: fp32
        ``[rows]`` reciprocal norms, saved for backward. Constexprs: ``D`` (row length) and ``BLOCK_D`` (power of two
        ``>= D``).
        """
        row = tl.program_id(0).to(tl.int64)  # int64: row * stride exceeds 2^31 at >130k tokens
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        rnorm = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) + eps)
        tl.store(Y + row * stride + cols, (x * rnorm).to(Y.dtype.element_ty), mask=mask)
        tl.store(RNORM + row, rnorm)

    @triton.jit
    def _l2norm_bwd(DY, Y, RNORM, DX, stride, D: tl.constexpr, BLOCK_D: tl.constexpr):
        """One row of ``DX = (DY - Y * sum(DY * Y)) * RNORM`` (fp32 math, stored in ``DX``'s dtype).

        ``DY`` / ``Y`` / ``DX``: ``[rows, D]`` with the shared row stride ``stride``; ``Y`` is the forward output and
        ``RNORM`` the fp32 ``[rows]`` reciprocal norms of :func:`_l2norm_fwd`. ``D`` / ``BLOCK_D`` as in the forward.
        """
        # d/dx (x * r) = r * (I - y y^T) with y = x * r
        row = tl.program_id(0).to(tl.int64)  # int64: row * stride exceeds 2^31 at >130k tokens
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        dy = tl.load(DY + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(Y + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        rnorm = tl.load(RNORM + row)
        dx = (dy - y * tl.sum(dy * y, axis=0)) * rnorm
        tl.store(DX + row * stride + cols, dx.to(DX.dtype.element_ty), mask=mask)

    @triton.jit
    def _scaled_l2norm_fwd(X, SCALE, Y, RNORM, stride, num_scale_rows, D: tl.constexpr, eps, BLOCK_D: tl.constexpr):
        """One row of ``Y = s^2 * X / sqrt(sum(X^2) + eps)`` in fp32, stored in ``Y``'s dtype.

        ``X`` / ``Y``: ``[rows, D]`` with the shared row stride ``stride``; ``SCALE``: contiguous ``[num_scale_rows,
        D]`` (e.g. ``[heads, head_dim]``), row ``r`` uses scale row ``r % num_scale_rows``; ``RNORM``: fp32 ``[rows]``
        reciprocal norms, saved for backward. Constexprs: ``D`` and ``BLOCK_D`` (power of two ``>= D``).
        """
        row = tl.program_id(0).to(tl.int64)  # int64: row * stride exceeds 2^31 at >130k tokens
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(SCALE + (row % num_scale_rows) * D + cols, mask=mask, other=1.0).to(tl.float32)
        rnorm = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) + eps)
        tl.store(Y + row * stride + cols, ((scale * scale) * (x * rnorm)).to(Y.dtype.element_ty), mask=mask)
        tl.store(RNORM + row, rnorm)

    @triton.jit
    def _scaled_l2norm_bwd(
        DY,
        X,
        SCALE,
        RNORM,
        DX,
        DSCALE_PART,
        stride,
        num_scale_rows,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        WRITE_PART: tl.constexpr,
    ):
        """Backward of :func:`_scaled_l2norm_fwd` for one row.

        ``DY`` / ``X`` / ``DX``: ``[rows, D]`` with the shared row stride ``stride``; ``SCALE`` / ``num_scale_rows`` /
        ``RNORM``: as in the forward. ``DSCALE_PART``: contiguous fp32 ``[rows, D]`` per-row partials ``2 s dy n`` of
        the scale gradient, written only when the constexpr ``WRITE_PART`` is set. ``D`` / ``BLOCK_D`` as in the
        forward.
        """
        # y = s^2 * n, n = x * r: dn = dy * s^2, dx = r * (dn - n (dn . n)), ds_partial = 2 s * dy * n
        row = tl.program_id(0).to(tl.int64)  # int64: row * stride exceeds 2^31 at >130k tokens
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        dy = tl.load(DY + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(SCALE + (row % num_scale_rows) * D + cols, mask=mask, other=1.0).to(tl.float32)
        rnorm = tl.load(RNORM + row)
        n = x * rnorm
        dn = dy * scale * scale
        dx = (dn - n * tl.sum(dn * n, axis=0)) * rnorm
        tl.store(DX + row * stride + cols, dx.to(DX.dtype.element_ty), mask=mask)
        if WRITE_PART:
            tl.store(DSCALE_PART + row * D + cols, 2.0 * scale * dy * n, mask=mask)

    @triton.jit
    def _slerp_fwd(A, B, LR, Y, stride, D: tl.constexpr, eps, BLOCK_D: tl.constexpr):
        """One row of the nGPT update ``Y = norm(norm(A) + LR * (norm(B) - norm(A)))`` in fp32.

        ``A`` / ``B`` / ``Y``: ``[rows, D]`` with the shared row stride ``stride`` (``B`` already in ``A``'s dtype);
        ``LR``: fp32 ``[D]`` step ``|alpha * alpha_scale|``. ``eps`` is added to every sum of squares. Constexprs:
        ``D`` and ``BLOCK_D`` (power of two ``>= D``).
        """
        row = tl.program_id(0).to(tl.int64)  # int64: row * stride exceeds 2^31 at >130k tokens
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        a = tl.load(A + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(B + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        lr = tl.load(LR + cols, mask=mask, other=0.0)
        ya = a * (1.0 / tl.sqrt(tl.sum(a * a, axis=0) + eps))
        yb = b * (1.0 / tl.sqrt(tl.sum(b * b, axis=0) + eps))
        s = ya + lr * (yb - ya)
        y = s * (1.0 / tl.sqrt(tl.sum(s * s, axis=0) + eps))
        tl.store(Y + row * stride + cols, y.to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _slerp_bwd(
        DY,
        A,
        B,
        LR,
        DA,
        DB,
        DLR_PART,
        n_rows,
        stride,
        D: tl.constexpr,
        eps,
        BLOCK_D: tl.constexpr,
        WRITE_PART: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
    ):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """Backward of :func:`_slerp_fwd` for a group of rows.

        ``DY`` / ``DA`` / ``DB``: incoming gradient and the gradients of ``A`` / ``B``, ``[n_rows, D]`` with a shared
        row stride. ``DLR_PART``: contiguous fp32 ``[ceil(n_rows / ROWS_PER_PROGRAM), D]`` partials of the
        ``LR`` gradient, written only when ``WRITE_PART`` is set. ``A`` / ``B`` / ``LR`` / ``eps``: as in the forward.
        """
        program = tl.program_id(0).to(tl.int64)  # Row offsets can exceed 2^31.
        cols = tl.arange(0, BLOCK_D)
        lr = tl.load(LR + cols, mask=cols < D, other=0.0)
        partial = tl.full((BLOCK_D,), 0.0, tl.float32)
        for offset in tl.static_range(ROWS_PER_PROGRAM):
            row = program * ROWS_PER_PROGRAM + offset
            mask = cols < D
            if ROWS_PER_PROGRAM > 1:
                mask = mask & (row < n_rows)
            # Recompute the forward in fp32, then differentiate the three normalizations.
            a = tl.load(A + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(B + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
            ra = 1.0 / tl.sqrt(tl.sum(a * a, axis=0) + eps)
            rb = 1.0 / tl.sqrt(tl.sum(b * b, axis=0) + eps)
            ya = a * ra
            yb = b * rb
            s = ya + lr * (yb - ya)
            rs = 1.0 / tl.sqrt(tl.sum(s * s, axis=0) + eps)
            y = s * rs
            ds = (dy - y * tl.sum(dy * y, axis=0)) * rs
            dya = ds * (1.0 - lr)
            dyb = ds * lr
            da = (dya - ya * tl.sum(dya * ya, axis=0)) * ra
            db = (dyb - yb * tl.sum(dyb * yb, axis=0)) * rb
            tl.store(DA + row * stride + cols, da.to(DA.dtype.element_ty), mask=mask)
            tl.store(DB + row * stride + cols, db.to(DB.dtype.element_ty), mask=mask)
            if WRITE_PART:
                contribution = ds * (yb - ya)
                if ROWS_PER_PROGRAM > 1:
                    contribution = tl.where(row < n_rows, contribution, 0.0)
                partial += contribution
        if WRITE_PART:
            tl.store(DLR_PART + program * D + cols, partial, mask=cols < D)

    def _launch_slerp_backward(
        dy: torch.Tensor, a: torch.Tensor, b: torch.Tensor, lr: torch.Tensor, eps: float, need_lr: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Compute SLERP gradients on one CUDA device.

        Args:
            dy: Contiguous output gradient of shape ``[rows, hidden]`` in ``a``'s dtype.
            a: Contiguous input of shape ``[rows, hidden]``.
            b: Contiguous input of shape ``[rows, hidden]`` in ``a``'s dtype.
            lr: Contiguous fp32 interpolation step of shape ``[hidden]``.
            eps: Stabilizer for the squared norms.
            need_lr: Compute the gradient of ``lr``.

        Returns:
            ``da`` and ``db`` have the shapes and dtypes of ``a`` and ``b``. ``dlr`` has shape
            ``[hidden]`` and dtype fp32 if requested, otherwise it is ``None``. All tensors are local
            and on the input CUDA device.
        """
        n_rows, width = a.shape
        da, db = torch.empty_like(a), torch.empty_like(b)
        # Keep enough independent programs on short inputs and bound each program's register use.
        rows_per_program = 4 if need_lr and n_rows >= 4096 and width <= 4096 else 1
        programs = triton.cdiv(n_rows, rows_per_program)
        partials = torch.empty((programs, width), dtype=torch.float32, device=a.device) if need_lr else da
        if n_rows:
            _slerp_bwd[(programs,)](
                dy,
                a,
                b,
                lr,
                da,
                db,
                partials,
                n_rows,
                a.stride(0),
                width,
                eps,
                BLOCK_D=triton.next_power_of_2(width),
                WRITE_PART=need_lr,
                ROWS_PER_PROGRAM=rows_per_program,
                num_warps=8 if rows_per_program > 1 and width > 1024 else 4,
            )
        dlr = partials.sum(0) if need_lr else None
        return da, db, dlr


class _L2NormContext(Protocol):
    """Autograd context of :class:`_L2Norm`: what its forward keeps for the backward."""

    block: int

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, torch.Tensor]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _L2Norm(torch.autograd.Function):
    """Triton autograd function behind :func:`l2norm`."""

    @staticmethod
    def forward(ctx: _L2NormContext, x: torch.Tensor, eps: float) -> torch.Tensor:
        """Normalize the last dimension of ``x`` (fp32 math, ``x``'s dtype out).

        Args:
            ctx: Autograd context; saves the output (``[rows, D]``) and the fp32 ``[rows]`` reciprocal norms.
            x: Tensor ``[..., D]`` with any leading dimensions (flattened into ``rows``); a plain local tensor.
            eps: Added to the sum of squares.

        Returns:
            Tensor with the shape and dtype of ``x``; the gradient ``dx`` has the same shape.
        """
        x2 = x.contiguous().view(-1, x.shape[-1])
        n, d = x2.shape
        y = torch.empty_like(x2)
        rnorm = torch.empty(n, dtype=torch.float32, device=x.device)
        block = triton.next_power_of_2(d)
        _l2norm_fwd[(n,)](x2, y, rnorm, x2.stride(0), d, eps, BLOCK_D=block)
        ctx.save_for_backward(y, rnorm)
        ctx.block = block
        return y.view(x.shape)

    @staticmethod
    def backward(ctx: _L2NormContext, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Gradient of :meth:`forward`.

        Args:
            ctx: Context holding the forward output ``y`` ``[rows, D]`` and the fp32 reciprocal norms ``[rows]``.
            dy: Gradient of the output, shape of ``x`` (``[..., D]``); cast to ``x``'s dtype.

        Returns:
            ``(dx, None)``: ``dx`` with the shape of ``dy`` in ``x``'s dtype, and no gradient for ``eps``.
        """
        y, rnorm = ctx.saved_tensors
        dy2 = dy.contiguous().view(y.shape).to(y.dtype)
        dx = torch.empty_like(y)
        _l2norm_bwd[(y.shape[0],)](dy2, y, rnorm, dx, y.stride(0), y.shape[1], BLOCK_D=ctx.block)
        return dx.view(dy.shape), None


class _ScaledL2NormContext(Protocol):
    """Autograd context of :class:`_ScaledL2Norm`: what its forward keeps for the backward."""

    block: int
    scale_shape: torch.Size

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    @property
    def needs_input_grad(self) -> tuple[bool, bool, bool]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _ScaledL2Norm(torch.autograd.Function):
    """Triton autograd function behind :func:`scaled_l2norm`."""

    @staticmethod
    def forward(ctx: _ScaledL2NormContext, x: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
        """``scale^2 * l2norm(x)`` over the last dimension.

        Args:
            ctx: Autograd context; saves ``x`` as ``[rows, head_dim]``, ``scale`` as ``[heads, head_dim]`` and the fp32
                ``[rows]`` reciprocal norms.
            x: Tensor of shape ``[..., heads, head_dim]``, with arbitrary leading dimensions (``heads`` local under
                tensor parallelism).
            scale: Plain (local) tensor of shape ``[heads, head_dim]``, broadcast over the leading dimensions of ``x``.
            eps: Added to the sum of squares.

        Returns:
            Tensor with the shape and dtype of ``x``. In backward, ``dscale`` has the shape of ``scale`` (summed over
            the leading dimensions).
        """
        d = x.shape[-1]
        x2 = x.contiguous().view(-1, d)
        s2 = scale.contiguous().view(-1, d)
        n = x2.shape[0]
        y = torch.empty_like(x2)
        rnorm = torch.empty(n, dtype=torch.float32, device=x.device)
        block = triton.next_power_of_2(d)
        _scaled_l2norm_fwd[(n,)](x2, s2, y, rnorm, x2.stride(0), s2.shape[0], d, eps, BLOCK_D=block)
        ctx.save_for_backward(x2, s2, rnorm)
        ctx.block = block
        ctx.scale_shape = scale.shape
        return y.view(x.shape)

    @staticmethod
    def backward(ctx: _ScaledL2NormContext, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Gradients of :meth:`forward` with respect to ``x`` and ``scale``.

        Args:
            ctx: Context holding ``x`` as ``[rows, head_dim]`` (``rows`` = all leading dimensions of ``x`` flattened),
                ``scale`` as ``[heads, head_dim]`` and the fp32 reciprocal norms ``[rows]``.
            dy: Gradient of the output, shape of ``x`` (``[..., heads, head_dim]``); cast to ``x``'s dtype.

        Returns:
            ``(dx, dscale, None)``: ``dx`` with the shape of ``dy`` in ``x``'s dtype; ``dscale`` with the shape and
            dtype of ``scale``, the fp32 per-element partials ``2 * scale * dy * l2norm(x)`` summed over all leading
            dimensions of ``x`` (this rank's rows only: under tensor parallelism ``scale`` is the local head shard,
            and data-parallel reduction is left to FSDP), or ``None`` when ``scale`` needs no gradient; no gradient for
            ``eps``.
        """
        x2, s2, rnorm = ctx.saved_tensors
        d = x2.shape[1]
        dy2 = dy.contiguous().view(-1, d).to(x2.dtype)
        dx = torch.empty_like(x2)
        # The fp32 per-row partials (as large as x) are only materialized when the scale is trained.
        need_scale = ctx.needs_input_grad[1]
        dscale_part = torch.empty(x2.shape, dtype=torch.float32, device=x2.device) if need_scale else dx
        _scaled_l2norm_bwd[(x2.shape[0],)](
            dy2, x2, s2, rnorm, dx, dscale_part, x2.stride(0), s2.shape[0], d, BLOCK_D=ctx.block, WRITE_PART=need_scale
        )
        dscale = None
        if need_scale:
            dscale = dscale_part.view(-1, s2.shape[0], d).sum(0).view(ctx.scale_shape).to(s2.dtype)
        return dx.view(dy.shape), dscale, None


class _SlerpL2NormContext(Protocol):
    """Autograd context of :class:`_SlerpL2Norm`: what its forward keeps for the backward."""

    alpha_scale: float
    eps: float
    b_dtype: torch.dtype

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...

    @property
    def needs_input_grad(self) -> tuple[bool, bool, bool, bool, bool]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _SlerpL2Norm(torch.autograd.Function):
    """Triton autograd function behind :func:`slerp_l2norm`."""

    @staticmethod
    def forward(
        ctx: _SlerpL2NormContext, a: torch.Tensor, b: torch.Tensor, alpha: torch.Tensor, alpha_scale: float, eps: float
    ) -> torch.Tensor:
        """nGPT residual update ``norm(norm(a) + |alpha * alpha_scale| * (norm(b) - norm(a)))``.

        Args:
            ctx: Autograd context; saves ``a`` and ``b`` as ``[rows, D]`` (``b`` cast to ``a``'s dtype), ``alpha`` and
                the fp32 step ``[D]`` (the backward recomputes the forward from them).
            a: Residual stream ``[..., D]`` (any leading dimensions).
            b: Mixer output with the shape of ``a`` (cast to ``a``'s dtype).
            alpha: Per-channel step ``[D]``, broadcast over the leading dimensions.
            alpha_scale: Fixed factor of ``alpha``.
            eps: Added to the sums of squares.

        Returns:
            Tensor with the shape and dtype of ``a``; ``db`` is returned in ``b``'s dtype and ``dalpha`` as ``[D]``.
        """
        d = a.shape[-1]
        a2 = a.contiguous().view(-1, d)
        b2 = b.contiguous().view(-1, d).to(a.dtype)
        lr = (alpha.float() * alpha_scale).abs().contiguous()
        y = torch.empty_like(a2)
        block = triton.next_power_of_2(d)
        _slerp_fwd[(a2.shape[0],)](a2, b2, lr, y, a2.stride(0), d, eps, BLOCK_D=block)
        ctx.save_for_backward(a2, b2, alpha, lr)
        ctx.alpha_scale, ctx.eps, ctx.b_dtype = alpha_scale, eps, b.dtype
        return y.view(a.shape)

    @staticmethod
    def backward(ctx: _SlerpL2NormContext, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Gradients of :meth:`forward` with respect to ``a``, ``b`` and ``alpha``.

        Args:
            ctx: Context holding ``a`` and ``b`` as ``[rows, D]`` (both in ``a``'s dtype), ``alpha`` and the fp32 step
                ``lr = |alpha * alpha_scale|`` ``[D]``.
            dy: Gradient of the output, shape of ``a`` (``[..., D]``); cast to ``a``'s dtype.

        Returns:
            ``(da, db, dalpha, None, None)``: ``da`` with the shape of ``dy`` in ``a``'s dtype; ``db`` with that shape
            in ``b``'s original dtype; ``dalpha`` ``[D]`` in ``alpha``'s dtype (the fp32 partials summed over
            all leading dimensions, times ``sign(alpha * alpha_scale) * alpha_scale``) or ``None`` when ``alpha``
            needs no gradient; no gradients for ``alpha_scale`` and ``eps``.
        """
        a2, b2, alpha, lr = ctx.saved_tensors
        d = a2.shape[1]
        dy2 = dy.contiguous().view(-1, d).to(a2.dtype)
        need_alpha = ctx.needs_input_grad[2]
        da, db, dlr = _launch_slerp_backward(dy2, a2, b2, lr, ctx.eps, need_alpha)
        dalpha = None
        if dlr is not None:
            # lr = |alpha * c|  =>  d alpha = d lr * sign(alpha * c) * c
            scaled = alpha.float() * ctx.alpha_scale
            dalpha = (dlr * torch.sign(scaled) * ctx.alpha_scale).to(alpha.dtype)
        return da.view(dy.shape), db.view(dy.shape).to(ctx.b_dtype), dalpha, None, None


class _GatedL2NormContext(Protocol):
    """Autograd context of :class:`_GatedL2Norm`: what its forward keeps for the backward."""

    block: int
    gate_shape: torch.Size
    gate_dtype: torch.dtype
    scale_shape: torch.Size

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...

    @property
    def needs_input_grad(self) -> tuple[bool, bool, bool, bool]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _GatedL2Norm(torch.autograd.Function):
    """Triton autograd function behind :func:`gated_l2norm`."""

    @staticmethod
    def forward(
        ctx: _GatedL2NormContext, x: torch.Tensor, gate: torch.Tensor, scale: torch.Tensor, eps: float
    ) -> torch.Tensor:
        """``l2norm(x * sigmoid(gate * scale))`` over the last dimension.

        Args:
            ctx: Autograd context; saves ``x`` and ``gate`` as ``[rows, D]``, ``scale`` as ``[D]`` in the gate dtype and
                the fp32 ``[rows]`` reciprocal norms.
            x: Attention output ``[..., D]`` (any leading dimensions).
            gate: Gate logits with the shape of ``x`` (may be a strided view of a fused projection output).
            scale: Per-channel scale ``[D]``, broadcast over the leading dimensions.
            eps: Added to the sum of squares.

        Returns:
            Tensor with the shape and dtype of ``x``; ``dgate`` has ``gate``'s shape and ``dscale`` ``scale``'s.
        """
        d = x.shape[-1]
        x2 = x.contiguous().view(-1, d)
        g2 = gate.reshape(-1, d)
        if g2.stride(-1) != 1:
            g2 = g2.contiguous()
        s1 = scale.reshape(-1).to(gate.dtype).contiguous()
        y = torch.empty_like(x2)
        rnorm = torch.empty(x2.shape[0], dtype=torch.float32, device=x.device)
        block = triton.next_power_of_2(d)
        _gated_l2norm_fwd[(x2.shape[0],)](x2, g2, s1, y, rnorm, x2.stride(0), g2.stride(0), d, eps, BLOCK_D=block)
        ctx.save_for_backward(x2, g2, s1, rnorm)
        ctx.block, ctx.gate_shape, ctx.gate_dtype, ctx.scale_shape = block, gate.shape, gate.dtype, scale.shape
        return y.view(x.shape)

    @staticmethod
    def backward(ctx: _GatedL2NormContext, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Gradients of :meth:`forward` with respect to ``x``, ``gate`` and ``scale``.

        Args:
            ctx: Context holding ``x`` and ``gate`` as ``[rows, D]``, ``scale`` as ``[D]`` (gate dtype) and the fp32
                reciprocal norms ``[rows]``.
            dy: Gradient of the output, shape of ``x`` (``[..., D]``); cast to ``x``'s dtype.

        Returns:
            ``(dx, dgate, dscale, None)``: ``dx`` with the shape of ``dy`` in ``x``'s dtype; ``dgate`` with ``gate``'s
            shape and dtype (contiguous, also for a strided ``gate``); ``dscale`` with ``scale``'s shape, the
            gate-dtype per-element products summed over the leading dimensions (as ATen sums the unfused path), or
            ``None`` when ``scale`` needs no gradient; no gradient for ``eps``.
        """
        x2, g2, s1, rnorm = ctx.saved_tensors
        d = x2.shape[1]
        dy2 = dy.contiguous().view(-1, d).to(x2.dtype)
        dx = torch.empty_like(x2)
        dg = torch.empty(g2.shape, dtype=ctx.gate_dtype, device=x2.device)
        need_scale = ctx.needs_input_grad[2]
        # Unfused: the scale grad is the activation-dtype product ``d(gate*scale) * gate`` summed by ATen.
        ps = torch.empty(g2.shape, dtype=ctx.gate_dtype, device=x2.device) if need_scale else dg
        _gated_l2norm_bwd[(x2.shape[0],)](
            dy2, x2, g2, s1, rnorm, dx, dg, ps, x2.stride(0), g2.stride(0), d, BLOCK_D=ctx.block, WRITE_PART=need_scale
        )
        dscale = ps.view(*ctx.gate_shape).sum_to_size(ctx.scale_shape) if need_scale else None
        return dx.view(dy.shape), dg.view(ctx.gate_shape), dscale, None


class _ScaledSwiGLUContext(Protocol):
    """Autograd context of :class:`_ScaledSwiGLU`: what its forward keeps for the backward."""

    shape: torch.Size

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    @property
    def needs_input_grad(self) -> tuple[bool, bool, bool]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _ScaledSwiGLU(torch.autograd.Function):
    """Fused ``[gate; up]`` input ``[..., 2F]``; the gradient is one ``[..., 2F]`` tensor."""

    BLOCK = 1024

    @staticmethod
    def forward(ctx: _ScaledSwiGLUContext, gu: torch.Tensor, sg: torch.Tensor, su: torch.Tensor) -> torch.Tensor:
        """``silu(gate * sg) * (up * su)`` of the fused projection output.

        Args:
            ctx: Autograd context; saves ``gu`` as ``[rows, 2F]`` and both scales as fp32 ``[F]``.
            gu: ``[..., 2F]`` with the gate in the first ``F`` channels and up in the last ``F``.
            sg: Gate scale ``[F]``, broadcast over the leading dimensions.
            su: Up scale ``[F]``, broadcast over the leading dimensions.

        Returns:
            Tensor ``[..., F]`` in ``gu``'s dtype.
        """
        shape = gu.shape
        f = shape[-1] // 2
        gu2 = gu.reshape(-1, 2 * f).contiguous()
        sg32, su32 = sg.float().contiguous(), su.float().contiguous()
        out = _swiglu_forward(gu2[:, :f], gu2[:, f:], sg32, su32)
        ctx.save_for_backward(gu2, sg32, su32)
        ctx.shape = shape
        return out.reshape(*shape[:-1], f)

    @staticmethod
    def backward(ctx: _ScaledSwiGLUContext, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Gradients of :meth:`forward` with respect to ``gu``, ``sg`` and ``su``.

        Args:
            ctx: Context holding ``gu`` as ``[rows, 2F]`` and the fp32 scales ``[F]``.
            dy: Gradient of the output ``[..., F]`` in ``gu``'s dtype.

        Returns:
            ``(dgu, dsg, dsu)``: ``dgu`` ``[..., 2F]`` in ``gu``'s dtype (gate gradient in the first ``F`` channels);
            ``dsg`` / ``dsu`` fp32 ``[F]`` (per-element partials summed over all leading dimensions; autograd casts
            them to the scales' dtype), or ``None`` for a scale that needs no gradient.
        """
        gu2, sg32, su32 = ctx.saved_tensors
        f = gu2.shape[-1] // 2
        dgu = torch.empty_like(gu2)
        g2, u2 = gu2[:, :f], gu2[:, f:]
        dsg, dsu = _swiglu_backward(dy, g2, u2, sg32, su32, dgu[:, :f], dgu[:, f:], ctx.needs_input_grad[1:3])
        return dgu.reshape(ctx.shape), dsg, dsu


class _ScaledSwiGLUSplitContext(Protocol):
    """Autograd context of :class:`_ScaledSwiGLUSplit`: what its forward keeps for the backward."""

    shape: torch.Size

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...

    @property
    def needs_input_grad(self) -> tuple[bool, bool, bool, bool]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _ScaledSwiGLUSplit(torch.autograd.Function):
    """Separate gate / up inputs ``[..., F]`` (e.g. from two FP8 TE linears); separate contiguous gradients."""

    @staticmethod
    def forward(
        ctx: _ScaledSwiGLUSplitContext, g: torch.Tensor, u: torch.Tensor, sg: torch.Tensor, su: torch.Tensor
    ) -> torch.Tensor:
        """``silu(g * sg) * (u * su)``.

        Args:
            ctx: Autograd context; saves ``g`` and ``u`` as ``[rows, F]`` (unit last stride) and both scales as fp32
                ``[F]``.
            g: Gate projection ``[..., F]``.
            u: Up projection with the shape of ``g``.
            sg: Gate scale ``[F]``, broadcast over the leading dimensions.
            su: Up scale ``[F]``, broadcast over the leading dimensions.

        Returns:
            Tensor with the shape and dtype of ``g``.
        """
        shape = g.shape
        f = shape[-1]
        g2, u2 = _rows(g, f), _rows(u, f)
        sg32, su32 = sg.float().contiguous(), su.float().contiguous()
        out = _swiglu_forward(g2, u2, sg32, su32)
        ctx.save_for_backward(g2, u2, sg32, su32)
        ctx.shape = shape
        return out.reshape(shape)

    @staticmethod
    def backward(ctx: _ScaledSwiGLUSplitContext, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Gradients of :meth:`forward` with respect to ``g``, ``u``, ``sg`` and ``su``.

        Args:
            ctx: Context holding ``g`` and ``u`` as ``[rows, F]`` and the fp32 scales ``[F]``.
            dy: Gradient of the output, shape of ``g`` (``[..., F]``), in ``g``'s dtype.

        Returns:
            ``(dg, du, dsg, dsu)``: ``dg`` / ``du`` with the shape of ``g`` in ``g``'s / ``u``'s dtype (new contiguous
            tensors); ``dsg`` / ``dsu`` fp32 ``[F]`` (per-element partials summed over all leading dimensions;
            autograd casts them to the scales' dtype), or ``None`` for a scale that needs no gradient.
        """
        g2, u2, sg32, su32 = ctx.saved_tensors
        dg = torch.empty(g2.shape, dtype=g2.dtype, device=g2.device)
        du = torch.empty(u2.shape, dtype=u2.dtype, device=u2.device)
        dsg, dsu = _swiglu_backward(dy, g2, u2, sg32, su32, dg, du, ctx.needs_input_grad[2:4])
        return dg.reshape(ctx.shape), du.reshape(ctx.shape), dsg, dsu


def _rows(x: torch.Tensor, f: int) -> torch.Tensor:
    """View ``x`` as ``[rows, f]`` with a unit last stride (copying only if needed).

    Args:
        x: Tensor ``[..., f]``, possibly a strided view (e.g. one half of a fused projection output).
        f: Size of the last dimension.

    Returns:
        ``[rows, f]`` (``rows`` = the leading dimensions flattened), a view of ``x`` when possible; the row stride
        may exceed ``f``. Same dtype as ``x``.
    """
    x2 = x.reshape(-1, f)
    return x2 if x2.stride(-1) == 1 else x2.contiguous()


def _swiglu_forward(g2: torch.Tensor, u2: torch.Tensor, sg32: torch.Tensor, su32: torch.Tensor) -> torch.Tensor:
    """Launch :func:`_swiglu_fwd` (no kernel launch for zero rows).

    Args:
        g2: Gate activations ``[rows, F]`` with unit last stride (any row stride).
        u2: Up activations with the shape of ``g2`` (unit last stride, any row stride).
        sg32: Contiguous fp32 gate scale ``[F]``.
        su32: Contiguous fp32 up scale ``[F]``.

    Returns:
        New contiguous ``silu(sg32 * g2) * (su32 * u2)`` of shape ``[rows, F]`` in ``g2``'s dtype.
    """
    out = torch.empty(g2.shape[0], g2.shape[1], dtype=g2.dtype, device=g2.device)
    n = out.numel()
    if n:
        f = g2.shape[1]
        _swiglu_fwd[(triton.cdiv(n, _ScaledSwiGLU.BLOCK),)](
            g2, u2, g2.stride(0), u2.stride(0), sg32, su32, out, n, f, BLOCK=_ScaledSwiGLU.BLOCK
        )
    return out


def _swiglu_backward(
    dy: torch.Tensor,
    g2: torch.Tensor,
    u2: torch.Tensor,
    sg32: torch.Tensor,
    su32: torch.Tensor,
    dg: torch.Tensor,
    du: torch.Tensor,
    needs: tuple[bool, bool],
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Launch :func:`_swiglu_bwd`, writing the gate/up gradients into ``dg`` / ``du`` in place.

    Args:
        dy: Gradient of the SwiGLU output, any shape with ``rows * F`` elements (reshaped to a contiguous
            ``[rows, F]``), in the activation dtype.
        g2: Forward gate activations ``[rows, F]`` (unit last stride, any row stride).
        u2: Forward up activations with the shape of ``g2``.
        sg32: Contiguous fp32 gate scale ``[F]``.
        su32: Contiguous fp32 up scale ``[F]``.
        dg: Preallocated gate gradient ``[rows, F]`` (unit last stride, any row stride, e.g. the first half of a fused
            ``[rows, 2F]`` gradient); overwritten in place.
        du: Preallocated up gradient, like ``dg``; overwritten in place.
        needs: ``(need_sg, need_su)``: which scale gradients to compute.

    Returns:
        ``(dsg, dsu)``: fp32 ``[F]`` scale gradients (fp32 per-element partials summed over the rows), or ``None``
        where ``needs`` is false.
    """
    f = g2.shape[1]
    need_sg, need_su = needs
    dy2 = dy.reshape(-1, f).contiguous()
    n = dy2.numel()
    pg = torch.empty(dy2.shape, dtype=torch.float32, device=dy.device) if need_sg else dg
    pu = torch.empty(dy2.shape, dtype=torch.float32, device=dy.device) if need_su else dg
    if n:
        strides = (g2.stride(0), u2.stride(0))
        _swiglu_bwd[(triton.cdiv(n, _ScaledSwiGLU.BLOCK),)](
            dy2,
            g2,
            u2,
            *strides,
            sg32,
            su32,
            dg,
            du,
            dg.stride(0),
            du.stride(0),
            pg,
            pu,
            n,
            f,
            need_sg,
            need_su,
            BLOCK=_ScaledSwiGLU.BLOCK,
        )
    return (pg.sum(0) if need_sg else None), (pu.sum(0) if need_su else None)


# --------------------------------------------------------------------------------------------- torch.compile path
# Dynamo cannot reliably trace the Triton launches inside the autograd Functions above (symbolic grid sizes under
# dynamic shapes). Under ``torch.compile`` the public functions route to these custom ops instead: each Triton
# kernel is one opaque graph node (Inductor fuses the surrounding elementwise code) and autograd is registered on
# the forward op. Same kernels, same math; eager execution keeps using the autograd Functions.


class _L2NormOpContext(Protocol):
    """Autograd context of :func:`_op_l2norm_fwd` (``_l2norm_setup`` / ``_l2norm_backward``)."""

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, torch.Tensor]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _ScaledL2NormOpContext(Protocol):
    """Autograd context of :func:`_op_scaled_l2norm_fwd` (``_scaled_l2norm_setup`` / ``_scaled_l2norm_backward``)."""

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    @property
    def needs_input_grad(self) -> tuple[bool, bool, bool]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _SlerpOpContext(Protocol):
    """Autograd context of :func:`_op_slerp_fwd` (``_slerp_setup`` / ``_slerp_backward``)."""

    eps: float

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    @property
    def needs_input_grad(self) -> tuple[bool, bool, bool, bool]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _FourTensorOpContext(Protocol):
    """Autograd context of :func:`_op_gated_fwd` and :func:`_op_swiglu_fwd`: four saved tensors, four inputs."""

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...

    @property
    def needs_input_grad(self) -> tuple[bool, bool, bool, bool]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


if HAVE_TRITON:
    _LIB = "dory_ngpt"

    def _block(d: int) -> int:
        """Column block of the row kernels.

        Args:
            d: Row length ``D``.

        Returns:
            The smallest power of two ``>= d`` (``BLOCK_D``).
        """
        return triton.next_power_of_2(d)

    # l2norm ------------------------------------------------------------------------------------------------------
    @torch.library.custom_op(f"{_LIB}::l2norm_fwd", mutates_args=())
    def _op_l2norm_fwd(x2: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Custom-op forward of :func:`l2norm`.

        Args:
            x2: Contiguous ``[rows, D]`` (a plain local tensor).
            eps: Added to the sum of squares.

        Returns:
            ``(y, rnorm)``: new ``[rows, D]`` output in ``x2``'s dtype and the fp32 ``[rows]`` reciprocal norms.
        """
        n, d = x2.shape
        y = torch.empty_like(x2)
        rnorm = torch.empty(n, dtype=torch.float32, device=x2.device)
        if n:
            _l2norm_fwd[(n,)](x2, y, rnorm, x2.stride(0), d, eps, BLOCK_D=_block(d))
        return y, rnorm

    @_op_l2norm_fwd.register_fake
    def _(x2: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Fake (meta) implementation for tracing.

        Args:
            x2: Fake ``[rows, D]`` input.
            eps: Unused.

        Returns:
            Empty ``([rows, D] like x2, fp32 [rows])``, the real op's output metadata.
        """
        return torch.empty_like(x2), x2.new_empty(x2.shape[0], dtype=torch.float32)

    @torch.library.custom_op(f"{_LIB}::l2norm_bwd", mutates_args=())
    def _op_l2norm_bwd(dy2: torch.Tensor, y: torch.Tensor, rnorm: torch.Tensor) -> torch.Tensor:
        """Custom-op backward of :func:`l2norm`.

        Args:
            dy2: Contiguous incoming gradient ``[rows, D]`` in ``y``'s dtype.
            y: Forward output ``[rows, D]``.
            rnorm: fp32 ``[rows]`` reciprocal norms from the forward.

        Returns:
            New ``dx`` ``[rows, D]`` in ``y``'s dtype.
        """
        dx = torch.empty_like(y)
        if y.shape[0]:
            _l2norm_bwd[(y.shape[0],)](dy2, y, rnorm, dx, y.stride(0), y.shape[1], BLOCK_D=_block(y.shape[1]))
        return dx

    @_op_l2norm_bwd.register_fake
    def _(dy2: torch.Tensor, y: torch.Tensor, rnorm: torch.Tensor) -> torch.Tensor:
        """Fake (meta) implementation for tracing.

        Args:
            dy2: Fake incoming gradient ``[rows, D]``.
            y: Fake forward output ``[rows, D]``.
            rnorm: Fake ``[rows]`` reciprocal norms.

        Returns:
            Empty ``[rows, D]`` like ``y``.
        """
        return torch.empty_like(y)

    def _l2norm_setup(
        ctx: _L2NormOpContext, inputs: tuple[torch.Tensor, float], output: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        """Autograd setup of :func:`_op_l2norm_fwd`: save the output and the reciprocal norms on ``ctx``.

        Args:
            ctx: Autograd context.
            inputs: ``(x2, eps)`` of the forward call.
            output: ``(y, rnorm)``: ``[rows, D]`` output and fp32 ``[rows]`` reciprocal norms.

        Returns:
            None. The tensors are saved on ``ctx`` (no copies).
        """
        ctx.save_for_backward(output[0], output[1])

    def _l2norm_backward(
        ctx: _L2NormOpContext, dy: torch.Tensor, _drnorm: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, ...]:
        """Autograd backward of :func:`_op_l2norm_fwd`.

        Args:
            ctx: Context holding ``y`` ``[rows, D]`` and the fp32 ``rnorm`` ``[rows]``.
            dy: Gradient of ``y``, ``[rows, D]``; made contiguous and cast to ``y``'s dtype.
            _drnorm: Gradient of ``rnorm``; ignored (the reciprocal norms are a saved intermediate).

        Returns:
            ``(dx, None)``: ``dx`` ``[rows, D]`` in ``y``'s dtype, and no gradient for ``eps``.
        """
        y, rnorm = ctx.saved_tensors
        return _op_l2norm_bwd(dy.contiguous().to(y.dtype), y, rnorm), None

    _op_l2norm_fwd.register_autograd(_l2norm_backward, setup_context=_l2norm_setup)

    # scaled l2norm -----------------------------------------------------------------------------------------------
    @torch.library.custom_op(f"{_LIB}::scaled_l2norm_fwd", mutates_args=())
    def _op_scaled_l2norm_fwd(x2: torch.Tensor, s2: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Custom-op forward of :func:`scaled_l2norm`.

        Args:
            x2: Contiguous ``[rows, D]``; ``rows`` is a multiple of ``num_scale_rows`` (e.g. ``tokens * heads``).
            s2: Contiguous scale ``[num_scale_rows, D]`` (e.g. ``[heads, head_dim]``, local heads under TP); row ``r``
                of ``x2`` uses scale row ``r % num_scale_rows``.
            eps: Added to the sum of squares.

        Returns:
            ``(y, rnorm)``: new ``[rows, D]`` output in ``x2``'s dtype and the fp32 ``[rows]`` reciprocal norms.
        """
        n, d = x2.shape
        y = torch.empty_like(x2)
        rnorm = torch.empty(n, dtype=torch.float32, device=x2.device)
        if n:
            _scaled_l2norm_fwd[(n,)](x2, s2, y, rnorm, x2.stride(0), s2.shape[0], d, eps, BLOCK_D=_block(d))
        return y, rnorm

    @_op_scaled_l2norm_fwd.register_fake
    def _(x2: torch.Tensor, s2: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Fake (meta) implementation for tracing.

        Args:
            x2: Fake ``[rows, D]`` input.
            s2: Fake ``[num_scale_rows, D]`` scale.
            eps: Unused.

        Returns:
            Empty ``([rows, D] like x2, fp32 [rows])``, the real op's output metadata.
        """
        return torch.empty_like(x2), x2.new_empty(x2.shape[0], dtype=torch.float32)

    @torch.library.custom_op(f"{_LIB}::scaled_l2norm_bwd", mutates_args=())
    def _op_scaled_l2norm_bwd(
        dy2: torch.Tensor, x2: torch.Tensor, s2: torch.Tensor, rnorm: torch.Tensor, need_scale: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Custom-op backward of :func:`scaled_l2norm`.

        Args:
            dy2: Contiguous incoming gradient ``[rows, D]`` in ``x2``'s dtype.
            x2: Forward input ``[rows, D]``.
            s2: Forward scale ``[num_scale_rows, D]``.
            rnorm: fp32 ``[rows]`` reciprocal norms from the forward.
            need_scale: Whether to compute the scale gradient.

        Returns:
            ``(dx, dscale)``: ``dx`` ``[rows, D]`` in ``x2``'s dtype; ``dscale`` ``[num_scale_rows, D]`` in ``s2``'s
            dtype, the fp32 partials summed over the rows sharing each scale row, or zeros when ``need_scale`` is
            false (a custom op cannot return ``None``).
        """
        n, d = x2.shape
        dx = torch.empty_like(x2)
        part = torch.empty(x2.shape, dtype=torch.float32, device=x2.device) if need_scale else dx
        if n:
            _scaled_l2norm_bwd[(n,)](
                dy2, x2, s2, rnorm, dx, part, x2.stride(0), s2.shape[0], d, BLOCK_D=_block(d), WRITE_PART=need_scale
            )
        dscale = part.view(-1, s2.shape[0], d).sum(0).to(s2.dtype) if need_scale else s2.new_zeros(s2.shape)
        return dx, dscale

    @_op_scaled_l2norm_bwd.register_fake
    def _(
        dy2: torch.Tensor, x2: torch.Tensor, s2: torch.Tensor, rnorm: torch.Tensor, need_scale: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fake (meta) implementation for tracing.

        Args:
            dy2: Fake incoming gradient ``[rows, D]``.
            x2: Fake forward input ``[rows, D]``.
            s2: Fake scale ``[num_scale_rows, D]``.
            rnorm: Fake ``[rows]`` reciprocal norms.
            need_scale: Unused.

        Returns:
            Empty ``(like x2, like s2)``.
        """
        return torch.empty_like(x2), torch.empty_like(s2)

    def _scaled_l2norm_setup(
        ctx: _ScaledL2NormOpContext,
        inputs: tuple[torch.Tensor, torch.Tensor, float],
        output: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """Autograd setup of :func:`_op_scaled_l2norm_fwd`: save ``x2``, ``s2`` and the reciprocal norms on ``ctx``.

        Args:
            ctx: Autograd context.
            inputs: ``(x2, s2, eps)`` of the forward call.
            output: ``(y, rnorm)``: ``[rows, D]`` output and fp32 ``[rows]`` reciprocal norms.

        Returns:
            None. The tensors are saved on ``ctx`` (no copies).
        """
        x2, s2, _ = inputs
        ctx.save_for_backward(x2, s2, output[1])

    def _scaled_l2norm_backward(
        ctx: _ScaledL2NormOpContext, dy: torch.Tensor, _drnorm: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, ...]:
        """Autograd backward of :func:`_op_scaled_l2norm_fwd`.

        Args:
            ctx: Context holding ``x2`` ``[rows, D]``, ``s2`` ``[num_scale_rows, D]`` and the fp32 ``rnorm`` ``[rows]``.
            dy: Gradient of ``y``, ``[rows, D]``; made contiguous and cast to ``x2``'s dtype.
            _drnorm: Gradient of ``rnorm``; ignored.

        Returns:
            ``(dx, dscale, None)``: ``dx`` ``[rows, D]`` in ``x2``'s dtype; ``dscale`` ``[num_scale_rows, D]`` in
            ``s2``'s dtype, or ``None`` when ``s2`` needs no gradient; no gradient for ``eps``.
        """
        x2, s2, rnorm = ctx.saved_tensors
        need_scale = ctx.needs_input_grad[1]
        dx, dscale = _op_scaled_l2norm_bwd(dy.contiguous().to(x2.dtype), x2, s2, rnorm, need_scale)
        return dx, (dscale if need_scale else None), None

    _op_scaled_l2norm_fwd.register_autograd(_scaled_l2norm_backward, setup_context=_scaled_l2norm_setup)

    # slerp -------------------------------------------------------------------------------------------------------
    @torch.library.custom_op(f"{_LIB}::slerp_fwd", mutates_args=())
    def _op_slerp_fwd(a2: torch.Tensor, b2: torch.Tensor, lr: torch.Tensor, eps: float) -> torch.Tensor:
        """Custom-op forward of :func:`slerp_l2norm`.

        Args:
            a2: Contiguous residual stream ``[rows, D]``.
            b2: Contiguous block output ``[rows, D]`` in ``a2``'s dtype.
            lr: Contiguous fp32 step ``|alpha * alpha_scale|`` ``[D]``.
            eps: Added to the sums of squares.

        Returns:
            New ``[rows, D]`` output in ``a2``'s dtype.
        """
        y = torch.empty_like(a2)
        if a2.shape[0]:
            _slerp_fwd[(a2.shape[0],)](a2, b2, lr, y, a2.stride(0), a2.shape[1], eps, BLOCK_D=_block(a2.shape[1]))
        return y

    @_op_slerp_fwd.register_fake
    def _(a2: torch.Tensor, b2: torch.Tensor, lr: torch.Tensor, eps: float) -> torch.Tensor:
        """Fake (meta) implementation for tracing.

        Args:
            a2: Fake ``[rows, D]`` residual stream.
            b2: Fake ``[rows, D]`` block output.
            lr: Fake ``[D]`` step.
            eps: Unused.

        Returns:
            Empty ``[rows, D]`` like ``a2``.
        """
        return torch.empty_like(a2)

    @torch.library.custom_op(f"{_LIB}::slerp_bwd", mutates_args=())
    def _op_slerp_bwd(
        dy2: torch.Tensor, a2: torch.Tensor, b2: torch.Tensor, lr: torch.Tensor, eps: float, need_lr: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Custom-op backward of :func:`slerp_l2norm` (recomputes the forward).

        Args:
            dy2: Contiguous incoming gradient ``[rows, D]`` in ``a2``'s dtype.
            a2: Forward residual stream ``[rows, D]``.
            b2: Forward block output ``[rows, D]``.
            lr: fp32 step ``[D]``.
            eps: Added to the sums of squares, as in the forward.
            need_lr: Whether to compute the step gradient.

        Returns:
            ``(da, db, dlr)``: ``da`` / ``db`` ``[rows, D]`` in ``a2``'s / ``b2``'s dtype; ``dlr`` fp32 ``[D]`` (the
            partials summed over the rows), or zeros when ``need_lr`` is false.
        """
        da, db, dlr = _launch_slerp_backward(dy2, a2, b2, lr, eps, need_lr)
        return da, db, dlr if dlr is not None else torch.zeros_like(lr)

    @_op_slerp_bwd.register_fake
    def _(
        dy2: torch.Tensor, a2: torch.Tensor, b2: torch.Tensor, lr: torch.Tensor, eps: float, need_lr: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fake (meta) implementation for tracing.

        Args:
            dy2: Fake incoming gradient ``[rows, D]``.
            a2: Fake residual stream ``[rows, D]``.
            b2: Fake block output ``[rows, D]``.
            lr: Fake ``[D]`` step.
            eps: Unused.
            need_lr: Unused.

        Returns:
            Empty ``(like a2, like b2, like lr)``.
        """
        return torch.empty_like(a2), torch.empty_like(b2), torch.empty_like(lr)

    def _slerp_setup(
        ctx: _SlerpOpContext, inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, float], output: torch.Tensor
    ) -> None:
        """Autograd setup of :func:`_op_slerp_fwd`: save the inputs and ``eps`` on ``ctx`` (backward recomputes).

        Args:
            ctx: Autograd context.
            inputs: ``(a2, b2, lr, eps)`` of the forward call.
            output: The ``[rows, D]`` output (not saved).

        Returns:
            None. The tensors are saved on ``ctx`` (no copies).
        """
        a2, b2, lr, eps = inputs
        ctx.save_for_backward(a2, b2, lr)
        ctx.eps = eps

    def _slerp_backward(ctx: _SlerpOpContext, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Autograd backward of :func:`_op_slerp_fwd`.

        Args:
            ctx: Context holding ``a2`` / ``b2`` ``[rows, D]``, the fp32 ``lr`` ``[D]`` and ``eps``.
            dy: Gradient of the output, ``[rows, D]``; made contiguous and cast to ``a2``'s dtype.

        Returns:
            ``(da, db, dlr, None)``: ``da`` / ``db`` ``[rows, D]``; ``dlr`` fp32 ``[D]`` or ``None`` when ``lr`` needs
            no gradient (autograd carries it on to ``alpha``); no gradient for ``eps``.
        """
        a2, b2, lr = ctx.saved_tensors
        need_lr = ctx.needs_input_grad[2]
        da, db, dlr = _op_slerp_bwd(dy.contiguous().to(a2.dtype), a2, b2, lr, ctx.eps, need_lr)
        return da, db, (dlr if need_lr else None), None

    _op_slerp_fwd.register_autograd(_slerp_backward, setup_context=_slerp_setup)

    # gated l2norm ------------------------------------------------------------------------------------------------
    @torch.library.custom_op(f"{_LIB}::gated_l2norm_fwd", mutates_args=())
    def _op_gated_fwd(
        x2: torch.Tensor, g2: torch.Tensor, s1: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Custom-op forward of :func:`gated_l2norm`.

        Args:
            x2: Contiguous attention output ``[rows, D]``.
            g2: Gate logits ``[rows, D]`` with unit last stride.
            s1: Contiguous gate scale ``[D]`` in ``g2``'s dtype.
            eps: Added to the sum of squares.

        Returns:
            ``(y, rnorm)``: new ``[rows, D]`` output in ``x2``'s dtype and the fp32 ``[rows]`` reciprocal norms.
        """
        n, d = x2.shape
        y = torch.empty_like(x2)
        rnorm = torch.empty(n, dtype=torch.float32, device=x2.device)
        if n:
            _gated_l2norm_fwd[(n,)](x2, g2, s1, y, rnorm, x2.stride(0), g2.stride(0), d, eps, BLOCK_D=_block(d))
        return y, rnorm

    @_op_gated_fwd.register_fake
    def _(x2: torch.Tensor, g2: torch.Tensor, s1: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Fake (meta) implementation for tracing.

        Args:
            x2: Fake ``[rows, D]`` attention output.
            g2: Fake ``[rows, D]`` gate logits.
            s1: Fake ``[D]`` scale.
            eps: Unused.

        Returns:
            Empty ``([rows, D] like x2, fp32 [rows])``, the real op's output metadata.
        """
        return torch.empty_like(x2), x2.new_empty(x2.shape[0], dtype=torch.float32)

    @torch.library.custom_op(f"{_LIB}::gated_l2norm_bwd", mutates_args=())
    def _op_gated_bwd(
        dy2: torch.Tensor, x2: torch.Tensor, g2: torch.Tensor, s1: torch.Tensor, rnorm: torch.Tensor, need_scale: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Custom-op backward of :func:`gated_l2norm`.

        Args:
            dy2: Contiguous incoming gradient ``[rows, D]`` in ``x2``'s dtype.
            x2: Forward attention output ``[rows, D]``.
            g2: Forward gate logits ``[rows, D]`` (unit last stride).
            s1: Gate scale ``[D]`` in ``g2``'s dtype.
            rnorm: fp32 ``[rows]`` reciprocal norms from the forward.
            need_scale: Whether to compute the scale gradient.

        Returns:
            ``(dx, dg, ds)``: ``dx`` ``[rows, D]`` in ``x2``'s dtype; ``dg`` contiguous ``[rows, D]`` in ``g2``'s dtype;
            ``ds`` ``[D]`` in ``g2``'s dtype (the gate-dtype per-element products summed over the rows), or zeros
            when ``need_scale`` is false.
        """
        n, d = x2.shape
        dx = torch.empty_like(x2)
        dg = torch.empty(g2.shape, dtype=g2.dtype, device=x2.device)
        ps = torch.empty(g2.shape, dtype=g2.dtype, device=x2.device) if need_scale else dg
        if n:
            _gated_l2norm_bwd[(n,)](
                dy2,
                x2,
                g2,
                s1,
                rnorm,
                dx,
                dg,
                ps,
                x2.stride(0),
                g2.stride(0),
                d,
                BLOCK_D=_block(d),
                WRITE_PART=need_scale,
            )
        ds = ps.sum(0) if need_scale else torch.zeros_like(s1)
        return dx, dg, ds

    @_op_gated_bwd.register_fake
    def _(
        dy2: torch.Tensor, x2: torch.Tensor, g2: torch.Tensor, s1: torch.Tensor, rnorm: torch.Tensor, need_scale: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fake (meta) implementation for tracing.

        Args:
            dy2: Fake incoming gradient ``[rows, D]``.
            x2: Fake attention output ``[rows, D]``.
            g2: Fake gate logits ``[rows, D]``.
            s1: Fake ``[D]`` scale.
            rnorm: Fake ``[rows]`` reciprocal norms.
            need_scale: Unused.

        Returns:
            Empty ``(like x2, contiguous like g2, like s1)``.
        """
        return torch.empty_like(x2), torch.empty(g2.shape, dtype=g2.dtype, device=g2.device), torch.empty_like(s1)

    def _gated_setup(
        ctx: _FourTensorOpContext,
        inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, float],
        output: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """Autograd setup of :func:`_op_gated_fwd`: save ``x2``, ``g2``, ``s1`` and the reciprocal norms on ``ctx``.

        Args:
            ctx: Autograd context.
            inputs: ``(x2, g2, s1, eps)`` of the forward call.
            output: ``(y, rnorm)``: ``[rows, D]`` output and fp32 ``[rows]`` reciprocal norms.

        Returns:
            None. The tensors are saved on ``ctx`` (no copies).
        """
        x2, g2, s1, _ = inputs
        ctx.save_for_backward(x2, g2, s1, output[1])

    def _gated_backward(
        ctx: _FourTensorOpContext, dy: torch.Tensor, _drnorm: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, ...]:
        """Autograd backward of :func:`_op_gated_fwd`.

        Args:
            ctx: Context holding ``x2`` / ``g2`` ``[rows, D]``, ``s1`` ``[D]`` and the fp32 ``rnorm`` ``[rows]``.
            dy: Gradient of ``y``, ``[rows, D]``; made contiguous and cast to ``x2``'s dtype.
            _drnorm: Gradient of ``rnorm``; ignored.

        Returns:
            ``(dx, dg, ds, None)``: ``dx`` / ``dg`` ``[rows, D]``; ``ds`` ``[D]`` or ``None`` when ``s1`` needs no
            gradient; no gradient for ``eps``.
        """
        x2, g2, s1, rnorm = ctx.saved_tensors
        need_scale = ctx.needs_input_grad[2]
        dx, dg, ds = _op_gated_bwd(dy.contiguous().to(x2.dtype), x2, g2, s1, rnorm, need_scale)
        return dx, dg, (ds if need_scale else None), None

    _op_gated_fwd.register_autograd(_gated_backward, setup_context=_gated_setup)

    # scaled SwiGLU (separate gate / up rows) --------------------------------------------------------------------
    @torch.library.custom_op(f"{_LIB}::swiglu_fwd", mutates_args=())
    def _op_swiglu_fwd(g2: torch.Tensor, u2: torch.Tensor, sg32: torch.Tensor, su32: torch.Tensor) -> torch.Tensor:
        """Custom-op forward of :func:`scaled_swiglu` / :func:`scaled_swiglu_split`.

        Args:
            g2: Gate activations ``[rows, F]`` with unit last stride (any row stride, e.g. half of a fused output).
            u2: Up activations with the shape of ``g2`` (unit last stride).
            sg32: Contiguous fp32 gate scale ``[F]``.
            su32: Contiguous fp32 up scale ``[F]``.

        Returns:
            New contiguous ``[rows, F]`` in ``g2``'s dtype.
        """
        return _swiglu_forward(g2, u2, sg32, su32)

    @_op_swiglu_fwd.register_fake
    def _(g2: torch.Tensor, u2: torch.Tensor, sg32: torch.Tensor, su32: torch.Tensor) -> torch.Tensor:
        """Fake (meta) implementation for tracing.

        Args:
            g2: Fake ``[rows, F]`` gate activations.
            u2: Fake ``[rows, F]`` up activations.
            sg32: Fake ``[F]`` gate scale.
            su32: Fake ``[F]`` up scale.

        Returns:
            Empty contiguous ``[rows, F]`` in ``g2``'s dtype.
        """
        return torch.empty(g2.shape, dtype=g2.dtype, device=g2.device)

    @torch.library.custom_op(f"{_LIB}::swiglu_bwd", mutates_args=())
    def _op_swiglu_bwd(
        dy2: torch.Tensor,
        g2: torch.Tensor,
        u2: torch.Tensor,
        sg32: torch.Tensor,
        su32: torch.Tensor,
        need_sg: bool,
        need_su: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Custom-op backward of the scaled SwiGLU.

        Args:
            dy2: Incoming gradient ``[rows, F]`` in the activation dtype.
            g2: Forward gate activations ``[rows, F]`` (unit last stride).
            u2: Forward up activations ``[rows, F]`` (unit last stride).
            sg32: fp32 gate scale ``[F]``.
            su32: fp32 up scale ``[F]``.
            need_sg: Whether to compute the gate-scale gradient.
            need_su: Whether to compute the up-scale gradient.

        Returns:
            ``(dg, du, dsg, dsu)``: new contiguous ``[rows, F]`` gate / up gradients in ``g2``'s / ``u2``'s dtype, and
            fp32 ``[F]`` scale gradients (zeros where not needed: a custom op cannot return ``None``).
        """
        dg = torch.empty(g2.shape, dtype=g2.dtype, device=g2.device)
        du = torch.empty(u2.shape, dtype=u2.dtype, device=u2.device)
        dsg, dsu = _swiglu_backward(dy2, g2, u2, sg32, su32, dg, du, (need_sg, need_su))
        return dg, du, (dsg if need_sg else torch.zeros_like(sg32)), (dsu if need_su else torch.zeros_like(su32))

    @_op_swiglu_bwd.register_fake
    def _(
        dy2: torch.Tensor,
        g2: torch.Tensor,
        u2: torch.Tensor,
        sg32: torch.Tensor,
        su32: torch.Tensor,
        need_sg: bool,
        need_su: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fake (meta) implementation for tracing.

        Args:
            dy2: Fake incoming gradient ``[rows, F]``.
            g2: Fake gate activations ``[rows, F]``.
            u2: Fake up activations ``[rows, F]``.
            sg32: Fake ``[F]`` gate scale.
            su32: Fake ``[F]`` up scale.
            need_sg: Unused.
            need_su: Unused.

        Returns:
            Empty ``(contiguous like g2, contiguous like u2, like sg32, like su32)``.
        """
        return (
            torch.empty(g2.shape, dtype=g2.dtype, device=g2.device),
            torch.empty(u2.shape, dtype=u2.dtype, device=u2.device),
            torch.empty_like(sg32),
            torch.empty_like(su32),
        )

    def _swiglu_setup(
        ctx: _FourTensorOpContext,
        inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        output: torch.Tensor,
    ) -> None:
        """Autograd setup of :func:`_op_swiglu_fwd`: save all four inputs on ``ctx`` (backward recomputes).

        Args:
            ctx: Autograd context.
            inputs: ``(g2, u2, sg32, su32)`` of the forward call.
            output: The ``[rows, F]`` output (not saved).

        Returns:
            None. The tensors are saved on ``ctx`` (no copies).
        """
        ctx.save_for_backward(*inputs)

    def _swiglu_backward_op(ctx: _FourTensorOpContext, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Autograd backward of :func:`_op_swiglu_fwd`.

        Args:
            ctx: Context holding ``g2`` / ``u2`` ``[rows, F]`` and the fp32 scales ``[F]``.
            dy: Gradient of the output, ``[rows, F]``; made contiguous.

        Returns:
            ``(dg, du, dsg, dsu)``: ``[rows, F]`` gate / up gradients and fp32 ``[F]`` scale gradients, ``None`` for a
            scale that needs no gradient.
        """
        g2, u2, sg32, su32 = ctx.saved_tensors
        need_sg, need_su = ctx.needs_input_grad[2], ctx.needs_input_grad[3]
        dg, du, dsg, dsu = _op_swiglu_bwd(dy.contiguous(), g2, u2, sg32, su32, need_sg, need_su)
        return dg, du, (dsg if need_sg else None), (dsu if need_su else None)

    _op_swiglu_fwd.register_autograd(_swiglu_backward_op, setup_context=_swiglu_setup)


def _compiled_l2norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """:func:`l2norm` under ``torch.compile`` (custom op on a ``[rows, D]`` view).

    Args:
        x: Tensor ``[..., D]``.
        eps: Added to the sum of squares.

    Returns:
        Tensor with the shape and dtype of ``x``.
    """
    x2 = x.contiguous().view(-1, x.shape[-1])
    return _op_l2norm_fwd(x2, eps)[0].view(x.shape)


def _compiled_scaled_l2norm(x: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    """:func:`scaled_l2norm` under ``torch.compile``.

    Args:
        x: Tensor ``[..., heads, head_dim]`` (``heads`` local under tensor parallelism).
        scale: Plain local tensor ``[heads, head_dim]``, viewed as ``[heads, head_dim]`` rows of length ``D``.
        eps: Added to the sum of squares.

    Returns:
        Tensor with the shape and dtype of ``x``.
    """
    d = x.shape[-1]
    y = _op_scaled_l2norm_fwd(x.contiguous().view(-1, d), scale.contiguous().view(-1, d), eps)[0]
    return y.view(x.shape)


def _compiled_slerp_l2norm(
    a: torch.Tensor, b: torch.Tensor, alpha: torch.Tensor, alpha_scale: float, eps: float
) -> torch.Tensor:
    """:func:`slerp_l2norm` under ``torch.compile``.

    Args:
        a: Residual stream ``[..., D]``.
        b: Block output with the shape of ``a`` (cast to ``a``'s dtype).
        alpha: Per-channel step ``[D]``; its gradient flows through the fp32 ``|alpha * alpha_scale|``.
        alpha_scale: Fixed factor of ``alpha``.
        eps: Added to the sums of squares.

    Returns:
        Tensor with the shape and dtype of ``a``.
    """
    d = a.shape[-1]
    lr = (alpha.float() * alpha_scale).abs().contiguous()
    y = _op_slerp_fwd(a.contiguous().view(-1, d), b.contiguous().view(-1, d).to(a.dtype), lr, eps)
    return y.view(a.shape)


def _compiled_gated_l2norm(x: torch.Tensor, gate: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    """:func:`gated_l2norm` under ``torch.compile``.

    Args:
        x: Attention output ``[..., D]``.
        gate: Gate logits with the shape of ``x`` (copied to a contiguous ``[rows, D]``).
        scale: Gate scale ``[D]``, cast to ``gate``'s dtype.
        eps: Added to the sum of squares.

    Returns:
        Tensor with the shape and dtype of ``x``.
    """
    d = x.shape[-1]
    s1 = scale.reshape(-1).to(gate.dtype).contiguous()
    y = _op_gated_fwd(x.contiguous().view(-1, d), gate.reshape(-1, d).contiguous(), s1, eps)[0]
    return y.view(x.shape)


def _compiled_scaled_swiglu_split(
    gate: torch.Tensor, up: torch.Tensor, scale_gate: torch.Tensor, scale_up: torch.Tensor
) -> torch.Tensor:
    """:func:`scaled_swiglu_split` under ``torch.compile``.

    Args:
        gate: Gate projection ``[..., F]``.
        up: Up projection with the shape of ``gate``.
        scale_gate: Gate scale ``[F]`` (used in fp32).
        scale_up: Up scale ``[F]`` (used in fp32).

    Returns:
        Tensor with the shape and dtype of ``gate``.
    """
    f = gate.shape[-1]
    out = _op_swiglu_fwd(_rows(gate, f), _rows(up, f), scale_gate.float().contiguous(), scale_up.float().contiguous())
    return out.reshape(gate.shape)


def _compiled_scaled_swiglu(gu: torch.Tensor, scale_gate: torch.Tensor, scale_up: torch.Tensor) -> torch.Tensor:
    """:func:`scaled_swiglu` under ``torch.compile``.

    Args:
        gu: Fused projection ``[..., 2F]`` (gate first, then up); the halves are passed as strided ``[rows, F]`` views.
        scale_gate: Gate scale ``[F]`` (used in fp32).
        scale_up: Up scale ``[F]`` (used in fp32).

    Returns:
        Tensor ``[..., F]`` in ``gu``'s dtype.
    """
    f = gu.shape[-1] // 2
    gu2 = gu.reshape(-1, 2 * f)
    out = _op_swiglu_fwd(gu2[:, :f], gu2[:, f:], scale_gate.float().contiguous(), scale_up.float().contiguous())
    return out.reshape(*gu.shape[:-1], f)
