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

Each kernel handles one row of the last dimension per Triton program, accumulates in fp32 and writes
the input dtype, which reproduces the reference Triton nGPT kernels' forward numerics.
CPU tensors (and environments without Triton) use the equivalent PyTorch expressions.

Tensor contracts: the public functions and autograd functions document their shapes. The ``@triton.jit`` kernels
and the ``torch.library`` custom ops operate on row-major ``[rows, D]`` views of those tensors (all leading
dimensions flattened into rows, unit stride along ``D``), one program per row (SwiGLU: per element block); per-channel
scales are ``[D]`` (``scaled_l2norm``: ``[num_scale_rows, D]``, indexed by ``row % num_scale_rows``). They take
plain local tensors: DTensor shards are unwrapped by the callers.
"""

from __future__ import annotations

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


def slerp_l2norm(a: torch.Tensor, b: torch.Tensor, alpha: torch.Tensor, alpha_scale: float, eps: float = EPS):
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
    return HAVE_TRITON and x.is_cuda


if HAVE_TRITON:

    @triton.jit
    def _swiglu_fwd(G, U, stride_g, stride_u, SG, SU, OUT, N, F: tl.constexpr, BLOCK: tl.constexpr):
        # G / U: gate and up activations [rows, F] with row strides (two halves of one fused GEMM output, or two
        # separate projections).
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
        row = tl.program_id(0).to(tl.int64)  # int64: row * stride exceeds 2^31 at >130k tokens
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        rnorm = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) + eps)
        tl.store(Y + row * stride + cols, (x * rnorm).to(Y.dtype.element_ty), mask=mask)
        tl.store(RNORM + row, rnorm)

    @triton.jit
    def _l2norm_bwd(DY, Y, RNORM, DX, stride, D: tl.constexpr, BLOCK_D: tl.constexpr):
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
        DY, A, B, LR, DA, DB, DLR_PART, stride, D: tl.constexpr, eps, BLOCK_D: tl.constexpr, WRITE_PART: tl.constexpr
    ):
        # Recompute the forward in fp32, then back-propagate through the three normalizations.
        row = tl.program_id(0).to(tl.int64)  # int64: row * stride exceeds 2^31 at >130k tokens
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        a = tl.load(A + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(B + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        lr = tl.load(LR + cols, mask=mask, other=0.0)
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
            tl.store(DLR_PART + row * D + cols, ds * (yb - ya), mask=mask)


class _L2Norm(torch.autograd.Function):
    """Triton autograd function behind :func:`l2norm`."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float) -> torch.Tensor:
        """Normalize the last dimension of ``x`` (shape ``[..., D]``, any leading dimensions).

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
    def backward(ctx, dy):
        y, rnorm = ctx.saved_tensors
        dy2 = dy.contiguous().view(y.shape).to(y.dtype)
        dx = torch.empty_like(y)
        _l2norm_bwd[(y.shape[0],)](dy2, y, rnorm, dx, y.stride(0), y.shape[1], BLOCK_D=ctx.block)
        return dx.view(dy.shape), None


class _ScaledL2Norm(torch.autograd.Function):
    """Triton autograd function behind :func:`scaled_l2norm`."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
        """``scale^2 * l2norm(x)`` over the last dimension.

        Args:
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
    def backward(ctx, dy):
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


class _SlerpL2Norm(torch.autograd.Function):
    """Triton autograd function behind :func:`slerp_l2norm`."""

    @staticmethod
    def forward(
        ctx, a: torch.Tensor, b: torch.Tensor, alpha: torch.Tensor, alpha_scale: float, eps: float
    ) -> torch.Tensor:
        """nGPT residual update ``norm(norm(a) + |alpha * alpha_scale| * (norm(b) - norm(a)))``.

        Args:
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
        ctx.alpha_scale, ctx.eps, ctx.block, ctx.b_dtype = alpha_scale, eps, block, b.dtype
        return y.view(a.shape)

    @staticmethod
    def backward(ctx, dy):
        a2, b2, alpha, lr = ctx.saved_tensors
        d = a2.shape[1]
        dy2 = dy.contiguous().view(-1, d).to(a2.dtype)
        da, db = torch.empty_like(a2), torch.empty_like(b2)
        need_alpha = ctx.needs_input_grad[2]
        dlr_part = torch.empty(a2.shape, dtype=torch.float32, device=a2.device) if need_alpha else da
        _slerp_bwd[(a2.shape[0],)](
            dy2, a2, b2, lr, da, db, dlr_part, a2.stride(0), d, ctx.eps, BLOCK_D=ctx.block, WRITE_PART=need_alpha
        )
        dalpha = None
        if need_alpha:
            # lr = |alpha * c|  =>  d alpha = d lr * sign(alpha * c) * c
            scaled = alpha.float() * ctx.alpha_scale
            dalpha = (dlr_part.sum(0) * torch.sign(scaled) * ctx.alpha_scale).to(alpha.dtype)
        return da.view(dy.shape), db.view(dy.shape).to(ctx.b_dtype), dalpha, None, None


class _GatedL2Norm(torch.autograd.Function):
    """Triton autograd function behind :func:`gated_l2norm`."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
        """``l2norm(x * sigmoid(gate * scale))`` over the last dimension.

        Args:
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
    def backward(ctx, dy):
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


class _ScaledSwiGLU(torch.autograd.Function):
    """Fused ``[gate; up]`` input ``[..., 2F]``; the gradient is one ``[..., 2F]`` tensor."""

    BLOCK = 1024

    @staticmethod
    def forward(ctx, gu: torch.Tensor, sg: torch.Tensor, su: torch.Tensor) -> torch.Tensor:
        """``silu(gate * sg) * (up * su)`` of the fused projection output.

        Args:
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
    def backward(ctx, dy):
        gu2, sg32, su32 = ctx.saved_tensors
        f = gu2.shape[-1] // 2
        dgu = torch.empty_like(gu2)
        g2, u2 = gu2[:, :f], gu2[:, f:]
        dsg, dsu = _swiglu_backward(dy, g2, u2, sg32, su32, dgu[:, :f], dgu[:, f:], ctx.needs_input_grad[1:3])
        return dgu.reshape(ctx.shape), dsg, dsu


class _ScaledSwiGLUSplit(torch.autograd.Function):
    """Separate gate / up inputs ``[..., F]`` (e.g. from two FP8 TE linears); separate contiguous gradients."""

    @staticmethod
    def forward(ctx, g: torch.Tensor, u: torch.Tensor, sg: torch.Tensor, su: torch.Tensor) -> torch.Tensor:
        """``silu(g * sg) * (u * su)``.

        Args:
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
    def backward(ctx, dy):
        g2, u2, sg32, su32 = ctx.saved_tensors
        dg = torch.empty(g2.shape, dtype=g2.dtype, device=g2.device)
        du = torch.empty(u2.shape, dtype=u2.dtype, device=u2.device)
        dsg, dsu = _swiglu_backward(dy, g2, u2, sg32, su32, dg, du, ctx.needs_input_grad[2:4])
        return dg.reshape(ctx.shape), du.reshape(ctx.shape), dsg, dsu


def _rows(x: torch.Tensor, f: int) -> torch.Tensor:
    """View ``x`` (shape ``[..., f]``) as ``[rows, f]`` with a unit last stride (copying only if needed)."""
    x2 = x.reshape(-1, f)
    return x2 if x2.stride(-1) == 1 else x2.contiguous()


def _swiglu_forward(g2: torch.Tensor, u2: torch.Tensor, sg32: torch.Tensor, su32: torch.Tensor) -> torch.Tensor:
    """Launch the SwiGLU kernel on row-major ``[rows, F]`` gate/up views with fp32 ``[F]`` scales; returns
    ``[rows, F]`` in ``g2``'s dtype."""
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
    """Write the ``[rows, F]`` gate/up gradients into ``dg``/``du`` in place (``dy`` reshapes to ``[rows, F]``).

    Returns:
        ``(dsg, dsu)``: the fp32 ``[F]`` scale gradients cast to the scales' dtype, or ``None`` where ``needs`` is
        false.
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

if HAVE_TRITON:
    _LIB = "dory_ngpt"

    def _block(d: int) -> int:
        return triton.next_power_of_2(d)

    # l2norm ------------------------------------------------------------------------------------------------------
    @torch.library.custom_op(f"{_LIB}::l2norm_fwd", mutates_args=())
    def _op_l2norm_fwd(x2: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        n, d = x2.shape
        y = torch.empty_like(x2)
        rnorm = torch.empty(n, dtype=torch.float32, device=x2.device)
        if n:
            _l2norm_fwd[(n,)](x2, y, rnorm, x2.stride(0), d, eps, BLOCK_D=_block(d))
        return y, rnorm

    @_op_l2norm_fwd.register_fake
    def _(x2, eps):
        return torch.empty_like(x2), x2.new_empty(x2.shape[0], dtype=torch.float32)

    @torch.library.custom_op(f"{_LIB}::l2norm_bwd", mutates_args=())
    def _op_l2norm_bwd(dy2: torch.Tensor, y: torch.Tensor, rnorm: torch.Tensor) -> torch.Tensor:
        dx = torch.empty_like(y)
        if y.shape[0]:
            _l2norm_bwd[(y.shape[0],)](dy2, y, rnorm, dx, y.stride(0), y.shape[1], BLOCK_D=_block(y.shape[1]))
        return dx

    @_op_l2norm_bwd.register_fake
    def _(dy2, y, rnorm):
        return torch.empty_like(y)

    def _l2norm_setup(ctx, inputs, output):
        ctx.save_for_backward(output[0], output[1])

    def _l2norm_backward(ctx, dy, _drnorm):
        y, rnorm = ctx.saved_tensors
        return _op_l2norm_bwd(dy.contiguous().to(y.dtype), y, rnorm), None

    _op_l2norm_fwd.register_autograd(_l2norm_backward, setup_context=_l2norm_setup)

    # scaled l2norm -----------------------------------------------------------------------------------------------
    @torch.library.custom_op(f"{_LIB}::scaled_l2norm_fwd", mutates_args=())
    def _op_scaled_l2norm_fwd(x2: torch.Tensor, s2: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        n, d = x2.shape
        y = torch.empty_like(x2)
        rnorm = torch.empty(n, dtype=torch.float32, device=x2.device)
        if n:
            _scaled_l2norm_fwd[(n,)](x2, s2, y, rnorm, x2.stride(0), s2.shape[0], d, eps, BLOCK_D=_block(d))
        return y, rnorm

    @_op_scaled_l2norm_fwd.register_fake
    def _(x2, s2, eps):
        return torch.empty_like(x2), x2.new_empty(x2.shape[0], dtype=torch.float32)

    @torch.library.custom_op(f"{_LIB}::scaled_l2norm_bwd", mutates_args=())
    def _op_scaled_l2norm_bwd(
        dy2: torch.Tensor, x2: torch.Tensor, s2: torch.Tensor, rnorm: torch.Tensor, need_scale: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
    def _(dy2, x2, s2, rnorm, need_scale):
        return torch.empty_like(x2), torch.empty_like(s2)

    def _scaled_l2norm_setup(ctx, inputs, output):
        x2, s2, _ = inputs
        ctx.save_for_backward(x2, s2, output[1])

    def _scaled_l2norm_backward(ctx, dy, _drnorm):
        x2, s2, rnorm = ctx.saved_tensors
        need_scale = ctx.needs_input_grad[1]
        dx, dscale = _op_scaled_l2norm_bwd(dy.contiguous().to(x2.dtype), x2, s2, rnorm, need_scale)
        return dx, (dscale if need_scale else None), None

    _op_scaled_l2norm_fwd.register_autograd(_scaled_l2norm_backward, setup_context=_scaled_l2norm_setup)

    # slerp -------------------------------------------------------------------------------------------------------
    @torch.library.custom_op(f"{_LIB}::slerp_fwd", mutates_args=())
    def _op_slerp_fwd(a2: torch.Tensor, b2: torch.Tensor, lr: torch.Tensor, eps: float) -> torch.Tensor:
        y = torch.empty_like(a2)
        if a2.shape[0]:
            _slerp_fwd[(a2.shape[0],)](a2, b2, lr, y, a2.stride(0), a2.shape[1], eps, BLOCK_D=_block(a2.shape[1]))
        return y

    @_op_slerp_fwd.register_fake
    def _(a2, b2, lr, eps):
        return torch.empty_like(a2)

    @torch.library.custom_op(f"{_LIB}::slerp_bwd", mutates_args=())
    def _op_slerp_bwd(
        dy2: torch.Tensor, a2: torch.Tensor, b2: torch.Tensor, lr: torch.Tensor, eps: float, need_lr: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d = a2.shape[1]
        da, db = torch.empty_like(a2), torch.empty_like(b2)
        part = torch.empty(a2.shape, dtype=torch.float32, device=a2.device) if need_lr else da
        if a2.shape[0]:
            _slerp_bwd[(a2.shape[0],)](
                dy2, a2, b2, lr, da, db, part, a2.stride(0), d, eps, BLOCK_D=_block(d), WRITE_PART=need_lr
            )
        dlr = part.sum(0) if need_lr else torch.zeros_like(lr)
        return da, db, dlr

    @_op_slerp_bwd.register_fake
    def _(dy2, a2, b2, lr, eps, need_lr):
        return torch.empty_like(a2), torch.empty_like(b2), torch.empty_like(lr)

    def _slerp_setup(ctx, inputs, output):
        a2, b2, lr, eps = inputs
        ctx.save_for_backward(a2, b2, lr)
        ctx.eps = eps

    def _slerp_backward(ctx, dy):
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
        n, d = x2.shape
        y = torch.empty_like(x2)
        rnorm = torch.empty(n, dtype=torch.float32, device=x2.device)
        if n:
            _gated_l2norm_fwd[(n,)](x2, g2, s1, y, rnorm, x2.stride(0), g2.stride(0), d, eps, BLOCK_D=_block(d))
        return y, rnorm

    @_op_gated_fwd.register_fake
    def _(x2, g2, s1, eps):
        return torch.empty_like(x2), x2.new_empty(x2.shape[0], dtype=torch.float32)

    @torch.library.custom_op(f"{_LIB}::gated_l2norm_bwd", mutates_args=())
    def _op_gated_bwd(
        dy2: torch.Tensor, x2: torch.Tensor, g2: torch.Tensor, s1: torch.Tensor, rnorm: torch.Tensor, need_scale: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    def _(dy2, x2, g2, s1, rnorm, need_scale):
        return torch.empty_like(x2), torch.empty(g2.shape, dtype=g2.dtype, device=g2.device), torch.empty_like(s1)

    def _gated_setup(ctx, inputs, output):
        x2, g2, s1, _ = inputs
        ctx.save_for_backward(x2, g2, s1, output[1])

    def _gated_backward(ctx, dy, _drnorm):
        x2, g2, s1, rnorm = ctx.saved_tensors
        need_scale = ctx.needs_input_grad[2]
        dx, dg, ds = _op_gated_bwd(dy.contiguous().to(x2.dtype), x2, g2, s1, rnorm, need_scale)
        return dx, dg, (ds if need_scale else None), None

    _op_gated_fwd.register_autograd(_gated_backward, setup_context=_gated_setup)

    # scaled SwiGLU (separate gate / up rows) --------------------------------------------------------------------
    @torch.library.custom_op(f"{_LIB}::swiglu_fwd", mutates_args=())
    def _op_swiglu_fwd(g2: torch.Tensor, u2: torch.Tensor, sg32: torch.Tensor, su32: torch.Tensor) -> torch.Tensor:
        return _swiglu_forward(g2, u2, sg32, su32)

    @_op_swiglu_fwd.register_fake
    def _(g2, u2, sg32, su32):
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
        dg = torch.empty(g2.shape, dtype=g2.dtype, device=g2.device)
        du = torch.empty(u2.shape, dtype=u2.dtype, device=u2.device)
        dsg, dsu = _swiglu_backward(dy2, g2, u2, sg32, su32, dg, du, (need_sg, need_su))
        return dg, du, (dsg if need_sg else torch.zeros_like(sg32)), (dsu if need_su else torch.zeros_like(su32))

    @_op_swiglu_bwd.register_fake
    def _(dy2, g2, u2, sg32, su32, need_sg, need_su):
        return (
            torch.empty(g2.shape, dtype=g2.dtype, device=g2.device),
            torch.empty(u2.shape, dtype=u2.dtype, device=u2.device),
            torch.empty_like(sg32),
            torch.empty_like(su32),
        )

    def _swiglu_setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    def _swiglu_backward_op(ctx, dy):
        g2, u2, sg32, su32 = ctx.saved_tensors
        need_sg, need_su = ctx.needs_input_grad[2], ctx.needs_input_grad[3]
        dg, du, dsg, dsu = _op_swiglu_bwd(dy.contiguous(), g2, u2, sg32, su32, need_sg, need_su)
        return dg, du, (dsg if need_sg else None), (dsu if need_su else None)

    _op_swiglu_fwd.register_autograd(_swiglu_backward_op, setup_context=_swiglu_setup)


def _compiled_l2norm(x, eps):
    x2 = x.contiguous().view(-1, x.shape[-1])
    return _op_l2norm_fwd(x2, eps)[0].view(x.shape)


def _compiled_scaled_l2norm(x, scale, eps):
    d = x.shape[-1]
    y = _op_scaled_l2norm_fwd(x.contiguous().view(-1, d), scale.contiguous().view(-1, d), eps)[0]
    return y.view(x.shape)


def _compiled_slerp_l2norm(a, b, alpha, alpha_scale, eps):
    d = a.shape[-1]
    lr = (alpha.float() * alpha_scale).abs().contiguous()
    y = _op_slerp_fwd(a.contiguous().view(-1, d), b.contiguous().view(-1, d).to(a.dtype), lr, eps)
    return y.view(a.shape)


def _compiled_gated_l2norm(x, gate, scale, eps):
    d = x.shape[-1]
    s1 = scale.reshape(-1).to(gate.dtype).contiguous()
    y = _op_gated_fwd(x.contiguous().view(-1, d), gate.reshape(-1, d).contiguous(), s1, eps)[0]
    return y.view(x.shape)


def _compiled_scaled_swiglu_split(gate, up, scale_gate, scale_up):
    f = gate.shape[-1]
    out = _op_swiglu_fwd(_rows(gate, f), _rows(up, f), scale_gate.float().contiguous(), scale_up.float().contiguous())
    return out.reshape(gate.shape)


def _compiled_scaled_swiglu(gu, scale_gate, scale_up):
    f = gu.shape[-1] // 2
    gu2 = gu.reshape(-1, 2 * f)
    out = _op_swiglu_fwd(gu2[:, :f], gu2[:, f:], scale_gate.float().contiguous(), scale_up.float().contiguous())
    return out.reshape(*gu.shape[:-1], f)
