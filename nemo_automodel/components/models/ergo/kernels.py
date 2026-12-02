# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kernels for Ergo's elementwise chains: ReLU squared, RMSNorm and the residual blend.

An Ergo block spends more time in these chains than in its matrix products when they run as separate
PyTorch operators: every cast, multiply and reduction is one pass over a [tokens, hidden] tensor (hidden
is 8192, and the routed experts' outputs hold eight rows per token), and autograd keeps FP32 copies of
the intermediates for the backward.

A chain that a library kernel computes uses it: Transformer Engine's squared ReLU, and QuACK's RMSNorm for
the per-head Q/K normalization. Three chains have no library kernel and get Triton kernels here: the
per-expert output RMSNorm, where every row takes the scale of its expert and the row groups stay on the
device, the shared expert's RMSNorm plus the routed output, and the branch RMSNorm plus the residual blend.
Each Triton kernel reads its inputs once or twice and writes one output; each backward is the analytic
gradient of the whole chain and saves the chain's inputs and one FP32 inverse RMS per row.

The arithmetic is that of the eager modules in ``layers.py``, including every rounding to the compute
dtype between two steps (noted per function). Sums over a row or a column are accumulated in a different
order than PyTorch's reductions, so results agree with the eager chain to FP32 rounding of those sums,
not bit for bit.
"""

from __future__ import annotations

from functools import lru_cache
from types import ModuleType
from typing import Protocol

import torch

from nemo_automodel.shared.import_utils import safe_import, safe_import_from

_HAVE_TRITON, triton = safe_import("triton")
_HAVE_TRITON_LANGUAGE, tl = safe_import("triton.language")
HAVE_TRITON: bool = bool(_HAVE_TRITON and _HAVE_TRITON_LANGUAGE)


class _QuackRMSNorm(Protocol):
    """The part of ``quack.rmsnorm.rmsnorm`` used here."""

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, *, out_dtype: torch.dtype, eps: float
    ) -> torch.Tensor: ...


@lru_cache(maxsize=1)
def _transformer_engine() -> ModuleType | None:
    """Return Transformer Engine's kernel module, or None when it is not installed."""
    available, module = safe_import("transformer_engine_torch")
    return module if available else None


@lru_cache(maxsize=1)
def _quack_rms_norm() -> _QuackRMSNorm | None:
    """Return QuACK's RMSNorm function, or None when quack-kernels is not installed."""
    available, function = safe_import_from("quack.rmsnorm", "rmsnorm")
    return function if available else None


def has_squared_relu() -> bool:
    """Whether Transformer Engine's squared ReLU kernels are importable."""
    return _transformer_engine() is not None


def has_library_rms_norm() -> bool:
    """Whether QuACK's RMSNorm kernels are importable."""
    return _quack_rms_norm() is not None


class _SquaredReLU(torch.autograd.Function):
    """ReLU squared through Transformer Engine's ``srelu`` and ``dsrelu`` kernels."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: torch.Tensor) -> torch.Tensor:
        """Return ``relu(x) ** 2`` in the dtype of ``x`` and save ``x`` for the backward."""
        ctx.save_for_backward(x)
        return _transformer_engine().srelu(x, None)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor) -> torch.Tensor:
        """Return the gradient of ``x``: ``2 * relu(x) * grad_output``."""
        (x,) = ctx.saved_tensors
        return _transformer_engine().dsrelu(grad_output.contiguous(), x, None)


def squared_relu(x: torch.Tensor) -> torch.Tensor:
    """Apply ``relu(x) ** 2`` with Transformer Engine's kernels; callers check ``has_squared_relu`` first.

    Squares in FP32 and rounds once to the dtype of ``x``, as the eager ``relu(x.float()).square().to(x.dtype)``.

    Args:
        x: CUDA tensor of any shape in FP32, FP16 or BF16.

    Returns:
        Contiguous tensor with the shape and dtype of ``x``.
    """
    return _SquaredReLU.apply(x.contiguous())


def library_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, *, out_dtype: torch.dtype) -> torch.Tensor:
    """Apply a weighted RMSNorm with QuACK's kernels; callers check ``has_library_rms_norm`` first.

    Computes ``x * rsqrt(mean(x ** 2) + eps) * weight`` in FP32 and rounds once to ``out_dtype``.

    Args:
        x: CUDA tensor of shape [..., width] in FP32 or the compute dtype; a strided view is read in place.
        weight: FP32 scale of shape [width].
        eps: Value added to the mean square.
        out_dtype: Dtype of the result.

    Returns:
        Tensor with the shape of ``x`` in ``out_dtype``.
    """
    return _quack_rms_norm()(x, weight, out_dtype=out_dtype, eps=eps)


# Elements one program holds per loop iteration: 8 per thread at eight warps.
_TILE_ELEMENTS = 2048
_MAX_BLOCK_COLUMNS = 512
_NUM_WARPS = 8
# Rows one program of a column reduction sums before PyTorch adds the per-chunk partial sums.
_REDUCE_CHUNK_ROWS = 512
_REDUCE_BLOCK_ROWS = 16
_REDUCE_BLOCK_COLUMNS = 128


if HAVE_TRITON:

    @triton.jit
    def _rms_norm_fwd_kernel(
        x_ptr,
        weight_ptr,
        group_ptr,
        addend_ptr,
        out_ptr,
        rstd_ptr,
        rows,
        width,
        inner,
        stride_outer,
        stride_inner,
        stride_weight,
        eps,
        HAS_GROUP: tl.constexpr,
        HAS_ADDEND: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """Normalize ``BLOCK_R`` rows, scale them, and optionally add a second tensor.

        Row ``r`` of the input starts at element ``(r // inner) * stride_outer + (r % inner) * stride_inner``.

        Args:
            x_ptr: Input rows of ``width`` elements with unit column stride.
            weight_ptr: FP32 scale of shape [width], or [groups, width] with row stride ``stride_weight``.
            group_ptr: Int32 scale row of every input row, shape [rows]; read only when ``HAS_GROUP``.
            addend_ptr: Contiguous tensor of shape [rows, width] in the input dtype; read only when
                ``HAS_ADDEND``.
            out_ptr: Contiguous output of shape [rows, width].
            rstd_ptr: FP32 inverse RMS of every row, shape [rows], written here.
            rows: Number of rows.
            width: Number of columns.
            inner: Rows per outer index of the input layout.
            stride_outer: Input stride between outer indices, in elements.
            stride_inner: Input stride between rows of one outer index, in elements.
            stride_weight: Row stride of a grouped scale, in elements.
            eps: Value added to the mean square.
            HAS_GROUP: The scale has one row per group.
            HAS_ADDEND: Round the scaled values to the input dtype and add the second tensor in FP32.
            BLOCK_R: Rows per program.
            BLOCK_C: Columns per loop iteration.
        """
        row = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
        row_ok = row < rows
        x_row = (row // inner) * stride_outer + (row % inner) * stride_inner
        acc = tl.zeros([BLOCK_R], dtype=tl.float32)
        for start in range(0, width, BLOCK_C):
            col = start + tl.arange(0, BLOCK_C)
            mask = row_ok[:, None] & (col < width)[None, :]
            x = tl.load(x_ptr + x_row[:, None] + col[None, :], mask=mask, other=0.0).to(tl.float32)
            acc += tl.sum(x * x, axis=1)
        rstd = tl.rsqrt(acc / width + eps)
        tl.store(rstd_ptr + row, rstd, mask=row_ok)
        if HAS_GROUP:
            weight_row = tl.load(group_ptr + row, mask=row_ok, other=0).to(tl.int64) * stride_weight
        for start in range(0, width, BLOCK_C):
            col = start + tl.arange(0, BLOCK_C)
            col_ok = col < width
            mask = row_ok[:, None] & col_ok[None, :]
            x = tl.load(x_ptr + x_row[:, None] + col[None, :], mask=mask, other=0.0).to(tl.float32)
            y = x * rstd[:, None]
            if HAS_GROUP:
                y = y * tl.load(weight_ptr + weight_row[:, None] + col[None, :], mask=mask, other=0.0)
            else:
                y = y * tl.load(weight_ptr + col, mask=col_ok, other=0.0)[None, :]
            if HAS_ADDEND:
                addend = tl.load(addend_ptr + row[:, None] * width + col[None, :], mask=mask, other=0.0)
                y = y.to(x_ptr.dtype.element_ty).to(tl.float32) + addend.to(tl.float32)
            tl.store(out_ptr + row[:, None] * width + col[None, :], y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rms_norm_bwd_kernel(
        x_ptr,
        weight_ptr,
        group_ptr,
        grad_ptr,
        rstd_ptr,
        grad_x_ptr,
        rows,
        width,
        inner,
        stride_outer,
        stride_inner,
        stride_weight,
        HAS_GROUP: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """Write the input gradient of ``_rms_norm_fwd_kernel``.

        The rounding of the forward's output passes the gradient unchanged, as a cast does in autograd.

        Args:
            x_ptr: Saved input, in the layout of the forward.
            weight_ptr: FP32 scale of shape [width] or [groups, width].
            group_ptr: Int32 scale row of every input row, shape [rows]; read only when ``HAS_GROUP``.
            grad_ptr: Contiguous upstream gradient of shape [rows, width].
            rstd_ptr: FP32 inverse RMS of every row, shape [rows], from the forward.
            grad_x_ptr: Contiguous input gradient of shape [rows, width], written here.
            rows: Number of rows.
            width: Number of columns.
            inner: Rows per outer index of the input layout.
            stride_outer: Input stride between outer indices, in elements.
            stride_inner: Input stride between rows of one outer index, in elements.
            stride_weight: Row stride of a grouped scale, in elements.
            HAS_GROUP: The scale has one row per group.
            BLOCK_R: Rows per program.
            BLOCK_C: Columns per loop iteration.
        """
        row = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
        row_ok = row < rows
        x_row = (row // inner) * stride_outer + (row % inner) * stride_inner
        rstd = tl.load(rstd_ptr + row, mask=row_ok, other=0.0)
        if HAS_GROUP:
            weight_row = tl.load(group_ptr + row, mask=row_ok, other=0).to(tl.int64) * stride_weight
        dot = tl.zeros([BLOCK_R], dtype=tl.float32)
        # First pass: the row's sum of grad * weight * x, which the input gradient of every element needs.
        for start in range(0, width, BLOCK_C):
            col = start + tl.arange(0, BLOCK_C)
            col_ok = col < width
            mask = row_ok[:, None] & col_ok[None, :]
            x = tl.load(x_ptr + x_row[:, None] + col[None, :], mask=mask, other=0.0).to(tl.float32)
            grad = tl.load(grad_ptr + row[:, None] * width + col[None, :], mask=mask, other=0.0).to(tl.float32)
            if HAS_GROUP:
                weight = tl.load(weight_ptr + weight_row[:, None] + col[None, :], mask=mask, other=0.0)
            else:
                weight = tl.load(weight_ptr + col, mask=col_ok, other=0.0)[None, :]
            dot += tl.sum(grad * weight * x, axis=1)
        coefficient = dot * rstd * rstd * rstd / width
        for start in range(0, width, BLOCK_C):
            col = start + tl.arange(0, BLOCK_C)
            col_ok = col < width
            mask = row_ok[:, None] & col_ok[None, :]
            x = tl.load(x_ptr + x_row[:, None] + col[None, :], mask=mask, other=0.0).to(tl.float32)
            grad = tl.load(grad_ptr + row[:, None] * width + col[None, :], mask=mask, other=0.0).to(tl.float32)
            if HAS_GROUP:
                weight = tl.load(weight_ptr + weight_row[:, None] + col[None, :], mask=mask, other=0.0)
            else:
                weight = tl.load(weight_ptr + col, mask=col_ok, other=0.0)[None, :]
            grad_x = grad * weight * rstd[:, None] - x * coefficient[:, None]
            tl.store(
                grad_x_ptr + row[:, None] * width + col[None, :],
                grad_x.to(grad_x_ptr.dtype.element_ty),
                mask=mask,
            )

    @triton.jit
    def _rms_norm_weight_grad_kernel(
        x_ptr,
        group_ptr,
        grad_ptr,
        rstd_ptr,
        partial_ptr,
        rows,
        width,
        groups,
        inner,
        stride_outer,
        stride_inner,
        HAS_GROUP: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """Sum ``grad * normalized`` over the rows of one chunk, per group, for one block of columns.

        Rows of one group are contiguous and groups ascend with the row index, so a chunk holds the groups
        from that of its first row to that of its last; each gets its own pass over the chunk.

        Args:
            x_ptr: Saved input, in the layout of the forward.
            group_ptr: Int32 scale row of every input row, shape [rows]; read only when ``HAS_GROUP``.
            grad_ptr: Contiguous upstream gradient of shape [rows, width].
            rstd_ptr: FP32 inverse RMS of every row, shape [rows], from the forward.
            partial_ptr: Zero-initialized FP32 partial sums of shape [chunks, groups, width]; chunk ``c``
                covers rows ``c * CHUNK`` up to ``(c + 1) * CHUNK``, and only its groups are written.
            rows: Number of rows.
            width: Number of columns.
            groups: Number of scale rows.
            inner: Rows per outer index of the input layout.
            stride_outer: Input stride between outer indices, in elements.
            stride_inner: Input stride between rows of one outer index, in elements.
            HAS_GROUP: The scale has one row per group.
            CHUNK: Rows per program.
            BLOCK_R: Rows per loop iteration.
            BLOCK_C: Columns per program.
        """
        chunk = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        col_ok = col < width
        first = chunk * CHUNK
        first_group = 0
        last_group = 0
        if HAS_GROUP:
            first_group = tl.load(group_ptr + first)
            last_group = tl.load(group_ptr + tl.minimum(first + CHUNK, rows) - 1)
        for group in range(first_group, last_group + 1):
            acc = tl.zeros([BLOCK_C], dtype=tl.float32)
            for start in range(0, CHUNK, BLOCK_R):
                row = first + start + tl.arange(0, BLOCK_R)
                row_ok = row < rows
                if HAS_GROUP:
                    row_ok = row_ok & (tl.load(group_ptr + row, mask=row_ok, other=-1) == group)
                mask = row_ok[:, None] & col_ok[None, :]
                x_row = (row // inner) * stride_outer + (row % inner) * stride_inner
                x = tl.load(x_ptr + x_row[:, None] + col[None, :], mask=mask, other=0.0).to(tl.float32)
                grad = tl.load(grad_ptr + row[:, None] * width + col[None, :], mask=mask, other=0.0).to(tl.float32)
                y = x * tl.load(rstd_ptr + row, mask=row_ok, other=0.0)[:, None]
                acc += tl.sum(grad * y, axis=0)
            tl.store(partial_ptr + (chunk * groups + group) * width + col, acc, mask=col_ok)

    @triton.jit
    def _norm_residual_fwd_kernel(
        x_ptr,
        weight_ptr,
        beta_ptr,
        alpha_ptr,
        residual_ptr,
        out_ptr,
        rstd_ptr,
        rows,
        width,
        eps,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """Write ``beta * rms_norm(x) + alpha * residual`` in FP32 for ``BLOCK_R`` rows.

        Args:
            x_ptr: Contiguous branch output of shape [rows, width], in the compute dtype.
            weight_ptr: FP32 normalization scale of shape [width].
            beta_ptr: FP32 branch coefficient of shape [width].
            alpha_ptr: FP32 residual coefficient of shape [width].
            residual_ptr: Contiguous FP32 residual of shape [rows, width].
            out_ptr: Contiguous FP32 output of shape [rows, width].
            rstd_ptr: FP32 inverse RMS of every row, shape [rows], written here.
            rows: Number of rows.
            width: Number of columns.
            eps: Value added to the mean square.
            BLOCK_R: Rows per program.
            BLOCK_C: Columns per loop iteration.
        """
        row = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
        row_ok = row < rows
        acc = tl.zeros([BLOCK_R], dtype=tl.float32)
        for start in range(0, width, BLOCK_C):
            col = start + tl.arange(0, BLOCK_C)
            mask = row_ok[:, None] & (col < width)[None, :]
            x = tl.load(x_ptr + row[:, None] * width + col[None, :], mask=mask, other=0.0).to(tl.float32)
            acc += tl.sum(x * x, axis=1)
        rstd = tl.rsqrt(acc / width + eps)
        tl.store(rstd_ptr + row, rstd, mask=row_ok)
        for start in range(0, width, BLOCK_C):
            col = start + tl.arange(0, BLOCK_C)
            col_ok = col < width
            mask = row_ok[:, None] & col_ok[None, :]
            offset = row[:, None] * width + col[None, :]
            x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
            residual = tl.load(residual_ptr + offset, mask=mask, other=0.0)
            normalized = x * rstd[:, None] * tl.load(weight_ptr + col, mask=col_ok, other=0.0)[None, :]
            beta = tl.load(beta_ptr + col, mask=col_ok, other=0.0)[None, :]
            alpha = tl.load(alpha_ptr + col, mask=col_ok, other=0.0)[None, :]
            tl.store(out_ptr + offset, beta * normalized + alpha * residual, mask=mask)

    @triton.jit
    def _norm_residual_bwd_kernel(
        x_ptr,
        weight_ptr,
        beta_ptr,
        alpha_ptr,
        grad_ptr,
        rstd_ptr,
        grad_x_ptr,
        grad_residual_ptr,
        rows,
        width,
        WANT_GRAD_X: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """Write the branch and residual gradients of ``_norm_residual_fwd_kernel``.

        Args:
            x_ptr: Saved contiguous branch output of shape [rows, width].
            weight_ptr: FP32 normalization scale of shape [width].
            beta_ptr: FP32 branch coefficient of shape [width].
            alpha_ptr: FP32 residual coefficient of shape [width].
            grad_ptr: Contiguous FP32 upstream gradient of shape [rows, width].
            rstd_ptr: FP32 inverse RMS of every row, shape [rows], from the forward.
            grad_x_ptr: Contiguous branch gradient of shape [rows, width] in the branch dtype; written
                only when ``WANT_GRAD_X``.
            grad_residual_ptr: Contiguous FP32 residual gradient of shape [rows, width], written here.
            rows: Number of rows.
            width: Number of columns.
            WANT_GRAD_X: Compute the branch gradient.
            BLOCK_R: Rows per program.
            BLOCK_C: Columns per loop iteration.
        """
        row = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
        row_ok = row < rows
        rstd = tl.load(rstd_ptr + row, mask=row_ok, other=0.0)
        dot = tl.zeros([BLOCK_R], dtype=tl.float32)
        for start in range(0, width, BLOCK_C):
            col = start + tl.arange(0, BLOCK_C)
            col_ok = col < width
            mask = row_ok[:, None] & col_ok[None, :]
            offset = row[:, None] * width + col[None, :]
            grad = tl.load(grad_ptr + offset, mask=mask, other=0.0)
            alpha = tl.load(alpha_ptr + col, mask=col_ok, other=0.0)[None, :]
            tl.store(grad_residual_ptr + offset, alpha * grad, mask=mask)
            if WANT_GRAD_X:
                x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
                scale = tl.load(beta_ptr + col, mask=col_ok, other=0.0) * tl.load(
                    weight_ptr + col, mask=col_ok, other=0.0
                )
                dot += tl.sum(grad * scale[None, :] * x, axis=1)
        if WANT_GRAD_X:
            coefficient = dot * rstd * rstd * rstd / width
            for start in range(0, width, BLOCK_C):
                col = start + tl.arange(0, BLOCK_C)
                col_ok = col < width
                mask = row_ok[:, None] & col_ok[None, :]
                offset = row[:, None] * width + col[None, :]
                grad = tl.load(grad_ptr + offset, mask=mask, other=0.0)
                x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
                scale = tl.load(beta_ptr + col, mask=col_ok, other=0.0) * tl.load(
                    weight_ptr + col, mask=col_ok, other=0.0
                )
                grad_x = grad * scale[None, :] * rstd[:, None] - x * coefficient[:, None]
                tl.store(grad_x_ptr + offset, grad_x.to(grad_x_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _norm_residual_coefficient_grad_kernel(
        x_ptr,
        weight_ptr,
        residual_ptr,
        grad_ptr,
        rstd_ptr,
        partial_ptr,
        rows,
        width,
        chunks,
        HAS_RESIDUAL: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """Sum the per-column gradients of the scale and the two coefficients over the rows of one chunk.

        Args:
            x_ptr: Saved contiguous branch output of shape [rows, width].
            weight_ptr: FP32 normalization scale of shape [width].
            residual_ptr: Saved contiguous FP32 residual of shape [rows, width]; read only when
                ``HAS_RESIDUAL``.
            grad_ptr: Contiguous FP32 upstream gradient of shape [rows, width].
            rstd_ptr: FP32 inverse RMS of every row, shape [rows], from the forward.
            partial_ptr: FP32 partial sums of shape [3, chunks, width], written here: ``grad * x * rstd``
                (the scale's gradient before the branch coefficient), ``grad * normalized`` (the branch
                coefficient's gradient) and ``grad * residual`` (the residual coefficient's gradient, only
                when ``HAS_RESIDUAL``).
            rows: Number of rows.
            width: Number of columns.
            chunks: Number of chunks, the first extent of the program grid.
            HAS_RESIDUAL: Reduce the residual coefficient's gradient.
            CHUNK: Rows per program.
            BLOCK_R: Rows per loop iteration.
            BLOCK_C: Columns per program.
        """
        chunk = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        col_ok = col < width
        weight = tl.load(weight_ptr + col, mask=col_ok, other=0.0)[None, :]
        acc_weight = tl.zeros([BLOCK_C], dtype=tl.float32)
        acc_beta = tl.zeros([BLOCK_C], dtype=tl.float32)
        acc_alpha = tl.zeros([BLOCK_C], dtype=tl.float32)
        for start in range(0, CHUNK, BLOCK_R):
            row = chunk * CHUNK + start + tl.arange(0, BLOCK_R)
            row_ok = row < rows
            mask = row_ok[:, None] & col_ok[None, :]
            offset = row[:, None] * width + col[None, :]
            x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
            grad = tl.load(grad_ptr + offset, mask=mask, other=0.0)
            unit = x * tl.load(rstd_ptr + row, mask=row_ok, other=0.0)[:, None]
            acc_weight += tl.sum(grad * unit, axis=0)
            acc_beta += tl.sum(grad * (unit * weight), axis=0)
            if HAS_RESIDUAL:
                acc_alpha += tl.sum(grad * tl.load(residual_ptr + offset, mask=mask, other=0.0), axis=0)
        tl.store(partial_ptr + chunk * width + col, acc_weight, mask=col_ok)
        tl.store(partial_ptr + (chunks + chunk) * width + col, acc_beta, mask=col_ok)
        if HAS_RESIDUAL:
            tl.store(partial_ptr + (2 * chunks + chunk) * width + col, acc_alpha, mask=col_ok)


def _block_shape(width: int) -> tuple[int, int]:
    """Return rows and columns of one tile: the columns cover a row of ``width`` in power-of-two steps."""
    columns = min(_MAX_BLOCK_COLUMNS, triton.next_power_of_2(width))
    return max(1, _TILE_ELEMENTS // columns), columns


def _row_layout(x: torch.Tensor) -> tuple[torch.Tensor, int, int, int]:
    """Describe ``x`` as rows of its last dimension without copying a strided projection slice.

    Args:
        x: Tensor of shape [..., width] with at least two dimensions. A slice of a wider projection, viewed
            as [..., heads, width], is read in place.

    Returns:
        The tensor to read (``x``, or a contiguous copy when its strides do not form rows), the number of
        rows per outer index, and the element strides between outer indices and between the rows of one.
    """
    if x.stride(-1) != 1:
        x = x.contiguous()
    if x.ndim == 2:
        return x, 1, x.stride(0), 0
    # Dimensions before the second to last must step in multiples of one outer stride.
    outer = x.stride(-3)
    for dim in range(x.ndim - 3):
        if x.stride(dim) != x.stride(dim + 1) * x.shape[dim + 1]:
            x = x.contiguous()
            outer = x.stride(-3)
            break
    return x, x.shape[-2], outer, x.stride(-2)


class _RMSNorm(torch.autograd.Function):
    """Weighted RMSNorm with the optional grouped scale and addend of ``rms_norm``."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        x: torch.Tensor,
        weight: torch.Tensor,
        addend: torch.Tensor | None,
        group: torch.Tensor | None,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Run the forward kernel and save the chain's inputs and the inverse RMS.

        Args:
            ctx: Autograd context.
            x: CUDA tensor of shape [..., width]; see ``rms_norm``.
            weight: FP32 scale of shape [width], or [groups, width] with ``group``.
            addend: Contiguous tensor with the shape and dtype of the output, or None.
            group: Int32 scale row of every input row, shape [rows], or None for one scale.
            eps: Value added to the mean square.
            out_dtype: Output dtype.

        Returns:
            Contiguous tensor with the shape of ``x`` in ``out_dtype``.
        """
        source, inner, stride_outer, stride_inner = _row_layout(x)
        width = x.shape[-1]
        rows = x.numel() // width
        out = torch.empty(x.shape, dtype=out_dtype, device=x.device)
        rstd = torch.empty(rows, dtype=torch.float32, device=x.device)
        block_r, block_c = _block_shape(width)
        if rows:
            _rms_norm_fwd_kernel[(triton.cdiv(rows, block_r),)](
                source,
                weight,
                weight if group is None else group,
                source if addend is None else addend,
                out,
                rstd,
                rows,
                width,
                inner,
                stride_outer,
                stride_inner,
                weight.stride(0) if group is not None else 0,
                float(eps),
                HAS_GROUP=group is not None,
                HAS_ADDEND=addend is not None,
                BLOCK_R=block_r,
                BLOCK_C=block_c,
                num_warps=_NUM_WARPS,
            )
        if group is None:
            ctx.save_for_backward(source, weight, rstd)
        else:
            ctx.save_for_backward(source, weight, rstd, group)
        ctx.layout = (inner, stride_outer, stride_inner)
        ctx.input_shape = x.shape
        return out

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None, None]:
        """Return the gradients of the input, the scale and the addend.

        Args:
            ctx: Autograd context holding the forward's inputs and inverse RMS.
            grad_output: Upstream gradient with the shape of the output.

        Returns:
            Gradients of ``x`` (contiguous, its shape and dtype), ``weight`` (its shape, FP32) and ``addend``
            (``grad_output`` itself: the addend is added after the last rounding), each None when not
            required, then None for the group index and the non-tensor arguments.
        """
        source, weight, rstd, *rest = ctx.saved_tensors
        group = rest[0] if rest else None
        inner, stride_outer, stride_inner = ctx.layout
        width = ctx.input_shape[-1]
        rows = rstd.numel()
        grad_output = grad_output.contiguous()
        want_x, want_weight, want_addend = ctx.needs_input_grad[:3]
        grad_x = grad_weight = None
        if want_x:
            grad_x = torch.empty(ctx.input_shape, dtype=source.dtype, device=source.device)
            block_r, block_c = _block_shape(width)
            if rows:
                _rms_norm_bwd_kernel[(triton.cdiv(rows, block_r),)](
                    source,
                    weight,
                    weight if group is None else group,
                    grad_output,
                    rstd,
                    grad_x,
                    rows,
                    width,
                    inner,
                    stride_outer,
                    stride_inner,
                    weight.stride(0) if group is not None else 0,
                    HAS_GROUP=group is not None,
                    BLOCK_R=block_r,
                    BLOCK_C=block_c,
                    num_warps=_NUM_WARPS,
                )
        if want_weight:
            groups = weight.shape[0] if group is not None else 1
            chunks = max(1, triton.cdiv(rows, _REDUCE_CHUNK_ROWS))
            partial = torch.zeros((chunks, groups, width), dtype=torch.float32, device=source.device)
            block_c = min(_REDUCE_BLOCK_COLUMNS, triton.next_power_of_2(width))
            if rows:
                _rms_norm_weight_grad_kernel[(chunks, triton.cdiv(width, block_c))](
                    source,
                    weight if group is None else group,
                    grad_output,
                    rstd,
                    partial,
                    rows,
                    width,
                    groups,
                    inner,
                    stride_outer,
                    stride_inner,
                    HAS_GROUP=group is not None,
                    CHUNK=_REDUCE_CHUNK_ROWS,
                    BLOCK_R=_REDUCE_BLOCK_ROWS,
                    BLOCK_C=block_c,
                    num_warps=_NUM_WARPS,
                )
            grad_weight = partial.sum(dim=0).view(weight.shape)
        return grad_x, grad_weight, (grad_output if want_addend else None), None, None, None


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out_dtype: torch.dtype,
    group_sizes: torch.Tensor | None = None,
    addend: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply Ergo's weighted RMSNorm, and optionally an addend, with one kernel per pass.

    The steps and their roundings follow the eager chains:

    * ``x * rsqrt(mean(x ** 2) + eps) * weight`` in FP32, rounded once to ``out_dtype``. This is
      ``F.rms_norm`` of a BF16 input with an FP32 weight, as in ``ErgoComputeRMSNorm`` and
      ``ErgoExpertOutputNorm``.
    * ``addend``: the scaled values are rounded to the compute dtype and added to ``addend`` in FP32 (the
      shared expert added to the routed experts' sum).

    Args:
        x: CUDA tensor of shape [..., width] in FP32 or the compute dtype. A [..., heads, width] view of a
            slice of a wider projection is read in place.
        weight: FP32 scale of shape [width], or [groups, width] with ``group_sizes``.
        eps: Value added to the mean square.
        out_dtype: Dtype of the result.
        group_sizes: Integer tensor of shape [groups] with the rows of ``x`` that belong to each row of a
            grouped ``weight``, in order; their sum is the number of rows. It is read on the device only.
        addend: Tensor with the shape of ``x`` in ``out_dtype``.

    Returns:
        Contiguous tensor with the shape of ``x`` in ``out_dtype``.
    """
    if addend is not None:
        addend = addend.contiguous()
    group = None
    if group_sizes is not None:
        # The explicit output size keeps the row index on the device: no count is read back to the host.
        group = torch.repeat_interleave(
            torch.arange(group_sizes.numel(), device=x.device, dtype=torch.int32),
            group_sizes.to(x.device),
            output_size=x.numel() // x.shape[-1],
        )
    return _RMSNorm.apply(x, weight, addend, group, eps, out_dtype)


class _NormResidual(torch.autograd.Function):
    """``beta * rms_norm(branch) + alpha * residual`` in FP32."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        branch: torch.Tensor,
        weight: torch.Tensor,
        beta: torch.Tensor,
        alpha: torch.Tensor,
        residual: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        """Run the forward kernel and save what the required gradients read.

        Args:
            ctx: Autograd context.
            branch: Contiguous CUDA tensor of shape [..., width] in the compute dtype.
            weight: FP32 normalization scale of shape [width].
            beta: FP32 branch coefficient of shape [width].
            alpha: FP32 residual coefficient of shape [width].
            residual: Contiguous FP32 tensor with the shape of ``branch``.
            eps: Value added to the mean square.

        Returns:
            Contiguous FP32 tensor with the shape of ``branch``.
        """
        width = branch.shape[-1]
        rows = branch.numel() // width
        out = torch.empty(branch.shape, dtype=torch.float32, device=branch.device)
        rstd = torch.empty(rows, dtype=torch.float32, device=branch.device)
        block_r, block_c = _block_shape(width)
        if rows:
            _norm_residual_fwd_kernel[(triton.cdiv(rows, block_r),)](
                branch,
                weight,
                beta,
                alpha,
                residual,
                out,
                rstd,
                rows,
                width,
                float(eps),
                BLOCK_R=block_r,
                BLOCK_C=block_c,
                num_warps=_NUM_WARPS,
            )
        # The residual is read again only by the residual coefficient's gradient.
        ctx.saves_residual = alpha.requires_grad
        saved = [branch, weight, beta, alpha, rstd]
        if ctx.saves_residual:
            saved.append(residual)
        ctx.save_for_backward(*saved)
        return out

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
    ) -> tuple[
        torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None
    ]:
        """Return the gradients of the branch, the scale, the two coefficients and the residual.

        Args:
            ctx: Autograd context holding the forward's inputs and inverse RMS.
            grad_output: FP32 upstream gradient with the shape of the output.

        Returns:
            Gradients of ``branch`` (contiguous, its shape and dtype), ``weight``, ``beta`` and ``alpha``
            (FP32 [width]) and ``residual`` (contiguous FP32, its shape), each None when not required,
            then None for ``eps``.
        """
        saved = list(ctx.saved_tensors)
        branch, weight, beta, alpha, rstd = saved[:5]
        residual = saved[5] if ctx.saves_residual else None
        width = branch.shape[-1]
        rows = rstd.numel()
        grad_output = grad_output.contiguous()
        want_branch, want_weight, want_beta, want_alpha, want_residual = ctx.needs_input_grad[:5]
        grad_branch = grad_residual = grad_weight = grad_beta = grad_alpha = None
        if want_branch or want_residual:
            grad_residual = torch.empty(branch.shape, dtype=torch.float32, device=branch.device)
            if want_branch:
                grad_branch = torch.empty(branch.shape, dtype=branch.dtype, device=branch.device)
            block_r, block_c = _block_shape(width)
            if rows:
                _norm_residual_bwd_kernel[(triton.cdiv(rows, block_r),)](
                    branch,
                    weight,
                    beta,
                    alpha,
                    grad_output,
                    rstd,
                    grad_residual if grad_branch is None else grad_branch,
                    grad_residual,
                    rows,
                    width,
                    WANT_GRAD_X=bool(want_branch),
                    BLOCK_R=block_r,
                    BLOCK_C=block_c,
                    num_warps=_NUM_WARPS,
                )
            if not want_residual:
                grad_residual = None
        if want_weight or want_beta or want_alpha:
            chunks = max(1, triton.cdiv(rows, _REDUCE_CHUNK_ROWS))
            partial = torch.zeros((3, chunks, width), dtype=torch.float32, device=branch.device)
            block_c = min(_REDUCE_BLOCK_COLUMNS, triton.next_power_of_2(width))
            if rows:
                _norm_residual_coefficient_grad_kernel[(chunks, triton.cdiv(width, block_c))](
                    branch,
                    weight,
                    branch if residual is None else residual,
                    grad_output,
                    rstd,
                    partial,
                    rows,
                    width,
                    chunks,
                    HAS_RESIDUAL=residual is not None,
                    CHUNK=_REDUCE_CHUNK_ROWS,
                    BLOCK_R=_REDUCE_BLOCK_ROWS,
                    BLOCK_C=block_c,
                    num_warps=_NUM_WARPS,
                )
            sums = partial.sum(dim=1)
            if want_weight:
                grad_weight = sums[0] * beta
            if want_beta:
                grad_beta = sums[1]
            if want_alpha:
                grad_alpha = sums[2]
        return grad_branch, grad_weight, grad_beta, grad_alpha, grad_residual, None


def rms_norm_residual(
    branch: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    beta: torch.Tensor,
    alpha: torch.Tensor,
    residual: torch.Tensor,
) -> torch.Tensor:
    """Normalize a branch output in FP32 and blend it into the residual stream with one kernel per pass.

    Computes ``beta * (branch * rsqrt(mean(branch ** 2) + eps) * weight) + alpha * residual`` in FP32,
    the chain of ``ErgoRMSNorm`` and ``ErgoResidual``.

    Args:
        branch: CUDA tensor of shape [..., width] in the compute dtype.
        weight: FP32 normalization scale of shape [width].
        eps: Value added to the mean square.
        beta: FP32 branch coefficient of shape [width].
        alpha: FP32 residual coefficient of shape [width].
        residual: FP32 tensor with the shape of ``branch``.

    Returns:
        Contiguous FP32 tensor with the shape of ``branch``.
    """
    return _NormResidual.apply(branch.contiguous(), weight, beta, alpha, residual.contiguous(), eps)
