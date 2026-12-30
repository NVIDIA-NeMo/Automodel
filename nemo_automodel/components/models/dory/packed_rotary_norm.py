# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused rotary embedding and nGPT normalization for packed attention."""

from __future__ import annotations

from typing import Protocol

import torch
from torch.autograd.function import once_differentiable

from nemo_automodel.shared.import_utils import safe_import

_HAS_TRITON, triton = safe_import("triton")
_HAS_LANGUAGE, tl = safe_import("triton.language")

_TOKEN_TILE = 8


if _HAS_TRITON and _HAS_LANGUAGE:

    @triton.jit
    def _rotate_half_tile(
        values, cos, sin, lanes, width: tl.constexpr, rows: tl.constexpr, transpose: tl.constexpr
    ):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """Rotate half-split channels, or apply the transpose of the same rotation."""
        partners = tl.broadcast_to((lanes ^ (width // 2))[None, :], (rows, width))
        half = tl.gather(values, partners, axis=1)
        sign = tl.where(lanes < width // 2, -1.0, 1.0)
        if transpose:
            sign = -sign
        return tl.fma(values, cos, half * (sin * sign[None, :]))

    @triton.jit
    def _packed_rotary_norm_forward(
        X,
        Cos,
        Sin,
        Scale,
        Output,
        Rotated,
        Inverse,
        tokens,
        head_count: tl.constexpr,
        token_stride: tl.constexpr,
        head_stride: tl.constexpr,
        eps,
        width: tl.constexpr,
        rows: tl.constexpr,
        query: tl.constexpr,
        save: tl.constexpr,
    ):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """Read a strided projection tile and write contiguous normalized BF16 states."""
        head = tl.program_id(0)
        token = tl.program_id(1).to(tl.int64) * rows + tl.arange(0, rows)
        lane = tl.arange(0, width)
        mask = token[:, None] < tokens
        angle_index = token[:, None] * width + lane[None, :]
        source = token[:, None] * token_stride + head * head_stride + lane[None, :]
        target = (token[:, None] * head_count + head) * width + lane[None, :]
        cos = tl.load(Cos + angle_index, mask, 0.0)
        sin = tl.load(Sin + angle_index, mask, 0.0)
        x = tl.load(X + source, mask, 0.0).to(tl.float32)
        # The unfused path rounds the rotated state before computing its norm.
        rotated_bf16 = _rotate_half_tile(x, cos, sin, lane, width, rows, False).to(tl.bfloat16)
        rotated = rotated_bf16.to(tl.float32)
        inverse = 1.0 / tl.sqrt(tl.sum(rotated * rotated, 1) + eps)
        normalized = rotated * inverse[:, None]
        if query:
            scale = tl.load(Scale + head * width + lane).to(tl.float32)
            normalized = normalized * (scale * scale)[None, :]
            if save:
                tl.store(Rotated + target, rotated_bf16, mask)
        tl.store(Output + target, normalized, mask)
        if save:
            tl.store(Inverse + token * head_count + head, inverse, token < tokens)

    @triton.jit
    def _packed_rotary_norm_backward(
        Grad,
        States,
        Inverse,
        Cos,
        Sin,
        Scale,
        GradInput,
        GradScale,
        tokens,
        head_count: tl.constexpr,
        width: tl.constexpr,
        rows: tl.constexpr,
        query: tl.constexpr,
        grad_scale: tl.constexpr,
    ):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """Apply the nGPT norm and rotary adjoints, reducing the query scale within each token tile."""
        head = tl.program_id(0)
        tile = tl.program_id(1).to(tl.int64)
        token = tile * rows + tl.arange(0, rows)
        lane = tl.arange(0, width)
        mask = token[:, None] < tokens
        index = (token[:, None] * head_count + head) * width + lane[None, :]
        angle_index = token[:, None] * width + lane[None, :]
        n = tl.load(States + index, mask, 0.0).to(tl.float32)
        inv = tl.load(Inverse + token * head_count + head, token < tokens, 0.0)
        dy = tl.load(Grad + index, mask, 0.0).to(tl.float32)
        if query:
            s = tl.load(Scale + head * width + lane).to(tl.float32)
            n = n * inv[:, None]
            if grad_scale:
                partial = tl.sum(2.0 * s[None, :] * dy * n, 0)
                tl.store(GradScale + (tile * head_count + head) * width + lane, partial)
            dy = dy * s[None, :] * s[None, :]
        # The plain key norm uses its rounded BF16 output in its backwards formula.
        proj = tl.sum(dy * n, 1)
        dr = ((dy - n * proj[:, None]) * inv[:, None]).to(tl.bfloat16).to(tl.float32)
        cos = tl.load(Cos + angle_index, mask, 0.0)
        sin = tl.load(Sin + angle_index, mask, 0.0)
        dx = _rotate_half_tile(dr, cos, sin, lane, width, rows, True)
        tl.store(GradInput + index, dx, mask)


def _forward(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    scale: torch.Tensor | None,
    eps: float,
    save: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch one head-kind's rotation/normalization with optional backwards state."""
    tokens, heads, width = x.shape
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    state = torch.empty_like(output) if save and scale is not None else output
    inverse = x.new_empty((tokens, heads), dtype=torch.float32) if save else cos
    _packed_rotary_norm_forward[(heads, triton.cdiv(tokens, _TOKEN_TILE))](
        x,
        cos,
        sin,
        scale,
        output,
        state,
        inverse,
        tokens,
        heads,
        x.stride(0),
        x.stride(1),
        eps,
        width,
        _TOKEN_TILE,
        scale is not None,
        save,
        num_warps=4,
    )
    return output, state, inverse


class _PackedRotaryContext(Protocol):
    saved_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]
    needs_input_grad: tuple[bool, ...]

    def save_for_backward(self, *tensors: torch.Tensor | None) -> None: ...


class _PackedRotaryNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: _PackedRotaryContext,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        scale: torch.Tensor | None,
        eps: float,
    ) -> torch.Tensor:
        """Save the BF16 rotated query or normalized key and the FP32 inverse norms."""
        output, state, inverse = _forward(x, cos, sin, scale, eps, save=True)
        ctx.save_for_backward(state, inverse, cos, sin, scale)
        return output

    @staticmethod
    @once_differentiable
    def backward(
        ctx: _PackedRotaryContext, grad: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, torch.Tensor | None, None]:
        """Return a contiguous BF16 input adjoint and, when required, a scale gradient."""
        state, inverse, cos, sin, scale = ctx.saved_tensors
        tokens, heads, width = state.shape
        tiles = triton.cdiv(tokens, _TOKEN_TILE)
        need_scale = scale is not None and ctx.needs_input_grad[3]
        partials = state.new_empty((tiles, heads, width), dtype=torch.float32) if need_scale else None
        grad_input = torch.empty_like(state)
        _packed_rotary_norm_backward[(heads, tiles)](
            grad.contiguous(),
            state,
            inverse,
            cos,
            sin,
            scale,
            grad_input,
            partials,
            tokens,
            heads,
            width,
            _TOKEN_TILE,
            scale is not None,
            need_scale,
            num_warps=4,
        )
        grad_scale = partials.sum(0).to(scale.dtype) if partials is not None and scale is not None else None
        return grad_input, None, None, grad_scale, None


def packed_rotary_norm(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    scale: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """Rotate and normalize one set of GQA heads.

    Args:
        x: Nonempty local BF16 tensor with shape [tokens, heads, head_dim], contiguous in head_dim.
        cos: Contiguous FP32 cosine table [tokens, 1, head_dim] on the input device, without gradients.
        sin: Sine table with the same layout as cos. Both tables repeat the angles across channel halves.
        scale: Optional contiguous [heads, head_dim] BF16 or FP32 query scale, on the input device.
        eps: Added to the squared norm.

    Returns:
        Fresh contiguous BF16 output on the input device. The key output is also saved by autograd.
    """
    if torch.is_grad_enabled() and (x.requires_grad or (scale is not None and scale.requires_grad)):
        return _PackedRotaryNorm.apply(x, cos, sin, scale, eps)
    return _forward(x, cos, sin, scale, eps, save=False)[0]
