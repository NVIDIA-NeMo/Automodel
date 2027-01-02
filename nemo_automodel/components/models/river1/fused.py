# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiled tensor chains for River-1's elementwise work.

Each chain computes the arithmetic of the eager layers in FP32 and rounds once to the
activation dtype. Compiled numerics are close to eager, not bitwise identical.

Architecture reference (modeling_river1.py and numerics_river1.py)
https://huggingface.co/riverai-org/River-1-Base/tree/ddbd2d063c14c2d8f905eba3088f02e3214776cc
River-1 Open Model License Agreement, Copyright © River AI Inc.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from functools import cache
from typing import ParamSpec, TypeVar

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils._python_dispatch import _disable_current_modes

from nemo_automodel.components.utils.compile_utils import configure_torch_dynamo
from nemo_automodel.shared.import_utils import safe_import_from

_P = ParamSpec("_P")
_R = TypeVar("_R")

_HAS_CAUSAL_CONV, _causal_conv = safe_import_from("causal_conv1d", "causal_conv1d_fn")


def outside_dispatch_modes() -> AbstractContextManager[None]:
    """Hide dense operations from activation checkpointing's dispatch mode.

    Checkpointing records every operation of a block in Python and saves only the MoE
    routing. Dense sublayers hold nothing it saves and skip that record in both passes.
    """
    return _disable_current_modes()


@cache
def compiled(core: Callable[_P, _R]) -> Callable[_P, _R]:
    """Compile one chain once per process and run it outside dispatch modes.

    Checkpoint recomputation must replay the forward's operations. Inductor may run
    scratch operations on first use, so these pure chains stay invisible to that record.
    """
    configure_torch_dynamo()
    # Window and global layers call one chain with different head counts; a dynamic-shape
    # recompilation loses the fusion of the per-head reductions.
    graph = torch.compile(core, fullgraph=True, dynamic=False)
    threads = torch.get_num_threads()

    def call(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        # The autograd thread has its own thread count, which guards compiled variants.
        caller_threads = torch.get_num_threads()
        if caller_threads != threads:
            torch.set_num_threads(threads)
        try:
            with _disable_current_modes():
                return graph(*args, **kwargs)
        finally:
            if caller_threads != threads:
                torch.set_num_threads(caller_threads)

    return call


@dataclass(frozen=True)
class BatchLayout:
    """Metadata of one unsharded batch, shared by every layer of a stage.

    Attributes:
        segments: int32 document IDs [B, L], or None when each row holds one document.
        cu_seqlens: int32 document offsets [documents + 1] into the flattened rows.
        max_length: Tokens in the longest document.
        cosine: FP32 rotary cosines [B, L, 1, rotary_dim / 2].
        sine: FP32 rotary sines [B, L, 1, rotary_dim / 2].
        scale: FP32 query scales [B, L, 1, 1] of the global layers.
    """

    segments: Tensor | None
    cu_seqlens: Tensor
    max_length: int
    cosine: Tensor
    sine: Tensor
    scale: Tensor


def rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Normalize [..., H] with scales [H]."""
    values = x.float()
    return (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def silu(x: Tensor) -> Tensor:
    """Apply SiLU to an activation of any shape."""
    return F.silu(x.float()).to(x.dtype)


def gate_mul(x: Tensor, logits: Tensor) -> Tensor:
    """Scale activations by a sigmoid gate of the same shape."""
    return (x.float() * logits.float().sigmoid()).to(x.dtype)


def short_conv(x: Tensor, taps: tuple[Tensor, ...], docs: Tensor) -> Tensor:
    """Causal depthwise filter of [B, L, C] whose taps [C] stop at changes of document IDs [B, L]."""
    # Every term spans the full length; Inductor mis-fuses reductions over ragged slices.
    values = x.float()
    y = values * taps[0].float()
    length = x.size(1)
    history = min(len(taps), length) - 1
    padded = F.pad(values, (0, 0, history, 0))
    padded_docs = F.pad(docs, (history, 0), value=-1)
    for lag in range(1, history + 1):
        same = (docs == padded_docs[:, history - lag : history - lag + length]).unsqueeze(-1)
        term = padded[:, history - lag : history - lag + length] * taps[lag].float()
        y = y + torch.where(same, term, 0.0)
    return y.to(x.dtype)


def fast_short_conv(x: Tensor, taps: tuple[Tensor, ...], docs: Tensor, layout: BatchLayout) -> Tensor:
    """Run ``short_conv`` with the causal-conv1d kernel where its limits allow."""
    if not (_HAS_CAUSAL_CONV and x.is_cuda and 2 <= len(taps) <= 4 and x.size(-1) % 8 == 0 and x.size(1) > 1):
        return compiled(short_conv)(x, taps, docs)
    with _disable_current_modes():
        # The kernel takes [B, C, L] views of channel-last storage and the oldest tap first.
        weight = torch.stack(taps[::-1], dim=1).to(x.dtype)
        return _causal_conv(x.contiguous().transpose(1, 2), weight, seq_idx=layout.segments).transpose(1, 2)


def _head_norm(x: Tensor, eps: float) -> Tensor:
    values = x.float()
    return values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)


def _rotate(x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    width = 2 * cosine.size(-1)
    even, odd = x[..., :width].unflatten(-1, (-1, 2)).unbind(-1)
    rotated = torch.stack((cosine * even - sine * odd, sine * even + cosine * odd), dim=-1).flatten(-2)
    return torch.cat((rotated, x[..., width:]), dim=-1)


def qk_rope(q: Tensor, k: Tensor, cosine: Tensor, sine: Tensor, eps: float, mult: float) -> tuple[Tensor, Tensor]:
    """Normalize [B, L, heads, D], rotate adjacent leading channels and scale the queries."""
    return (_rotate(_head_norm(q, eps), cosine, sine) * mult).to(q.dtype), _rotate(_head_norm(k, eps), cosine, sine).to(
        k.dtype
    )


def qk_scale(q: Tensor, k: Tensor, scale: Tensor | float, eps: float, mult: float) -> tuple[Tensor, Tensor]:
    """Normalize [B, L, heads, D] and scale the queries by a scalar or [B, L, 1, 1]."""
    return (_head_norm(q, eps) * mult * scale).to(q.dtype), _head_norm(k, eps).to(k.dtype)


def exclusive_gate(y: Tensor, v: Tensor, gate: Tensor, eps: float) -> Tensor:
    """Remove each value's own direction from [B, L, Hq, D] and apply per-head gates [B, L, Hq].

    Returns [B, L, Hq * D]; each group of Hq / Hkv query heads shares one value of [B, L, Hkv, D].
    """
    kv_heads = v.size(2)
    own = v.float().unsqueeze(-2)
    out = y.float().unflatten(-2, (kv_heads, y.size(2) // kv_heads))
    coefficient = (out * own).sum(-1, keepdim=True) / (own.square().sum(-1, keepdim=True) + eps)
    out = (out - coefficient * own).flatten(-3, -2)
    return (out * (2 * gate.float().sigmoid()).unsqueeze(-1)).flatten(-2).to(y.dtype)


def mhc_gates(
    projected: Tensor,
    scale: Tensor,
    pre_bias: Tensor,
    post_bias: Tensor,
    residual_bias: Tensor,
    cap: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Split coefficients [B, L, N*(N+2)] into read weights [B, L, N], post gates and transport logits [B, L, N, N]."""
    n = pre_bias.size(0)
    pre, post, comb = projected.split((n, n, n * n), dim=-1)
    post = post * scale[1] + post_bias
    post = post * torch.rsqrt(1 + (post / cap).square())
    comb = comb.unflatten(-1, (n, n)) * scale[2] + residual_bias
    return (pre * scale[0] + pre_bias).softmax(-1), 2 * post.sigmoid(), comb


def mhc_read(x: Tensor, weights: Tensor) -> Tensor:
    """Reduce streams [B, L, N, H] with FP32 weights [B, L, N] to [B, L, H]."""
    return (weights.unsqueeze(-1) * x.float()).sum(-2).to(x.dtype)


def _bf16_halves(x: Tensor) -> tuple[Tensor, Tensor]:
    """Split FP32 values into a rounded BF16 part and the remainder.

    Rounding on the bits keeps the remainder when Inductor drops intermediate casts.
    """
    high = ((x.view(torch.int32) + 32768) & -65536).view(torch.float32)
    return high.to(torch.bfloat16), (x - high).to(torch.bfloat16)


def _fp32_mm(a: Tensor, b: Tensor) -> Tensor:
    """Product of BF16 matrices accumulated and returned in FP32."""
    if a.is_cuda:
        return torch.mm(a, b, out_dtype=torch.float32)
    return a.float() @ b.float()


def split_projection_forward(x: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Project RMS-normalized BF16 rows [T, K] with FP32 weights [N, K] on BF16 tensor cores.

    Returns the FP32 logits [T, N] and, for the backward, the [high; low; high] weight parts
    [3N, K], the unscaled logits [T, N] and the inverse RMS [T, 1].
    """
    high, low = _bf16_halves(weight)
    scale = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    logits = _fp32_mm(x, torch.cat((high, low)).t()).unflatten(-1, (2, -1)).sum(1)
    return logits * scale, torch.cat((high, low, high)), logits, scale


def split_projection_backward(
    grad: Tensor, x: Tensor, parts: Tensor, logits: Tensor, scale: Tensor
) -> tuple[Tensor, Tensor]:
    """Return the input [T, K] and FP32 weight [N, K] gradients of ``split_projection_forward``."""
    coefficient = -(grad * logits).sum(-1, keepdim=True) * scale.pow(3) / x.size(1)
    high, low = _bf16_halves(grad * scale)
    dweight = _fp32_mm(torch.cat((high, low), 1).t(), x).unflatten(0, (2, -1)).sum(0)
    # high*high + high*low + low*high in one GEMM.
    dx = torch.mm(torch.cat((high, high, low), 1), parts)
    return (dx.float() + x.float() * coefficient).to(x.dtype), dweight


def engram_gate(x: Tensor, projected: Tensor, q: Tensor, k: Tensor, eps: float) -> Tensor:
    """Add the smoothly gated Engram value to streams [B, L, N, H].

    ``projected`` [B, L, (N+1)*H] holds one key per stream and a shared value; q and k are [N, H].
    """
    streams, width = x.shape[-2:]
    keys, values = projected.float().split((streams * width, width), dim=-1)
    keys = keys.unflatten(-1, (streams, width))
    hidden = x.float()
    scale = (1.0 / (hidden.square().mean(-1) + eps).sqrt()) * (1.0 / (keys.square().mean(-1) + eps).sqrt())
    dot = (hidden * (q.float() * k.float()) * keys).sum(-1) * scale * width**-0.5
    floor = torch.full_like(dot, 1e-3)
    magnitude = torch.maximum(dot.abs(), floor)
    root = (magnitude * ((dot / magnitude).square() + (floor / magnitude).square()).sqrt()).sqrt()
    gate = torch.sigmoid(dot / root)
    return (hidden + gate.unsqueeze(-1) * values.unsqueeze(-2)).to(x.dtype)
