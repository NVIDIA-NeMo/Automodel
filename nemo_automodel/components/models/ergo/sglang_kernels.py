# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in Ergo operator adapters for the pinned SGLang numerical reference.

Engine forward kernels are called directly; backward recomputes differentiable
PyTorch math. Forward equality, gradient correctness and full-model equality
must be validated separately. These adapters alone do not align TP/EP reductions.

Operator contracts and the residual coefficient/table construction are adapted
from https://github.com/sgl-project/sglang at revision
 d87fc00dc1bcc9593d9221ca3283ce597e580fc4 (Apache-2.0):
 python/sglang/srt/models/ergo.py,
 python/sglang/srt/layers/rotary_embedding/base.py,
 python/sglang/kernels/ops/layernorm/{fused_rmsnorm,ergo_norm_residual}.py.
No engine source is imported by the default Ergo path.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.autograd.function import FunctionCtx

SGLANG_REVISION = "d87fc00dc1bcc9593d9221ca3283ce597e580fc4"  # pragma: allowlist secret


def validate_sglang_source() -> None:
    """Reject missing or modified reference operators before enabling alignment.

    This checks the actual imported source, rather than an editable installation's
    version string. Binary dependency and hardware provenance still belongs to
    the validation result; the source check does not prove kernel equality.
    """
    spec = importlib.util.find_spec("sglang")
    if spec is None or spec.origin is None:
        raise ImportError(f"Ergo SGLang alignment requires SGLang source revision {SGLANG_REVISION}")
    root = Path(spec.origin).parent
    for relative, expected in _SOURCE_HASHES.items():
        path = root / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Ergo SGLang alignment requires unmodified {relative} from {SGLANG_REVISION}")


def _check_rows(x: torch.Tensor, weight: torch.Tensor) -> None:
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 2:
        raise ValueError("Ergo SGLang RMSNorm requires CUDA BF16 [rows, hidden] input")
    if weight.dtype != torch.float32 or weight.shape != (x.shape[-1],) or weight.device != x.device:
        raise ValueError("Ergo SGLang RMSNorm requires FP32 [hidden] weight on the input device")


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx, x: torch.Tensor, weight: torch.Tensor, addend: torch.Tensor | None, eps: float
    ) -> torch.Tensor:
        from sglang.kernels.ops.layernorm.fused_rmsnorm import fused_rmsnorm

        ctx.save_for_backward(x, weight)
        ctx.eps = eps
        ctx.has_addend = addend is not None
        # Never mutate an input: Q/K may be views of a saved QKV projection.
        return fused_rmsnorm(x, weight, eps, residual=addend, inplace=False)

    @staticmethod
    def backward(ctx: FunctionCtx, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, None]:
        x, weight = ctx.saved_tensors
        with torch.enable_grad():
            value = x.detach().requires_grad_(True)
            scale = weight.detach().requires_grad_(True)
            normalized = F.rms_norm(value.float(), scale.shape, scale, ctx.eps).to(value.dtype)
            dx, dw = torch.autograd.grad(normalized, (value, scale), grad)
        return dx, dw, grad if ctx.has_addend else None, None


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, addend: torch.Tensor | None = None) -> torch.Tensor:
    """Apply SGLang Q/K/shared RMSNorm with a native mathematical backward.

    Args:
        x: CUDA BF16 rows [rows, hidden], including noncontiguous projections.
        weight: FP32 learned scale [hidden], on the same GPU. Identity is retained.
        eps: Positive RMSNorm stabilizer.
        addend: Optional BF16 routed output with the shape/device of ``x``.
            Normalization rounds to BF16 before the FP32 addition and final cast.

    Returns:
        Fresh BF16 [rows, hidden] output. Input and addend are never mutated.
    """
    _check_rows(x, weight)
    if addend is not None and (addend.shape != x.shape or addend.dtype != x.dtype or addend.device != x.device):
        raise ValueError("Ergo SGLang RMSNorm addend must match input shape, dtype and device")
    return _RMSNorm.apply(x, weight, addend, eps)


def residual_coefficients(scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute live FP32 SGLang coefficients from the learned [hidden] scale.

    The forward reproduces SGLang's eager operation order. Backward uses the
    equivalent smooth factorization in ``_NormResidualNorm`` to avoid the unused
    exponential branch producing NaN gradients at extreme scale values.
    """
    beta = scale.sigmoid()
    alpha = torch.where(
        scale < 1.0,
        torch.sqrt(1.0 - beta * beta),
        beta * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)),
    )
    return beta, alpha


class _NormResidualNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx,
        branch: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from sglang.kernels.ops.layernorm.ergo_norm_residual import ergo_norm_residual_norm

        ctx.save_for_backward(branch, residual, weight, scale, next_weight)
        ctx.eps = eps
        beta, alpha = residual_coefficients(scale)
        return ergo_norm_residual_norm(
            branch,
            residual,
            branch_norm_weight=weight,
            branch_coefficient=beta,
            residual_coefficient=alpha,
            next_norm_weight=next_weight,
            eps=eps,
        )

    @staticmethod
    def backward(
        ctx: FunctionCtx, grad_residual: torch.Tensor, grad_next: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None]:
        with torch.enable_grad():
            branch, residual, weight, scale, next_weight = (
                tensor.detach().requires_grad_(True) for tensor in ctx.saved_tensors
            )
            beta = scale.sigmoid()
            alpha = torch.sqrt(1.0 + beta) * torch.exp(-0.5 * F.softplus(scale))
            normed = F.rms_norm(branch.float(), weight.shape, weight, ctx.eps)
            output = beta * normed + alpha * residual
            next_input = F.rms_norm(output, next_weight.shape, next_weight, ctx.eps).to(branch.dtype)
            gradients = torch.autograd.grad(
                (output, next_input),
                (branch, residual, weight, scale, next_weight),
                (grad_residual, grad_next),
            )
        return (*gradients, None)


def norm_residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Call the engine's fused branch-norm, residual blend and next-input norm.

    Args:
        branch: CUDA BF16 [rows, hidden], nonempty.
        residual: FP32 [rows, hidden] on the same GPU.
        weight: FP32 branch norm weight [hidden] on the same GPU.
        scale: FP32 trainable blend scale [hidden] on the same GPU.
        next_weight: FP32 next sublayer's norm weight [hidden] on the same GPU.
        eps: Positive RMSNorm stabilizer, shared by both normalizations.

    Returns:
        New FP32 residual and BF16 next-input rows. The caller must pass the
        second output to the next sublayer; recomputing its normalization loses
        the engine's fusion rounding. No parameter or input is mutated.
    """
    _check_rows(branch, weight)
    if branch.shape[0] == 0 or residual.shape != branch.shape:
        raise ValueError("Ergo SGLang fused residual requires nonempty matching branch/residual rows")
    for tensor, shape in ((residual, branch.shape), (scale, weight.shape), (next_weight, weight.shape)):
        if tensor.dtype != torch.float32 or tensor.device != branch.device or tensor.shape != shape:
            raise ValueError("Ergo SGLang residual, scale and next norm must have matching FP32 shapes/devices")
    return _NormResidualNorm.apply(branch, residual, weight, scale, next_weight, eps)


class _Rotary(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx, q: torch.Tensor, k: torch.Tensor, table: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from sglang.kernels.ops.attention.rope import apply_rope_with_cos_sin_cache_inplace

        ctx.save_for_backward(table, positions)
        rotated_q, rotated_k = q.clone(), k.clone()
        apply_rope_with_cos_sin_cache_inplace(rotated_q, rotated_k, table, positions, is_neox=False)
        return rotated_q, rotated_k

    @staticmethod
    def backward(
        ctx: FunctionCtx, grad_q: torch.Tensor, grad_k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        table, positions = ctx.saved_tensors
        cos, sin = table[positions].chunk(2, dim=-1)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)

        def inverse(grad: torch.Tensor) -> torch.Tensor:
            even, odd = grad.float().unflatten(-1, (-1, 2)).unbind(-1)
            return torch.stack((even * cos + odd * sin, odd * cos - even * sin), dim=-1).flatten(-2).to(grad.dtype)

        return inverse(grad_q), inverse(grad_k), None, None


def rotary(
    q: torch.Tensor, k: torch.Tensor, table: torch.Tensor, positions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply engine GPT-J RoPE to BF16 [tokens, heads, dim] Q/K on CUDA.

    ``table`` is the engine's FP32 [max_positions, dim] cosine/sine table and
    ``positions`` is a same-device integer [tokens] vector. Gradients flow to
    Q/K only: positions and the derived frequency table are fixed model state.
    Q and K may have different head counts; neither is mutated.
    """
    if q.ndim != 3 or k.ndim != 3 or q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1]:
        raise ValueError("Ergo SGLang RoPE requires Q/K [tokens, heads, dim] with matching tokens and dim")
    if not q.is_cuda or q.dtype != torch.bfloat16 or k.dtype != q.dtype or k.device != q.device:
        raise ValueError("Ergo SGLang RoPE requires same-device CUDA BF16 Q/K")
    if table.dtype != torch.float32 or table.device != q.device or table.ndim != 2 or table.shape[1] != q.shape[-1]:
        raise ValueError("Ergo SGLang RoPE requires a same-device FP32 [max_positions, dim] table")
    if (
        positions.shape != (q.shape[0],)
        or positions.device != q.device
        or positions.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Ergo SGLang RoPE positions must be same-device integer [tokens]")
    return _Rotary.apply(q, k, table, positions)


_SOURCE_HASHES: dict[str, str] = {
    "srt/models/ergo.py": "a8b06a04698e26d93d6b0c8df091624af77aa9bb62cd93a3de2ac335e81c1201",  # pragma: allowlist secret
    "srt/layers/rotary_embedding/base.py": "0d06f60df9594b9227a5cbea8fa50dcd2593cc003c686dcf4dcf9d3130cb8ce4",  # pragma: allowlist secret
    "kernels/ops/layernorm/fused_rmsnorm.py": "508c852316bf8bc093758ae3b33d53bdf957555b3ffabd2173bc578cc48a4e4f",  # pragma: allowlist secret
    "kernels/ops/layernorm/ergo_norm_residual.py": "3e5fdc2f6dc3bd7c7ab8da90c535e3834cbb59cd766316c09efdaf3b2c582052",  # pragma: allowlist secret
    "kernels/ops/attention/rope.py": "b31159b6ba527971a63ef5d59e4a42edae7a60dd1e7256fcd373c136e095b74a",  # pragma: allowlist secret
    "kernels/ops/activation/activation.py": "4cb97fde5294a5aa60fa6ddcdbfc4499789dcdc6ea4ed6fdbe6e9fa7ccf672e4",  # pragma: allowlist secret
    "kernels/ops/gemm/bf16_fp32.py": "0d8a9bf2da243963b9ce7f3c93c264962817738a6606282f7544bbc6081cfbc7",  # pragma: allowlist secret
    "kernels/ops/moe/ep_moe_kernels.py": "d90d4d943ee32bdcdf8e901edeb31c42810bfd71c0f35cd283278cb63aa5afce",  # pragma: allowlist secret
    "kernels/ops/moe/moe_fused_gate.py": "5d2c85536fdeaf24f24b0944997314fb78dac07324d8268f92a0785b9b9d8c33",  # pragma: allowlist secret
}
