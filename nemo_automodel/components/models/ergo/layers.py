# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Differentiable Ergo layers built on AutoModel attention and expert engines.

The mathematical contract was inspected in the supplied Ergo SGLang release,
revision bd598c4f927288ea5c2bb9e84359f51d9c0b5aaf,
python/sglang/srt/models/ergo.py (Apache-2.0). This implementation is independent;
inference-only coefficient caching and kernels are not reused.
Numerical policies follow SGLang's BF16 Ergo implementation at
https://github.com/sgl-project/sglang/tree/d87fc00dc1bcc9593d9221ca3283ce597e580fc4
(python/sglang/srt/models/ergo.py, Apache-2.0). Router operands are rounded to
branch precision, routing weights stay FP32, and residual coefficients follow
its piecewise formula. On CUDA, the residual product is rounded before the branch's
fused multiply/add, as in SGLang's residual kernel. Training uses native AutoModel attention and experts;
serving kernels and parallel-reduction order can still differ. The rotary
rounding follows python/sglang/kernels/ops/layernorm/fused_rmsnorm.py at the same revision.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from functools import lru_cache
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import FunctionCtx
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.attention.utils import (
    initialize_attn_module_and_func,
    postprocess_output_for_attn,
    preprocess_args_and_kwargs_for_attn,
)
from nemo_automodel.components.distributed.context_parallel.sharder import (
    contiguous_local_indices,
    gather_token_tensor_by_indices,
)
from nemo_automodel.components.distributed.context_parallel.utils import cp_dispatcher_suspended
from nemo_automodel.components.models.common import BackendConfig, initialize_linear_module
from nemo_automodel.components.models.common.lm_head import LMHead
from nemo_automodel.components.models.common.rope_triton import apply_complex_rope
from nemo_automodel.components.models.common.squared_relu import squared_relu
from nemo_automodel.components.models.ergo import kernels
from nemo_automodel.components.models.ergo.config import ErgoConfig
from nemo_automodel.components.models.ergo.rope import ErgoRotaryFrequencies
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import Gate, MoE
from nemo_automodel.components.moe.state_dict_utils import get_expert_slice_for_rank

# Registered names of modules whose parameters keep FP32 storage and precision-sensitive arithmetic under a lower-precision
# branch policy: the token table, every normalization and residual scale, the router and the per-expert output
# norm. The FSDP sidecar finds them by these names and gives the FP32 owners of a block one shared FP32 unit.
FP32_OWNER_MODULE_NAMES: frozenset[str] = frozenset(
    {
        "embed_tokens",
        "norm",
        "attention_norm",
        "q_norm",
        "k_norm",
        "post_attention_norm",
        "post_attention_residual",
        "ffn_norm",
        "gate",
        "output_transform",
        "shared_norm",
        "post_ffn_norm",
        "post_ffn_residual",
    }
)
# Registered names of the FP32 owners that keep an FSDP unit of their own instead of joining their block's group:
# the token table, which grouped with the final norm would stay gathered for the whole forward.
FP32_UNGROUPED_OWNER_NAMES: frozenset[str] = frozenset({"embed_tokens"})
# Name of the parameter-free child that marks a module as an FP32 owner when FSDP is handed that module on its
# own, without the registered name above.
FP32_OWNER_MARKER = "fp32_owner"


class ErgoTokenEmbedding(nn.Embedding):
    """FP32 token table [vocab, hidden].

    The shared FSDP flows shard the input embedding as a unit of its own and hand over the bare module, so the
    table names itself an FP32 owner with a parameter-free child. The child adds no state-dict entry.
    """

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__(vocab_size, hidden_size, dtype=torch.float32)
        self.register_module(FP32_OWNER_MARKER, nn.Identity())


def _use_kernels(fused: bool, x: torch.Tensor) -> bool:
    """Whether the Triton kernels of ``kernels.py`` take this input: requested, on CUDA, and Triton importable."""
    return fused and x.is_cuda and kernels.HAVE_TRITON


class ErgoBlend(NamedTuple):
    """The residual blend an ``ErgoRMSNorm`` applies to its normalized input.

    Attributes:
        beta: FP32 coefficient of the normalized branch, shape [hidden].
        alpha: FP32 coefficient of the residual, shape [hidden].
        residual: Residual states with the shape of the branch.
    """

    beta: torch.Tensor
    alpha: torch.Tensor
    residual: torch.Tensor


class ErgoRMSNorm(nn.Module):
    """Learned FP32 RMSNorm; callers explicitly own any branch-output cast."""

    def __init__(self, hidden_size: int, eps: float, *, fused: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.eps = eps
        # Read by the subclasses whose chains have a Triton kernel.
        self.fused = fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize [..., hidden] in FP32 and return FP32 on the input device."""
        return F.rms_norm(x.float(), self.weight.shape, self.weight.float(), self.eps)


class ErgoBranchRMSNorm(ErgoRMSNorm):
    """FP32 normalization of a branch output, which can blend its result into the residual stream."""

    def forward(self, x: torch.Tensor, blend: ErgoBlend | None = None) -> torch.Tensor:
        """Normalize in FP32, and blend the result into a residual when one is given.

        Args:
            x: Tensor of shape [..., hidden], with arbitrary leading dimensions.
            blend: Optional coefficients and residual; the residual has the shape of ``x``.

        Returns:
            FP32 tensor with the shape of ``x``: the normalized input, or with ``blend``
            ``beta * normalized + alpha * residual``.
        """
        weight = self.weight.float()
        if blend is not None and _use_kernels(self.fused, x):
            return kernels.rms_norm_residual(
                x, weight, self.eps, beta=blend.beta, alpha=blend.alpha, residual=blend.residual
            )
        normalized = F.rms_norm(x.float(), self.weight.shape, weight, self.eps)
        if blend is None:
            return normalized
        return torch.addcmul(blend.alpha * blend.residual.float(), blend.beta, normalized)


class _ResidualCoefficients(torch.autograd.Function):
    """SGLang forward coefficients with a finite analytical first derivative."""

    @staticmethod
    def forward(ctx: FunctionCtx, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate live coefficients without caching or modifying the parameter.

        Args:
            ctx: Context retaining coefficients for backward.
            scale: FP32 learned residual scale of shape [hidden].

        Returns:
            FP32 branch and residual coefficients, each of shape [hidden].
        """
        beta = scale.sigmoid()
        alpha = torch.where(
            scale < 1.0,
            torch.sqrt(1.0 - beta * beta),
            beta * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)),
        )
        ctx.save_for_backward(beta, alpha)
        return beta, alpha

    @staticmethod
    def backward(ctx: FunctionCtx, grad_beta: torch.Tensor, grad_alpha: torch.Tensor) -> tuple[torch.Tensor]:
        """Differentiate the smooth blend without the forward's unused branches.

        Args:
            ctx: Context retaining FP32 [hidden] coefficients.
            grad_beta: Upstream branch-coefficient gradient of shape [hidden].
            grad_alpha: Upstream residual-coefficient gradient of shape [hidden].

        Returns:
            FP32 scale gradient of shape [hidden]. The factorized derivative
            avoids sqrt(0) and overflow at large positive or negative scales.
        """
        beta, alpha = ctx.saved_tensors
        return (grad_beta * beta * (1.0 - beta) - grad_alpha * alpha * beta.square() / (1.0 + beta),)


class ErgoResidual(nn.Module):
    """Learned variance-preserving residual blend with stable live gradients."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))

    def forward(
        self, branch: torch.Tensor, residual: torch.Tensor, norm: ErgoBranchRMSNorm | None = None
    ) -> torch.Tensor:
        """Blend matching [..., hidden] branch/residual tensors in FP32.

        Evaluate the SGLang coefficient order with finite analytical gradients.
        Coefficients are recomputed from the live parameter on every forward.

        Args:
            branch: Tensor of shape [..., hidden], with arbitrary leading dimensions.
            residual: Tensor with the same shape as branch.
            norm: Normalization applied to ``branch`` before the blend. The norm then computes the blend
                itself, in one pass with its Triton kernels. None blends ``branch`` as given.

        Returns:
            FP32 blended tensor of shape [..., hidden].
        """
        scale = self.scale.float()
        beta, alpha = _ResidualCoefficients.apply(scale)
        if norm is not None:
            return norm(branch, ErgoBlend(beta, alpha, residual))
        return torch.addcmul(alpha * residual.float(), beta, branch.float())


def _expert_norm_core(values: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    """Normalize in FP32, then apply the expert scale before the output cast.

    Args:
        values: Expert rows of shape [routes, hidden] in the branch dtype.
        scale: FP32 scale of shape [hidden] for one expert.
        eps: Stabilizer added to the mean square.

    Returns:
        Normalized tensor of shape [routes, hidden], in the input dtype.
    """
    normalized = F.rms_norm(values.float(), (values.shape[-1],), eps=eps)
    return (normalized * scale).to(values.dtype)


@lru_cache(maxsize=1)
def _compiled_expert_norm() -> Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]:
    """Cache pure compiled math, without retaining parameters or activations."""
    return torch.compile(_expert_norm_core, fullgraph=True, dynamic=True, options={"emulate_precision_casts": True})


class ErgoExpertOutputNorm(nn.Module):
    """Per-expert FP32 scale, sharded on the same expert axis as the MLP.

    The grouped GEMM expert paths call it through ``per_expert_output`` with the row counts of the expert
    segments, which say which expert produced each row.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        eps: float,
        *,
        compile_norm: bool = False,
        fused: bool = False,
    ) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(num_experts, hidden_size, dtype=torch.float32))
        self.num_experts = num_experts
        self.eps = eps
        self.fused = fused
        self._compiled_core = _compiled_expert_norm() if compile_norm else None

    def _normalize(self, values: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Keep compiled normalization scratch operations outside SAC caching.

        Expert slicing and distributed operations stay outside this pure tensor
        core. As in Muse Spark, autograd and enclosing checkpoint recomputation
        remain active while selective-checkpoint dispatch accounting is suspended.

        Args:
            values: Rows of one expert, shape [rows, hidden], in the compute dtype.
            scale: That expert's FP32 scale, shape [hidden].

        Returns:
            Normalized rows of shape [rows, hidden] in the dtype of ``values``.
        """
        if self._compiled_core is None:
            return _expert_norm_core(values, scale, self.eps)
        from torch.utils._python_dispatch import _disable_current_modes

        with _disable_current_modes():
            return self._compiled_core(values, scale, self.eps)

    def forward(self, values: torch.Tensor, tokens_per_expert: torch.Tensor | None = None) -> torch.Tensor:
        """Apply each expert's weighted RMSNorm in the incoming compute dtype.

        Args:
            values: Tensor of shape [routes, hidden], grouped in local expert order.
            tokens_per_expert: Integer tensor of shape [local_experts], with segment lengths.

        Returns:
            Tensor of shape [routes, hidden], preserving input dtype and device.

        Raises:
            ValueError: If the expert path did not pass ``tokens_per_expert``.
        """
        if tokens_per_expert is None:
            raise ValueError("The per-expert output norm needs tokens_per_expert, which only grouped GEMM experts pass")
        local_scale, _, _ = get_expert_slice_for_rank(self.scale, self.num_experts)
        if values.shape[0] and _use_kernels(self.fused, values):
            # The kernels read the row counts on the device, so the dispatch is not synchronized here.
            return kernels.rms_norm(
                values,
                local_scale[: tokens_per_expert.numel()].float(),
                self.eps,
                out_dtype=values.dtype,
                group_sizes=tokens_per_expert,
            )
        counts = tokens_per_expert.tolist()
        # Keep one module invocation for FSDP even when ranks activate different
        # experts. Normalize in FP32 before applying each expert's FP32 scale,
        # matching the published reference without a row-expanded scale tensor.
        if values.shape[0] == 0:
            return values + (local_scale[: len(counts)].sum() * 0.0).to(values.dtype)
        outputs = [
            self._normalize(segment, local_scale[index].float())
            for index, segment in enumerate(values.split(counts))
            if counts[index]
        ]
        return torch.cat(outputs)


class ErgoComputeRMSNorm(ErgoRMSNorm):
    """Q/K and shared-expert normalization in the incoming compute dtype."""

    def forward(self, x: torch.Tensor, addend: torch.Tensor | None = None) -> torch.Tensor:
        """Upcast branch outputs before weighted RMSNorm and round the result once.

        Args:
            x: Tensor of shape [..., hidden], with arbitrary leading dimensions.
            addend: Optional tensor with the shape and dtype of ``x``, added to the normalized values in FP32.

        Returns:
            Tensor with the same shape, dtype and device as x.
        """
        weight = self.weight.float()
        if addend is None and self.fused and x.is_cuda:
            return kernels.library_rms_norm(x, weight, self.eps, out_dtype=x.dtype)
        if addend is not None and _use_kernels(self.fused, x):
            return kernels.rms_norm(x, weight, self.eps, out_dtype=x.dtype, addend=addend)
        normalized = F.rms_norm(x.float(), self.weight.shape, weight, self.eps).to(x.dtype)
        if addend is None:
            return normalized
        return (addend.float() + normalized.float()).to(x.dtype)


class ErgoDenseFFN(nn.Module):
    """Non-gated ReLU-squared FFN using the selected linear backend."""

    def __init__(
        self, hidden_size: int, inner_size: int, backend: BackendConfig, dtype: torch.dtype, *, fused: bool = False
    ) -> None:
        super().__init__()
        self.up = initialize_linear_module(backend.linear, hidden_size, inner_size, dtype=dtype)
        self.down = initialize_linear_module(backend.linear, inner_size, hidden_size, dtype=dtype)
        self.fused = fused

    def set_cp_mesh(self, cp_mesh: DeviceMesh) -> None:
        """Accept the stage's context-parallel mesh; the dense FFN has no router that needs it."""
        del cp_mesh

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return [..., hidden] after BF16/FP32 projection and ReLU² rounding."""
        del padding_mask
        up = self.up(x)
        if self.fused:
            return self.down(squared_relu(up))
        return self.down(F.relu(up.float()).square().to(up.dtype))


class _RouterProjection(torch.autograd.Function):
    """One BF16-to-FP32 forward policy with unrounded FP32 upstream gradients."""

    @staticmethod
    def forward(ctx: FunctionCtx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Project [tokens, hidden] against branch-dtype [experts, hidden] weights."""
        ctx.save_for_backward(x, weight)
        return LMHead.linear(x, weight, logits_dtype=torch.float32)

    @staticmethod
    def backward(ctx: FunctionCtx, grad: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Apply the linear VJP in FP32, then cast each operand's gradient once."""
        x, weight = ctx.saved_tensors
        with torch.autocast(device_type=x.device.type, enabled=False):
            grad_x = (grad.float() @ weight.float()).to(x.dtype) if ctx.needs_input_grad[0] else None
            grad_weight = (grad.float().t() @ x.float()).to(weight.dtype) if ctx.needs_input_grad[1] else None
        return grad_x, grad_weight


class ErgoGate(Gate):
    """FP32 router state and routing weights with branch-dtype GEMM operands.

    Shared Gate owns selection, replay, load tracking and auxiliary losses. Only
    the projection differs from its default policy.
    """

    def _compute_router_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Accumulate branch-rounded operands into FP32 router logits.

        Args:
            x: Local token states of shape [tokens, hidden], in the branch dtype.

        Returns:
            FP32 logits of shape [tokens, experts]. The FP32 master weight is
            unchanged; its cast remains differentiable during training.
        """
        weight = self.weight.to(x.dtype)
        # LMHead's custom backward rounds the incoming gradient before its GEMM.
        # Keep its serving-style forward but differentiate the branch-rounded
        # operands using FP32 upstream gradients, including during training.
        return _RouterProjection.apply(x, weight)


class ErgoMoE(MoE):
    """Common routed experts plus independently normalized shared ReLU² FFN.

    ErgoGate retains shared routing features with SGLang operand precision:
    corrected sigmoid scores select experts; normalized uncorrected scores weight them.
    """

    # Set once ``__init__`` has attached the per-expert output norm to the expert module.
    _expert_norm_attached: bool = False

    def __init__(self, config: ErgoConfig, moe_config: MoEConfig, backend: BackendConfig) -> None:
        backend = replace(backend, gate_precision=torch.float32)
        # Only the grouped GEMM expert paths call the per-expert output norm. The per-expert loop
        # (experts: torch) would skip it, and with an EP dispatcher that setting selects TE experts.
        if backend.experts not in ("torch_mm", "gmm") or backend.dispatcher not in ("torch", "deepep", "hybridep"):
            raise ValueError(
                f"Ergo requires grouped GEMM experts (experts: torch_mm or gmm) with the torch, deepep or hybridep "
                f"dispatcher, got experts: {backend.experts} and dispatcher: {backend.dispatcher}"
            )
        # The per-expert output norm reads its segments from the dispatched row counts, which a
        # capacity-padded buffer does not sum to. A balanced gate (performance runs) keeps exact counts.
        if backend.dispatcher_capacity_factor is not None:
            raise ValueError("Ergo does not support capacity-padded dispatch")
        super().__init__(moe_config, backend)
        if not backend.fake_balanced_gate:
            gate = ErgoGate(moe_config, gate_precision=torch.float32)
            gate.use_routing_core = self.gate.use_routing_core
            self.gate = gate
        # Benchmark static routing replays one dispatch for every microbatch, which needs the same rows each
        # time: packed padding is routed like any other token and stays excluded by the loss mask.
        self.route_padding = backend.benchmark_static_routing
        fused = config.elementwise_backend == "fused"
        self.experts.output_transform = ErgoExpertOutputNorm(
            config.num_experts,
            config.hidden_size,
            config.rms_norm_eps,
            compile_norm=backend.compile_norm,
            fused=fused,
        )
        self._expert_norm_attached = True
        self.shared = ErgoDenseFFN(
            config.hidden_size, config.shared_intermediate_size, backend, moe_config.dtype, fused=fused
        )
        self.shared_norm = ErgoComputeRMSNorm(config.hidden_size, config.rms_norm_eps, fused=fused)

    def set_cp_mesh(self, cp_mesh: DeviceMesh) -> None:
        """Bind the stage's context-parallel mesh, which the router passes to the shared gate."""
        self.cp_mesh = cp_mesh

    def __setattr__(self, name: str, value: torch.Tensor | nn.Module | None) -> None:
        """Keep the output norm with the experts when LoRA replaces the expert module, and freeze it."""
        if name != "experts" or not self._expert_norm_attached:
            super().__setattr__(name, value)
            return
        norm = self.experts.output_transform
        super().__setattr__(name, value)
        self.experts.output_transform = norm.requires_grad_(False)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Normalize routes before weighted reduction; add normalized shared rows.

        Args:
            x: Branch input of shape [..., hidden], e.g. [batch, sequence, hidden], in the compute dtype.
            padding_mask: Optional boolean padding flags with the leading shape of ``x``; padded tokens are not
                routed, except under benchmark static routing.

        Returns:
            Tensor with the shape and dtype of ``x``: the routed experts' weighted sum plus the normalized shared
            expert, each in the dtype of ``x``, added in FP32.
        """
        flat = x.reshape(-1, self.dim)
        valid = torch.ones(flat.shape[0], device=x.device, dtype=torch.bool)
        if padding_mask is not None and not self.route_padding:
            valid = ~padding_mask.reshape(-1).bool()
        weights, indices, _ = self.gate(flat, valid, self.cp_mesh)
        routed = self.experts(flat, valid, weights, indices, per_expert_output=self.experts.output_transform)
        # The shared expert remains defined for padding rows; the shared loss
        # mask excludes those rows and attention cannot consume padding keys.
        return self.shared_norm(self.shared(flat), routed).reshape(x.shape)


class ErgoAttention(nn.Module):
    """GQA with Q/K norm, local interleaved RoPE and every-fourth global NoPE."""

    def __init__(
        self,
        config: ErgoConfig,
        layer_id: int,
        backend: BackendConfig,
        dtype: torch.dtype,
        *,
        rotary_frequencies: ErgoRotaryFrequencies | None = None,
    ) -> None:
        super().__init__()
        if backend.attn not in ("sdpa", "te", "fa4", "magi"):
            raise ValueError("Ergo attention supports sdpa, te, fa4 and magi backends")
        self.config = config
        self.rotary_frequencies = (
            rotary_frequencies if rotary_frequencies is not None else ErgoRotaryFrequencies(config)
        )
        self.backend = backend
        self.cp_mesh: DeviceMesh | None = None
        self.is_local = (layer_id + 1) % config.global_attention_every_n_layers != 0
        # TE accepts inclusive past distance; the shared FA4 adapter accepts
        # token count and subtracts one before calling the kernel.
        left_window = config.local_attention_window - (1 if backend.attn == "te" else 0)
        self.window_size = (left_window, 0) if self.is_local else (-1, 0)
        self.scaling = config.head_dim**-0.5
        if not self.is_local and config.global_attention_scale is not None:
            self.scaling *= config.global_attention_scale
        self.widths = (config.num_attention_heads * config.head_dim,) + (
            config.num_key_value_heads * config.head_dim,
        ) * 2
        self.wqkv = initialize_linear_module(backend.linear, config.hidden_size, sum(self.widths), dtype=dtype)
        self.wo = initialize_linear_module(backend.linear, self.widths[0], config.hidden_size, dtype=dtype)
        fused = config.elementwise_backend == "fused"
        self.q_norm = ErgoComputeRMSNorm(config.head_dim, config.rms_norm_eps, fused=fused)
        self.k_norm = ErgoComputeRMSNorm(config.head_dim, config.rms_norm_eps, fused=fused)
        # Magi attends through the plan that magi_cp.py prepares for every packed microbatch.
        if backend.attn != "magi":
            self.attn_module, self.attn_func = initialize_attn_module_and_func(
                backend.attn,
                config.num_attention_heads,
                config.head_dim,
                config.head_dim,
                self.scaling,
                num_gqa_groups=config.num_key_value_heads,
            )

    def setup_cp_attention(self, cp_mesh: DeviceMesh) -> None:
        """Bind a stage-local CP group through the shared MoE attention contract."""
        if self.backend.attn not in ("sdpa", "te", "magi"):
            raise ValueError("Ergo context parallelism requires SDPA, TE or Magi attention")
        self.cp_mesh = cp_mesh
        if self.backend.attn == "te":
            group = cp_mesh.get_group()
            self.attn_module.set_context_parallel_group(
                group,
                torch.distributed.get_process_group_ranks(group),
                torch.cuda.Stream(),
                # TE's P2P partial-output rounding perturbs Ergo's sensitive
                # expert selection. Native KV AllGather keeps each query's
                # attention reduction intact for both local and global layers.
                cp_comm_type="all_gather",
            )

    def _rotate(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Rotate adjacent pairs with the rounding policy used by the branch kernels.

        Args:
            x: Queries or keys [batch, sequence, heads, channels] or
                [tokens, heads, channels], on the same device as positions.
            positions: Integer IDs [batch, sequence] or [tokens].

        Returns:
            Rotated queries or keys with the input shape, dtype and device.
        """
        frequencies = self.rotary_frequencies(positions)
        fuse = _use_kernels(self.config.elementwise_backend != "torch", x)
        if self.backend.rope == "triton":
            # The shared kernel takes [batch, sequence, heads, channels]; packed THD tokens form one batch.
            if x.ndim == 3:
                return apply_complex_rope(x.unsqueeze(0), frequencies.unsqueeze(0), fuse_multiply_add=fuse).squeeze(0)
            return apply_complex_rope(x, frequencies, fuse_multiply_add=fuse)
        even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        cos, sin = frequencies.real.unsqueeze(-2), frequencies.imag.unsqueeze(-2)
        # SGLang rounds the sine product first, then fuses the cosine product
        # with the sum on CUDA. Keep the FP32 round before the branch cast.
        if fuse:
            real = torch.addcmul(-(odd * sin), even, cos)
            imag = torch.addcmul(even * sin, odd, cos)
        else:
            real = even * cos - odd * sin
            imag = odd * cos + even * sin
        return torch.stack((real, imag), dim=-1).flatten(-2).to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **attn_kwargs: Any,
    ) -> torch.Tensor:
        """Attend local queries to global keys, preserving document boundaries.

        Args:
            x: Branch states [batch, local_sequence, hidden], or native THD
                [tokens, hidden]. SDPA CP shards contiguous sequence intervals.
            positions: RoPE positions matching the local token axes.
            attention_mask: Document IDs [batch, local_sequence], zero for
                padding. Without CP, also accepts a boolean allow-mask
                [batch, 1, sequence, sequence].
            **attn_kwargs: Backend-specific packed attention metadata. Magi reads
                ``ergo_magi_plan``, the microbatch's ``ErgoMagiPlan``.

        Returns:
            Attention output with x's shape and dtype. Differentiable CP key
            transport sums remote-query gradients back to their token owners.
        """
        q, k, v = self.wqkv(x).split(self.widths, dim=-1)
        q = q.reshape(*x.shape[:-1], self.config.num_attention_heads, self.config.head_dim)
        k = k.reshape(*x.shape[:-1], self.config.num_key_value_heads, self.config.head_dim)
        v = v.reshape_as(k)
        q, k = self.q_norm(q).to(q.dtype), self.k_norm(k).to(k.dtype)
        if self.is_local:
            q, k = self._rotate(q, positions), self._rotate(k, positions)
        if self.backend.attn == "magi":
            plan = attn_kwargs.get("ergo_magi_plan")
            if x.ndim != 2 or plan is None:
                raise ValueError("Ergo Magi attention requires packed THD inputs prepared by the model's CP sharder")
            window = self.config.local_attention_window if self.is_local else 0
            out = plan.attention(q, k, v, window=window, scale=self.scaling)
        elif self.backend.attn == "sdpa":
            if x.ndim != 3:
                raise ValueError("Ergo SDPA is the BSHD oracle; native THD requires TE, FA4 or Magi")
            seq = x.shape[-2]
            index = torch.arange(seq, device=x.device)
            key_index = index
            key_docs = attention_mask
            if self.cp_mesh is not None and self.cp_mesh.size() > 1:
                if attention_mask is not None and attention_mask.ndim != 2:
                    raise ValueError("Ergo SDPA CP requires document IDs [batch, local_sequence]")
                full_seq = seq * self.cp_mesh.size()
                index = contiguous_local_indices(self.cp_mesh, full_seq, device=x.device)
                key_index = torch.arange(full_seq, device=x.device)
                kv = gather_token_tensor_by_indices(self.cp_mesh, torch.stack((k, v), dim=2), index)
                k, v = kv.unbind(dim=2)
                if attention_mask is not None:
                    key_docs = gather_token_tensor_by_indices(self.cp_mesh, attention_mask, index)
            distance = index[:, None] - key_index[None, :]
            mask = distance >= 0
            if self.is_local:
                mask = mask & (distance < self.config.local_attention_window)
            mask = mask[None, None]
            if attention_mask is not None:
                if attention_mask.ndim == 2:
                    docs = attention_mask
                    mask = mask & (docs[:, None, :, None] == key_docs[:, None, None, :])
                    mask = mask & (key_docs[:, None, None, :] > 0)
                elif attention_mask.ndim == 4 and attention_mask.dtype == torch.bool:
                    mask = mask & attention_mask
                else:
                    raise ValueError("Ergo expects document IDs [B,S] or a boolean allow-mask [B,1,S,S]")
            out = self.attn_func(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, is_causal=False
            )
            out = out.transpose(1, 2)
        else:
            if self.backend.attn == "te" and attention_mask is not None and attention_mask.ndim == 2:
                if torch.any(attention_mask > 1):
                    raise ValueError("Packed Ergo TE attention requires THD document boundaries, not document IDs")
            q, k, v, kwargs = preprocess_args_and_kwargs_for_attn(
                q, k, v, attention_mask, self.backend.attn, window_size=self.window_size, **attn_kwargs
            )
            # TE owns CP communication; the shared batch context only shards
            # auxiliary streams and must not install a second SDPA transport.
            with cp_dispatcher_suspended(self.cp_mesh):
                out = self.attn_func(q, k, v, **kwargs)
            out = postprocess_output_for_attn(out, self.backend.attn)
        return self.wo(out.reshape(*x.shape[:-1], self.widths[0]))


class ErgoBlock(nn.Module):
    """One FP32 residual block with explicitly rounded branch computation."""

    def __init__(
        self,
        config: ErgoConfig,
        layer_id: int,
        backend: BackendConfig,
        dtype: torch.dtype,
        *,
        rotary_frequencies: ErgoRotaryFrequencies | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_id
        self._compile_expert_norm = backend.compile_norm and layer_id >= config.num_dense_blocks
        self.compute_dtype = dtype
        fused = config.elementwise_backend == "fused"
        fuse_residual = config.elementwise_backend != "torch"
        self.attention_norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = ErgoAttention(config, layer_id, backend, dtype, rotary_frequencies=rotary_frequencies)
        self.post_attention_norm = ErgoBranchRMSNorm(config.hidden_size, config.rms_norm_eps, fused=fuse_residual)
        self.post_attention_residual = ErgoResidual(config.hidden_size)
        self.ffn_norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.feed_forward = (
            ErgoDenseFFN(config.hidden_size, config.first_dense_intermediate_size, backend, dtype, fused=fused)
            if layer_id < config.num_dense_blocks
            else ErgoMoE(config, config.build_moe_config(dtype), backend)
        )
        self.post_ffn_norm = ErgoBranchRMSNorm(config.hidden_size, config.rms_norm_eps, fused=fuse_residual)
        self.post_ffn_residual = ErgoResidual(config.hidden_size)

    def nemo_checkpoint_context_fn(
        self,
        context_fn: Callable[[], tuple[AbstractContextManager, AbstractContextManager]] | None,
    ) -> Callable[[], tuple[AbstractContextManager, AbstractContextManager]] | None:
        """Preserve the caller's compilation budget on checkpoint worker threads.

        Args:
            context_fn: Existing forward/recompute context factory, if present.

        Returns:
            Composed contexts retaining the caller's Dynamo limits, following
            Muse Spark's checkpoint hook. Eager blocks retain their factory.
        """
        if not self._compile_expert_norm:
            return context_fn
        cache_limit = torch._dynamo.config.cache_size_limit
        accumulated_limit = torch._dynamo.config.accumulated_cache_size_limit

        @contextmanager
        def with_compile_budget(context: AbstractContextManager) -> Iterator[None]:
            with (
                context,
                torch._dynamo.config.patch(
                    cache_size_limit=cache_limit,
                    accumulated_cache_size_limit=accumulated_limit,
                ),
            ):
                yield

        def checkpoint_contexts() -> tuple[AbstractContextManager, AbstractContextManager]:
            forward, recompute = context_fn() if context_fn is not None else (nullcontext(), nullcontext())
            return with_compile_budget(forward), with_compile_budget(recompute)

        return checkpoint_contexts

    @property
    def mlp(self) -> ErgoDenseFFN | ErgoMoE:
        """Expose the checkpoint-named FFN to shared EP/FSDP discovery."""
        return self.feed_forward

    @property
    def self_attn(self) -> ErgoAttention:
        """Expose the checkpoint-named attention to shared CP discovery."""
        return self.attention

    @property
    def layer_type(self) -> str:
        """Select window-compatible TE transport in the shared MoE parallelizer."""
        return "sliding_attention" if self.attention.is_local else "full_attention"

    def forward(
        self,
        residual: torch.Tensor,
        positions: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        **attn_kwargs: Any,
    ) -> torch.Tensor:
        """Return FP32 residual states with unchanged token shape and ownership.

        Args:
            residual: FP32 residual states [batch, sequence, hidden] (the CP-local sequence under context
                parallelism), or [tokens, hidden] for native THD inputs.
            positions: Integer RoPE positions with the leading shape of ``residual``.
            attention_mask: Optional document IDs [batch, sequence], zero for padding, or a boolean allow-mask
                [batch, 1, sequence, sequence]; see ``ErgoAttention.forward``.
            padding_mask: Optional boolean padding flags with the leading shape of ``residual``.
            **attn_kwargs: Backend-specific packed attention metadata, passed to the attention.

        Returns:
            FP32 residual states with the shape of ``residual``.
        """
        attention = self.attention(
            self.attention_norm(residual).to(self.compute_dtype), positions, attention_mask, **attn_kwargs
        )
        residual = self.post_attention_residual(attention, residual, self.post_attention_norm)
        ffn = self.feed_forward(self.ffn_norm(residual).to(self.compute_dtype), padding_mask)
        return self.post_ffn_residual(ffn, residual, self.post_ffn_norm)
