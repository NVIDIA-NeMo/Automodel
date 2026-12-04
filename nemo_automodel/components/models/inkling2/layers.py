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

"""Differentiable Inkling2 primitives and the common MoE integration."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import TypeAlias, cast

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.nn import functional as F

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.lm_head import LMHead
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.experts import GroupedExperts, GroupedExpertsDeepEP
from nemo_automodel.components.moe.layers import Gate, MoE

from .config import Inkling2TextConfig
from .context_parallel import convolution_history


@dataclass(frozen=True)
class ResidualState:
    """Immutable depth state; every tensor has shape [batch, sequence, hidden].

    Attributes:
        blocks: Completed depth blocks, including the initial embedding block.
        partial: Current incomplete block. Neither field is detached or mutated.
    """

    blocks: tuple[torch.Tensor, ...]
    partial: torch.Tensor


def residual_mix(state: ResidualState, queries: torch.Tensor, *, normalize_values: bool) -> torch.Tensor:
    """Mix depth sources independently at each token in FP32.

    Args:
        state: Completed blocks and partial, each [batch, sequence, hidden].
        queries: Tensor of shape [queries, hidden], with one or three pseudo-queries.
        normalize_values: Normalize values as well as scoring keys.

    Returns:
        Tensor of shape [queries, batch, sequence, hidden], without mutating state.
    """
    values = torch.stack((*state.blocks, state.partial)).float()
    normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
    scores = torch.einsum("nbtd,qd->qbtn", normalized, queries.float()) * queries.shape[-1] ** -0.5
    weights = scores.softmax(-1)
    return torch.einsum("qbtn,nbtd->qbtd", weights, normalized if normalize_values else values)


class ResidualQuery(nn.Module):
    """Callable FP32 owner for one set of depth-mixture queries."""

    def __init__(self, hidden_size: int, count: int, *, normalize_values: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(count, hidden_size, dtype=torch.float32))
        self.normalize_values = normalize_values

    def forward(self, state: ResidualState) -> torch.Tensor:
        """Mix immutable depth state.

        Args:
            state: Completed and partial blocks, each [batch, sequence, hidden].

        Returns:
            FP32 tensor of shape [queries, batch, sequence, hidden].
        """
        return residual_mix(state, self.weight, normalize_values=self.normalize_values)


class MessageQueries(nn.Module):
    """FP32 owner of the cross-pass message queries, two per loop core layer."""

    def __init__(self, hidden_size: int, core_layers: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2 * core_layers, hidden_size, dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        """Return a copy of the queries.

        Returns:
            FP32 tensor of shape [2 * core_layers, hidden]. Layers read it after FSDP
            has resharded the parameter, so it does not alias the parameter storage.
        """
        return self.weight.clone()


class MessageController(nn.Module):
    """Low-rank gate that mixes a message from the previous pass into one layer input."""

    def __init__(self, hidden_size: int, rank: int, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.down_weight = nn.Parameter(torch.empty(rank, 2 * hidden_size, dtype=dtype))
        self.gain_weight = nn.Parameter(torch.empty(hidden_size, rank, dtype=dtype))
        self.forget_weight = nn.Parameter(torch.empty(hidden_size, rank, dtype=dtype))

    @torch.no_grad()
    def reset_parameters(self, init_std: float) -> None:
        """Initialize the three projections without checkpoint data."""
        for weight in (self.down_weight, self.gain_weight, self.forget_weight):
            nn.init.normal_(weight, std=init_std)

    def forward(self, destination: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        """Keep part of the destination and add part of the message, per channel and token.

        Args:
            destination: FP32 layer input of shape [batch, sequence, hidden].
            message: FP32 message of shape [batch, sequence, hidden].

        Returns:
            FP32 tensor of shape [batch, sequence, hidden]. The inputs are unchanged.
        """
        normalized = torch.cat(
            [value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6) for value in (destination, message)],
            dim=-1,
        )
        hidden = F.linear(normalized.to(self.down_weight.dtype), self.down_weight).float()
        gain = torch.tanh(F.linear(hidden, self.gain_weight.float()))
        forget = torch.tanh(F.linear(hidden, self.forget_weight.float()))
        return (1 - forget) * destination + gain * message


def capped_swiglu(
    gate_up: torch.Tensor,
    weights: torch.Tensor,
    *,
    gate_softcap: float,
    up_softcap: float,
) -> torch.Tensor:
    """Apply the interleaved capped activation, with routing before the down GEMM.

    Args:
        gate_up: Tensor of shape [tokens, 2 * intermediate], interleaved gate/up.
        weights: Tensor of shape [tokens, 1], containing selected expert weights.
        gate_softcap: Positive gate tanh cap; sigmoid still receives the raw gate.
        up_softcap: Positive up tanh cap.

    Returns:
        Tensor of shape [tokens, intermediate], in gate_up's dtype.
    """
    gate = gate_up[..., 0::2].float()
    up = gate_up[..., 1::2].float()
    result = gate_softcap * torch.tanh(gate / gate_softcap) * torch.sigmoid(gate)
    result = result * (up_softcap * torch.tanh(up / up_softcap)) * weights.float()
    return result.to(gate_up.dtype)


MoEOverrideValue: TypeAlias = bool | int | float | str | torch.dtype | None


def _validate_moe_config(config: Inkling2TextConfig, moe_config: MoEConfig) -> None:
    """Reject MoE configurations incompatible with Inkling2's layout, checkpointing, or FP32 router contract."""
    if (
        moe_config.dim != config.hidden_size
        or moe_config.moe_inter_dim != config.intermediate_size
        or moe_config.n_routed_experts != config.n_routed_experts
        or moe_config.n_activated_experts != config.num_experts_per_tok
    ):
        raise ValueError(
            "Inkling2 MoEConfig dimensions must match text_config "
            f"(dim={config.hidden_size}, moe_inter_dim={config.intermediate_size}, "
            f"n_routed_experts={config.n_routed_experts}, n_activated_experts={config.num_experts_per_tok})"
        )
    if (
        moe_config.n_shared_experts != 0
        or moe_config.router_bias
        or moe_config.expert_bias
        or moe_config.moe_latent_size is not None
        or moe_config.layer_configs is not None
    ):
        raise ValueError(
            "Inkling2 MoE does not support shared experts, router/expert biases, latent projections, "
            "or per-layer MoE configs"
        )
    if moe_config.dtype not in (torch.float32, torch.bfloat16) or moe_config.gate_dtype != torch.float32:
        raise ValueError("Inkling2 MoE requires float32/bfloat16 compute dtype and float32 gate_dtype")
    if (
        moe_config.expert_activation != MoEConfig.expert_activation
        or moe_config.activation_alpha != MoEConfig.activation_alpha
        or moe_config.activation_limit != MoEConfig.activation_limit
        or moe_config.swiglu_limit != MoEConfig.swiglu_limit
        or moe_config.swiglu_clamp_after_activation != MoEConfig.swiglu_clamp_after_activation
        or moe_config.shared_expert_gate != MoEConfig.shared_expert_gate
        or moe_config.shared_expert_inter_dim != MoEConfig.shared_expert_inter_dim
        or moe_config.shared_expert_activation != MoEConfig.shared_expert_activation
        or moe_config.inter_dim != config.intermediate_size
        or moe_config.force_e_score_correction_bias != config.use_gate_bias
        or not moe_config.router_weights_fp32
    ):
        raise ValueError(
            "Inkling2 experts always run the model's capped SwiGLU with FP32 routing weights, no shared "
            "experts, inter_dim=intermediate_size and the gate bias of use_gate_bias; leave "
            "expert_activation, activation_alpha, activation_limit, swiglu_limit, "
            "swiglu_clamp_after_activation, shared_expert_*, inter_dim, force_e_score_correction_bias and "
            "router_weights_fp32 at those values"
        )


class Inkling2MoE(MoE):
    """Common Gate/GroupedExperts with Inkling2's activation callable."""

    @staticmethod
    def default_moe_config(
        config: Inkling2TextConfig,
        *,
        dtype: torch.dtype,
        moe_overrides: Mapping[str, MoEOverrideValue] | None = None,
    ) -> MoEConfig:
        """Build Inkling2's default MoE configuration with optional field overrides.

        Args:
            config: Inkling2 text configuration supplying expert dimensions and router defaults.
            dtype: Compute dtype for expert parameters (``torch.float32`` or ``torch.bfloat16``).
            moe_overrides: Optional ``MoEConfig`` field overrides merged on top of Inkling2's
                defaults (for example ``{"enable_routing_replay": True}``).

        Returns:
            A validated ``MoEConfig`` matching Inkling2's structural and precision contracts.
        """
        moe_config = MoEConfig(
            dim=config.hidden_size,
            inter_dim=config.intermediate_size,
            moe_inter_dim=config.intermediate_size,
            n_routed_experts=config.n_routed_experts,
            n_shared_experts=0,
            n_activated_experts=config.num_experts_per_tok,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=True,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="sigmoid",
            route_scale=config.route_scale,
            norm_topk_prob=True,
            router_weights_fp32=True,
            gate_dtype=torch.float32,
            dtype=dtype,
            force_e_score_correction_bias=config.use_gate_bias,
            apply_router_weight_after_down=False,
        )
        if moe_overrides:
            moe_config = replace(moe_config, **moe_overrides)
        _validate_moe_config(config, moe_config)
        return moe_config

    def __init__(
        self,
        config: Inkling2TextConfig,
        backend: BackendConfig,
        *,
        dtype: torch.dtype,
        moe_config: MoEConfig | None = None,
    ) -> None:
        resolved_moe_config = self.default_moe_config(config, dtype=dtype) if moe_config is None else moe_config
        _validate_moe_config(config, resolved_moe_config)
        super().__init__(resolved_moe_config, backend)
        self.moe_config = resolved_moe_config
        activation = partial(
            capped_swiglu,
            gate_softcap=config.mlp_gate_softcap,
            up_softcap=config.mlp_up_softcap,
        )
        # The shared factory uses different activation hooks for HybridEP and
        # ordinary grouped experts (including the world-size-one fallback).
        if isinstance(self.experts, GroupedExpertsDeepEP):
            self.experts.expert_activation = activation
        else:
            cast(GroupedExperts, self.experts).expert_activation_grouped = activation

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        cp_mesh: DeviceMesh | None = None,
        *,
        visit: int = 0,
    ) -> torch.Tensor:
        """Route tokens through Inkling2's experts for the given loop visit.

        Args:
            x: Tensor of shape [..., hidden], with arbitrary leading dimensions.
            padding_mask: Optional boolean tensor matching ``x.shape[:-1]`` where true
                entries mark padded positions.
            cp_mesh: Optional context-parallel mesh used by the router.
            visit: Zero-based run index of this layer in the current forward pass (loop
                pass index for a core layer). Stored on ``self.gate.router_replay`` inside
                this call so submodule activation checkpointing repeats the assignment on
                backward recomputation.

        Returns:
            Tensor of shape [..., hidden] with the same shape and dtype as ``x``.
        """
        if isinstance(self.gate, Gate) and self.gate.router_replay is not None:
            # Bound to the MoE call so submodule checkpointing (wrapping layer.mlp)
            # as well as whole-layer checkpointing sees the same visit on recompute.
            self.gate.router_replay.visit = visit
        return super().forward(x, padding_mask=padding_mask, cp_mesh=cp_mesh)


class Inkling2LMHead(LMHead):
    """Bias-free FP32 output projection that owns the logit softcap and padded-vocabulary mask."""

    def __init__(self, config: Inkling2TextConfig, *, dtype: torch.dtype, logits_dtype: torch.dtype) -> None:
        """Create the [vocab, hidden] head with ``config``'s softcap and usable vocabulary.

        Args:
            config: Text configuration with the hidden and vocabulary sizes, the logit softcap and the usable
                (unpadded) vocabulary size.
            dtype: Dtype of the weight.
            logits_dtype: Dtype of the logits; the projection, softcap and mask run in FP32 before the cast.
        """
        super().__init__(
            config.hidden_size,
            config.vocab_size,
            dtype=dtype,
            logits_dtype=logits_dtype,
            logit_softcapping=config.final_logit_softcapping,
        )
        self.unpadded_vocab_size = config.unpadded_vocab_size

    def project(self, input: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Project FP32 copies of the hidden states with a supplied vocabulary weight.

        Args:
            input: Tensor of shape [..., hidden], with arbitrary leading dimensions, in any floating dtype.
            weight: Tensor of shape [vocab, hidden] on input's device: the head's own weight, or the weight a
                chunked loss gathered. A column-parallel DTensor uses Shard(0), with input replicated on its mesh.

        Returns:
            Logits of shape [..., vocab] in ``logits_dtype``, with the head's softcap applied and negative infinity
            in the padded vocabulary rows from ``unpadded_vocab_size`` on. Inputs are not mutated.
        """
        logits = super().project(input.float(), weight.float())
        padded = torch.arange(logits.shape[-1], device=logits.device) >= self.unpadded_vocab_size
        return logits.masked_fill(padded, float("-inf"))


class ShortConvolution(nn.Module):
    """Causal width-W convolution with static or token-generated per-head taps."""

    def __init__(
        self,
        channels: int,
        width: int,
        *,
        dtype: torch.dtype,
        dynamic_input_size: int = 0,
        heads: int = 1,
    ) -> None:
        super().__init__()
        self.channels, self.width, self.heads = channels, width, heads
        self.cp_mesh: DeviceMesh | None = None
        if channels % heads:
            raise ValueError("Short convolution heads must divide channels")
        if dynamic_input_size:
            self.weight = None
            self.static_w = nn.Parameter(torch.zeros(width, channels, dtype=dtype))
            self.weight_proj = nn.Linear(dynamic_input_size, heads * width, bias=False, dtype=dtype)
        else:
            # Static taps follow conv1d order: oldest first, current position last.
            self.weight = nn.Parameter(torch.zeros(channels, 1, width, dtype=dtype))
            self.static_w = None
            self.weight_proj = None

    @torch.no_grad()
    def reset_parameters(self, init_std: float) -> None:
        """Initialize every static and dynamic coefficient without checkpoint data."""
        if self.weight_proj is None:
            assert self.weight is not None
            nn.init.normal_(self.weight, std=init_std)
        else:
            assert self.static_w is not None
            nn.init.normal_(self.static_w, std=init_std)
            nn.init.normal_(self.weight_proj.weight, std=init_std)

    def forward(
        self,
        x: torch.Tensor,
        valid: torch.Tensor,
        *,
        dynamic_input: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply convolution with exchanged CP history, zero document history and masked padding.

        Args:
            x: Tensor of shape [batch, sequence, channels].
            valid: Boolean tensor of shape [batch, sequence], true for real tokens.
            dynamic_input: Tensor of shape [batch, sequence, hidden] for dynamic taps.
            positions: Logical document positions [batch, sequence], including CP offsets.
                Taps cannot read before the current document start.

        Returns:
            Tensor of shape [batch, sequence, channels], in x's dtype; padding is zero.
        """
        masked = x * valid.unsqueeze(-1)
        history = convolution_history(masked.float(), self.cp_mesh, self.width)
        if self.weight_proj is None:
            assert self.weight is not None
            if dynamic_input is not None:
                raise ValueError("Static convolution does not accept dynamic_input")
            if positions is None:
                filtered = F.conv1d(
                    history.transpose(1, 2),
                    self.weight.float(),
                    groups=self.channels,
                ).transpose(1, 2)
            else:
                # One grouped convolution keeps accumulation and its backward in
                # FP32 while suppressing taps before each document's first token.
                windows = history.unfold(1, self.width, 1)
                lags = torch.arange(self.width - 1, -1, -1, device=x.device)
                windows = windows * (positions[..., None] >= lags)[:, :, None, :]
                filtered = F.conv1d(windows.flatten(0, 1), self.weight.float(), groups=self.channels)
                filtered = filtered.reshape_as(masked)
            scale = (self.width + 1) ** -0.5
        else:
            assert self.static_w is not None
            if dynamic_input is None:
                raise ValueError("Dynamic convolution requires dynamic_input")
            batch, sequence, _ = x.shape
            # Dynamic taps are lag-indexed: current position first.
            generated = self.weight_proj(dynamic_input).float().view(batch, sequence, self.heads, self.width)
            filtered = torch.zeros_like(masked, dtype=torch.float32)
            for lag in range(self.width):
                lagged = history[:, self.width - 1 - lag : self.width - 1 - lag + sequence]
                if positions is not None:
                    lagged = lagged * (positions >= lag).unsqueeze(-1)
                tap = self.static_w[lag].float().view(self.heads, -1)
                weighted = lagged.view(batch, sequence, self.heads, -1) * (tap + generated[..., lag, None])
                filtered = filtered + weighted.reshape_as(filtered)
            scale = (2 * self.width + 1) ** -0.5
        return ((masked.float() + filtered) * scale).to(x.dtype) * valid.unsqueeze(-1)


class L2Clip(nn.Module):
    """Per-head L2 clipping, optionally preceded by learned per-channel scales."""

    def __init__(self, heads: int, width: int, threshold: float, *, learned_scale: bool) -> None:
        super().__init__()
        self.threshold = threshold
        self.scale = nn.Parameter(torch.ones(heads, width, dtype=torch.float32)) if learned_scale else None

    def forward(self, x: torch.Tensor, *, tau: torch.Tensor | None = None) -> torch.Tensor:
        """Clip head vectors, then apply optional length scaling.

        Args:
            x: Tensor of shape [batch, sequence, heads, head_dim].
            tau: Optional FP32 tensor of shape [batch, sequence], applied after clipping.

        Returns:
            Tensor of shape [batch, sequence, heads, head_dim], in x's dtype.
        """
        value = x.float() if self.scale is None else x.float() * self.scale.float()
        factor = (self.threshold / (torch.linalg.vector_norm(value, dim=-1, keepdim=True) + 1e-6)).clamp(max=1)
        result = (value * factor).to(x.dtype)
        if tau is not None:
            result = (result.float() * tau[..., None, None]).to(x.dtype)
        return result
