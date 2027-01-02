# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""River-1 latent routed and shared feed-forward layers.

Architecture reference (modeling_river1.py)
https://huggingface.co/riverai-org/River-1-Base/tree/ddbd2d063c14c2d8f905eba3088f02e3214776cc
River-1 Open Model License Agreement, Copyright © River AI Inc.
"""

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import MoE
from nemo_automodel.components.moe.router_replay import RouterReplay, replay_and_gather

from . import fused
from .backend import is_fused
from .config import River1Config
from .layers import River1MHC, River1NormGate, River1RMSNorm, gated_norm


def river_moe_config(config: River1Config, *, fused_weighting: bool = False) -> MoEConfig:
    """Translate the released latent widths and routing semantics into native MoE settings."""
    return MoEConfig(
        dim=config.hidden_size,
        inter_dim=config.shared_expert_intermediate_size,
        moe_inter_dim=config.expert_intermediate_size,
        moe_latent_size=config.latent_dim,
        n_routed_experts=config.num_experts,
        n_activated_experts=config.num_experts_per_token,
        n_shared_experts=config.num_shared_experts,
        shared_expert_inter_dim=config.shared_expert_intermediate_size,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="sigmoid",
        norm_topk_prob=True,
        route_scale=config.router_combine_sum,
        # Bias-free SwiGLU is linear in the down projection, so weighting inside the activation is equivalent.
        apply_router_weight_after_down=not fused_weighting,
        enable_routing_replay=config.enable_routing_replay,
    )


class River1Gate(nn.Module):
    """Select with biased logits, then combine using the live, unbiased sigmoid scores."""

    def __init__(self, config: River1Config, layer_idx: int) -> None:
        super().__init__()
        self.fp32_router = config.is_fp32_router_layer(layer_idx)
        dtype = torch.float32 if self.fp32_router else torch.bfloat16
        self.router = nn.Parameter(torch.empty(config.hidden_size, config.num_experts, dtype=dtype))
        self.register_buffer("router_bias", torch.zeros(config.num_experts, dtype=torch.float32))
        self.top_k = config.num_experts_per_token
        self.combine_sum = config.router_combine_sum
        self.eps = config.router_combine_eps
        self.router_replay = RouterReplay() if config.enable_routing_replay else None

    def forward(
        self, x: torch.Tensor, token_mask: torch.Tensor, cp_mesh: DeviceMesh | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """Route each local token before expert dispatch.

        Args:
            x: Tensor of shape [tokens, hidden], with local batch and sequence flattened.
            token_mask: Boolean tensor of shape [tokens], true for valid local tokens.
                The dispatcher uses the mask after this gate scores all local rows.
            cp_mesh: Context-parallel mesh supplied by the native MoE. Routing is token-local.

        Returns:
            A tuple of weights, expert IDs, and the optional auxiliary loss. Weights have
            shape [tokens, top_k] and the activation dtype. IDs have the same shape,
            contain global expert indices, and use int64. The auxiliary loss is None.
        """
        if self.fp32_router:
            # Match the released FP32 router even when the process enables CUDA TF32.
            logits = (x.double() @ self.router.double()).float()
            bias = self.router_bias.float()
        else:
            logits = (x @ self.router.to(x.dtype)).float()
            bias = self.router_bias.bfloat16().float()
        indices = (logits + bias).argsort(dim=-1, descending=True, stable=True)[:, : self.top_k]
        logits, indices = replay_and_gather(self.router_replay, logits, indices)
        weights = logits.sigmoid()
        weights = weights * (self.combine_sum / (weights.sum(dim=-1, keepdim=True) + self.eps))
        return weights.to(x.dtype), indices.contiguous(), None


class _NormalizedProjection(nn.Sequential):
    # MoE.init_weights initializes the projected weight and bias through these attributes.
    @property
    def weight(self) -> nn.Parameter:
        return self[0].weight

    @property
    def bias(self) -> None:
        return None


class River1MLP(nn.Module):
    """Normalize the mHC read and evaluate the routed and shared feed-forward block."""

    def __init__(self, config: River1Config, layer_idx: int, backend: BackendConfig) -> None:
        super().__init__()
        self.mhc = River1MHC(config, backend)
        self.fused = is_fused(backend)
        self.norm = River1RMSNorm(config.hidden_size, config.layer_norm_eps, self.fused)
        self.gated_norm = (
            River1NormGate(config.hidden_size, config.gated_norm_rank, self.fused)
            if "mlp" in config.gated_norm_sites
            else None
        )
        # Throughput runs replace the router: random weights route unevenly.
        gate = None if backend.fake_balanced_gate else River1Gate(config, layer_idx)
        self.moe = MoE(river_moe_config(config, fused_weighting=self.fused), backend, gate=gate)
        self.moe.fc1_latent_proj = _NormalizedProjection(
            self.moe.fc1_latent_proj, River1RMSNorm(config.latent_dim, config.layer_norm_eps, self.fused)
        )

    def forward(self, read: torch.Tensor) -> torch.Tensor:
        """Normalize hidden states and sum the latent routed and full-width shared experts.

        Args:
            read: Tensor of shape [batch, sequence, hidden] read from the residual streams.
                Under context parallelism, sequence is the local sequence length.

        Returns:
            Tensor of shape [batch, sequence, hidden] on the same local tokens.
        """
        if self.fused:
            with fused.outside_dispatch_modes():
                h = gated_norm(read, self.norm, self.gated_norm)
        else:
            h = gated_norm(read, self.norm, self.gated_norm)
        return self.moe(h)
