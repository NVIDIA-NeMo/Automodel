# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Provenance: follows the model's reference implementation by its authors (Apache License 2.0, Copyright NVIDIA
# Corporation and the HuggingFace Inc. team), not published yet; the URL and revision are added when it is.

"""Feed-forward modules of Nemotron Shortcut: the clamped ReLU² MLP and the latent shortcut MoE."""

from __future__ import annotations

from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from nemo_automodel.components.models.common import (
    BackendConfig,
    initialize_linear_module,
    initialize_rms_norm_module,
)
from nemo_automodel.components.models.nemotron_shortcut.config import Nemotron4TextConfig
from nemo_automodel.components.models.nemotron_shortcut.regions import clamped_relu2_regions
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.experts import GroupedExperts, GroupedExpertsDeepEP
from nemo_automodel.components.moe.layers import Gate, MoE
from nemo_automodel.components.moe.router_replay import replay_selection


def clamped_relu2(x: torch.Tensor, clamp_value: float, compiled: bool = False) -> torch.Tensor:
    """Soft-clamp to ``(-clamp_value, clamp_value)`` with a tanh in FP32, then square the positive part.

    Args:
        x: Tensor of shape [..., width], with arbitrary leading dimensions.
        clamp_value: Positive bound of the soft clamp.
        compiled: Whether to run the compiled region (``BackendConfig.compile_norm``).

    Returns:
        Tensor with the shape and dtype of ``x``: ``relu(clamp_value * tanh(x / clamp_value)) ** 2``.
    """
    if compiled:
        return clamped_relu2_regions(clamp_value, x.shape[-1])[0](x)
    clamped = (clamp_value * torch.tanh(x.float() / clamp_value)).to(x.dtype)
    return torch.square(F.relu(clamped))


def _routed_clamped_relu2(
    x: torch.Tensor, permuted_probs: torch.Tensor, *, clamp_value: float, compiled: bool = False
) -> torch.Tensor:
    """Activation of the routed experts: clamped ReLU² scaled by each row's routing weight.

    Args:
        x: Tensor of shape [routed_tokens, expert_hidden]; the up-projection outputs of the routed rows.
        permuted_probs: FP32 tensor of shape [routed_tokens, 1]; the routing weight of each row.
        clamp_value: Positive bound of the soft clamp.
        compiled: Whether to run the compiled region (``BackendConfig.compile_norm``).

    Returns:
        Tensor with the shape and dtype of ``x``.
    """
    if compiled:
        return clamped_relu2_regions(clamp_value, x.shape[-1])[1](x, permuted_probs)
    return (clamped_relu2(x, clamp_value) * permuted_probs).to(x.dtype)


class Nemotron4MLP(nn.Module):
    """Bias-free two-layer MLP with the clamped ReLU² activation."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        clamp_value: float,
        linear: str,
        dtype: torch.dtype,
        compile_activation: bool = False,
    ) -> None:
        super().__init__()
        self.clamp_value = clamp_value
        self.compile_activation = compile_activation
        self.up_proj = initialize_linear_module(linear, hidden_size, intermediate_size, dtype=dtype)
        self.down_proj = initialize_linear_module(linear, intermediate_size, hidden_size, dtype=dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply the MLP.

        Args:
            hidden_states: Tensor of shape [..., hidden], with arbitrary leading dimensions.

        Returns:
            Tensor with the shape and dtype of ``hidden_states``.
        """
        return self.down_proj(clamped_relu2(self.up_proj(hidden_states), self.clamp_value, self.compile_activation))


class Nemotron4LogitBiasGate(Gate):
    """Router that adds the correction bias to the logits rather than to the sigmoid scores when it selects.

    The routing weights are the uncorrected sigmoid scores of the selected experts, as in the shared gate.
    """

    def _route_scores(self, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Select experts by ``logits + bias`` and weight them by ``sigmoid(logits)``.

        Args:
            scores: Tensor of shape [tokens, experts]; the router logits.

        Returns:
            Routing weights of shape [tokens, activated_experts] (normalized over the selected experts and
            scaled), expert indices of shape [tokens, activated_experts], and the sigmoid scores of shape
            [tokens, experts] normalized like the weights.
        """
        logits = scores.to(dtype=self.score_dtype)
        original_scores = torch.sigmoid(logits)
        indices = torch.topk(logits + self._local_score_correction_bias(), k=self.topk, dim=-1, sorted=False)[1]
        indices = replay_selection(self.router_replay, indices)
        weights = original_scores.gather(1, indices)
        if self.norm_topk_prob and self.topk > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
            original_scores = original_scores / (original_scores.sum(dim=-1, keepdim=True) + 1e-20)
        return weights * self.route_scale, indices, original_scores


class Nemotron4MoE(MoE):
    """Latent routed experts fed by the shortcut input; the block adds ``shared_experts`` of the post-mixer input.

    The router and the routed experts read ``routed_input``. The experts work in the latent width: the input
    is projected down, each selected expert applies up projection, clamped ReLU² scaled by its routing weight
    and down projection, the weighted outputs are summed in FP32, normalized and projected back up. Nothing
    here reads the mixer's output, so the block calls ``forward`` before the mixer.
    """

    def __init__(self, config: Nemotron4TextConfig, moe_config: MoEConfig, backend: BackendConfig) -> None:
        super().__init__(moe_config, backend)
        # Benchmark static routing replays one dispatch for every microbatch, which needs the same rows each
        # time: padding is then routed like any other token and stays excluded by the loss mask.
        self.route_padding = backend.benchmark_static_routing
        clamp_value = config.activation_clamp_value
        activation = partial(_routed_clamped_relu2, clamp_value=clamp_value, compiled=backend.compile_norm)
        if isinstance(self.experts, GroupedExpertsDeepEP):
            self.experts.expert_activation = activation
        elif isinstance(self.experts, GroupedExperts):
            self.experts.expert_activation_grouped = activation
        else:
            raise ValueError(
                "Nemotron Shortcut routed experts need experts='torch' or 'torch_mm' (with the torch, deepep or hybridep "
                f"dispatcher), got experts={backend.experts!r} with dispatcher={backend.dispatcher!r}"
            )
        if config.moe_router_bias_space == "logit" and not backend.fake_balanced_gate:
            self.gate = Nemotron4LogitBiasGate(moe_config, gate_precision=backend.gate_precision)
            self.gate.use_routing_core = "moe_router" in backend.cuda_graph.modules
        self.shared_experts = Nemotron4MLP(
            config.hidden_size,
            config.moe_shared_expert_intermediate_size,
            clamp_value,
            backend.linear,
            moe_config.dtype,
            backend.compile_norm,
        )
        self.fc2_norm = initialize_rms_norm_module(
            backend.rms_norm, config.moe_latent_size, eps=config.rms_norm_eps, dtype=moe_config.dtype
        )

    def forward(self, routed_input: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Route ``routed_input``, run the routed experts and project their summed output back to the hidden width.

        Args:
            routed_input: Tensor of shape [batch, sequence, hidden]; the normed shortcut read, which the router
                and the routed experts consume.
            padding_mask: Optional boolean tensor of shape [batch, sequence], true for padding. Padded tokens
                are not routed, except under benchmark static routing.

        Returns:
            Tensor with the shape and dtype of ``routed_input``.
        """
        flat = routed_input.reshape(-1, self.dim)
        valid = torch.ones(flat.shape[0], device=flat.device, dtype=torch.bool)
        if padding_mask is not None and not self.route_padding:
            valid = ~padding_mask.reshape(-1).bool()
        weights, indices, _ = self.gate(flat, valid, self.cp_mesh)
        routed = self.experts(self.fc1_latent_proj(flat), valid, weights, indices)
        return self.fc2_latent_proj(self.fc2_norm(routed)).reshape(routed_input.shape)
