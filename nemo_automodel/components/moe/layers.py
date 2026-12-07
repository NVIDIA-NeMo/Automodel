# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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
import math
import warnings
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Partial, Replicate

from nemo_automodel.components.distributed.init_utils import get_world_size_safe
from nemo_automodel.components.models.common import BackendConfig, initialize_linear_module
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.experts import (
    GroupedExperts,
    GroupedExpertsDeepEP,
    GroupedExpertsTE,
    is_gated_activation,
)
from nemo_automodel.components.moe.experts import (
    _init_weights as _init_expert_weights,
)
from nemo_automodel.components.moe.megatron.moe_utils import (
    MoEAuxLossAutoScaler,
)
from nemo_automodel.components.moe.mok_experts import GroupedExpertsMoK
from nemo_automodel.components.moe.quantized_experts import GroupedExpertsTENVFP4
from nemo_automodel.components.moe.router_replay import RouterReplay, replay_selection
from nemo_automodel.components.moe.router_stats import (
    RouterRecording,
    RouterStepState,
    RoutingCapture,
    global_aux_loss,
    normalized_router_probs,
    router_z_loss,
    routing_diagnostics,
    sequence_aux_loss,
    sum_over_mesh,
    topk_indicator,
    topk_relative_margin,
)


class MLP(nn.Module):
    """
    Multi-Layer Perceptron (MLP) used as a feed-forward layer.

    Supports both gated activations (SwiGLU) and simple activations (ReLU²).

    Attributes:
        gate_proj (nn.Module): Linear layer for gate in gated activations (or up_proj for simple).
        down_proj (nn.Module): Linear layer for hidden-to-output transformation.
        up_proj (nn.Module): Additional linear layer for gated activations (None for simple).
    """

    def __init__(
        self,
        dim: int,
        inter_dim: int,
        backend: str,
        dtype: torch.dtype = torch.bfloat16,
        activation: str = "swiglu",
        bias: bool = False,
        swiglu_limit: float = 0.0,
    ):
        """
        Initializes the MLP layer.

        Args:
            dim (int): Input and output dimensionality.
            inter_dim (int): Hidden layer dimensionality.
            backend (str): Backend for linear layers.
            dtype (torch.dtype): Data type for weights.
            activation (str): Activation function - "swiglu" (default) or "relu2".
            bias (bool): Whether to use bias in linear layers.
            swiglu_limit (float): When > 0 and activation is gated, run SwiGLU
                in fp32 with one-sided gate clamp ``max=limit`` and symmetric
                up clamp ``±limit``. Matches DSV4 reference ``Expert.forward``.
        """
        super().__init__()
        if activation not in ("swiglu", "relu2"):
            raise ValueError(f"Unsupported activation: {activation}. Choose 'swiglu' or 'relu2'.")

        self.activation = activation
        self.is_gated = is_gated_activation(activation)
        self.swiglu_limit = float(swiglu_limit)

        self.up_proj = initialize_linear_module(
            linear_impl=backend, in_features=dim, out_features=inter_dim, bias=bias, dtype=dtype
        )
        if self.is_gated:
            self.gate_proj = initialize_linear_module(
                linear_impl=backend, in_features=dim, out_features=inter_dim, bias=bias, dtype=dtype
            )
        else:
            self.gate_proj = None

        self.down_proj = initialize_linear_module(
            linear_impl=backend, in_features=inter_dim, out_features=dim, bias=bias, dtype=dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the MLP layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after MLP computation.
        """
        if not self.is_gated:
            return self.down_proj(F.relu(self.up_proj(x)).pow(2))
        if self.swiglu_limit > 0.0:
            # Mirror DSV4 reference Expert.forward: fp32 SwiGLU with one-sided
            # gate clamp and symmetric up clamp; cast back before down_proj.
            gate = self.gate_proj(x)
            up = self.up_proj(x)
            if x.is_cuda:
                # One fused kernel instead of two fp32 up-casts, two clamps, silu, mul and a down-cast
                # (seven launches and two fp32 temporaries per call; the shared-expert branch is issued on
                # a side stream while the main stream waits for its launches).
                return self.down_proj(_clamped_swiglu_act(gate, up, self.swiglu_limit))
            dtype = x.dtype
            gate = gate.float().clamp(max=self.swiglu_limit)
            up = up.float().clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
            return self.down_proj((F.silu(gate) * up).to(dtype))
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02) -> None:
        init_weights_fn = partial(_init_weights, buffer_device=buffer_device, init_std=init_std)
        self.apply(init_weights_fn)


@torch.compile(fullgraph=True)
def _clamped_swiglu_act(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """fp32 clamped SwiGLU on separate gate / up projections, cast back to the input dtype.

    Same arithmetic as the eager branch of ``MLP.forward`` (the DeepSeek-V4 reference Expert.forward); inductor
    fuses it into one kernel per direction. Dynamo's default shape policy: the first token count compiles a static
    graph, the second recompiles once with a symbolic row count and every later shape reuses it — ``dynamic=False``
    with ``fullgraph=True`` would instead raise ``FailOnRecompileLimitHit`` after ``recompile_limit`` distinct
    token counts (variable-length batches). CPU inputs keep the eager chain.
    """
    gate_f = gate.float().clamp(max=limit)
    up_f = up.float().clamp(min=-limit, max=limit)
    return (F.silu(gate_f) * up_f).to(gate.dtype)


class FakeBalancedGate(nn.Module):
    """
    Load balanced gate implementation, spreads tokens uniformly across all experts.
    The rationale for this class is to do performance experiments to understand
    how the load imbalance with real data is impacting end-to-end performance.

    When ``noise > 0``, random perturbation is added to mimic realistic routing
    imbalance.  A noise value of 0.0 gives perfectly balanced assignment, while
    1.0 gives fully random expert selection and non-uniform weights.
    """

    def __init__(self, config: MoEConfig, skip_first_n_experts: int = 0, noise: float = 0.0):
        super().__init__()
        self.n_routed_experts = config.n_routed_experts
        self.n_activated_experts = config.n_activated_experts
        self.skip_first_n_experts = skip_first_n_experts
        self.noise = noise
        self.bias_update_factor = 0.0

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        cp_mesh: DeviceMesh | None,
        num_sequences: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Forward pass for the gating mechanism.

        Args:
            x (torch.Tensor): Tensor of shape [tokens, hidden] of router inputs.
            token_mask (torch.Tensor): Boolean tensor of shape [tokens]; true for valid tokens.
            cp_mesh (Optional[DeviceMesh]): Device mesh for context parallel computation.
            num_sequences: Number of sequences in ``x``; unused by this gate.

        Returns:
            weights (torch.Tensor): Routing weights for the selected experts.
            indices (torch.Tensor): Indices of the selected experts.
            aux_loss (Optional[torch.Tensor]): Auxiliary loss for load balancing.
        """
        del token_mask
        del cp_mesh
        del num_sequences

        n_tokens = x.size(0)
        n_exp = self.n_routed_experts
        a_exp = self.n_activated_experts
        available_experts = n_exp - self.skip_first_n_experts

        if self.noise > 0:
            # Derive the generator seed from the input content so that:
            #  - Forward and activation-checkpointing recompute get the same x,
            #    hence the same seed, hence identical routing (no shape mismatch).
            #  - Different training steps get different x (different data + updated
            #    weights), hence different seeds, hence dynamic routing that
            #    reproduces the varying tokens_per_expert pattern of real Gate.
            seed = int(x.view(-1)[:4].to(torch.float32).sum().item() * 1e6) & 0x7FFFFFFF
            gen = torch.Generator(device=x.device).manual_seed(seed)

            # Noisy weights: interpolate between uniform (1/a_exp) and random
            uniform_weights = torch.ones(n_tokens, a_exp, device=x.device) / a_exp
            raw_weights = torch.rand(n_tokens, a_exp, device=x.device, generator=gen)
            raw_weights = raw_weights / raw_weights.sum(dim=-1, keepdim=True)
            weights = (1 - self.noise) * uniform_weights + self.noise * raw_weights

            # Noisy indices via biased topk selection to mimic real routing where
            # some experts are systematically "hot".  A per-expert popularity bias
            # creates correlated selections across tokens; the noise parameter
            # scales this bias.  topk guarantees unique experts per token (required
            # by the downstream scatter-back which uses y[token_ids] += ...).
            expert_bias = torch.randn(available_experts, device=x.device, generator=gen) * self.noise * 0.1
            scores = torch.rand(n_tokens, available_experts, device=x.device, generator=gen) + expert_bias
            _, indices = scores.topk(a_exp, dim=-1)
            indices = indices + self.skip_first_n_experts
        else:
            weights = torch.ones(n_tokens, a_exp, device=x.device) / a_exp
            indices = (
                torch.arange(n_tokens * a_exp, device=x.device).view(-1, a_exp) % available_experts
            ) + self.skip_first_n_experts

        return weights.type_as(x), indices, None

    def update_bias(self) -> None:
        pass

    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02) -> None:
        self.apply(partial(_init_weights, buffer_device=buffer_device, init_std=init_std))


def sequence_count(hidden_shape: torch.Size) -> int:
    """Return the number of sequences of hidden states shaped ``[..., sequence, hidden]``.

    The tokens of each sequence are contiguous after flattening the leading dimensions;
    ``[tokens, hidden]`` inputs hold one sequence.
    """
    return math.prod(hidden_shape[:-2]) if len(hidden_shape) > 2 else 1


@dataclass(frozen=True, kw_only=True)
class RoutedTokens:
    """Router inputs and decisions of one microbatch on this rank.

    Attributes:
        hidden_states: Tensor [T, hidden] of router inputs.
        logits: Tensor [T, E] of router logits, or ``None`` when the router does not expose them.
        indices: Integer tensor [T, K] of the routed experts.
        token_mask: Tensor [T]; true (or 1) for valid tokens, false for padding.
        num_sequences: Number of sequences; each holds ``T / num_sequences`` contiguous tokens.
    """

    hidden_states: torch.Tensor
    logits: torch.Tensor | None
    indices: torch.Tensor
    token_mask: torch.Tensor
    num_sequences: int


class GateStepSnapshot(NamedTuple):
    """Optimizer-step state of a gate, restored around activation-checkpoint recomputation."""

    cumulative_expert_load: torch.Tensor | None
    router_step_state: RouterStepState | None


def _accumulate(total: torch.Tensor | None, value: torch.Tensor) -> torch.Tensor:
    """Return ``total + value`` as a new tensor, or ``value`` when there is no total yet.

    Args:
        total: Tensor of any shape holding the running total, or ``None``.
        value: Tensor of the same shape as ``total``.

    Returns:
        A tensor of that shape; neither input is mutated.
    """
    return value if total is None else total + value


class _GateRoutingCore(nn.Module):
    """Parameterless, fixed-shape portion of a learned MoE router.

    The gate projection remains eager so FSDP can unshard its DTensor parameters.
    The owning gate is passed as a non-tensor control so this child remains an
    independent, parameterless CUDA graph boundary and survives model copies.
    """

    def forward(self, scores: torch.Tensor, gate: "Gate") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Select experts and compute routing probabilities from projected scores."""
        return gate._route_scores(scores)


class Gate(nn.Module):
    """
    Gating mechanism for routing inputs in a mixture-of-experts (MoE) model.

    Attributes:
        dim (int): Dimensionality of input features.
        topk (int): Number of top experts activated for each input.
        n_groups (int): Number of groups for routing.
        topk_groups (int): Number of groups to route inputs to.
        score_func (str): Scoring function ('softmax', 'sigmoid', 'sigmoid_with_bias',
            'softmax_with_bias', or 'sqrtsoftplus').
        route_scale (float): Scaling factor for routing weights.
        weight (torch.nn.Parameter): Learnable weights for the gate.
        bias (Optional[torch.nn.Parameter]): Optional bias term for the gate.
    """

    # Whether forward hands its router logits to the step terms. Gates that route without
    # exposing logits support only expert-load recording.
    exposes_router_logits: bool = True

    def __init__(
        self,
        config: MoEConfig,
        gate_precision: torch.dtype | None = None,
    ):
        """
        Initializes the Gate module.

        Args:
            config (MoEConfig): Model configuration containing gating parameters.
            gate_precision (torch.dtype | None): Precision for gate computations (linear, softmax/sigmoid).
        """
        super().__init__()
        self.dim = config.dim
        self.n_experts = config.n_routed_experts
        self.topk = config.n_activated_experts
        self.softmax_before_topk = config.softmax_before_topk
        self.router_weights_fp32 = config.router_weights_fp32
        self.router_weight_uses_score_correction_bias = config.router_weight_uses_score_correction_bias
        self.n_groups = config.n_expert_groups
        self.topk_groups = config.n_limited_groups
        self.score_func = config.score_func
        self.route_scale = config.route_scale
        self.train_gate = config.train_gate
        self.bias_update_factor = config.gate_bias_update_factor
        self.aux_loss_coeff = config.aux_loss_coeff
        self.seq_aux_loss_coeff = config.seq_aux_loss_coeff
        self.global_aux_loss_coeff = config.global_aux_loss_coeff
        self.z_loss_coeff = config.z_loss_coeff
        self.norm_topk_prob = config.norm_topk_prob
        self.gate_precision = gate_precision
        # Score arithmetic always has a concrete dtype: an explicit
        # gate_precision wins, otherwise fp32 (the shared default of both
        # score branches). gate_precision itself stays tri-state because
        # None means "project in the input's runtime dtype", which several
        # reference routers require (AM-821: Qwen3-MoE, GPT-OSS, DSV4,
        # Laguna project in bf16 while scoring in fp32).
        self.score_dtype = gate_precision if gate_precision is not None else torch.float32

        if self.bias_update_factor > 0:
            assert self.train_gate, "Require train_gate to be set to True to apply the bias update"

        gate_dtype = config.gate_dtype or config.dtype
        self.weight = nn.Parameter(
            torch.empty(config.n_routed_experts, config.dim, dtype=gate_dtype), requires_grad=self.train_gate
        )
        if config.router_bias:
            self.bias = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=gate_dtype), requires_grad=self.train_gate
            )
        else:
            self.bias = None

        # e_score_correction_bias is only created when bias_update_factor > 0 (for training)
        # or when force_e_score_correction_bias is True (for loading HF checkpoints that have it).
        # This flag is useful in cases where we want to load the bias but not update it.
        # Must be float32 when created - small quantization errors in bf16 can cause
        # completely different expert routing.
        if self.bias_update_factor > 0 or config.force_e_score_correction_bias:
            self.register_buffer("e_score_correction_bias", torch.zeros((self.n_experts), dtype=torch.float32))
        else:
            self.e_score_correction_bias = None

        self.e_score_correction_bias_master = None

        # Cumulative expert load is a tensor representing the number of tokens
        # routed to each expert on the current rank, accumulated across gradient
        # accumulation steps.
        self._cumulative_expert_load: torch.Tensor | None = None

        # Router statistics and global aux-loss counts of the current optimizer step; replaced
        # (never modified in place) by every training forward. See start_router_step.
        self.router_step_state: RouterStepState | None = None
        # Data-parallel x context-parallel mesh over which the global aux loss counts expert load.
        # The MoE parallelizer sets it; None means this rank is the whole data-parallel group.
        self.dp_cp_mesh: DeviceMesh | None = None

        # Rollout Routing Replay (R3): owns a handle only when enabled so the
        # default routing path stays a no-op.
        self.router_replay: RouterReplay | None = (
            RouterReplay() if getattr(config, "enable_routing_replay", False) else None
        )
        self.routing_core = _GateRoutingCore()
        self.use_routing_core = False

    def _load_from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Load gate state while preserving the routing-bias DTensor layout.

        Args:
            state_dict: State mapping whose correction bias is either a full tensor
                of shape ``[experts]`` or an already distributed tensor.
            prefix: Prefix applied to this module's state-dict keys.
            local_metadata: Metadata saved for this module.
            strict: Whether state-dict keys must match exactly.
            missing_keys: Missing state-dict keys collected during loading.
            unexpected_keys: Unexpected state-dict keys collected during loading.
            error_msgs: State-dict loading errors collected during loading.

        Raises:
            RuntimeError: If a full correction-bias tensor targets an incompatible
                shape or a DTensor that is not replicated on every mesh dimension.
        """
        bias_key = f"{prefix}e_score_correction_bias"
        target_bias = self.e_score_correction_bias
        checkpoint_bias = state_dict.get(bias_key)

        if (
            isinstance(target_bias, DTensor)
            and isinstance(checkpoint_bias, torch.Tensor)
            and not isinstance(checkpoint_bias, DTensor)
        ):
            if checkpoint_bias.shape != target_bias.shape:
                raise RuntimeError(
                    f"Cannot load {bias_key}: checkpoint shape {checkpoint_bias.shape} does not match "
                    f"the routing bias global shape {target_bias.shape}."
                )
            if not all(isinstance(placement, Replicate) for placement in target_bias.placements):
                raise RuntimeError(
                    f"Cannot load a full tensor into {bias_key}: the routing bias DTensor must be replicated "
                    f"on every mesh dimension, but has placements {target_bias.placements}."
                )

            local_target = target_bias.to_local()
            local_bias = checkpoint_bias.to(device=local_target.device, dtype=local_target.dtype)
            state_dict[bias_key] = DTensor.from_local(
                local_bias,
                device_mesh=target_bias.device_mesh,
                placements=target_bias.placements,
                run_check=False,
                shape=target_bias.shape,
                stride=target_bias.stride(),
            )

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _local_score_correction_bias(self) -> torch.Tensor | None:
        """Return the local tensor used to adjust this rank's routing scores.

        Returns:
            Tensor of shape [experts] replicated across the gate's DP/CP mesh, or
            ``None`` when score correction is disabled. The returned tensor aliases
            the registered correction-bias buffer.
        """
        if isinstance(self.e_score_correction_bias, DTensor):
            return self.e_score_correction_bias.to_local()
        return self.e_score_correction_bias

    def _route_scores(self, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Apply fixed-shape expert selection and probability math to router logits.

        Args:
            scores: Tensor of shape [tokens, experts] containing local router logits.

        Returns:
            Tuple containing routing weights of shape [tokens, activated_experts],
            expert indices of shape [tokens, activated_experts], and optional
            original routing scores of shape [tokens, experts].
        """
        num_tokens = scores.size(0)
        correction_bias = self._local_score_correction_bias()

        if self.score_func == "softmax":
            if self.softmax_before_topk:
                scores = scores.softmax(dim=-1, dtype=self.score_dtype)
                original_scores = scores
                indices = torch.topk(scores, k=self.topk, dim=-1)[1]
                indices = replay_selection(self.router_replay, indices)
                weights = scores.gather(1, indices)
            else:
                values, indices = torch.topk(scores, k=self.topk, dim=-1)
                replayed = replay_selection(self.router_replay, indices)
                if replayed is not indices:
                    # Replay swapped the selection: re-gather the values for the
                    # replayed experts. Skipped (zero overhead) on the default path.
                    values = scores.gather(1, replayed)
                    indices = replayed
                weights = values.softmax(dim=1, dtype=self.score_dtype)
                # Use full softmax for aux_loss so P_i represents proper probabilities.
                # Raw logits can be negative, causing aux_loss to diverge negative.
                original_scores = scores.softmax(dim=-1, dtype=self.score_dtype)
        elif self.score_func == "softmax_with_bias":
            # softmax first, then add bias for expert selection,
            # group routing on biased scores, final weights from unbiased softmax scores.
            scores = scores.softmax(dim=-1, dtype=self.score_dtype)
            original_scores = scores

            # Add correction bias for expert SELECTION only
            if correction_bias is not None:
                scores_for_choice = scores + correction_bias
            else:
                scores_for_choice = scores

            if self.n_groups > 1:
                scores_for_choice = scores_for_choice.view(num_tokens, self.n_groups, -1)
                group_scores = scores_for_choice.topk(2, dim=-1)[0].sum(dim=-1)

                group_idx = group_scores.topk(self.topk_groups, dim=-1)[1]
                mask = torch.zeros_like(scores_for_choice[..., 0]).scatter_(1, group_idx, True)
                scores_for_choice = (scores_for_choice * mask.unsqueeze(-1)).flatten(1)

            indices = torch.topk(scores_for_choice, self.topk, dim=-1)[1]
            indices = replay_selection(self.router_replay, indices)
            # Final weights gathered from UNBIASED softmax scores
            weights = original_scores.gather(1, indices)
        elif self.score_func == "sqrtsoftplus":
            # sqrt(softplus(x)) = sqrt(log(1 + exp(x))), used in DeepSeek V4.
            scores = torch.sqrt(F.softplus(scores.float()))
            original_scores = scores

            if correction_bias is not None:
                scores = scores + correction_bias

            indices = torch.topk(scores, self.topk, dim=-1)[1]
            indices = replay_selection(self.router_replay, indices)
            weights = original_scores.gather(1, indices)
        elif self.score_func == "sigmoid_with_bias":
            # Score in fp32 like the softmax path: HF sigmoid-router references
            # compute sigmoid(logits.float()), and bf16 sigmoid quantizes scores
            # at ~2e-3 — enough to flip knife-edge e_score_correction_bias
            # selections (AMINT-286).
            scores = torch.sigmoid(scores.to(dtype=self.score_dtype))
            original_scores = scores
            scores_for_choice = scores

            if correction_bias is not None:
                scores_for_choice = scores_for_choice + correction_bias

            if self.n_groups > 1:
                scores_for_choice = scores_for_choice.view(num_tokens, self.n_groups, -1)
                group_scores = scores_for_choice.topk(2, dim=-1)[0].sum(dim=-1)
                group_idx = torch.topk(group_scores, k=self.topk_groups, dim=-1, sorted=False)[1]
                group_mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1)
                score_mask = group_mask.unsqueeze(-1).expand_as(scores_for_choice).reshape(num_tokens, -1)
                scores_for_choice = scores_for_choice.reshape(num_tokens, -1).masked_fill(
                    ~score_mask.bool(), float("-inf")
                )

            indices = torch.topk(scores_for_choice, k=self.topk, dim=-1, sorted=False)[1]
            indices = replay_selection(self.router_replay, indices)
            weights = original_scores.gather(1, indices)
        else:
            # Score in fp32 like the softmax path (see sigmoid_with_bias above).
            scores = torch.sigmoid(scores.to(dtype=self.score_dtype))
            original_scores = scores

            # Add correction bias to balance tokens across gates.
            if correction_bias is not None:
                scores = scores + correction_bias
                if self.router_weight_uses_score_correction_bias:
                    original_scores = scores

            if self.n_groups > 1:
                scores = scores.view(num_tokens, self.n_groups, -1)
                if correction_bias is None:
                    group_scores = scores.amax(dim=-1)
                else:
                    group_scores = scores.topk(2, dim=-1)[0].sum(dim=-1)

                indices = group_scores.topk(self.topk_groups, dim=-1)[1]
                mask = torch.zeros_like(scores[..., 0]).scatter_(1, indices, True)
                scores = (scores * mask.unsqueeze(-1)).flatten(1)

            indices = torch.topk(scores, self.topk, dim=-1)[1]
            indices = replay_selection(self.router_replay, indices)
            weights = original_scores.gather(1, indices)

        if self.norm_topk_prob and self.topk > 1:
            denom_w = weights.sum(dim=-1, keepdim=True) + 1e-20
            denom_s = original_scores.sum(dim=-1, keepdim=True) + 1e-20
            weights = weights / denom_w
            original_scores = original_scores / denom_s

        weights = weights * self.route_scale
        return weights, indices, original_scores

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        cp_mesh: DeviceMesh | None,
        num_sequences: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Forward pass for the gating mechanism.

        Args:
            x: Tensor of shape [tokens, hidden] containing local token states.
            token_mask: Boolean tensor of shape [tokens] indicating valid tokens.
            cp_mesh (Optional[DeviceMesh]): Device mesh for context parallel computation.
            num_sequences: Number of sequences in ``x``; each holds ``tokens / num_sequences``
                contiguous tokens. Used by the sequence aux loss and the router diagnostics.

        Returns:
            weights: Tensor of shape [tokens, topk] with selected routing weights.
            indices: Integer tensor of shape [tokens, topk] with expert indices.
            aux_loss: Scalar auxiliary load-balancing loss, or None.
        """
        original_dtype = x.dtype

        if self.gate_precision is not None:
            x_compute = x.to(dtype=self.gate_precision)
            weight = self.weight.to(dtype=self.gate_precision)
            bias = self.bias.to(dtype=self.gate_precision) if self.bias is not None else None
        else:
            x_compute = x
            weight = self.weight.to(dtype=x.dtype)
            bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None

        # Explicit gate precision must override an enclosing model autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = F.linear(x_compute, weight, bias=bias)
        if self.use_routing_core:
            weights, indices, original_scores = self.routing_core(scores, self)
        else:
            weights, indices, original_scores = self._route_scores(scores)

        if self.gate_precision is not None and not self.router_weights_fp32:
            weights = weights.to(dtype=original_dtype)
            original_scores = original_scores.to(dtype=original_dtype)

        recording = self.router_step_state.recording if self.router_step_state is not None else None
        records_load = recording is not None and (recording.loads or recording.microbatch_loads)
        expert_load = None
        if self.bias_update_factor > 0 or self.aux_loss_coeff > 0 or records_load:
            expert_load = self._compute_expert_load(indices, token_mask)

        if self.bias_update_factor > 0 and self.training:
            if self._cumulative_expert_load is None:
                self._cumulative_expert_load = expert_load.detach()
            else:
                # Out-of-place add: under activation checkpointing this gate forward is
                # recomputed in backward, and an in-place op on non-checkpointed module
                # state trips torch's guard ("aten.add_.Tensor ... not found in storage").
                # The bias update uses sign(avg - load), so the recompute double-count is a no-op.
                self._cumulative_expert_load = self._cumulative_expert_load + expert_load.detach()

        aux_loss = None
        if self.aux_loss_coeff > 0 and self.training:
            aux_loss = self._compute_aux_loss(original_scores, expert_load, token_mask, cp_mesh)
            # Scale the aux_loss by the number of tokens.
            # Training scales all gradients by 1/(number of tokens).
            # To correct this scaling, we need to scale the aux_loss by number of tokens here.
            weights = MoEAuxLossAutoScaler.apply(weights, self.aux_loss_coeff * aux_loss)

        routed = RoutedTokens(
            hidden_states=x, logits=scores, indices=indices, token_mask=token_mask, num_sequences=num_sequences
        )
        weights = self._apply_step_terms(routed, weights, expert_load, aux_loss, cp_mesh)

        if self.router_weights_fp32:
            return weights.float(), indices, aux_loss
        return weights.type_as(x), indices, aux_loss

    def start_router_step(self, recording: RouterRecording) -> None:
        """Begin an optimizer step: drop the previous step's state and set what to record.

        Args:
            recording: What the training forwards of the step record. The gate keeps a step
                state when the recording asks for anything or the global aux loss is enabled.
        """
        needs_state = recording.records_anything or self.global_aux_loss_coeff > 0
        self.router_step_state = RouterStepState(recording=recording) if needs_state else None

    def correction_bias(self) -> torch.Tensor | None:
        """Return this rank's replica of the score-correction bias, fp32 [E], or ``None``."""
        return self._local_score_correction_bias()

    def checkpoint_step_state(self) -> GateStepSnapshot:
        """Return the optimizer-step state; the returned objects are never modified in place."""
        return GateStepSnapshot(self._cumulative_expert_load, self.router_step_state)

    def restore_step_state(self, snapshot: GateStepSnapshot) -> None:
        """Restore an optimizer-step state returned by :meth:`checkpoint_step_state`."""
        self._cumulative_expert_load = snapshot.cumulative_expert_load
        self.router_step_state = snapshot.router_step_state

    def _apply_step_terms(
        self,
        routed: RoutedTokens,
        weights: torch.Tensor,
        expert_load: torch.Tensor | None,
        aux_loss: torch.Tensor | None,
        cp_mesh: DeviceMesh | None,
    ) -> torch.Tensor:
        """Attach the enabled router losses to ``weights`` and record this forward's statistics.

        Acts only on training forwards with gradients enabled. A recomputed forward under
        activation checkpointing runs the same operations as the original one, as selective
        checkpointing requires; the parallelizer's checkpoint context then discards the step
        state the recomputation stores.

        Args:
            routed: This microbatch's router inputs and decisions.
            weights: Tensor [T, K] of routing weights.
            expert_load: Int64 tensor [E] of this microbatch's routed load, or ``None`` when the
                caller did not compute it.
            aux_loss: Float32 tensor of shape [] holding the microbatch's aux loss already attached
                to ``weights``, or ``None``.
            cp_mesh: Context-parallel mesh, or ``None``.

        Returns:
            ``weights`` with the sequence, global and z losses attached for backward.

        Raises:
            ValueError: If ``routed`` cannot provide what the enabled losses or recording need.
            RuntimeError: If the global aux loss is enabled outside a started router step.
        """
        state = self.router_step_state
        losses_enabled = self.seq_aux_loss_coeff > 0 or self.global_aux_loss_coeff > 0 or self.z_loss_coeff > 0
        if not (self.training and torch.is_grad_enabled()) or (state is None and not losses_enabled):
            return weights
        if state is None and self.global_aux_loss_coeff > 0:
            raise RuntimeError(
                "global_aux_loss_coeff > 0 accumulates expert load over an optimizer step; the training recipe "
                "must call MoERouterMetrics.start_step before the microbatches of every step"
            )
        recording = state.recording if state is not None else RouterRecording()
        logits = routed.logits
        trace = recording.trace
        if logits is None and (losses_enabled or recording.diagnostics or (trace is not None and trace.save_logits)):
            raise ValueError(
                f"{type(self).__name__} does not expose router logits, so it supports neither the sequence, global "
                "and z losses nor the router diagnostics and logit traces"
            )
        num_tokens = routed.indices.shape[0]
        if num_tokens % routed.num_sequences != 0:
            raise ValueError(f"{num_tokens} tokens do not split into {routed.num_sequences} equal sequences")
        valid = routed.token_mask.to(torch.float32)

        probs = aux_map = sorted_probs = None
        if self.seq_aux_loss_coeff > 0 or self.global_aux_loss_coeff > 0 or recording.diagnostics:
            assert logits is not None
            probs = normalized_router_probs(logits, self.score_func)
            # Unbiased top-k of the routing probabilities; the diagnostics also need the next one.
            width = min(self.topk + 1, self.n_experts) if recording.diagnostics else self.topk
            sorted_probs, aux_indices = probs.detach().topk(width, dim=-1)
            aux_map = topk_indicator(aux_indices[:, : self.topk], self.n_experts, valid)

        losses: dict[str, torch.Tensor] = {}
        if aux_loss is not None:
            losses["aux_loss"] = aux_loss.detach()
        if self.z_loss_coeff > 0:
            assert logits is not None
            z_loss = router_z_loss(logits, valid, cp_mesh)
            weights = MoEAuxLossAutoScaler.apply(weights, self.z_loss_coeff * z_loss)
            losses["z_loss"] = z_loss.detach()
        if self.seq_aux_loss_coeff > 0:
            assert probs is not None and aux_map is not None
            seq_aux_loss = sequence_aux_loss(probs, aux_map, valid, routed.num_sequences, self.topk, cp_mesh)
            weights = MoEAuxLossAutoScaler.apply(weights, self.seq_aux_loss_coeff * seq_aux_loss)
            losses["seq_aux_loss"] = seq_aux_loss.detach()
        if state is None:
            return weights

        global_aux_counts = state.global_aux_counts
        global_aux_tokens = state.global_aux_tokens
        if self.global_aux_loss_coeff > 0:
            assert probs is not None and aux_map is not None
            with torch.no_grad():
                slots = sum_over_mesh(torch.cat([aux_map.sum(dim=0), valid.sum().view(1)]), self.dp_cp_mesh)
            global_aux_counts = _accumulate(global_aux_counts, slots[:-1])
            global_aux_tokens = _accumulate(global_aux_tokens, slots[-1])
            fraction = global_aux_counts / (self.topk * global_aux_tokens.clamp(min=1))
            global_loss = global_aux_loss(probs, valid, fraction, cp_mesh)
            weights = MoEAuxLossAutoScaler.apply(weights, self.global_aux_loss_coeff * global_loss)
            losses["global_aux_loss"] = global_loss.detach()

        tokens = valid.sum()
        expert_load_total = state.expert_load
        loss_sums = state.loss_sums
        microbatch_loads = state.microbatch_loads
        if recording.loads or recording.microbatch_loads:
            load = (
                expert_load if expert_load is not None else self._compute_expert_load(routed.indices, routed.token_mask)
            )
            load = load.detach()
            if recording.loads:
                expert_load_total = _accumulate(expert_load_total, load)
                loss_sums = {
                    **loss_sums,
                    **{name: _accumulate(loss_sums.get(name), value * tokens) for name, value in losses.items()},
                }
            if recording.microbatch_loads:
                microbatch_loads = microbatch_loads + (load,)

        diagnostics = state.diagnostics
        if recording.diagnostics:
            assert logits is not None and probs is not None and aux_map is not None and sorted_probs is not None
            current = routing_diagnostics(
                probs.detach(),
                aux_map,
                topk_relative_margin(sorted_probs, self.topk),
                routed.indices,
                logits.detach(),
                valid,
                routed.num_sequences,
                cp_mesh,
                recording.logits_sample_stride,
            )
            diagnostics = current if diagnostics is None else diagnostics.merge(current)

        captures = state.captures
        if trace is not None:
            captured = min(trace.max_tokens, num_tokens)
            captures = captures + (
                RoutingCapture(
                    num_tokens=num_tokens,
                    token_mask=routed.token_mask.detach()[:captured].to("cpu", torch.bool),
                    indices=routed.indices.detach()[:captured].to("cpu", torch.int64),
                    logits=(
                        logits.detach()[:captured].to("cpu", torch.float32)
                        if trace.save_logits and logits is not None
                        else None
                    ),
                    hidden_states=(
                        routed.hidden_states.detach()[:captured].to("cpu", torch.float32)
                        if trace.save_hidden_states
                        else None
                    ),
                ),
            )

        self.router_step_state = RouterStepState(
            recording=recording,
            valid_tokens=_accumulate(state.valid_tokens, tokens.detach()),
            expert_load=expert_load_total,
            loss_sums=loss_sums,
            global_aux_counts=global_aux_counts,
            global_aux_tokens=global_aux_tokens,
            diagnostics=diagnostics,
            microbatch_loads=microbatch_loads,
            captures=captures,
        )
        return weights

    def update_bias(self) -> None:
        """
        Updates the correction bias used in the gate based on the popularity of experts.
        This function is a NoOp if the gate is not trained.

        To avoid routing collapse, and to promote better load balance of experts,
        DeepSeek-V3 uses a correction mechanism to adjust the scores of experts using
        a learned bias parameter. The bias parameter is updated based on the popularity
        of experts, i.e., the number of tokens routed to each expert. If an expert is
        more popular than the average, its bias term is decreased, and vice versa.
        This encourages the model to route tokens to less popular experts, promoting
        better load balance.
        """
        assert self.train_gate and self.bias_update_factor > 0, "Gate bias update is disabled"

        assert self.training, "Gate bias update is only supported during training"
        assert self._cumulative_expert_load is not None, (
            "Score correction bias cannot be updated without the current expert load"
        )

        # 1) Compute the expert load across all DP ranks.
        # Copy the cumulative load into a local variable, and set the stored load to None.
        expert_load = self._cumulative_expert_load
        self._cumulative_expert_load = None

        # Place the expert load on the same device mesh as the score correction
        # bias parameter, and sum across all ranks.
        if isinstance(self.e_score_correction_bias, DTensor):
            expert_load = DTensor.from_local(
                expert_load,
                device_mesh=self.e_score_correction_bias.device_mesh,
                placements=[Partial()] * self.e_score_correction_bias.device_mesh.ndim,
            )
            expert_load = expert_load.full_tensor()
        # 2) Compute the bias update by comparing the expert load to the average expert load.
        expert_load = expert_load.float()
        average_expert_load = expert_load.mean()
        bias_update = torch.sign(average_expert_load - expert_load)

        if isinstance(self.e_score_correction_bias, DTensor):
            # Convert the bias update back to a replicated DTensor with the same device
            # mesh as the score correction bias parameter.
            bias_update = DTensor.from_local(
                bias_update,
                device_mesh=self.e_score_correction_bias.device_mesh,
                placements=[Replicate()] * self.e_score_correction_bias.device_mesh.ndim,
            )

            # The score correction bias parameter could be sharded across FSDP
            # ranks (dim=-1), and/or optionally replicated across DDP ranks (dim=0).
            # Redistribute the bias update with the same placement.
            bias_update = bias_update.redistribute(placements=self.e_score_correction_bias.placements)

        # 3) Update the correction bias using the bias update.
        with torch.no_grad():
            # Create full precision master weights
            if self.e_score_correction_bias_master is None:
                self.e_score_correction_bias_master = self.e_score_correction_bias.clone().detach().float()
            self.e_score_correction_bias_master += bias_update * self.bias_update_factor
            self.e_score_correction_bias.copy_(self.e_score_correction_bias_master)

    def _compute_expert_load(
        self,
        indices: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute expert loads from this rank's local tokens.

        Args:
            indices: Integer tensor of shape [tokens, activated_experts] containing
                selected expert IDs. Repeated IDs count once per token.
            token_mask: Tensor of shape [tokens] on the same device as ``indices``.
                Boolean values select valid tokens; numeric values are converted
                to the indices' dtype before contributing to the load.

        Returns:
            Int64 tensor of shape [n_experts] on the same device as ``indices``,
            containing each expert's load from the local tokens.
        """
        # Keep the token reduction contiguous to avoid column-reduction scratch storage.
        expert_mask = indices.new_zeros((self.n_experts, indices.shape[0]))
        contribution = token_mask.to(dtype=expert_mask.dtype).unsqueeze(0).expand(indices.shape[1], -1)
        expert_mask.scatter_(dim=0, index=indices.T, src=contribution)
        return expert_mask.sum(dim=1)

    def _compute_aux_loss(
        self,
        original_scores: torch.Tensor,
        expert_load: torch.Tensor,
        token_mask: torch.Tensor,
        cp_mesh: DeviceMesh | None,
    ) -> torch.Tensor:
        """
        Computes the auxiliary loss for load balancing.

        **Warning**: Assumes batch size = 1, if batch size > 1, the aux_loss will
        be computed across multiple sequences.

        Args:
            original_scores (torch.Tensor): Original scores from the gating mechanism.
                Shape is [num_tokens, num_experts].
            expert_load (torch.Tensor): Load of each expert (number of tokens routed to each expert).
                Shape is [num_experts].
            token_mask (torch.Tensor): Boolean mask indicating valid tokens.
                Shape is [num_tokens].
            cp_mesh (Optional[DeviceMesh]): Device mesh for context parallel computation.

        Returns:
            torch.Tensor: Auxiliary loss for load balancing.
                Shape is [].
        """
        # Pin aux-loss arithmetic to fp32. The activation-checkpoint recompute pass
        # does not replay FSDP2 MixedPrecisionPolicy cast_forward_inputs, so `x` and
        # anything derived from `x.dtype` (including original_scores in some MoE
        # configs) can differ between forward and recompute. Doing the cast inside
        # the AC region — rather than at the Gate level — guarantees the saved
        # tensors of this region (expert_scores [n_experts] and the aux-loss scalar)
        # are fp32 on both passes regardless of upstream behavior.
        original_scores = original_scores.float()
        expert_load = expert_load.float()

        context_length = token_mask.sum()
        expert_scores = (original_scores * token_mask.unsqueeze(-1)).sum(dim=0)

        if cp_mesh is not None:
            context_length = DTensor.from_local(
                context_length, device_mesh=cp_mesh, placements=[Partial()]
            ).full_tensor()
            expert_load = DTensor.from_local(expert_load, device_mesh=cp_mesh, placements=[Partial()]).full_tensor()
            expert_scores = DTensor.from_local(expert_scores, device_mesh=cp_mesh, placements=[Partial()]).full_tensor()

        # Compute f_i (fraction of tokens dispatched to each expert).
        # If uniform distribution, expert_load will be topk * num_location / n_experts, and f_i will be 1
        # Maximum value f_i entries happens when expert_load = num_location, the value will be n_experts / topk
        # Protect against division by zero when all tokens are masked (e.g. padding-heavy CP rank).
        context_length = torch.clamp(context_length, min=1)
        f_i = expert_load * self.n_experts / (self.topk * context_length)  # Normalized fraction, (n_experts)

        # Compute P_i (average routing probability per expert)
        P_i = expert_scores / context_length  # (n_experts)

        loss = torch.sum(f_i * P_i)
        return loss

    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02) -> None:
        self.apply(partial(_init_weights, buffer_device=buffer_device, init_std=init_std))


_SHARED_EXPERT_STREAMS: dict[int, torch.cuda.Stream] = {}


def _shared_expert_stream(device: torch.device) -> torch.cuda.Stream:
    """Return the per-device side stream used for shared-expert overlap (created lazily, one per process)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    stream = _SHARED_EXPERT_STREAMS.get(index)
    if stream is None:
        stream = torch.cuda.Stream(device=index)
        _SHARED_EXPERT_STREAMS[index] = stream
    return stream


class _SharedExpertStreamFork(torch.autograd.Function):
    """Identity on the shared-expert input that orders the side stream against the main stream in both passes.

    Forward (main stream): the side stream waits for main before it reads ``x``. Backward (main stream): main
    waits for everything the side stream has queued, not only for the kernel that produced ``grad_x``. The
    shared experts' weight-gradient accumulation also runs on the side stream, and FSDP reduce-scatters and
    reshards those parameters on the main stream's schedule after this point, so a per-edge event is not
    enough.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, side_stream: torch.cuda.Stream) -> torch.Tensor:
        ctx.main_stream = torch.cuda.current_stream()
        ctx.side_stream = side_stream
        side_stream.wait_stream(ctx.main_stream)
        x.record_stream(side_stream)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_x: torch.Tensor) -> tuple[torch.Tensor, None]:
        ctx.main_stream.wait_stream(ctx.side_stream)
        grad_x.record_stream(ctx.main_stream)
        return grad_x, None


class _SharedExpertStreamJoin(torch.autograd.Function):
    """Identity on the shared-expert output that joins the side stream back into the main stream in both passes.

    Forward (main stream): main waits for the side stream before it reads ``z``. Backward (main stream): the side
    stream waits for main before the shared-expert backward consumes ``grad_z``.
    """

    @staticmethod
    def forward(ctx, z: torch.Tensor, side_stream: torch.cuda.Stream) -> torch.Tensor:
        ctx.main_stream = torch.cuda.current_stream()
        ctx.side_stream = side_stream
        ctx.main_stream.wait_stream(side_stream)
        z.record_stream(ctx.main_stream)
        return z.view_as(z)

    @staticmethod
    def backward(ctx, grad_z: torch.Tensor) -> tuple[torch.Tensor, None]:
        ctx.side_stream.wait_stream(ctx.main_stream)
        grad_z.record_stream(ctx.side_stream)
        return grad_z, None


class MoE(nn.Module):
    """
    Mixture-of-Experts (MoE) module.

    Attributes:
        dim (int): Dimensionality of input features.
        n_routed_experts (int): Total number of experts in the model.
        n_local_experts (int): Number of experts handled locally in distributed systems.
        n_activated_experts (int): Number of experts activated for each input.
        gate (nn.Module): Gating mechanism to route inputs to experts.
        experts (nn.ModuleList): List of expert modules.
        shared_experts (nn.Module): Shared experts applied to all inputs.
    """

    def __init__(self, config: MoEConfig, backend: BackendConfig):
        """
        Initializes the MoE module.

        Args:
            args (MoEArgs): Model arguments containing MoE parameters.
        """
        super().__init__()
        self.backend = backend
        self.dim = config.dim
        self.n_routed_experts = config.n_routed_experts
        self.n_activated_experts = config.n_activated_experts

        if backend.fake_balanced_gate:
            self.gate = FakeBalancedGate(config, noise=backend.fake_gate_noise)
        else:
            self.gate = Gate(config, gate_precision=backend.gate_precision)
            self.gate.use_routing_core = "moe_router" in backend.cuda_graph.modules
        if backend.dispatcher == "mok":
            world_size = get_world_size_safe()
            if world_size % 4 != 0:
                raise ValueError(f"dispatcher='mok' requires world size to be divisible by 4; got {world_size}")
            self.experts = GroupedExpertsMoK(config, backend)
        elif backend.dispatcher in ("deepep", "hybridep", "uccl_ep", "nccl_ep") and get_world_size_safe() == 1:
            warnings.warn(
                f"'{backend.dispatcher}' dispatcher is enabled in config, but world size is 1. "
                "Expert parallelism requires multiple GPUs. Falling back to standard GroupedExperts.",
                category=UserWarning,
                stacklevel=2,
            )
            self.experts = GroupedExperts(config, backend=backend)
        elif backend.dispatcher in ("deepep", "hybridep", "uccl_ep", "nccl_ep"):
            if backend.experts in ("gmm", "torch_mm", "torch_mm_mxfp8"):
                self.experts = GroupedExpertsDeepEP(
                    config,
                    backend=backend,
                    dispatcher_backend=backend.dispatcher,
                    dispatcher_num_sms=backend.dispatcher_num_sms,
                    dispatcher_share_token_dispatcher=backend.dispatcher_share_token_dispatcher,
                    dispatcher_async_dispatch=backend.dispatcher_async_dispatch,
                )
            else:
                # All other expert backends use the TE grouped implementation; with
                # te_nvfp4.resident_weights its weights are NVFP4 tensors.
                resident = backend.te_nvfp4 is not None and backend.te_nvfp4.resident_weights
                experts_cls = GroupedExpertsTENVFP4 if resident else GroupedExpertsTE
                self.experts = experts_cls(
                    config,
                    backend=backend,
                    dispatcher_backend=backend.dispatcher,
                    dispatcher_num_sms=backend.dispatcher_num_sms,
                    dispatcher_share_token_dispatcher=backend.dispatcher_share_token_dispatcher,
                    dispatcher_async_dispatch=backend.dispatcher_async_dispatch,
                )
        else:
            # Default to torch experts
            self.experts = GroupedExperts(config, backend=backend)

        if (
            backend.te_nvfp4 is not None
            and backend.te_nvfp4.resident_weights
            and not isinstance(self.experts, GroupedExpertsTENVFP4)
        ):
            raise ValueError(
                "te_nvfp4.resident_weights needs Transformer Engine experts (backend.experts='te') with the deepep, "
                f"hybridep or uccl_ep dispatcher on more than one rank; this setup builds {type(self.experts).__name__}."
            )

        if config.n_shared_experts > 0:
            self.shared_experts = MLP(
                config.dim,
                config.n_shared_experts * (config.shared_expert_inter_dim or config.moe_inter_dim),
                backend.linear,
                dtype=config.dtype,
                activation=config.shared_expert_activation,
                bias=config.expert_bias,
                swiglu_limit=config.swiglu_limit,
            )
            if config.shared_expert_gate:
                self.shared_expert_gate = initialize_linear_module(
                    backend.linear, config.dim, 1, False, dtype=config.dtype
                )
            else:
                self.shared_expert_gate = None
        else:
            self.shared_experts = None
            self.shared_expert_gate = None

        # When enabled, input is projected to latent space before MoE and back after
        if config.moe_latent_size is not None:
            self.fc1_latent_proj = initialize_linear_module(
                backend.linear, config.dim, config.moe_latent_size, bias=config.expert_bias, dtype=config.dtype
            )
            self.fc2_latent_proj = initialize_linear_module(
                backend.linear, config.moe_latent_size, config.dim, bias=config.expert_bias, dtype=config.dtype
            )
        else:
            self.fc1_latent_proj = None
            self.fc2_latent_proj = None

        # Set during model parallelization (see parallelizer.apply_cp)
        self.cp_mesh: DeviceMesh | None = None

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        cp_mesh: DeviceMesh | None = None,
    ) -> torch.Tensor:
        """Route tokens through shared and routed experts.

        Args:
            x: Input tensor of shape ``[..., hidden]``.
            padding_mask: Boolean tensor matching ``x.shape[:-1]`` where true
                entries are padding.
            cp_mesh: Optional context-parallel mesh used by the router.

        Returns:
            Tensor with the same shape and dtype as ``x``.
        """
        if cp_mesh is None:
            cp_mesh = self.cp_mesh

        # Reshape the inputs to 2-D since we are just distributing tokens.
        shape = x.size()
        num_sequences = sequence_count(shape)
        x = x.view(-1, self.dim)
        if padding_mask is not None:
            token_mask = (~padding_mask).flatten()
        else:
            token_mask = torch.ones(x.size(0), dtype=torch.bool, device=x.device)

        # Apply latent projection before MoE if enabled
        if self.fc1_latent_proj is not None:
            x_latent = self.fc1_latent_proj(x)
        else:
            x_latent = x

        if isinstance(self.experts, GroupedExpertsMoK):
            # MoK requires every EP rank to dispatch the same pre-aligned physical
            # token extent (at least 512 and divisible by 256). Its runtime validates
            # the local extent. THD padding rows remain in dispatch, while token_mask
            # excludes them from router load statistics and auxiliary losses.
            weights, indices, aux_loss = self.gate(x, token_mask, cp_mesh, num_sequences=num_sequences)
            y = self.experts(
                x_latent,
                weights,
                indices,
                self.shared_experts.gate_proj.weight,
                self.shared_experts.up_proj.weight,
                self.shared_experts.down_proj.weight,
            )
            z = None
        else:
            weights, indices, aux_loss = self.gate(x, token_mask, cp_mesh, num_sequences=num_sequences)
            # Shared-expert output (optionally gated). With BackendConfig.shared_expert_overlap the
            # shared experts run on a side stream: they only depend on ``x``, and under expert
            # parallelism the routed path spends most of its time in dispatch / combine
            # communication, which leaves SMs free for the shared-expert GEMMs (Megatron-Core's
            # moe_shared_expert_overlap; Kimi K3's MoE reuses the same helpers). Autograd replays each
            # backward op on the stream its forward op used, so the overlap also covers the
            # recompute and backward passes.
            z = None
            shared_stream = None
            if self.shared_experts is not None:
                if self.backend.shared_expert_overlap and x.is_cuda:
                    z, shared_stream = self._shared_experts_on_side_stream(x)
                else:
                    z = self._shared_expert_output(x)

            # Routed experts on the main stream.
            y = self.experts(x_latent, token_mask, weights, indices)
            if shared_stream is not None:
                z = self._join_shared_experts(z, shared_stream)

        if self.fc2_latent_proj is not None:
            # ``self.experts`` is its own FSDP unit; an ``output_dtype`` in the FSDP
            # MixedPrecisionPolicy (NeMo-RL uses float32) casts its output above the
            # block's compute dtype, and TE/torch linears reject an input dtype that
            # differs from the (param_dtype-cast) weight. Re-enter the compute dtype
            # of the latent input before the back-projection.
            y = self.fc2_latent_proj(y.to(x_latent.dtype))
        if z is not None:
            y = y + z
        return y.view(shape)

    def _shared_expert_output(self, x: torch.Tensor) -> torch.Tensor:
        """Shared-expert output for ``x``, gated by ``shared_expert_gate`` when the model has one."""
        z = self.shared_experts(x)
        if self.shared_expert_gate is not None:
            z = torch.nn.functional.sigmoid(self.shared_expert_gate(x)) * z
        return z

    def _shared_experts_on_side_stream(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.cuda.Stream]:
        """Run the shared experts for ``x`` on the per-device side stream.

        Returns the shared-expert output and the stream it was computed on; the caller runs the routed
        path on the current stream and then joins with ``_join_shared_experts``. Subclasses with their
        own ``forward`` (Kimi K3) reuse both helpers so the stream choreography lives in one place.
        """
        stream = _shared_expert_stream(x.device)
        x_side = _SharedExpertStreamFork.apply(x, stream)
        with torch.cuda.stream(stream):
            z = self._shared_expert_output(x_side)
        return z, stream

    @staticmethod
    def _join_shared_experts(z: torch.Tensor, stream: torch.cuda.Stream) -> torch.Tensor:
        """Return the side-stream shared-expert output ``z`` joined into the current stream (both passes)."""
        return _SharedExpertStreamJoin.apply(z, stream)

    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02) -> None:
        init_weights_fn = partial(_init_weights, buffer_device=buffer_device, init_std=init_std)
        self.apply(init_weights_fn)


def _init_weights(module, buffer_device: torch.device, init_std: float = 0.02):
    def to_local(tensor):
        if isinstance(tensor, DTensor):
            return tensor.to_local()
        else:
            return tensor

    with torch.device(buffer_device):
        if isinstance(module, Gate):
            # Preserve DTensor RNG offsets so FSDP shards do not repeat router rows.
            nn.init.normal_(module.weight, mean=0.0, std=init_std)
            if module.e_score_correction_bias is not None:
                to_local(module.e_score_correction_bias).zero_()
            if module.bias is not None:
                to_local(module.bias).zero_()
        elif isinstance(module, (GroupedExperts, GroupedExpertsDeepEP, GroupedExpertsTE)):
            # Delegate expert initialization to experts.py
            _init_expert_weights(module, buffer_device, init_std)
        elif isinstance(module, GroupedExpertsMoK):
            module.init_weights(buffer_device, init_std)
        elif isinstance(module, MLP):
            to_local(module.down_proj.weight).normal_(mean=0.0, std=init_std)
            to_local(module.up_proj.weight).normal_(mean=0.0, std=init_std)
            if module.gate_proj is not None:
                to_local(module.gate_proj.weight).normal_(mean=0.0, std=init_std)
        elif isinstance(module, MoE):
            if module.shared_expert_gate is not None:
                to_local(module.shared_expert_gate.weight).normal_(mean=0.0, std=init_std)
                if module.shared_expert_gate.bias is not None:
                    to_local(module.shared_expert_gate.bias).zero_()
            if module.fc1_latent_proj is not None:
                to_local(module.fc1_latent_proj.weight).normal_(mean=0.0, std=init_std)
                if module.fc1_latent_proj.bias is not None:
                    to_local(module.fc1_latent_proj.bias).zero_()
            if module.fc2_latent_proj is not None:
                to_local(module.fc2_latent_proj.weight).normal_(mean=0.0, std=init_std)
                if module.fc2_latent_proj.bias is not None:
                    to_local(module.fc2_latent_proj.bias).zero_()
