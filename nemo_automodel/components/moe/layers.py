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
from contextlib import ExitStack
from functools import lru_cache, partial
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Partial, Replicate
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack, _pop_mode, _pop_mode_temporarily, _push_mode
from torch.utils.checkpoint import _CachedTorchDispatchMode, _CachingTorchDispatchMode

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
from nemo_automodel.components.moe.router_replay import RouterReplay, replay_and_gather


def sqrt_softplus_stable(scores: torch.Tensor) -> torch.Tensor:
    """Compute sqrt(softplus(scores)) with stable FP32 negative-tail gradients.

    Below -20, exp(scores / 2) avoids both softplus underflow and an overflowing
    sqrt backward intermediate. Its relative approximation error is below 1e-9.
    Both branches are bounded before evaluation so an unselected torch.where
    branch cannot introduce a singular backward.

    Args:
        scores: Floating-point tensor of shape [...], with arbitrary dimensions,
            containing local router logits. Computation casts the input to FP32.

    Returns:
        FP32 tensor of shape [...] on the input device, without mutating scores.
    """
    values = scores.float()
    is_tail = values < -20.0
    regular = F.softplus(torch.where(is_tail, -20.0, values)).sqrt()
    negative = (0.5 * torch.where(is_tail, values, -20.0)).exp()
    return torch.where(is_tail, negative, regular)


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


# A cold Inductor autotune can zero a scratch tensor only during checkpoint replay.
# Use the pointwise launch heuristic so selective checkpointing sees the same ops.
@torch.compile(fullgraph=True, options={"triton.autotune_pointwise": False})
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


@lru_cache(maxsize=4)
def _shuffled_expert_indices(
    tokens: int, experts: int, top_k: int, offset: int, seed: int, device: torch.device
) -> torch.Tensor:
    """Cache the shuffled routing table shared by layers with the same key.

    Returns:
        Rank-local ``torch.long`` table on ``device`` of shape [capacity, top_k],
        where ``tokens`` specifies the capacity. Each row represents a token and
        each column an expert choice. Layers must treat this storage as read-only.
        For T active tokens the gate returns an independently writable [T, top_k]
        clone of the prefix.
    """
    # The shortest block ending at both an expert cycle and a token boundary
    # has lcm(experts, top_k) slots. Repeat one permutation within a block so
    # a token straddling two cycles cannot pick an expert twice.
    block = math.lcm(experts, top_k)
    slots = tokens * top_k
    blocks = (slots + block - 1) // block
    # Only cache misses build a table. Exclude that work from the router's
    # selective checkpoint recording so eviction cannot change the replay.
    modes = _get_current_dispatch_mode_stack()
    sac_modes = (_CachingTorchDispatchMode, _CachedTorchDispatchMode)
    first_sac = next((i for i, mode in enumerate(modes) if isinstance(mode, sac_modes)), len(modes))
    with ExitStack() as restore:
        # Leave lower modes in place and preserve any modes nested inside SAC.
        for _ in modes[first_sac:]:
            restore.enter_context(_pop_mode_temporarily())
        for mode in modes[first_sac:]:
            if not isinstance(mode, sac_modes):
                _push_mode(mode)
                restore.callback(_pop_mode)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        keys = torch.rand((blocks, experts), generator=generator, device="cpu", dtype=torch.float32)
        permutations = keys.argsort(dim=1)
        indices = permutations.repeat(1, block // experts).flatten()[:slots]
        return (indices + offset).view(tokens, top_k).to(device)


class FakeBalancedGate(nn.Module):
    """
    Load balanced gate implementation, spreads tokens uniformly across all experts.
    The rationale for this class is to do performance experiments to understand
    how the load imbalance with real data is impacting end-to-end performance.

    The default sequential pattern cycles over contiguous expert IDs.
    The shuffled pattern changes the permutation at each complete block,
    keeping expert counts within one assignment before padding is masked.
    Tables repeat across forwards and checkpoint recomputation.

    When ``noise > 0``, random perturbation is added to mimic realistic routing
    imbalance.  A noise value of 0.0 gives perfectly balanced assignment, while
    1.0 gives fully random expert selection and non-uniform weights.
    """

    def __init__(
        self,
        config: MoEConfig,
        skip_first_n_experts: int = 0,
        noise: float = 0.0,
        pattern: Literal["sequential", "shuffled"] = "sequential",
    ) -> None:
        super().__init__()
        self.n_routed_experts = config.n_routed_experts
        self.n_activated_experts = config.n_activated_experts
        self.skip_first_n_experts = skip_first_n_experts
        self.noise = noise
        self.pattern = pattern
        self.routing_seed = 0
        if pattern == "shuffled" and not 0 < self.n_activated_experts <= self.n_routed_experts - skip_first_n_experts:
            raise ValueError("Shuffled routing requires top-k between one and the number of available experts")
        self.bias_update_factor = 0.0

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        cp_mesh: DeviceMesh | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Forward pass for the gating mechanism.

        Args:
            x (torch.Tensor): Input tensor.
            token_mask (torch.Tensor): Boolean mask indicating valid tokens.
            cp_mesh (Optional[DeviceMesh]): Device mesh for context parallel computation.

        Returns:
            weights (torch.Tensor): Routing weights for the selected experts.
            indices (torch.Tensor): Indices of the selected experts.
            aux_loss (Optional[torch.Tensor]): Auxiliary loss for load balancing.
        """
        del token_mask
        del cp_mesh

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
            if self.pattern == "shuffled":
                # Nearby packed lengths share a power-of-two table. Clone only the active prefix
                # so in-place masking by the dispatcher cannot modify the cached IDs.
                capacity = 1 << (max(1, n_tokens) - 1).bit_length()
                indices = _shuffled_expert_indices(
                    capacity, available_experts, a_exp, self.skip_first_n_experts, self.routing_seed, x.device
                )[:n_tokens].clone()
            else:
                indices = (
                    torch.arange(n_tokens * a_exp, device=x.device).view(-1, a_exp) % available_experts
                ) + self.skip_first_n_experts

        return weights.type_as(x), indices, None

    def update_bias(self) -> None:
        pass

    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02) -> None:
        self.apply(partial(_init_weights, buffer_device=buffer_device, init_std=init_std))


def _mask_unselected_groups(scores_for_choice: torch.Tensor, group_idx: torch.Tensor) -> torch.Tensor:
    """Mask experts outside the selected routing groups with ``-inf``.

    Args:
        scores_for_choice: Grouped selection scores of shape ``[tokens, n_groups, experts_per_group]``.
        group_idx: Integer tensor of shape ``[tokens, topk_groups]`` containing selected group IDs.

    Returns:
        Flattened selection scores of shape ``[tokens, n_experts]`` with unselected groups set to
        ``-inf``, without mutating ``scores_for_choice``.
    """
    unselected = scores_for_choice.new_ones(
        scores_for_choice.shape[:2],
        dtype=torch.bool,
    ).scatter_(1, group_idx, False)
    return scores_for_choice.masked_fill(unselected.unsqueeze(-1), float("-inf")).flatten(1)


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
        self.norm_topk_prob = config.norm_topk_prob
        self._normalization_eps: float | None = 1e-20 if self.norm_topk_prob and self.topk > 1 else None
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

        # Load balance tracking (enabled externally via enable_load_balance_tracking)
        self._track_load_balance: bool = False
        self._last_expert_load: torch.Tensor | None = None
        self._last_aux_loss: torch.Tensor | None = None

        # Rollout Routing Replay (R3): owns a handle only when enabled so the
        # default routing path stays a no-op.
        self.router_replay = RouterReplay() if config.enable_routing_replay else None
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

        if checkpoint_bias is not None and target_bias is not None:
            # Rebuild the FP32 accumulator from the restored buffer on the next
            # update. A partial load without the bias must preserve it.
            self.e_score_correction_bias_master = None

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

    def _grouped_topk(self, scores: torch.Tensor, *, sorted: bool, use_max: bool = False) -> torch.Tensor:
        """Select experts after restricting each token to its highest-scoring groups.

        Args:
            scores: Selection scores of shape [tokens, experts], including any correction bias.
            sorted: Whether to sort the selected groups and experts.
            use_max: Rank groups by their maximum score instead of the sum of their best two.

        Returns:
            Expert IDs of shape [tokens, topk].
        """
        if self.n_groups > 1 and self.topk_groups != self.n_groups:
            grouped = scores.unflatten(-1, (self.n_groups, -1))
            group_scores = grouped.amax(dim=-1) if use_max else grouped.topk(2, dim=-1).values.sum(dim=-1)
            group_idx = group_scores.topk(self.topk_groups, dim=-1, sorted=sorted).indices
            scores = _mask_unselected_groups(grouped, group_idx)
        return torch.topk(scores, self.topk, dim=-1, sorted=sorted).indices

    def _select_experts(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute live scores and the native selection, before routing replay.

        Args:
            logits: Local router logits of shape [tokens, experts].

        Returns:
            Scores used for weighting of shape [tokens, experts] and native expert
            IDs of shape [tokens, topk]. Selection-only biases never enter the weights.
        """
        if self.score_func == "softmax":
            scores = logits.softmax(dim=-1, dtype=self.score_dtype)
            return scores, torch.topk(scores, self.topk, dim=-1).indices

        correction = self._local_score_correction_bias()
        if self.score_func == "sqrtsoftplus":
            scores = sqrt_softplus_stable(logits)
            choice = scores if correction is None else scores + correction
            return scores, torch.topk(choice, self.topk, dim=-1).indices

        if self.score_func == "softmax_with_bias":
            scores = logits.softmax(dim=-1, dtype=self.score_dtype)
        else:
            # Scoring in bf16 can flip near-tied correction-bias selections.
            scores = torch.sigmoid(logits.to(dtype=self.score_dtype))
        choice = scores if correction is None else scores + correction
        if self.score_func in ("sigmoid_with_bias", "softmax_with_bias"):
            indices = self._grouped_topk(choice, sorted=self.score_func == "softmax_with_bias")
        else:
            indices = self._grouped_topk(choice, sorted=True, use_max=correction is None)
            if self.router_weight_uses_score_correction_bias:
                scores = choice
        return scores, indices

    def _route_scores(self, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Replay the selection before computing weights from live scores.

        Args:
            scores: Local router logits of shape [tokens, experts].

        Returns:
            Routing weights and expert IDs of shape [tokens, topk], and scores
            for the auxiliary loss of shape [tokens, experts] when needed, otherwise None.
        """
        if self.score_func == "softmax" and not self.softmax_before_topk:
            values, indices = torch.topk(scores, k=self.topk, dim=-1)
            values, indices = replay_and_gather(self.router_replay, scores, indices, topk_values=values)
            # Keep the graph boundary's tensor outputs stable across train/eval.
            # Beam's normalized top-1 weight also needs the full probability.
            needs_scores = self.use_routing_core or (self.training and self.aux_loss_coeff > 0)
            if self.topk == 1 and self._normalization_eps is not None:
                original_scores = scores.softmax(dim=-1, dtype=self.score_dtype)
                weights = original_scores.gather(1, indices)
            else:
                original_scores = scores.softmax(dim=-1, dtype=self.score_dtype) if needs_scores else None
                weights = values.softmax(dim=1, dtype=self.score_dtype)
        else:
            original_scores, indices = self._select_experts(scores)
            weights, indices = replay_and_gather(self.router_replay, original_scores, indices)

        if self._normalization_eps is not None:
            denom_w = weights.sum(dim=-1, keepdim=True) + self._normalization_eps
            weights = weights / denom_w
            if original_scores is not None:
                denom_s = original_scores.sum(dim=-1, keepdim=True) + self._normalization_eps
                original_scores = original_scores / denom_s

        weights = weights * self.route_scale
        return weights, indices, original_scores

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        cp_mesh: DeviceMesh | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Forward pass for the gating mechanism.

        Args:
            x: Tensor of shape [tokens, hidden] containing local token states.
            token_mask: Boolean tensor of shape [tokens] indicating valid tokens.
            cp_mesh (Optional[DeviceMesh]): Device mesh for context parallel computation.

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

        if self._track_load_balance or (self.training and (self.bias_update_factor > 0 or self.aux_loss_coeff > 0)):
            expert_load = self._compute_expert_load(indices, token_mask)

        if self._track_load_balance:
            self._last_expert_load = expert_load.detach()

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
            if original_scores is None:
                raise RuntimeError("The auxiliary loss requires scores for all experts.")
            if self.gate_precision is not None and not self.router_weights_fp32:
                original_scores = original_scores.to(dtype=original_dtype)
            aux_loss = self._compute_aux_loss(original_scores, expert_load, token_mask, cp_mesh)
            # Scale the aux_loss by the number of tokens.
            # Training scales all gradients by 1/(number of tokens).
            # To correct this scaling, we need to scale the aux_loss by number of tokens here.
            weights = MoEAuxLossAutoScaler.apply(weights, self.aux_loss_coeff * aux_loss)

        if self._track_load_balance and aux_loss is not None:
            self._last_aux_loss = aux_loss.detach()

        if self.router_weights_fp32:
            return weights.float(), indices, aux_loss
        return weights.type_as(x), indices, aux_loss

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


class FP32TopKGate(Gate):
    """Bias-free FP32 projection and selected weights, without auxiliary loss or load updates."""

    def forward(
        self, hidden_states: torch.Tensor, token_mask: torch.Tensor, cp_mesh: DeviceMesh | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """Route every local token, including masked rows.

        Args:
            hidden_states: Tensor of shape [tokens, hidden].
            token_mask: Unused boolean tensor of shape [tokens].
            cp_mesh: Unused context-parallel mesh.

        Returns:
            FP32 weights and integer IDs of shape [tokens, topk], followed by None.
        """
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            logits = F.linear(hidden_states.float(), self.weight.float())
        scores, indices = self._select_experts(logits)
        weights, indices = replay_and_gather(self.router_replay, scores, indices)
        if self._normalization_eps is not None:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + self._normalization_eps)
        return weights * self.route_scale, indices, None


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

    def __init__(self, config: MoEConfig, backend: BackendConfig, *, gate: nn.Module | None = None) -> None:
        """Construct the experts and install a single router.

        Args:
            config: Routing and expert settings.
            backend: Kernel and dispatch settings.
            gate: Model-owned router. Pass it here so only the active gate registers
                for routing replay. If omitted, use the backend's default or fake gate.
        """
        super().__init__()
        self.backend = backend
        self.dim = config.dim
        self.n_routed_experts = config.n_routed_experts
        self.n_activated_experts = config.n_activated_experts

        resident = backend.te_nvfp4 is not None and backend.te_nvfp4.resident_weights
        te_experts_cls = GroupedExpertsTE
        if resident:
            from nemo_automodel.components.moe.quantized_experts import GroupedExpertsTENVFP4

            te_experts_cls = GroupedExpertsTENVFP4

        if gate is not None:
            self.gate = gate
        elif backend.fake_balanced_gate:
            self.gate = FakeBalancedGate(config, noise=backend.fake_gate_noise, pattern=backend.fake_gate_pattern)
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
                self.experts = te_experts_cls(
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

        if resident and not isinstance(self.experts, te_experts_cls):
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
        *,
        visit: int | None = None,
    ) -> torch.Tensor:
        """Route tokens through shared and routed experts.

        Args:
            x: Input tensor of shape ``[..., hidden]``.
            padding_mask: Boolean tensor matching ``x.shape[:-1]`` where true
                entries are padding.
            cp_mesh: Optional context-parallel mesh used by the router.
            visit: Zero-based pass of this layer in a looped model.

        Returns:
            Tensor with the same shape and dtype as ``x``.
        """
        # Set the visit inside the checkpointed call so backward recomputation
        # replays this pass, even when only the MoE submodule is checkpointed.
        if visit is not None and isinstance(self.gate, Gate) and self.gate.router_replay is not None:
            self.gate.router_replay.visit = visit

        if cp_mesh is None:
            cp_mesh = self.cp_mesh

        # Reshape the inputs to 2-D since we are just distributing tokens.
        shape = x.size()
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
            weights, indices, aux_loss = self.gate(x, token_mask, cp_mesh)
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
            weights, indices, aux_loss = self.gate(x, token_mask, cp_mesh)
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
