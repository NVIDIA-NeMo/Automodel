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

"""MoE model configuration."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, TypeAlias

import torch

from nemo_automodel.shared.utils import dtype_from_str

# Scalar MoEConfig fields accepted by model constructors via moe_overrides.
MoEOverrides: TypeAlias = Mapping[str, bool | int | float | str | torch.dtype | None]


def routing_replay_enabled(overrides: MoEOverrides | None) -> bool:
    """Read the replay switch for models with otherwise fixed routing and expert settings."""
    if not overrides:
        return False
    unsupported = set(overrides) - {"enable_routing_replay"}
    if unsupported:
        raise ValueError(f"This model only supports enable_routing_replay in moe_overrides, got {sorted(unsupported)}")
    enabled = overrides["enable_routing_replay"]
    if not isinstance(enabled, bool):
        raise ValueError("enable_routing_replay must be a boolean")
    return enabled


@dataclass(kw_only=True)
class MoEConfig:
    """Configuration for routed and shared MoE expert modules."""

    n_routed_experts: int
    n_shared_experts: int
    n_activated_experts: int
    n_expert_groups: int
    n_limited_groups: int
    train_gate: bool
    gate_bias_update_factor: float
    aux_loss_coeff: float
    score_func: str
    route_scale: float
    dim: int
    inter_dim: int
    moe_inter_dim: int
    norm_topk_prob: bool
    router_bias: bool = False
    expert_bias: bool = False
    expert_activation: Literal["swiglu", "swigluoai", "quick_geglu", "geglu", "relu2"] = "swiglu"
    # Preserve models whose low-precision numerics require routing after the down projection.
    apply_router_weight_after_down: bool = False
    activation_alpha: float = 1.702
    activation_limit: float = 7.0
    # When > 0, ``expert_activation="swiglu"`` dispatches to a clamped FP32
    # variant (gate clamped at max=limit, up clamped at +/-limit) matching
    # DeepSeek V4's official ``Expert.forward`` with ``swiglu_limit``.
    # Default 0.0 preserves the existing ``weighted_bias_swiglu_impl`` path.
    swiglu_limit: float = 0.0
    # Step-5 clamps silu(gate); DeepSeek V4 clamps gate before SiLU.
    swiglu_clamp_after_activation: bool = False
    softmax_before_topk: bool = False
    router_weights_fp32: bool = False
    router_weight_uses_score_correction_bias: bool = False
    dtype: str | torch.dtype = torch.bfloat16
    # Storage dtype for the router gate parameters. None inherits ``dtype``.
    # Models whose checkpoints store the gate in fp32 (e.g. MiniMax-M2) set
    # this so the gate is fp32 from allocation on every construction path,
    # keeping FSDP dtype groups uniform with the fp32 correction-bias buffer.
    gate_dtype: str | torch.dtype | None = None
    shared_expert_gate: bool = False
    shared_expert_inter_dim: int | None = None
    shared_expert_activation: str = "swiglu"  # Activation for shared experts ("swiglu" or "relu2")
    force_e_score_correction_bias: bool = False  # Force creation of e_score_correction_bias buffer
    moe_latent_size: int | None = None
    # Rollout Routing Replay (R3): when True, each gate records/replays its top-k
    # expert selection so RL training reuses the rollout's routing decisions. See
    # nemo_automodel.components.moe.router_replay.
    enable_routing_replay: bool = False
    # Optional per-layer configs for models whose MoE layers differ in expert count, width or
    # top-k. Keys are backbone layer indices. When None, every MoE layer uses this config.
    layer_configs: dict[int, "MoEConfig"] | None = None

    def for_layer(self, layer_idx: int | str) -> "MoEConfig":
        """Return the config for one backbone layer (self when layers are uniform)."""
        if not self.layer_configs:
            return self
        return self.layer_configs[int(layer_idx)]

    @property
    def routed_expert_counts(self) -> list[int]:
        """Distinct routed-expert counts across MoE layers."""
        if not self.layer_configs:
            return [self.n_routed_experts]
        return sorted({c.n_routed_experts for c in self.layer_configs.values()})

    @property
    def expert_dim(self) -> int:
        """Dimension used for expert projections (latent size when set, otherwise model dim)."""
        return self.moe_latent_size if self.moe_latent_size is not None else self.dim

    def __post_init__(self):
        if isinstance(self.dtype, str):
            self.dtype = dtype_from_str(self.dtype, default=torch.bfloat16)
        if isinstance(self.gate_dtype, str):
            self.gate_dtype = dtype_from_str(self.gate_dtype, default=torch.bfloat16)


@dataclass
class MoEMetricsConfig:
    """Configuration for MoE load balance metrics logging.

    Attributes:
        enabled: Whether to enable load balance metric tracking.
        mode: Logging mode - "brief" for scalar line charts only,
            "detailed" adds per-layer breakdowns.
        detailed_every_steps: How often to log detailed metrics (only used when mode="detailed").
            None means every step.
        router_update_ratio: Measure relative router parameter changes per optimizer step.
        router_topk_overlap: Compare fixed-input routes against initial expert selections.
        router_topk_overlap_interval: Optimizer steps between routing probes.
        top_k_experts: Number of top (highest) and bottom (lowest) utilization experts
            to emit per layer. Reduces wandb key count for models with many experts.
            Set to 0 to disable per-expert utilization logging entirely.
    """

    enabled: bool = False
    mode: str = "brief"
    detailed_every_steps: int | None = None
    top_k_experts: int = 0
    router_update_ratio: bool = False
    router_topk_overlap: bool = False
    router_topk_overlap_interval: int = 50

    def __post_init__(self) -> None:
        if self.router_topk_overlap and self.router_topk_overlap_interval < 1:
            raise ValueError("router_topk_overlap_interval must be positive")


@dataclass(kw_only=True, frozen=True)
class NcclEpConfig:
    """Configuration for the optional NCCL-EP token dispatcher (``dispatcher="nccl_ep"``).

    Every EP rank and every NCCL-EP layer in a process must use the same settings.
    NCCL-EP sizes its dispatch and combine kernels itself; its ``NCCL_EP_COMM_SMS``
    environment variable tunes that budget.

    Attributes:
        max_tokens_per_rank: Upper bound on tokens entering one MoE layer per
            microbatch on one rank, including masked tokens. Required when selecting
            NCCL-EP. The transport rounds it up to a multiple of 64; inputs may be
            shorter. Receive buffers remain dropless and are sized per dispatch.
    """

    max_tokens_per_rank: int | None = None

    def __post_init__(self) -> None:
        """Validate settings that do not depend on a CUDA device or EP group."""
        if self.max_tokens_per_rank is not None and self.max_tokens_per_rank <= 0:
            raise ValueError("nccl_ep.max_tokens_per_rank must be positive")
