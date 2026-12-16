# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""A real ``MoEConfig`` for tests that only care about the expert shape."""

from typing import Literal

import torch

from nemo_automodel.components.moe.config import MoEConfig


def make_moe_config(
    *,
    n_routed_experts: int,
    dim: int,
    moe_inter_dim: int,
    expert_activation: Literal["swiglu", "swigluoai", "quick_geglu", "geglu", "relu2"] = "swiglu",
) -> MoEConfig:
    """Build a uniform ``MoEConfig`` with the given expert shape.

    Args:
        n_routed_experts: Number of routed experts in every MoE layer.
        dim: Model hidden size.
        moe_inter_dim: Hidden size of one routed expert.
        expert_activation: Routed-expert activation.

    Returns:
        A config with one routed expert active per token, no shared experts and FP32 weights.
    """
    return MoEConfig(
        n_routed_experts=n_routed_experts,
        n_shared_experts=0,
        n_activated_experts=1,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="softmax",
        route_scale=1.0,
        dim=dim,
        inter_dim=moe_inter_dim,
        moe_inter_dim=moe_inter_dim,
        norm_topk_prob=False,
        expert_activation=expert_activation,
        dtype=torch.float32,
    )
