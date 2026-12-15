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

"""CPU regression tests for Qwen3.5-MoE performance optimizations."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("transformers.models.qwen3_5_moe")

from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_5_moe.cp_linear_attn import CPAwareGatedDeltaNet
from nemo_automodel.components.models.qwen3_5_moe.model import Qwen3_5MoeTextModelBackend
from nemo_automodel.components.models.qwen3_next.layers import Qwen3NextBackendRMSNormGated


def _tiny_qwen3_5_text_config() -> Qwen3_5MoeTextConfig:
    return Qwen3_5MoeTextConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=32,
        rms_norm_eps=1e-6,
        router_aux_loss_coef=0.01,
        pad_token_id=0,
        layer_types=["linear_attention", "full_attention"],
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        use_cache=False,
    )


def test_cp_aware_gdn_routes_norm_through_backend_dispatch():
    cfg = _tiny_qwen3_5_text_config()
    gdn_fp32 = CPAwareGatedDeltaNet(cfg, layer_idx=0, backend=BackendConfig(rms_norm="torch_fp32"))
    gdn_bf16 = CPAwareGatedDeltaNet(cfg, layer_idx=0, backend=BackendConfig(rms_norm="torch"))
    assert isinstance(gdn_fp32.norm, Qwen3NextBackendRMSNormGated)
    assert "norm.weight" in dict(gdn_fp32.named_parameters())

    x = torch.randn(8, 8, dtype=torch.bfloat16)
    gate = torch.randn(8, 8, dtype=torch.bfloat16)
    out_fp32 = gdn_fp32.norm(x, gate)
    out_bf16 = gdn_bf16.norm(x, gate)

    assert out_fp32.dtype == torch.bfloat16
    assert out_bf16.dtype == torch.bfloat16
    torch.testing.assert_close(out_bf16, out_fp32, atol=2e-2, rtol=2e-2)


def test_qwen3_5_moe_text_backend_propagates_norm_settings():
    cfg = _tiny_qwen3_5_text_config()
    backend = BackendConfig(
        linear="torch",
        attn="sdpa",
        rms_norm="torch",
        compile_norm=False,
        experts="torch",
        dispatcher="torch",
        fake_balanced_gate=False,
        enable_hf_state_dict_adapter=False,
    )
    model = Qwen3_5MoeTextModelBackend(cfg, backend)
    assert model.norm._native is True
    assert model.layers["0"].input_layernorm._native is True
    assert model.layers["0"].linear_attn.norm._native is True
    assert model.layers["1"].self_attn.q_norm._native is True
