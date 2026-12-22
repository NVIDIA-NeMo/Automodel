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

import torch
from transformers import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHTopkRouter

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM, NemotronV3Model
from nemo_automodel.components.moe.config import MoEConfig


def _make_moe_config(**overrides) -> NemotronHConfig:
    defaults = dict(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=2,
        layers_block_type=["moe", "attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        moe_intermediate_size=32,
        moe_shared_expert_intermediate_size=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        mlp_bias=False,
        layer_norm_epsilon=1e-5,
        dtype=torch.bfloat16,
    )
    defaults.update(overrides)
    return NemotronHConfig(**defaults)


def _make_backend() -> BackendConfig:
    return BackendConfig(
        linear="torch",
        attn="sdpa",
        rms_norm="torch",
        dispatcher="torch",
        fake_balanced_gate=False,
        enable_hf_state_dict_adapter=False,
    )


def test_router_weights_stay_fp32_for_bf16_inputs_and_match_hf():
    """Nemotron v3 default MoE config preserves selected routing weights in FP32."""
    config = _make_moe_config()
    model = NemotronV3Model(config, backend=_make_backend())
    causal_lm = NemotronHForCausalLM(config, backend=_make_backend())

    assert model.moe_config is not None
    assert model.moe_config.router_weights_fp32 is True
    assert causal_lm.model.moe_config is not None
    assert causal_lm.model.moe_config.router_weights_fp32 is True

    gate = model.layers["0"].mixer.gate
    assert gate.router_weights_fp32 is True

    hf_router = NemotronHTopkRouter(config)
    torch.manual_seed(0)
    weight = torch.randn(config.n_routed_experts, config.hidden_size, dtype=torch.bfloat16)
    bias = torch.tensor([0.05, -0.02, 0.03, -0.01, 0.04, -0.03, 0.02, 0.01], dtype=torch.float32)
    with torch.no_grad():
        gate.weight.copy_(weight)
        gate.e_score_correction_bias.copy_(bias)
        hf_router.weight.copy_(weight.float())
        hf_router.e_score_correction_bias.copy_(bias)

    x_bf16 = torch.randn(6, config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    token_mask = torch.ones(6, dtype=torch.bool)
    weights, indices, _ = gate(x_bf16, token_mask, cp_mesh=None)
    ref_weights, ref_indices, _ = gate(x_bf16.detach().float(), token_mask, cp_mesh=None)
    _, hf_weights, hf_indices = hf_router(x_bf16.detach())

    assert weights.dtype == torch.float32
    torch.testing.assert_close(indices, ref_indices)
    torch.testing.assert_close(weights, ref_weights, rtol=0, atol=0)

    # HF topk uses sorted=False, so compare per-token weight/index pairs sorted by expert id.
    am_order = indices.argsort(dim=-1)
    hf_order = hf_indices.argsort(dim=-1)
    torch.testing.assert_close(indices.gather(1, am_order), hf_indices.gather(1, hf_order))
    torch.testing.assert_close(
        weights.gather(1, am_order),
        hf_weights.gather(1, hf_order),
        rtol=1e-6,
        atol=1e-6,
    )

    weights.sum().backward()
    assert x_bf16.grad is not None
    assert x_bf16.grad.dtype == torch.bfloat16
    assert torch.isfinite(x_bf16.grad).all()


def test_router_weights_fp32_respects_overrides_and_explicit_moe_config():
    """Explicit moe_overrides or moe_config can still disable router_weights_fp32."""
    config = _make_moe_config()

    overridden = NemotronV3Model(config, backend=_make_backend(), moe_overrides={"router_weights_fp32": False})
    assert overridden.moe_config is not None
    assert overridden.moe_config.router_weights_fp32 is False
    gate = overridden.layers["0"].mixer.gate
    x = torch.randn(4, config.hidden_size, dtype=torch.bfloat16)
    weights, _, _ = gate(x, torch.ones(4, dtype=torch.bool), cp_mesh=None)
    assert weights.dtype == torch.bfloat16

    explicit_cfg = MoEConfig(
        n_routed_experts=config.n_routed_experts,
        n_shared_experts=1,
        n_activated_experts=config.num_experts_per_tok,
        n_expert_groups=config.n_group,
        n_limited_groups=config.topk_group,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="sigmoid",
        route_scale=config.routed_scaling_factor,
        dim=config.hidden_size,
        inter_dim=config.intermediate_size,
        moe_inter_dim=config.moe_intermediate_size,
        norm_topk_prob=config.norm_topk_prob,
        router_bias=False,
        expert_bias=config.mlp_bias,
        expert_activation="relu2",
        dtype=config.torch_dtype,
        shared_expert_gate=False,
        shared_expert_inter_dim=config.moe_shared_expert_intermediate_size,
        shared_expert_activation="relu2",
        force_e_score_correction_bias=True,
        router_weights_fp32=False,
    )
    explicit_model = NemotronV3Model(config, backend=_make_backend(), moe_config=explicit_cfg)
    assert explicit_model.moe_config is not None
    assert explicit_model.moe_config.router_weights_fp32 is False
    assert explicit_model.layers["0"].mixer.gate.router_weights_fp32 is False


def test_router_weights_fp32_preserved_in_per_layer_block_configs():
    """Per-layer block_configs MoE layers inherit router_weights_fp32=True."""
    config = _make_moe_config(
        layers_block_type=["moe", "moe"],
        num_hidden_layers=2,
        block_configs=[
            {"n_routed_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32},
            {"n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 64},
        ],
    )
    del config.n_routed_experts
    del config.num_experts_per_tok
    del config.moe_intermediate_size

    model = NemotronV3Model(config, backend=_make_backend())
    assert model.moe_config is not None
    assert model.moe_config.router_weights_fp32 is True
    assert model.moe_config.for_layer(0).router_weights_fp32 is True
    assert model.moe_config.for_layer(1).router_weights_fp32 is True
    assert model.layers["0"].mixer.gate.router_weights_fp32 is True
    assert model.layers["1"].mixer.gate.router_weights_fp32 is True
