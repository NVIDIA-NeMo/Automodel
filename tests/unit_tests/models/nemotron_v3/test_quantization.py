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

"""Frozen mixed-precision Lightning projections and their LoRA gradients."""

import pytest
import torch
from torch import nn

from nemo_automodel.components._peft.lora import patch_linear_module
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM
from nemo_automodel.components.models.nemotron_v3.quantization import ModelOptLinear
from nemo_automodel.components.moe.experts import GroupedExperts, GroupedExpertsDeepEP
from nemo_automodel.components.moe.nvfp4_state_dict import CheckpointTensorSpec
from nemo_automodel.components.moe.quantized_experts import (
    GroupedExpertsDeepEPNVFP4,
    GroupedExpertsNVFP4,
    packed_expert_parameters,
)
from tests.unit_tests.models.nemotron_v3.test_nemotron_v3_model import MockNemotronV3Config


def _mixed_precision_manifest() -> dict:
    """The quantization block of a Lightning export: packed routed and shared experts and a packed head."""
    routed = {f"backbone.layers.0.mixer.experts.{i}.{proj}" for i in range(4) for proj in ("up_proj", "down_proj")}
    targets = sorted(
        routed
        | {
            "backbone.layers.0.mixer.shared_experts.up_proj",
            "backbone.layers.0.mixer.shared_experts.down_proj",
            "lm_head",
        }
    )
    return {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": dict.fromkeys(targets, {"quant_algo": "W4A16_NVFP4", "group_size": 16}),
        "kv_cache_scheme": {"dynamic": False, "num_bits": 8, "type": "float"},
        "config_groups": {
            "packed": {
                "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                "targets": targets,
            }
        },
    }


def _model(dispatcher: str, quantized: bool = True) -> NemotronHForCausalLM:
    config = MockNemotronV3Config(
        num_hidden_layers=1,
        layers_block_type=["moe"],
        n_routed_experts=4,
        **({"quantization_config": _mixed_precision_manifest()} if quantized else {}),
    )
    backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch", experts="torch_mm", dispatcher=dispatcher)
    with torch.device("meta"):
        return NemotronHForCausalLM(config, backend=backend)


def test_mixed_checkpoint_builds_packed_deepep_experts_before_dispatcher_init(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nemo_automodel.components.moe.layers.get_world_size_safe", lambda: 4)
    experts = _model("hybridep").model.layers["0"].mixer.experts
    assert type(experts) is GroupedExpertsDeepEPNVFP4
    assert experts.token_dispatcher is None
    assert not hasattr(experts, "gate_and_up_projs")
    assert type(_model("hybridep", quantized=False).model.layers["0"].mixer.experts) is GroupedExpertsDeepEP


def test_mixed_checkpoint_builds_packed_experts_and_names_their_checkpoint_tensors() -> None:
    """The model reads its quantization block: packed routed experts, and the tensors the checkpoint must hold."""
    model = _model("torch")
    experts = model.model.layers["0"].mixer.experts
    assert type(experts) is GroupedExpertsNVFP4
    assert not hasattr(experts, "gate_and_up_projs")
    expected = model.state_dict_adapter.expected_expert_tensors()
    hidden, inter = model.config.hidden_size, model.config.moe_intermediate_size
    assert len(expected) == 4 * 2 * 3
    prefix = "backbone.layers.0.mixer.experts.3.up_proj"
    assert expected[f"{prefix}.weight"] == CheckpointTensorSpec(
        dtypes=(torch.uint8, torch.int8), shape=(inter, hidden // 2)
    )
    assert expected[f"{prefix}.weight_scale"] == CheckpointTensorSpec(
        dtypes=(torch.float8_e4m3fn,), shape=(inter, hidden // 16)
    )
    assert expected[f"{prefix}.weight_scale_2"] == CheckpointTensorSpec(dtypes=(torch.float32,), num_values=1)
    # An unquantized checkpoint: unquantized experts, and no tensor the load has to find packed.
    unquantized = _model("torch", quantized=False)
    assert type(unquantized.model.layers["0"].mixer.experts) is GroupedExperts
    assert unquantized.state_dict_adapter.expected_expert_tensors() == {}


def test_w4a16_uses_each_blocks_own_scale() -> None:
    linear = ModelOptLinear(nn.Linear(32, 2, bias=False), "W4A16_NVFP4")
    linear.weight.fill_(0x22)  # Both E2M1 nibbles encode +1.
    linear.weight_scale.copy_(torch.tensor([[1.0, 4.0], [2.0, 8.0]]))
    linear.weight_scale_2.fill_(0.5)

    # A basis vector selects one weight column from each output row.
    expected = torch.tensor([[0.5, 1.0]] * 16 + [[2.0, 4.0]] * 16)
    torch.testing.assert_close(linear(torch.eye(32)), expected, atol=0, rtol=0)


def test_w4a16_lora_preserves_packed_base_forward_and_gradient():
    linear = ModelOptLinear(nn.Linear(16, 4, bias=False), "W4A16_NVFP4")
    linear.weight.fill_(0x52)  # low nibble 2 = +1, high nibble 5 = +3
    linear.weight_scale.fill_(2)
    linear.weight_scale_2.fill_(0.5)
    linear = patch_linear_module(linear, dim=2, alpha=2, lora_dtype=torch.float32, use_triton=False)
    with torch.no_grad():
        linear.lora_A.weight.fill_(0.5)
        linear.lora_B.weight.fill_(0.25)
    x = torch.arange(1.0, 17.0).requires_grad_()
    expected = torch.tensor([1.0, 3.0] * 8) + 0.25
    out = linear(x[None, :])
    torch.testing.assert_close(out, torch.dot(x, expected).expand(1, 4))
    out.sum().backward()
    torch.testing.assert_close(x.grad, 4 * expected)
    assert all(linear.get_parameter(k).grad is None for k in linear.packed_parameter_names())
    assert linear.lora_A.weight.grad.abs().sum() > 0 and linear.lora_B.weight.grad.abs().sum() > 0


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="FP8 scaled GEMM needs Hopper or newer",
)
def test_mamba_static_fp8_inputs_and_input_gradient():
    linear = ModelOptLinear(nn.Linear(16, 16, bias=False, device="cuda"), "FP8")
    linear.weight.copy_(torch.eye(16, device="cuda"))
    linear.input_scale.fill_(0.5)
    linear.weight_scale.fill_(2.0)
    x = torch.tensor([0.53, 1.07, 224.0, 300.0] * 4, dtype=torch.bfloat16, device="cuda").repeat(16, 1).requires_grad_()
    # Divide by 0.5, round to E4M3 (1.0625 rounds to even at 1), saturate at 448, then apply both scales.
    expected = torch.tensor([1.0, 2.25, 448.0, 448.0] * 4, dtype=x.dtype, device=x.device)
    out = linear(x)
    torch.testing.assert_close(out, expected.expand_as(out), atol=0, rtol=0)
    out.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 2))
    assert all(p.grad is None for p in linear.parameters())


def test_unrelated_linear_with_packed_parameter_names_remains_dense() -> None:
    class DenseLinear(nn.Linear):
        def packed_parameter_names(self) -> tuple[str, ...]:
            return ("weight",)

    linear = DenseLinear(4, 4, bias=False)
    assert not packed_expert_parameters(linear)
    patched = patch_linear_module(linear, dim=2, alpha=2, use_triton=False)
    torch.testing.assert_close(patched.materialize_effective_weight(), linear.weight)
