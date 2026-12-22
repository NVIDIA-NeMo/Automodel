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

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch import nn
from transformers import NemotronHConfig

from nemo_automodel import NeMoAutoModelForCausalLM
from nemo_automodel.components._peft.lora import PeftConfig, patch_linear_module
from nemo_automodel.components.checkpoint import checkpointing
from nemo_automodel.components.distributed.config import DistributedSetup
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM
from nemo_automodel.components.models.nemotron_v3.quantization import ModelOptLinear
from nemo_automodel.components.moe.experts import GroupedExperts, GroupedExpertsDeepEP
from nemo_automodel.components.moe.nvfp4_state_dict import CheckpointTensorSpec
from nemo_automodel.components.moe.quantized_experts import (
    GroupedExpertsDeepEPNVFP4,
    GroupedExpertsNVFP4,
    packed_expert_parameters,
    prepare_nvfp4_expert_load,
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


def _lightning_config() -> MockNemotronV3Config:
    """A Mamba layer and an MoE layer with the quantization declaration of the Lightning release."""
    fp8 = {"dynamic": False, "num_bits": 8, "type": "float"}
    fp8_targets = [f"backbone.layers.0.mixer.{proj}" for proj in ("in_proj", "out_proj")]
    experts = [f"experts.{expert}" for expert in range(4)] + ["shared_experts"]
    w4_targets = ["lm_head"] + [
        f"backbone.layers.1.mixer.{module}.{proj}" for module in experts for proj in ("up_proj", "down_proj")
    ]
    return MockNemotronV3Config(
        layers_block_type=["mamba", "moe"],
        vocab_size=64,
        quantization_config={
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": dict.fromkeys(fp8_targets, {"quant_algo": "FP8"})
            | dict.fromkeys(w4_targets, {"quant_algo": "W4A16_NVFP4", "group_size": 16}),
            "kv_cache_scheme": fp8,
            "config_groups": {
                "fp8": {"weights": fp8, "input_activations": fp8, "targets": fp8_targets},
                "packed": {
                    "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                    "targets": w4_targets,
                },
            },
        },
    )


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.cpu_only),
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for GPU storage")
        ),
    ],
)
def test_one_rank_base_load_fills_the_packed_model_without_a_full_cpu_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "1")
    full_cpu_read = Mock()
    monkeypatch.setattr(checkpointing, "_load_hf_checkpoint_preserving_dtype", full_cpu_read)
    backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch", experts="torch_mm", dispatcher="torch")
    with torch.device("meta"):
        model = NemotronHForCausalLM(_lightning_config(), backend=backend)
        prepare_nvfp4_expert_load(model)
    checkpointing.to_empty_parameters_only(model, device=torch.device(device))
    for module in model.modules():
        for name, buffer in module.named_buffers(recurse=False):
            setattr(module, name, torch.zeros_like(buffer, device=device))

    # Give every checkpoint tensor bytes of its own; the E4M3 codes below 100 are finite and not NaN.
    generator = torch.Generator().manual_seed(0)
    checkpoint: dict[str, torch.Tensor] = {}
    for key, tensor in model.state_dict_adapter.to_hf(model.state_dict(), for_checkpoint_load=True).items():
        if tensor.dtype in (torch.uint8, torch.float8_e4m3fn):
            codes = torch.randint(0, 100, tensor.shape, dtype=torch.uint8, generator=generator)
            checkpoint[key] = codes.view(tensor.dtype)
        else:
            checkpoint[key] = torch.rand(tensor.shape, generator=generator).add(0.5).to(tensor.dtype)
    save_file(checkpoint, tmp_path / "model.safetensors")
    with torch.no_grad():
        for tensor in model.state_dict().values():
            tensor.zero_()

    checkpointer = checkpointing.CheckpointingConfig(save_consolidated=False).build(0, 0, 0)
    try:
        checkpointer.load_model(model, str(tmp_path), is_init_step=True)
    finally:
        checkpointer.close()

    full_cpu_read.assert_not_called()
    expected: dict[str, torch.Tensor] = {}
    for native, projection, rows in (("gate_and_up_projs", "up_proj", 128), ("down_projs", "down_proj", 256)):
        grouped = f"model.layers.1.mixer.experts.{native}"
        sources = [f"backbone.layers.1.mixer.experts.{expert}.{projection}" for expert in range(4)]
        expected[f"{grouped}_nvfp4"] = torch.stack([checkpoint.pop(f"{source}.weight") for source in sources])
        expected[f"{grouped}_scales"] = torch.stack([checkpoint.pop(f"{source}.weight_scale") for source in sources])
        # The checkpoint has one scalar per expert and projection, the model one value per output row.
        scalars = torch.stack([checkpoint.pop(f"{source}.weight_scale_2") for source in sources])
        expected[f"{grouped}_global"] = scalars[:, None].expand(4, rows).contiguous()
    renamed = {"backbone.embeddings.weight": "model.embed_tokens.weight", "backbone.norm_f.weight": "model.norm.weight"}
    for key, tensor in checkpoint.items():
        native_key = renamed.get(key, key.replace("backbone.", "model.", 1))
        for name in ("A_log", "D", "dt_bias"):
            native_key = native_key.replace(f".mixer.{name}", f".mixer._fp32_params.{name}")
        expected[native_key] = tensor
    loaded = model.state_dict()
    assert set(loaded) == set(expected)
    for key, tensor in expected.items():
        assert loaded[key].dtype == tensor.dtype, key
        assert loaded[key].shape == tensor.shape, key
        # Compare bytes: E4M3 tensors have no equality operator.
        assert torch.equal(loaded[key].cpu().reshape(-1).view(torch.uint8), tensor.reshape(-1).view(torch.uint8)), key


@pytest.mark.parametrize("strategy", ["ddp", "megatron_fsdp"])
def test_pretrained_load_refuses_a_strategy_that_builds_the_packed_experts_on_a_real_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strategy: str
) -> None:
    """Packed experts built on a real device are zeros that no base load fills: the launch names the strategy."""
    # The loader names the current CUDA device on a CPU host too.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch", experts="torch_mm", dispatcher="torch")
    # The architecture name is what selects this repository's model class for a checkpoint directory.
    config = NemotronHConfig(**vars(_lightning_config()), architectures=["NemotronHForCausalLM"])
    config.save_pretrained(tmp_path)
    # A complete checkpoint, so that nothing but the strategy stands between the launch and the load.
    with torch.device("meta"):
        reference = NemotronHForCausalLM(config, backend=backend)
        prepare_nvfp4_expert_load(reference)
    checkpoint: dict[str, torch.Tensor] = {}
    for key, tensor in reference.state_dict_adapter.to_hf(reference.state_dict(), for_checkpoint_load=True).items():
        if tensor.dtype in (torch.uint8, torch.float8_e4m3fn):
            checkpoint[key] = torch.full(tensor.shape, 17, dtype=torch.uint8).view(tensor.dtype)
        else:
            checkpoint[key] = torch.ones(tensor.shape, dtype=tensor.dtype)
    save_file(checkpoint, tmp_path / "model.safetensors")

    # Both strategies read the world size from the process group when they wrap the model.
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    try:
        with pytest.raises(
            ValueError, match="distributed.strategy 'ddp' and 'megatron_fsdp' build the model on a real"
        ):
            NeMoAutoModelForCausalLM.from_pretrained(
                str(tmp_path),
                distributed_setup=DistributedSetup.build(strategy=strategy),
                peft_config=PeftConfig(target_modules=["in_proj"], dim=2, alpha=2),
                backend=backend,
            )
    finally:
        dist.destroy_process_group()
