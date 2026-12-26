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

"""The mixed-precision layout is read from the checkpoint's declaration: Lightning's and Ultra's."""

import json
import logging
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from nemo_automodel.components._peft.lora import patch_linear_module
from nemo_automodel.components._peft.lora_mlp import install_fused_lora_mlp
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.nemotron_v3.lightning_quantization import ModelOptLinear
from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM
from nemo_automodel.components.moe.layers import MLP
from nemo_automodel.components.moe.quantized_experts import validate_nvfp4_checkpoint_config
from tests.unit_tests.models.nemotron_v3.test_nemotron_v3_model import MockNemotronV3Config

_EXPERTS = 4
_FP8 = {"dynamic": False, "num_bits": 8, "type": "float"}
_FP4 = {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16}
_FP8_LAYER = {"quant_algo": "FP8"}
_W4A16_LAYER = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
_W4A4_LAYER = {"quant_algo": "NVFP4", "group_size": 16}

_MAMBA = [f"backbone.layers.0.mixer.{proj}" for proj in ("in_proj", "out_proj")]
_SHARED = [f"backbone.layers.1.mixer.shared_experts.{proj}" for proj in ("up_proj", "down_proj")]
_ROUTED = [f"backbone.layers.1.mixer.experts.{i}.{proj}" for i in range(_EXPERTS) for proj in ("up_proj", "down_proj")]

# (declaration in quantized_layers, weights, input activations, targets) per config group.
_Group = tuple[dict, dict, dict | None, list[str]]
_LIGHTNING: tuple[_Group, ...] = (
    (_FP8_LAYER, _FP8, _FP8, _MAMBA),
    (_W4A16_LAYER, _FP4, None, [*_ROUTED, *_SHARED, "lm_head"]),
)
_ULTRA: tuple[_Group, ...] = (
    (_FP8_LAYER, _FP8, _FP8, [*_MAMBA, *_SHARED]),
    (_W4A4_LAYER, _FP4, _FP4, _ROUTED),
)


def _manifest(*groups: _Group) -> dict:
    manifest = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_scheme": _FP8,
        "quantized_layers": {},
        "config_groups": {},
    }
    for index, (declaration, weights, activations, targets) in enumerate(groups):
        manifest["quantized_layers"].update(dict.fromkeys(targets, declaration))
        group = {"weights": weights, "targets": list(targets)}
        if activations is not None:
            group["input_activations"] = activations
        manifest["config_groups"][f"group_{index}"] = group
    return manifest


def _model(manifest: dict) -> NemotronHForCausalLM:
    """A Mamba layer and an MoE layer, built without storage."""
    config = MockNemotronV3Config(
        num_hidden_layers=2,
        layers_block_type=["mamba", "moe"],
        n_routed_experts=_EXPERTS,
        quantization_config=manifest,
    )
    backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch", experts="torch_mm", dispatcher="torch")
    with torch.device("meta"):
        return NemotronHForCausalLM(config, backend=backend)


def _schemes(model: NemotronHForCausalLM) -> dict[str, str]:
    """Checkpoint name -> scheme of every projection the model holds in its checkpoint layout."""
    return {
        name.replace("model.", "backbone.", 1): module.scheme
        for name, module in model.named_modules()
        if isinstance(module, ModelOptLinear)
    }


def test_ultra_layout_holds_shared_experts_in_fp8_and_leaves_the_head_dense(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        model = _model(_manifest(*_ULTRA))

    assert _schemes(model) == dict.fromkeys([*_MAMBA, *_SHARED], "FP8")
    assert model.mixed_nvfp4_experts == set(_ROUTED)
    shared = model.model.layers["1"].mixer.shared_experts.up_proj
    assert shared.weight.dtype == torch.float8_e4m3fn
    assert shared.weight.shape == (shared.out_features, shared.in_features)
    assert shared.packed_parameter_names() == ("weight", "weight_scale", "input_scale")
    # The release calibrates 4-bit expert inputs; training keeps them in the compute dtype and says so.
    assert "expert input scales are not applied" in caplog.text


def test_lightning_layout_is_installed_as_before(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        model = _model(_manifest(*_LIGHTNING))

    expected = dict.fromkeys(_MAMBA, "FP8") | dict.fromkeys([*_SHARED, "lm_head"], "W4A16_NVFP4")
    assert _schemes(model) == expected
    assert model.mixed_nvfp4_experts == set(_ROUTED)
    assert "expert input scales" not in caplog.text


@pytest.mark.parametrize(
    ("groups", "message"),
    [
        pytest.param(
            ((_FP8_LAYER, _FP8, _FP8, _MAMBA), (_W4A4_LAYER, _FP4, _FP4, [*_ROUTED, *_SHARED])),
            "quantized_layers does not match .*: backbone.layers.1.mixer.shared_experts.down_proj, ",
            id="dense projection with 4-bit activations",
        ),
        pytest.param(
            ((_FP8_LAYER, _FP8, _FP8, [*_MAMBA, *_SHARED, *_ROUTED]),),
            "quantized_layers does not match .*experts.0.down_proj, .* and 4 more$",
            id="routed experts in FP8",
        ),
        pytest.param(
            ((_FP8_LAYER, _FP8, _FP8, [*_MAMBA, *_SHARED]), (_W4A4_LAYER, _FP4, _FP4, _ROUTED[1:])),
            "quantized_layers does not match .*: backbone.layers.1.mixer.experts.0.up_proj$",
            id="a routed projection left out",
        ),
        pytest.param(
            ((_FP8_LAYER, _FP8, _FP8, [*_MAMBA, *_SHARED]), (_W4A4_LAYER, _FP4, _FP8, _ROUTED)),
            "Unsupported ModelOpt activation or weight scheme",
            id="4-bit weights with FP8 activations",
        ),
    ],
)
def test_rejects_a_declaration_the_model_does_not_implement(groups: tuple[_Group, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _model(_manifest(*groups))


def _write_checkpoint(directory: Path, routed_declaration: dict) -> None:
    """Routed-expert tensors in the ModelOpt layout, each with the input scale the Ultra release carries."""
    tensors = {}
    for name in _ROUTED:
        tensors[f"{name}.weight"] = torch.zeros(16, 8, dtype=torch.uint8)
        tensors[f"{name}.weight_scale"] = torch.zeros(16, 1, dtype=torch.uint8).view(torch.float8_e4m3fn)
        tensors[f"{name}.weight_scale_2"] = torch.tensor(1.0)
        tensors[f"{name}.input_scale"] = torch.tensor(1.0)
    save_file(tensors, str(directory / "model.safetensors"))
    quantization = {
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": dict.fromkeys(_SHARED, _FP8_LAYER) | dict.fromkeys(_ROUTED, routed_declaration),
    }
    (directory / "hf_quant_config.json").write_text(json.dumps({"quantization": quantization}))


def test_checkpoint_check_accepts_routed_experts_declared_with_input_activations(tmp_path: Path) -> None:
    _write_checkpoint(tmp_path, _W4A4_LAYER)
    validate_nvfp4_checkpoint_config(str(tmp_path), mixed_experts=set(_ROUTED))


def test_checkpoint_check_rejects_routed_experts_declared_in_fp8(tmp_path: Path) -> None:
    _write_checkpoint(tmp_path, _FP8_LAYER)
    with pytest.raises(ValueError, match="incompatible routed expert declarations"):
        validate_nvfp4_checkpoint_config(str(tmp_path), mixed_experts=set(_ROUTED))


def test_checkpoint_check_rejects_quantized_tensors_of_an_undeclared_projection(tmp_path: Path) -> None:
    # A projection left out of the declaration is built dense; FP8 codes have the shape of a dense weight.
    _write_checkpoint(tmp_path, _W4A4_LAYER)
    tensors = {}
    for name in _MAMBA:
        tensors[f"{name}.weight"] = torch.zeros(16, 16, dtype=torch.uint8).view(torch.float8_e4m3fn)
        tensors[f"{name}.weight_scale"] = torch.tensor(1.0)
        tensors[f"{name}.input_scale"] = torch.ones(1)
    save_file(tensors, str(tmp_path / "model-00002.safetensors"))
    message = "quantized tensors for 2 projection.s. that quantized_layers does not declare, the first: "
    with pytest.raises(ValueError, match=message + "backbone.layers.0.mixer.in_proj.weight_scale$"):
        validate_nvfp4_checkpoint_config(str(tmp_path), mixed_experts=set(_ROUTED))


def _relu2_mlp_with_lora(fp8: bool) -> MLP:
    mlp = MLP(16, 32, "torch", activation="relu2")
    for name in ("up_proj", "down_proj"):
        projection = getattr(mlp, name)
        if fp8:
            projection = ModelOptLinear(projection, "FP8")
        setattr(mlp, name, patch_linear_module(projection, dim=4, alpha=4, use_triton=False))
    return mlp


def test_fp8_shared_experts_keep_the_per_projection_lora_path() -> None:
    # Ultra's shared experts are a ReLU2 MLP of two FP8 projections, whose codes have the full [out, in] shape.
    assert install_fused_lora_mlp(_relu2_mlp_with_lora(fp8=False)) == 1
    assert install_fused_lora_mlp(_relu2_mlp_with_lora(fp8=True)) == 0
