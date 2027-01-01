# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MedPix LoRA coverage for the native Nemotron Omni V3 language model."""

from pathlib import Path

import torch
import yaml
from transformers import NemotronHConfig

from nemo_automodel.components._peft.lora import apply_lora_to_linear_modules
from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

RECIPE = Path(__file__).resolve().parents[3] / "examples/vlm_finetune/nemotron_omni/nemotron_omni_v3_medpix_lora.yaml"


def test_medpix_lora_targets_native_routed_and_shared_experts() -> None:
    """The MedPix recipe must make both expert paths trainable on the native backbone."""
    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    peft = ConfigNode(recipe["peft"]).instantiate()
    with torch.device("meta"):
        model = torch.nn.Module()
        model.language_model = NemotronHForCausalLM(
            NemotronHConfig(layers_block_type=["moe"], num_hidden_layers=1),
            backend=BackendConfig(
                linear="torch", rms_norm="torch", attn="sdpa", dispatcher="torch", experts="torch_mm"
            ),
        )
        apply_lora_to_linear_modules(model, peft)

    mixer = model.language_model.model.layers["0"].mixer
    trainable = {name for name, param in mixer.named_parameters() if param.requires_grad}
    assert {"experts.lora_gate_and_up_B", "experts.lora_down_B"} <= trainable
    assert {"shared_experts.up_proj.lora_B.weight", "shared_experts.down_proj.lora_B.weight"} <= trainable
    assert not recipe["model"].get("force_hf", False)
    assert "key_mapping" not in recipe["model"]
