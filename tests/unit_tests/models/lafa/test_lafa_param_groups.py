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
#
# Provenance: ORIGINAL_ADALN_SUBSTRINGS and the group rule mirror AdaLNLRTrainer.create_optimizer in train_flow.py
# lines 430-467 of large-flow-lms (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0. The original code is not imported; the rule is restated.

"""The example recipes' settings: the 5x learning-rate pattern and the flow settings they train with."""

import json
from pathlib import Path

import pytest
import torch
import yaml

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa.config import LafaConfig
from nemo_automodel.components.models.lafa.model import LafaForCausalLM
from nemo_automodel.components.optim.optimizer import AdamWConfig, ParamGroupOverride

pytestmark = pytest.mark.cpu_only

EXAMPLES = Path(__file__).parents[4] / "examples" / "dllm_sft"
FROM_SCRATCH = yaml.safe_load((EXAMPLES / "lafa_0.5b.yaml").read_text())
FINETUNE = yaml.safe_load((EXAMPLES / "lafa_0.5b_finetune.yaml").read_text())
FLOW_CONFIG = json.loads((EXAMPLES / "lafa_0.5b_flow_config.json").read_text())
# train_flow.py:433-441: a trainable parameter is in the 5x group when its name *contains* one of these.
ORIGINAL_ADALN_SUBSTRINGS = ("adaln_layers", "time_embed", "sc_proj", "sc_lin_a", "sc_lin_b", "sc_mlp", "sc_scale")
BACKEND = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", rope="torch", rope_fusion=False)
BACKBONE = {
    "model_type": "qwen2",
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 64,
    "max_position_embeddings": 64,
}


@pytest.mark.parametrize("shared_adaln", [False, True], ids=["per_layer_adaln", "shared_adaln"])
@pytest.mark.parametrize("self_conditioning", [True, False], ids=["self_cond", "no_self_cond"])
@pytest.mark.parametrize("recipe", [FROM_SCRATCH, FINETUNE], ids=["from_scratch", "finetune"])
def test_the_recipes_pattern_selects_the_originals_parameters(
    recipe: dict, shared_adaln: bool, self_conditioning: bool
) -> None:
    config = LafaConfig(
        backbone_config=BACKBONE,
        flow_config={**FLOW_CONFIG, "adaln_share_layers": shared_adaln, "enable_self_cond": self_conditioning},
        dtype=torch.float32,
    )
    model = LafaForCausalLM(config, BACKEND)
    original = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and any(part in name for part in ORIGINAL_ADALN_SUBSTRINGS)
    }
    (override,) = recipe["optimizer"]["param_group_overrides"]

    (optimizer,) = AdamWConfig(lr=1e-4, param_group_overrides=[ParamGroupOverride(**override)]).build(model)

    backbone_group, scaled_group = optimizer.param_groups
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    assert scaled_group["lr_mult"] == 5.0
    assert {names[id(parameter)] for parameter in scaled_group["params"]} == original
    assert {names[id(parameter)] for parameter in backbone_group["params"]} == set(names.values()) - original
    # Guard against a vacuous pass.
    assert any(name.startswith("adaln_layers.") for name in original)
    assert any(name.startswith("sc_lin_") for name in original) is self_conditioning


@pytest.mark.parametrize("recipe", [FROM_SCRATCH, FINETUNE], ids=["from_scratch", "finetune"])
def test_the_recipes_train_with_the_released_settings(recipe: dict) -> None:
    """Every ``dllm`` key that names a flow setting has the released 0.5B's value, but the two documented ones."""
    differences = {
        key: value
        for key, value in recipe["dllm"].items()
        if key in FLOW_CONFIG and value != FLOW_CONFIG[key] and key != "time_warp_start_step"
    }

    assert differences == {}
    assert recipe["dllm"]["pad_seq_len_divisible"] == FLOW_CONFIG["bd_size"]
    assert recipe["dataset"]["seq_length"] % FLOW_CONFIG["bd_size"] == 0


def test_the_finetune_recipe_uses_the_released_warper_from_the_first_step() -> None:
    assert FINETUNE["dllm"]["time_warp_start_step"] == 0
    assert FROM_SCRATCH["dllm"]["time_warp_start_step"] == FLOW_CONFIG["time_warp_start_step"]


@pytest.mark.parametrize("recipe", [FROM_SCRATCH, FINETUNE], ids=["from_scratch", "finetune"])
def test_the_recipes_autocast_to_the_compute_dtype(recipe: dict) -> None:
    """FSDP2 casts each unit's output to ``output_dtype``, so without autocast an fp32 input meets bf16 weights."""
    distributed = recipe["distributed"]

    assert distributed["mp_policy"]["output_dtype"] != distributed["mp_policy"]["param_dtype"]
    assert distributed["autocast_dtype"] == distributed["mp_policy"]["param_dtype"]
