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

"""Beam checkpoints resolve to the local config class, whatever the installed Transformers ships."""

import json

import pytest
from huggingface_hub.errors import StrictDataclassClassValidationError, StrictDataclassFieldValidationError
from transformers import AutoConfig

from nemo_automodel._transformers.model_init import get_hf_config
from nemo_automodel.components.models.beam.config import BeamConfig


def _checkpoint_config() -> dict[str, object]:
    """Return the fields of the released ``config.json``, with the 52-layer schedules cut to 8 layers."""
    return {
        "vocab_size": 151936,
        "hidden_size": 5120,
        "intermediate_size": 20480,
        "num_hidden_layers": 8,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "hidden_act": "silu",
        "max_position_embeddings": 1048576,
        "initializer_range": 0.02,
        "rms_norm_eps": 1e-06,
        "use_cache": True,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": None,
        },
        "attention_bias": False,
        "sliding_window": 512,
        "attention_dropout": 0.0,
        "moe_intermediate_size": 2560,
        "num_experts_per_tok": 8,
        "num_experts": 256,
        "norm_topk_prob": True,
        "output_router_logits": False,
        "pad_token_id": None,
        "bos_token_id": None,
        "eos_token_id": None,
        "head_dim": 128,
        "layer_types": ["sliding_attention"] * 5 + ["full_attention", "sliding_attention", "full_attention"],
        "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 5,
        "n_group": 8,
        "topk_group": 4,
        "routed_scaling_factor": 2.5,
        "final_logit_softcapping": 30.0,
        "model_type": "beam",
        "architectures": ["BeamForCausalLM"],
    }


@pytest.mark.parametrize(
    "load", [lambda path: get_hf_config(path, "sdpa"), AutoConfig.from_pretrained], ids=["get_hf_config", "AutoConfig"]
)
def test_checkpoint_config_resolves_to_local_class(tmp_path, load):
    released = _checkpoint_config()
    (tmp_path / "config.json").write_text(json.dumps(released))

    config = load(str(tmp_path))

    assert type(config) is BeamConfig
    assert {name: getattr(config, name) for name in released} == released


def test_defaults_fill_layer_schedules_and_rope_table():
    config = BeamConfig(num_hidden_layers=13)

    # Full attention on every sixth layer and on the last one; three dense layers, then MoE.
    assert [index for index, kind in enumerate(config.layer_types) if kind == "full_attention"] == [5, 11, 12]
    assert config.layer_types.count("sliding_attention") == 10
    assert config.mlp_layer_types == ["dense"] * 3 + ["sparse"] * 10
    assert config.rope_parameters == {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": None,
    }


def test_saved_config_keeps_rope_parameters_keyed_by_attention_type(tmp_path):
    released = _checkpoint_config()
    BeamConfig.from_dict(released).save_pretrained(tmp_path)

    saved = json.loads((tmp_path / "config.json").read_text())

    assert saved["model_type"] == "beam"
    assert saved["rope_parameters"] == released["rope_parameters"]
    assert BeamConfig.from_pretrained(tmp_path).to_dict() == BeamConfig.from_dict(released).to_dict()


def test_rejects_query_heads_not_divisible_by_key_value_heads():
    with pytest.raises(
        StrictDataclassClassValidationError, match="num_attention_heads must be divisible by num_key_value_heads"
    ):
        BeamConfig(num_attention_heads=6, num_key_value_heads=4)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hidden_size", "5120"),
        ("num_hidden_layers", 4.0),
        ("sliding_window", "x"),
        ("eos_token_id", "a"),
        ("routed_scaling_factor", "2.5"),
        ("rope_parameters", [1, 2]),
        ("layer_types", "sliding_attention"),
    ],
)
def test_checkpoint_config_with_mistyped_field_is_rejected(tmp_path, field, value):
    (tmp_path / "config.json").write_text(json.dumps(_checkpoint_config() | {field: value}))

    with pytest.raises(StrictDataclassFieldValidationError, match=field):
        get_hf_config(str(tmp_path), "sdpa")


def test_assigning_mistyped_field_is_rejected():
    config = BeamConfig()

    with pytest.raises(StrictDataclassFieldValidationError, match="hidden_size"):
        config.hidden_size = "64"
