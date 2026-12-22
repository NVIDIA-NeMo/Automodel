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
# Provenance: CHECKPOINT reproduces, for a tiny backbone, the config.json that LafaConfig.save_pretrained writes in
# large-flow-lms (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0: src/lafa/configuration_lafa.py, with the flow settings
# scripts/export_hf.py derives from config/lafa_0.5b.json. The rejected settings follow the checks in
# src/lafa/configuration_lafa.py, src/lafa/flow_model.py (lines 61-138), src/lafa/modeling_lafa.py (lines 38-48) and
# src/lafa/attention.py (the block_causal and noisy_causal variants, lines 33 and 63); the logit_shift and
# self-conditioning modes follow src/lafa/flow_model.py (lines 197-220, 683, 906-917, 1291) and scripts/export_hf.py
# (lines 51-56). The flow-setting defaults are FlowModelWrapper's keyword defaults, src/lafa/flow_model.py lines 26-57.
# fixtures/released/<name>/config.json are the released checkpoints' config.json files, copied unchanged from the
# Hugging Face Hub (Apache License 2.0): lafa-hf/lafa-0.5B at revision fc596d815eb9a7ed12c9908a99acb818248d85b0,
# lafa-hf/lafa-7B at 881387f10243ff659b2b1b6765300e2287ed94f1 and lafa-hf/lafa-8B at
# d45cd7e9950cd9ae910f034283aa3c4d60ba322c.

"""LafaConfig resolution from a checkpoint-style ``config.json``, and the settings it rejects."""

import copy
import dataclasses
import json
import math
from pathlib import Path
from typing import Literal, get_args

import pytest
import torch
from huggingface_hub.errors import StrictDataclassClassValidationError, StrictDataclassFieldValidationError
from transformers import LlamaConfig, PreTrainedConfig, Qwen2Config, Qwen3Config

from nemo_automodel._transformers.model_init import get_hf_config
from nemo_automodel.components.models.lafa.config import (
    LAFA_FLOW_SETTINGS,
    LafaConfig,
    LafaFlowConfig,
    LafaFlowSettings,
)

pytestmark = pytest.mark.cpu_only

BACKBONE = {
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_act": "silu",
    "hidden_size": 64,
    "intermediate_size": 128,
    "max_position_embeddings": 128,
    "model_type": "qwen2",
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    "tie_word_embeddings": False,
    "transformers_version": "5.3.0",
    "vocab_size": 256,
}
FLOW = {
    "adaln_gate_init": 1.0,
    "adaln_init_scale": 0.0,
    "adaln_no_shift": True,
    "adaln_share_layers": False,
    "ar_loss": True,
    "ar_loss_weight": 1.0,
    "bd_size": 4,
    "denoise_mse_weight": 1.0,
    "ema_decay": 0.999,
    "embed_norm_project": True,
    "enable_self_cond": True,
    "flow_ce_weight": 1.0,
    "freeze_embed": False,
    "freeze_lm_head": False,
    "noise_scale_mult": 4.0,
    "sc_drop_rate": 0.5,
    "sc_mode": "residual",
    "time_warp_init_path": None,
    "time_warp_num_bins": 200,
    "time_warp_per_position": True,
    "time_warp_start_step": 500,
    "warp_est_every": 100,
    "warp_est_samples": 4,
    "warp_uniform_est": True,
}
CHECKPOINT = {
    "architectures": ["LafaForCausalLM"],
    "auto_map": {
        "AutoConfig": "configuration_lafa.LafaConfig",
        "AutoModel": "modeling_lafa.LafaForCausalLM",
        "AutoModelForCausalLM": "modeling_lafa.LafaForCausalLM",
    },
    "backbone_config": BACKBONE,
    "dtype": "bfloat16",
    "flow_config": FLOW,
    "hidden_size": 64,
    "model_type": "lafa",
    "noise_sigma": 0.02,
    "num_hidden_layers": 2,
    "provenance": {"preset": "lafa_0.5b.json"},
    "rotary_buffer_dtype": "model",
    "tie_word_embeddings": False,
    "transformers_version": "5.3.0",
    "vocab_size": 256,
    "weight_variant": "raw",
}


RELEASED = Path(__file__).with_name("fixtures") / "released"
# name: (backbone config class, layers, shared adaLN, noise_sigma)
RELEASED_CHECKPOINTS: dict[str, tuple[type[PreTrainedConfig], int, bool, float]] = {
    "lafa-0.5B": (Qwen2Config, 24, False, 0.0152587890625),
    "lafa-7B": (Qwen2Config, 28, True, 0.01361083984375),
    "lafa-8B": (Qwen3Config, 36, True, 0.0220947265625),
}


def _checkpoint(tmp_path, config):
    (tmp_path / "config.json").write_text(json.dumps(config))
    return str(tmp_path)


def _with(**changes):
    """Return CHECKPOINT's constructor arguments with top-level ``changes``; ``flow`` merges into ``flow_config``."""
    config = copy.deepcopy(CHECKPOINT)
    config.update({key: value for key, value in changes.items() if key != "flow"})
    config["flow_config"].update(changes.get("flow", {}))
    return config


def test_checkpoint_config_resolves_to_lafa_config_without_remote_code(tmp_path):
    config = get_hf_config(_checkpoint(tmp_path, CHECKPOINT), "eager")

    assert type(config) is LafaConfig
    assert type(config.backbone_config) is Qwen2Config
    assert (config.backbone_config.hidden_size, config.backbone_config.num_hidden_layers) == (64, 2)
    assert config.flow_config == FLOW
    assert (config.noise_sigma, config.weight_variant, config.rotary_buffer_dtype) == (0.02, "raw", "model")
    assert config.provenance == {"preset": "lafa_0.5b.json"}
    assert config.tie_word_embeddings is False


def test_saved_config_reloads_with_the_same_settings(tmp_path):
    config = LafaConfig(**copy.deepcopy(CHECKPOINT))
    config.save_pretrained(tmp_path)
    reloaded = get_hf_config(str(tmp_path), "eager")

    assert type(reloaded) is LafaConfig
    assert reloaded.backbone_config.to_dict() == config.backbone_config.to_dict()
    assert reloaded.flow_config == config.flow_config
    assert reloaded.noise_sigma == config.noise_sigma


@pytest.mark.parametrize("name", list(RELEASED_CHECKPOINTS))
def test_released_config_resolves_without_remote_code(name):
    backbone_class, num_layers, shared_adaln, noise_sigma = RELEASED_CHECKPOINTS[name]
    raw = json.loads((RELEASED / name / "config.json").read_text())

    config = get_hf_config(str(RELEASED / name), "eager")

    assert "auto_map" in raw  # the released file names remote code; it must not be needed
    assert type(config) is LafaConfig
    assert type(config.backbone_config) is backbone_class
    assert config.backbone_config.num_hidden_layers == num_layers
    settings = config.flow_settings
    assert settings.adaln_share_layers is shared_adaln
    assert (settings.bd_size, settings.time_warp_num_bins, settings.time_warp_per_position) == (4, 200, True)
    assert (settings.enable_self_cond, settings.sc_mode, settings.two_time) == (True, "residual", False)
    assert config.flow_config == raw["flow_config"]
    assert config.noise_sigma == noise_sigma
    assert config.tie_word_embeddings is False and config.backbone_config.tie_word_embeddings is False
    assert config.dtype == torch.bfloat16


def test_released_8b_backbone_keeps_head_dim_and_attention_bias():
    backbone = get_hf_config(str(RELEASED / "lafa-8B"), "eager").backbone_config

    assert isinstance(backbone, Qwen3Config)
    assert (backbone.head_dim, backbone.attention_bias) == (128, False)
    assert (backbone.hidden_size, backbone.num_attention_heads, backbone.num_key_value_heads) == (4096, 32, 8)


@pytest.mark.parametrize("name", list(RELEASED_CHECKPOINTS))
def test_released_config_round_trips(name, tmp_path):
    config = get_hf_config(str(RELEASED / name), "eager")
    config.save_pretrained(tmp_path)
    reloaded = get_hf_config(str(tmp_path), "eager")

    assert type(reloaded) is LafaConfig and type(reloaded.backbone_config) is type(config.backbone_config)
    assert reloaded.backbone_config.to_dict() == config.backbone_config.to_dict()
    assert reloaded.flow_config == config.flow_config
    assert (reloaded.noise_sigma, reloaded.provenance, reloaded.weight_variant) == (
        config.noise_sigma,
        config.provenance,
        config.weight_variant,
    )


def test_qwen3_backbone_is_accepted():
    config = LafaConfig(**_with(backbone_config={**BACKBONE, "model_type": "qwen3", "head_dim": 16}))

    assert type(config.backbone_config) is Qwen3Config


def test_tie_word_embeddings_defaults_to_the_backbone():
    arguments = _with(backbone_config={**BACKBONE, "tie_word_embeddings": True})
    del arguments["tie_word_embeddings"]

    assert LafaConfig(**arguments).tie_word_embeddings is True


def test_missing_flow_config_takes_the_original_defaults():
    arguments = _with()
    del arguments["flow_config"]

    assert LafaConfig(**arguments).flow_config == {}


def test_default_attention_mask_flags_are_accepted():
    config = LafaConfig(**_with(flow={"block_causal": False, "noisy_causal": False}))

    assert config.flow_config["block_causal"] is False and config.flow_config["noisy_causal"] is False


def test_other_self_conditioning_modes_are_accepted_when_self_conditioning_is_off():
    config = LafaConfig(**_with(flow={"enable_self_cond": False, "sc_mode": "concat"}))

    assert config.flow_settings.enable_self_cond is False


# FlowModelWrapper's keyword defaults, src/lafa/flow_model.py lines 26-57.
ORIGINAL_FLOW_DEFAULTS = {
    "bd_size": 8,
    "noise_scale_mult": 4.0,
    "adaln_init_scale": 1e-3,
    "adaln_no_shift": True,
    "adaln_gate_init": 0.0,
    "adaln_share_layers": False,
    "two_time": False,
    "distill_two_time_mode": "shared_embedding",
    "distill_second_time_input": "target",
    "distill_second_time_bias": True,
    "enable_self_cond": True,
    "sc_mode": "residual",
    "sc_drop_rate": 0.5,
    "freeze_embed": True,
    "freeze_lm_head": True,
    "embed_norm_project": False,
    "block_causal": False,
    "noisy_causal": False,
    "logit_shift": False,
    "ar_loss": False,
    "ar_loss_weight": 1.0,
    "flow_ce_weight": 1.0,
    "denoise_mse_weight": 0.0,
    "ema_decay": 0.0,
    "time_warp_num_bins": 100,
    "time_warp_per_position": True,
    "time_warp_init_path": None,
    "flow_ce_enable": True,
    "time_warp_start_step": 0,
    "warp_uniform_est": False,
    "warp_est_every": 4,
    "warp_est_samples": 4,
}


@pytest.mark.parametrize("name", list(RELEASED_CHECKPOINTS))
def test_released_provenance_loads_unchanged(name):
    raw = json.loads((RELEASED / name / "config.json").read_text())["provenance"]

    assert get_hf_config(str(RELEASED / name), "eager").provenance == raw


def test_provenance_accepts_null_values_and_rejects_other_values():
    # The 7B and 8B releases hold `"source_weights_sha256": null`.
    assert LafaConfig(**_with(provenance={"sha": None, "preset": "p"})).provenance == {"sha": None, "preset": "p"}
    with pytest.raises(StrictDataclassFieldValidationError, match="field 'provenance'"):
        LafaConfig(**_with(provenance={"preset": 1}))


def test_flow_config_schema_matches_the_flow_settings():
    # `LafaFlowConfig` repeats the field names of `LafaFlowSettings` for type checkers, so the two must not drift.
    schema = LafaFlowConfig.__annotations__
    settings = {field.name: field.type for field in dataclasses.fields(LafaFlowSettings)}
    narrowed = {"distill_two_time_mode", "distill_second_time_input", "sc_mode"}  # a Literal in the schema

    assert set(schema) == LAFA_FLOW_SETTINGS
    assert {name: schema[name] for name in schema.keys() - narrowed} == {
        name: settings[name] for name in settings.keys() - narrowed
    }
    assert get_args(schema["distill_two_time_mode"]) == ("shared_embedding", "source_only")
    assert schema["distill_second_time_input"] == Literal["target"] | None
    assert get_args(schema["sc_mode"]) == ("residual", "concat", "simple", "mlp", "scale")


def test_flow_settings_defaults_match_the_original():
    arguments = _with()
    del arguments["flow_config"]

    assert dataclasses.asdict(LafaConfig(**arguments).flow_settings) == ORIGINAL_FLOW_DEFAULTS


def test_flow_settings_take_the_checkpoint_values():
    settings = LafaConfig(**copy.deepcopy(CHECKPOINT)).flow_settings

    assert dataclasses.asdict(settings) == {**ORIGINAL_FLOW_DEFAULTS, **FLOW}
    assert isinstance(settings, LafaFlowSettings)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"backbone_config": None}, "needs a `backbone_config`"),
        ({"backbone_config": {**BACKBONE, "model_type": "llama"}}, "got 'llama'"),
        ({"backbone_config": LlamaConfig(hidden_size=64, num_hidden_layers=2)}, "got 'llama'"),
        ({"backbone_config": {k: v for k, v in BACKBONE.items() if k != "model_type"}}, "got None"),
        ({"tie_word_embeddings": True}, r"`tie_word_embeddings` \(True\) must match the backbone's \(False\)"),
        ({"noise_sigma": 0.0}, "`noise_sigma` must be positive"),
        ({"noise_sigma": -0.02}, "`noise_sigma` must be positive"),
        ({"noise_sigma": math.nan}, "`noise_sigma` must be positive"),
        ({"flow": {"bd_sise": 4}}, r"unknown settings: \['bd_sise'\]"),
        ({"flow": {"noise_sigma": 0.02}}, r"unknown settings: \['noise_sigma'\]"),
        ({"flow": {"bd_size": 0}}, "`flow_config.bd_size` must be an integer of at least 1, got 0"),
        ({"flow": {"bd_size": -4}}, "`flow_config.bd_size` must be an integer of at least 1, got -4"),
        ({"flow": {"bd_size": "4"}}, "`flow_config.bd_size` must be an integer of at least 1, got '4'"),
        ({"flow": {"bd_size": True}}, "`flow_config.bd_size` must be an integer of at least 1, got True"),
        ({"flow": {"distill_two_time_mode": "target_only"}}, "`flow_config.distill_two_time_mode` must be one of"),
        ({"flow": {"distill_second_time_input": "delta"}}, "`flow_config.distill_second_time_input` must be 'target'"),
        (
            {"flow": {"two_time": True, "distill_second_time_bias": False}},
            "`flow_config.two_time` needs `distill_second_time_bias`",
        ),
        ({"flow": {"block_causal": True}}, "`flow_config.block_causal` is not supported, got True"),
        ({"flow": {"noisy_causal": True}}, "`flow_config.noisy_causal` is not supported, got True"),
        ({"flow": {"logit_shift": True}}, "`flow_config.logit_shift` is not supported, got True"),
        ({"flow": {"sc_mode": "concat"}}, "`flow_config.sc_mode` must be 'residual' when self-conditioning is on"),
    ],
    ids=[
        "no-backbone",
        "llama-backbone",
        "llama-config-object",
        "backbone-without-model-type",
        "tie-mismatch",
        "zero-noise-sigma",
        "negative-noise-sigma",
        "nan-noise-sigma",
        "unknown-flow-setting",
        "noise-sigma-in-flow-config",
        "zero-block-size",
        "negative-block-size",
        "string-block-size",
        "bool-block-size",
        "unknown-two-time-mode",
        "unknown-second-time-input",
        "two-time-without-bias",
        "block-causal",
        "noisy-causal",
        "logit-shift",
        "sc-mode",
    ],
)
def test_invalid_settings_are_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        LafaConfig(**_with(**changes))


@pytest.mark.parametrize(
    ("changes", "field"),
    [({"weight_variant": "best"}, "weight_variant"), ({"rotary_buffer_dtype": "bfloat16"}, "rotary_buffer_dtype")],
)
def test_values_outside_a_field_choice_are_rejected(changes, field):
    with pytest.raises(StrictDataclassFieldValidationError, match=f"field '{field}'"):
        LafaConfig(**_with(**changes))


@pytest.mark.parametrize("value", ["model", "float32"])
def test_both_rotary_buffer_dtypes_are_accepted(value):
    assert LafaConfig(**_with(rotary_buffer_dtype=value)).rotary_buffer_dtype == value


def test_invalid_checkpoint_config_is_rejected_on_load(tmp_path):
    path = _checkpoint(tmp_path, _with(flow={"bd_size": 0}))

    with pytest.raises(ValueError, match="`flow_config.bd_size` must be an integer of at least 1, got 0"):
        get_hf_config(path, "eager")


def test_settings_changed_after_construction_are_rejected_on_save(tmp_path):
    config = LafaConfig(**copy.deepcopy(CHECKPOINT))
    config.flow_config["bd_size"] = 0

    # Transformers runs validate_architecture before saving and wraps its ValueError.
    with pytest.raises(
        StrictDataclassClassValidationError, match="`flow_config.bd_size` must be an integer of at least 1"
    ):
        config.save_pretrained(tmp_path)
