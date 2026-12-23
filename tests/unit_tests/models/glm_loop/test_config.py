# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig

from nemo_automodel._transformers.registry import resolve_custom_config_cls
from nemo_automodel.components.models.glm_loop.config import GlmLoopConfig, GlmLoopTextConfig, GlmLoopVisionConfig


def test_checkpoint_style_composite_config_roundtrip(tmp_path: Path) -> None:
    fields = {
        "model_type": "glm_loop",
        "architectures": ["GlmLoopForConditionalGeneration"],
        "text_config": {
            "model_type": "glm_loop_text",
            "dtype": "bfloat16",
            "loop_prelude_layers": 26,
            "loop_layers": 28,
            "loop_cycles": 2,
            "loop_coda_layers": 24,
            "loop_swa_window": 128,
            "num_hidden_layers": 78,
            "qk_rope_head_dim": 64,
            "indexer_rope_interleave": True,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 8000000,
                "partial_rotary_factor": 1.0,
                "mrope_section": [8, 12, 12],
            },
        },
        "vision_config": {"model_type": "glm_loop_vision", "out_hidden_size": 6144},
    }
    (tmp_path / "config.json").write_text(json.dumps(fields))
    assert resolve_custom_config_cls("glm_loop") is GlmLoopConfig
    assert resolve_custom_config_cls("glm_loop_text") is GlmLoopTextConfig
    for _ in range(2):
        cfg = AutoConfig.from_pretrained(tmp_path)
        assert isinstance(cfg, GlmLoopConfig)
        assert cfg.architectures == ["GlmLoopForConditionalGeneration"]
        text = cfg.get_text_config(decoder=True)
        assert isinstance(text, GlmLoopTextConfig)
        assert text.effective_num_hidden_layers == 106
        assert text.indexer_types[:8] == ["full", "full", "full", "shared", "shared", "shared", "full", "shared"]
        assert text.mlp_layer_types == ["dense"] * 3 + ["sparse"] * 75
        assert cfg.dtype == text.dtype == torch.bfloat16
        assert text.rope_parameters == fields["text_config"]["rope_parameters"]
        assert text.head_dim == 64
        assert isinstance(cfg.vision_config, GlmLoopVisionConfig)
        assert cfg.vision_config.rope_parameters == {"rope_type": "axial", "rope_theta": 10_000.0}
        assert cfg.vision_config.swiglu_limit is None
        cfg.save_pretrained(tmp_path)


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"num_hidden_layers": 77}, "regions"),
        ({"loop_cycles": 1}, "cycles"),
        ({"loop_swa_window": 0}, "window"),
        ({"indexer_rope_interleave": False}, "interleaved"),
        ({"rope_interleave": False}, "interleaved"),
        ({"rope_parameters": {"rope_type": "yarn"}}, "default RoPE"),
        ({"rope_parameters": {"mrope_section": [8, 8, 8]}}, "mrope_section"),
        ({"indexer_types": ["shared"] * 78}, "indexer_types"),
        ({"attention_dropout": 0.1}, "attention_dropout"),
        ({"moe_router_dtype": "bfloat16"}, "router"),
    ],
)
def test_unsupported_semantics(fields: dict, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        GlmLoopTextConfig(**fields)


def test_mxfp8_requires_different_checkpoint_layout() -> None:
    with pytest.raises(ValueError, match="GLM-5.4-BF16"):
        GlmLoopConfig(quantization_config={"quant_method": "mxfp8", "weight_block_size": [1, 32]})


def test_vision_rejects_unsupported_rope_and_activation() -> None:
    with pytest.raises(ValueError, match="axial RoPE"):
        GlmLoopVisionConfig(rope_parameters={"rope_type": "axial", "rope_theta": 1000})
    with pytest.raises(ValueError, match="SiLU"):
        GlmLoopVisionConfig(hidden_act="gelu")
    with pytest.raises(ValueError, match="attention_bias"):
        GlmLoopVisionConfig(attention_bias=False)
