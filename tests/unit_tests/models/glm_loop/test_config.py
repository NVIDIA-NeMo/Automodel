# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig

from nemo_automodel._transformers.registry import resolve_custom_config_cls
from nemo_automodel.components.models.glm_loop.config import GlmLoopConfig, GlmLoopTextConfig, GlmLoopVisionConfig

pytestmark = pytest.mark.cpu_only


def test_released_config_resolves_loop_schedule(tmp_path: Path) -> None:
    fields = {
        "model_type": "glm_loop",
        "architectures": ["GlmLoopForConditionalGeneration"],
        "text_config": {"model_type": "glm_loop_text", "dtype": "bfloat16"},
        "vision_config": {"model_type": "glm_loop_vision", "out_hidden_size": 6144},
    }
    (tmp_path / "config.json").write_text(json.dumps(fields))
    assert resolve_custom_config_cls("glm_loop") is GlmLoopConfig
    cfg = AutoConfig.from_pretrained(tmp_path)
    text = cfg.get_text_config(decoder=True)
    assert isinstance(cfg, GlmLoopConfig) and isinstance(text, GlmLoopTextConfig)
    assert isinstance(cfg.vision_config, GlmLoopVisionConfig)
    assert (text.loop_prelude_layers, text.loop_layers, text.loop_coda_layers, text.loop_cycles) == (26, 28, 24, 2)
    assert text.loop_config == {"core_start": 26, "core_end": 54, "num_passes": 2}
    assert text.effective_num_hidden_layers == 106
    assert text.indexer_types[:8] == ["full", "full", "full", "shared", "shared", "shared", "full", "shared"]
    assert text.mlp_layer_types == ["dense"] * 3 + ["sparse"] * 75
    assert text.dtype == torch.bfloat16
    # One native 8K pretraining row, including all 106 decoder calls and the vocabulary projection.
    assert cfg.flops_formula(cfg, gbs=1, seq_len=8192) == 2_988_569_694_044_160


def test_loop_config_is_derived_from_checkpoint_fields(tmp_path: Path) -> None:
    cfg = GlmLoopConfig(
        text_config={
            "num_hidden_layers": 4,
            "loop_prelude_layers": 1,
            "loop_layers": 2,
            "loop_coda_layers": 1,
            "loop_cycles": 3,
        }
    )
    cfg.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())["text_config"]
    assert "loop_config" not in saved
    text = AutoConfig.from_pretrained(tmp_path).get_text_config()
    assert text.loop_config == {"core_start": 1, "core_end": 3, "num_passes": 3}
    assert text.effective_num_hidden_layers == 8


def test_mxfp8_requires_different_checkpoint_layout() -> None:
    with pytest.raises(ValueError, match="GLM-5.4-BF16"):
        GlmLoopConfig(quantization_config={"quant_method": "mxfp8"})
