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

import json
from pathlib import Path

import pytest
from transformers import AutoConfig

from nemo_automodel._transformers.registry import MODEL_ARCH_MAPPING
from nemo_automodel.components.models.river1.config import River1Config

pytestmark = pytest.mark.cpu_only


def test_checkpoint_config_resolves_without_remote_code(tmp_path: Path) -> None:
    source = {
        "model_type": "river_1",
        "architectures": ["River1ForCausalLM"],
        "auto_map": {"AutoConfig": "configuration_river1.River1Config"},
        "engram_config": {
            "layers": [1, 30],
            "dim": 160,
            "heads": 8,
            "max_ngram": 4,
            "table_rows": {"1": 733337300, "30": 733351712},
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(source))
    config = AutoConfig.from_pretrained(tmp_path, trust_remote_code=False)
    assert isinstance(config, River1Config)
    assert MODEL_ARCH_MAPPING[config.architectures[0]] == (
        "nemo_automodel.components.models.river1.model",
        "River1ForCausalLM",
    )
    assert config.engram_layers == (1, 30)
    assert config.engram_table_rows(30) == 733351712
    assert config.numerical_contract["fp8_gemms"] == "dense_experts"
    assert config.layer_num_heads(0) == config.layer_num_heads(3) == 64
    assert [config.layer_num_kv_heads(i) for i in (0, 3, 61)] == [16, 32, 32]
    assert [config.layer_rotary_dim(i) for i in (0, 3, 61)] == [64, 0, 0]
    assert config.global_mla_latent_dim == 512
    assert config.is_fp32_router_layer(0) and not config.is_fp32_router_layer(1)
    config.save_pretrained(tmp_path)
    restored = AutoConfig.from_pretrained(tmp_path, trust_remote_code=False)
    assert restored.engram_config == config.engram_config
    assert restored.numerical_contract == config.numerical_contract


def test_reduced_geometry_and_explicit_bf16_contract() -> None:
    config = River1Config(
        hidden_size=512,
        local_kv_heads=2,
        num_hidden_layers=2,
        final_layer_global=False,
        numerical_contract={"fp8_gemms": "off"},
    )
    assert not config.is_global_layer(1)
    assert config.global_mla_latent_dim == 32
    assert config.global_mla_kv_heads == 2
    assert config.num_key_value_heads == 2
    assert config.numerical_contract == {"fp8_gemms": "off"}
    assert config.engram_layers == ()


def test_unsupported_semantic_settings_raise() -> None:
    with pytest.raises(ValueError, match="dense_layers"):
        River1Config(dense_layers=1)
    with pytest.raises(ValueError, match="rotary_pairs"):
        River1Config(rotary_pairs="half")
    with pytest.raises(ValueError, match="projected MLA"):
        River1Config(rope_on_global_layers=True)
