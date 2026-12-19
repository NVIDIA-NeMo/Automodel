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

"""Step-3.5/3.7-Flash per-layer RoPE frequencies match Hugging Face's, including llama3 scaling."""

import pytest
import torch
from transformers.models.step3p7.configuration_step3p7 import Step3p7TextConfig as HFStep3p7TextConfig
from transformers.models.step3p7.modeling_step3p7 import Step3p7RotaryEmbedding as HFStep3p7RotaryEmbedding

from nemo_automodel.components.models.step3p5.layers import Step3p5RotaryEmbedding
from nemo_automodel.components.models.step3p7.configuration_step3p7 import Step3p7TextConfig

pytestmark = pytest.mark.cpu_only

LAYER_TYPES = ["full_attention", "sliding_attention", "sliding_attention", "sliding_attention"]
# RoPE settings of one layer group from the Step-3.5-Flash config.json (revision ab446a3d), the same values
# as Step-3.7-Flash's text config.
STEP_FLASH_ROPE = {
    "hidden_size": 4096,
    "num_attention_heads": 64,
    "head_dim": 128,
    "num_hidden_layers": len(LAYER_TYPES),
    "layer_types": LAYER_TYPES,
    "rope_theta": [5000000.0, 10000.0, 10000.0, 10000.0],
    "partial_rotary_factors": [0.5, 1.0, 1.0, 1.0],
    "rope_scaling": {
        "rope_type": "llama3",
        "factor": 2.0,
        "original_max_position_embeddings": 131072,
        "low_freq_factor": 1.0,
        "high_freq_factor": 32.0,
    },
    "max_position_embeddings": 262144,
    "attention_other_setting": {"num_attention_heads": 96, "num_attention_groups": 8},
}


@pytest.fixture(scope="module")
def hf_rotary() -> HFStep3p7RotaryEmbedding:
    return HFStep3p7RotaryEmbedding(HFStep3p7TextConfig(**STEP_FLASH_ROPE))


@pytest.mark.parametrize("dtype", [None, torch.bfloat16])
@pytest.mark.parametrize("layer_idx", [0, 1])
def test_inv_freq_matches_hf(hf_rotary, layer_idx, dtype):
    config = Step3p7TextConfig(**STEP_FLASH_ROPE, num_attention_groups=8, yarn_only_types=["full_attention"])
    rotary = Step3p5RotaryEmbedding(config, layer_idx=layer_idx)
    if dtype is not None:
        rotary = rotary.to(dtype)

    expected = getattr(hf_rotary, f"{LAYER_TYPES[layer_idx]}_inv_freq")
    torch.testing.assert_close(rotary.inv_freq, expected, rtol=1e-6, atol=0)
