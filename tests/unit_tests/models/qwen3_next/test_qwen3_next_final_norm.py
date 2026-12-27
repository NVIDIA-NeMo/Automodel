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

"""CPU parity of the Qwen3-Next final norm with Hugging Face."""

from unittest.mock import patch

import pytest
import torch
from transformers.models.qwen3_next.configuration_qwen3_next import Qwen3NextConfig
from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextForCausalLM as HFQwen3NextForCausalLM

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_next.model import Qwen3NextForCausalLM

pytestmark = pytest.mark.cpu_only

_MODEL = "nemo_automodel.components.models.qwen3_next.model"


def test_final_norm_matches_hf():
    """HF scales every Qwen3-Next RMSNorm by (1 + weight), the final one included."""
    torch.manual_seed(0)
    config = Qwen3NextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=0,
        max_position_embeddings=16,
        layer_types=[],
        dtype=torch.float32,
    )
    hf_model = HFQwen3NextForCausalLM(config)
    torch.nn.init.normal_(hf_model.model.norm.weight, mean=1.0, std=0.2)
    backend = BackendConfig(linear="torch", attn="sdpa", rms_norm="torch", experts="torch", dispatcher="torch")
    input_ids = torch.randint(0, config.vocab_size, (2, 8))
    # With no decoder layers the model is embedding, final norm and head; the CUDA rotary embedding is never used.
    with (
        patch("torch.cuda.current_device", return_value=0),
        patch(f"{_MODEL}.RotaryEmbedding"),
        patch(f"{_MODEL}.position_ids_to_freqs_cis"),
    ):
        model = Qwen3NextForCausalLM(config, backend=backend)
        model.load_state_dict(model.state_dict_adapter.from_hf(hf_model.state_dict()))
        logits = model(input_ids).logits
    hf_logits = hf_model(input_ids, use_cache=False).logits
    torch.testing.assert_close(logits, hf_logits, rtol=1e-4, atol=1e-5)

    upstream = torch.randn_like(hf_logits)
    logits.backward(upstream)
    hf_logits.backward(upstream)
    torch.testing.assert_close(model.model.norm.weight.grad, hf_model.model.norm.weight.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(
        model.model.embed_tokens.weight.grad, hf_model.model.embed_tokens.weight.grad, rtol=1e-4, atol=1e-5
    )
