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

"""Relic-Y2K checkpoint routing, numerical parity and mixed attention."""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoConfig, Qwen3Config
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM as HFQwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from nemo_automodel._transformers.capabilities import ModelSupports
from nemo_automodel._transformers.model_capabilities import query_capabilities
from nemo_automodel._transformers.registry import ModelRegistry
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.relic_y2k import Y2kSwaForCausalLM

pytestmark = pytest.mark.cpu_only


def _tiny_config() -> Qwen3Config:
    return Qwen3Config(
        architectures=["Y2kSwaForCausalLM"],
        auto_map={"AutoModelForCausalLM": "modeling_relic.RelicForCausalLM"},
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["sliding_attention", "full_attention"],
        use_sliding_window=True,
        sliding_window=4,
        max_position_embeddings=131072,
        rope_local_base_freq=10_000.0,
        rope_theta=1_000_000.0,
        tie_word_embeddings=False,
        use_cache=False,
        attn_implementation="sdpa",
    )


@pytest.fixture
def config() -> Qwen3Config:
    return _tiny_config()


def _model(config: Qwen3Config) -> Y2kSwaForCausalLM:
    return Y2kSwaForCausalLM(
        config, BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", rope_fusion=False)
    )


def test_checkpoint_dispatch_and_untied_policy(config: Qwen3Config, tmp_path: Path) -> None:
    config.save_pretrained(tmp_path)
    config = AutoConfig.from_pretrained(tmp_path, trust_remote_code=False, attn_implementation="sdpa")
    assert type(config) is Qwen3Config
    assert ModelRegistry.get_model_cls_from_model_arch(config.architectures[0]) is Y2kSwaForCausalLM
    model = _model(config)
    assert query_capabilities(config).supports_cp
    assert not ModelSupports(model).supports_cp  # SDPA does not provide the packed CP path.
    assert model.lm_head.weight is not model.model.embed_tokens.weight
    assert config.rope_parameters["rope_theta"] == 1_000_000
    assert [layer.self_attn.sliding_window for layer in model.model.layers] == [4, None]
    config.tie_word_embeddings = True
    with pytest.raises(NotImplementedError, match="tie_word_embeddings=True"):
        _model(config)


def test_invalid_rotary_or_window_settings(config: Qwen3Config) -> None:
    config.layer_types = ["full_attention"]
    with pytest.raises(ValueError, match="layer_types"):
        _model(config)
    config.layer_types = ["sliding_attention", "full_attention"]
    config.rope_parameters = {"rope_type": "linear", "factor": 2.0, "rope_theta": 1e6}
    with pytest.raises(ValueError, match="unscaled"):
        _model(config)
    config.rope_parameters = {"rope_type": "default", "rope_theta": 1e6}
    config.sliding_window = None
    with pytest.raises(ValueError, match="sliding_window"):
        _model(config)
    config.sliding_window = 4
    del config.rope_local_base_freq
    with pytest.raises(ValueError, match="rope_local_base_freq"):
        _model(config)


def test_released_rotary_tables_and_effective_rotation(config: Qwen3Config) -> None:
    """Check the actual Q/K entering SDPA, including after a whole-model BF16 cast."""
    torch.manual_seed(4)
    config.head_dim = 128
    config.sliding_window = 1024
    model = _model(config).eval()
    positions = torch.tensor([[0, 1, 4095, 32767, 131071]])
    ids = torch.tensor([[8, 9, 7, 6, 5]])
    tables = (model.model.local_rotary_emb, model.model.rotary_emb)
    for dtype in (torch.float32, torch.bfloat16):
        model.to(dtype)
        sdpa = Mock(wraps=ALL_ATTENTION_FUNCTIONS["sdpa"])
        with torch.no_grad(), patch.object(ALL_ATTENTION_FUNCTIONS, "get_interface", return_value=sdpa):
            outputs = model(ids, position_ids=positions, output_hidden_states=True)
        for index, (rotary, base) in enumerate(zip(tables, (10000, 1000000), strict=True)):
            inv = torch.pow(float(base), -torch.arange(64, dtype=torch.float64) / 64)
            if dtype == torch.float32:
                torch.testing.assert_close(rotary.inv_freq.double(), inv, rtol=1e-6, atol=0)
            angles = positions[..., None] * inv
            cos, sin = rotary(outputs.hidden_states[index], positions)
            # FP32 power and phase rounding grow in proportion to the unwrapped angle.
            bound = 3 * torch.finfo(torch.float32).eps * (angles.abs() + 1)
            for table, expected in ((cos, angles.cos()), (sin, angles.sin())):
                assert table.dtype == torch.float32
                assert ((table - expected.repeat(1, 1, 2)).abs() <= bound.repeat(1, 1, 2)).all()
            attn = model.model.layers[index].self_attn
            x = model.model.layers[index].input_layernorm(outputs.hidden_states[index])
            for actual, proj, norm in zip(
                sdpa.call_args_list[index].args[1:3],
                (attn.q_proj, attn.k_proj),
                (attn.q_norm, attn.k_norm),
                strict=True,
            ):
                qk = norm(proj(x).view(1, 5, -1, 128)).transpose(1, 2)
                real, imag = qk.double().chunk(2, dim=-1)
                rotated = torch.complex(real, imag) * torch.polar(torch.ones_like(angles), angles)
                expected = torch.cat((rotated.real, rotated.imag), dim=-1)
                tolerance = bound.repeat(1, 1, 2) + 2 * torch.finfo(dtype).eps
                assert ((actual - expected).abs() <= tolerance * (real.abs() + imag.abs()).repeat(1, 1, 1, 2)).all()


def _hf_logits(
    reference: HFQwen3ForCausalLM,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Run the two HF Qwen3 layers with Relic's distinct local and global RoPE bases."""
    hidden = reference.model.embed_tokens(input_ids)
    distance = position_ids[:, :, None] - position_ids[:, None, :]
    causal = (distance >= 0) & attention_mask[:, None, :].bool()
    sliding = causal & (distance < reference.config.sliding_window)
    # HF Qwen3 normally shares one table. Build each table in FP32 even for BF16 activations.
    for layer, base, mask in zip(reference.model.layers, (10_000.0, 1_000_000.0), (sliding, causal), strict=True):
        rotary = Qwen3RotaryEmbedding(Qwen3Config(head_dim=reference.config.head_dim, rope_theta=base))
        hidden = layer(hidden, attention_mask=mask[:, None], position_embeddings=rotary(hidden, position_ids))
    return reference.lm_head(reference.model.norm(hidden))


def test_matches_huggingface_logits_loss_and_gradients(config: Qwen3Config) -> None:
    torch.manual_seed(19)
    reference = HFQwen3ForCausalLM(config).train()
    model = _model(config).train()
    model.load_state_dict(reference.state_dict())
    tokens = torch.randint(config.vocab_size, (2, 12))
    positions = torch.tensor([range(12), range(4090, 4102)])
    mask = torch.ones_like(tokens)
    mask[1, -2:] = 0
    inputs = {"input_ids": tokens, "position_ids": positions, "attention_mask": mask}

    expected = _hf_logits(reference, **inputs)
    loss = F.cross_entropy(expected[:, :-1].flatten(0, 1), tokens[:, 1:].reshape(-1))
    actual = model(**inputs, labels=tokens)
    torch.testing.assert_close(actual.logits, expected, atol=1e-5, rtol=0)
    torch.testing.assert_close(actual.loss, loss, atol=1e-6, rtol=0)
    loss.backward()
    actual.loss.backward()
    parameters = dict(reference.named_parameters())
    for name, param in model.named_parameters():
        assert parameters[name].grad is not None, name
        torch.testing.assert_close(param.grad, parameters[name].grad, atol=1e-5, rtol=0, msg=name)

    with torch.no_grad():
        expected = _hf_logits(reference.bfloat16(), **inputs)
        torch.testing.assert_close(model.bfloat16()(**inputs).logits, expected, atol=0, rtol=0)


def test_released_window_includes_current_token(config: Qwen3Config) -> None:
    """The first layer must forget token zero exactly at query 1024, while global attention retains it."""
    torch.manual_seed(32)
    config.sliding_window = 1024
    model = _model(config).eval()
    tokens = torch.arange(1025).remainder(config.vocab_size).unsqueeze(0)
    changed = tokens.clone()
    changed[0, 0] = 1
    with torch.no_grad():
        before = model(tokens, output_hidden_states=True)
        after = model(changed, output_hidden_states=True)
    local_before = before.hidden_states[1]
    local_after = after.hidden_states[1]
    assert not torch.equal(local_before[:, 1023], local_after[:, 1023])
    torch.testing.assert_close(local_before[:, 1024], local_after[:, 1024], atol=0, rtol=0)
    assert not torch.equal(before.logits[:, 1024], after.logits[:, 1024])


def test_cached_decode_past_window(config: Qwen3Config) -> None:
    model = _model(config).eval()
    tokens = torch.arange(12).unsqueeze(0)
    with torch.no_grad():
        expected = model(tokens).logits
        prefix = model(tokens[:, :8], use_cache=True)
        suffix = model(tokens[:, 8:], past_key_values=prefix.past_key_values, use_cache=True)
    torch.testing.assert_close(suffix.logits, expected[:, 8:], atol=1e-6, rtol=1e-6)
