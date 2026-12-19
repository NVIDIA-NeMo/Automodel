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
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoConfig, Qwen3Config
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from nemo_automodel._transformers.capabilities import ModelSupports
from nemo_automodel._transformers.model_capabilities import query_capabilities
from nemo_automodel._transformers.registry import ModelRegistry
from nemo_automodel.components.checkpoint.checkpointing import Checkpointer
from nemo_automodel.components.checkpoint.config import CheckpointingConfig
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.relic_y2k import Y2kSwaForCausalLM

pytestmark = pytest.mark.cpu_only


_REFERENCE = Path(__file__).parent / "fixtures/reference.safetensors"


def _tiny_config() -> Qwen3Config:
    with TemporaryDirectory() as directory, safe_open(_REFERENCE, framework="pt") as f:
        (Path(directory) / "config.json").write_text(f.metadata()["config"])
        return AutoConfig.from_pretrained(directory, trust_remote_code=False, attn_implementation="sdpa")


@pytest.fixture
def config() -> Qwen3Config:
    return _tiny_config()


def _model(config: Qwen3Config) -> Y2kSwaForCausalLM:
    return Y2kSwaForCausalLM(
        config, BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", rope_fusion=False)
    )


def test_checkpoint_dispatch_and_untied_policy(config: Qwen3Config) -> None:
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


def test_publisher_logits_loss_and_gradients(config: Qwen3Config) -> None:
    """Compare two padded sequences [batch, sequence] and all parameter gradients to the publisher."""
    model = _model(config)
    reference = load_file(_REFERENCE)
    model.load_state_dict({k: v for k, v in reference.items() if k.startswith(("model.", "lm_head."))})
    inputs = {name: reference[name] for name in ("input_ids", "position_ids", "attention_mask")}
    result = model(**inputs, labels=inputs["input_ids"])
    torch.testing.assert_close(result.logits, reference["logits"], atol=1e-5, rtol=0)
    torch.testing.assert_close(result.loss, reference["loss"], atol=1e-6, rtol=0)
    result.loss.backward()
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, reference[f"grad.{name}"], atol=1e-5, rtol=0, msg=name)
    # CPU flash attention rounds BF16 differently on AVX2 and AVX512. Match the fixture's math SDPA.
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        logits = model.bfloat16()(**inputs).logits
        torch.testing.assert_close(logits.float(), reference["bf16_logits"], atol=0, rtol=0)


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


def test_training_and_native_checkpoint_roundtrip(config: Qwen3Config, tmp_path: Path) -> None:
    torch.manual_seed(5)
    model = _model(config)
    config.save_pretrained(tmp_path / "source")
    save_file(model.state_dict(), tmp_path / "source/model.safetensors")
    checkpointer = Checkpointer(
        CheckpointingConfig(
            enabled=True,
            checkpoint_dir=str(tmp_path),
            model_cache_dir=str(tmp_path),
            model_repo_id="source",
            model_save_format="safetensors",
            save_consolidated=True,
        ),
        dp_rank=0,
        tp_rank=0,
        pp_rank=0,
        moe_mesh=None,
    )
    trained = _model(config)
    checkpointer.load_model(trained, str(tmp_path / "source"), is_init_step=True)
    torch.testing.assert_close(trained.state_dict(), model.state_dict(), atol=0, rtol=0)
    optimizer = torch.optim.SGD(trained.parameters(), lr=0.05)
    tokens = torch.arange(12).unsqueeze(0)
    losses = []
    for _ in range(4):
        optimizer.zero_grad()
        loss = trained(tokens, labels=tokens).loss
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    checkpointer.save_model(trained, str(tmp_path / "saved"))
    reloaded = _model(config)
    checkpointer.load_model(reloaded, str(tmp_path / "saved/model"))
    exported = Y2kSwaForCausalLM.from_pretrained(tmp_path / "saved/model/consolidated", backend=model.backend)
    for restored in (reloaded, exported):
        assert restored.model.embed_tokens.weight is not restored.lm_head.weight
        assert restored.config.architectures == ["Y2kSwaForCausalLM"]
        torch.testing.assert_close(restored.state_dict(), trained.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(restored(tokens).logits, trained(tokens).logits)
