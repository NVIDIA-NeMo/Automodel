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
# Provenance: fixtures/released/lafa-0.5B/config.json is the config.json of the released checkpoint lafa-hf/lafa-0.5B
# (Apache License 2.0); its flow_config supplies the flow settings here. fixtures/released/released_layouts.json lists
# the tensor names of the released checkpoints, read from their safetensors headers only (no weights were downloaded).

"""Converting a plain Qwen2 checkpoint into a Lafa checkpoint that predicts exactly as the base model."""

import json
import logging
import re
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa.config import LafaConfig
from nemo_automodel.components.models.lafa import convert as convert_module
from nemo_automodel.components.models.lafa.convert import convert_qwen_to_lafa, main
from nemo_automodel.components.models.lafa.convert import logger as convert_logger
from nemo_automodel.components.models.lafa.model import LafaForCausalLM

pytestmark = pytest.mark.cpu_only

RELEASED = Path(__file__).with_name("fixtures") / "released"
RELEASED_FLOW = json.loads((RELEASED / "lafa-0.5B" / "config.json").read_text())["flow_config"]
RELEASED_TENSORS = json.loads((RELEASED / "released_layouts.json").read_text())["lafa-hf/lafa-0.5B"]["tensors"]
BACKEND = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", rope="torch", rope_fusion=False)
ATOL = 1e-5
TINY_LAYERS = 3
TINY_VOCAB = 256
CHAT_TEMPLATE = "{{ messages }}"


@pytest.fixture
def qwen_dir(tmp_path: Path) -> Path:
    """A tiny random Qwen2 that ties its head to the embedding, as Qwen2.5-0.5B does, saved with a tokenizer file."""
    torch.manual_seed(0)
    config = Qwen2Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=TINY_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=TINY_VOCAB,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        pad_token_id=0,
    )
    model = Qwen2ForCausalLM(config)
    path = tmp_path / "qwen"
    model.save_pretrained(path)
    (path / "chat_template.jinja").write_text(CHAT_TEMPLATE)
    return path


def _base_model(path: Path) -> Qwen2ForCausalLM:
    return Qwen2ForCausalLM.from_pretrained(path, attn_implementation="eager", dtype=torch.float32).eval()


def _converted_model(path: Path) -> LafaForCausalLM:
    model = LafaForCausalLM(LafaConfig.from_pretrained(path), BACKEND)
    model.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
    return model.eval()


@pytest.mark.parametrize("self_condition", [False, True], ids=["plain", "self-cond"])
def test_converted_model_predicts_as_base_model(qwen_dir, tmp_path, self_condition):
    """The clean half of the converted model's forward gives the base Qwen2's logits on one prompt."""
    convert_qwen_to_lafa(qwen_dir, tmp_path / "lafa", RELEASED_FLOW)
    base, converted = _base_model(qwen_dir), _converted_model(tmp_path / "lafa")
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(1, TINY_VOCAB, (1, 16), generator=generator)
    answer_mask = torch.ones(1, 16, dtype=torch.bool)
    answer_mask[:, :5] = False
    # The clean half does not attend to the noisy half, so these draws do not reach its logits.
    t = torch.rand(1, 16, generator=generator)
    noise = torch.randn(1, 16, converted.config.backbone_config.hidden_size, generator=generator) * 0.05

    with torch.no_grad():
        expected = base(input_ids).logits
        logits = converted(input_ids, answer_mask, t=t, noise=noise, self_condition=self_condition).logits

    torch.testing.assert_close(logits[:, : input_ids.shape[1]], expected, atol=ATOL, rtol=0)


def test_conversion_keeps_the_source_rotary_frequencies_unrounded(qwen_dir, tmp_path):
    """A bf16 source still gets float32 RoPE frequencies, so the converted model predicts as the base model."""
    bf16_dir = tmp_path / "qwen_bf16"
    Qwen2ForCausalLM.from_pretrained(qwen_dir, dtype=torch.bfloat16).save_pretrained(bf16_dir)

    config = convert_qwen_to_lafa(bf16_dir, tmp_path / "lafa", RELEASED_FLOW)

    assert config.rotary_buffer_dtype == "float32"
    assert LafaConfig.from_pretrained(tmp_path / "lafa").rotary_buffer_dtype == "float32"
    rotary = LafaForCausalLM(config, BACKEND).backbone.model.rotary_emb
    rotary.set_weight_dtype(torch.bfloat16)
    cos, _ = rotary(torch.zeros(1, 64, 64), torch.arange(64).unsqueeze(0))
    base_cos, _ = Qwen2ForCausalLM.from_pretrained(bf16_dir).model.rotary_emb(
        torch.zeros(1, 64, 64), torch.arange(64).unsqueeze(0)
    )
    torch.testing.assert_close(cos.float(), base_cos.float(), atol=0, rtol=0)


def test_conversion_builds_the_model_with_plain_pytorch_backends(qwen_dir, tmp_path, monkeypatch):
    """The default backend adds Transformer Engine `_extra_state` entries when CUDA is visible; conversion avoids it."""
    built = []

    def spy(config, backend=None):
        built.append(backend)
        return LafaForCausalLM(config, backend)

    monkeypatch.setattr(convert_module, "LafaForCausalLM", spy)

    convert_qwen_to_lafa(qwen_dir, tmp_path / "lafa", RELEASED_FLOW)

    (backend,) = built
    assert (backend.attn, backend.linear, backend.rms_norm, backend.rope, backend.rope_fusion) == (
        "sdpa",
        "torch",
        "torch_fp32",
        "torch",
        False,
    )


def test_converted_checkpoint_layout_and_initialisation(qwen_dir, tmp_path):
    """The checkpoint has the released lafa-0.5B layout, the base weights, an untied head and identity Lafa modules."""
    config = convert_qwen_to_lafa(qwen_dir, tmp_path / "lafa", RELEASED_FLOW)
    state = load_file(str(tmp_path / "lafa" / "model.safetensors"))
    base = load_file(str(qwen_dir / "model.safetensors"))
    embedding = base["model.embed_tokens.weight"]

    assert {re.sub(r"(layers)\.\d+\.", r"\1.{i}.", key) for key in state} == set(RELEASED_TENSORS)
    assert len([key for key in state if key.endswith("adaLN_modulation.1.weight")]) == TINY_LAYERS
    for key, value in base.items():
        assert torch.equal(state[f"backbone.{key}"], value), key
    assert "lm_head.weight" not in base
    assert torch.equal(state["backbone.lm_head.weight"], embedding)
    for key, value in state.items():
        if key.endswith("adaLN_modulation.1.weight") or key.startswith("sc_lin_") or key == "_embed_init_norm":
            assert not value.any(), key
    assert config.noise_sigma == embedding.to(torch.bfloat16).std().item()
    assert config.tie_word_embeddings is False
    assert config.backbone_config.tie_word_embeddings is False
    assert config.architectures == ["LafaForCausalLM"]
    assert config.flow_config == RELEASED_FLOW
    assert (tmp_path / "lafa" / "chat_template.jinja").read_text() == CHAT_TEMPLATE
    reloaded = LafaConfig.from_pretrained(tmp_path / "lafa")
    assert reloaded.to_dict() == config.to_dict()


def test_converted_checkpoint_keeps_the_source_dtype(qwen_dir, tmp_path):
    """A bfloat16 source gives a bfloat16 checkpoint, as the released ones are, with the base weights unchanged."""
    bf16_dir = tmp_path / "qwen_bf16"
    Qwen2ForCausalLM.from_pretrained(qwen_dir, dtype=torch.bfloat16).save_pretrained(bf16_dir)
    assert Qwen2Config.from_pretrained(bf16_dir).dtype == torch.bfloat16

    config = convert_qwen_to_lafa(bf16_dir, tmp_path / "lafa", RELEASED_FLOW)
    state = load_file(str(tmp_path / "lafa" / "model.safetensors"))
    base = load_file(str(bf16_dir / "model.safetensors"))

    assert config.dtype == torch.bfloat16
    assert LafaConfig.from_pretrained(tmp_path / "lafa").dtype == torch.bfloat16
    assert {value.dtype for value in state.values()} == {torch.bfloat16}
    for key, value in base.items():
        assert torch.equal(state[f"backbone.{key}"], value), key
    assert torch.equal(state["backbone.lm_head.weight"], base["model.embed_tokens.weight"])
    assert config.noise_sigma == base["model.embed_tokens.weight"].std().item()
    model = _converted_model(tmp_path / "lafa")
    assert {parameter.dtype for parameter in model.parameters()} == {torch.bfloat16}


def test_converted_head_is_not_shared_with_embedding(qwen_dir, tmp_path):
    """Lafa unties the head: training the converted embedding leaves the head unchanged."""
    convert_qwen_to_lafa(qwen_dir, tmp_path / "lafa", RELEASED_FLOW)
    model = _converted_model(tmp_path / "lafa")
    head = model.get_output_embeddings().weight
    before = head.detach().clone()

    with torch.no_grad():
        model.get_input_embeddings().weight.add_(1.0)

    assert torch.equal(head, before)


@pytest.mark.parametrize(
    "changes",
    [{"adaln_init_scale": 1e-3}, {"adaln_gate_init": 0.0}],
    ids=["random-adaln-weights", "zero-gate"],
)
def test_rejects_flow_settings_without_identity_adaln(qwen_dir, tmp_path, changes):
    """Settings that do not start adaLN at identity are refused, and nothing is written."""
    with pytest.raises(ValueError, match="adaLN to start at identity"):
        convert_qwen_to_lafa(qwen_dir, tmp_path / "lafa", {**RELEASED_FLOW, **changes})
    assert not (tmp_path / "lafa").exists()


def test_rejects_untied_checkpoint_without_head(qwen_dir, tmp_path):
    """A checkpoint that neither ties nor stores its head cannot be converted."""
    config = json.loads((qwen_dir / "config.json").read_text())
    (qwen_dir / "config.json").write_text(json.dumps({**config, "tie_word_embeddings": False}))
    with pytest.raises(ValueError, match="does not tie it to the embedding"):
        convert_qwen_to_lafa(qwen_dir, tmp_path / "lafa", RELEASED_FLOW)


def test_rejects_a_source_that_is_not_qwen(qwen_dir, tmp_path):
    """A checkpoint of another model type is refused, and nothing is written."""
    config = json.loads((qwen_dir / "config.json").read_text())
    (qwen_dir / "config.json").write_text(json.dumps({**config, "model_type": "llama"}))
    with pytest.raises(ValueError, match="got model_type 'llama'"):
        convert_qwen_to_lafa(qwen_dir, tmp_path / "lafa", RELEASED_FLOW)
    assert not (tmp_path / "lafa").exists()


def test_rejects_a_source_without_the_embedding(qwen_dir, tmp_path):
    """A checkpoint that lacks the token embedding is refused, and nothing is written."""
    weights = load_file(str(qwen_dir / "model.safetensors"))
    del weights["model.embed_tokens.weight"]
    save_file(weights, str(qwen_dir / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="has no 'model.embed_tokens.weight'"):
        convert_qwen_to_lafa(qwen_dir, tmp_path / "lafa", RELEASED_FLOW)
    assert not (tmp_path / "lafa").exists()


def test_rejects_a_source_without_weights(qwen_dir, tmp_path):
    """A folder with a configuration but no safetensors file is refused."""
    (qwen_dir / "model.safetensors").unlink()
    with pytest.raises(ValueError, match=r"has no \*.safetensors weights"):
        convert_qwen_to_lafa(qwen_dir, tmp_path / "lafa", RELEASED_FLOW)


def test_rejects_shards_that_repeat_a_weight(qwen_dir, tmp_path):
    """Two shards that both hold a weight are refused, rather than one silently winning."""
    weights = load_file(str(qwen_dir / "model.safetensors"))
    (qwen_dir / "model.safetensors").unlink()
    repeated = "model.norm.weight"
    save_file(weights, str(qwen_dir / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
    save_file(
        {repeated: weights[repeated]}, str(qwen_dir / "model-00002-of-00002.safetensors"), metadata={"format": "pt"}
    )
    with pytest.raises(ValueError, match=f"repeats weights of another shard: \\['{repeated}'\\]"):
        convert_qwen_to_lafa(qwen_dir, tmp_path / "lafa", RELEASED_FLOW)


@pytest.mark.parametrize("content", ["[]", '"flow"', "4"], ids=["list", "string", "number"])
def test_command_line_rejects_flow_settings_that_are_not_an_object(qwen_dir, tmp_path, capsys, content):
    """The command line refuses a flow-config file that does not hold a JSON object, and writes nothing."""
    flow_path = tmp_path / "flow.json"
    flow_path.write_text(content)

    with pytest.raises(SystemExit) as exit_info:
        main(["--source", str(qwen_dir), "--output", str(tmp_path / "cli"), "--flow-config", str(flow_path)])

    assert exit_info.value.code == 2
    assert "must hold a JSON object of flow settings" in capsys.readouterr().err
    assert not (tmp_path / "cli").exists()


@pytest.mark.parametrize(
    ("changes", "expected"),
    [({}, (200, 500)), ({"time_warp_num_bins": 64, "time_warp_start_step": 0}, (64, 0))],
    ids=["left-out", "given"],
)
def test_warp_settings_default_to_the_training_script(qwen_dir, tmp_path, changes, expected):
    """A setting the flow JSON leaves out takes the training script's default; one it gives is kept."""
    flow = {key: value for key, value in RELEASED_FLOW.items() if not key.startswith("time_warp_")}
    convert_qwen_to_lafa(qwen_dir, tmp_path / "lafa", {**flow, **changes})

    settings = LafaConfig.from_pretrained(tmp_path / "lafa").flow_settings
    assert (settings.time_warp_num_bins, settings.time_warp_start_step) == expected


def test_command_line_logs_where_it_wrote(qwen_dir, tmp_path, caplog, capsys):
    """The command line reports the output folder and noise scale through the logger, and prints nothing."""
    flow_path = tmp_path / "flow.json"
    flow_path.write_text(json.dumps(RELEASED_FLOW))
    output = tmp_path / "cli"

    with caplog.at_level(logging.INFO, logger=convert_logger.name):
        main(["--source", str(qwen_dir), "--output", str(output), "--flow-config", str(flow_path)])

    config = LafaConfig.from_pretrained(output)
    assert f"Wrote a Lafa checkpoint to {output} (noise_sigma {config.noise_sigma})." in caplog.messages
    assert capsys.readouterr().out == ""


def test_command_line_writes_the_same_checkpoint(qwen_dir, tmp_path):
    """The command line gives the same checkpoint as the function."""
    flow_path = tmp_path / "flow.json"
    flow_path.write_text(json.dumps(RELEASED_FLOW))
    convert_qwen_to_lafa(qwen_dir, tmp_path / "direct", RELEASED_FLOW)

    main(["--source", str(qwen_dir), "--output", str(tmp_path / "cli"), "--flow-config", str(flow_path)])

    direct = load_file(str(tmp_path / "direct" / "model.safetensors"))
    cli = load_file(str(tmp_path / "cli" / "model.safetensors"))
    assert direct.keys() == cli.keys()
    for key in direct:
        if not key.startswith("time_embed."):  # freshly initialised, so it differs between runs
            assert torch.equal(direct[key], cli[key]), key
