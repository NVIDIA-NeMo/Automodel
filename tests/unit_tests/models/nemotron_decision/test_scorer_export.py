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

"""Scorer equivalence, checkpoint-contract guard and export round trips on tiny CPU models."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from nemo_automodel.components.models.nemotron_decision.export import (
    checkpoint_fingerprint,
    export_full_checkpoint,
    merge_lora_checkpoint,
)
from nemo_automodel.components.models.nemotron_decision.scorer import (
    full_finetune_trainable,
    gather_head_rows,
    option_logits,
    require_decision_config,
)

HIDDEN, VOCAB = 8, 32


class TinyDiffusion(nn.Module):
    """Interface stand-in: bidirectional encoder over all positions and a bias-free decision head."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, HIDDEN)
        self.q_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.diffusion_head = nn.Linear(HIDDEN, VOCAB, bias=False)

    def get_output_embeddings(self) -> nn.Module:
        return self.diffusion_head

    def forward(self, input_ids: torch.Tensor, output_last_hidden_states_only: bool = False, use_cache: bool = True):
        """Encode token ids.

        Args:
            input_ids: Token ids, shape [batch, sequence].

        Returns:
            Namespace with ``last_hidden_state`` [batch, sequence, hidden] (each position sees the whole sequence).
        """
        h = self.embed(input_ids)
        h = h + self.q_proj(h.mean(dim=1, keepdim=True))
        return SimpleNamespace(last_hidden_state=h)


def _config(**overrides):
    base = {
        "architectures": ["NemotronForDecision"],
        "model_type": "ministral3",
        "is_causal": False,
        "mask_token_id": 3,
    }
    return SimpleNamespace(**{**base, **overrides})


def test_decision_checkpoint_is_accepted():
    require_decision_config(_config())


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"architectures": ["NemotronLabsDiffusionModel"]}, "architectures"),
        ({"model_type": "nemotron_labs_diffusion"}, "model_type"),
        ({"is_causal": True}, "bidirectionally"),
        ({"vision_config": {"hidden_size": 8}}, "vision"),
        ({"quantization_config": {"quant_method": "modelopt"}}, "quantized"),
        ({"architectures": ["LlamaForCausalLM"]}, "architectures"),
        ({"mask_token_id": None}, "mask_token_id"),
    ],
)
def test_unsupported_variants_fail_clearly(overrides, error):
    with pytest.raises(ValueError, match=error):
        require_decision_config(_config(**overrides))


def test_restricted_rows_equal_the_full_head_at_the_mask_and_train_only_the_backbone():
    torch.manual_seed(0)
    model = TinyDiffusion()
    model.diffusion_head.weight.requires_grad_(False)
    codes = [7, 9, 11]
    rows = gather_head_rows(model, codes)
    lookup = {token: rows[i] for i, token in enumerate(codes)}
    prompt = [5, 6, 8, 10]
    logits = option_logits(model, prompt, codes, mask_token_id=3, rows=lookup, device=torch.device("cpu"))
    full = model.diffusion_head(model(torch.tensor([[*prompt, 3]])).last_hidden_state[0, -1])[codes]
    torch.testing.assert_close(logits, full)
    assert logits.dtype == torch.float32
    logits.logsumexp(-1).backward()
    assert model.q_proj.weight.grad is not None and model.diffusion_head.weight.grad is None


def test_head_with_bias_is_rejected():
    model = TinyDiffusion()
    model.diffusion_head = nn.Linear(HIDDEN, VOCAB, bias=True)
    with pytest.raises(ValueError, match="bias"):
        gather_head_rows(model, [1])


def _write_base(root, seed=0):
    torch.manual_seed(seed)
    root.mkdir(parents=True)
    weights = {
        "encoder.layers.0.self_attn.q_proj.weight": torch.randn(HIDDEN, HIDDEN).to(torch.bfloat16),
        "diffusion_head.weight": torch.randn(VOCAB, HIDDEN).to(torch.bfloat16),
    }
    save_file(weights, str(root / "model.safetensors"))
    config = {"architectures": ["NemotronForDecision"], "model_type": "ministral3", "mask_token_id": 3}
    (root / "config.json").write_text(json.dumps(config))
    (root / "tokenizer.json").write_text("{}")
    (root / "decision.json").write_text('{"labels": {}}')
    return weights


def _standard_names(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename checkpoint tensors without changing their shapes, values, or storage.

    Args:
        weights: Named tensors of arbitrary shapes in the native checkpoint layout.

    Returns:
        The same tensors, with standard checkpoint names and unchanged shapes.
    """
    renamed = {}
    for name, tensor in weights.items():
        for module_prefix, standard_prefix in (("encoder.", "model."), ("diffusion_head.", "lm_head.")):
            if name.startswith(module_prefix):
                name = standard_prefix + name.removeprefix(module_prefix)
        renamed[name] = tensor
    return renamed


def _write_standard_base(root: Path) -> dict[str, torch.Tensor]:
    """A base checkpoint stored under the standard names, like current Nemotron 3.5 Decision releases."""
    weights = _standard_names(_write_base(root))
    save_file(weights, str(root / "model.safetensors"))
    return weights


def _write_adapter(root, rank=2, alpha=4, **extra):
    torch.manual_seed(1)
    root.mkdir(parents=True)
    a, b = torch.randn(rank, HIDDEN), torch.randn(HIDDEN, rank)
    prefix = "base_model.model.encoder.layers.0.self_attn.q_proj"
    save_file({f"{prefix}.lora_A.weight": a, f"{prefix}.lora_B.weight": b}, str(root / "adapter_model.safetensors"))
    (root / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": alpha, **extra}))
    return a, b


def test_lora_merge_reproduces_the_adapted_linear_and_keeps_the_base_config(tmp_path):
    base = _write_base(tmp_path / "base")
    a, b = _write_adapter(tmp_path / "adapter")
    receipt = merge_lora_checkpoint(tmp_path / "base", tmp_path / "adapter", tmp_path / "out")
    merged = load_file(str(tmp_path / "out/model.safetensors"))
    name = "encoder.layers.0.self_attn.q_proj.weight"
    expected = (base[name].float() + 2.0 * (b @ a)).to(torch.bfloat16)
    torch.testing.assert_close(merged[name], expected, atol=0, rtol=0)
    torch.testing.assert_close(merged["diffusion_head.weight"], base["diffusion_head.weight"], atol=0, rtol=0)
    assert receipt["lora_modules"] == 1 and receipt["scale"] == 2.0
    assert json.loads((tmp_path / "out/config.json").read_text()) == json.loads(
        (tmp_path / "base/config.json").read_text()
    )
    assert (tmp_path / "out/tokenizer.json").exists()
    # The merged linear computes what the adapted linear computed: x W^T + scale * x A^T B^T.
    x = torch.randn(5, HIDDEN)
    adapted = x @ base[name].float().T + 2.0 * (x @ a.T @ b.T)
    torch.testing.assert_close(x @ merged[name].float().T, adapted, atol=0.15, rtol=0.02)  # bf16 storage


def test_lora_merge_into_a_standard_named_base_keeps_its_names(tmp_path: Path) -> None:
    base = _write_standard_base(tmp_path / "base")
    a, b = _write_adapter(tmp_path / "adapter")
    merge_lora_checkpoint(tmp_path / "base", tmp_path / "adapter", tmp_path / "out")
    merged = load_file(str(tmp_path / "out/model.safetensors"))
    assert set(merged) == set(base)
    name = "model.layers.0.self_attn.q_proj.weight"
    torch.testing.assert_close(merged[name], (base[name].float() + 2.0 * (b @ a)).to(torch.bfloat16), atol=0, rtol=0)


@pytest.mark.parametrize(
    "extra,error",
    [({"use_dora": True}, "DoRA"), ({"rank_pattern": {"q": 4}}, "rank_pattern")],
)
def test_unsupported_adapters_are_rejected(tmp_path, extra, error):
    _write_base(tmp_path / "base")
    _write_adapter(tmp_path / "adapter", **extra)
    with pytest.raises(ValueError, match=error):
        merge_lora_checkpoint(tmp_path / "base", tmp_path / "adapter", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_adapter_for_a_different_base_is_rejected(tmp_path):
    root = tmp_path / "base"
    root.mkdir()
    save_file(
        {"encoder.layers.0.self_attn.q_proj.weight": torch.zeros(HIDDEN + 1, HIDDEN)}, str(root / "model.safetensors")
    )
    (root / "config.json").write_text("{}")
    _write_adapter(tmp_path / "adapter")
    with pytest.raises(ValueError, match="delta"):
        merge_lora_checkpoint(root, tmp_path / "adapter", tmp_path / "out")
    other = tmp_path / "other"
    other.mkdir()
    save_file({"diffusion_head.weight": torch.zeros(VOCAB, HIDDEN)}, str(other / "model.safetensors"))
    with pytest.raises(ValueError, match="different base"):
        merge_lora_checkpoint(other, tmp_path / "adapter", tmp_path / "out2")


def test_existing_output_is_never_overwritten(tmp_path):
    _write_base(tmp_path / "base")
    _write_adapter(tmp_path / "adapter")
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        merge_lora_checkpoint(tmp_path / "base", tmp_path / "adapter", tmp_path / "out")


def test_fingerprint_separates_same_shape_bases(tmp_path):
    _write_base(tmp_path / "a", seed=0)
    _write_base(tmp_path / "b", seed=1)
    assert checkpoint_fingerprint(tmp_path / "a") == checkpoint_fingerprint(tmp_path / "a")
    assert checkpoint_fingerprint(tmp_path / "a") != checkpoint_fingerprint(tmp_path / "b")
    with pytest.raises(FileNotFoundError):
        checkpoint_fingerprint(tmp_path)


def test_fingerprint_detects_interior_weight_changes(tmp_path):
    """A same-architecture base that differs only in the middle of a large shard (a fine-tuned projection)."""
    base = {"encoder.layers.0.mlp.up_proj.weight": torch.zeros(1024, 1024)}  # 4 MiB shard
    tuned = {"encoder.layers.0.mlp.up_proj.weight": torch.zeros(1024, 1024)}
    tuned["encoder.layers.0.mlp.up_proj.weight"][512, 512] = 1.0  # ~2 MiB from both ends of the file
    for name, weights in (("base", base), ("tuned", tuned)):
        (tmp_path / name).mkdir()
        save_file(weights, str(tmp_path / name / "model.safetensors"))
        (tmp_path / name / "config.json").write_text("{}")
    assert checkpoint_fingerprint(tmp_path / "base") != checkpoint_fingerprint(tmp_path / "tuned")
    assert checkpoint_fingerprint(tmp_path / "base", chunk_size=7) == checkpoint_fingerprint(tmp_path / "base")


def test_fingerprint_covers_the_decision_contract(tmp_path):
    _write_base(tmp_path / "a", seed=0)
    before = checkpoint_fingerprint(tmp_path / "a")
    (tmp_path / "a" / "decision_template.jinja").write_text("{{ decision_content }}")
    assert checkpoint_fingerprint(tmp_path / "a") != before


def test_full_export_casts_to_base_dtypes_and_rejects_mismatched_tensors(tmp_path):
    base = _write_base(tmp_path / "base")
    trained_dir = tmp_path / "consolidated"
    trained_dir.mkdir()
    trained = {k: v.float() + 0.5 for k, v in base.items()}
    save_file(trained, str(trained_dir / "model.safetensors"))
    export_full_checkpoint(tmp_path / "base", trained_dir, tmp_path / "out")
    out = load_file(str(tmp_path / "out/model.safetensors"))
    for name, tensor in trained.items():
        assert out[name].dtype == torch.bfloat16
        torch.testing.assert_close(out[name], tensor.to(torch.bfloat16), atol=0, rtol=0)
    assert (tmp_path / "out/decision.json").read_text() == (tmp_path / "base/decision.json").read_text()
    save_file({"diffusion_head.weight": torch.zeros(VOCAB, HIDDEN)}, str(trained_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="do not match"):
        export_full_checkpoint(tmp_path / "base", trained_dir, tmp_path / "out2")


def test_full_export_into_a_standard_named_base_keeps_its_names(tmp_path: Path) -> None:
    base = _write_standard_base(tmp_path / "base")
    trained_dir = tmp_path / "consolidated"
    trained_dir.mkdir()
    # Trained weights under the module names map onto the base's standard names.
    trained = {name: tensor.float() + 0.5 for name, tensor in _write_base(tmp_path / "module_names").items()}
    save_file(trained, str(trained_dir / "model.safetensors"))
    export_full_checkpoint(tmp_path / "base", trained_dir, tmp_path / "out")
    out = load_file(str(tmp_path / "out/model.safetensors"))
    assert set(out) == set(base)
    for name, tensor in _standard_names(trained).items():
        torch.testing.assert_close(out[name], tensor.to(torch.bfloat16), atol=0, rtol=0)


@pytest.mark.parametrize(
    "name,trainable",
    [
        ("encoder.layers.3.mlp.up_proj.weight", True),
        ("encoder.layers.0._checkpoint_wrapped_module.self_attn.q_proj.weight", True),
        ("encoder.norm.weight", True),
        ("encoder.embed_tokens.weight", False),
        ("diffusion_head.weight", False),
    ],
)
def test_full_finetuning_scope(name, trainable):
    assert full_finetune_trainable(name) is trainable


# The read_layout block of a released always-packed checkpoint's config.json (its "reference" packer file aside).
RELEASED_READ_LAYOUT = {
    "packed_read": True,
    "prompt_format": "json-sep",
    "state_end_token": "<SPECIAL_101>",
    "state_end_token_id": 101,
    "state_end": "state = the prompt up to and including the state_end_token (right after the state value)",
    "mask_token": "<SPECIAL_100>",
    "mask_token_id": 100,
    "layout": "[state][question 1 + mask][question 2 + mask] ... in request order",
    "attention": "state->state; question->state+self; no question<->question",
    "positions": "state 0..|S|-1; each question restarts at |S|",
    "read_slot": "each question's mask token; softmax over its option-code tokens",
    "single_read": "packed_read false: one bidirectional sequence per question (prompt + mask), read at its mask",
}


def _layout(packed_read=True):
    from nemo_automodel.components.models.nemotron_decision.export import read_layout_block

    return read_layout_block(
        packed_read=packed_read,
        prompt_format="json-sep",
        state_end_token="<SPECIAL_101>",
        state_end_token_id=101,
        mask_token="<SPECIAL_100>",
        mask_token_id=100,
    )


def test_read_layout_block_has_the_released_keys_and_values():
    assert _layout() == RELEASED_READ_LAYOUT
    assert list(_layout()) == list(RELEASED_READ_LAYOUT)
    assert _layout(False) == {**RELEASED_READ_LAYOUT, "packed_read": False}


@pytest.mark.parametrize("method", ["lora", "full"])
def test_export_records_the_read_layout_in_config(tmp_path, method):
    _write_base(tmp_path / "base")
    base_config = json.loads((tmp_path / "base/config.json").read_text())
    if method == "lora":
        _write_adapter(tmp_path / "adapter")
        merge_lora_checkpoint(tmp_path / "base", tmp_path / "adapter", tmp_path / "out", read_layout=_layout())
    else:
        (tmp_path / "trained").mkdir()
        save_file(load_file(str(tmp_path / "base/model.safetensors")), str(tmp_path / "trained/model.safetensors"))
        export_full_checkpoint(tmp_path / "base", tmp_path / "trained", tmp_path / "out", read_layout=_layout())
    config = json.loads((tmp_path / "out/config.json").read_text())
    assert config == {
        **base_config,
        "prompt_format": "json-sep",
        "packed_read": True,
        "read_layout": _layout(),
        "decision_attention_layout": "state_sees_no_questions",
    }
    assert list(config)[-4:] == ["prompt_format", "packed_read", "read_layout", "decision_attention_layout"]


def test_export_keeps_base_read_layout_keys_and_without_a_layout_copies_config_bytes(tmp_path):
    _write_base(tmp_path / "base")
    config = json.loads((tmp_path / "base/config.json").read_text())
    config.update(
        prompt_format="json-sep", packed_read=True, read_layout={**_layout(), "reference": "packed_layout.py"}
    )
    (tmp_path / "base/config.json").write_text(json.dumps(config))
    _write_adapter(tmp_path / "adapter")
    merge_lora_checkpoint(tmp_path / "base", tmp_path / "adapter", tmp_path / "plain")
    assert (tmp_path / "plain/config.json").read_bytes() == (tmp_path / "base/config.json").read_bytes()
    merge_lora_checkpoint(tmp_path / "base", tmp_path / "adapter", tmp_path / "single", read_layout=_layout(False))
    exported = json.loads((tmp_path / "single/config.json").read_text())
    assert exported["packed_read"] is False and exported["read_layout"]["packed_read"] is False
    assert exported["read_layout"]["reference"] == "packed_layout.py"
    assert list(exported) == [*config, "decision_attention_layout"]  # existing keys keep their place
    assert exported["decision_attention_layout"] == "state_sees_own_question"


def _write_released_decision_json(base_dir: Path) -> dict:
    # decision.json of a released single-read checkpoint (labels trimmed).
    decision = {
        "labels": {"choice": ["A", "B"]},
        "state_end_token_id": 101,
        "readout_token_id": 100,
        "decision_attention_layout": "state_sees_paired_question",
    }
    (base_dir / "decision.json").write_text(json.dumps(decision, indent=2))
    return decision


@pytest.mark.parametrize(
    "packed_read,expected",
    [(True, "state_sees_no_questions"), (False, "state_sees_paired_question")],
)
def test_export_sets_the_serving_attention_layout_in_decision_json(tmp_path, packed_read, expected):
    _write_base(tmp_path / "base")
    decision = _write_released_decision_json(tmp_path / "base")
    _write_adapter(tmp_path / "adapter")
    merge_lora_checkpoint(tmp_path / "base", tmp_path / "adapter", tmp_path / "out", read_layout=_layout(packed_read))
    exported = json.loads((tmp_path / "out/decision.json").read_text())
    assert exported == {**decision, "decision_attention_layout": expected}
    config = json.loads((tmp_path / "out/config.json").read_text())
    single = "state_sees_own_question"
    assert config["decision_attention_layout"] == ("state_sees_no_questions" if packed_read else single)
    if not packed_read:  # the base's single-read value is kept as written
        assert (tmp_path / "out/decision.json").read_bytes() == (tmp_path / "base/decision.json").read_bytes()


def test_single_read_export_of_a_packed_base_resets_decision_json(tmp_path):
    _write_base(tmp_path / "base")
    decision = _write_released_decision_json(tmp_path / "base")
    decision["decision_attention_layout"] = "state_sees_no_questions"
    (tmp_path / "base/decision.json").write_text(json.dumps(decision))
    _write_adapter(tmp_path / "adapter")
    merge_lora_checkpoint(tmp_path / "base", tmp_path / "adapter", tmp_path / "out", read_layout=_layout(False))
    exported = json.loads((tmp_path / "out/decision.json").read_text())
    assert exported["decision_attention_layout"] == "state_sees_paired_question"


def test_export_without_a_layout_keeps_decision_json_bytes(tmp_path):
    _write_base(tmp_path / "base")
    _write_released_decision_json(tmp_path / "base")
    _write_adapter(tmp_path / "adapter")
    merge_lora_checkpoint(tmp_path / "base", tmp_path / "adapter", tmp_path / "out")
    assert (tmp_path / "out/decision.json").read_bytes() == (tmp_path / "base/decision.json").read_bytes()
