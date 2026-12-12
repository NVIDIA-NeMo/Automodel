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

"""Checkpoints the checkpointer saves from ``NemotronForDecision``: complete as saved, and restorable."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers.models.ministral3.configuration_ministral3 import Ministral3Config

from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules
from nemo_automodel.components.checkpoint.checkpointing import Checkpointer, CheckpointingConfig
from nemo_automodel.components.models.nemotron_decision.export import read_layout_block
from nemo_automodel.components.models.nemotron_decision.model import EARLIER_WEIGHT_NAMES, NemotronForDecision

PEFT_PREFIX = "base_model.model."


def _config() -> Ministral3Config:
    return Ministral3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        mask_token_id=3,
        architectures=["NemotronForDecision"],
        attn_implementation="sdpa",
    )


def _earlier_name(name: str) -> str:
    """The name earlier checkpoints and stages store a tensor under."""
    for standard_prefix, earlier_prefix in (("model.", "encoder."), ("lm_head.", "diffusion_head.")):
        if name.startswith(standard_prefix):
            return earlier_prefix + name.removeprefix(standard_prefix)
    return name


def _rename_tensors(directory: Path, pattern: str, rename: Callable[[str], str]) -> None:
    """Rewrite the safetensors files of ``directory`` that match ``pattern`` with renamed tensors."""
    for shard in directory.glob(pattern):
        weights = load_file(str(shard))
        renamed = {rename(name): tensor for name, tensor in weights.items()}
        assert set(renamed).isdisjoint(weights)
        save_file(renamed, str(shard), metadata={"format": "pt"})


def _write_base(root: Path, *, earlier_names: bool = False) -> None:
    """A BF16 base checkpoint with the decision contract files of a released single-read checkpoint."""
    torch.manual_seed(0)
    NemotronForDecision(_config()).to(torch.bfloat16).save_pretrained(root)
    if earlier_names:
        _rename_tensors(root, "*.safetensors", _earlier_name)
    decision = {"labels": {"choice": ["A", "B"]}, "decision_attention_layout": "state_sees_paired_question"}
    (root / "decision.json").write_text(json.dumps(decision, indent=2))
    (root / "decision_template.jinja").write_text("{{ decision_content }}")
    (root / "tokenizer.json").write_text("{}")


def _checkpointer(base: Path, stages: Path, *, is_peft: bool = False) -> Checkpointer:
    return Checkpointer(
        CheckpointingConfig(
            enabled=True,
            checkpoint_dir=str(stages),
            model_repo_id=str(base),
            model_cache_dir=str(base),
            model_save_format="safetensors",
            save_consolidated=False if is_peft else "every",
            is_peft=is_peft,
        ),
        dp_rank=0,
        tp_rank=0,
        pp_rank=0,
        moe_mesh=None,
    )


def _trained(base: Path) -> NemotronForDecision:
    """The base loaded for FP32 backbone fine-tuning, one projection moved off its BF16 value."""
    model = NemotronForDecision.from_pretrained(base, torch_dtype=torch.float32).eval()
    with torch.no_grad():
        model.model.layers[0].self_attn.q_proj.weight.add_(0.5)
    return model


def _layout(packed_read: bool = True):
    return read_layout_block(
        packed_read=packed_read,
        prompt_format="json-sep",
        state_end_token="<SPECIAL_101>",
        state_end_token_id=5,
        mask_token="<SPECIAL_100>",
        mask_token_id=3,
    )


@pytest.mark.parametrize("earlier_names", [False, True], ids=["standard-base", "earlier-base"])
def test_a_saved_backbone_stage_is_a_complete_checkpoint(tmp_path: Path, earlier_names: bool) -> None:
    """``<stage>/model/consolidated`` needs no export: base files, read layout, base dtypes, standard names."""
    base = tmp_path / "base"
    _write_base(base, earlier_names=earlier_names)
    model = _trained(base)
    model.read_layout = _layout()
    checkpointer = _checkpointer(base, tmp_path / "stages")
    checkpointer.save_model(model, str(tmp_path / "stages/step_1"))
    checkpointer.close()

    saved = tmp_path / "stages/step_1/model/consolidated"
    weights: dict[str, torch.Tensor] = {}
    for shard in saved.glob("*.safetensors"):
        weights.update(load_file(str(shard)))
    expected = model.state_dict()
    assert set(weights) == set(expected)  # the standard names, whatever the base stores
    for name, tensor in weights.items():
        assert tensor.dtype == torch.bfloat16
        torch.testing.assert_close(tensor, expected[name].to(torch.bfloat16), atol=0, rtol=0)

    for name in ("tokenizer.json", "decision_template.jinja"):
        assert (saved / name).read_bytes() == (base / name).read_bytes()
    config = json.loads((saved / "config.json").read_text())
    assert config == {
        **json.loads((base / "config.json").read_text()),
        "prompt_format": "json-sep",
        "packed_read": True,
        "read_layout": _layout(),
        "decision_attention_layout": "state_sees_no_questions",
    }
    assert json.loads((saved / "decision.json").read_text()) == {
        "labels": {"choice": ["A", "B"]},
        "decision_attention_layout": "state_sees_no_questions",
    }

    reloaded = NemotronForDecision.from_pretrained(saved, torch_dtype=torch.bfloat16)
    for name, tensor in reloaded.state_dict().items():
        torch.testing.assert_close(tensor, expected[name].to(torch.bfloat16), atol=0, rtol=0)


def test_a_stage_without_a_read_layout_keeps_the_base_configuration_bytes(tmp_path: Path) -> None:
    base = tmp_path / "base"
    _write_base(base)
    checkpointer = _checkpointer(base, tmp_path / "stages")
    checkpointer.save_model(_trained(base), str(tmp_path / "stages/step_1"))
    checkpointer.close()
    saved = tmp_path / "stages/step_1/model/consolidated"
    for name in ("config.json", "decision.json"):
        assert (saved / name).read_bytes() == (base / name).read_bytes()


@pytest.mark.parametrize("earlier_names", [False, True], ids=["standard-stage", "earlier-stage"])
def test_a_backbone_stage_restores(tmp_path: Path, earlier_names: bool) -> None:
    """A stage restores into a fresh model, also one saved before the weights took the standard names."""
    base = tmp_path / "base"
    _write_base(base)
    model = _trained(base)
    checkpointer = _checkpointer(base, tmp_path / "stages")
    checkpointer.save_model(model, str(tmp_path / "stages/step_1"))
    stage = tmp_path / "stages/step_1/model"
    if earlier_names:
        _rename_tensors(stage, "*.safetensors", _earlier_name)

    restored = NemotronForDecision.from_pretrained(base, torch_dtype=torch.float32).eval()
    checkpointer.load_model(restored, str(stage), key_mapping=EARLIER_WEIGHT_NAMES)
    checkpointer.close()
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], tensor, atol=0, rtol=0)


@pytest.mark.parametrize("earlier_names", [False, True], ids=["standard-stage", "earlier-stage"])
def test_a_lora_stage_restores(tmp_path: Path, earlier_names: bool) -> None:
    """An adapter stage restores into a fresh model, also one saved before the weights took the standard names."""
    base = tmp_path / "base"
    _write_base(base)
    peft_config = PeftConfig(target_modules=["*.q_proj", "*.v_proj"], dim=2, alpha=4, match_all_linear=False)

    def adapted() -> NemotronForDecision:
        model = NemotronForDecision.from_pretrained(base, torch_dtype=torch.float32).eval()
        apply_lora_to_linear_modules(model, peft_config)
        return model

    model = adapted()
    torch.manual_seed(1)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.copy_(torch.randn_like(parameter))
    adapter = {name: tensor.clone() for name, tensor in model.state_dict().items() if "lora_" in name}
    assert adapter

    checkpointer = _checkpointer(base, tmp_path / "stages", is_peft=True)
    checkpointer.save_model(model, str(tmp_path / "stages/step_1"), peft_config=peft_config)
    stage = tmp_path / "stages/step_1/model"
    saved = load_file(str(stage / "adapter_model.safetensors"))
    assert all(name.startswith(PEFT_PREFIX + "model.layers.") for name in saved)
    if earlier_names:
        _rename_tensors(
            stage, "adapter_model.safetensors", lambda name: PEFT_PREFIX + _earlier_name(name.removeprefix(PEFT_PREFIX))
        )

    restored = adapted()
    checkpointer.load_model(restored, str(stage), key_mapping=EARLIER_WEIGHT_NAMES)
    checkpointer.close()
    for name, tensor in adapter.items():
        torch.testing.assert_close(restored.state_dict()[name], tensor, atol=0, rtol=0)
