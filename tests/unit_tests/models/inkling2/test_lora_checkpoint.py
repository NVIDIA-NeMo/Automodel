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

"""LoRA saves hold attention adapters under the released projection names, and load back."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from nemo_automodel.components._peft.lora import apply_lora_to_linear_modules
from nemo_automodel.components.checkpoint.config import CheckpointingConfig
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.inkling2.config import Inkling2Config, Inkling2TextConfig
from nemo_automodel.components.models.inkling2.model import Inkling2ForCausalLM
from nemo_automodel.components.models.inkling2.multimodal import Inkling2ForConditionalGeneration
from nemo_automodel.shared.peft_config import PeftConfig

from .test_loop import looped_config, looped_model
from .test_multimodal import vision_config
from .test_reference import tiny_config

pytestmark = pytest.mark.cpu_only

ATTENTION = ["*.attn.qkvr", "*.attn.wo_ud"]
RELEASED = ["attn_sink_proj", "gate_attn", "wk_dv", "wo_ud", "wq_du", "wr_du", "wv_dv"]
# The fused qkvr row order, [Q, K, V, R, gate, sink], before its padding rows.
FUSED_ORDER = ["wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "attn_sink_proj"]


def with_padding(config: Inkling2TextConfig) -> Inkling2TextConfig:
    """Give local and full-attention layers different fused qkvr sizes, neither a multiple of 8.

    Full-attention layers get 4 heads of 8 (Q 32, K 16, V 16, R 8, gate 32, sink 4 = 108 rows, padded to 112) and
    local layers 2 query heads (16 + 16 + 16 + 4 + 16 + 2 = 70 rows, padded to 72).
    """
    config.d_rel = 2
    config.swa_num_attention_heads = 2
    return config


def build(config: Inkling2TextConfig) -> Inkling2ForCausalLM:
    """Build the text model of ``config``, looped when it has a loop config."""
    return looped_model(config) if config.loop_config is not None else Inkling2ForCausalLM(config)


def save_lora_run(
    model: Inkling2ForCausalLM,
    folder: Path,
    target_modules: list[str],
    *,
    lora_dtype: str = "float32",
    use_memory_efficient_lora: bool = False,
) -> Path:
    """Apply rank-4 LoRA with nonzero A and B to ``model`` and save it with the PEFT checkpointer."""
    peft = PeftConfig(
        target_modules=target_modules,
        dim=4,
        alpha=8,
        dropout=0,
        lora_dtype=lora_dtype,
        use_memory_efficient_lora=use_memory_efficient_lora,
    )
    apply_lora_to_linear_modules(model, peft)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_" in name:
                parameter.normal_(std=0.2)
    checkpointer = CheckpointingConfig(is_async=False, model_save_format="safetensors", is_peft=True).build(0, 0, 0)
    try:
        model.save_pretrained(str(folder), checkpointer=checkpointer, peft_config=peft)
    finally:
        checkpointer.close()
    return folder / "model"


def resume_lora_run(
    config: Inkling2TextConfig, base: dict[str, torch.Tensor], folder: Path, target_modules: list[str]
) -> Inkling2ForCausalLM:
    """Build a rank-4 LoRA model on the ``base`` weights and load the adapter saved in ``folder``.

    Args:
        config: Text config of the model that wrote ``folder``.
        base: Native state dict of that model before LoRA was applied; each tensor has its parameter's shape.
        folder: A ``model`` directory written by the PEFT checkpointer.
        target_modules: LoRA targets of the run.

    Returns:
        The model with the base weights and the saved adapter loaded.
    """
    model = build(config)
    model.load_state_dict(base, strict=True)
    apply_lora_to_linear_modules(model, PeftConfig(target_modules=target_modules, dim=4, alpha=8, dropout=0))
    checkpointer = CheckpointingConfig(is_async=False, model_save_format="safetensors", is_peft=True).build(0, 0, 0)
    try:
        checkpointer.load_model(model, str(folder))
    finally:
        checkpointer.close()
    return model


@pytest.mark.parametrize("looped", [False, True], ids=["small", "loop"])
def test_saved_adapter_merged_into_released_weights_matches_the_lora_model(tmp_path: Path, looped: bool) -> None:
    """LoRA save -> scale * B @ A added to each released projection -> same logits as the LoRA model."""
    torch.manual_seed(29)
    config = with_padding(looped_config() if looped else tiny_config())
    model = build(config)
    full = next(i for i in range(config.num_hidden_layers) if i not in config.local_layer_ids)
    assert [model.layers[str(i)].attn.qkvr.out_features for i in (0, full)] == [72, 112]
    adapter = model.state_dict_adapter
    released = {key: value.detach().clone() for key, value in adapter.to_hf(model.state_dict()).items()}
    saved = save_lora_run(model, tmp_path / "run", ATTENTION)
    ids = torch.randint(0, config.unpadded_vocab_size, (2, 11))
    with torch.no_grad():
        expected = model(ids)

    peft = json.loads((saved / "adapter_config.json").read_text())
    assert (peft["r"], peft["lora_alpha"]) == (4, 8)
    assert peft["target_modules"] == sorted(
        f"model.llm.layers.{layer}.attn.{name}" for layer in range(config.num_hidden_layers) for name in RELEASED
    )
    tensors = load_file(str(saved / "adapter_model.safetensors"))
    assert set(tensors) == {
        f"base_model.model.model.llm.layers.{layer}.attn.{name}.lora_{side}.weight"
        for layer in range(config.num_hidden_layers)
        for name in RELEASED
        for side in "AB"
    }

    merged = dict(released)
    for layer in range(config.num_hidden_layers):
        for name in RELEASED:
            stem = f"model.llm.layers.{layer}.attn.{name}"
            lora_a = tensors[f"base_model.model.{stem}.lora_A.weight"]
            lora_b = tensors[f"base_model.model.{stem}.lora_B.weight"]
            merged[f"{stem}.weight"] = released[f"{stem}.weight"] + peft["lora_alpha"] / peft["r"] * lora_b @ lora_a
    plain = build(config)
    plain.load_state_dict(adapter.from_hf(merged), strict=True)
    with torch.no_grad():
        actual = plain(ids)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
    # The adapter moved the output, so the match is not that of two unadapted models.
    plain.load_state_dict(adapter.from_hf(released), strict=True)
    with torch.no_grad():
        assert not torch.allclose(plain(ids), expected, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize("looped", [False, True], ids=["small", "loop"])
def test_saved_adapter_resumes_and_a_fused_save_still_loads(tmp_path: Path, looped: bool) -> None:
    """A run resumes from its own save, and from a save written with the fused qkvr adapter."""
    torch.manual_seed(37)
    config = with_padding(looped_config() if looped else tiny_config())
    model = build(config)
    base = {key: value.detach().clone() for key, value in model.state_dict().items()}
    saved = save_lora_run(model, tmp_path / "run", ATTENTION)
    ids = torch.randint(0, config.unpadded_vocab_size, (2, 11))
    with torch.no_grad():
        expected = model(ids)

    resumed = resume_lora_run(config, base, saved, ATTENTION)
    with torch.no_grad():
        torch.testing.assert_close(resumed(ids), expected, rtol=0, atol=0)
    for layer in range(config.num_hidden_layers):
        source, loaded = model.layers[str(layer)].attn, resumed.layers[str(layer)].attn
        rows = sum(source.split_sizes)
        torch.testing.assert_close(loaded.qkvr.lora_A.weight, source.qkvr.lora_A.weight, rtol=0, atol=0)
        torch.testing.assert_close(loaded.qkvr.lora_B.weight[:rows], source.qkvr.lora_B.weight[:rows], rtol=0, atol=0)
        # The padding rows are not saved; the forward never reads them, and they come back as zeros.
        assert loaded.qkvr.lora_B.weight.shape == source.qkvr.lora_B.weight.shape
        assert source.qkvr.lora_B.weight[rows:].any() and not loaded.qkvr.lora_B.weight[rows:].any()
        torch.testing.assert_close(loaded.wo_ud.lora_A.weight, source.wo_ud.lora_A.weight, rtol=0, atol=0)
        torch.testing.assert_close(loaded.wo_ud.lora_B.weight, source.wo_ud.lora_B.weight, rtol=0, atol=0)

    # Saves written before the released names hold the fused adapter under its native name.
    fused = {
        f"base_model.model.{name}": parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if ".lora_" in name
    }
    assert len(fused) == config.num_hidden_layers * 4
    earlier = tmp_path / "earlier" / "model"
    earlier.mkdir(parents=True)
    save_file(fused, str(earlier / "adapter_model.safetensors"))
    for name in ("adapter_config.json", "automodel_peft_config.json"):
        (earlier / name).write_text((saved / name).read_text())
    with torch.no_grad():
        torch.testing.assert_close(resume_lora_run(config, base, earlier, ATTENTION)(ids), expected, rtol=0, atol=0)
    # The same tensors through to_hf are the save under the released names.
    tensors = load_file(str(saved / "adapter_model.safetensors"))
    converted = model.state_dict_adapter.to_hf(fused)
    assert converted.keys() == tensors.keys()
    for key, value in tensors.items():
        torch.testing.assert_close(converted[key], value, rtol=0, atol=0)


def test_image_text_model_bf16_memory_efficient_save_holds_its_lora_rows(tmp_path: Path) -> None:
    """The MedPix recipes' path: the image-text class, BF16 adapters and memory-efficient LoRA."""
    torch.manual_seed(31)
    text = with_padding(tiny_config())
    text.num_hidden_layers = 6
    text.local_layer_ids = [0, 1, 2, 3, 4]
    config = Inkling2Config(
        text_config=text, vision_config=vision_config(), architectures=["Inkling2ForConditionalGeneration"]
    )
    backend = BackendConfig(
        attn="eager",
        linear="torch",
        rms_norm="torch",
        experts="torch",
        dispatcher="torch",
        enable_hf_state_dict_adapter=True,
    )
    model = Inkling2ForConditionalGeneration(config, backend=backend)
    saved = save_lora_run(model, tmp_path / "run", ATTENTION, lora_dtype="bfloat16", use_memory_efficient_lora=True)
    tensors = load_file(str(saved / "adapter_model.safetensors"))
    assert len(tensors) == text.num_hidden_layers * len(RELEASED) * 2
    for layer in range(text.num_hidden_layers):
        attn = model.layers[str(layer)].attn
        stem = f"base_model.model.model.llm.layers.{layer}.attn."
        fused = attn.qkvr.lora_B.weight.detach()
        rows = torch.cat([tensors[f"{stem}{name}.lora_B.weight"] for name in FUSED_ORDER])
        assert tensors[f"{stem}wq_du.lora_B.weight"].dtype == torch.bfloat16
        torch.testing.assert_close(rows, fused[: rows.shape[0]], rtol=0, atol=0)
        assert fused.shape[0] - rows.shape[0] == (2 if layer in text.local_layer_ids else 4)
        for name in FUSED_ORDER:
            torch.testing.assert_close(
                tensors[f"{stem}{name}.lora_A.weight"], attn.qkvr.lora_A.weight.detach(), rtol=0, atol=0
            )
        torch.testing.assert_close(
            tensors[f"{stem}wo_ud.lora_B.weight"], attn.wo_ud.lora_B.weight.detach(), rtol=0, atol=0
        )


def test_expert_adapters_keep_their_native_layout_and_resume(tmp_path: Path) -> None:
    """With the routed experts also adapted, attention takes the released names and the experts stay grouped."""
    torch.manual_seed(41)
    config = with_padding(tiny_config())
    model = build(config)
    base = {key: value.detach().clone() for key, value in model.state_dict().items()}
    targets = [*ATTENTION, "*.mlp.experts"]
    saved = save_lora_run(model, tmp_path / "run", targets)
    ids = torch.randint(0, config.unpadded_vocab_size, (2, 11))
    with torch.no_grad():
        expected = model(ids)

    keys = set(load_file(str(saved / "adapter_model.safetensors")))
    experts = {
        f"base_model.model.layers.{layer}.mlp.experts.lora_{group}_{side}"
        for layer in range(config.num_hidden_layers)
        for group in ("gate_and_up", "down")
        for side in "AB"
    }
    assert experts <= keys
    assert {key.split(".")[-3] for key in keys - experts} == set(RELEASED)
    assert len(keys - experts) == config.num_hidden_layers * len(RELEASED) * 2

    with torch.no_grad():
        torch.testing.assert_close(resume_lora_run(config, base, saved, targets)(ids), expected, rtol=0, atol=0)


def test_malformed_saved_adapters_are_rejected() -> None:
    config = with_padding(tiny_config())
    config.num_hidden_layers = 2
    config.local_layer_ids = [0]
    adapter = build(config).state_dict_adapter
    hidden = config.hidden_size
    shared = torch.randn(4, hidden)
    state: dict[str, torch.Tensor] = {}
    for name, size in zip(FUSED_ORDER, adapter.qkvr_split_sizes(0), strict=True):
        stem = f"base_model.model.model.llm.layers.0.attn.{name}"
        state[f"{stem}.lora_A.weight"] = shared.clone()
        state[f"{stem}.lora_B.weight"] = torch.randn(size, 4)
    native = adapter.from_hf(state)
    assert {key: list(value.shape) for key, value in native.items()} == {
        "base_model.model.layers.0.attn.qkvr.lora_A.weight": [4, hidden],
        "base_model.model.layers.0.attn.qkvr.lora_B.weight": [72, 4],
    }
    torch.testing.assert_close(native["base_model.model.layers.0.attn.qkvr.lora_A.weight"], shared, rtol=0, atol=0)
    fused_b = native["base_model.model.layers.0.attn.qkvr.lora_B.weight"]
    rows = torch.cat([state[f"base_model.model.model.llm.layers.0.attn.{name}.lora_B.weight"] for name in FUSED_ORDER])
    torch.testing.assert_close(fused_b[:70], rows, rtol=0, atol=0)
    assert not fused_b[70:].any()

    def broken(change: dict[str, torch.Tensor | None]) -> dict[str, torch.Tensor]:
        """Return ``state`` with each key of ``change`` replaced by its tensor, or removed where it is ``None``.

        Args:
            change: Adapter key -> replacement Tensor of any shape (the malformed input under test), or ``None``.

        Returns:
            The edited adapter state, keyed like ``state``.
        """
        edited = {**state, **change}
        return {key: value for key, value in edited.items() if value is not None}

    stem = "base_model.model.model.llm.layers"
    cases = [
        # The fused adapter has one lora_A, so its six projections cannot carry different ones.
        ({f"{stem}.0.attn.wk_dv.lora_A.weight": torch.randn(4, hidden)}, "must share lora_A"),
        ({f"{stem}.0.attn.wk_dv.lora_B.weight": None}, r"Incomplete fused attention adapter: .*qkvr\.lora_B"),
        ({f"{stem}.2.attn.wo_ud.lora_A.weight": torch.randn(4, 1)}, "layer is out of range"),
        ({f"{stem}.0.attn.wq_du.lora_magnitude": torch.randn(4)}, "Unknown Inkling2 adapter tensor"),
        ({"base_model.model.layers.0.attn.wq_du.lora_A.weight": torch.randn(4, 1)}, "Unknown Inkling2 adapter tensor"),
    ]
    for change, message in cases:
        with pytest.raises(ValueError, match=message):
            adapter.from_hf(broken(change))
