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
import torch
from safetensors.torch import load_file

from nemo_automodel.components._peft.lora import apply_lora_to_linear_modules
from nemo_automodel.components.checkpoint.config import CheckpointingConfig
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.inkling2.config import Inkling2Config, Inkling2TextConfig
from nemo_automodel.components.models.inkling2.lora_export import (
    AdapterConfig,
    convert_attention_adapter,
    export_adapter,
    main,
)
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


def write_released_config(folder: Path, config: Inkling2TextConfig) -> Path:
    """Write a released-style multimodal config.json whose text_config is ``config``."""
    looped = config.loop_config is not None
    raw = {
        "architectures": ["Inkling2LoopForConditionalGeneration" if looped else "Inkling2ForConditionalGeneration"],
        "model_type": "inkling2_loop" if looped else "inkling2",
        "text_config": config.to_dict(),
    }
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(raw))
    return folder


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


@pytest.mark.parametrize("looped", [False, True], ids=["small", "loop"])
def test_exported_adapter_merged_into_released_weights_matches_the_lora_model(tmp_path: Path, looped: bool) -> None:
    """Native LoRA save -> export -> scale * B @ A added to each released projection -> same logits."""
    torch.manual_seed(29)
    config = with_padding(looped_config() if looped else tiny_config())
    model = looped_model(config) if looped else Inkling2ForCausalLM(config)
    full = next(i for i in range(config.num_hidden_layers) if i not in config.local_layer_ids)
    assert [model.layers[str(i)].attn.qkvr.out_features for i in (0, full)] == [72, 112]
    adapter = model.state_dict_adapter
    released = {key: value.detach().clone() for key, value in adapter.to_hf(model.state_dict()).items()}
    adapters = save_lora_run(model, tmp_path / "run", ATTENTION)
    ids = torch.randint(0, config.unpadded_vocab_size, (2, 11))
    with torch.no_grad():
        expected = model(ids)

    out = tmp_path / "exported"
    assert (
        main(
            [
                "--released",
                str(write_released_config(tmp_path / "base", config)),
                "--adapters",
                str(adapters),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert sorted(p.name for p in out.iterdir()) == ["adapter_config.json", "adapter_model.safetensors"]
    peft = json.loads((out / "adapter_config.json").read_text())
    assert (peft["r"], peft["lora_alpha"], peft["target_modules"]) == (4, 8, RELEASED)
    tensors = load_file(str(out / "adapter_model.safetensors"))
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
    plain = looped_model(config) if looped else Inkling2ForCausalLM(config)
    plain.load_state_dict(adapter.from_hf(merged), strict=True)
    with torch.no_grad():
        actual = plain(ids)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
    # The adapter moved the output, so the match is not that of two unadapted models.
    plain.load_state_dict(adapter.from_hf(released), strict=True)
    with torch.no_grad():
        assert not torch.allclose(plain(ids), expected, rtol=2e-4, atol=2e-5)

    with pytest.raises(FileExistsError, match="already exists"):
        export_adapter(released=tmp_path / "base", adapters=adapters, out=out)


def test_image_text_model_bf16_memory_efficient_save_exports_its_lora_rows(tmp_path: Path) -> None:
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
    adapters = save_lora_run(model, tmp_path / "run", ATTENTION, lora_dtype="bfloat16", use_memory_efficient_lora=True)
    out = tmp_path / "exported"
    export_adapter(released=write_released_config(tmp_path / "base", text), adapters=adapters, out=out)
    tensors = load_file(str(out / "adapter_model.safetensors"))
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


def test_expert_adapters_are_rejected_without_output(tmp_path: Path) -> None:
    config = tiny_config()
    adapters = save_lora_run(Inkling2ForCausalLM(config), tmp_path / "run", [*ATTENTION, "*.mlp.experts"])
    out = tmp_path / "exported"
    with pytest.raises(ValueError, match=r"mlp\.experts\.lora_.* is an expert adapter"):
        export_adapter(released=write_released_config(tmp_path / "base", config), adapters=adapters, out=out)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["base", "run"]
    # A work directory left by a killed export is reported, not reused.
    (tmp_path / ".exported.partial").mkdir()
    with pytest.raises(FileExistsError, match="interrupted export"):
        export_adapter(released=tmp_path / "base", adapters=adapters, out=out)


@pytest.mark.parametrize(
    "field, value", [("use_dora", True), ("modules_to_save", ["lm_head"]), ("target_parameters", ["x"])]
)
def test_adapter_configs_a_released_name_adapter_cannot_carry_are_rejected(
    tmp_path: Path, field: str, value: bool | list[str]
) -> None:
    config = tiny_config()
    config.num_hidden_layers = 2
    config.local_layer_ids = [0]
    adapters = save_lora_run(Inkling2ForCausalLM(config), tmp_path / "run", ATTENTION)
    peft = json.loads((adapters / "adapter_config.json").read_text())
    (adapters / "adapter_config.json").write_text(json.dumps({**peft, field: value}))
    with pytest.raises(ValueError, match=f"sets {field}"):
        export_adapter(released=write_released_config(tmp_path / "base", config), adapters=adapters, out=tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_adapter_configs_missing_or_mistyping_a_checkpointer_field_are_rejected(tmp_path: Path) -> None:
    """The checkpointer writes the required AdapterConfig fields; each one missing or mistyped is rejected."""
    config = tiny_config()
    adapters = save_lora_run(Inkling2ForCausalLM(config), tmp_path / "run", ATTENTION)
    base = write_released_config(tmp_path / "base", config)
    saved = json.loads((adapters / "adapter_config.json").read_text())
    assert saved.keys() == AdapterConfig.__required_keys__
    cases = [
        *(({k: v for k, v in saved.items() if k != key}, f"{key} must be") for key in sorted(saved)),
        ({**saved, "r": "4"}, "r must be int, got '4'"),
        ({**saved, "use_dora": "false"}, "use_dora must be bool, got 'false'"),
        ({**saved, "modules_to_save": "lm_head"}, "modules_to_save must be list, got 'lm_head'"),
        ([saved], "does not hold a JSON object"),
    ]
    for broken, message in cases:
        (adapters / "adapter_config.json").write_text(json.dumps(broken))
        with pytest.raises(ValueError, match=message):
            export_adapter(released=base, adapters=adapters, out=tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_converted_tensors_split_rows_and_reject_malformed_adapters() -> None:
    config = with_padding(tiny_config())
    config.num_hidden_layers = 2
    config.local_layer_ids = [0]
    model = Inkling2ForCausalLM(config)
    hidden = config.hidden_size
    state: dict[str, torch.Tensor] = {}
    for layer in range(2):
        attn = model.layers[str(layer)].attn
        state[f"base_model.model.layers.{layer}.attn.qkvr.lora_A.weight"] = torch.randn(4, hidden)
        state[f"base_model.model.layers.{layer}.attn.qkvr.lora_B.weight"] = torch.randn(attn.qkvr.out_features, 4)
        state[f"base_model.model.layers.{layer}.attn.wo_ud.lora_A.weight"] = torch.randn(4, attn.wo_ud.in_features)
        state[f"base_model.model.layers.{layer}.attn.wo_ud.lora_B.weight"] = torch.randn(hidden, 4)
    out = convert_attention_adapter(state, config, rank=4)
    for layer in range(2):
        attn = model.layers[str(layer)].attn
        fused_b = state[f"base_model.model.layers.{layer}.attn.qkvr.lora_B.weight"]
        start = 0
        for name, size in zip(FUSED_ORDER, attn.split_sizes, strict=True):
            prefix = f"base_model.model.model.llm.layers.{layer}.attn.{name}"
            torch.testing.assert_close(out[f"{prefix}.lora_B.weight"], fused_b[start : start + size], rtol=0, atol=0)
            torch.testing.assert_close(
                out[f"{prefix}.lora_A.weight"],
                state[f"base_model.model.layers.{layer}.attn.qkvr.lora_A.weight"],
                rtol=0,
                atol=0,
            )
            start += size
        # The padding rows of the fused projection have no released counterpart.
        assert (start, fused_b.shape[0]) == ((70, 72) if layer == 0 else (108, 112))
    pointers = [tensor.untyped_storage().data_ptr() for tensor in out.values()]
    assert len(set(pointers)) == len(pointers)
    assert not set(pointers) & {tensor.untyped_storage().data_ptr() for tensor in state.values()}

    def broken(change: dict[str, torch.Tensor | None]) -> dict[str, torch.Tensor]:
        """Return ``state`` with each key of ``change`` replaced by its tensor, or removed where it is ``None``.

        Args:
            change: Adapter key -> replacement Tensor of any shape (the malformed input under test), or ``None``.

        Returns:
            The edited adapter state, keyed like ``state``.
        """
        edited = {**state, **change}
        return {key: value for key, value in edited.items() if value is not None}

    a0 = "base_model.model.layers.0.attn.qkvr.lora_A.weight"
    b0 = "base_model.model.layers.0.attn.qkvr.lora_B.weight"
    b1 = "base_model.model.layers.1.attn.wo_ud.lora_B.weight"
    cases = [
        # lora_B without the padding rows of the fused projection.
        ({b0: torch.randn(70, 4)}, r"qkvr.lora_B has shape \[70, 4\], expected \[72, 4\]"),
        ({a0: None}, "layers.0.attn.qkvr has lora_B only"),
        ({a0: torch.randn(5, hidden)}, r"qkvr.lora_A has shape \[5, 16\], expected \[4, 16\]"),
        ({b1: torch.randn(hidden + 1, 4)}, r"wo_ud.lora_B has shape \[17, 4\], expected \[16, 4\]"),
        ({"base_model.model.layers.2.attn.wo_ud.lora_A.weight": torch.randn(4, 1)}, "layer 2 is out of range"),
        ({"base_model.model.layers.0.attn.qkvr.lora_magnitude": torch.randn(4)}, "not an Inkling2 attention"),
        ({"layers.0.attn.wo_ud.lora_A.weight": torch.randn(4, 1)}, "not an Inkling2 attention"),
    ]
    for change, message in cases:
        with pytest.raises(ValueError, match=message):
            convert_attention_adapter(broken(change), config, rank=4)
