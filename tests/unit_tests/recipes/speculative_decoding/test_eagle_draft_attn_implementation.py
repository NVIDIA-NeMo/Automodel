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

"""Recipe-level tests for ``recipe_args.draft_attn_implementation`` (#4929)."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import yaml
from transformers import DeepseekV3Config, Gemma4Config, Gemma4TextConfig, PretrainedConfig, Qwen3Config

import nemo_automodel.components.speculative.eagle.draft_llama as draft_llama_mod
import nemo_automodel.recipes.speculative_decoding.train_eagle3 as mod
from nemo_automodel._transformers.kernel_patches import _patch_legacy_flash_attn_flag
from nemo_automodel.components.models.kimi_k3.config import KimiK3TextConfig
from nemo_automodel.components.speculative.eagle.draft_llama import (
    _HAS_FA,
    LlamaEagle3DraftModel,
    validate_draft_attn_implementation,
)
from nemo_automodel.components.speculative.eagle.registry import resolve_eagle3_draft_spec

_REPO_ROOT = Path(__file__).resolve().parents[4]

_YAML_TARGET_ARCHITECTURES = (
    ("google/gemma-4", ["Gemma4ForConditionalGeneration"]),
    ("meta-llama/llama", ["LlamaForCausalLM"]),
    ("microsoft/phi-3", ["Phi3ForCausalLM"]),
    ("qwen/qwen3-30b-a3b", ["Qwen3MoeForCausalLM"]),
    ("qwen/qwen3", ["Qwen3ForCausalLM"]),
    ("openai/gpt-oss", ["GptOssForCausalLM"]),
    ("moonshotai/kimi-k3", ["KimiK3ForCausalLM"]),
    ("deepseek", ["DeepseekV3ForCausalLM"]),
)


class _DraftBuilt(Exception):
    """Short-circuits ``TrainEagle3Recipe.setup()`` right after the draft model is constructed."""

    def __init__(self, draft_model: LlamaEagle3DraftModel):
        super().__init__("draft built")
        self.draft_model = draft_model


def _qwen3_target_config(*, head_dim: int = 16) -> Qwen3Config:
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=4 * head_dim,
        intermediate_size=8 * head_dim,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        max_position_embeddings=64,
        architectures=["Qwen3ForCausalLM"],
    )
    cfg.torch_dtype = torch.float32
    return cfg


def _gemma4_target_config(*, head_dim: int = 256, global_head_dim: int = 512) -> Gemma4Config:
    text_cfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=2 * head_dim,
        intermediate_size=4 * head_dim,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=head_dim,
        global_head_dim=global_head_dim,
        sliding_window=32,
        layer_types=["sliding_attention", "full_attention"] * 2,
    )
    cfg = Gemma4Config(text_config=text_cfg, architectures=["Gemma4ForConditionalGeneration"])
    cfg.torch_dtype = torch.float32
    return cfg


def _deepseek_target_config() -> DeepseekV3Config:
    return DeepseekV3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        kv_lora_rank=16,
        q_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        architectures=["DeepseekV3ForCausalLM"],
    )


def _kimi_k3_target_config() -> KimiK3TextConfig:
    cfg = KimiK3TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=4,
        num_experts_per_token=2,
        num_shared_experts=1,
        linear_attn_config={"kda_layers": [1, 2, 3], "full_attn_layers": [4]},
    )
    cfg.architectures = ["KimiK3ForCausalLM"]
    return cfg


def _make_cfg(recipe_overrides: dict) -> MagicMock:
    cfg = MagicMock()
    cfg.get = MagicMock(side_effect=lambda key, default=None: default)
    cfg.recipe_args = SimpleNamespace(target_model_name_or_path="ignored/path", ttt_steps=4)
    cfg.recipe_args.get = lambda key, default=None: recipe_overrides.get(key, default)
    return cfg


def _fake_dist_env() -> SimpleNamespace:
    return SimpleNamespace(device=torch.device("cpu"), world_size=1, is_main=True, rank=0, local_rank=0)


def _run_setup_to_draft(
    recipe_overrides: dict,
    target_config: PretrainedConfig | None = None,
) -> tuple[LlamaEagle3DraftModel, MagicMock]:
    target_cfg = _qwen3_target_config() if target_config is None else target_config
    vocab = target_cfg.get_text_config().vocab_size
    selected = torch.arange(vocab if "eagle4" in recipe_overrides else 64, dtype=torch.long)
    mask = torch.ones(vocab, dtype=torch.bool)
    recipe = mod.TrainEagle3Recipe(_make_cfg(recipe_overrides))

    def _stop_after_draft_init(self_draft: LlamaEagle3DraftModel, _embed_source) -> None:
        raise _DraftBuilt(self_draft)

    def _fake_online_target(*_args, **_kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        recipe.target_wrapper = SimpleNamespace(aux_layer_ids=[0, 1, 2], get_input_embeddings=lambda: None)
        return selected, mask

    with (
        patch.object(mod, "initialize_distributed", return_value=_fake_dist_env()),
        patch.object(mod, "setup_logging"),
        patch.object(mod, "AutoConfig") as mock_auto_config,
        patch.object(mod, "NeMoAutoTokenizer") as mock_tok,
        patch.object(mod.TrainEagle3Recipe, "_setup_online_target", side_effect=_fake_online_target) as mock_online,
        patch.object(LlamaEagle3DraftModel, "copy_embeddings_from_target", _stop_after_draft_init),
    ):
        mock_auto_config.from_pretrained.return_value = target_cfg
        mock_tok.from_pretrained.return_value = MagicMock()
        with pytest.raises(_DraftBuilt) as excinfo:
            recipe.setup()
    return excinfo.value.draft_model, mock_online


@pytest.mark.parametrize(
    "raw_value, expected",
    [("OMIT", "eager"), (None, "eager"), ("eager", "eager"), ("flash_attention_2", "flash_attention_2")],
)
@pytest.mark.parametrize("eagle4", [None, {"sliding_window": 8}])
def test_recipe_setup_passes_draft_attn_implementation(
    raw_value: str | None,
    expected: str,
    eagle4: dict | None,
) -> None:
    if expected == "flash_attention_2" and not _HAS_FA:
        pytest.skip("flash-attn is not installed")
    overrides: dict = {} if raw_value == "OMIT" else {"draft_attn_implementation": raw_value}
    if eagle4 is not None:
        overrides["eagle4"] = eagle4
    draft, mock_online = _run_setup_to_draft(overrides)
    mock_online.assert_called_once()
    assert draft.model.layers[0].self_attn.attn_implementation == expected
    assert draft.config.to_dict()["draft_attn_implementation"] == expected


def test_recipe_setup_gemma4_uses_256_head_dim_with_flash_attention_2() -> None:
    if not _HAS_FA:
        pytest.skip("flash-attn is not installed")
    draft, mock_online = _run_setup_to_draft(
        {"draft_attn_implementation": "flash_attention_2"},
        target_config=_gemma4_target_config(head_dim=256, global_head_dim=512),
    )
    mock_online.assert_called_once()
    assert draft.model.layers[0].self_attn.attn_implementation == "flash_attention_2"
    assert draft.model.layers[0].self_attn.head_dim == 256


@pytest.mark.parametrize(
    "overrides, target_factory, error, match",
    [
        ({"draft_attn_implementation": "sdpa"}, _qwen3_target_config, ValueError, "draft_attn_implementation"),
        ({"draft_attn_implementation": ""}, _qwen3_target_config, ValueError, "draft_attn_implementation"),
        (
            {"parallel_drafting": True, "mask_token_id": 0, "draft_attn_implementation": "flash_attention_2"},
            _qwen3_target_config,
            NotImplementedError,
            "flex_attention",
        ),
        (
            {"parallel_reconsideration": {}, "draft_attn_implementation": "flash_attention_2"},
            _qwen3_target_config,
            ValueError,
            "Parallel Reconsideration",
        ),
        (
            {"draft_attn_implementation": "flash_attention_2"},
            _deepseek_target_config,
            ValueError,
            "DeepseekV3Eagle3DraftModel",
        ),
        (
            {"draft_attn_implementation": "flash_attention_2"},
            _kimi_k3_target_config,
            ValueError,
            "KimiK3Eagle3DraftModel",
        ),
        (
            {"draft_attn_implementation": "flash_attention_2"},
            lambda: _qwen3_target_config(head_dim=512),
            ValueError,
            "head_dim <= 256",
        ),
        (
            {"draft_attn_implementation": "flash_attention_2"},
            lambda: _gemma4_target_config(head_dim=512, global_head_dim=512),
            ValueError,
            "head_dim <= 256",
        ),
    ],
)
def test_recipe_setup_rejects_invalid_combinations_before_target_load(
    overrides: dict,
    target_factory,
    error: type[Exception],
    match: str,
) -> None:
    _patch_legacy_flash_attn_flag()
    recipe = mod.TrainEagle3Recipe(_make_cfg(overrides))
    with (
        patch.object(mod, "initialize_distributed", return_value=_fake_dist_env()),
        patch.object(mod, "setup_logging"),
        patch.object(mod, "AutoConfig") as mock_auto_config,
        patch.object(mod, "NeMoAutoTokenizer") as mock_tok,
        patch.object(mod.TrainEagle3Recipe, "_setup_online_target") as mock_online,
        patch.object(draft_llama_mod, "_HAS_FA", True),
    ):
        mock_auto_config.from_pretrained.return_value = target_factory()
        mock_tok.from_pretrained.return_value = MagicMock()
        with pytest.raises(error, match=match):
            recipe.setup()
        mock_online.assert_not_called()


def test_recipe_setup_rejects_missing_flash_attn_before_target_load() -> None:
    recipe = mod.TrainEagle3Recipe(_make_cfg({"draft_attn_implementation": "flash_attention_2"}))
    with (
        patch.object(mod, "initialize_distributed", return_value=_fake_dist_env()),
        patch.object(mod, "setup_logging"),
        patch.object(mod, "AutoConfig") as mock_auto_config,
        patch.object(mod, "NeMoAutoTokenizer") as mock_tok,
        patch.object(mod.TrainEagle3Recipe, "_setup_online_target") as mock_online,
        patch.object(draft_llama_mod, "_HAS_FA", False),
    ):
        mock_auto_config.from_pretrained.return_value = _qwen3_target_config()
        mock_tok.from_pretrained.return_value = MagicMock()
        with pytest.raises(ImportError, match="flash-attn"):
            recipe.setup()
        mock_online.assert_not_called()


def test_recipe_logs_draft_backend_when_cp_mesh_is_size_one(caplog: pytest.LogCaptureFixture) -> None:
    if not _HAS_FA:
        pytest.skip("flash-attn is not installed")
    target_cfg = _qwen3_target_config()
    selected = torch.arange(64, dtype=torch.long)
    mask = torch.ones(target_cfg.vocab_size, dtype=torch.bool)
    recipe = mod.TrainEagle3Recipe(_make_cfg({"draft_attn_implementation": "flash_attention_2"}))

    class _StopAfterBackendLog(Exception):
        pass

    def _fake_online_target(*_args, **_kwargs):
        recipe.cp_mesh = SimpleNamespace(size=lambda: 1)
        recipe.target_wrapper = SimpleNamespace(
            aux_layer_ids=[0, 1, 2],
            get_input_embeddings=lambda: torch.nn.Embedding(target_cfg.vocab_size, target_cfg.hidden_size),
        )
        return selected, mask

    with (
        caplog.at_level(logging.INFO, logger=mod.__name__),
        patch.object(mod, "initialize_distributed", return_value=_fake_dist_env()),
        patch.object(mod, "setup_logging"),
        patch.object(mod, "AutoConfig") as mock_auto_config,
        patch.object(mod, "NeMoAutoTokenizer") as mock_tok,
        patch.object(mod.TrainEagle3Recipe, "_setup_online_target", side_effect=_fake_online_target),
        patch.object(mod, "Eagle3TrainerModule", side_effect=_StopAfterBackendLog),
    ):
        mock_auto_config.from_pretrained.return_value = target_cfg
        mock_tok.from_pretrained.return_value = MagicMock()
        with pytest.raises(_StopAfterBackendLog):
            recipe.setup()
    assert "Draft attention backend: flash_attention_2" in caplog.text


def _resolve_yaml_target_arch(target_model: str, yaml_path: Path) -> list[str]:
    lowered = target_model.lower()
    for prefix, arch in _YAML_TARGET_ARCHITECTURES:
        if prefix in lowered:
            return arch
    raise AssertionError(
        f"Unmapped target_model_name_or_path={target_model!r} in {yaml_path}; "
        "add its architecture to _YAML_TARGET_ARCHITECTURES."
    )


def test_shipped_speculative_yamls_draft_attn_implementation() -> None:
    checked_yamls = 0
    fa2_yamls = 0
    for path in sorted((_REPO_ROOT / "examples/speculative").rglob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if raw.get("recipe") != "TrainEagle3Recipe":
            continue
        checked_yamls += 1
        recipe_args = raw.get("recipe_args") or {}
        attn = recipe_args.get("draft_attn_implementation", None)
        target = str(recipe_args.get("target_model_name_or_path", ""))
        arch = _resolve_yaml_target_arch(target, path)
        spec = resolve_eagle3_draft_spec(arch)
        has_reconsideration = recipe_args.get("parallel_reconsideration") is not None
        if recipe_args.get("parallel_drafting"):
            assert attn in (None, "eager"), f"{path} sets non-eager draft_attn_implementation={attn!r}"
            continue
        draft_cls = LlamaEagle3DraftModel if recipe_args.get("eagle4") is not None else spec.draft_cls
        with patch.object(draft_llama_mod, "_HAS_FA", True):
            resolved = validate_draft_attn_implementation(
                attn,
                draft_cls=draft_cls,
                has_parallel_reconsideration=has_reconsideration,
            )
        if resolved == "flash_attention_2":
            fa2_yamls += 1
    assert checked_yamls > 0
    assert fa2_yamls > 0
