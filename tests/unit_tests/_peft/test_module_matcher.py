# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

from nemo_automodel.shared.import_utils import safe_import

HAS_TE, transformer_engine = safe_import("transformer_engine")
import pytest
import torch
import torch.nn as nn

from nemo_automodel.components._peft.module_matcher import (
    ModuleMatcher,
    _is_linear_module,
    parse_skip_layers,
    wildcard_match,
)


@pytest.mark.parametrize(
    ("module", "expected"),
    [
        (nn.Linear(10, 10), True),
        (nn.Conv1d(10, 10, 1), False),
        (nn.Conv2d(10, 10, 1), False),
        (nn.Conv3d(10, 10, 1), False),
        (nn.ConvTranspose1d(10, 10, 1), False),
        (nn.ConvTranspose2d(10, 10, 1), False),
        (nn.ConvTranspose3d(10, 10, 1), False),
    ],
)
def test_is_linear_module(module, expected):
    assert _is_linear_module(module) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not HAS_TE, reason="transformer_engine is not installed")
def test_is_linear_module_transformer_engine():
    assert _is_linear_module(transformer_engine.pytorch.Linear(10, 10))


# ------------------------------------------------------------------ #
# wildcard_match tests                                                #
# ------------------------------------------------------------------ #


class TestWildcardMatch:
    def test_basic_wildcard(self):
        assert wildcard_match("*.layers.0.*.linear_qkv", "decoder.layers.0.self_attention.linear_qkv") is True

    def test_basic_wildcard_no_match(self):
        assert wildcard_match("*.layers.0.*.linear_qkv", "decoder.layers.1.self_attention.linear_qkv") is False

    def test_exact_match_no_wildcards(self):
        assert (
            wildcard_match("decoder.layers.0.self_attention.linear_qkv", "decoder.layers.0.self_attention.linear_qkv")
            is True
        )

    def test_none_key_returns_false(self):
        result = wildcard_match("*.layers.0.*", None)
        assert result is False

    def test_multi_level_wildcard(self):
        assert wildcard_match("*.*.*", "a.b.c") is True
        assert wildcard_match("*.b.*", "a.b") is True

    def test_segment_wildcard_does_not_extend_layer_index(self):
        # ".*" after a name segment matches that segment's children, not longer
        # segments that share its prefix: layer 1 must not also select layers 10-19.
        assert wildcard_match("*.layers.1.*.linear_qkv", "decoder.layers.1.self_attention.linear_qkv") is True
        assert wildcard_match("*.layers.1.*.linear_qkv", "decoder.layers.10.self_attention.linear_qkv") is False
        assert wildcard_match("*.layers.1.*", "model.layers.12.mlp.down_proj") is False
        assert wildcard_match("*.layers.1.*", "model.layers.1.mlp.down_proj") is True

    @pytest.mark.parametrize("pattern", ["*layers.1.*", ".*layers.1.*", "model.layers.1.*"])
    def test_layer_index_wildcard_spellings_select_only_that_layer(self, pattern):
        assert wildcard_match(pattern, "model.layers.1.mlp.down_proj") is True
        assert wildcard_match(pattern, "model.layers.12.mlp.down_proj") is False

    def test_fully_qualified_pattern_matches_through_a_layer_wildcard(self):
        assert wildcard_match("model.layers.*.self_attn.q_proj", "model.layers.7.self_attn.q_proj") is True
        assert wildcard_match("model.layers.*.self_attn.q_proj", "model.layers.7.self_attn.k_proj") is False
        # A pattern that starts with a full segment path matches its children, not a longer sibling name.
        assert wildcard_match("model.layers.*", "model.layers.3.mlp.up_proj") is True
        assert wildcard_match("model.layers.*", "model.layers_norm") is False

    def test_fragment_wildcard_still_matches_any_text(self):
        # The regex-style fragment documented for apply_lora_to_linear_modules must keep matching fc1/fc2.
        assert wildcard_match(".*fc.*", "model.decoder.layers.0.fc1") is True
        assert wildcard_match(".*fc.*", "vision_model.encoder.layers.3.mlp.fc2") is True
        assert wildcard_match("*mlp.*", "model.layers.0.mlp_gate.proj") is True
        assert wildcard_match("*mlp.fc.*", "model.layers.0.mlp.fc1") is True


# ------------------------------------------------------------------ #
# ModuleMatcher validation tests                                      #
# ------------------------------------------------------------------ #


class TestModuleMatcherValidation:
    def test_matches_gate_bias(self):
        m = ModuleMatcher(exclude_modules=["*_proj"])
        assert m.match(nn.Linear(10, 10), name="base_model.model.model.layers.1.mixer.gate.e_score_correction_bias")

    def test_does_not_match_gate_bias(self):
        m = ModuleMatcher(exclude_modules=["*_proj", "*.gate.e_score_correction_bias"])
        assert not m.match(nn.Linear(10, 10), name="base_model.model.model.layers.1.mixer.gate.e_score_correction_bias")
        assert m.match(nn.Linear(10, 10), name="model.lm_head")

    def test_default_target_modules_to_star_proj(self):
        m = ModuleMatcher()
        assert m.target_modules == ["*_proj"]

    def test_rejects_target_and_exclude_together(self):
        with pytest.raises(ValueError, match="mutually exclusive"):
            ModuleMatcher(target_modules=["linear_qkv"], exclude_modules=["linear_proj"])

    def test_rejects_match_all_linear_with_target_modules(self):
        with pytest.raises(ValueError):
            ModuleMatcher(match_all_linear=True, target_modules=["linear_qkv"])

    def test_rejects_match_all_linear_with_exclude_modules(self):
        with pytest.raises(ValueError):
            ModuleMatcher(match_all_linear=True, exclude_modules=["linear_qkv"])

    def test_accepts_match_all_linear_alone(self):
        m = ModuleMatcher(match_all_linear=True)
        assert m.match_all_linear is True

    def test_accepts_target_modules_alone(self):
        m = ModuleMatcher(target_modules=["linear_qkv"])
        assert m.target_modules == ["linear_qkv"]

    def test_accepts_exclude_modules_alone(self):
        m = ModuleMatcher(exclude_modules=["linear_proj"])
        assert m.exclude_modules == ["linear_proj"]

    def test_string_target_modules_coerced_to_list(self):
        m = ModuleMatcher(target_modules="linear_qkv")
        assert m.target_modules == ["linear_qkv"]

    def test_string_exclude_modules_coerced_to_list(self):
        m = ModuleMatcher(exclude_modules="linear_proj")
        assert m.exclude_modules == ["linear_proj"]

    def test_none_target_modules_coerced_to_list(self):
        m = ModuleMatcher(target_modules=None, exclude_modules=["linear_proj"])
        assert m.target_modules == []

    def test_none_exclude_modules_coerced_to_list(self):
        m = ModuleMatcher(target_modules=["linear_qkv"], exclude_modules=None)
        assert m.exclude_modules == []


# ------------------------------------------------------------------ #
# ModuleMatcher.match tests                                           #
# ------------------------------------------------------------------ #


class TestModuleMatcherMatch:
    def test_match_all_linear_matches_linear(self):
        matcher = ModuleMatcher(match_all_linear=True)
        assert matcher.match(nn.Linear(10, 10), name="linear_qkv") is True

    def test_match_all_linear_skips_non_linear(self):
        matcher = ModuleMatcher(match_all_linear=True)
        assert not matcher.match(nn.Conv2d(3, 3, 1), name="conv")

    def test_target_modules_exact_name_match(self):
        matcher = ModuleMatcher(target_modules=["linear_qkv"])
        assert matcher.match(nn.Linear(10, 10), name="linear_qkv") is True

    def test_target_modules_no_match(self):
        matcher = ModuleMatcher(target_modules=["linear_qkv"])
        assert matcher.match(nn.Linear(10, 10), name="linear_proj") is False

    def test_target_modules_wildcard_match(self):
        matcher = ModuleMatcher(target_modules=["*.layers.0.*.linear_qkv"])
        assert (
            matcher.match(
                nn.Linear(10, 10),
                name="linear_qkv",
                prefix="decoder.layers.0.self_attention",
            )
            is True
        )

    def test_target_modules_wildcard_no_match(self):
        matcher = ModuleMatcher(target_modules=["*.layers.0.*.linear_qkv"])
        assert (
            matcher.match(
                nn.Linear(10, 10),
                name="linear_qkv",
                prefix="decoder.layers.1.self_attention",
            )
            is False
        )

    def test_exclude_modules_excludes_by_name(self):
        matcher = ModuleMatcher(exclude_modules=["linear_proj"])
        assert not matcher.match(nn.Linear(10, 10), name="linear_proj")

    def test_exclude_modules_allows_non_excluded_linear(self):
        matcher = ModuleMatcher(exclude_modules=["linear_proj"])
        assert matcher.match(nn.Linear(10, 10), name="linear_qkv") is True

    def test_exclude_modules_skips_non_linear(self):
        matcher = ModuleMatcher(exclude_modules=["conv"])
        assert not matcher.match(nn.Conv2d(3, 3, 1), name="linear_qkv")

    def test_exclude_modules_wildcard(self):
        matcher = ModuleMatcher(exclude_modules=["*.layers.0.*.linear_proj"])
        assert not matcher.match(
            nn.Linear(10, 10),
            name="linear_proj",
            prefix="decoder.layers.0.self_attention",
        )

    def test_target_modules_layer_wildcards_select_only_those_layers(self):
        # Documented usage: LoRA on linear_qkv of the first two layers only.
        matcher = ModuleMatcher(target_modules=["*.layers.0.*.linear_qkv", "*.layers.1.*.linear_qkv"])
        matched = [
            i
            for i in range(24)
            if matcher.match(nn.Linear(10, 10), name=f"decoder.layers.{i}.self_attention.linear_qkv")
        ]
        assert matched == [0, 1]

    def test_exclude_modules_layer_wildcard_excludes_only_that_layer(self):
        matcher = ModuleMatcher(exclude_modules=["*.layers.1.*"])
        excluded = [i for i in range(24) if not matcher.match(nn.Linear(10, 10), name=f"model.layers.{i}.mlp.up_proj")]
        assert excluded == [1]

    def test_exclude_modules_leading_wildcard_matches_top_level_module(self):
        # Documented usage: exclude_modules=["*.lm_head"] also excludes a root-level lm_head.
        matcher = ModuleMatcher(exclude_modules=["*.lm_head"])
        assert not matcher.match(nn.Linear(10, 10), name="lm_head")
        assert not matcher.match(nn.Linear(10, 10), name="model.lm_head")
        assert matcher.match(nn.Linear(10, 10), name="model.layers.0.q_proj")

    def test_target_modules_plain_name_matches_nested_module(self):
        # Documented usage (and the HF PEFT convention): plain leaf names such as "q_proj".
        matcher = ModuleMatcher(target_modules=["q_proj", "v_proj"])
        assert matcher.match(nn.Linear(10, 10), name="model.layers.0.self_attn.q_proj") is True
        assert matcher.match(nn.Linear(10, 10), name="model.layers.3.self_attn.v_proj") is True
        assert matcher.match(nn.Linear(10, 10), name="model.layers.0.self_attn.k_proj") is False

    def test_target_modules_plain_suffix_matches_whole_segments_only(self):
        matcher = ModuleMatcher(target_modules=["proj", "layers.1.mlp.up_proj"])
        assert matcher.match(nn.Linear(10, 10), name="model.layers.0.self_attn.q_proj") is False
        assert matcher.match(nn.Linear(10, 10), name="model.layers.1.mlp.up_proj") is True
        assert matcher.match(nn.Linear(10, 10), name="model.layers.11.mlp.up_proj") is False

    def test_exclude_modules_plain_name_excludes_nested_module(self):
        matcher = ModuleMatcher(exclude_modules=["lm_head"])
        assert not matcher.match(nn.Linear(10, 10), name="lm_head")
        assert not matcher.match(nn.Linear(10, 10), name="model.language_model.lm_head")
        assert matcher.match(nn.Linear(10, 10), name="model.layers.0.self_attn.q_proj") is True


def test_apply_lora_with_plain_target_module_names():
    from transformers import LlamaConfig, LlamaForCausalLM

    from nemo_automodel.components._peft.lora import LinearLoRA, PeftConfig, apply_lora_to_linear_modules

    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(cfg)
    n = apply_lora_to_linear_modules(
        model, PeftConfig(target_modules=["q_proj", "v_proj"], dim=4, alpha=8, use_triton=False)
    )
    patched = sorted(name for name, m in model.named_modules() if isinstance(m, LinearLoRA))
    assert n == 4
    assert patched == [f"model.layers.{i}.self_attn.{p}" for i in range(2) for p in ("q_proj", "v_proj")]


class TestSkipLayers:
    def test_out_of_bounds_fails_before_freezing(self):
        from types import SimpleNamespace

        from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules

        model = nn.Sequential(nn.Linear(4, 4))
        model.config = SimpleNamespace(num_hidden_layers=2)
        with pytest.raises(ValueError, match="skip_layers.*outside"):
            apply_lora_to_linear_modules(model, PeftConfig(skip_layers="1-2"))
        assert all(param.requires_grad for param in model.parameters())

    def test_parse_skip_layers_list_and_ranges(self):
        assert parse_skip_layers(None) == frozenset()
        assert parse_skip_layers("") == frozenset()
        assert parse_skip_layers([1, 3, 5]) == frozenset({1, 3, 5})
        assert parse_skip_layers("1, 3, 10-12") == frozenset({1, 3, 10, 11, 12})

    @pytest.mark.parametrize(
        ("spec", "exc_type"),
        [
            ("5-2", ValueError),
            ("1,,3", ValueError),
            ("-1", ValueError),
            ("abc", ValueError),
            ("1-2-3", ValueError),
            ([-1], ValueError),
            ([True], TypeError),
            (123, TypeError),
        ],
    )
    def test_parse_skip_layers_rejects_invalid_specs(self, spec, exc_type):
        with pytest.raises(exc_type):
            parse_skip_layers(spec)

    def test_skip_layers_composes_with_target_modules_without_prefix_collision(self):
        matcher = ModuleMatcher(target_modules=["*_proj"], skip_layers="1,3-4")
        matched = [i for i in range(15) if matcher.match(nn.Linear(10, 10), name=f"model.layers.{i}.self_attn.q_proj")]
        assert matched == [0, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        assert not matcher.match(nn.Linear(10, 10), name="model.layers.1.mlp.down_proj")
        assert matcher.match(nn.Linear(10, 10), name="model.layers.11.mlp.down_proj")
        assert not matcher.match(nn.Linear(10, 10), name="transformer.h.3.attn.q_proj")

    def test_skip_layers_composes_with_match_all_linear_and_exclude_modules(self):
        m_all = ModuleMatcher(match_all_linear=True, skip_layers=[0, 2])
        assert not m_all.match(nn.Linear(10, 10), name="model.layers.0.q_proj")
        assert m_all.match(nn.Linear(10, 10), name="model.layers.1.q_proj")
        assert not m_all.match(nn.Linear(10, 10), name="model.layers.2.q_proj")

        m_excl = ModuleMatcher(exclude_modules=["*.lm_head"], skip_layers=[1])
        assert not m_excl.match(nn.Linear(10, 10), name="lm_head")
        assert not m_excl.match(nn.Linear(10, 10), name="model.layers.1.q_proj")
        assert m_excl.match(nn.Linear(10, 10), name="model.layers.0.q_proj")
