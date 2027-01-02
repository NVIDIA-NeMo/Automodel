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

import pytest
from transformers import (
    Cohere2Config,
    CohereConfig,
    Gemma2Config,
    Gemma3TextConfig,
    GemmaConfig,
    GraniteConfig,
    LlamaConfig,
    Mistral3Config,
    MistralConfig,
    Olmo2Config,
    Phi3Config,
    PretrainedConfig,
    Qwen3VLConfig,
    SeedOssConfig,
)

from nemo_automodel.components.models.mistral3.model import Ministral3Config
from nemo_automodel.components.models.mistral4.configuration import Mistral4Config
from nemo_automodel.components.utils.flops_utils import (
    get_flops_formula_for_hf_config,
    llama2_flops,
    mla_moe_flops,
    qwen3_flops,
    transformer_flops,
)

# Ministral-3-3B-Instruct-2512 text backbone: dense GQA + SwiGLU, head_dim * heads != hidden_size.
_MINISTRAL3_3B_TEXT = dict(
    hidden_size=3072,
    intermediate_size=9216,
    num_hidden_layers=26,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    vocab_size=131072,
)


def test_unknown_composite_requires_explicit_text_config() -> None:
    text = LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
    )
    composite = PretrainedConfig(text_config=text)
    assert get_flops_formula_for_hf_config(composite) is None
    formula = get_flops_formula_for_hf_config(composite.get_text_config())
    assert formula is not None
    expected = llama2_flops(text, gbs=2, seq_len=16)
    assert formula(text, gbs=2, seq_len=16) == expected
    assert formula(text, gbs=4, seq_len=16) == 2 * expected
    text.num_hidden_layers = 3
    assert formula(text, gbs=2, seq_len=16) == llama2_flops(text, gbs=2, seq_len=16)


def test_known_composite_keeps_its_registered_formula() -> None:
    assert get_flops_formula_for_hf_config(Qwen3VLConfig()) is qwen3_flops


def test_plain_unknown_config_keeps_transformer_fallback() -> None:
    assert get_flops_formula_for_hf_config(PretrainedConfig()) is transformer_flops


@pytest.mark.parametrize(
    "config",
    [
        # Mistral-Nemo-Base-2407
        MistralConfig(
            hidden_size=5120,
            intermediate_size=14336,
            num_hidden_layers=40,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            vocab_size=131072,
        ),
        Ministral3Config(**_MINISTRAL3_3B_TEXT),
    ],
    ids=["mistral", "ministral3"],
)
def test_dense_mistral_configs_count_swiglu_and_head_dim(config) -> None:
    formula = get_flops_formula_for_hf_config(config)
    assert formula is qwen3_flops
    # The generic fallback treats the MLP as two GEMMs and ignores head_dim.
    assert formula(config, gbs=1, seq_len=4096) > transformer_flops(config, gbs=1, seq_len=4096)


def test_mistral3_with_dense_text_backbone_uses_dense_formula() -> None:
    text = Ministral3Config(**_MINISTRAL3_3B_TEXT)
    config = Mistral3Config(text_config=text)
    formula = get_flops_formula_for_hf_config(config)
    assert formula is qwen3_flops
    assert formula(config, gbs=2, seq_len=128) == qwen3_flops(text, gbs=2, seq_len=128)


def test_mistral3_with_mla_text_backbone_keeps_mla_formula() -> None:
    config = Mistral3Config(text_config=Mistral4Config())
    formula = get_flops_formula_for_hf_config(config)
    assert formula is mla_moe_flops
    assert formula(config, gbs=1, seq_len=128) == mla_moe_flops(config.text_config, gbs=1, seq_len=128)


_GATED_DENSE = dict(
    hidden_size=2048,
    num_hidden_layers=4,
    num_attention_heads=16,
    num_key_value_heads=4,
    vocab_size=32000,
)

_GATED_DENSE_CONFIGS = [
    pytest.param(lambda **kw: GemmaConfig(**_GATED_DENSE, head_dim=256, **kw), id="gemma"),
    pytest.param(lambda **kw: Gemma2Config(**_GATED_DENSE, head_dim=256, **kw), id="gemma2"),
    pytest.param(lambda **kw: Gemma3TextConfig(**_GATED_DENSE, head_dim=256, **kw), id="gemma3_text"),
    pytest.param(lambda **kw: Phi3Config(**_GATED_DENSE, **kw), id="phi3"),
    pytest.param(lambda **kw: Olmo2Config(**_GATED_DENSE, **kw), id="olmo2"),
    pytest.param(lambda **kw: GraniteConfig(**_GATED_DENSE, **kw), id="granite"),
    pytest.param(lambda **kw: CohereConfig(**_GATED_DENSE, **kw), id="cohere"),
    pytest.param(lambda **kw: Cohere2Config(**_GATED_DENSE, **kw), id="cohere2"),
    pytest.param(lambda **kw: SeedOssConfig(**_GATED_DENSE, **kw), id="seed_oss"),
]


@pytest.mark.parametrize("make_config", _GATED_DENSE_CONFIGS)
def test_gated_dense_configs_count_three_mlp_gemms(make_config) -> None:
    gbs, seq_len, ffn = 2, 1024, 4096
    small = make_config(intermediate_size=ffn)
    large = make_config(intermediate_size=2 * ffn)
    formula = get_flops_formula_for_hf_config(small)
    # gate, up and down projections: three hidden x ffn GEMMs, 2 FLOPs per MAC, forward + 2x backward.
    per_ffn_unit = 3 * 2 * 3 * gbs * seq_len * small.num_hidden_layers * small.hidden_size
    delta = formula(large, gbs=gbs, seq_len=seq_len) - formula(small, gbs=gbs, seq_len=seq_len)
    assert delta == pytest.approx(per_ffn_unit * ffn, rel=1e-12)


@pytest.mark.parametrize("config_cls", [GemmaConfig, Gemma2Config, Gemma3TextConfig])
def test_gemma_configs_count_query_width_from_head_dim(config_cls) -> None:
    # 16 heads x 256 = 4096-wide queries on a 2048 hidden size; the generic fallback assumed 2048.
    wide = config_cls(**_GATED_DENSE, intermediate_size=8192, head_dim=256)
    narrow = config_cls(**_GATED_DENSE, intermediate_size=8192, head_dim=128)
    formula = get_flops_formula_for_hf_config(wide)
    assert formula(wide, gbs=1, seq_len=4096) > formula(narrow, gbs=1, seq_len=4096)


@pytest.mark.parametrize(
    ("config_cls", "sliding_layers"),
    [
        pytest.param(Gemma2Config, 6, id="gemma2"),
        pytest.param(Gemma3TextConfig, 10, id="gemma3_text"),
        pytest.param(Cohere2Config, 9, id="cohere2"),
        pytest.param(Phi3Config, 12, id="phi3"),
    ],
)
def test_sliding_window_layers_count_only_keys_inside_the_window(config_cls, sliding_layers) -> None:
    gbs, seq_len, window = 2, 1024, 256
    shape = _GATED_DENSE | {"num_hidden_layers": 12, "intermediate_size": 4096}
    config = config_cls(**shape, sliding_window=window)
    formula = get_flops_formula_for_hf_config(config)
    masked_keys = sum(max(0, query + 1 - window) for query in range(seq_len))
    head_dim = getattr(config, "head_dim", None) or shape["hidden_size"] // shape["num_attention_heads"]
    # QK^T and attention x V, 2 FLOPs per MAC, forward + 2x backward.
    masked_flops = 2 * 2 * 3 * gbs * sliding_layers * shape["num_attention_heads"] * head_dim * masked_keys

    full = qwen3_flops(config, gbs=gbs, seq_len=seq_len)
    # The formulas take seq_len**2 / 2 for a causal triangle, without its half diagonal.
    assert full - formula(config, gbs=gbs, seq_len=seq_len) == pytest.approx(masked_flops, rel=2e-3)
    assert formula(config, gbs=gbs, seq_len=window) == qwen3_flops(config, gbs=gbs, seq_len=window)


def test_phi3_without_sliding_window_counts_full_attention() -> None:
    config = Phi3Config(**_GATED_DENSE, intermediate_size=4096, sliding_window=None)
    formula = get_flops_formula_for_hf_config(config)
    assert formula(config, gbs=1, seq_len=4096) == qwen3_flops(config, gbs=1, seq_len=4096)
