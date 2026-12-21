# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The FLOPs formula against a count over the weights of a built model."""

from nemo_automodel.components.models.nemotron_shortcut.flops import model_flops
from nemo_automodel.components.models.nemotron_shortcut.model import Nemotron4ForConditionalGeneration
from nemo_automodel.components.utils.flops_utils import get_flops_formula_for_hf_config
from tests.unit_tests.models.nemotron_shortcut.test_nemotron4_model import make_model

SEQUENCE = 7
ROWS = 3


def _count(model: Nemotron4ForConditionalGeneration, sequence: int) -> int:
    """Count the multiply-accumulates of ``ROWS`` rows of ``sequence`` tokens over the weights of ``model``."""
    text = model.config.text_config
    products, indexer_weights = 0, 0
    for name, weight in model.named_parameters():
        if weight.dim() < 2 or name.endswith("embed_tokens.weight"):
            continue
        if ".indexer." in name:
            indexer_weights += weight.numel()
        elif ".moe.experts." in name:
            # [experts, in, out]: a token passes through top-k of them.
            products += weight[0].numel() * text.num_experts_per_tok
        else:
            # Linear weights, and the depthwise convolution [channels, 1, kernel].
            products += weight.numel()
    attention_layers = text.layer_types.count("shortcut_moe_attn") + text.layer_types.count("full_attention")
    gdp_layers = len(text.layer_types) - attention_layers - text.layer_types.count("mlp")
    # The recurrence: per head a [key_head_dim, head_dim] state, read and written by each update, read by the query.
    products += gdp_layers * sum(
        text.gdp_key_head_dim * text.gdp_head_dim
        for _head in range(text.gdp_num_heads)
        for _access in range(2 * text.gdp_num_householder + 1)
    )
    causal = sum(1 for query in range(sequence) for key in range(sequence) if key <= query)
    # A query attends the keys the indexer keeps; a row no longer than the key count keeps all and skips the indexer.
    kept = sum(min(query + 1, text.index_topk) for query in range(sequence))
    pair_products = attention_layers * kept * text.num_attention_heads * (text.head_dim + text.head_dim)
    # The frozen indexer runs forward only: its projections per token and one product per channel per causal pair.
    indexer_products = sequence * indexer_weights + attention_layers * causal * text.index_head_dim
    flops = 6 * ROWS * (sequence * products + pair_products)
    return flops + 2 * ROWS * indexer_products if sequence > text.index_topk else flops


def test_flops_equal_a_count_over_the_built_weights() -> None:
    """Every matrix is counted once per token, the routed experts by their top-k share, attention by kept pairs."""
    model = make_model(index_topk=3)
    text = model.config.text_config
    assert SEQUENCE > text.index_topk
    expected = _count(model, SEQUENCE)
    assert model_flops(text, gbs=ROWS, seq_len=SEQUENCE) == expected
    assert get_flops_formula_for_hf_config(model.config)(model.config, gbs=ROWS, seq_len=SEQUENCE) == expected
    assert model_flops(text, gbs=ROWS, seq_len=3) == _count(model, 3)
    dense = make_model(index_topk=None)
    assert model_flops(dense.config.text_config, gbs=ROWS, seq_len=3) == _count(model, 3)
