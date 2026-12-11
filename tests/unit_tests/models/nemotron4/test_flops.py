# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The FLOPs formula against a count over the weights of a built model."""

from nemo_automodel.components.models.nemotron4.flops import model_flops
from nemo_automodel.components.utils.flops_utils import get_flops_formula_for_hf_config
from tests.unit_tests.models.nemotron4.test_nemotron4_model import make_model

SEQUENCE = 7
ROWS = 3


def test_flops_equal_a_count_over_the_built_weights() -> None:
    """Every matrix of the built model is counted once per token, the routed experts by their top-k share."""
    model = make_model()
    text = model.config.text_config
    products = 0
    for name, weight in model.named_parameters():
        if weight.dim() < 2 or name.endswith("embed_tokens.weight"):
            continue
        if ".moe.experts." in name:
            # [experts, in, out]: a token passes through top-k of them.
            products += weight[0].numel() * text.num_experts_per_tok
        else:
            # Linear weights, and the depthwise convolution [channels, 1, kernel].
            products += weight.numel()
    attention_layers = text.layer_types.count("shortcut_moe_attn")
    gdp_layers = len(text.layer_types) - attention_layers - text.layer_types.count("mlp")
    # The recurrence: per head a [key_head_dim, head_dim] state, read and written by each update, read by the query.
    products += gdp_layers * sum(
        text.gdp_key_head_dim * text.gdp_head_dim
        for _head in range(text.gdp_num_heads)
        for _access in range(2 * text.gdp_num_householder + 1)
    )
    pairs = sum(1 for query in range(SEQUENCE) for key in range(SEQUENCE) if key <= query)
    pair_products = attention_layers * pairs * text.num_attention_heads * (text.head_dim + text.head_dim)
    expected = 6 * ROWS * (SEQUENCE * products + pair_products)

    assert model_flops(text, gbs=ROWS, seq_len=SEQUENCE) == expected
    assert get_flops_formula_for_hf_config(model.config)(model.config, gbs=ROWS, seq_len=SEQUENCE) == expected


def test_sparse_attention_counts_the_kept_pairs_and_a_forward_only_indexer() -> None:
    """Three keys per query: the pairs beyond them are not attended, and the frozen indexer runs forward only."""
    dense = make_model().config.text_config
    model = make_model(index_topk=3, index_head_dim=6)
    text = model.config.text_config
    causal = sum(query + 1 for query in range(SEQUENCE))
    kept = sum(min(query + 1, 3) for query in range(SEQUENCE))
    pair_products = text.num_attention_heads * (text.head_dim + text.head_dim)
    indexer_weights = sum(weight.numel() for name, weight in model.named_parameters() if ".indexer." in name)
    # One attention block; every indexer score is one product per channel of the projections.
    indexer_products = SEQUENCE * indexer_weights + causal * text.index_head_dim
    expected = (
        model_flops(dense, gbs=ROWS, seq_len=SEQUENCE)
        - 6 * ROWS * (causal - kept) * pair_products
        + 2 * ROWS * indexer_products
    )
    assert model_flops(text, gbs=ROWS, seq_len=SEQUENCE) == expected
    # A row no longer than the key count is dense attention and skips the indexer.
    assert model_flops(text, gbs=ROWS, seq_len=3) == model_flops(dense, gbs=ROWS, seq_len=3)
