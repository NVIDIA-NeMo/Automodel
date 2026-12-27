# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent useful-FLOPs oracle for Ergo's training counter."""

import pytest

from nemo_automodel._transformers.mfu import AutoMFU
from nemo_automodel.components.models.ergo.config import ErgoConfig
from nemo_automodel.components.models.ergo.flops import model_flops
from nemo_automodel.components.utils.flops_utils import get_flops_formula_for_hf_config

# Every width differs, so a formula that reads the wrong one cannot match.
HIDDEN = 24
HEADS = 6
KV_HEADS = 2
HEAD_DIM = 4
EXPERTS = 7
TOP_K = 3
MOE_INTERMEDIATE = 5
SHARED_INTERMEDIATE = 11
DENSE_INTERMEDIATE = 13
VOCAB = 19
LAYERS = 6
DENSE_LAYERS = 2
WINDOW = 4
GLOBAL_EVERY = 3
# Zero-based layers 2 and 5 are the third of their groups of three and attend every causal key.
GLOBAL_LAYERS = (2, 5)

# The released model at 4096 tokens: 64 layers 8192 wide with 64 query and 8 key/value heads of 128, one dense
# block of 32768, then 63 blocks with 256 experts of 4096 (eight active per token) and a shared expert of 8192.
RELEASED_ATTENTION_WEIGHTS = 8192 * (64 + 2 * 8) * 128 + 64 * 128 * 8192
RELEASED_WEIGHTS = (
    64 * RELEASED_ATTENTION_WEIGHTS
    + 2 * 8192 * 32768
    + 63 * (8192 * 256 + 8 * 2 * 8192 * 4096 + 2 * 8192 * 8192)
    + 8192 * 262144
)
# 16 layers attend every causal key; 48 attend at most 512 keys, the query included.
RELEASED_PAIRS = 16 * sum(range(1, 4097)) + 48 * sum(min(position, 512) for position in range(1, 4097))
RELEASED_STEP_FLOPS = 6 * (4096 * RELEASED_WEIGHTS + RELEASED_PAIRS * 64 * (128 + 128))


def _config() -> ErgoConfig:
    return ErgoConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        global_attention_every_n_layers=GLOBAL_EVERY,
        local_attention_window=WINDOW,
        num_experts=EXPERTS,
        num_experts_per_tok=TOP_K,
        num_dense_blocks=DENSE_LAYERS,
        first_dense_intermediate_size=DENSE_INTERMEDIATE,
        moe_intermediate_size=MOE_INTERMEDIATE,
        shared_intermediate_size=SHARED_INTERMEDIATE,
    )


def _oracle(gbs: int, seq_len: int) -> int:
    """Count the multiply-accumulates of one step token by token and layer by layer."""
    macs = 0
    for position in range(1, seq_len + 1):
        for layer in range(LAYERS):
            macs += HIDDEN * HEADS * HEAD_DIM  # query projection
            macs += 2 * HIDDEN * KV_HEADS * HEAD_DIM  # key and value projections
            macs += HEADS * HEAD_DIM * HIDDEN  # output projection
            keys = position if layer in GLOBAL_LAYERS else min(position, WINDOW)
            macs += keys * HEADS * HEAD_DIM * 2  # scores and weighted values
            if layer < DENSE_LAYERS:
                macs += 2 * HIDDEN * DENSE_INTERMEDIATE
            else:
                macs += HIDDEN * EXPERTS  # router
                macs += TOP_K * 2 * HIDDEN * MOE_INTERMEDIATE
                macs += 2 * HIDDEN * SHARED_INTERMEDIATE
        macs += HIDDEN * VOCAB  # LM head
    return 6 * gbs * macs


@pytest.mark.parametrize(("gbs", "seq_len"), [(1, 1), (3, WINDOW), (2, WINDOW + 1), (5, 23)])
def test_model_flops_matches_an_independent_count(gbs: int, seq_len: int) -> None:
    assert model_flops(_config(), gbs=gbs, seq_len=seq_len) == _oracle(gbs, seq_len)


def test_released_configuration_at_4096_tokens() -> None:
    flops = model_flops(ErgoConfig(), gbs=1, seq_len=4096)

    assert flops == RELEASED_STEP_FLOPS
    assert flops / 4096 == pytest.approx(334.04e9, rel=1e-4)


def test_formula_is_registered_on_the_config_class() -> None:
    config = _config()

    assert get_flops_formula_for_hf_config(config) is model_flops
    assert AutoMFU.from_config(config).get_flops((2, 9)) == _oracle(2, 9)


@pytest.mark.parametrize(("gbs", "seq_len"), [(0, 8), (1, 0), (1, -3)])
def test_rejects_non_positive_sizes(gbs: int, seq_len: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        model_flops(_config(), gbs=gbs, seq_len=seq_len)
