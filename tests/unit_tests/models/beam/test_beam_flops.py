# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check Beam's useful training work independently of the kernel or sharding."""

import pytest

from nemo_automodel._transformers.mfu import AutoMFU
from nemo_automodel.components.models.beam.config import BeamConfig
from nemo_automodel.components.models.beam.flops import model_flops

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("length", [1, 4, 5, 9])
@pytest.mark.parametrize("window", [4, None])
def test_beam_flops(length: int, window: int | None) -> None:
    config = BeamConfig(
        num_hidden_layers=3,
        layer_types=["full_attention", "sliding_attention", "sliding_attention"],
        mlp_layer_types=["sparse", "dense", "sparse"],
        sliding_window=window,
        hidden_size=20,
        head_dim=4,
        num_attention_heads=6,
        num_key_value_heads=2,
        intermediate_size=17,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=7,
        vocab_size=41,
        max_position_embeddings=length,
    )
    macs = 0
    for pos in range(length):
        for layer in range(3):
            macs += 20 * (24 + 8 + 8) + 24 * 20 + 20 * 24  # QKV, output and gate
            for key in range(pos + 1):
                if layer == 0 or window is None or pos - key < window:
                    macs += 6 * (4 + 4)  # score and weighted value per query head
            macs += 3 * 20 * 17 if layer == 1 else 20 * 8 + 2 * 3 * 20 * 7
        macs += 20 * 41
    assert model_flops(config) == 6 * macs
    assert AutoMFU.from_config(config).get_flops((2, length)) == 12 * macs


def test_released_beam_flops() -> None:
    # At 4096, 9 full layers and 43 sliding layers, including the irregular final full layer.
    assert model_flops(BeamConfig(), seq_len=4096) == 568_509_811_654_656


@pytest.mark.parametrize(("batch", "length"), [(0, 1), (1, 0), (1, -1)])
def test_invalid_shape(batch: int, length: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        model_flops(BeamConfig(), gbs=batch, seq_len=length)


@pytest.mark.parametrize("lengths", [(4608, 512, 1024, 2048), (4096, 512, 1792, 768), (8192, 1024, 3584, 1536)])
def test_document_flops_exclude_cross_document_pairs(lengths: tuple[int, ...]) -> None:
    """Count attention pairs independently for each document in a packed Beam row."""
    config = BeamConfig()
    pairs = sum(9 * q + 43 * min(q, 512) for n in lengths for q in range(1, n + 1))
    linear = 52 * 5120 * 128 * (3 * 48 + 2 * 8) + 3 * 5120 * (3 * 20480 + 49 * 8 * 2560) + 5120 * 151936
    router = 49 * 5120 * 256
    expected = 6 * (sum(lengths) * (linear + router) + 2 * 48 * 128 * pairs)
    packed = sum(model_flops(config, seq_len=n) for n in lengths)
    assert packed == expected
    assert packed < model_flops(config, seq_len=sum(lengths))
