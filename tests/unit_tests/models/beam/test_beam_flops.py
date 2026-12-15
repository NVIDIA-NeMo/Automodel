# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check Beam's useful training work independently of the kernel or sharding."""

import json
from pathlib import Path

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


@pytest.mark.parametrize(
    ("gbs", "widths"),
    [(32, [4608, 512, 1024, 2048]), (128, [4096, 512, 1792, 768]), (64, [8192, 1024, 3584, 1536])],
)
def test_packed_recipe_counts_document_pairs(tmp_path: Path, gbs: int, widths: list[int]) -> None:
    """Check GA1 and GA4 using three warmup steps and 20 one-second updates."""
    from datasets import Dataset

    from examples.llm_pretrain.beam.packed_mfu import packed_mfu

    path = tmp_path / "packs"
    length = sum(widths)
    Dataset.from_dict({"seq_lens": [widths] * (gbs * 23)}).save_to_disk(str(path))
    summary = tmp_path / "summary.json"
    stats = dict(
        world_size=64,
        global_batch_size=gbs,
        first_training_step=3,
        warmup_steps=3,
        total_steps=23,
        training_steps=20,
        training_time_seconds=20.0,
        tokens_per_second=gbs * (length - 1),
    )
    summary.write_text(json.dumps(stats))
    measured = packed_mfu(summary, path)
    pairs = sum(9 * q + 43 * min(q, 512) for n in widths for q in range(1, n + 1))
    linear = 52 * 5120 * 128 * (3 * 48 + 2 * 8) + 3 * 5120 * (3 * 20480 + 49 * 8 * 2560) + 5120 * 151936
    no_router = 6 * (length * linear + 2 * 48 * 128 * pairs)
    assert measured["mfu_without_router_percent"] == pytest.approx(100 * gbs * no_router / (64 * 2.5e15))
    assert measured["flops_per_token"] == no_router / length + 6 * 49 * 5120 * 256
    summary.write_text(json.dumps(stats | {"training_steps": 19}))
    with pytest.raises(ValueError, match="complete"):
        packed_mfu(summary, path)
    summary.write_text(json.dumps(stats | {"global_batch_size": 16, "tokens_per_second": 16 * 16383}))
    with pytest.raises(ValueError, match="lengths"):
        packed_mfu(summary, path)
