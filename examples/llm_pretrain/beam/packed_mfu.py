# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Correct the native fixed-length benchmark summary for Beam's packed GB200 recipe."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from datasets import load_from_disk

from examples.llm_pretrain.beam.prepare_packed_mock import PACK_LAYOUTS
from nemo_automodel.components.models.beam.config import BeamConfig
from nemo_automodel.components.models.beam.flops import model_flops


def packed_mfu(summary: Path, dataset: Path) -> dict[str, float]:
    """Count actual document lengths in the timed steps of this unshuffled recipe.

    Args:
        summary: AutoModel benchmark JSON for the full 52-layer Beam recipe.
        dataset: Frozen dataset directory used by every rank in that run.

    Returns:
        Useful throughput and MFU with and without learned-router projections.
    """
    stats = json.loads(summary.read_text())
    gbs = stats["global_batch_size"]
    if stats["world_size"] != 64:
        raise ValueError("The Beam GB200 benchmark expects 64 GPUs")
    rows = load_from_disk(str(dataset)).select_columns("seq_lens")[:]["seq_lens"]
    length = sum(rows[0]) if rows else 0
    if length not in PACK_LAYOUTS:
        raise ValueError("Unknown or missing pack lengths")
    expected_batch, expected_lengths = PACK_LAYOUTS[length]
    if gbs != expected_batch or len(rows) != 23 * gbs or any(sorted(row) != sorted(expected_lengths) for row in rows):
        raise ValueError("The frozen pack lengths do not match this benchmark")
    seconds = stats["training_time_seconds"]
    # Native pretraining logs count sequence length minus one per pack. The
    # network processes every token including each document's final input.
    if (
        [stats[key] for key in ("total_steps", "warmup_steps", "first_training_step", "training_steps")]
        != [23, 3, 3, 20]
        or not math.isfinite(seconds)
        or seconds <= 0
        or not math.isclose(seconds * stats["tokens_per_second"], 20 * gbs * (length - 1))
    ):
        raise ValueError("Expected a complete 3+20 step benchmark with matching throughput and elapsed time")
    begin = gbs * stats["first_training_step"]
    end = begin + gbs * stats["training_steps"]
    lengths = Counter(n for row in rows[begin:end] for n in row)
    tokens = sum(n * count for n, count in lengths.items())
    config = BeamConfig()
    useful = sum(model_flops(config, gbs=count, seq_len=length) for length, count in lengths.items())
    assert config.mlp_layer_types is not None
    router = 6 * tokens * config.hidden_size * config.num_experts * config.mlp_layer_types.count("sparse")
    gpu_seconds = seconds * stats["world_size"]
    # AutoMFU's dense GB200 BF16 peak is 2,500 TFLOP/s per device, also usable offline.
    peak = gpu_seconds * 2.5e15
    return {
        "tokens_per_second_per_gpu": tokens / gpu_seconds,
        "flops_per_token": useful / tokens,
        "mfu_percent": 100 * useful / peak,
        "mfu_without_router_percent": 100 * (useful - router) / peak,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    print(json.dumps(packed_mfu(args.summary, args.dataset), indent=2))
