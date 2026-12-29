# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Useful GEMM work for full-parameter Beam training."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nemo_automodel.components.models.beam.config import BeamConfig


def model_flops(config: BeamConfig, *, gbs: int = 1, seq_len: int | None = None) -> float:
    """Count Beam model FLOPs for unpadded, single-document sequences.

    Count six FLOPs per forward MAC for the forward, input gradient and weight
    gradient. Include the learned router even in synthetic balanced-gate runs
    to keep the architecture count independent of the benchmark backend.
    Exclude masked pairs, elementwise ops, embedding lookups and recomputation.

    Args:
        config: Effective Beam architecture and layer schedules.
        gbs: Global number of sequences in the optimizer step.
        seq_len: Tokens per sequence. Defaults to the configured maximum.

    Returns:
        Model FLOPs across all devices for one optimizer step.

    Raises:
        ValueError: The batch size or sequence length is nonpositive.
    """
    length = config.max_position_embeddings if seq_len is None else seq_len
    if length <= 0 or gbs <= 0:
        raise ValueError("Beam FLOPs require positive seq_len and gbs")

    hidden = config.hidden_size
    query_width = config.num_attention_heads * config.head_dim
    kv_width = config.num_key_value_heads * config.head_dim
    # Q, output and the attention gate all span the query width. Only K and V use grouped heads.
    projections = hidden * (3 * query_width + 2 * kv_width)
    dense = 3 * hidden * config.intermediate_size
    sparse = hidden * (config.num_experts + 3 * config.num_experts_per_tok * config.moe_intermediate_size)
    layers = config.num_hidden_layers
    # BeamConfig.__post_init__ materializes both schedules even when the checkpoint omits them.
    assert config.layer_types is not None and config.mlp_layer_types is not None
    sparse_layers = config.mlp_layer_types[:layers].count("sparse")
    linear = (
        layers * projections + (layers - sparse_layers) * dense + sparse_layers * sparse + hidden * config.vocab_size
    )

    # Each sliding layer drops a causal triangle beyond its window, which includes the query.
    sliding_layers = config.layer_types[:layers].count("sliding_attention")
    tail = 0 if config.sliding_window is None else max(0, length - config.sliding_window)
    pairs = layers * (length * (length + 1) // 2) - sliding_layers * (tail * (tail + 1) // 2)
    return float(6 * gbs * (length * linear + 2 * query_width * pairs))
