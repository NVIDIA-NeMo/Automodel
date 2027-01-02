# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Useful model FLOPs for River-1 training."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nemo_automodel.components.models.river1.config import River1Config


def model_flops(config: River1Config, *, gbs: int = 1, seq_len: int | None = None) -> float:
    """Count useful GEMM FLOPs for one optimizer step of full-parameter River-1 training.

    Every multiply-accumulate counts forward, input gradient and weight gradient (6 FLOPs).
    Counted: attention projections and per-head gate, gated-norm projections, mHC coefficient
    projections, router, latent projections, active routed and shared SwiGLU experts, Engram
    projections, the LM head, and causal attention over permitted pairs (``QK^T`` and ``PV``).
    Excluded: stream mixing, short convolutions, lookups, elementwise work, recomputation,
    optimizer updates and communication. Each sequence is one unpadded document.

    Args:
        config: Effective River-1 configuration.
        gbs: Number of sequences in the global optimizer step.
        seq_len: Tokens per sequence; defaults to max_position_embeddings.

    Returns:
        Model FLOPs across all devices for one optimizer step.
    """
    length = config.max_position_embeddings if seq_len is None else seq_len
    if length <= 0 or gbs <= 0:
        raise ValueError("River-1 FLOPs require positive seq_len and gbs")
    hidden, streams = config.hidden_size, config.mhc_streams
    gate = 2 * hidden * config.gated_norm_rank
    sites = config.gated_norm_sites
    causal = length * (length + 1) // 2
    window = min(length, config.sliding_window)
    local = window * (window + 1) // 2 + (length - window) * window

    moe = (
        hidden * config.num_experts
        + 2 * hidden * config.latent_dim
        + config.num_experts_per_token * 3 * config.latent_dim * config.expert_intermediate_size
        + config.num_shared_experts * 3 * hidden * config.shared_expert_intermediate_size
    )
    per_layer = moe + 2 * streams * (streams + 2) * streams * hidden
    per_layer += gate * sum(site in sites for site in ("attention", "mlp"))
    per_token = config.num_hidden_layers * per_layer + streams * streams * hidden + hidden * config.vocab_size
    per_token += gate * sum(site in sites for site in ("embedding", "readout"))
    if config.engram_config:
        engram = config.engram_config
        width = (engram["max_ngram"] - 1) * engram["heads"] * engram["dim"]
        built = sum(layer in config.engram_layers for layer in range(config.num_hidden_layers))
        per_token += built * width * (streams + 1) * hidden

    attention = 0
    for layer in range(config.num_hidden_layers):
        heads, dim = config.layer_num_heads(layer), config.layer_head_dim(layer)
        kv = config.layer_num_kv_heads(layer) * dim
        per_token += 2 * hidden * heads * dim + hidden * heads
        if config.is_mla_layer(layer):
            latent = config.global_mla_latent_dim
            per_token += hidden * latent + 2 * latent * kv
        else:
            per_token += 2 * hidden * kv
        attention += (causal if config.is_global_layer(layer) else local) * heads * 2 * dim
    return float(6 * gbs * (length * per_token + attention))
