# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Useful model FLOPs for Ergo training."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nemo_automodel.components.models.ergo.config import ErgoConfig


def model_flops(config: ErgoConfig, *, gbs: int = 1, seq_len: int | None = None) -> float:
    """Count useful GEMM FLOPs for one optimizer step of full-parameter Ergo training.

    A multiply-accumulate (MAC) is two FLOPs. Every counted product is trainable, so it
    counts the forward pass, the input gradient and the weight gradient (six FLOPs per
    MAC); attention counts the same three passes over its two operands. Per layer and token:

    * The fused query/key/value projection, ``hidden * (heads + 2 * kv_heads) * head_dim``,
      and the output projection, ``heads * head_dim * hidden``.
    * Attention: ``heads * 2 * head_dim`` per permitted query-key pair (``QK^T`` and
      ``PV``; grouped keys and values are repeated to every query head). Every
      ``global_attention_every_n_layers``-th layer permits the ``S * (S + 1) / 2`` causal
      pairs. The other layers use a window that includes the query itself, so the query at
      one-based position ``p`` attends ``min(p, window)`` keys.
    * A leading dense block: the up and down projections, ``hidden * first_dense_intermediate_size`` each.
    * An MoE block: the router, ``hidden * experts``; ``top-k`` routed experts of
      ``2 * hidden * moe_intermediate_size`` (up and down, no gate projection); and the
      shared expert, ``2 * hidden * shared_intermediate_size``.

    The LM head adds ``hidden * vocab`` per token; the embedding lookup has no GEMM.

    Counted work is the algorithmic model FLOPs (MFU), independent of the backend: a
    dense attention kernel also executes the masked pairs. Elementwise operations (RMS
    norms, RoPE, ReLU squared, the residual blends, softmax, top-k), activation
    recomputation, padding, optimizer updates and communication are excluded.

    Each sequence is one document without padding. Packed-document FLOPs need the
    individual document lengths and cannot be inferred from a packed row length.

    Args:
        config: Effective Ergo configuration.
        gbs: Number of full-length sequences in the global optimizer step.
        seq_len: Tokens in each sequence; defaults to max_position_embeddings.

    Returns:
        Useful model FLOPs over all devices for one optimizer step.

    Raises:
        ValueError: ``gbs`` or ``seq_len`` is not positive.
    """
    length = config.max_position_embeddings if seq_len is None else seq_len
    if length <= 0 or gbs <= 0:
        raise ValueError("Ergo FLOPs require positive seq_len and gbs")
    hidden = config.hidden_size
    heads = config.num_attention_heads
    head_dim = config.head_dim
    layers = config.num_hidden_layers
    dense_layers = config.num_dense_blocks

    attention_params = hidden * (heads + 2 * config.num_key_value_heads) * head_dim + heads * head_dim * hidden
    dense_params = 2 * hidden * config.first_dense_intermediate_size
    moe_params = (
        hidden * config.num_experts
        + config.num_experts_per_tok * 2 * hidden * config.moe_intermediate_size
        + 2 * hidden * config.shared_intermediate_size
    )
    params = (
        layers * attention_params
        + dense_layers * dense_params
        + (layers - dense_layers) * moe_params
        + hidden * config.vocab_size
    )

    global_layers = layers // config.global_attention_every_n_layers
    causal_pairs = length * (length + 1) // 2
    window = config.local_attention_window
    local_pairs = causal_pairs if window >= length else window * (window + 1) // 2 + (length - window) * window
    pairs = global_layers * causal_pairs + (layers - global_layers) * local_pairs

    return float(6 * gbs * (length * params + pairs * heads * 2 * head_dim))
