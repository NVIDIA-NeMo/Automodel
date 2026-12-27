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

"""Useful model FLOPs for Muse Spark Open text training."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nemo_automodel.components.models.muse_spark.config import MuseSpark1xOmniConfig


def model_flops(config: MuseSpark1xOmniConfig, *, gbs: int = 1, seq_len: int | None = None) -> float:
    """Count useful GEMM FLOPs for one optimizer step of text-only full-parameter Muse Spark Open training.

    A multiply-accumulate (MAC) is two FLOPs. Every counted product is trainable, so it
    counts the forward pass, the input gradient and the weight gradient (six FLOPs per
    MAC); attention counts the same three passes over its two operands. Per layer and token:

    * ``q_proj``, ``o_gate_proj`` and ``o_proj``: ``hidden * heads * head_dim`` each.
    * ``k_proj`` and ``v_proj``: ``hidden * kv_heads * head_dim`` each.
    * Attention: ``heads * 2 * head_dim`` per permitted query-key pair (``QK^T`` and
      ``PV``; grouped keys and values are repeated to every query head). A full layer
      permits the ``S * (S + 1) / 2`` causal pairs. A sliding window includes the query
      itself, so the query at one-based position ``p`` attends ``min(p, window)`` keys.
    * MoE: the pooler and the unpooler, ``hidden * expert_hidden`` each; the router,
      ``hidden * experts``; and ``top-k`` routed SwiGLU experts of
      ``3 * expert_hidden * moe_intermediate``. There is no shared expert.

    The LM head adds ``hidden * vocab`` per token; the embedding lookup has no GEMM.

    Counted work is the algorithmic model FLOPs (MFU), independent of the backend: a
    dense attention kernel also executes the masked pairs, and a benchmark that sets
    ``fake_balanced_gate`` skips the router GEMM, which a config cannot see. Elementwise
    operations (RMS norms, RoPE and its angle table, the sigmoid output gate, residual
    gates, SwiGLU, the logit soft cap, softmax, top-k), activation recomputation,
    padding, optimizer updates and communication are excluded. The vision and audio
    towers do no work for text input and are excluded.

    Each sequence is one document without padding. Packed-document FLOPs need the
    individual document lengths and cannot be inferred from a packed row length.

    Args:
        config: Effective Muse Spark Open configuration, in the native or the release schema.
        gbs: Number of full-length sequences in the global optimizer step.
        seq_len: Tokens in each sequence; defaults to max_position_embeddings.

    Returns:
        Useful model FLOPs over all devices for one optimizer step.

    Raises:
        ValueError: ``gbs`` or ``seq_len`` is not positive.
    """
    length = config.max_position_embeddings if seq_len is None else seq_len
    if length <= 0 or gbs <= 0:
        raise ValueError("Muse Spark Open FLOPs require positive seq_len and gbs")
    hidden = config.hidden_size
    heads = config.num_attention_heads
    head_dim = config.head_dim
    expert_hidden = config.expert_hidden_size

    layer_params = (
        3 * hidden * heads * head_dim
        + 2 * hidden * config.num_key_value_heads * head_dim
        + 2 * hidden * expert_hidden
        + hidden * config.num_local_experts
        + config.num_experts_per_tok * 3 * expert_hidden * config.moe_intermediate_size
    )
    params = config.num_hidden_layers * layer_params + hidden * config.vocab_size

    causal_pairs = length * (length + 1) // 2
    pairs = 0
    for window in config.layer_sliding_windows[: config.num_hidden_layers]:
        if 0 < window < length:
            pairs += window * (window + 1) // 2 + (length - window) * window
        else:
            pairs += causal_pairs

    return float(6 * gbs * (length * params + pairs * heads * 2 * head_dim))
