# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Useful text training FLOPs for GLM-5.4."""

from __future__ import annotations

from typing import TYPE_CHECKING

from nemo_automodel.components.models.glm_moe_dsa.flops import _causal_capped_pairs, _decoder_projection_macs
from nemo_automodel.components.models.glm_moe_dsa.flops import model_flops as physical_stack_flops

if TYPE_CHECKING:
    from nemo_automodel.components.models.glm_loop.config import GlmLoopConfig, GlmLoopTextConfig


def model_flops(config: GlmLoopConfig | GlmLoopTextConfig, *, gbs: int = 1, seq_len: int | None = None) -> float:
    """Count useful forward and backward GEMM FLOPs for text training.

    The first pass over physical layers has the same cost as a GLM DSA stack.
    Repeated passes reuse its indexer decisions and first-pass keys, attend to
    two separately capped causal banks, and execute the same MLA, FFN and
    router GEMMs again. Each cycle learns one scalar gate per token. Following
    the GLM DSA convention, the discrete indexer uses forward-only MACs. Norms,
    routing/selection reductions, redundant projection of cached keys, padding,
    optimizer work, activation recomputation, image encoders and MTP are excluded.

    Args:
        config: Released multimodal config or its text decoder config.
        gbs: Number of independent unpadded documents of the same length. For
            packed inputs, sum calls with gbs=1 over individual document lengths.
        seq_len: Tokens per document; defaults to the configured context limit.

    Returns:
        Useful GEMM FLOPs across all devices.
    """
    text = config.get_text_config()
    length = text.max_position_embeddings if seq_len is None else seq_len
    first_pass = physical_stack_flops(text, gbs=gbs, seq_len=length)
    loop = range(text.loop_prelude_layers, text.loop_prelude_layers + text.loop_layers)
    # A repeated query attends to both the selected first-pass rows and current-window rows.
    # Even if a token position is present in both, the two banks contain different activations.
    pairs = _causal_capped_pairs(length, text.index_topk) + _causal_capped_pairs(length, text.loop_swa_window)
    head_macs = text.num_attention_heads * (text.qk_nope_head_dim + text.qk_rope_head_dim + text.v_head_dim)
    repeated_macs = (text.loop_cycles - 1) * (
        length * _decoder_projection_macs(text, loop) + len(loop) * pairs * head_macs
    )
    gate_macs = text.loop_cycles * length * text.hidden_size
    return first_pass + 6.0 * gbs * (repeated_macs + gate_macs)
