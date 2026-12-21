# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model FLOPs of Nemotron Shortcut text training, registered through ``flops_formula`` on the two config classes."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nemo_automodel.components.models.nemotron_shortcut.config import Nemotron4Config, Nemotron4TextConfig


def model_flops(text: Nemotron4TextConfig, gbs: int = 1, seq_len: int | None = None) -> float:
    """Count the model FLOPs of one optimizer step of full-parameter training of the text decoder.

    A multiply-accumulate is two FLOPs, and every counted product runs in the forward pass, in the gradient of
    its input and in the gradient of its weight or second operand: six FLOPs per multiply-accumulate. Per token:

    * A gated-delta-product mixer (``linear_attention`` and ``shortcut_moe_gdp`` layers): the input projection
      ``hidden * (value + conv + (householder + 1) * heads)`` with ``value = heads * head_dim``,
      ``key = groups * key_head_dim`` and ``conv = householder * value + (householder + 1) * key``; the depthwise
      convolution ``conv * kernel``; the output projection ``value * hidden``; and the recurrence, one state of
      ``key_head_dim x head_dim`` per head, which each of the ``householder`` updates reads and writes once and
      the query reads once: ``heads * key_head_dim * head_dim * (2 * householder + 1)``.
    * An attention mixer (``shortcut_moe_attn`` and ``full_attention`` layers): the query and output projections
      ``2 * hidden * heads * head_dim``, the key and value projections ``2 * hidden * kv_heads * head_dim``, and
      ``heads * 2 * head_dim`` per causal query-key pair (scores and the weighted sum of values). With sparse
      attention (``index_topk``) a query has at most ``index_topk`` pairs, and a row longer than ``index_topk``
      adds the frozen indexer, which runs in the forward pass only (two FLOPs per multiply-accumulate): the
      two projections ``2 * hidden * index_head_dim`` per token and ``index_head_dim`` per causal pair.
    * An ``mlp`` layer: ``2 * hidden * intermediate``.
    * The MoE of a shortcut layer: the router ``hidden * experts``, the projections into and out of the latent
      space ``2 * hidden * latent``, ``top-k`` routed experts of ``2 * latent * moe_intermediate`` each, and the
      shared expert ``2 * hidden * shared_intermediate`` when the checkpoint has one.
    * The LM head ``hidden * vocab``. The embedding lookup has no product.
    * Every multi-token prediction depth (``num_nextn_predict_layers``): the fusion projection
      ``2 * hidden * hidden``, one attention mixer with its pairs, one MoE and the LM head.

    The count does not depend on the kernels. Norms, activations, the stream reads and writes, rotary
    embeddings, softmax, top-k, the optimizer and communication are not counted, and neither are the vision
    tower and projector. Each row is one document without padding; a packed row needs the lengths of its
    documents, because attention pairs do not cross a document boundary.

    Args:
        text: Text decoder config.
        gbs: Number of full-length rows in the global optimizer step.
        seq_len: Tokens in each row; defaults to ``max_position_embeddings``.

    Returns:
        Model FLOPs over all devices for one optimizer step.

    Raises:
        ValueError: If ``gbs`` or ``seq_len`` is not positive.
    """
    length = text.max_position_embeddings if seq_len is None else seq_len
    if length <= 0 or gbs <= 0:
        raise ValueError("Nemotron Shortcut FLOPs need a positive seq_len and gbs")
    hidden = text.hidden_size
    kinds = text.layer_types or []
    gdp_layers = sum(kind in ("linear_attention", "shortcut_moe_gdp") for kind in kinds)
    attention_layers = kinds.count("shortcut_moe_attn") + kinds.count("full_attention")
    moe_layers = kinds.count("shortcut_moe_gdp") + kinds.count("shortcut_moe_attn")

    householder = text.gdp_num_householder
    value = text.gdp_num_heads * text.gdp_head_dim
    key = text.gdp_num_groups * text.gdp_key_head_dim
    conv = householder * value + (householder + 1) * key
    gdp = (
        hidden * (value + conv + (householder + 1) * text.gdp_num_heads)
        + conv * text.gdp_conv_kernel
        + value * hidden
        + text.gdp_num_heads * text.gdp_key_head_dim * text.gdp_head_dim * (2 * householder + 1)
    )
    attention = 2 * hidden * (text.num_attention_heads + text.num_key_value_heads) * text.head_dim
    moe = (
        hidden * text.n_routed_experts
        + 2 * hidden * text.moe_latent_size
        + text.num_experts_per_tok * 2 * text.moe_latent_size * text.moe_intermediate_size
        + 2 * hidden * (text.moe_shared_expert_intermediate_size or 0)
    )
    depths = text.num_nextn_predict_layers
    per_token = (
        gdp_layers * gdp
        + (attention_layers + depths) * attention
        + kinds.count("mlp") * 2 * hidden * text.intermediate_size
        + (moe_layers + depths) * moe
        + (1 + depths) * hidden * text.vocab_size
        + depths * 2 * hidden * hidden
    )
    causal_pairs = length * (length + 1) // 2
    attended_pairs, indexer = causal_pairs, 0
    if text.index_topk is not None and length > text.index_topk:
        # The first ``index_topk`` queries see every key before them, the others keep ``index_topk`` keys.
        attended_pairs = text.index_topk * (text.index_topk + 1) // 2 + (length - text.index_topk) * text.index_topk
        indexer = (length * 2 * hidden + causal_pairs) * text.index_head_dim
    pairs = attended_pairs * text.num_attention_heads * 2 * text.head_dim
    return float(
        gbs
        * (6 * (length * per_token + (attention_layers + depths) * pairs) + 2 * (attention_layers + depths) * indexer)
    )


def checkpoint_flops(config: Nemotron4Config, gbs: int = 1, seq_len: int | None = None) -> float:
    """Count the model FLOPs of one optimizer step from the checkpoint config; see ``model_flops``."""
    return model_flops(config.text_config, gbs, seq_len)
