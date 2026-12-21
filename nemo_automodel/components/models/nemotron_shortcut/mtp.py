# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Provenance: follows the model's reference implementation by its authors (Apache License 2.0, Copyright NVIDIA
# Corporation and the HuggingFace Inc. team), not published yet; the URL and revision are added when it is.

"""Multi-token prediction head of the larger Nemotron Shortcut models.

Depth ``k`` (1-based) at position ``i`` reads the embedding of token ``i + k`` and the previous depth's hidden
state (the final normed hidden state for the first depth) and predicts token ``i + k + 1`` through the shared
output projection. The depth loop, the token shift and the weight sharing between depths are the shared
:class:`~nemo_automodel.components.models.common.mtp.MTPModule`; this module supplies one depth.
"""

from __future__ import annotations

import torch
from torch import nn

from nemo_automodel.components.models.common import (
    BackendConfig,
    initialize_linear_module,
    initialize_rms_norm_module,
)
from nemo_automodel.components.models.common.mtp import MTPConfig, MTPModule
from nemo_automodel.components.models.nemotron_shortcut.config import Nemotron4TextConfig
from nemo_automodel.components.models.nemotron_shortcut.gdp import Nemotron4PackedRows
from nemo_automodel.components.models.nemotron_shortcut.layers import (
    CP_LAYER_TYPE,
    Nemotron4Attention,
    Nemotron4IndexerBase,
)
from nemo_automodel.components.models.nemotron_shortcut.moe import Nemotron4MoE
from nemo_automodel.components.moe.config import MoEConfig


class Nemotron4MTPLayer(nn.Module):
    """One prediction depth: fusion, then attention and MoE on an ordinary residual, then the final norm.

    There are no wide residual streams. The block is the shortcut block of the decoder: the router and the
    routed experts read the normed block input (``shortcut_input_layernorm``), from before attention, and the
    shared expert reads the state after attention. With ``moe_shortcut_disable_mtp`` the checkpoint has no
    ``shortcut_input_layernorm`` and all three read the state after attention. The checkpoint keeps the attention and MoE weights under ``block``; the state-dict adapter adds and removes
    that name, so the MoE is a direct child here like in every decoder block.
    """

    def __init__(
        self, config: Nemotron4TextConfig, moe_config: MoEConfig, backend: BackendConfig, dtype: torch.dtype
    ) -> None:
        super().__init__()
        self.layer_type = CP_LAYER_TYPE

        def norm() -> nn.Module:
            return initialize_rms_norm_module(
                backend.rms_norm, config.hidden_size, eps=config.rms_norm_eps, dtype=dtype
            )

        self.enorm = norm()
        self.hnorm = norm()
        self.eh_proj = initialize_linear_module(backend.linear, 2 * config.hidden_size, config.hidden_size, dtype=dtype)
        self.shortcut_input_layernorm = None if config.moe_shortcut_disable_mtp else norm()
        self.input_layernorm = norm()
        self.self_attn = Nemotron4Attention(config, backend, dtype)
        self.pre_moe_layernorm = norm()
        self.moe = Nemotron4MoE(config, moe_config, backend)
        self.final_layernorm = norm()

    def indexers(self) -> list[Nemotron4IndexerBase]:
        """Return the indexer if this depth uses sparse attention."""
        return [self.self_attn.indexer] if self.self_attn.indexer is not None else []

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        embed_input: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        rows: Nemotron4PackedRows | None = None,
    ) -> torch.Tensor:
        """Run one prediction depth.

        Args:
            hidden_states: Tensor of shape [batch, sequence, hidden]: the final normed hidden states for the
                first depth, the previous depth's output afterwards.
            embed_input: Tensor of shape [batch, sequence, hidden]: the embeddings of the tokens this depth
                reads, the row's tokens shifted left by the depth.
            attention_mask: Optional boolean tensor of shape [batch, sequence], true for valid tokens.
            padding_mask: Optional boolean tensor of shape [batch, sequence], true for padding; padded tokens
                are not routed to experts.
            rows: Optional layout of packed rows; without it every row is one document.

        Returns:
            Tensor with the shape and dtype of ``hidden_states``.
        """
        hidden = self.eh_proj(torch.cat((self.enorm(embed_input), self.hnorm(hidden_states)), dim=-1))
        routed_input = None if self.shortcut_input_layernorm is None else self.shortcut_input_layernorm(hidden)
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), attention_mask, rows)
        shared_input = self.pre_moe_layernorm(hidden)
        routed = self.moe(shared_input if routed_input is None else routed_input, padding_mask)
        hidden = hidden + routed + self.moe.shared_experts(shared_input)
        return self.final_layernorm(hidden)


def nemotron4_mtp(
    config: Nemotron4TextConfig,
    moe_config: MoEConfig,
    backend: BackendConfig,
    dtype: torch.dtype,
    mtp_config: MTPConfig,
) -> MTPModule:
    """Build the prediction depths the checkpoint configuration asks for.

    Args:
        config: Text decoder configuration.
        moe_config: Routed and shared expert configuration, the one of the decoder blocks.
        backend: Kernel choices of the layers.
        dtype: Storage and compute dtype of the weights.
        mtp_config: Enabled depth count and weight sharing, with a one-symbol ``layer_pattern``.

    Returns:
        The shared depth loop over one ``Nemotron4MTPLayer``, or one per depth without weight sharing.
    """

    def layer(**_: int | str | bool) -> Nemotron4MTPLayer:
        return Nemotron4MTPLayer(config, moe_config, backend, dtype)

    return MTPModule(mtp_config, list(mtp_config.layer_pattern), layer)
