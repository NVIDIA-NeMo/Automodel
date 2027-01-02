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

"""Multi-token prediction (MTP) head of Qwen3.8-Flash-Next checkpoints such as Qwen4-35B-A3B.

Slot ``t`` of the head predicts token ``t + 2``. It fuses the HyperConnection
streams that leave the last decoder layer at slot ``t`` with the input
embedding of token ``t + 1``, runs one PLE-free decoder layer (QSA attention
and MoE) at the trunk's own positions, and collapses the streams with its own
read-only HyperConnection mixer. The trunk's ``lm_head`` projects the result.

The equations follow the public vLLM implementation of this architecture
(``vllm/models/qwen4_exp/nvidia/mtp.py``); the code is written against this
package's own layers.
"""

from __future__ import annotations

import copy
from typing import Required, TypedDict, Unpack

import torch
from torch import nn

from nemo_automodel.components.distributed.activation_checkpointing import unwrap_checkpoint_wrapper
from nemo_automodel.components.models.common import BackendConfig, initialize_linear_module
from nemo_automodel.components.models.common.mtp import MTPConfig, MTPModule
from nemo_automodel.components.models.qwen3_8_flash_next.config import Qwen3_8_FlashNextTextConfig
from nemo_automodel.components.models.qwen3_8_flash_next.cp import (
    Qwen3_8_FlashNextCPContext,
    qwen3_8_flash_next_cp_all_gather,
)
from nemo_automodel.components.models.qwen3_8_flash_next.layers import (
    Qwen3_8_FlashNextDecoderLayer,
    Qwen3_8_FlashNextGroupedRMSNorm,
    Qwen3_8_FlashNextHyperConnection,
    _AttentionKwargs,
)
from nemo_automodel.components.moe.config import MoEConfig


class Qwen3_8_FlashNextMTPBatch(TypedDict, total=False):
    """Batch fields the MTP target preparation reads before context-parallel sharding.

    Attributes:
        input_ids: Token IDs ``[batch, sequence]`` in global order.
        labels: Next-token labels ``[batch, sequence]`` in global order.
        cu_seqlens: Cumulative packed-document boundaries ``[documents + 1]`` of a packed row.
        _packed_seq_ids: One-based document IDs ``[1, sequence]`` of a packed row, zero at padding,
            used when ``cu_seqlens`` is absent.
    """

    input_ids: Required[torch.Tensor]
    labels: Required[torch.Tensor]
    cu_seqlens: torch.Tensor
    _packed_seq_ids: torch.Tensor


_MTP_BLOCK_KEYS = ("hybrid", "layer_types", "mtp_use_hidden_state_from_layer", "num_hidden_layers", "rope_theta")


def validate_qwen3_8_flash_next_mtp_config(config: Qwen3_8_FlashNextTextConfig) -> None:
    """Reject MTP settings this head does not implement.

    The head implements the released layout only: one QSA layer fed by the
    HyperConnection streams after the last decoder layer, sharing the trunk's
    token embedding and rotary base. No reference implementation gives another
    value of these fields a meaning, so every other value raises.

    Args:
        config: Text configuration whose ``mtp`` block and ``mtp_*`` fields are checked.

    Raises:
        ValueError: If a field of the ``mtp`` block is missing or a setting is unsupported.
    """
    block = config.mtp
    missing = [key for key in _MTP_BLOCK_KEYS if key not in block]
    if missing:
        raise ValueError(f"Qwen3.8-Flash-Next MTP needs every field of the config's mtp block; missing {missing}")
    unsupported: list[str] = []
    if config.mtp_num_hidden_layers != 1 or block["num_hidden_layers"] != 1:
        unsupported.append(
            f"mtp_num_hidden_layers={config.mtp_num_hidden_layers} and mtp.num_hidden_layers="
            f"{block['num_hidden_layers']} (one MTP layer is supported)"
        )
    if block["layer_types"] != ["full_attention"]:
        unsupported.append(f"mtp.layer_types={block['layer_types']} (only ['full_attention'])")
    if block["hybrid"] is not True:
        unsupported.append(f"mtp.hybrid={block['hybrid']} (only true)")
    if block["mtp_use_hidden_state_from_layer"] is not None:
        unsupported.append(
            f"mtp.mtp_use_hidden_state_from_layer={block['mtp_use_hidden_state_from_layer']} "
            "(only null: the streams after the last decoder layer)"
        )
    if float(block["rope_theta"]) != float(config.rope_theta):
        unsupported.append(
            f"mtp.rope_theta={block['rope_theta']} (must equal the decoder's rope_theta={config.rope_theta})"
        )
    if config.mtp_use_dedicated_embeddings:
        unsupported.append("mtp_use_dedicated_embeddings=true (the head shares the decoder's token embedding)")
    if unsupported:
        raise ValueError("Unsupported Qwen3.8-Flash-Next MTP configuration: " + "; ".join(unsupported))


def next_token_embeddings(
    inputs_embeds: torch.Tensor,
    *,
    following_embeds: torch.Tensor | None = None,
    padding_mask: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    cp_context: Qwen3_8_FlashNextCPContext | None = None,
) -> torch.Tensor:
    """Return, for every slot, the input embedding of the following token.

    Slot ``t`` receives the embedding the decoder consumes at slot ``t + 1``
    (a text embedding or a merged image feature). It is zero where no such
    token exists for the slot: at the end of the row, where token ``t + 1``
    is padding, and where it starts another packed document.

    Args:
        inputs_embeds: Tensor of shape [batch, sequence, hidden] holding the decoder's input
            embeddings. Under context parallelism it is this rank's contiguous shard
            [batch, local_sequence, hidden].
        following_embeds: Under context parallelism, tensor of shape [batch, 1, hidden] with the
            embedding of the token after this rank's shard (any value on the last rank, whose
            final slot is masked). ``None`` without context parallelism.
        padding_mask: Optional bool tensor of shape [batch, sequence], ``True`` on padding.
            Ignored under context parallelism, where the context carries the global mask.
        cu_seqlens: Optional packed-document boundaries of shape [documents + 1] for a
            one-row packed batch. Ignored under context parallelism.
        cp_context: Optional contiguous CP metadata. Its replicated ``global_input_ids`` and
            ``global_padding_mask`` have shape [batch, global_sequence] and its
            ``global_cu_seqlens`` shape [documents + 1].

    Returns:
        Tensor of shape [batch, sequence, hidden] (the local shard under context parallelism)
        with independent storage, in the dtype of ``inputs_embeds``.
    """
    batch_size, sequence_length, hidden_size = inputs_embeds.shape
    if cp_context is None:
        start, total_length = 0, sequence_length
        following_embeds = inputs_embeds.new_zeros(batch_size, 1, hidden_size)
    else:
        if following_embeds is None:
            # Pre-embedded image/text streams cannot reconstruct a neighbour's visual feature
            # from its raw token ID. Exchange one actual decoder embedding per rank. Keep the
            # last rank in the differentiable collective too; the row-end mask zeros its slot.
            first = qwen3_8_flash_next_cp_all_gather(inputs_embeds[:, :1], cp_context)
            neighbour = (cp_context.rank + 1) % cp_context.size
            following_embeds = first[:, neighbour : neighbour + 1]
        start, total_length = cp_context.local_sequence_start, cp_context.global_sequence_length
        padding_mask, cu_seqlens = cp_context.global_padding_mask, cp_context.global_cu_seqlens
    shifted = torch.cat((inputs_embeds[:, 1:], following_embeds.to(inputs_embeds.dtype)), dim=1)

    # no_following[:, p] is True when global position p cannot follow position p - 1.
    no_following = torch.zeros(batch_size, total_length + 1, dtype=torch.bool, device=inputs_embeds.device)
    no_following[:, total_length] = True
    if padding_mask is not None:
        no_following[:, :total_length] |= padding_mask.to(torch.bool)
    if cu_seqlens is not None:
        no_following[:, cu_seqlens.reshape(-1).to(device=inputs_embeds.device, dtype=torch.long)] = True
    invalid = no_following[:, start + 1 : start + sequence_length + 1]
    return shifted.masked_fill(invalid.unsqueeze(-1), 0)


class Qwen3_8_FlashNextMTPSublayer(Qwen3_8_FlashNextDecoderLayer):
    """The MTP layer: embedding fusion, one PLE-free decoder layer, and the head's stream mixer.

    Args:
        config: Qwen3.8-Flash-Next text configuration with a validated ``mtp`` block.
        moe_config: MoE configuration shared with the decoder layers.
        backend: Attention, linear, and expert backend configuration.
        dtype: Parameter dtype of the fusion projections and the mixer.

    Tensor layout:
        Reads the decoder's flattened streams [batch, sequence, hc_count * hidden] and the
        next-token embeddings [batch, sequence, hidden]; returns [batch, sequence, hidden].
    """

    def __init__(
        self,
        config: Qwen3_8_FlashNextTextConfig,
        moe_config: MoEConfig,
        backend: BackendConfig,
        dtype: torch.dtype,
    ) -> None:
        # The layer takes the checkpoint index that follows the decoder, with the mixer type of the mtp block.
        layer_idx = config.num_hidden_layers
        block_config = copy.copy(config)
        block_config.layer_types = [*config.layer_types, *config.mtp["layer_types"]]
        block_config.num_hidden_layers = layer_idx + 1
        super().__init__(layer_idx, block_config, moe_config, backend)
        hidden_size, flat_hidden_size = config.hidden_size, config.hc_count * config.hidden_size
        # Each pre-fusion norm is one Gemma-style RMSNorm over its whole input width.
        self.enorm = Qwen3_8_FlashNextGroupedRMSNorm(hidden_size, group_size=hidden_size, eps=config.rms_norm_eps)
        self.hnorm = Qwen3_8_FlashNextGroupedRMSNorm(
            flat_hidden_size, group_size=flat_hidden_size, eps=config.rms_norm_eps
        )
        self.fc_embedding = initialize_linear_module(backend.linear, hidden_size, hidden_size, bias=False, dtype=dtype)
        self.fc_hidden = initialize_linear_module(backend.linear, hidden_size, hidden_size, bias=False, dtype=dtype)
        self.hyper_connection_mixer = Qwen3_8_FlashNextHyperConnection(
            hidden_size=hidden_size,
            hc_count=config.hc_count,
            lowrank_size=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            backend=backend,
            use_combine=False,
            dtype=dtype,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        embed_input: torch.Tensor,
        freqs_cis: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        cp_context: Qwen3_8_FlashNextCPContext | None = None,
        **attn_kwargs: Unpack[_AttentionKwargs],
    ) -> torch.Tensor:
        """Predict one token further ahead than the decoder.

        Args:
            hidden_states: Tensor of shape [batch, sequence, hc_count * hidden]: the flattened
                HyperConnection streams after the last decoder layer.
            embed_input: Tensor of shape [batch, sequence, hidden]: the input embedding of the
                token after each slot, zero where that token does not exist.
            freqs_cis: Tensor of shape [batch, sequence, rotary_dim] with the decoder's own rotary
                values of each slot, cosines then sines on the last axis.
            attention_mask: Optional token mask of shape [batch, sequence].
            padding_mask: Optional bool tensor of shape [batch, sequence], ``True`` on padding.
            cp_context: Optional contiguous CP metadata of the decoder forward.
            **attn_kwargs: The decoder layers' packed attention metadata.

        Returns:
            Tensor of shape [batch, sequence, hidden] for the decoder's ``lm_head``.
        """
        projection_dtype = self.fc_hidden.weight.dtype
        streams = self.fc_hidden(self.hnorm(hidden_states).to(projection_dtype).unflatten(-1, (self.hc_count, -1)))
        embedding = self.fc_embedding(self.enorm(embed_input).to(projection_dtype))
        # The embedding joins every stream with unit weight.
        streams = (streams + embedding.unsqueeze(-2)).flatten(-2).to(hidden_states.dtype)
        streams = super().forward(
            streams,
            freqs_cis=freqs_cis,
            attention_mask=attention_mask,
            padding_mask=padding_mask,
            cp_context=cp_context,
            **attn_kwargs,
        )
        mixed, _ = self.hyper_connection_mixer.mix(streams)
        return mixed

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02) -> None:
        """Initialize the layer for training without a checkpoint.

        Args:
            buffer_device: Device used by the attention and MoE initializers.
            init_std: Standard deviation of the projection weights.
        """
        super().init_weights(buffer_device, init_std=init_std)
        self.enorm.reset_parameters()
        self.hnorm.reset_parameters()
        nn.init.trunc_normal_(self.fc_embedding.weight, mean=0.0, std=init_std)
        nn.init.trunc_normal_(self.fc_hidden.weight, mean=0.0, std=init_std)
        self.hyper_connection_mixer.init_weights(init_std=init_std)


class Qwen3_8_FlashNextMTP(MTPModule):
    """Qwen3.8-Flash-Next MTP head with one :class:`Qwen3_8_FlashNextMTPSublayer`.

    Call it with the decoder's flattened streams, ``embed_inputs=(next_token_embeddings,)``
    and the keyword arguments of :meth:`Qwen3_8_FlashNextMTPSublayer.forward`; it returns a
    one-element list holding the [batch, sequence, hidden] states for ``lm_head``.

    Args:
        config: Qwen3.8-Flash-Next text configuration.
        mtp_config: Enabled runtime MTP configuration with one depth and pattern ``"*"``.
        moe_config: MoE configuration shared with the decoder layers.
        backend: Attention, linear, and expert backend configuration.
        dtype: Parameter dtype of the fusion projections and the mixer.

    Raises:
        ValueError: If the checkpoint's MTP configuration or ``mtp_config`` is unsupported.
    """

    def __init__(
        self,
        config: Qwen3_8_FlashNextTextConfig,
        mtp_config: MTPConfig,
        moe_config: MoEConfig,
        backend: BackendConfig,
        dtype: torch.dtype,
    ) -> None:
        validate_qwen3_8_flash_next_mtp_config(config)
        if mtp_config.num_layers != 1 or mtp_config.layer_pattern != "*":
            raise ValueError(
                "Qwen3.8-Flash-Next MTP runs one depth with one layer (pattern '*'); got "
                f"num_layers={mtp_config.num_layers}, layer_pattern={mtp_config.layer_pattern!r}"
            )

        def build_sublayer(
            *,
            global_idx: int,
            depth: int,
            sublayer_idx: int,
            block_type: str,
            has_fusion: bool,
            has_final_norm: bool,
        ) -> Qwen3_8_FlashNextMTPSublayer:
            del global_idx, depth, sublayer_idx, block_type, has_fusion, has_final_norm
            return Qwen3_8_FlashNextMTPSublayer(config, moe_config, backend, dtype)

        super().__init__(mtp_config, ["*"], build_sublayer)

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02) -> None:
        """Initialize the head for training without a checkpoint.

        Args:
            buffer_device: Device used by the attention and MoE initializers.
            init_std: Standard deviation of the projection weights.
        """
        for layer in self.layers:
            unwrap_checkpoint_wrapper(layer).init_weights(buffer_device, init_std=init_std)


__all__ = [
    "Qwen3_8_FlashNextMTP",
    "Qwen3_8_FlashNextMTPSublayer",
    "next_token_embeddings",
    "validate_qwen3_8_flash_next_mtp_config",
]
