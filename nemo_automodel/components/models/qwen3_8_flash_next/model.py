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

"""Trainable Qwen3.8-Flash-Next conditional-generation model.

This implementation uses the checkpoint's compressed-block QSA router and
FlexAttention or optional SM90 CuTe sparse GQA for CUDA BF16 long-sequence SFT,
with a PyTorch oracle for CPU and numerical parity. Pipeline parallelism splits
the decoder layers into stages that exchange the flattened HyperConnection state
``[batch, sequence, hc_count * hidden]``; the final stage owns the HC mixer and
``lm_head``. Tensor parallelism remains unsupported. Context parallelism uses a
model-owned contiguous sequence shard for QSA, GDN, and PLE, and composes with
sequence packing; it has not been validated together with pipeline parallelism.

``num_nextn_predict_layers=1`` builds the checkpoint's multi-token prediction
(MTP) head for training (:mod:`.mtp`). Under pipeline parallelism the first
stage appends the next-token embeddings to the exchanged HC state and the last
stage, which owns the head, returns ``(logits, mtp_hidden, document_ids)``.

Image inputs are supported for padded ``[batch, sequence]`` batches when the
configuration is not ``language_model_only``: the vision tower's merged features
replace the image placeholder embeddings, the QSA rotary positions become the
three-axis text/image positions, and PLE still hashes the raw token IDs. Video
inputs and image inputs combined with pipeline parallelism are rejected. CP supports
padded images and packed image rows with per-document rotary positions.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from transformers.cache_utils import Cache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from nemo_automodel._transformers.model_capabilities import ModelCapabilities as BaseModelCapabilities
from nemo_automodel.components.distributed.context_parallel.sharder import (
    ContextParallelSharder,
    contiguous_local_indices,
)
from nemo_automodel.components.distributed.cp_vision_frame_shard import maybe_distribute_visual
from nemo_automodel.components.distributed.pipelining.media import next_vlm_media_chunk
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.hf_checkpointing_mixin import HFCheckpointingMixin
from nemo_automodel.components.models.common.lm_head import LMHead, slice_logits_to_keep
from nemo_automodel.components.models.common.mtp import (
    MTPConfig,
    MTPContextParallelInputs,
    prepare_mtp_context_parallel_inputs,
)
from nemo_automodel.components.models.common.packing import PackedMaskType
from nemo_automodel.components.models.common.tie_word_embeddings import (
    TieSupport,
    reject_unsupported_tie_word_embeddings,
)
from nemo_automodel.components.models.common.utils import (
    cast_model_to_dtype,
    generation_config_from_model_config,
    restore_pretrained_generation_config,
)
from nemo_automodel.components.models.qwen3_5_moe.model import Fp32SafeQwen3_5MoeTextRotaryEmbedding
from nemo_automodel.components.models.qwen3_8_flash_next.parallelization import PARALLELIZER
from nemo_automodel.components.moe.fsdp_mixin import MoEFSDPSyncMixin
from nemo_automodel.components.moe.layers import MoEConfig
from nemo_automodel.shared.utils import dtype_from_str as get_dtype

from .config import Qwen3_8_FlashNextConfig, Qwen3_8_FlashNextTextConfig
from .cp import (
    Qwen3_8_FlashNextCPContext,
    packed_boundaries_from_document_ids,
    packed_boundaries_from_seq_lens,
    shard_batch_for_qwen3_8_flash_next_cp,
)
from .engram import (
    QWEN3_8_FLASH_NEXT_FP8_PLE_DTYPE,
    Qwen3_8_FlashNextEngramTableConfig,
    Qwen3_8_FlashNextHostNGramTable,
    Qwen3_8_FlashNextNGramEmbedding,
    Qwen3_8_FlashNextPLELayer,
    qwen3_8_flash_next_ngram_layout,
)
from .layers import Qwen3_8_FlashNextDecoderLayer, Qwen3_8_FlashNextHyperConnection
from .mtp import Qwen3_8_FlashNextMTP, Qwen3_8_FlashNextMTPBatch, next_token_embeddings
from .state_dict_adapter import Qwen3_8_FlashNextStateDictAdapter
from .vision import (
    Qwen3_8_FlashNextVisionModel,
    qwen3_8_flash_next_image_feature_index,
    qwen3_8_flash_next_image_position_ids,
)

# Batch keys that describe packed documents in one physical row.
_PACKED_SEQUENCE_KEYS = (
    "cu_seqlens",
    "cu_seqlens_q",
    "cu_seqlens_kv",
    "cu_seqlens_padded",
    "seq_lens",
    "seq_lens_padded",
    "packed_seq_ids",
    "_packed_seq_ids",
    "indices",
    "max_seqlen",
    "max_seqlen_q",
    "max_seqlen_kv",
)


@dataclass
class Qwen3_8_FlashNextCausalLMOutput(CausalLMOutputWithPast):
    """Causal-LM output with optional per-layer HC states for parity capture.

    Attributes:
        mtp_per_depth_h: With the MTP head in training, a one-element list holding its
            ``[batch, sequence, hidden]`` states for ``lm_head``; slot ``t`` predicts token ``t + 2``.
        mtp_loss_scaling_factor: Weight of the MTP loss, set together with ``mtp_per_depth_h``.
    """

    mtp_per_depth_h: list[torch.Tensor] | None = None
    mtp_loss_scaling_factor: float | None = None


@dataclass
class Qwen3_8_FlashNextTextModelOutput(BaseModelOutputWithPast):
    """Decoder output with the optional MTP tensors.

    Attributes:
        mtp_hidden_states: MTP head output ``[batch, sequence, hidden]`` when the head ran.
        mtp_embed_input: Next-token embeddings ``[batch, sequence, hidden]`` built or received by
            this forward, for the pipeline stage that owns the MTP head.
        mtp_document_ids: int32 ``[batch, sequence]`` packed-document index of every slot (zero for
            an unpacked batch), set when the head ran.
    """

    mtp_hidden_states: torch.Tensor | None = None
    mtp_embed_input: torch.Tensor | None = None
    mtp_document_ids: torch.Tensor | None = None


def _qwen3_8_flash_next_backend(backend: BackendConfig | None = None) -> BackendConfig:
    """Return a typed backend with the model's unfused rotary path."""
    resolved = copy.copy(backend) if backend is not None else BackendConfig()
    resolved.rope_fusion = False
    resolved.cp_query_layout = "contiguous"  # QSA always slices consecutive tokens.
    return resolved


def _resolve_model_dtype(config: Qwen3_8_FlashNextTextConfig) -> torch.dtype:
    value = getattr(config, "dtype", None)
    if value is None:
        value = getattr(config, "torch_dtype", None)
    return get_dtype(value, torch.bfloat16)


class Qwen3_8_FlashNextTextModelBackend(nn.Module):
    """Qwen3.8-Flash-Next text decoder with four HC streams and one PLE layer.

    Args:
        config: Text architecture configuration.
        backend: Native attention, linear, and MoE backend configuration.
        moe_config: Optional native MoE configuration override.
        moe_overrides: Optional fields merged into the default MoE config.
        engram_process_group: Explicit group that owns contiguous PLE table
            row shards. When omitted in a distributed run the table binds the
            FSDP (data/context shard) mesh of the pipeline stage that holds it
            during parallelization, so the owner group is the stage's EP/FSDP
            group rather than the world. Only the MoE parallelizer binds it,
            so PLE layers require ``ep_size > 1``.
            Unused for an FP8 table.
        engram_table_config: Optional tiny-table override for unit tests. The
            table shape otherwise follows the configuration: ``[320001536, 160]``
            for Qwen3.8-Flash-Next and ``[160003584, 128]`` for Qwen4-35B-A3B.
        engram_host_dir: Node-local directory for the shared FP8 PLE table
            file when ``config.ple_embedding_dtype`` is ``"float8_e4m3fn"``.
            Such a table is frozen and lives in host memory, one copy per node.
            The job chooses the directory and removes the 47.7 GiB file after
            its last reader ends; loading an FP8 checkpoint without it raises.
            Async checkpoint staging can copy the full table per rank.

    Tensor layout:
        Token embeddings start as ``[batch, sequence, hidden_size]``. Decoder
        layers retain flattened HC state
        ``[batch, sequence, hc_count * hidden_size]``. The final learned HC read
        collapses it back to ``[batch, sequence, hidden_size]``.
    """

    # Set to True by the MoE parallelizer when context parallelism is enabled.
    _cp_enabled: bool = False

    def __init__(
        self,
        config: Qwen3_8_FlashNextTextConfig,
        backend: BackendConfig,
        *,
        moe_config: MoEConfig | None = None,
        moe_overrides: dict[str, Any] | None = None,
        engram_process_group: dist.ProcessGroup | None = None,
        engram_table_config: Qwen3_8_FlashNextEngramTableConfig | None = None,
        engram_host_dir: str | None = None,
    ) -> None:
        super().__init__()
        if moe_config is not None and moe_overrides is not None:
            raise ValueError("Cannot pass both moe_config and moe_overrides")
        if len(config.ple_layer_ids) > 1:
            raise NotImplementedError(
                f"This checkpoint contract supports one PLE table; got ple_layer_ids={config.ple_layer_ids}"
            )
        self.config = config
        self.backend = backend
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.model_dtype = _resolve_model_dtype(config)

        moe_defaults: dict[str, Any] = {
            "dim": config.hidden_size,
            "inter_dim": config.hidden_size,
            "moe_inter_dim": config.moe_intermediate_size,
            "n_routed_experts": config.num_experts,
            "n_shared_experts": 1,
            "n_activated_experts": config.num_experts_per_tok,
            "n_expert_groups": 0,
            "n_limited_groups": 0,
            "train_gate": True,
            "gate_bias_update_factor": 0.0,
            "score_func": "softmax",
            "route_scale": 1.0,
            "aux_loss_coeff": config.router_aux_loss_coef,
            "norm_topk_prob": config.norm_topk_prob,
            "expert_bias": False,
            "router_bias": False,
            "expert_activation": "swiglu",
            "softmax_before_topk": True,
            "shared_expert_gate": True,
            "shared_expert_inter_dim": config.shared_expert_intermediate_size,
            "dtype": self.model_dtype,
        }
        if moe_overrides:
            moe_defaults.update(moe_overrides)
        self.moe_config = moe_config or MoEConfig(**moe_defaults)

        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
            padding_idx=config.pad_token_id,
            dtype=self.model_dtype,
        )
        self.layers = nn.ModuleDict()
        for layer_idx in range(config.num_hidden_layers):
            ple = None
            if (layer_idx + 1) in config.ple_layer_ids:
                ngram_heads = (config.ngram_size - 1) * config.heads_per_ngram
                if config.ple_embed_dim % ngram_heads != 0:
                    raise ValueError(
                        "ple_embed_dim must divide evenly over all n-gram heads; "
                        f"got {config.ple_embed_dim} and {ngram_heads} heads"
                    )
                head_vocab_sizes, head_offsets, padded_rows = qwen3_8_flash_next_ngram_layout(
                    config.ngram_vocab_size_base, ngram_heads, config.make_ngram_vocab_size_divisible_by
                )
                table_config = engram_table_config or Qwen3_8_FlashNextEngramTableConfig(
                    num_embeddings=padded_rows,
                    embedding_dim=config.ple_embed_dim // ngram_heads,
                    initializer_range=config.initializer_range,
                )
                if config.ple_embedding_dtype == QWEN3_8_FLASH_NEXT_FP8_PLE_DTYPE:
                    # Frozen FP8 rows with a global scale, one host copy per node;
                    # the state-dict adapter loads it from the checkpoint.
                    table = Qwen3_8_FlashNextHostNGramTable(
                        num_embeddings=table_config.num_embeddings,
                        embedding_dim=table_config.embedding_dim,
                        host_dir=engram_host_dir,
                    )
                else:
                    distributed = dist.is_available() and dist.is_initialized()
                    if engram_process_group is None and not distributed and engram_table_config is None:
                        raise RuntimeError(
                            "The released Qwen3.8-Flash-Next PLE table must be constructed after "
                            "torch.distributed initialization so its rows are owner-sharded. "
                            "Pass an explicit tiny engram_table_config only for a single-rank test."
                        )
                    table = table_config.build(
                        process_group=engram_process_group,
                        dtype=self.model_dtype,
                        # The owner group is the FSDP mesh of the pipeline stage that
                        # holds this layer; the parallelizer binds it.
                        bind_owner_group_later=engram_process_group is None and distributed,
                    )
                ple_embedding = Qwen3_8_FlashNextNGramEmbedding(
                    table,
                    ngram_size=config.ngram_size,
                    heads_per_ngram=config.heads_per_ngram,
                    eos_token_id=config.eos_token_id,
                    ngram_heads_vocab_sizes=head_vocab_sizes,
                    ngram_heads_offsets=head_offsets,
                )
                ple = Qwen3_8_FlashNextPLELayer(
                    ple_embedding,
                    hidden_size=config.hidden_size,
                    hc_count=config.hc_count,
                    ple_embed_dim=config.ple_embed_dim,
                    conv_kernel_size=config.ple_conv_kernel_size,
                    rms_norm_eps=config.rms_norm_eps,
                    backend=backend,
                    dtype=self.model_dtype,
                )
            self.layers[str(layer_idx)] = Qwen3_8_FlashNextDecoderLayer(
                layer_idx,
                config,
                self.moe_config,
                backend,
                ple=ple,
            )

        self.hyper_connection_mixer = Qwen3_8_FlashNextHyperConnection(
            hidden_size=config.hidden_size,
            hc_count=config.hc_count,
            lowrank_size=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            backend=backend,
            use_combine=False,
            dtype=self.model_dtype,
        )
        self.rotary_emb = Fp32SafeQwen3_5MoeTextRotaryEmbedding(config=config)

    def get_input_embeddings(self) -> nn.Module:
        """Return the raw-token embedding table."""
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        """Replace the raw-token embedding table.

        Args:
            value: Module mapping ``[batch, sequence]`` IDs to
                ``[batch, sequence, hidden_size]`` embeddings.
        """
        self.embed_tokens = value

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool | None = None,
        mtp: Qwen3_8_FlashNextMTP | None = None,
        mtp_embed_input: torch.Tensor | None = None,
        build_mtp_embed_input: bool = False,
        _qwen3_8_flash_next_cp_context: Qwen3_8_FlashNextCPContext | None = None,
        **attn_kwargs: Any,
    ) -> Qwen3_8_FlashNextTextModelOutput:
        """Run the HC decoder and final HC mixer.

        Args:
            input_ids: Raw tokenizer IDs of shape ``[batch, sequence]``. They
                remain required when ``inputs_embeds`` is supplied and this
                stage holds the PLE layer, because PLE hashes the raw IDs.
            inputs_embeds: Optional precomputed token/vision embeddings of shape
                ``[batch, sequence, hidden_size]``, or on a non-first pipeline
                stage the incoming flattened HC state of shape
                ``[batch, sequence, hc_count * hidden_size]``.
            attention_mask: Optional mask of shape ``[batch, sequence]`` or a
                backend-specific attention mask.
            position_ids: Optional positions of shape ``[batch, sequence]`` or
                ``[axes, batch, sequence]``.
            padding_mask: Optional mask ``[batch, sequence]`` where ``True`` is padding.
            past_key_values: KV/SSM cache; unsupported by this training backend.
            use_cache: Cache request; ``True`` is unsupported.
            output_hidden_states: Include embedding, per-layer HC, and final
                collapsed states for parity diagnostics.
            mtp: MTP head to run on the HC streams that enter the final mixer, on the
                stage that holds the last decoder layer.
            mtp_embed_input: Next-token embeddings ``[batch, sequence, hidden_size]``
                received from an earlier pipeline stage.
            build_mtp_embed_input: Build the next-token embeddings from this stage's
                input embeddings; requires the stage that embeds the tokens.
            _qwen3_8_flash_next_cp_context: Internal contiguous CP metadata. Its replicated
                raw-ID and padding tensors have shape ``[batch,
                global_sequence]``; model activations remain local
                ``[batch, sequence, hidden]`` tensors.
            **attn_kwargs: Attention backend metadata.

        Returns:
            A decoder output whose ``last_hidden_state`` has shape
            ``[batch, sequence, hidden_size]``, or the flattened HC state
            ``[batch, sequence, hc_count * hidden_size]`` on a pipeline stage
            without the final HC mixer. ``mtp_embed_input`` and, when ``mtp``
            ran, ``mtp_hidden_states`` have shape ``[batch, sequence,
            hidden_size]`` and ``mtp_document_ids`` is int32 ``[batch, sequence]``.
        """
        if past_key_values is not None or use_cache:
            raise NotImplementedError("Qwen3.8-Flash-Next training does not support recurrent or KV caches")
        loader_seq_lens = attn_kwargs.pop("seq_lens", None)
        loader_seq_lens_padded = attn_kwargs.pop("seq_lens_padded", None)
        document_ids = attn_kwargs.pop("_packed_seq_ids", None)
        packed_reference = input_ids if input_ids is not None else inputs_embeds
        if loader_seq_lens is not None and document_ids is not None:
            raise ValueError("Qwen3.8-Flash-Next takes packed documents as seq_lens or _packed_seq_ids, not both")
        if loader_seq_lens is not None and attn_kwargs.get("cu_seqlens") is None:
            if packed_reference is None:
                raise ValueError("packed seq_lens require input_ids or inputs_embeds for the physical row length")
            attn_kwargs["cu_seqlens"] = packed_boundaries_from_seq_lens(
                loader_seq_lens,
                seq_lens_padded=loader_seq_lens_padded,
                total_tokens=packed_reference.shape[1],
            )
        if document_ids is not None:
            if attn_kwargs.get("cu_seqlens") is not None:
                raise ValueError("Qwen3.8-Flash-Next takes packed documents as _packed_seq_ids or cu_seqlens, not both")
            if packed_reference is None:
                raise ValueError("_packed_seq_ids require input_ids or inputs_embeds")
            if document_ids.ndim == 2 and document_ids.shape != packed_reference.shape[:2]:
                raise ValueError(
                    f"_packed_seq_ids of shape {tuple(document_ids.shape)} do not match the batch "
                    f"{tuple(packed_reference.shape[:2])}"
                )
            packed_boundaries = packed_boundaries_from_document_ids(document_ids)
            if packed_boundaries is not None:
                attn_kwargs["cu_seqlens"] = packed_boundaries.to(packed_reference.device)
                # The collater's masks restate the document IDs. A packed row takes its boundaries
                # from the IDs alone, and its tail padding is a segment of its own.
                attention_mask = None
                padding_mask = None
        # Any other packing key would be dropped and its batch read as unpacked rows.
        unsupported_packing_keys = [
            key for key in _PACKED_SEQUENCE_KEYS if key != "cu_seqlens" and attn_kwargs.get(key) is not None
        ]
        if unsupported_packing_keys or (
            attn_kwargs.pop("qkv_format", None) == "thd" and attn_kwargs.get("cu_seqlens") is None
        ):
            raise NotImplementedError(
                "Qwen3.8-Flash-Next takes packed documents as seq_lens, _packed_seq_ids or cu_seqlens; "
                f"got {unsupported_packing_keys or 'qkv_format=thd'} without them"
            )
        if self._cp_enabled and _qwen3_8_flash_next_cp_context is None:
            raise RuntimeError(
                "Qwen3.8-Flash-Next context parallelism is enabled, but the model-owned contiguous batch context is missing"
            )
        if _qwen3_8_flash_next_cp_context is not None:
            if attn_kwargs.get("qkv_format") == "thd" or any(
                attn_kwargs.get(key) is not None for key in _PACKED_SEQUENCE_KEYS
            ):
                raise NotImplementedError(
                    "Qwen3.8-Flash-Next packed context parallelism requires document boundaries to be normalized "
                    "into the model-owned CP context by its batch sharder"
                )
            if attention_mask is not None and attention_mask.ndim != 2:
                raise NotImplementedError(
                    "Qwen3.8-Flash-Next context parallelism requires a non-packed [batch, local_sequence] attention mask"
                )
        mtp_following_embeds = None
        if input_ids is None:
            if any(layer.ple is not None for layer in self.layers.values()):
                raise ValueError("input_ids are required because Qwen3.8-Flash-Next PLE hashes raw token IDs")
            if inputs_embeds is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided")
        if inputs_embeds is None:
            if self.embed_tokens is None:
                raise ValueError("inputs_embeds must be provided for pipeline stages without embed_tokens")
            if build_mtp_embed_input and _qwen3_8_flash_next_cp_context is not None:
                # The token after this shard lives on the next rank; its raw ID is replicated. It joins
                # this rank's lookup so that every rank calls the FSDP-sharded table once: a second call
                # on all ranks but the last would leave their all-gathers unmatched. The last rank repeats
                # its final token, whose slot is masked as the end of the row.
                cp_context = _qwen3_8_flash_next_cp_context
                following = min(
                    cp_context.local_sequence_start + input_ids.shape[1], cp_context.global_sequence_length - 1
                )
                following_ids = cp_context.global_input_ids[:, following : following + 1].to(input_ids.dtype)
                inputs_embeds, mtp_following_embeds = self.embed_tokens(
                    torch.cat((input_ids, following_ids), dim=1)
                ).split([input_ids.shape[1], 1], dim=1)
            else:
                inputs_embeds = self.embed_tokens(input_ids)
        elif build_mtp_embed_input and self.embed_tokens is None:
            raise ValueError("The MTP next-token embeddings are built on the stage that owns embed_tokens")
        if input_ids is None:
            input_ids = torch.zeros(inputs_embeds.shape[:2], dtype=torch.long, device=inputs_embeds.device)

        batch_size, sequence_length, _ = inputs_embeds.shape
        if _qwen3_8_flash_next_cp_context is not None:
            if sequence_length != _qwen3_8_flash_next_cp_context.local_sequence_length:
                raise ValueError(
                    "Qwen3.8-Flash-Next local input length disagrees with its CP context; "
                    f"got local={sequence_length}, context={_qwen3_8_flash_next_cp_context.local_sequence_length}"
                )
            if position_ids is None:
                raise ValueError(
                    "Qwen3.8-Flash-Next context parallelism requires global position_ids from its batch sharder"
                )
            # The batch sharder builds the three-axis text/image positions on whole rows and slices them
            # with the sequence, so this rank holds the mRoPE positions of its own tokens. The rotary
            # embedding is applied per token and the GDN context-parallel core ignores position_ids, so
            # genuinely multi-axis positions are as valid here as they are without context parallelism.
        if position_ids is None:
            positions = torch.arange(sequence_length, device=inputs_embeds.device)
            position_ids = positions.view(1, 1, -1).expand(3, batch_size, -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        elif position_ids.ndim == 3 and position_ids.shape[0] == 4:
            position_ids = position_ids[1:]

        if padding_mask is None and attention_mask is not None and attention_mask.ndim <= 2:
            padding_mask = attention_mask.bool().logical_not()

        cos, sin = self.rotary_emb(inputs_embeds, position_ids)
        rotary_width = cos.shape[-1] // 2
        freqs_cis = torch.cat((cos[..., :rotary_width], sin[..., :rotary_width]), dim=-1)

        if build_mtp_embed_input:
            mtp_embed_input = next_token_embeddings(
                inputs_embeds,
                following_embeds=mtp_following_embeds,
                padding_mask=padding_mask,
                cu_seqlens=attn_kwargs.get("cu_seqlens"),
                cp_context=_qwen3_8_flash_next_cp_context,
            )

        hidden_states = inputs_embeds
        captured_states: list[torch.Tensor] | None = [hidden_states] if output_hidden_states else None
        for layer in self.layers.values():
            hidden_states = layer(
                hidden_states,
                input_ids=input_ids,
                freqs_cis=freqs_cis,
                attention_mask=attention_mask,
                padding_mask=padding_mask,
                position_ids=position_ids,
                cp_context=_qwen3_8_flash_next_cp_context,
                **attn_kwargs,
            )
            if captured_states is not None:
                captured_states.append(hidden_states)

        mtp_hidden_states = None
        mtp_document_ids = None
        if mtp is not None:
            if mtp_embed_input is None:
                raise ValueError("The Qwen3.8-Flash-Next MTP head requires the next-token embeddings")
            # The head reads the streams that enter the final mixer, at the decoder's own positions.
            (mtp_hidden_states,) = mtp(
                hidden_states,
                embed_inputs=(mtp_embed_input,),
                freqs_cis=freqs_cis,
                attention_mask=attention_mask,
                padding_mask=padding_mask,
                cp_context=_qwen3_8_flash_next_cp_context,
                **attn_kwargs,
            )
            mtp_document_ids = torch.zeros(batch_size, sequence_length, dtype=torch.int32, device=hidden_states.device)
            packed_cu_seqlens = attn_kwargs.get("cu_seqlens")
            if packed_cu_seqlens is not None and _qwen3_8_flash_next_cp_context is None:
                boundaries = packed_cu_seqlens.reshape(-1).to(device=hidden_states.device, dtype=torch.long)
                positions = torch.arange(sequence_length, device=hidden_states.device)
                mtp_document_ids = torch.searchsorted(boundaries[1:], positions, right=True).to(torch.int32)[None]

        # A non-final pipeline stage has no mixer and hands the flattened HC
        # state to the next stage unchanged.
        if self.hyper_connection_mixer is not None:
            hidden_states, _ = self.hyper_connection_mixer.mix(hidden_states)
            if captured_states is not None:
                captured_states.append(hidden_states)
        return Qwen3_8_FlashNextTextModelOutput(
            last_hidden_state=hidden_states,
            past_key_values=None,
            hidden_states=tuple(captured_states) if captured_states is not None else None,
            mtp_hidden_states=mtp_hidden_states,
            mtp_embed_input=mtp_embed_input,
            mtp_document_ids=mtp_document_ids,
        )

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device) -> None:
        """Initialize decoder weights for training from scratch.

        Args:
            buffer_device: Device used by layer initializers.
        """
        # A pipeline stage owns only a subset of these modules; the rest are None.
        if self.embed_tokens is not None:
            nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=self.config.initializer_range)
        for layer in self.layers.values():
            layer.init_weights(buffer_device, init_std=self.config.initializer_range)
            if layer.ple is not None:
                table = layer.ple.ple_embedding.ngram_embedding
                # The frozen FP8 table has no initializer: only a checkpoint fills it.
                if not isinstance(table, Qwen3_8_FlashNextHostNGramTable):
                    table.reset_parameters()
                layer.ple.init_weights(self.config.initializer_range)
        if self.hyper_connection_mixer is not None:
            self.hyper_connection_mixer.init_weights(init_std=self.config.initializer_range)


class Qwen3_8_FlashNextModel(nn.Module):
    """Qwen3.8-Flash-Next decoder with its optional vision tower.

    ``visual`` is ``None`` when ``config.language_model_only`` is set; such a
    model accepts text only.
    """

    def __init__(
        self,
        config: Qwen3_8_FlashNextConfig,
        backend: BackendConfig,
        *,
        moe_config: MoEConfig | None = None,
        moe_overrides: dict[str, Any] | None = None,
        engram_process_group: dist.ProcessGroup | None = None,
        engram_table_config: Qwen3_8_FlashNextEngramTableConfig | None = None,
        engram_host_dir: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        if not config.language_model_only and "mrope_section" not in config.text_config.rope_parameters:
            # Image tokens have different positions per axis, so the axis each rotary slot reads
            # must come from the checkpoint and not from a default.
            raise ValueError("Qwen3.8-Flash-Next image input requires text_config.rope_parameters.mrope_section")
        self.visual = (
            None
            if config.language_model_only
            else Qwen3_8_FlashNextVisionModel(config.vision_config).to(_resolve_model_dtype(config.text_config))
        )
        self.language_model = Qwen3_8_FlashNextTextModelBackend(
            config.text_config,
            backend,
            moe_config=moe_config,
            moe_overrides=moe_overrides,
            engram_process_group=engram_process_group,
            engram_table_config=engram_table_config,
            engram_host_dir=engram_host_dir,
        )

    def embed_image_text(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        image_feature_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embed token IDs and write the image features over the image placeholders.

        Args:
            input_ids: Raw token IDs of shape ``[batch, sequence]``. Every image
                occupies a run of ``config.image_token_id`` placeholders.
            pixel_values: Flattened image patches of shape ``[patches,
                in_channels * temporal_patch_size * patch_size * patch_size]``,
                concatenated over all images in order of appearance.
            image_grid_thw: Integer tensor ``[images, 3]`` with each image's
                unmerged (frames, height, width) patch counts.
            image_feature_index: Optional long tensor ``[batch, sequence]`` from
                :func:`qwen3_8_flash_next_image_feature_index`, holding the feature index at an
                image placeholder and -1 elsewhere. Under context parallelism this is the rank's
                slice of the numbering made on the whole rows. ``None`` numbers the placeholders
                of ``input_ids`` here, which is only correct for whole rows.

        Returns:
            Embeddings of shape ``[batch, sequence, hidden_size]``. Placeholder
            positions hold the merged image features in row-major placeholder
            order; every other position holds its token embedding.

        Raises:
            ValueError: If the number of placeholders differs from the number of
                merged image features.
        """
        if bool((image_grid_thw[:, 0] != 1).any()):
            raise NotImplementedError(
                f"Qwen3.8-Flash-Next image grids have one frame; got image_grid_thw={image_grid_thw.tolist()}"
            )
        inputs_embeds = self.language_model.embed_tokens(input_ids)
        # Frame sharding gathers merged features in the original image order, so the
        # same global feature indices work with either replicated or sharded encoding.
        image_embeds = maybe_distribute_visual(
            self.visual, pixel_values.type(self.visual.dtype), image_grid_thw
        ).pooler_output
        image_embeds = image_embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        if image_feature_index is None:
            image_feature_index = qwen3_8_flash_next_image_feature_index(
                input_ids,
                image_grid_thw,
                image_token_id=self.config.image_token_id,
                spatial_merge_size=self.config.vision_config.spatial_merge_size,
            )
            placeholders = int((image_feature_index >= 0).sum())
            if placeholders != image_embeds.shape[0]:
                raise ValueError(
                    f"input_ids hold {placeholders} image placeholder tokens but the images produce "
                    f"{image_embeds.shape[0]} features"
                )
        # The numbering addresses the features of every image, so a sliced index reads the
        # features of this rank's own placeholders out of the same global tensor.
        placeholder_mask = image_feature_index >= 0
        return inputs_embeds.masked_scatter(
            placeholder_mask.unsqueeze(-1), image_embeds[image_feature_index[placeholder_mask]]
        )

    def get_rope_index(
        self,
        input_ids: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
        image_grid_thw: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the three-axis rotary positions of image-text rows.

        The multimodal packer calls this for every document before packing, so each document of a
        packed row keeps the positions it has alone.

        Args:
            input_ids: Raw token IDs of shape ``[batch, sequence]``.
            mm_token_type_ids: Integer tensor ``[batch, sequence]``, 0 for text and 1 for image
                placeholders.
            image_grid_thw: Integer tensor ``[images, 3]`` with each image's unmerged (frames,
                height, width) patch counts, or ``None`` for rows without images.
            attention_mask: Optional tensor ``[batch, sequence]``; nonzero marks a real token.

        Returns:
            Long positions ``[3, batch, sequence]`` ordered (temporal, height, width), and long
            ``[batch, 1]`` offsets between each row's next free position and its token count.
        """
        if image_grid_thw is None:
            image_grid_thw = input_ids.new_zeros((0, 3))
        position_ids = qwen3_8_flash_next_image_position_ids(
            mm_token_type_ids,
            image_grid_thw,
            attention_mask,
            spatial_merge_size=self.config.vision_config.spatial_merge_size,
        )
        tokens = input_ids.shape[1] if attention_mask is None else attention_mask.bool().sum(dim=1)
        return position_ids, (position_ids.amax(dim=(0, 2)) + 1 - tokens).unsqueeze(1)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        image_feature_index: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        output_hidden_states: bool | None = None,
        _qwen3_8_flash_next_cp_context: Qwen3_8_FlashNextCPContext | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        """Run the Qwen3.8-Flash-Next decoder on text or image-text input.

        Args:
            input_ids: Raw IDs of shape ``[batch, sequence]``; required on the
                stage that holds the PLE layer and for image input. PLE hashes
                them unchanged, image placeholders included.
            attention_mask: Optional token-validity mask of shape
                ``[batch, sequence]`` or backend-specific attention mask.
            position_ids: Optional positions of shape ``[batch, sequence]`` or
                ``[axes, batch, sequence]``. When omitted with image input they
                are the three-axis text/image positions ``[3, batch, sequence]``.
            inputs_embeds: Optional embeddings of shape
                ``[batch, sequence, hidden_size]``, or the incoming HC state
                ``[batch, sequence, hc_count * hidden_size]`` on a non-first
                pipeline stage. Not accepted together with ``pixel_values``.
            pixel_values: Optional flattened image patches of shape ``[patches,
                in_channels * temporal_patch_size * patch_size * patch_size]``.
            image_grid_thw: Integer tensor ``[images, 3]`` with each image's
                unmerged (frames, height, width) patch counts; required with
                ``pixel_values``.
            mm_token_type_ids: Optional integer tensor ``[batch, sequence]``, 0
                for text and 1 for image placeholders. It is read only with
                ``pixel_values``; when omitted there, it is derived from the
                image placeholder IDs.
            image_feature_index: Optional ``torch.int64`` tensor of shape ``[batch, local_sequence]``.
                The CP sharder slices it contiguously along the sequence with the tokens. Image placeholders
                store global row indices into the merged features across documents. Text and padding hold -1.
            past_key_values: Cache state; unsupported for training.
            output_hidden_states: Capture decoder HC states.
            _qwen3_8_flash_next_cp_context: Internal contiguous CP metadata with replicated
                raw-ID/padding tensors of shape ``[batch, global_sequence]``.
            **kwargs: Text-attention backend arguments.

        Returns:
            Base-model output whose final text states have shape
            ``[batch, sequence, hidden_size]``, or
            ``[batch, sequence, hc_count * hidden_size]`` on a non-final
            pipeline stage.
        """
        if pixel_values is not None:
            if self.visual is None:
                raise ValueError(
                    "This Qwen3.8-Flash-Next model was built with language_model_only=True and has no vision "
                    "tower; build it with language_model_only=False to pass pixel_values"
                )
            if input_ids is None or inputs_embeds is not None or image_grid_thw is None:
                raise ValueError(
                    "Qwen3.8-Flash-Next image input requires input_ids and image_grid_thw, and no inputs_embeds"
                )
            inputs_embeds = self.embed_image_text(input_ids, pixel_values, image_grid_thw, image_feature_index)
            packed = any(kwargs.get(key) is not None for key in ("seq_lens", "_packed_seq_ids", "cu_seqlens"))
            if packed and (position_ids is None or position_ids.ndim != 3):
                # Positions built here run over the whole row; a packed document needs its own.
                raise ValueError(
                    "Qwen3.8-Flash-Next packed image rows require three-axis position_ids [3, batch, sequence] "
                    "built per document by the packer (get_rope_index)"
                )
            if position_ids is None:
                if mm_token_type_ids is None:
                    mm_token_type_ids = (input_ids == self.config.image_token_id).long()
                position_ids, _ = self.get_rope_index(input_ids, mm_token_type_ids, image_grid_thw, attention_mask)
        return self.language_model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            output_hidden_states=output_hidden_states,
            _qwen3_8_flash_next_cp_context=_qwen3_8_flash_next_cp_context,
            **kwargs,
        )


class Qwen3_8_FlashNextForConditionalGeneration(HFCheckpointingMixin, nn.Module, MoEFSDPSyncMixin):
    """Trainable Qwen3.8-Flash-Next causal-LM wrapper for text and image-text input.

    ``config.language_model_only`` builds the decoder alone; otherwise
    ``model.visual`` holds the vision tower and padded image-text batches are
    accepted, also as packed rows of documents (no video, and no images under PP).

    ``num_nextn_predict_layers=1`` adds the checkpoint's MTP head as ``mtp`` and,
    in training, returns its states in ``mtp_per_depth_h`` for the auxiliary
    MTP loss. The default ``0`` builds no head and ignores ``mtp.*`` weights.
    """

    tie_word_embeddings_support: TieSupport = TieSupport.UNTIED_ONLY
    _keep_in_fp32_modules_strict = ["_fp32_params"]
    # Rotary frequency buffers of the language model and the vision tower.
    # ``cast_frozen_modules_to_compute_dtype`` skips buffers whose names match,
    # so a frozen tower (or a fully frozen model) keeps the exact FP32 values
    # instead of their BF16 rounding.
    _keep_in_fp32_modules = ["rotary_emb", "rotary_pos_emb"]
    _owns_cp_attention = True
    # The batched collaters hand packed documents over as document IDs.
    packed_mask_type: PackedMaskType = "document_ids"
    # Packed training and packed CP are owned by the model's
    # route-indexed QSA path for the listed CUDA backends.
    _packed_cp_attn_backends = ("flex", "fa4", "triton")
    # Pipeline stages run this forward unchanged: a later stage receives the
    # flattened HC state in place of token IDs and routes it as inputs_embeds.
    _pp_keep_self_forward: bool = True
    # Set to True by the MoE parallelizer when context parallelism is enabled.
    _cp_enabled: bool = False
    parallelizer = PARALLELIZER

    @dataclass(frozen=True)
    class ModelCapabilities(BaseModelCapabilities):
        """Validated distributed features for the QSA sparse-SFT path."""

        supports_tp: bool = False
        supports_cp: bool = True
        supports_pp: bool = True
        supports_ep: bool = True
        supports_mtp_cp: bool = True
        supports_cp_vision_frame_sharding: bool = True
        supports_packed_mrope_cp: bool = True
        cp_padding: Literal["per_pack"] = "per_pack"
        cp_sharder_pads_tail: bool = True  # QSA aligns each rank to its compression ratio.

    @classmethod
    def from_config(
        cls,
        config: Qwen3_8_FlashNextConfig,
        moe_config: MoEConfig | None = None,
        backend: BackendConfig | None = None,
        **kwargs: Any,
    ) -> Qwen3_8_FlashNextForConditionalGeneration:
        """Construct from a parsed Qwen3.8-Flash-Next configuration."""
        return cls(config, moe_config=moe_config, backend=backend, **kwargs)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        *model_args: Any,
        **kwargs: Any,
    ) -> Qwen3_8_FlashNextForConditionalGeneration:
        """Construct architecture from a local/HF config before checkpoint load."""
        config = Qwen3_8_FlashNextConfig.from_pretrained(pretrained_model_name_or_path)
        # The state-dict adapter reads the FP8 PLE table from the directory that the checkpointer
        # loads the base weights from; it uses this path only when no such directory was named.
        config.name_or_path = pretrained_model_name_or_path
        model = cls.from_config(config, *model_args, **kwargs)
        restore_pretrained_generation_config(model, pretrained_model_name_or_path)
        return model

    def __init__(
        self,
        config: Qwen3_8_FlashNextConfig,
        moe_config: MoEConfig | None = None,
        backend: BackendConfig | None = None,
        *,
        engram_process_group: dist.ProcessGroup | None = None,
        engram_table_config: Qwen3_8_FlashNextEngramTableConfig | None = None,
        engram_host_dir: str | None = None,
        logits_dtype: torch.dtype | None = None,
        moe_overrides: dict[str, Any] | None = None,
        num_nextn_predict_layers: int = 0,
        mtp_loss_scaling_factor: float = 0.1,
    ) -> None:
        reject_unsupported_tie_word_embeddings(type(self), config)
        if num_nextn_predict_layers not in (0, 1):
            raise ValueError(
                "Qwen3.8-Flash-Next supports num_nextn_predict_layers=0 (no MTP head) or 1 "
                f"(the checkpoint's MTP head); got {num_nextn_predict_layers}"
            )
        super().__init__()
        self.config = config
        self.backend = _qwen3_8_flash_next_backend(backend)
        self.model = Qwen3_8_FlashNextModel(
            config,
            self.backend,
            moe_config=moe_config,
            moe_overrides=moe_overrides,
            engram_process_group=engram_process_group,
            engram_table_config=engram_table_config,
            engram_host_dir=engram_host_dir,
        )
        dtype = _resolve_model_dtype(config.text_config)
        self.lm_head = LMHead(
            config.text_config.hidden_size, config.text_config.vocab_size, dtype=dtype, logits_dtype=logits_dtype
        )
        self.vocab_size = config.text_config.vocab_size
        self.pad_token_id = config.text_config.pad_token_id if config.text_config.pad_token_id is not None else -1
        self.moe_config = self.model.language_model.moe_config
        self.mtp_config = MTPConfig(
            num_layers=num_nextn_predict_layers,
            layer_pattern="*" if num_nextn_predict_layers else "",
            loss_scaling_factor=mtp_loss_scaling_factor,
        )
        self.mtp = (
            Qwen3_8_FlashNextMTP(config.text_config, self.mtp_config, self.moe_config, self.backend, dtype)
            if self.mtp_config.enabled
            else None
        )

        # Match PreTrainedModel behavior so consolidated HF exports preserve
        # generation defaults even for this native nn.Module implementation.
        self.generation_config = generation_config_from_model_config(config)

        keep_fp32 = list(getattr(self, "_keep_in_fp32_modules", None) or [])
        if "_fp32_params" not in keep_fp32:
            keep_fp32.append("_fp32_params")
        self._keep_in_fp32_modules = keep_fp32

        if self.backend.enable_hf_state_dict_adapter:
            if len(config.text_config.ple_layer_ids) != 1:
                raise ValueError(
                    "Qwen3.8-Flash-Next checkpoint loading requires exactly one PLE layer; "
                    f"got ple_layer_ids={config.text_config.ple_layer_ids}"
                )
            ple_idx = int(config.text_config.ple_layer_ids[0]) - 1
            ple = self.model.language_model.layers[str(ple_idx)].ple
            if ple is None:
                raise RuntimeError(f"Configured PLE layer {ple_idx} was not constructed")
            self.state_dict_adapter = Qwen3_8_FlashNextStateDictAdapter(
                config.text_config,
                self.moe_config,
                self.backend,
                ple.ple_embedding.ngram_embedding,
                dtype=dtype,
                pretrained_model_name_or_path=getattr(config, "_name_or_path", None)
                or getattr(config, "name_or_path", None),
                load_mtp=self.mtp_config.enabled,
            )

    def get_input_embeddings(self) -> nn.Module:
        """Return the text token embedding module."""
        return self.model.language_model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        """Replace the text token embedding module."""
        self.model.language_model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        """Return the untied LM projection."""
        return self.lm_head

    def set_output_embeddings(self, value: nn.Module) -> None:
        """Replace the untied LM projection."""
        self.lm_head = value

    def _nemo_prepare_model_owned_dtensors(self, fsdp_mesh: DeviceMesh) -> set[nn.Parameter]:
        """Convert PLE owner shards to global DTensors before FSDP wrapping.

        Under pipeline parallelism this runs per stage on that stage's mesh,
        after the stage split, so only the stage that holds the PLE layer binds
        and shards the table.

        Args:
            fsdp_mesh: Flattened data/context shard mesh of this pipeline
                stage. A pending table binds its group as the owner group; an
                explicitly bound table requires the identical rank order.

        Returns:
            The exact registered parameter identities that FSDP must ignore
            because the model consumes their local shards directly. A frozen
            FP8 host table is not a parameter and adds nothing.
        """
        parameters: set[nn.Parameter] = set()
        for layer in self.model.language_model.layers.values():
            if layer.ple is None:
                continue
            table = layer.ple.ple_embedding.ngram_embedding
            if isinstance(table, Qwen3_8_FlashNextHostNGramTable):
                continue
            parameter = table.parallelize_weight(fsdp_mesh)
            if id(parameter) not in {id(registered) for registered in self.parameters()}:
                raise RuntimeError("The parallelized Engram DTensor is not registered on the Qwen3.8-Flash-Next model")
            parameters.add(parameter)
        return parameters

    def customize_pipeline_stage_modules(
        self,
        module_names_per_stage: list[list[str]],
        *,
        layers_prefix: str,
        text_model: nn.Module | None = None,
    ) -> list[list[str]]:
        """Keep the final HyperConnection mixer and the MTP head on the last pipeline stage.

        The generic stage planner only knows ``embed_tokens``, ``layers``,
        ``norm``, ``rotary_emb`` and ``lm_head``. The HC mixer that collapses the
        ``hc_count`` streams before ``lm_head`` lives next to it, and so does the
        MTP head, which reads the streams that enter the mixer.

        Args:
            module_names_per_stage: Planner output, one module FQN list per stage.
            layers_prefix: FQN prefix of the text decoder, ending in ``.``.
            text_model: Unused; the mixer location is fixed by this class.

        Returns:
            Copied per-stage FQN lists with the mixer, and the MTP head when
            built, appended to the last stage.
        """
        del text_model
        stage_modules = [list(modules) for modules in module_names_per_stage]
        mixer_fqn = f"{layers_prefix}hyper_connection_mixer"
        if mixer_fqn not in stage_modules[-1]:
            stage_modules[-1].append(mixer_fqn)
        if self.mtp is not None and "mtp" not in stage_modules[-1]:
            stage_modules[-1].append("mtp")
        return stage_modules

    def get_pipeline_stage_metas(
        self,
        *,
        is_first: bool,
        microbatch_size: int,
        seq_len: int,
        dtype: torch.dtype,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Return static input/output meta tensors for this pipeline stage.

        Stages exchange the flattened HC state, so a non-first stage receives
        ``[batch, sequence, hc_count * hidden]`` rather than ``[batch, sequence,
        hidden]``. The last stage collapses it through the HC mixer and emits
        logits. With the MTP head built, the exchanged tensor also carries the
        next-token embeddings on its last ``hidden`` features, and the last
        stage emits the MTP states and the packed-document index as well.

        Args:
            is_first: Whether this stage holds ``embed_tokens``.
            microbatch_size: Pipeline micro-batch size.
            seq_len: Sequence length of the padded batch.
            dtype: Activation dtype of the exchanged tensors.

        Returns:
            ``(inputs_meta, outputs_meta)`` tuples of meta tensors. The first-stage
            input is int64 ``[batch, sequence]``; every other input is
            ``[batch, sequence, hc_count * hidden]``. The output is
            ``[batch, sequence, vocab]`` on the stage that owns ``lm_head`` and
            ``[batch, sequence, hc_count * hidden]`` otherwise. With the MTP head
            built, exchanged tensors are ``[batch, sequence, (hc_count + 1) *
            hidden]`` and the last stage's outputs are logits, MTP states
            ``[batch, sequence, hidden]`` and int32 document indices ``[batch,
            sequence]``.
        """
        if self._cp_enabled:
            raise NotImplementedError(
                "Qwen3.8-Flash-Next pipeline parallelism has not been validated with context parallelism"
            )
        text_config = self.config.text_config
        hc_width = text_config.hc_count * text_config.hidden_size
        if self.mtp_config.enabled:
            hc_width += text_config.hidden_size
        if is_first:
            inputs_meta = (torch.empty(microbatch_size, seq_len, device="meta", dtype=torch.long),)
        else:
            inputs_meta = (torch.empty(microbatch_size, seq_len, hc_width, device="meta", dtype=dtype),)

        output_width = text_config.vocab_size if self.lm_head is not None else hc_width
        output_dtype = (self.lm_head.logits_dtype or dtype) if self.lm_head is not None else dtype
        outputs_meta = (torch.empty(microbatch_size, seq_len, output_width, device="meta", dtype=output_dtype),)
        if self.mtp_config.enabled and self.lm_head is not None:
            outputs_meta = (
                *outputs_meta,
                torch.empty(microbatch_size, seq_len, text_config.hidden_size, device="meta", dtype=dtype),
                torch.empty(microbatch_size, seq_len, device="meta", dtype=torch.int32),
            )
        return inputs_meta, outputs_meta

    def prepare_mtp_inputs_for_cp(
        self, batch: Qwen3_8_FlashNextMTPBatch, *, ignore_index: int = -100
    ) -> MTPContextParallelInputs:
        """Shift the MTP targets in global order before the batch is sharded for context parallelism.

        Args:
            batch: Unsharded batch with ``input_ids`` and ``labels`` of shape ``[batch,
                sequence]`` and, for a packed row, ``cu_seqlens`` ``[documents + 1]``, loader
                ``seq_lens`` or the batched collater's ``_packed_seq_ids`` ``[1, sequence]``.
                It is not modified.
            ignore_index: Target fill value where token ``t + 2`` leaves the document or row.

        Returns:
            Per-depth token IDs, position IDs, targets and validity masks of shape ``[batch,
            sequence]`` in global order. The loss consumes the targets; the forward shifts its
            own embedding stream, so the other tensors are unused by this model.
        """
        input_ids = batch["input_ids"]
        cu_seqlens = batch.get("cu_seqlens")
        if cu_seqlens is None and batch.get("seq_lens") is not None:
            cu_seqlens = packed_boundaries_from_seq_lens(
                batch["seq_lens"], seq_lens_padded=batch.get("seq_lens_padded"), total_tokens=input_ids.shape[1]
            )
        elif cu_seqlens is None and batch.get("_packed_seq_ids") is not None:
            cu_seqlens = packed_boundaries_from_document_ids(batch["_packed_seq_ids"])
            if cu_seqlens is not None:
                cu_seqlens = cu_seqlens.to(input_ids.device)
        mtp_batch = {"input_ids": input_ids, "labels": batch["labels"]}
        if cu_seqlens is not None:
            mtp_batch["cu_seqlens"] = cu_seqlens
        return prepare_mtp_context_parallel_inputs(
            mtp_batch, num_depths=self.mtp_config.num_layers, ignore_index=ignore_index
        )

    def prepare_model_inputs_for_cp(self, batch: dict[str, Any], *, num_chunks: int = 1) -> dict[str, Any]:
        """Return Qwen3.8-Flash-Next's contiguous model-owned CP batch sharder.

        Args:
            batch: Full-sequence batch. Token-aligned tensors have shape
                ``[batch, global_sequence, ...]`` and remain unchanged until
                the returned sharder is invoked.
            num_chunks: Accepted for the framework hook contract; Qwen3.8-Flash-Next
                shards each non-packed batch directly and does not use it.

        Returns:
            Mapping containing one unresolved ``cp_sharder``. Once invoked it
            returns local contiguous token tensors of shape ``[batch,
            padded_global_sequence / cp_size, ...]``.

        Raises:
            NotImplementedError: If the batch carries video input.
        """
        if batch.get("pixel_values_videos") is not None:
            raise NotImplementedError(
                "Qwen3.8-Flash-Next video inputs are not supported with context parallelism; use cp_size=1"
            )
        del num_chunks
        # Image input is numbered on the whole rows by the batch sharder, which then slices the
        # numbering with the sequence; the forward reads this rank's slice of it.
        return {
            "cp_sharder": ContextParallelSharder(
                shard_batch=partial(
                    shard_batch_for_qwen3_8_flash_next_cp,
                    pad_multiple=self.config.text_config.indexer_compress_ratio,
                    image_token_id=self.config.image_token_id,
                    spatial_merge_size=self.config.vision_config.spatial_merge_size,
                ),
                local_token_global_indices=contiguous_local_indices,
            )
        }

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        output_hidden_states: bool | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        n_images_per_sample: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        mtp_per_depth_input_ids: tuple[torch.Tensor, ...] | None = None,
        mtp_per_depth_position_ids: tuple[torch.Tensor, ...] | None = None,
        _qwen3_8_flash_next_cp_context: Qwen3_8_FlashNextCPContext | None = None,
        image_feature_index: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Qwen3_8_FlashNextCausalLMOutput | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the decoder on text or image-text input and project final HC-mixed states.

        Args:
            input_ids: Raw tokenizer IDs of shape ``[batch, sequence]``. On a
                non-first pipeline stage, where ``embed_tokens`` is absent, the
                schedule passes the previous stage's floating-point HC state
                ``[batch, sequence, hc_count * hidden_size]`` here instead; it
                is routed as ``inputs_embeds``. With the MTP head built, that
                tensor is ``[batch, sequence, (hc_count + 1) * hidden_size]``:
                the HC state followed by the next-token embeddings.
            attention_mask: Optional token-validity mask of shape
                ``[batch, sequence]`` or backend-specific attention mask.
            position_ids: Optional positions of shape ``[batch, sequence]`` or
                ``[axes, batch, sequence]``.
            inputs_embeds: Optional embeddings of shape
                ``[batch, sequence, hidden_size]``.
            labels: Optional labels of shape ``[batch, sequence]``. They are
                accepted for recipe compatibility; loss is computed externally.
            past_key_values: Cache state; unsupported.
            use_cache: Cache request; ``True`` is unsupported.
            logits_to_keep: ``0`` for all positions, a positive trailing count,
                or an integer tensor of shape ``[kept_sequence]`` containing
                explicit sequence indices.
            output_hidden_states: Explicit ``True`` returns the embedding,
                every per-layer HC state, and the final state. When omitted,
                ``config.output_hidden_states=True`` returns only the final
                state for fused linear cross entropy without retaining every
                decoder activation.
            pixel_values: Optional flattened image patches of shape ``[patches,
                in_channels * temporal_patch_size * patch_size * patch_size]``
                for the image placeholders of a padded ``[batch, sequence]``
                batch.
            image_grid_thw: Integer tensor ``[images, 3]`` with each image's
                unmerged (frames, height, width) patch counts.
            mm_token_type_ids: Optional integer tensor ``[batch, sequence]``, 0
                for text and 1 for image placeholders.
            n_images_per_sample: Per-row image counts ``[batch]`` from the VLM
                collator. Accepted for recipe compatibility and unused.
            pixel_values_videos: Video patches; unsupported.
            video_grid_thw: Video patch grids; unsupported.
            mtp_per_depth_input_ids: Globally shifted, CP-sharded token IDs ``[batch,
                local_sequence]`` per MTP depth from the recipe. Unused: the head shifts
                the embedding stream itself.
            mtp_per_depth_position_ids: Matching position IDs ``[batch, local_sequence]``.
                Unused: the head runs at the decoder's own positions.
            _qwen3_8_flash_next_cp_context: Internal contiguous CP metadata with replicated
                raw-ID/padding tensors of shape ``[batch, global_sequence]``.
            image_feature_index: Optional ``torch.int64`` tensor of shape ``[batch, local_sequence]``.
                The CP sharder slices it contiguously along the sequence with the tokens. Image placeholders
                store global row indices into the merged features across documents. Text and padding hold -1.
            **kwargs: Text-attention backend metadata.

        Returns:
            Causal-LM output with logits ``[batch, kept_sequence, vocab_size]``.
            A pipeline stage without ``lm_head`` returns its outgoing state in
            the ``logits`` field: ``[batch, sequence, hc_count * hidden_size]``,
            followed on the last axis by the next-token embeddings ``hidden_size``
            when the MTP head is built. With the head in training,
            ``mtp_per_depth_h`` holds its ``[batch, sequence, hidden_size]``
            states. The last pipeline stage of a model with the head returns the
            tuple ``(logits, mtp_hidden, document_ids)`` instead: logits as above,
            ``[batch, sequence, hidden_size]`` MTP states (zeros outside
            training) and int32 ``[batch, sequence]`` packed-document indices.

        Raises:
            NotImplementedError: For video input, image input under pipeline parallelism, or image
                input under context parallelism without the index from the model's batch sharder.
            ValueError: If image input includes ``image_feature_index`` without context parallelism.
        """
        del labels, n_images_per_sample, mtp_per_depth_input_ids, mtp_per_depth_position_ids
        if use_cache:
            raise NotImplementedError("Qwen3.8-Flash-Next training does not support caches")
        if pixel_values_videos is not None or video_grid_thw is not None:
            raise NotImplementedError("Qwen3.8-Flash-Next video inputs are not supported; only images are implemented")
        if pixel_values is None:
            # The VLM recipe stages media on a pipeline stage instead of passing it.
            staged_media = next_vlm_media_chunk(self)
            if staged_media is not None and (
                staged_media.pixel_values is not None or staged_media.pixel_values_videos is not None
            ):
                raise NotImplementedError(
                    "Qwen3.8-Flash-Next image and video inputs are not supported with pipeline parallelism; "
                    "use pp_size=1"
                )
        else:
            if self.lm_head is None or self.model.language_model.embed_tokens is None:
                raise NotImplementedError(
                    "Qwen3.8-Flash-Next image inputs are not supported with pipeline parallelism; use pp_size=1"
                )
            # Under context parallelism a rank holds only part of an image's placeholder run, so
            # the features are addressed by the numbering the batch sharder made on the whole
            # rows. Without it this rank would count its own placeholders against all features.
            cp_active = self._cp_enabled or _qwen3_8_flash_next_cp_context is not None
            if cp_active and image_feature_index is None:
                raise NotImplementedError(
                    "Qwen3.8-Flash-Next image inputs under context parallelism need the "
                    "image_feature_index its batch sharder writes; use cp_size=1"
                )
            if not cp_active and image_feature_index is not None:
                raise ValueError("Qwen3.8-Flash-Next takes image_feature_index from its context-parallel sharder only")
        language_model = self.model.language_model
        mtp_enabled = self.mtp_config.enabled
        run_mtp = mtp_enabled and self.training
        # A pipeline stage holds a subset of the decoder; the MTP tensors then travel with the HC state.
        pipeline_stage = self.lm_head is None or language_model.embed_tokens is None
        mtp_embed_input = None
        # A non-first pipeline stage receives the previous stage's floating-point
        # HC state in the input_ids slot.
        if input_ids is not None and input_ids.is_floating_point():
            if inputs_embeds is not None:
                raise ValueError("Pipeline hidden states and inputs_embeds cannot both be specified")
            inputs_embeds = input_ids
            input_ids = None
            if mtp_enabled:
                hidden_size = self.config.text_config.hidden_size
                inputs_embeds, mtp_embed_input = inputs_embeds.split(
                    [inputs_embeds.shape[-1] - hidden_size, hidden_size], dim=-1
                )
        capture_all_hidden_states = output_hidden_states is True
        return_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            image_feature_index=image_feature_index,
            past_key_values=past_key_values,
            output_hidden_states=capture_all_hidden_states,
            mtp=self.mtp if run_mtp else None,
            mtp_embed_input=mtp_embed_input,
            build_mtp_embed_input=language_model.embed_tokens is not None
            and (run_mtp or mtp_enabled and pipeline_stage),
            _qwen3_8_flash_next_cp_context=_qwen3_8_flash_next_cp_context,
            **kwargs,
        )
        last_hidden_state = outputs.last_hidden_state
        if self.lm_head is None:
            logits = last_hidden_state
            if mtp_enabled:
                logits = torch.cat((logits, outputs.mtp_embed_input.to(logits.dtype)), dim=-1)
        else:
            logits = self.lm_head(slice_logits_to_keep(last_hidden_state, logits_to_keep))
        if mtp_enabled and pipeline_stage and self.lm_head is not None:
            # The pipeline loss reads (logits, MTP states, document index); the arity is fixed, so
            # evaluation sends zeros in place of the states it does not compute.
            if outputs.mtp_hidden_states is None:
                batch_size, sequence_length = last_hidden_state.shape[:2]
                return (
                    logits,
                    torch.zeros_like(last_hidden_state),
                    torch.zeros(batch_size, sequence_length, dtype=torch.int32, device=last_hidden_state.device),
                )
            return logits, outputs.mtp_hidden_states, outputs.mtp_document_ids
        if capture_all_hidden_states:
            hidden_states = outputs.hidden_states
        else:
            hidden_states = last_hidden_state if return_hidden_states else None
        return Qwen3_8_FlashNextCausalLMOutput(
            logits=logits,
            past_key_values=None,
            hidden_states=hidden_states,
            mtp_per_depth_h=None if outputs.mtp_hidden_states is None else [outputs.mtp_hidden_states],
            mtp_loss_scaling_factor=None if outputs.mtp_hidden_states is None else self.mtp_config.loss_scaling_factor,
        )

    @torch.no_grad()
    def initialize_weights(
        self,
        buffer_device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        """Initialize checkpoint-free model weights.

        Args:
            buffer_device: Target device for backend initializers.
            dtype: Final model parameter dtype, excluding intrinsic fp32 GDN state.
        """
        if buffer_device is None:
            buffer_device = (
                torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
            )
        if self.model.visual is not None:
            self.model.visual.reset_parameters()
        self.model.language_model.init_weights(buffer_device)
        if self.mtp is not None:
            self.mtp.init_weights(buffer_device, init_std=self.config.text_config.initializer_range)
        if self.lm_head is not None:
            std = self.config.text_config.hidden_size**-0.5
            nn.init.trunc_normal_(self.lm_head.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)
        cast_model_to_dtype(self, dtype, skip_modules=("_fp32_params",))


ModelClass = Qwen3_8_FlashNextForConditionalGeneration
