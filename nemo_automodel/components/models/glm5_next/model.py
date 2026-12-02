# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native AutoModel implementation of GLM-5.3-Flash."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from torch import nn
from transformers.modeling_outputs import CausalLMOutputWithPast

from nemo_automodel.components.distributed.context_parallel.sharder import (
    ContextParallelSharder,
    contiguous_local_indices,
)
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.hf_checkpointing_mixin import HFCheckpointingMixin
from nemo_automodel.components.models.common.lm_head import LMHead, slice_logits_to_keep
from nemo_automodel.components.models.common.mtp import (
    MTPConfig,
    MTPContextParallelInputs,
    prepare_mtp_context_parallel_inputs,
    shift_packed_tensor,
)
from nemo_automodel.components.models.common.tie_word_embeddings import (
    TieSupport,
    reject_unsupported_tie_word_embeddings,
)
from nemo_automodel.components.models.common.utils import (
    cast_model_to_dtype,
    generation_config_from_model_config,
    restore_pretrained_generation_config,
)
from nemo_automodel.components.models.glm5_next.backend import Glm5NextBackendConfig
from nemo_automodel.components.models.glm5_next.config import Glm5NextConfig, Glm5NextTextConfig
from nemo_automodel.components.models.glm5_next.cp import (
    Glm5NextPackedContext,
    Glm5NextPackedMetadata,
    _global_doc_ids_from_batch,
    _normalize_batch_axis,
    doc_ids_from_cu_seqlens,
    shard_batch_for_glm5_next_cp,
)
from nemo_automodel.components.models.glm5_next.layers import (
    Glm5NextDecoderLayer,
    Glm5NextRMSNorm,
)
from nemo_automodel.components.models.glm5_next.mtp import Glm5NextMTP
from nemo_automodel.components.models.glm5_next.parallelization import PARALLELIZER
from nemo_automodel.components.models.glm5_next.vision import Glm5NextVisionModel, Glm5NextVisionOutput
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.fsdp_mixin import MoEFSDPSyncMixin
from nemo_automodel.shared.utils import dtype_from_str as get_dtype


@dataclass
class Glm5NextCausalLMOutputWithPast(CausalLMOutputWithPast):
    """GLM-5.3 output extended with the MTP head's per-depth hidden states.

    Attributes:
        mtp_per_depth_h: One ``[batch, local_sequence, hidden]`` tensor per MTP
            depth, already normalized for the shared ``lm_head``; ``None``
            outside training or when MTP is disabled.
        mtp_loss_scaling_factor: Weight of the summed per-depth MTP loss.
    """

    mtp_per_depth_h: list[torch.Tensor] | None = None
    mtp_loss_scaling_factor: float | None = None


def build_glm5_next_moe_config(
    config: Glm5NextTextConfig,
    dtype: torch.dtype,
    overrides: dict[str, Any] | None = None,  # noqa: ANN401
) -> MoEConfig:
    """Translate the GLM router/expert contract to AutoModel's grouped MoE."""
    values = dict(
        dim=config.hidden_size,
        inter_dim=config.intermediate_size,
        moe_inter_dim=config.moe_intermediate_size,
        n_routed_experts=config.n_routed_experts,
        n_shared_experts=config.n_shared_experts,
        n_activated_experts=config.num_experts_per_tok,
        n_expert_groups=config.n_group,
        n_limited_groups=config.topk_group,
        train_gate=True,
        gate_bias_update_factor=1e-3,
        # HF uses the correction bias only to select experts; routing weights
        # are gathered from the unbiased sigmoid scores.
        score_func="sigmoid_with_bias",
        route_scale=config.routed_scaling_factor,
        aux_loss_coeff=0.0,
        norm_topk_prob=config.norm_topk_prob,
        router_bias=False,
        expert_bias=False,
        expert_activation="swiglu",
        apply_router_weight_after_down=True,
        swiglu_limit=config.swiglu_limit,
        softmax_before_topk=False,
        router_weights_fp32=True,
        router_weight_uses_score_correction_bias=False,
        shared_expert_gate=False,
        shared_expert_inter_dim=config.moe_intermediate_size,
        force_e_score_correction_bias=True,
        dtype=dtype,
    )
    if overrides:
        values.update(overrides)
    return MoEConfig(**values)


def _packed_context_from_inputs(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    padding_mask: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    packed_seq_ids: torch.Tensor | None,
) -> Glm5NextPackedContext:
    """Build one global document map for a non-CP forward.

    Sources are tried in order: ``packed_seq_ids``, ``cu_seqlens``, a 2-D
    ``attention_mask``, then ``padding_mask``; otherwise every token belongs
    to document 1.

    Args:
        input_ids: Tensor of shape [batch, sequence]. Only its shape and
            device are read.
        attention_mask: Optional integer tensor of shape [batch, sequence],
            either binary (one document) or one-based packed document ids
            with 0 at padding.
        padding_mask: Optional Boolean tensor of shape [batch, sequence],
            with True marking padding.
        cu_seqlens: Optional integer tensor of cumulative document
            boundaries, flattened to [documents + 1]; negative entries are
            ignored. Describes a single packed row.
        packed_seq_ids: Optional integer tensor of shape [batch, sequence] or
            [sequence] holding one-based document ids, with 0 at padding.

    Returns:
        Context whose ``doc_ids`` is an int32 tensor of shape [batch,
        sequence] (``[1, sequence]`` when built from ``cu_seqlens``), with
        ``seq_start=0`` and ``cp_size=1``.
    """
    sequence = input_ids.shape[1]
    if packed_seq_ids is not None:
        doc_ids = packed_seq_ids.to(torch.int32)
        if doc_ids.ndim == 1:
            doc_ids = doc_ids.unsqueeze(0)
    elif cu_seqlens is not None:
        doc_ids = doc_ids_from_cu_seqlens(cu_seqlens, sequence)
    elif attention_mask is not None and attention_mask.ndim == 2:
        doc_ids = attention_mask.to(torch.int32)
    else:
        doc_ids = torch.ones(input_ids.shape[:2], dtype=torch.int32, device=input_ids.device)
        if padding_mask is not None:
            doc_ids.masked_fill_(padding_mask.bool(), 0)
    return Glm5NextPackedContext(doc_ids=doc_ids, original_seq_len=sequence)


class Glm5NextTextModel(nn.Module):
    """Embedding, mHC decoder stack, mean stream collapse and final RMSNorm."""

    def __init__(
        self,
        config: Glm5NextTextConfig,
        backend: Glm5NextBackendConfig,
        *,
        moe_config: MoEConfig | None = None,
        moe_overrides: dict[str, Any] | None = None,  # noqa: ANN401
    ) -> None:
        super().__init__()
        if moe_config is not None and moe_overrides is not None:
            raise ValueError("Pass either moe_config or moe_overrides, not both")
        self.config = config
        self.backend = backend
        dtype = get_dtype(getattr(config, "torch_dtype", getattr(config, "dtype", None)), torch.bfloat16)
        self.moe_config = moe_config or build_glm5_next_moe_config(config, dtype, moe_overrides)
        self.padding_idx = config.pad_token_id
        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
            padding_idx=config.pad_token_id,
            dtype=dtype,
        )
        self.layers = nn.ModuleDict(
            {
                str(layer_idx): Glm5NextDecoderLayer(config, layer_idx, self.moe_config, backend)
                for layer_idx in range(config.num_hidden_layers)
            }
        )
        self.norm = Glm5NextRMSNorm(config.hidden_size, config.rms_norm_eps, dtype, compile_norm=backend.compile_norm)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        inputs_embeds: torch.Tensor | None = None,
        glm5_next_packed_context: Glm5NextPackedContext,
        padding_mask: torch.Tensor | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> torch.Tensor:
        """Decode local tokens, preserving residual streams between PP stages.

        Only the embedding stage (``embed_tokens`` present) expands the
        streams; the final-norm stage (``norm`` present) averages them and
        applies RMSNorm. ``streams`` below is ``config.hc_mult``.

        Args:
            input_ids: Optional integer tensor of shape [batch,
                local_sequence], embedded on the embedding stage. Exactly one
                of ``input_ids`` and ``inputs_embeds`` must be given.
            inputs_embeds: Optional tensor of shape [batch, local_sequence,
                hidden] on the embedding stage, or residual streams of shape
                [batch, local_sequence, streams, hidden] on later PP stages.
            glm5_next_packed_context: Global document layout. Its ``doc_ids``
                tensor has shape [batch, padded_global_sequence] and is
                replicated across CP ranks; ``seq_start`` locates this rank's
                local interval. Each row's document-range cache is filled in
                place before the decoder layers run.
            padding_mask: Optional Boolean tensor of shape [batch,
                local_sequence], with True marking padding.
            **kwargs: Forwarded unchanged to every decoder layer.

        Returns:
            On the final-norm stage, a tensor of shape [batch, local_sequence,
            hidden]; on other stages, residual streams of shape [batch,
            local_sequence, streams, hidden]. Both use the stream dtype.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if self.embed_tokens is not None:
            hidden = hidden.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()
        # Boundary caches must be populated before checkpointed decoder calls.
        for row in range(hidden.shape[0]):
            glm5_next_packed_context.row_document_ranges(row)
        for layer in self.layers.values():
            hidden = layer(
                hidden,
                packed_context=glm5_next_packed_context,
                padding_mask=padding_mask,
                **kwargs,
            )
        return self.norm(hidden.mean(dim=2)) if self.norm is not None else hidden

    def update_moe_gate_bias(self) -> None:
        """Update every sparse layer's no-aux-loss routing correction bias."""
        for layer in self.layers.values():
            layer.update_moe_gate_bias()

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device) -> None:
        """Initialize a checkpoint-free text model on ``buffer_device``."""
        init_std = self.config.initializer_range
        with buffer_device:
            if self.embed_tokens is not None:
                nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=init_std)
                if self.padding_idx is not None:
                    self.embed_tokens.weight[self.padding_idx].zero_()
            if self.norm is not None:
                self.norm.reset_parameters()
        for layer in self.layers.values():
            layer.init_weights(buffer_device, init_std)


class Glm5NextModel(nn.Module):
    """Checkpoint-layout container for ``visual`` and ``language_model``."""

    def __init__(
        self,
        config: Glm5NextConfig,
        backend: Glm5NextBackendConfig,
        *,
        moe_config: MoEConfig | None = None,
        moe_overrides: dict[str, Any] | None = None,  # noqa: ANN401
    ) -> None:
        super().__init__()
        self.visual = Glm5NextVisionModel(config.vision_config)
        self.language_model = Glm5NextTextModel(
            config.text_config,
            backend,
            moe_config=moe_config,
            moe_overrides=moe_overrides,
        )

    def get_image_features(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> Glm5NextVisionOutput:
        """Encode image patches and split-free concatenated features."""
        return self.visual(pixel_values.to(self.visual.dtype), image_grid_thw)


class Glm5NextForConditionalGeneration(HFCheckpointingMixin, nn.Module, MoEFSDPSyncMixin):
    """Trainable GLM-5.3 VLM with PP, EP and contiguous packed CP support."""

    tie_word_embeddings_support: TieSupport = TieSupport.UNTIED_ONLY
    _owns_cp_attention = True
    _owns_packed_attention = True
    _packed_cp_attn_backends = ("sdpa", "cudnn")
    _keep_in_fp32_modules_strict = [
        "_fp32_params",
        "e_score_correction_bias",
        "rotary_pos_emb",
    ]
    cp_mesh = None
    _pp_keep_self_forward = True
    _pp_return_hidden_states_supported = True
    _pp_return_hidden_states = False
    _vlm_pixel_values_chunks: list[torch.Tensor] | None = None
    _vlm_image_grid_hws_chunks: list[torch.Tensor] | None = None
    _vlm_pixel_values_videos_chunks: list[torch.Tensor] | None = None
    _vlm_chunk_idx: int | None = None

    @dataclass(frozen=True)
    class ModelCapabilities:
        """Parallel axes intentionally supported for the released checkpoint."""

        supports_tp: bool = False
        supports_cp: bool = True
        supports_pp: bool = True
        supports_ep: bool = True
        supports_thd: bool = True
        supports_mtp_cp: bool = True

    @classmethod
    def from_config(
        cls,
        config: Glm5NextConfig,
        moe_config: MoEConfig | None = None,
        backend: BackendConfig | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> "Glm5NextForConditionalGeneration":
        """Construct from an already resolved native config."""
        return cls(config, moe_config=moe_config, backend=backend, **kwargs)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        *model_args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> "Glm5NextForConditionalGeneration":
        """Resolve the local config and generation settings; checkpoint loading is owned by AutoModel."""
        config = Glm5NextConfig.from_pretrained(pretrained_model_name_or_path)
        model = cls.from_config(config, *model_args, **kwargs)
        restore_pretrained_generation_config(model, pretrained_model_name_or_path)
        return model

    def __init__(
        self,
        config: Glm5NextConfig,
        moe_config: MoEConfig | None = None,
        backend: BackendConfig | None = None,
        *,
        logits_dtype: torch.dtype | None = None,
        moe_overrides: dict[str, Any] | None = None,  # noqa: ANN401
        mtp_loss_scaling_factor: float = 0.1,
    ) -> None:
        super().__init__()
        reject_unsupported_tie_word_embeddings(type(self), config)
        self.config = config
        # Match PreTrainedModel behavior so consolidated HF exports preserve
        # generation defaults even for this native nn.Module implementation.
        self.generation_config = generation_config_from_model_config(config)
        self.backend = Glm5NextBackendConfig.from_backend(backend) if backend is not None else Glm5NextBackendConfig()
        if self.backend.gate_precision is None:
            self.backend.gate_precision = torch.float32
        self.model = Glm5NextModel(
            config,
            self.backend,
            moe_config=moe_config,
            moe_overrides=moe_overrides,
        )
        text_config = config.text_config
        dtype = get_dtype(
            getattr(text_config, "torch_dtype", getattr(text_config, "dtype", None)),
            torch.bfloat16,
        )
        self.lm_head = LMHead(text_config.hidden_size, text_config.vocab_size, dtype=dtype, logits_dtype=logits_dtype)
        self.vocab_size = text_config.vocab_size
        num_mtp_layers = int(getattr(text_config, "num_nextn_predict_layers", 0) or 0)
        self.mtp_config = MTPConfig(
            num_layers=num_mtp_layers,
            layer_pattern="*" if num_mtp_layers > 0 else "",
            loss_scaling_factor=mtp_loss_scaling_factor,
        )
        self.mtp = (
            Glm5NextMTP(text_config, self.mtp_config, self.model.language_model.moe_config, self.backend, dtype)
            if self.mtp_config.enabled
            else None
        )
        if self.backend.enable_hf_state_dict_adapter:
            from nemo_automodel.components.models.glm5_next.state_dict_adapter import Glm5NextStateDictAdapter

            self.state_dict_adapter = Glm5NextStateDictAdapter(
                config,
                self.model.language_model.moe_config,
                self.backend,
                dtype=dtype,
            )

    @property
    def language_model(self) -> Glm5NextTextModel:
        """Expose the text module through the multimodal discovery protocol."""
        return self.model.language_model

    def get_input_embeddings(self) -> nn.Module:
        """Return the token embedding table."""
        return self.model.language_model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        """Replace the token embedding table."""
        self.model.language_model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        """Return the untied language-model head."""
        return self.lm_head

    def set_output_embeddings(self, value: nn.Module) -> None:
        """Replace the language-model head."""
        self.lm_head = value

    def get_image_features(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> Glm5NextVisionOutput:
        """Return raw and merged features for flattened image patches."""
        return self.model.get_image_features(pixel_values, image_grid_thw)

    def _embed_and_splice(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
    ) -> torch.Tensor:
        """Embed the full sequence and replace image placeholder positions."""
        embeddings = self.get_input_embeddings()(input_ids)
        if pixel_values is None:
            return embeddings
        if image_grid_thw is None:
            raise ValueError("image_grid_thw is required when pixel_values are provided")
        features = self.get_image_features(pixel_values, image_grid_thw).pooler_output
        mask = input_ids == self.config.image_token_id
        expected = int(mask.sum().item())
        if features.shape[0] != expected:
            raise ValueError(f"GLM-5.3 produced {features.shape[0]} image tokens for {expected} placeholders")
        embeddings = embeddings.clone()
        embeddings[mask] = features.to(device=embeddings.device, dtype=embeddings.dtype)
        return embeddings

    def get_pipeline_stage_metas(
        self,
        *,
        is_first: bool,
        microbatch_size: int,
        seq_len: int,
        dtype: torch.dtype,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Describe token ids ``[B,S]`` and local mHC activations ``[B,S/CP,M,H]``.

        CP pads the global length to a multiple of its size. Only the last
        stage emits collapsed hidden states ``[B,S/CP,H]`` or logits
        ``[B,S/CP,V]``; the first stage still receives unsharded token ids.

        Args:
            is_first: Whether the stage owns the token embedding.
            microbatch_size: PP microbatch size.
            seq_len: Global sequence length before CP padding.
            dtype: Activation dtype.

        Returns:
            One-element input and output tuples of meta tensors. The input is
            int64 ids of shape [microbatch, seq_len] on the first stage, else
            streams of shape [microbatch, local_sequence, streams, hidden],
            where local_sequence is the CP-padded length divided by the CP
            size and streams is ``hc_mult``. The output is that stream shape
            on stages without the final norm, otherwise [microbatch,
            local_sequence, hidden] for hidden-state returns or [microbatch,
            local_sequence, vocab] for logits, which use the head's
            ``logits_dtype`` when it sets one. Every other tensor uses ``dtype``.
        """
        config = self.config.text_config
        cp_size = self.cp_mesh.size() if self.cp_mesh is not None else 1
        local_length = (seq_len + (-seq_len) % cp_size) // cp_size
        hidden_shape = (microbatch_size, local_length, config.hc_mult, config.hidden_size)
        inputs = torch.empty(
            (microbatch_size, seq_len) if is_first else hidden_shape,
            device="meta",
            dtype=torch.long if is_first else dtype,
        )
        if self.language_model.norm is None:
            output_shape = hidden_shape
            output_dtype = dtype
        elif self.lm_head is None or self._pp_return_hidden_states:
            output_shape = (microbatch_size, local_length, config.hidden_size)
            output_dtype = dtype
        else:
            output_shape = (microbatch_size, local_length, config.vocab_size)
            output_dtype = self.lm_head.logits_dtype or dtype
        return (inputs,), (torch.empty(output_shape, device="meta", dtype=output_dtype),)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        output_hidden_states: bool | None = None,
        glm5_next_packed_context: Glm5NextPackedContext | Glm5NextPackedMetadata | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> Glm5NextCausalLMOutputWithPast | torch.Tensor:
        """Decode ids ``[B,S]`` or a PP activation ``[B,Slocal,hc_mult,H]``.

        Vision splice and CP slicing run only on the embedding stage. Packed
        metadata arrives as a chunkable tuple under multi-microbatch PP, then
        gets a fresh per-microbatch boundary cache. ``streams`` below is
        ``config.text_config.hc_mult``; ``padded_global_sequence`` is the
        global length padded to a multiple of the CP size, and
        ``local_sequence`` is that length divided by the CP size.

        Args:
            input_ids: Integer tensor of shape [microbatch, global_sequence]
                (or [global_sequence]) on the embedding stage; it is not CP
                sharded. Later PP stages receive residual streams of shape
                [microbatch, local_sequence, streams, hidden] in this
                position, already local to this CP rank.
            attention_mask: Optional integer tensor of shape [microbatch,
                global_sequence], binary or holding one-based document ids.
                Read only when ``glm5_next_packed_context`` is None.
            position_ids: Ignored; positions follow the document map.
            inputs_embeds: Optional tensor of shape [microbatch,
                global_sequence, hidden] on the embedding stage, padded and
                sliced here to this rank's interval; or already-local
                [microbatch, local_sequence, streams, hidden] on later stages.
            padding_mask: Optional Boolean tensor of shape [microbatch,
                local_sequence], with True marking padding. Defaults to
                nonpositive local document ids.
            pixel_values: Optional flattened image patches of shape
                [vision_patches, channels * temporal_patch * patch * patch].
                Under PP microbatching the embedding stage reads its chunk
                from ``_vlm_pixel_values_chunks`` instead.
            image_grid_thw: Integer tensor of shape [images, 3] holding each
                image's (t, h, w) patch grid; required with ``pixel_values``.
            pixel_values_videos: Unsupported; must be None. Empty PP chunks
                are treated as None.
            logits_to_keep: 0 to project every local position, or the
                positions to keep as in ``slice_logits_to_keep``.
            output_hidden_states: Whether to attach final hidden states.
            glm5_next_packed_context: Per-microbatch context or
                ``Glm5NextPackedMetadata`` (doc_ids, seq_start, cp_size,
                original_seq_len). doc_ids is an
                integer tensor of shape [microbatch, padded_global_sequence],
                replicated across CP ranks; nonpositive values mark padding.
                seq_start is the global offset of this rank's contiguous
                interval, and original_seq_len is the length before CP
                padding. The global map is used even on later PP stages,
                whose activations are already local. When None, a non-CP
                context is built from ``input_ids``, ``attention_mask``,
                ``padding_mask`` and ``cu_seqlens``/``_packed_seq_ids``.
            **kwargs: ``cu_seqlens`` and ``_packed_seq_ids`` feed the
                fallback context. All kwargs reach the decoder layers.

        Returns:
            With ``_pp_return_hidden_states``, the text-model tensor: [microbatch,
            local_sequence, hidden] on the final-norm stage, else [microbatch,
            local_sequence, streams, hidden]. Otherwise a
            ``CausalLMOutputWithPast`` whose ``logits`` has shape [microbatch,
            local_sequence, vocab] (kept positions only when
            ``logits_to_keep`` is nonzero); on a stage without ``lm_head`` it
            carries the stream activation unchanged. ``hidden_states`` holds
            the [microbatch, local_sequence, hidden] final states when
            requested, else None. With the MTP head enabled in training it also
            carries ``mtp_per_depth_h`` and ``mtp_loss_scaling_factor``.

        Raises:
            ValueError: If the MTP head is enabled while the model is split into
                pipeline stages.
        """
        del position_ids
        for key in ("mtp_per_depth_input_ids", "mtp_per_depth_position_ids", "mtp_per_depth_valid_masks"):
            kwargs.pop(key, None)
        first_stage = self.language_model.embed_tokens is not None
        if self.mtp_config.enabled and (not first_stage or self.lm_head is None):
            raise ValueError(
                "GLM-5.3 MTP is not supported with pipeline parallelism: set pp_size to 1 or "
                "num_nextn_predict_layers to 0"
            )
        if not first_stage:
            inputs_embeds, input_ids = input_ids if inputs_embeds is None else inputs_embeds, None
        elif self._vlm_chunk_idx is not None:
            index = self._vlm_chunk_idx
            if self._vlm_pixel_values_chunks is not None:
                pixels = self._vlm_pixel_values_chunks[index]
                pixel_values = pixels if pixels.numel() else None
                assert self._vlm_image_grid_hws_chunks is not None
                image_grid_thw = self._vlm_image_grid_hws_chunks[index]
            if self._vlm_pixel_values_videos_chunks is not None:
                videos = self._vlm_pixel_values_videos_chunks[index]
                pixel_values_videos = videos if videos.numel() else None
            self._vlm_chunk_idx += 1
        if pixel_values_videos is not None:
            raise NotImplementedError("GLM-5.3 AutoModel onboarding currently supports images, not video training")
        if input_ids is not None and input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        if inputs_embeds is not None and inputs_embeds.ndim == 2:
            inputs_embeds = inputs_embeds.unsqueeze(0)
        if padding_mask is not None and padding_mask.ndim == 1:
            padding_mask = padding_mask.unsqueeze(0)
        if input_ids is None and inputs_embeds is None:
            raise ValueError("input_ids or inputs_embeds is required")

        context = glm5_next_packed_context
        if isinstance(context, Glm5NextPackedMetadata):
            context = Glm5NextPackedContext(
                doc_ids=context.doc_ids,
                seq_start=context.seq_start,
                cp_size=context.cp_size,
                original_seq_len=context.original_seq_len,
            )
        context_ids = input_ids
        if context_ids is None:
            context_ids = torch.zeros(inputs_embeds.shape[:2], dtype=torch.long, device=inputs_embeds.device)
        if context is None:
            context = _packed_context_from_inputs(
                context_ids,
                attention_mask,
                padding_mask,
                kwargs.get("cu_seqlens"),
                kwargs.get("_packed_seq_ids"),
            )

        mtp_embed_inputs = None
        if first_stage:
            if inputs_embeds is None:
                inputs_embeds = self._embed_and_splice(input_ids, pixel_values, image_grid_thw)
            elif pixel_values is not None:
                raise ValueError("pixel_values cannot be combined with precomputed inputs_embeds")

            padded_length = context.doc_ids.shape[1]
            if inputs_embeds.shape[1] < padded_length:
                pad = inputs_embeds.new_zeros(
                    inputs_embeds.shape[0], padded_length - inputs_embeds.shape[1], inputs_embeds.shape[2]
                )
                inputs_embeds = torch.cat((inputs_embeds, pad), dim=1)
            if self.mtp is not None and self.training:
                mtp_embed_inputs = self._mtp_embed_inputs(inputs_embeds, context)
            local_length = context.local_seq_len
            if inputs_embeds.shape[1] != local_length or context.seq_start:
                inputs_embeds = inputs_embeds[:, context.seq_start : context.seq_start + local_length].contiguous()
        if padding_mask is None:
            padding_mask = context.local_doc_ids <= 0

        hidden = self.model.language_model(
            inputs_embeds=inputs_embeds,
            glm5_next_packed_context=context,
            padding_mask=padding_mask,
            **kwargs,
        )
        if self._pp_return_hidden_states:
            return hidden
        mtp_per_depth_h = None
        if mtp_embed_inputs is not None:
            mtp_per_depth_h = self.mtp(
                hidden,
                embed_inputs=mtp_embed_inputs,
                packed_context=context,
                padding_mask=padding_mask,
            )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else bool(getattr(self.config.text_config, "output_hidden_states", False))
        )
        logits = hidden if self.lm_head is None else self.lm_head(slice_logits_to_keep(hidden, logits_to_keep))
        return Glm5NextCausalLMOutputWithPast(
            logits=logits,
            hidden_states=hidden if output_hidden_states else None,
            mtp_per_depth_h=mtp_per_depth_h,
            mtp_loss_scaling_factor=self.mtp_config.loss_scaling_factor if mtp_per_depth_h is not None else None,
        )

    def _mtp_embed_inputs(
        self,
        inputs_embeds: torch.Tensor,
        context: Glm5NextPackedContext,
    ) -> tuple[torch.Tensor, ...]:
        """Shift the full-sequence embeddings once per MTP depth and keep this rank's slice.

        Args:
            inputs_embeds: Spliced embeddings ``[batch, padded_sequence, hidden]``
                covering the whole (CP-padded) sequence.
            context: Document map whose ``doc_ids`` are ``[batch, padded_sequence]``.

        Returns:
            One ``[batch, local_sequence, hidden]`` tensor per depth; position ``t``
            holds the embedding at ``t + depth`` when it is in the same document,
            otherwise zeros.
        """
        if inputs_embeds.shape[:2] != context.doc_ids.shape:
            raise ValueError(
                "GLM-5.3 MTP needs the full-sequence embeddings: got "
                f"{tuple(inputs_embeds.shape[:2])} for a document map of {tuple(context.doc_ids.shape)}"
            )
        start, end = context.seq_start, context.seq_start + context.local_seq_len
        return tuple(
            shift_packed_tensor(inputs_embeds, depth=depth, seq_idx=context.doc_ids)[:, start:end].contiguous()
            for depth in range(1, self.mtp_config.num_layers + 1)
        )

    def prepare_mtp_inputs_for_cp(self, batch: dict[str, Any], *, ignore_index: int = -100) -> MTPContextParallelInputs:  # noqa: ANN401
        """Shift MTP targets globally with the same document map the GLM CP sharder uses.

        Args:
            batch: Unsharded batch with ``input_ids`` and ``labels`` of shape
                ``[batch, sequence]`` (or ``[sequence]`` from THD collaters) and
                the packing metadata read by the GLM CP sharder.
            ignore_index: Target fill value past each document end.

        Returns:
            Global per-depth token ids, position ids, targets and validity masks of
            shape ``[batch, sequence]``. Only the targets reach the model's loss;
            the forward shifts the spliced embeddings itself.
        """
        _normalize_batch_axis(batch)
        input_ids = batch["input_ids"]
        mtp_batch = {
            "input_ids": input_ids,
            "labels": batch["labels"],
            "seq_idx": _global_doc_ids_from_batch(batch, input_ids.shape[1]),
        }
        return prepare_mtp_context_parallel_inputs(
            mtp_batch,
            num_depths=self.mtp_config.num_layers,
            ignore_index=ignore_index,
        )

    def prepare_model_inputs_for_cp(self, batch: dict[str, Any], *, num_chunks: int = 1) -> dict[str, Any]:  # noqa: ANN401
        """Install GLM's contiguous packed sharder while leaving media and ids global."""
        del batch
        return {
            "cp_sharder": ContextParallelSharder(
                shard_batch=partial(shard_batch_for_glm5_next_cp, shard_primary=False, num_chunks=num_chunks),
                local_token_global_indices=contiguous_local_indices,
            )
        }

    def update_moe_gate_bias(self) -> None:
        """Update no-aux-loss router correction biases after an optimizer step."""
        self.model.language_model.update_moe_gate_bias()
        if self.mtp is not None:
            self.mtp.update_moe_gate_bias()

    @torch.no_grad()
    def initialize_weights(
        self,
        buffer_device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        """Initialize all tensors for checkpoint-free construction."""
        buffer_device = buffer_device or torch.device(
            f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
        )
        self.model.language_model.init_weights(buffer_device)
        if self.model.visual is not None:
            self.model.visual.init_weights(buffer_device, self.config.text_config.initializer_range)
        if self.mtp is not None:
            self.mtp.init_weights(buffer_device, self.config.text_config.initializer_range)
        final_std = self.config.text_config.hidden_size**-0.5
        if self.lm_head is not None:
            with buffer_device:
                nn.init.trunc_normal_(self.lm_head.weight, mean=0.0, std=final_std, a=-3 * final_std, b=3 * final_std)
        cast_model_to_dtype(self, dtype, skip_modules=("_fp32_params",))


Glm5NextForConditionalGeneration.parallelizer = PARALLELIZER

ModelClass = Glm5NextForConditionalGeneration

__all__ = [
    "Glm5NextCausalLMOutputWithPast",
    "Glm5NextForConditionalGeneration",
    "Glm5NextModel",
    "Glm5NextTextModel",
    "build_glm5_next_moe_config",
]
