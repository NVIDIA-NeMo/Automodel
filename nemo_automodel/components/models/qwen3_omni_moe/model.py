# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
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

"""Qwen3-Omni-MoE Thinker on the NeMo MoE text backbone.

``Qwen3OmniMoeThinkerForConditionalGeneration.get_audio_features``,
``get_placeholder_mask``, ``get_image_features`` and ``get_video_features`` are
adapted from the methods of the same names on ``Qwen3OmniMoeThinkerModel`` in
Hugging Face Transformers (Apache-2.0), release v5.22.2, commit
6d195c6262a0ac2ef44f7b9a308617562286ff45, file
src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py:
https://github.com/huggingface/transformers/blob/6d195c6262a0ac2ef44f7b9a308617562286ff45/src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py
"""

from dataclasses import dataclass
from typing import Any, Union

import torch
import torch.nn as nn
from transformers.modeling_outputs import BaseModelOutputWithPooling, CausalLMOutputWithPast
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderConfig,
    Qwen3OmniMoeTextConfig,
    Qwen3OmniMoeThinkerConfig,
    Qwen3OmniMoeVisionEncoderConfig,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import BaseModelOutputWithDeepstackFeatures
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder as HFQwen3OmniMoeAudioEncoder,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeThinkerForConditionalGeneration as HFQwen3OmniMoeThinkerForConditionalGeneration,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeThinkerTextRotaryEmbedding as HFQwen3OmniMoeThinkerTextRotaryEmbedding,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeVisionEncoder as HFQwen3OmniMoeVisionEncoder,
)
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, torch_compilable_check

from nemo_automodel.components.models.common import BackendConfig, initialize_rms_norm_module
from nemo_automodel.components.models.common.hf_checkpointing_mixin import HFCheckpointingMixin
from nemo_automodel.components.models.common.lm_head import LMHead, slice_logits_to_keep
from nemo_automodel.components.models.common.tie_word_embeddings import (
    TieSupport,
    reject_unsupported_tie_word_embeddings,
)
from nemo_automodel.components.models.common.utils import cast_model_to_dtype
from nemo_automodel.components.models.qwen3_moe.model import Block
from nemo_automodel.components.models.qwen3_omni_moe.state_dict_adapter import Qwen3OmniMoeStateDictAdapter
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.fsdp_mixin import MoEFSDPSyncMixin
from nemo_automodel.components.utils.model_utils import squeeze_input_for_thd
from nemo_automodel.shared.utils import dtype_from_str as get_dtype


class Qwen3OmniMoeThinkerTextRotaryEmbedding(HFQwen3OmniMoeThinkerTextRotaryEmbedding):
    """Ensure HF rotary frequency buffers stay fp32 across module-wide casts."""

    def _apply(self, fn: Any, recurse: bool = True):
        fp32_buffers = {
            name: buf.detach().clone().to(torch.float32)
            for name, buf in self.named_buffers(recurse=False)
            if name in ("inv_freq", "original_inv_freq")
        }
        result = super()._apply(fn, recurse=recurse)
        for name, fp32_buffer in fp32_buffers.items():
            current = getattr(self, name)
            self.register_buffer(name, fp32_buffer.to(device=current.device), persistent=False)
        return result


class Qwen3OmniMoeThinkerTextModel(
    nn.Module
):  # corresponding to qwen3_moe/model.py Qwen3MoeModel, diff: use MRopeRotaryEmbedding instead of RotaryEmbedding
    """Qwen3OmniMoe Thinker Text Model with MRoPE and sparse MoE layers."""

    def __init__(
        self,
        config: Qwen3OmniMoeTextConfig,
        backend: BackendConfig,
        *,
        moe_config: MoEConfig | None = None,
        moe_overrides: dict | None = None,
    ):
        super().__init__()
        self.backend = backend
        self.config = config
        if moe_config is not None and moe_overrides is not None:
            raise ValueError("Cannot pass both moe_config and moe_overrides; use one or the other.")

        # Map HF Qwen3OmniMoe config -> our MoE wrapper
        self.padding_idx = getattr(config, "pad_token_id", None)
        self.vocab_size = config.vocab_size

        # Resolve model dtype once; thread it explicitly to every sub-module
        # so fp32 master weights work even when construction is not wrapped in
        # local_torch_dtype().
        model_dtype = get_dtype(getattr(config, "torch_dtype", None), torch.bfloat16)

        moe_defaults = dict(
            dim=config.hidden_size,
            inter_dim=config.intermediate_size,
            moe_inter_dim=getattr(config, "moe_intermediate_size", config.intermediate_size),
            n_routed_experts=getattr(config, "num_experts", 0),
            n_shared_experts=0,
            n_activated_experts=getattr(config, "num_experts_per_tok", 1),
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=True,
            gate_bias_update_factor=0.0,
            score_func="softmax",
            route_scale=1.0,
            aux_loss_coeff=getattr(config, "router_aux_loss_coef", 0.0),
            norm_topk_prob=getattr(config, "norm_topk_prob", False),
            expert_bias=False,
            router_bias=False,
            expert_activation="swiglu",
            softmax_before_topk=True,
            dtype=model_dtype,
        )
        if moe_overrides:
            moe_defaults.update(moe_overrides)
        self.moe_config = moe_config or MoEConfig(**moe_defaults)

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx, dtype=model_dtype)
        self.layers = nn.ModuleList(
            [Block(layer_id, config, self.moe_config, backend) for layer_id in range(config.num_hidden_layers)]
        )
        self.norm = initialize_rms_norm_module(
            backend.rms_norm, config.hidden_size, eps=config.rms_norm_eps, dtype=model_dtype
        )
        self.rotary_emb = Qwen3OmniMoeThinkerTextRotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        inputs_embeds: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        # args for deepstack
        visual_pos_masks: torch.Tensor | None = None,
        deepstack_visual_embeds: list[torch.Tensor] | None = None,
        **attn_kwargs: Any,
    ) -> torch.Tensor:
        r"""Run the thinker text decoder; packed (THD) input comes back batched.

        Args:
            input_ids: Optional token IDs of shape [batch, sequence], or packed [tokens].
            inputs_embeds: Optional embeddings of shape [batch, sequence, hidden], or packed [tokens, hidden].
            position_ids: Optional positions of shape [batch, sequence] or [axes, batch, sequence], with 3
                multimodal rotary axes (a 4th leading axis is dropped); packed input passes the thinker's
                squeezed positions.
            attention_mask: Tensor of shape [batch, sequence], 1 at valid tokens and 0 at padding; the decoder
                derives the MoE padding mask from it.
            padding_mask: Ignored; the MoE padding mask is derived from attention_mask.
            visual_pos_masks: Optional bool mask of shape [batch, sequence, 1], true at visual placeholder tokens;
                only its [..., 0] slice is read.
            deepstack_visual_embeds: Optional list with one Tensor of shape [visual_tokens, hidden] per DeepStack
                level (https://arxiv.org/abs/2406.04334), taken from successive vision-encoder layers; entry i is
                added to the visual-token hidden states after decoder layer i.
            **attn_kwargs: Backend metadata, including packed sequence boundaries.

        Returns:
            Hidden states of shape [batch, sequence, hidden], or [1, tokens, hidden] for packed input.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        # the hard coded `3` is for temporal, height and width.
        if position_ids is None:
            seq_length = inputs_embeds.shape[1]
            position_ids = (
                torch.arange(seq_length, device=inputs_embeds.device).unsqueeze(0).expand(inputs_embeds.shape[0], -1)
            )
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            position_ids = position_ids[1:]

        padding_mask = attention_mask.bool().logical_not()

        hidden_states = inputs_embeds

        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        half = position_embeddings[0].shape[-1] // 2
        freqs_cis = torch.cat((position_embeddings[0][..., :half], position_embeddings[1][..., :half]), dim=-1)

        # decoder layers
        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_outputs = decoder_layer(
                x=hidden_states,
                freqs_cis=freqs_cis,
                attention_mask=attention_mask,
                padding_mask=padding_mask,
                **attn_kwargs,
            )
            hidden_states = layer_outputs

            # add visual features to the hidden states of first several layers
            if deepstack_visual_embeds is not None and layer_idx in range(len(deepstack_visual_embeds)):
                hidden_states = self._deepstack_process(
                    hidden_states,
                    visual_pos_masks,
                    deepstack_visual_embeds[layer_idx],
                )

        hidden_states = self.norm(hidden_states)
        if hidden_states.dim() == 2:  # packed (THD) [tokens, hidden] -> [1, tokens, hidden]
            hidden_states = hidden_states.unsqueeze(0)
        return hidden_states

    def _deepstack_process(self, hidden_states, visual_pos_masks, visual_embeds):
        visual_pos_masks = visual_pos_masks[..., 0]
        visual_pos_masks = visual_pos_masks.to(hidden_states.device)
        visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
        local_this = hidden_states[visual_pos_masks, :].clone() + visual_embeds
        hidden_states[visual_pos_masks, :] = local_this
        return hidden_states

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device | None = None) -> None:
        buffer_device = buffer_device or torch.device(f"cuda:{torch.cuda.current_device()}")

        with buffer_device:
            if self.embed_tokens is not None:
                nn.init.normal_(self.embed_tokens.weight)
            if self.norm is not None:
                self.norm.reset_parameters()
            # Ensure rotary embedding uses correct device
            self.rotary_emb.device = buffer_device

        for layer in self.layers:
            if layer is not None:
                layer.init_weights(buffer_device=buffer_device)


class Qwen3OmniMoeThinkerForConditionalGeneration(
    HFCheckpointingMixin, HFQwen3OmniMoeThinkerForConditionalGeneration, MoEFSDPSyncMixin
):
    """Qwen3OmniMoe Thinker for Conditional Generation with multimodal support."""

    tie_word_embeddings_support: TieSupport = TieSupport.UNTIED_ONLY

    @dataclass(frozen=True)
    class ModelCapabilities:
        """Declared parallelism capabilities for this model class."""

        supports_tp: bool = False
        supports_cp: bool = False
        supports_pp: bool = False
        supports_ep: bool = True

    @classmethod
    def from_config(
        cls,
        config: Qwen3OmniMoeThinkerConfig,
        moe_config: MoEConfig | None = None,
        backend: BackendConfig | None = None,
        **kwargs,
    ):
        return cls(config, moe_config, backend, **kwargs)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        *model_args,
        **kwargs,
    ):
        config = Qwen3OmniMoeThinkerConfig.from_pretrained(pretrained_model_name_or_path)
        return cls.from_config(config, *model_args, **kwargs)

    def __init__(
        self,
        config: Qwen3OmniMoeThinkerConfig,
        moe_config: MoEConfig | None = None,
        backend: BackendConfig | None = None,
        *,
        logits_dtype: torch.dtype | None = None,
        moe_overrides: dict | None = None,
    ):
        base_config = config.thinker_config if hasattr(config, "thinker_config") else config
        backend = backend or BackendConfig()
        reject_unsupported_tie_word_embeddings(type(self), config)

        # _init_model() only overrides the top-level hf_config.torch_dtype; for
        # Omni configs the real params live under thinker_config.text_config /
        # thinker_config.vision_config, whose torch_dtype still holds the
        # checkpoint's original value. Propagate the user-requested dtype to
        # every nested sub-config that exposes a torch_dtype attribute (both
        # the top-level and the thinker sub-config) so the HF parent, our
        # text backend, and any HF vision / multimodal code agree.
        top_dtype = getattr(config, "torch_dtype", None)
        if top_dtype is not None:
            for parent in (config, base_config):
                for sub_cfg in vars(parent).values():
                    if sub_cfg is not parent and hasattr(sub_cfg, "torch_dtype"):
                        sub_cfg.torch_dtype = top_dtype
            if base_config is not config and getattr(base_config, "torch_dtype", None) != top_dtype:
                base_config.torch_dtype = top_dtype

        super().__init__(base_config)

        self.backend = backend

        text_config = base_config.text_config if hasattr(base_config, "text_config") else base_config
        self.model = Qwen3OmniMoeThinkerTextModel(
            text_config, backend=self.backend, moe_config=moe_config, moe_overrides=moe_overrides
        )
        # transformers 5.22 moved the vision/audio towers into the inner thinker model and
        # routes get_image/get_video/get_audio_features through ``self.model``, which here is
        # the NeMo text model without towers. Build both towers on the thinker, eagerly and
        # under their pre-5.22 names, so they stay registered submodules: weight-initialized,
        # device/dtype-moved, deep-copied, and checkpointed with the rest of the model. Unit
        # tests that stub the HF ``__init__`` pass bare-namespace sub-configs, which
        # ``_from_config`` cannot consume; construction is skipped for those.
        if isinstance(getattr(base_config, "vision_config", None), Qwen3OmniMoeVisionEncoderConfig):
            self.visual = HFQwen3OmniMoeVisionEncoder._from_config(base_config.vision_config)
        if isinstance(getattr(base_config, "audio_config", None), Qwen3OmniMoeAudioEncoderConfig):
            self.audio_tower = HFQwen3OmniMoeAudioEncoder._from_config(base_config.audio_config)
        model_dtype = get_dtype(getattr(text_config, "torch_dtype", None), torch.bfloat16)
        self.lm_head = LMHead(
            text_config.hidden_size, text_config.vocab_size, dtype=model_dtype, logits_dtype=logits_dtype
        )

        self.vocab_size = text_config.vocab_size
        self.pad_token_id = base_config.pad_token_id if base_config.pad_token_id is not None else -1
        self.spatial_merge_size = (
            base_config.vision_config.spatial_merge_size if hasattr(base_config, "vision_config") else 2
        )
        self.rope_deltas = None
        self.num_experts = text_config.num_experts
        self.num_experts_per_tok = text_config.num_experts_per_tok
        self.router_aux_loss_coef = getattr(text_config, "router_aux_loss_coef", 0.0)

        if self.backend.enable_hf_state_dict_adapter:
            self.state_dict_adapter = Qwen3OmniMoeStateDictAdapter(
                text_config,
                self.model.moe_config,
                self.backend,
                dtype=model_dtype,
            )

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def get_audio_features(
        self,
        input_features: torch.Tensor,
        feature_attention_mask: torch.Tensor | None = None,
        audio_feature_lengths: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPooling:
        """Return audio features, calling the audio tower directly.

        transformers 5.22's inherited implementation delegates to ``self.model`` (the
        text model), which has no audio tower; call ``self.audio_tower`` here instead.

        Args:
            input_features: Tensor of shape [batch, mel_bins, frames] with log-mel features.
            feature_attention_mask: Tensor of shape [batch, frames], 1 for valid frames. The
                clip lengths always come from this mask, so it must be given.
            audio_feature_lengths: Unused, as in Transformers, which also recomputes the
                lengths from ``feature_attention_mask``.
            **kwargs: Forwarded to the audio tower.

        Returns:
            The audio tower output. ``last_hidden_state`` and ``pooler_output`` are the same
            Tensor of shape [audio_tokens, hidden]: the tokens of all clips, concatenated in
            batch order.
        """
        if feature_attention_mask is not None:
            audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
            input_features = input_features.permute(0, 2, 1)[feature_attention_mask.bool()].permute(1, 0)
        else:
            audio_feature_lengths = None
        feature_lens = audio_feature_lengths if audio_feature_lengths is not None else feature_attention_mask.sum(-1)
        return self.audio_tower(input_features, feature_lens=feature_lens, return_dict=True, **kwargs)

    def get_placeholder_mask(
        self,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor,
        image_features: torch.Tensor | None = None,
        video_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Obtains multimodal placeholder mask from ``input_ids`` or ``inputs_embeds``.

        Copied from transformers 5.22; the inherited accessor now lives on the text
        model (``self.model``), which does not carry the token ids, so it is defined
        here on the thinker.

        Args:
            input_ids: Tensor of shape [batch, sequence], or ``None`` to find the
                placeholders by comparing ``inputs_embeds`` with their embeddings.
            inputs_embeds: Tensor of shape [batch, sequence, hidden].
            image_features: Tensor of shape [image_tokens, hidden]; its size must match
                the number of image placeholders.
            video_features: Tensor of shape [video_tokens, hidden]; its size must match
                the number of video placeholders.

        Returns:
            The image, video and audio placeholder masks, each a bool Tensor of shape
            [batch, sequence, 1] on the device of ``inputs_embeds``.
        """
        if input_ids is None:
            special_image_mask = inputs_embeds == self.get_input_embeddings()(
                torch.full((), self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_image_mask = special_image_mask.all(-1)
            special_video_mask = inputs_embeds == self.get_input_embeddings()(
                torch.full((), self.config.video_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_video_mask = special_video_mask.all(-1)
            special_audio_mask = (
                inputs_embeds
                == self.get_input_embeddings()(
                    torch.full((), self.config.audio_token_id, dtype=torch.long, device=inputs_embeds.device)
                )
            ).all(-1)
        else:
            special_image_mask = input_ids == self.config.image_token_id
            special_video_mask = input_ids == self.config.video_token_id
            special_audio_mask = input_ids == self.config.audio_token_id

        n_image_tokens = special_image_mask.sum()
        special_image_mask = special_image_mask.unsqueeze(-1).to(inputs_embeds.device)
        if image_features is not None:
            torch_compilable_check(
                n_image_tokens * inputs_embeds.shape[-1] == image_features.numel(),
                f"Image features and image tokens do not match, tokens: {n_image_tokens}, features: {image_features.shape[0]}",
            )

        n_video_tokens = special_video_mask.sum()
        special_video_mask = special_video_mask.unsqueeze(-1).to(inputs_embeds.device)
        if video_features is not None:
            torch_compilable_check(
                n_video_tokens * inputs_embeds.shape[-1] == video_features.numel(),
                f"Video features and video tokens do not match, tokens: {n_video_tokens}, features: {video_features.shape[0]}",
            )

        special_audio_mask = special_audio_mask.unsqueeze(-1).to(inputs_embeds.device)
        return special_image_mask, special_video_mask, special_audio_mask

    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithDeepstackFeatures:
        """Return vision features for images, calling the vision tower directly.

        transformers 5.22's inherited implementation delegates to ``self.model`` (the
        text model), which has no vision tower; call ``self.visual`` here instead.

        Args:
            pixel_values: Tensor of shape [patches, patch_dim] with the flattened patches of
                all images, where patch_dim is channels * temporal_patch_size * patch_size**2.
            image_grid_thw: Tensor of shape [images, 3] with each image's temporal, height
                and width patch counts.
            **kwargs: Forwarded to the vision tower.

        Returns:
            The vision tower output. ``pooler_output`` is a tuple with one Tensor of shape
            [image_tokens, hidden] per image, and ``deepstack_features`` holds one such
            tuple per deepstack layer.
        """
        pixel_values = pixel_values.type(self.visual.dtype)
        vision_outputs = self.visual(pixel_values, grid_thw=image_grid_thw, **kwargs)
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        vision_outputs.pooler_output = torch.split(vision_outputs.pooler_output, split_sizes)
        vision_outputs.deepstack_features = [
            torch.split(feat, split_sizes) for feat in vision_outputs.deepstack_features
        ]
        return vision_outputs

    def get_video_features(
        self,
        pixel_values_videos: torch.Tensor,
        video_grid_thw: torch.Tensor,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithDeepstackFeatures:
        """Return vision features for videos, calling the vision tower directly.

        See :meth:`get_image_features` for why this bypasses the 5.22 ``self.model``
        delegation.

        Args:
            pixel_values_videos: Tensor of shape [patches, patch_dim] with the flattened
                patches of all videos, where patch_dim is
                channels * temporal_patch_size * patch_size**2.
            video_grid_thw: Tensor of shape [videos, 3] with each video's temporal, height
                and width patch counts.
            **kwargs: Forwarded to the vision tower.

        Returns:
            The vision tower output. ``pooler_output`` is a tuple with one Tensor of shape
            [video_tokens, hidden] per video, and ``deepstack_features`` holds one such
            tuple per deepstack layer.
        """
        pixel_values_videos = pixel_values_videos.type(self.visual.dtype)
        vision_outputs = self.visual(pixel_values_videos, grid_thw=video_grid_thw, **kwargs)
        split_sizes = (video_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        vision_outputs.pooler_output = torch.split(vision_outputs.pooler_output, split_sizes)
        vision_outputs.deepstack_features = [
            torch.split(feat, split_sizes) for feat in vision_outputs.deepstack_features
        ]
        return vision_outputs

    def forward(
        self,
        input_ids: torch.Tensor,
        input_features: torch.FloatTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        feature_attention_mask: torch.LongTensor | None = None,
        audio_feature_lengths: torch.LongTensor | None = None,
        position_ids: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        output_router_logits: bool | None = None,
        use_audio_in_video: bool | None = None,
        video_second_per_grid: torch.Tensor | None = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        output_hidden_states: bool | None = None,
        *,
        compute_logits: bool = True,
        **attn_kwargs: Any,
    ) -> torch.Tensor | dict | CausalLMOutputWithPast:
        """Forward pass with multimodal fusion.

        Args:
            input_ids: Integer token IDs of shape [batch, sequence], or packed (THD) IDs of shape [1, tokens],
                which this method squeezes to [tokens].
            input_features: Audio features of shape [audios, mel_bins, frames].
            pixel_values: Packed image patches of shape [image_patches, patch_features],
                where patch_features flattens channels, temporal depth, height, and width.
            pixel_values_videos: Packed video patches of shape [video_patches, patch_features].
            image_grid_thw: Integer temporal/height/width grids of shape [images, 3].
            video_grid_thw: Integer temporal/height/width grids of shape [videos, 3].
            attention_mask: Padding mask of shape [batch, sequence].
            feature_attention_mask: Valid audio frames of shape [audios, frames].
            audio_feature_lengths: Valid frame counts of shape [audios].
            position_ids: Rotary coordinates of shape [3, batch, sequence].
            padding_mask: Optional bool mask of shape [batch, sequence], or [1, tokens] when packed, true at
                padding; the decoder ignores it and derives padding from attention_mask.
            inputs_embeds: Optional embeddings of shape [batch, sequence, hidden].
            labels: Target token IDs of shape [batch, sequence].
            output_router_logits: Whether to output router logits
            use_audio_in_video: Whether audio is in video
            video_second_per_grid: Temporal grid spacing of shape [videos].
            logits_to_keep: Integer count or index tensor of shape [selected_positions].
                If > 0, only compute logits for the last
                ``logits_to_keep`` token positions (0 = all positions). Enables
                memory-efficient fused cross-entropy by letting the recipe request
                a single-position lm_head projection alongside the final hidden
                states.
            compute_logits: Whether to materialize logits. Fused-linear loss callers disable it off-PP when they consume
                the final hidden states directly; the LM head then does not run and the logits are empty, of shape
                [..., 0].
            output_hidden_states: When set, the returned output carries the final
                hidden states (the input to ``lm_head``) so the recipe can run
                fused linear cross-entropy.
            **attn_kwargs: Additional attention arguments

        Returns:
            With labels or ``output_router_logits``, a dict holding ``logits``, a scalar ``loss`` when labels are
            given, a zero ``aux_loss`` when ``output_router_logits`` is set, and ``hidden_states`` when requested;
            otherwise a CausalLMOutputWithPast when hidden states are requested, else the logits Tensor.
            ``logits`` have shape [batch, kept, vocab], or [1, kept, vocab] for packed input, in the head's
            ``logits_dtype`` when set and otherwise in its weight dtype, which autocast may lower; without a head
            (``lm_head`` is None) they are the hidden states. ``hidden_states`` are the final hidden states of
            shape [batch, sequence, hidden], or [1, tokens, hidden] for packed input.
        """
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else getattr(self.config, "output_hidden_states", False)
        )
        if "qkv_format" in attn_kwargs and attn_kwargs["qkv_format"] == "thd":
            input_ids, position_ids, padding_mask, attn_kwargs = squeeze_input_for_thd(
                input_ids, position_ids, padding_mask, attn_kwargs
            )
            attention_mask = None

        chunk_idx = getattr(self, "_vlm_chunk_idx", 0)
        consumed_vlm_chunk = False

        if pixel_values is None:
            image_chunks = getattr(self, "_vlm_pixel_values_chunks", None)
            if image_chunks is not None and chunk_idx < len(image_chunks):
                image_chunk = image_chunks[chunk_idx]
                if image_chunk.numel() > 0:
                    pixel_values = image_chunk
                    image_grid_chunks = getattr(self, "_vlm_image_grid_hws_chunks", None)
                    if image_grid_chunks is not None and chunk_idx < len(image_grid_chunks):
                        image_grid = image_grid_chunks[chunk_idx]
                        if image_grid is not None and image_grid.numel() > 0:
                            if image_grid.shape[-1] == 2:
                                ones = torch.ones(
                                    image_grid.shape[0], 1, dtype=image_grid.dtype, device=image_grid.device
                                )
                                image_grid_thw = torch.cat([ones, image_grid], dim=-1)
                            else:
                                image_grid_thw = image_grid
                consumed_vlm_chunk = True

        if pixel_values_videos is None:
            video_chunks = getattr(self, "_vlm_pixel_values_videos_chunks", None)
            if video_chunks is not None and chunk_idx < len(video_chunks):
                video_chunk = video_chunks[chunk_idx]
                if video_chunk.numel() > 0:
                    pixel_values_videos = video_chunk
                    video_grid_chunks = getattr(self, "_vlm_video_grid_thw_chunks", None)
                    if video_grid_chunks is not None and chunk_idx < len(video_grid_chunks):
                        video_grid_thw = video_grid_chunks[chunk_idx]
                consumed_vlm_chunk = True

        if consumed_vlm_chunk:
            self._vlm_chunk_idx = chunk_idx + 1

        # 1. Get input embeddings
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        visual_embeds_multiscale = None
        visual_pos_masks = None

        # 2. Merge multimodal features
        # Audio
        if input_features is not None:
            audio_features = self.get_audio_features(
                input_features,
                feature_attention_mask=feature_attention_mask,
                audio_feature_lengths=audio_feature_lengths,
            )
            # get_audio_features returns a BaseModelOutputWithPooling (audio_tower's
            # encoder output); extract the hidden state before moving to the embedding
            # device/dtype, matching the .pooler_output extraction used for images/videos
            # below.
            if hasattr(audio_features, "last_hidden_state"):
                audio_features = audio_features.last_hidden_state
            audio_features = audio_features.to(inputs_embeds.device, inputs_embeds.dtype)
            _, _, audio_mask = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(audio_mask, audio_features)

        # Images
        if pixel_values is not None:
            image_features = self.get_image_features(pixel_values, image_grid_thw)
            # transformers >=5.15 returns one tensor per image; earlier versions
            # return them already stacked.
            image_embeds = image_features.pooler_output
            if not torch.is_tensor(image_embeds):
                image_embeds = torch.cat(image_embeds, dim=0)
            image_embeds_multiscale = [
                level if torch.is_tensor(level) else torch.cat(level, dim=0)
                for level in image_features.deepstack_features
            ]
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
            visual_pos_masks = image_mask
            visual_embeds_multiscale = image_embeds_multiscale

        # Videos
        if pixel_values_videos is not None:
            video_features = self.get_video_features(pixel_values_videos, video_grid_thw)
            # transformers >=5.15 returns one tensor per video; earlier versions
            # return them already stacked.
            video_embeds = video_features.pooler_output
            if not torch.is_tensor(video_embeds):
                video_embeds = torch.cat(video_embeds, dim=0)
            video_embeds_multiscale = [
                level if torch.is_tensor(level) else torch.cat(level, dim=0)
                for level in video_features.deepstack_features
            ]
            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

            if visual_embeds_multiscale is None:
                visual_embeds_multiscale = video_embeds_multiscale
                visual_pos_masks = video_mask
            else:
                # Merge image and video multiscale features
                visual_pos_masks = video_mask | image_mask
                visual_embeds_multiscale_joint = ()
                image_mask_joint = image_mask[visual_pos_masks]
                video_mask_joint = video_mask[visual_pos_masks]
                for img_embed, vid_embed in zip(visual_embeds_multiscale, video_embeds_multiscale):
                    embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1])
                    embed_joint[image_mask_joint, :] = img_embed
                    embed_joint[video_mask_joint, :] = vid_embed
                    visual_embeds_multiscale_joint = visual_embeds_multiscale_joint + (embed_joint,)
                visual_embeds_multiscale = visual_embeds_multiscale_joint

        # 3. Compute MRoPE position IDs
        if feature_attention_mask is not None:
            audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
        else:
            audio_feature_lengths = None

        if attention_mask is not None and position_ids is None:
            delta0 = (1 - attention_mask).sum(dim=-1).unsqueeze(1)
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw,
                video_grid_thw,
                attention_mask,
                use_audio_in_video,
                audio_feature_lengths,
                video_second_per_grid,
            )
            rope_deltas = rope_deltas - delta0
            self.rope_deltas = rope_deltas

        # 4. Forward through text model
        hidden = self.model(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            padding_mask=padding_mask,
            deepstack_visual_embeds=visual_embeds_multiscale,
            visual_pos_masks=visual_pos_masks,
            **attn_kwargs,
        )

        if compute_logits:
            logits = hidden if self.lm_head is None else self.lm_head(slice_logits_to_keep(hidden, logits_to_keep))
        else:
            logits = hidden.new_empty((*hidden.shape[:-1], 0))

        # 5. Optionally compute loss/aux outputs
        if labels is not None or output_router_logits:
            output: dict[str, Any] = {"logits": logits}

            aux_loss = None
            if labels is not None:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(shift_logits.view(-1, self.vocab_size), shift_labels.view(-1))

                if output_router_logits:
                    aux_loss = torch.tensor(0.0, device=logits.device)
                    loss = loss + self.router_aux_loss_coef * aux_loss
                    output["aux_loss"] = aux_loss

                output["loss"] = loss
            elif output_router_logits:
                aux_loss = torch.tensor(0.0, device=logits.device)
                output["aux_loss"] = aux_loss

            if output_hidden_states:
                output["hidden_states"] = hidden

            return output

        if output_hidden_states:
            return CausalLMOutputWithPast(logits=logits, hidden_states=hidden)

        return logits

    @torch.no_grad()
    def initialize_weights(
        self, buffer_device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        buffer_device = buffer_device or torch.device(f"cuda:{torch.cuda.current_device()}")
        text_config = self.config.text_config if hasattr(self.config, "text_config") else self.config

        with buffer_device:
            self.model.init_weights(buffer_device=buffer_device)
            final_out_std = text_config.hidden_size**-0.5
            cutoff_factor = 3
            if self.lm_head is not None:
                nn.init.trunc_normal_(
                    self.lm_head.weight,
                    mean=0.0,
                    std=final_out_std,
                    a=-cutoff_factor * final_out_std,
                    b=cutoff_factor * final_out_std,
                )

        cast_model_to_dtype(self, dtype)
        with buffer_device:
            # Ensure rotary embedding uses correct device after dtype move
            self.model.rotary_emb.device = buffer_device


ModelClass = Qwen3OmniMoeThinkerForConditionalGeneration
