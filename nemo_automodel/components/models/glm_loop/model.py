# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Copyright 2026 The HuggingFace Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 training model with a recurrent central stack of shared physical layers.

The mRoPE axis assignment is adapted from GlmLoopRotaryEmbedding.compute_mrope_axes.
Loop and gate semantics also follow the Apache-2.0 Transformers reference at
https://github.com/huggingface/transformers/blob/253bd4a79290501c0b8872347e2ce5a15a237566/src/transformers/models/glm_loop/modeling_glm_loop.py.
"""

from __future__ import annotations

import math
from copy import copy
from typing import TypedDict, Unpack

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast

from nemo_automodel.components.distributed.context_parallel.sharder import ContextParallelSharder
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.glm5_next.vision import Glm5NextVisionModel
from nemo_automodel.components.models.glm_loop.config import GlmLoopConfig, GlmLoopTextConfig
from nemo_automodel.components.models.glm_loop.flops import model_flops
from nemo_automodel.components.models.glm_loop.layers import GlmLoopBlock
from nemo_automodel.components.models.glm_loop.state_dict_adapter import GlmLoopStateDictAdapter
from nemo_automodel.components.models.glm_moe_dsa.model import (
    GlmDsaBlockKwargs,
    GlmDsaPackedInputs,
    GlmMoeDsaForCausalLM,
    GlmMoeDsaModel,
)
from nemo_automodel.components.models.qwen3_8_flash_next.vision import qwen3_8_flash_next_image_position_ids
from nemo_automodel.components.moe.config import MoEConfig


class _InitKwargs(TypedDict, total=False):
    moe_config: MoEConfig | None
    backend: BackendConfig | None
    logits_dtype: torch.dtype | None
    moe_overrides: dict[str, bool | int | float | str] | None


class _ForwardKwargs(GlmDsaPackedInputs, total=False):
    labels: torch.Tensor
    seq_lens: torch.Tensor
    seq_lens_padded: torch.Tensor
    padding_mask: torch.Tensor | None
    inputs_embeds: torch.Tensor | None


class _RawBatch(_ForwardKwargs, total=False):
    input_ids: torch.Tensor
    position_ids: torch.Tensor | None
    attention_mask: torch.Tensor | None
    pixel_values: torch.Tensor | None
    image_grid_thw: torch.Tensor | None
    pixel_values_videos: torch.Tensor | None
    video_grid_thw: torch.Tensor | None


class GlmLoopTextModel(GlmMoeDsaModel):
    """One parameter set per physical layer, with the loop's selections and latent K/V reused across passes."""

    block_cls = GlmLoopBlock
    config: GlmLoopTextConfig

    def __init__(
        self,
        config: GlmLoopTextConfig,
        backend: BackendConfig,
        *,
        moe_config: MoEConfig | None = None,
        moe_overrides: dict[str, bool | int | float | str] | None = None,
    ) -> None:
        super().__init__(config, backend, moe_config=moe_config, moe_overrides=moe_overrides)
        self.embed_tokens.padding_idx = config.pad_token_id
        self.loop_damp_gates = nn.ModuleDict(
            {
                str(cycle): nn.Linear(config.hidden_size, 1, dtype=self.embed_tokens.weight.dtype)
                for cycle in range(config.loop_cycles)
            }
        )
        self._reset_gates()
        self.visual: Glm5NextVisionModel | None = None

        # The reference assigns frequency pairs round-robin, advancing past an exhausted axis.
        remaining = list(config.rope_parameters["mrope_section"])
        axes = []
        for pair in range(sum(remaining)):
            axis = pair % 3
            while remaining[axis] == 0:
                axis = (axis + 1) % 3
            axes.append(axis)
            remaining[axis] -= 1
        self._mrope_axes = tuple(axes)

    @torch.no_grad()
    def _reset_gates(self) -> None:
        for gate in self.loop_damp_gates.values():
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, -math.log(self.config.loop_cycles - 1))

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device | None = None) -> None:
        """Initialize local stage parameters and materialize configuration-derived rotary frequencies in FP32."""
        super().init_weights(buffer_device)
        self._reset_gates()
        device = buffer_device or torch.device("cuda", torch.cuda.current_device())
        dim = self.config.qk_rope_head_dim
        self.freqs = self.config.rope_parameters["rope_theta"] ** (
            -torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim
        )
        if self.visual is not None:
            self.visual.init_weights(device, self.visual.config.initializer_range)
            # Nonpersistent buffers are empty after meta -> to_empty(). Build from the vision config.
            rotary_dim = self.visual.config.hidden_size // self.visual.config.num_heads // 2
            self.visual.rotary_pos_emb.inv_freq = 10000.0 ** (
                -torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32) / rotary_dim
            )

    def _position_frequencies(self, position_ids: torch.Tensor, *, qkv_format: str, cp_size: int) -> torch.Tensor:
        """Assign each rotary frequency to the checkpoint's temporal, height or width axis.

        Args:
            position_ids: [batch, sequence] or [tokens] for text. Image positions are [3, batch, sequence],
                optionally prefixed with text positions to give [4, batch, sequence].
            qkv_format: BSHD or THD layout.
            cp_size: Context parallel degree.

        Returns:
            Rotary phases [batch, sequence, rotary_pairs] or [tokens, rotary_pairs].
        """
        if position_ids.ndim != 3:
            return super()._position_frequencies(position_ids, qkv_format=qkv_format, cp_size=cp_size)
        if position_ids.shape[0] not in (3, 4) or qkv_format != "bshd" or self.backend.rope_fusion:
            raise ValueError("GLM-5.4 multi-axis RoPE requires [3 or 4, batch, sequence] positions and unfused BSHD.")
        axes = torch.tensor(self._mrope_axes, device=position_ids.device)
        positions = position_ids[-3:].index_select(0, axes).permute(1, 2, 0)
        angles = positions.float() * self.freqs.to(position_ids.device)
        return torch.polar(torch.ones_like(angles), angles)

    def _check_loop_partition(self) -> None:
        start = self.config.loop_prelude_layers
        stop = start + self.config.loop_layers
        local_count = sum(str(i) in self.layers for i in range(start, stop))
        if local_count not in (0, self.config.loop_layers):
            raise ValueError(f"Pipeline split divides the GLM-5.4 recurrent region [{start}, {stop}).")
        gates = self.config.loop_cycles if local_count else 0
        if len(self.loop_damp_gates) != gates:
            raise ValueError("The pipeline stage owning every GLM-5.4 loop layer must also own model.loop_damp_gates.")

    def _run_layers(
        self,
        h: torch.Tensor,
        prev_topk_indices: torch.Tensor | None,
        **block_kwargs: Unpack[GlmDsaBlockKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Execute prelude, recurrent region, and coda layers owned by this stage.

        Args:
            h: Hidden states [batch, sequence, hidden] or [tokens, hidden].
            prev_topk_indices: IndexShare carry [batch, sequence, k] or [tokens, 1, k].
            **block_kwargs: Rotary phases per token, attention masks, and packed layout metadata.

        Returns:
            Updated hidden states and the latest first-pass IndexShare tensor with the input layouts.
        """
        self._check_loop_partition()
        start = self.config.loop_prelude_layers
        stop = start + self.config.loop_layers
        topk = prev_topk_indices
        for name, layer in self.layers.items():
            layer_idx = int(name)
            if layer_idx < start or layer_idx >= stop:
                h, topk, _ = layer(h, prev_topk_indices=topk, **block_kwargs)
            elif layer_idx == start:
                prefix = []
                for cycle, gate in enumerate(self.loop_damp_gates.values()):
                    cycle_input = h
                    beta = torch.sigmoid(gate(F.rms_norm(cycle_input, (cycle_input.shape[-1],))))
                    for offset, physical_idx in enumerate(range(start, stop)):
                        layer_topk, layer_kv = (topk, None) if cycle == 0 else prefix[offset]
                        h, selected, kv = self.layers[str(physical_idx)](
                            h,
                            prev_topk_indices=layer_topk,
                            loop_prefix_kv=layer_kv,
                            save_kv=cycle == 0,
                            **block_kwargs,
                        )
                        if cycle == 0:
                            prefix.append((selected, kv))
                            topk = selected
                    h = cycle_input + beta * (h - cycle_input)
        return h, topk


class GlmLoopForConditionalGeneration(GlmMoeDsaForCausalLM):
    """GLM-5.4 text and image model with native packed DSA, expert parallelism, and pipeline transport."""

    ModelCapabilities = GlmMoeDsaForCausalLM.ModelCapabilities
    flops_formula = staticmethod(model_flops)
    decoder_cls = GlmLoopTextModel
    adapter_cls = GlmLoopStateDictAdapter
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "indexer.k_norm", "rotary_pos_emb"]
    _packed_cp_attn_backends = ("sdpa", "cudnn", "tilelang")
    _pp_keep_self_forward = True
    _owns_packed_attention = True
    _owns_cp_attention = True
    supports_thd = True

    def __init__(
        self,
        config: GlmLoopConfig,
        moe_config: MoEConfig | None = None,
        backend: BackendConfig | None = None,
        *,
        logits_dtype: torch.dtype | None = None,
        moe_overrides: dict[str, bool | int | float | str] | None = None,
    ) -> None:
        super().__init__(
            config.text_config,
            moe_config,
            backend or BackendConfig(attn="sdpa"),
            logits_dtype=logits_dtype,
            moe_overrides=moe_overrides,
        )
        self.config = config
        vision = copy(config.vision_config)
        # The shared encoder always clamps. An infinite bound implements the released model's disabled clamp.
        if vision.swiglu_limit is None or vision.swiglu_limit <= 0:
            vision.swiglu_limit = math.inf
        self.model.visual = Glm5NextVisionModel(vision)
        self.model.visual.merger.post_projection_norm.eps = vision.rms_norm_eps

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str, *args: MoEConfig | BackendConfig | None, **kwargs: Unpack[_InitKwargs]
    ) -> GlmLoopForConditionalGeneration:
        """Construct the model for AutoModel's native distributed checkpoint loader."""
        return cls.from_config(GlmLoopConfig.from_pretrained(pretrained_model_name_or_path), *args, **kwargs)

    def prepare_model_inputs_for_cp(
        self,
        batch: _RawBatch,
        *,
        num_chunks: int = 1,
    ) -> dict[str, ContextParallelSharder]:
        """Validate raw packed text before the GLM sharder selects local token rows.

        Args:
            batch: Raw token IDs, labels and positions [batch, sequence] plus document lengths [batch, documents].
                Image grids [images, 3], flattened patches [patches, patch_features], multi-axis positions
                [3, batch, sequence] and explicit masks are unsupported for this packed path.
            num_chunks: Number of native pipeline microbatches.

        Returns:
            Native GLM packed batch sharder and per-rank token layout.
        """
        positions = batch.get("position_ids")
        if (
            batch.get("pixel_values") is not None
            or batch.get("image_grid_thw") is not None
            or batch.get("pixel_values_videos") is not None
            or batch.get("video_grid_thw") is not None
            or (positions is not None and positions.ndim == 3)
        ):
            raise NotImplementedError(
                "GLM-5.4 packed/CP training supports text only; image inputs require unpacked BSHD."
            )
        if batch.get("attention_mask") is not None:
            raise ValueError(
                "GLM-5.4 packed THD uses document lengths and padding_mask; explicit attention_mask is unsupported."
            )
        if batch.get("qkv_format") != "thd":
            raise ValueError("GLM-5.4 context parallelism requires packed THD input.")
        return super().prepare_model_inputs_for_cp(batch, num_chunks=num_chunks)

    def customize_pipeline_stage_modules(
        self,
        module_names_per_stage: list[list[str]],
        *,
        layers_prefix: str,
        text_model: nn.Module,
    ) -> list[list[str]]:
        """Assign physical layers in order, retaining the complete recurrent region and its gates on one stage."""
        prefix = layers_prefix + "layers."
        cfg = self.config.text_config
        start, stop = cfg.loop_prelude_layers, cfg.loop_prelude_layers + cfg.loop_layers
        # Cut nearest each proposed boundary while reserving one unsplittable unit for each remaining stage.
        boundaries = [*range(start + 1), *range(stop, cfg.num_hidden_layers + 1)]
        count = len(module_names_per_stage)
        if len(boundaries) <= count:
            raise ValueError(f"At most {len(boundaries) - 1} pipeline stages can keep the GLM-5.4 loop together.")
        result = []
        begin = proposed = boundary_index = 0
        for stage_index, names in enumerate(module_names_per_stage):
            proposed += sum(name.startswith(prefix) for name in names)
            candidates = range(boundary_index + 1, len(boundaries) - (count - stage_index - 1))
            boundary_index = min(candidates, key=lambda idx: abs(boundaries[idx] - proposed))
            end = boundaries[boundary_index]
            local_names = [name for name in names if not name.startswith(prefix)]
            local_names.extend(prefix + str(i) for i in range(begin, end))
            if begin <= start < end:
                local_names.append(layers_prefix + "loop_damp_gates")
            result.append(local_names)
            begin = end
        return result

    def get_rope_index(
        self,
        input_ids: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
        image_grid_thw: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build positions for rows of text and single-frame images.

        Args:
            input_ids: Tokens [batch, sequence].
            mm_token_type_ids: Modality [batch, sequence], zero for text and one for image patches.
            image_grid_thw: Unmerged frame/height/width dimensions [images, 3].
            attention_mask: Optional valid-token mask [batch, sequence].

        Returns:
            Integer positions [3, batch, sequence] and next-position offsets [batch, 1].
        """
        positions = qwen3_8_flash_next_image_position_ids(
            mm_token_type_ids,
            image_grid_thw if image_grid_thw is not None else input_ids.new_empty((0, 3)),
            attention_mask,
            spatial_merge_size=self.config.vision_config.spatial_merge_size,
        )
        tokens = input_ids.shape[1] if attention_mask is None else attention_mask.bool().sum(dim=1)
        return positions, (positions.amax(dim=(0, 2)) + 1 - tokens).unsqueeze(1)

    def forward(
        self,
        input_ids: torch.Tensor,
        *carry: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        output_hidden_states: bool | None = None,
        **kwargs: Unpack[_ForwardKwargs],
    ) -> CausalLMOutputWithPast | tuple[torch.Tensor, ...] | torch.Tensor:
        """Decode a text or image-text training batch.

        Args:
            input_ids: Tokens [batch, sequence], or prior stage activations [..., hidden].
            *carry: Optional prior pipeline stage's top-k indices [..., k].
            position_ids: Text positions [batch, sequence] or multi-axis positions [3 or 4, batch, sequence].
            attention_mask: Optional mask [batch, sequence] marking real tokens.
            pixel_values: Flattened image patches [patches, channels * temporal_patch * patch_size**2].
            image_grid_thw: Unmerged patch-grid dimensions [images, 3].
            mm_token_type_ids: Modality [batch, sequence], zero for text and one for images.
            pixel_values_videos: Video patches; video training is unsupported.
            logits_to_keep: Positions [kept_tokens], zero for all logits, or final token count.
            output_hidden_states: Return decoder states for the native linear-CE loss.
            **kwargs: Decoder inputs including per-token padding mask, packed boundaries and CP metadata.

        Returns:
            Output with logits [batch, sequence, vocab] or native pipeline activations and top-k carry.
        """
        if kwargs.get("qkv_format") == "thd":
            if kwargs.get("cu_seqlens") is None:
                raise ValueError(
                    "GLM-5.4 THD requires cu_seqlens. Prepare raw seq_lens with the native THD batch path."
                )
            if attention_mask is not None:
                raise ValueError(
                    "GLM-5.4 THD uses cu_seqlens, cu_seqlens_padded and padding_mask; an explicit attention_mask is unsupported."
                )
        if kwargs.get("qkv_format") != "thd" and (
            int(kwargs.get("cp_size", 1)) > 1 or kwargs.get("_glm_dsa_cp_group") is not None
        ):
            raise ValueError("GLM-5.4 context parallelism requires packed THD input.")
        if pixel_values_videos is not None:
            raise NotImplementedError("GLM-5.4 video finetuning is unsupported.")
        if kwargs.get("qkv_format") == "thd" and self.backend.attn == "sdpa" and self._is_pipeline_parallel_stage():
            raise NotImplementedError("Packed GLM-5.4 pipeline stages require cuDNN or TileLang attention.")
        if pixel_values is not None:
            if self._is_pipeline_parallel_stage() or kwargs.get("qkv_format") == "thd":
                raise NotImplementedError("GLM-5.4 image finetuning requires unpacked BSHD inputs with PP=CP=1.")
            if image_grid_thw is None:
                raise ValueError("image_grid_thw is required with GLM-5.4 image patches.")
            image_mask = input_ids == self.config.image_token_id
            if position_ids is None:
                types = image_mask.long() if mm_token_type_ids is None else mm_token_type_ids
                position_ids, _ = self.get_rope_index(input_ids, types, image_grid_thw, attention_mask)
            if position_ids.ndim != 3:
                raise ValueError("GLM-5.4 image inputs require three-axis rotary positions.")
            embeddings = self.model.embed_tokens(input_ids)
            features = self.model.visual(pixel_values, image_grid_thw).pooler_output.to(embeddings)
            if int(image_mask.sum()) != features.shape[0]:
                raise ValueError("Image placeholder count differs from the number of merged vision features.")
            kwargs["inputs_embeds"] = embeddings.masked_scatter(image_mask.unsqueeze(-1), features)
        return super().forward(
            input_ids,
            *carry,
            position_ids=position_ids,
            attention_mask=attention_mask,
            logits_to_keep=logits_to_keep,
            output_hidden_states=output_hidden_states,
            **kwargs,
        )


ModelClass = GlmLoopForConditionalGeneration
