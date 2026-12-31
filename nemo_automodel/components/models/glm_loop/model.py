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
from collections.abc import Callable
from contextlib import AbstractContextManager
from copy import copy
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple, TypedDict, Unpack

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.nn import functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast

from nemo_automodel.components.distributed.context_parallel.sharder import ContextParallelSharder, ShardLayout
from nemo_automodel.components.distributed.cp_vision_frame_shard import maybe_distribute_visual
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.glm5_next.vision import Glm5NextVisionModel
from nemo_automodel.components.models.glm_loop.config import GlmLoopConfig, GlmLoopTextConfig
from nemo_automodel.components.models.glm_loop.flops import model_flops
from nemo_automodel.components.models.glm_loop.layers import GlmLoopBlock
from nemo_automodel.components.models.glm_loop.state_dict_adapter import GlmLoopStateDictAdapter
from nemo_automodel.components.models.glm_moe_dsa.cp import glm_thd_padding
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


class _ImageInputs(NamedTuple):
    # The common THD wrapper squeezes tensor kwargs. A grid with one image must stay [1, 3].
    pixels: torch.Tensor
    grid: torch.Tensor
    mask: torch.Tensor
    indices: torch.Tensor | None


class _ForwardKwargs(GlmDsaPackedInputs, total=False):
    labels: torch.Tensor
    seq_lens: torch.Tensor
    seq_lens_padded: torch.Tensor
    padding_mask: torch.Tensor | None
    inputs_embeds: torch.Tensor | None


class _DecoderKwargs(_ForwardKwargs, total=False):
    position_ids: torch.Tensor | None
    attention_mask: torch.Tensor | None
    prev_topk_indices: torch.Tensor | None


class _RawBatch(_ForwardKwargs, total=False):
    input_ids: torch.Tensor
    position_ids: torch.Tensor | None
    attention_mask: torch.Tensor | None
    pixel_values: torch.Tensor | None
    mm_token_type_ids: torch.Tensor | None
    image_grid_thw: torch.Tensor | None
    pixel_values_videos: torch.Tensor | None
    video_grid_thw: torch.Tensor | None


_ImageShardResult = tuple[
    Callable[[], AbstractContextManager],
    dict[str, torch.Tensor | int | str | bool | torch.distributed.ProcessGroup],
    ShardLayout | None,
]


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
                for cycle in range(config.loop_config["num_passes"])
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

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        image_inputs: _ImageInputs | None = None,
        **kwargs: Unpack[_DecoderKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Embed image patches inside the FSDP unit owning the vision stem and merger.

        Args:
            input_ids: Local text tokens [batch, sequence] or [tokens], or pipeline activations.
            image_inputs: Global image patches and grids, local placeholder mask and feature indices.
            **kwargs: Decoder positions, padding and packed attention metadata.

        Returns:
            Final decoder activations and the latest sparse key selection.
        """
        if image_inputs is not None:
            embeddings = self.embed_tokens(input_ids)
            features = maybe_distribute_visual(self.visual, image_inputs.pixels, image_inputs.grid).pooler_output
            if image_inputs.indices is not None:
                features = features.index_select(0, image_inputs.indices)
            features = features.to(embeddings)
            mask = image_inputs.mask.reshape_as(input_ids)
            if int(mask.sum()) != features.shape[0]:
                raise ValueError("Image placeholder count differs from the number of merged vision features.")
            kwargs["inputs_embeds"] = embeddings.masked_scatter(mask.unsqueeze(-1), features)
        return super().forward(input_ids, **kwargs)

    @torch.no_grad()
    def _reset_gates(self) -> None:
        bias = -math.log(self.config.loop_config["num_passes"] - 1)
        for gate in self.loop_damp_gates.values():
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, bias)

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
            # Preserve the encoder's FP32 reciprocal after exponentiation. A negative exponent
            # rounds four frequencies differently and changes BF16 attention in the first block.
            exponent = torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32) / rotary_dim
            self.visual.rotary_pos_emb.inv_freq = 1.0 / (self.visual.config.rope_parameters["rope_theta"] ** exponent)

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
        if position_ids.shape[0] not in (3, 4) or self.backend.rope_fusion:
            raise ValueError("GLM-5.4 multi-axis RoPE requires [3 or 4, batch, sequence] positions and unfused RoPE.")
        axes = torch.tensor(self._mrope_axes, device=position_ids.device)
        positions = position_ids[-3:].index_select(0, axes).permute(1, 2, 0)
        if qkv_format == "thd":
            if positions.shape[0] != 1:
                raise ValueError("Packed GLM-5.4 rotary positions require one flattened token stream.")
            positions = positions.squeeze(0)
        angles = positions.float() * self.freqs.to(position_ids.device)
        return torch.polar(torch.ones_like(angles), angles)

    def _check_loop_partition(self, core: range) -> None:
        local_count = sum(str(i) in self.layers for i in core)
        if local_count not in (0, len(core)):
            raise ValueError(f"Pipeline split divides the GLM-5.4 recurrent region [{core.start}, {core.stop}).")
        gates = self.config.loop_config["num_passes"] if local_count else 0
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
        core = self.config.loop_core_layers
        self._check_loop_partition(core)
        topk = prev_topk_indices
        for name, layer in self.layers.items():
            layer_idx = int(name)
            if layer_idx not in core:
                h, topk, _ = layer(h, prev_topk_indices=topk, **block_kwargs)
            elif layer_idx == core.start:
                prefix = []
                for cycle, gate in enumerate(self.loop_damp_gates.values()):
                    cycle_input = h
                    gate_in = F.rms_norm(cycle_input, (cycle_input.shape[-1],))
                    if gate_in.dtype != gate.weight.dtype:
                        gate_in = gate_in.to(gate.weight.dtype)
                    beta = torch.sigmoid(gate(gate_in))
                    for offset, physical_idx in enumerate(core):
                        layer_topk, layer_kv = (topk, None) if cycle == 0 else prefix[offset]
                        h, selected, kv = self.layers[str(physical_idx)](
                            h,
                            prev_topk_indices=layer_topk,
                            loop_prefix_kv=layer_kv,
                            save_kv=cycle == 0,
                            loop_visit=cycle,
                            **block_kwargs,
                        )
                        if cycle == 0:
                            prefix.append((selected, kv))
                            topk = selected
                    h = cycle_input + beta * (h - cycle_input)
        return h, topk


class GlmLoopForConditionalGeneration(GlmMoeDsaForCausalLM):
    """GLM-5.4 text and image model with native packed DSA, expert parallelism, and pipeline transport."""

    @dataclass(frozen=True)
    class ModelCapabilities(GlmMoeDsaForCausalLM.ModelCapabilities):
        """Shard whole images within the same CP group as the text queries."""

        supports_cp_vision_frame_sharding: bool = True
        provides_thd_padding: bool = True

    @property
    def thd_padding(self) -> Callable[[int], tuple[int, int]]:
        """Bind the CP layout without passing the model to dataloader workers."""
        return partial(glm_thd_padding, self.backend.cp_query_layout)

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
        """Select the native packed layout, retaining the global image order across query shards.

        Args:
            batch: Global token IDs, labels and text positions [batch, sequence], real and padded
                lengths [batch, documents], optional grid [images, 3] and pixel values [patches, patch_dim].
            num_chunks: Number of pipeline microbatches. Image training requires one.

        Returns:
            The native GLM batch sharder with document-local multimodal positions for image packs.
        """
        if batch.get("pixel_values_videos") is not None or batch.get("video_grid_thw") is not None:
            raise NotImplementedError("GLM-5.4 video finetuning is unsupported.")
        if batch.get("attention_mask") is not None:
            raise ValueError("GLM-5.4 packed THD uses document lengths instead of an explicit attention_mask.")
        if batch.get("qkv_format") != "thd":
            raise ValueError("GLM-5.4 context parallelism requires packed THD input.")
        # Validate each row before THD flattens the batch. A too-long row followed by a
        # too-short row can have the right total while allowing attention across examples.
        real, slots = batch["seq_lens"], batch["seq_lens_padded"]
        ids = batch["input_ids"]
        if real.shape != slots.shape or real.ndim != 2 or real.shape[0] != ids.shape[0]:
            raise ValueError("GLM-5.4 requires matching document lengths per batch row.")
        sentinel = (real == -1000) & (slots == -1000)
        valid = sentinel | ((real >= 0) & (real <= slots))
        covered = slots.masked_fill(sentinel, 0).sum(dim=1) == ids.shape[1]
        if not (valid.all() & covered.all()):
            raise ValueError("Packed document lengths must cover each batch row without crossing row boundaries.")
        prepared = super().prepare_model_inputs_for_cp(batch, num_chunks=num_chunks)
        if batch.get("pixel_values") is None and batch.get("image_grid_thw") is None:
            positions = batch.get("position_ids")
            if positions is not None and positions.ndim == 3:
                # Text-only packs from a VLM collator repeat text positions on all three axes.
                if positions.shape[0] not in (3, 4) or not torch.equal(
                    positions[-3:], positions[-1:].expand_as(positions[-3:])
                ):
                    raise ValueError("Text-only GLM-5.4 packs require identical spatial and temporal positions.")
                batch["position_ids"] = positions[-1]
            return prepared
        if batch.get("pixel_values") is None or batch.get("image_grid_thw") is None:
            raise ValueError("GLM-5.4 image training requires both pixel_values and image_grid_thw.")
        if num_chunks != 1 or self._is_pipeline_parallel_stage():
            raise NotImplementedError("Packed GLM-5.4 image training requires PP=1.")
        strategy = prepared["cp_sharder"]
        strategy.shard_batch = partial(self._shard_image_batch, strategy.shard_batch)
        return prepared

    def _shard_image_batch(
        self,
        shard_text: Callable[..., _ImageShardResult],
        cp_mesh: DeviceMesh | None,
        tp_mesh: DeviceMesh | None,
        batch: _RawBatch,
        *,
        loss_mask: torch.Tensor | None = None,
        padding_token_id: int = 0,
    ) -> _ImageShardResult:
        """Apply the text sharding layout to image positions and merged feature indices.

        Args:
            shard_text: Native GLM THD sharder.
            cp_mesh: Context parallel mesh, or None for CP1.
            tp_mesh: Tensor parallel mesh passed to the text sharder.
            batch: Global IDs, labels and text positions [batch, sequence], real and padded lengths
                [batch, documents], grid [images, 3] and pixels [patches, patch_dim].
            loss_mask: Optional global loss weights [batch, sequence].
            padding_token_id: Token used to fill empty slots.

        Returns:
            Training context factory, local THD batch and token layout. In addition to local IDs and
            labels [tokens], the batch carries positions [3, 1, tokens], global feature indices
            [local_image_tokens], the unsharded pixels and grids, and global cumulative lengths.
        """
        ids = batch["input_ids"]
        real = batch["seq_lens"]
        slots = batch["seq_lens_padded"]
        valid = real >= 0
        positions = self._packed_image_positions(ids, batch["image_grid_thw"], real[valid], slots[valid])
        # The text sharder handles scalar positions. Use its exact generated row indices to
        # project all three global axes and the global merged-feature order onto the local shard.
        ctx, local, layout = shard_text(
            cp_mesh,
            tp_mesh,
            {**batch, "position_ids": positions[0].reshape_as(ids)},
            loss_mask=loss_mask,
            padding_token_id=padding_token_id,
        )
        image = ids.reshape(-1) == self.config.image_token_id
        ordinals = image.long().cumsum(0) - 1
        rows = local.get("_glm_dsa_shard_rows")
        if rows is not None:
            rows = rows.long()
            positions = positions.index_select(-1, rows)
            image = image.index_select(0, rows)
            ordinals = ordinals.index_select(0, rows)
        local["position_ids"] = positions
        local["image_feature_indices"] = ordinals[image]
        local["pixel_values"] = batch["pixel_values"]
        local["image_grid_thw"] = batch["image_grid_thw"]
        return ctx, local, layout

    # The packed path owns positions because it sees the final physical slots and the exact CP
    # row map. A per-sample get_rope_index callback would delegate this to the generic VLM packer.
    def _packed_image_positions(
        self, ids: torch.Tensor, grids: torch.Tensor, lengths: torch.Tensor, slots: torch.Tensor
    ) -> torch.Tensor:
        """Build positions independently inside each document before CP selects token rows.

        Args:
            ids: Global packed IDs [batch, sequence] or [tokens] in physical row order.
            grids: Image patch counts [images, 3] in temporal, height, width order.
            lengths: Real token lengths [documents], excluding metadata padding.
            slots: Physical widths [documents], including alignment and trailing padding.

        Returns:
            Integer positions [3, 1, tokens] in temporal, height, width order with zero padding.
        """
        image = (ids.reshape(-1) == self.config.image_token_id).cpu()
        grids_cpu = grids.cpu()
        merge = self.config.vision_config.spatial_merge_size
        if grids_cpu.ndim != 2 or grids_cpu.shape[1] != 3 or (grids_cpu <= 0).any() or (grids_cpu[:, 1:] % merge).any():
            raise ValueError(
                "Expected positive image_grid_thw with spatial dimensions divisible by spatial_merge_size."
            )
        positions = torch.zeros((3, 1, image.numel()), dtype=torch.long)
        start = next_grid = 0
        for count, width in zip(lengths.tolist(), slots.tolist(), strict=True):
            if not 0 <= count <= width or start + width > image.numel() or image[start + count : start + width].any():
                raise ValueError("Invalid packed image document lengths or image placeholder in padding.")
            mask = image[start : start + count]
            runs = int(mask.sum()) if count <= 1 else int(mask[0]) + int((mask[1:] & ~mask[:-1]).sum())
            positions[..., start : start + count] = qwen3_8_flash_next_image_position_ids(
                mask.long().unsqueeze(0), grids_cpu[next_grid : next_grid + runs], None, spatial_merge_size=merge
            )
            start += width
            next_grid += runs
        if start != image.numel() or next_grid != len(grids_cpu):
            raise ValueError("Packed document boundaries or image grids do not cover the batch.")
        return positions.to(ids.device)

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
        core = cfg.loop_core_layers
        # Cut nearest each proposed boundary while reserving one unsplittable unit for each remaining stage.
        boundaries = [*range(core.start + 1), *range(core.stop, cfg.num_hidden_layers + 1)]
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
            if begin <= core.start < end:
                local_names.append(layers_prefix + "loop_damp_gates")
            result.append(local_names)
            begin = end
        return result

    def forward(
        self,
        input_ids: torch.Tensor,
        *carry: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        image_feature_indices: torch.Tensor | None = None,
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
            image_feature_indices: Global merged-feature rows for this CP rank's local placeholders.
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
        if image_grid_thw is not None and pixel_values is None:
            raise ValueError("GLM-5.4 image grids require pixel_values.")
        if pixel_values is not None:
            if self._is_pipeline_parallel_stage():
                raise NotImplementedError("GLM-5.4 image training requires PP=1.")
            if image_grid_thw is None:
                raise ValueError("image_grid_thw is required with GLM-5.4 image patches.")
            image_mask = input_ids == self.config.image_token_id
            if kwargs.get("qkv_format") == "thd" and image_feature_indices is None:
                if int(kwargs.get("cp_size", 1)) > 1 or kwargs.get("_glm_dsa_cp_group") is not None:
                    raise ValueError("Packed image CP requires the GLM model's batch sharder.")
                cu = kwargs["cu_seqlens"].reshape(-1)
                padded = kwargs.get("cu_seqlens_padded", cu).reshape(-1)
                lengths = cu.diff()
                padding = kwargs.get("padding_mask")
                if padding is not None:
                    # Native THD may absorb trailing padding into the final attention segment.
                    valid_prefix = F.pad((~padding.reshape(-1).bool()).long().cumsum(0), (1, 0))
                    lengths = valid_prefix.index_select(0, padded.long()).diff()
                position_ids = self._packed_image_positions(input_ids, image_grid_thw, lengths, padded.diff())
            elif position_ids is None:
                types = image_mask.long() if mm_token_type_ids is None else mm_token_type_ids
                position_ids = qwen3_8_flash_next_image_position_ids(
                    types,
                    image_grid_thw,
                    attention_mask,
                    spatial_merge_size=self.config.vision_config.spatial_merge_size,
                )
            if position_ids.ndim != 3:
                raise ValueError("GLM-5.4 image inputs require three-axis rotary positions.")
            image_inputs = _ImageInputs(pixel_values, image_grid_thw, image_mask, image_feature_indices)
        else:
            image_inputs = None
        return super().forward(
            input_ids,
            *carry,
            image_inputs=image_inputs,
            position_ids=position_ids,
            attention_mask=attention_mask,
            logits_to_keep=logits_to_keep,
            output_hidden_states=output_hidden_states,
            **kwargs,
        )


ModelClass = GlmLoopForConditionalGeneration
