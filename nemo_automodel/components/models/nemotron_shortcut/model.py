# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Provenance: follows the model's reference implementation by its authors (Apache License 2.0, Copyright NVIDIA
# Corporation and the HuggingFace Inc. team), not published yet; the URL and revision are added when it is.

"""Nemotron Shortcut text decoder, built under the module names of the vision-language checkpoint."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from transformers.modeling_outputs import CausalLMOutputWithPast

from nemo_automodel.components.distributed.context_parallel.sharder import (
    ContextParallelSharder,
    ShardLayout,
    contiguous_local_indices,
)
from nemo_automodel.components.models.common import (
    BackendConfig,
    HFCheckpointingMixin,
    LMHead,
    initialize_rms_norm_module,
    slice_logits_to_keep,
)
from nemo_automodel.components.models.common.mtp import (
    MTPConfig,
    MTPContextParallelInputs,
    prepare_mtp_context_parallel_inputs,
    roll_tensor,
)
from nemo_automodel.components.models.common.tie_word_embeddings import (
    TieSupport,
    reject_unsupported_tie_word_embeddings,
)
from nemo_automodel.components.models.nemotron_shortcut.config import (
    SHORTCUT_LAYER_TYPES,
    Nemotron4Config,
    Nemotron4TextConfig,
)
from nemo_automodel.components.models.nemotron_shortcut.cp import (
    BatchValue,
    Nemotron4CPContext,
    shard_batch_for_nemotron4_cp,
)
from nemo_automodel.components.models.nemotron_shortcut.gdp import Nemotron4PackedRows
from nemo_automodel.components.models.nemotron_shortcut.layers import (
    Nemotron4Block,
    Nemotron4IndexerBase,
    Nemotron4ShortcutMoEBlock,
    Nemotron4WideResidualRead,
    block_stream_regions,
    read_streams,
)
from nemo_automodel.components.models.nemotron_shortcut.mtp import nemotron4_mtp
from nemo_automodel.components.models.nemotron_shortcut.parallelization import (
    FP32_STATE_NAMES,
    PARALLELIZER,
)
from nemo_automodel.components.models.nemotron_shortcut.state_dict_adapter import Nemotron4StateDictAdapter
from nemo_automodel.components.models.nemotron_shortcut.vision import (
    Nemotron4MultiModalProjector,
    Nemotron4VisionTower,
    image_feature_index,
)
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.fsdp_mixin import MoEFSDPSyncMixin
from nemo_automodel.shared.utils import dtype_from_str

# Output projections of the residual branches, initialized with the depth-scaled standard deviation.
_OUTPUT_PROJECTION_SUFFIXES = (
    "out_proj.weight",
    "o_proj.weight",
    "down_proj.weight",
    "experts.down_projs",
    "fc2_latent_proj.weight",
)


@dataclass
class Nemotron4CausalLMOutput(CausalLMOutputWithPast):
    """Output of ``Nemotron4ForConditionalGeneration.forward``.

    Attributes:
        logits: Next-token logits of shape [batch, selected_sequence, vocab].
        hidden_states: Final normed hidden states of shape [batch, sequence, hidden].
        mtp_per_depth_h: In training mode with a multi-token prediction head, one tensor of shape [batch,
            sequence, hidden] per prediction depth; None otherwise.
        mtp_loss_scaling_factor: Weight of the summed prediction-depth losses; None without the head.
    """

    mtp_per_depth_h: list[torch.Tensor] | None = None
    mtp_loss_scaling_factor: float | None = None


class Nemotron4TextModel(nn.Module):
    """Token embedding, the decoder blocks on the wide residual, the final stream readout and norm."""

    def __init__(
        self, config: Nemotron4TextConfig, moe_config: MoEConfig, backend: BackendConfig, dtype: torch.dtype
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, dtype=dtype)
        self.layers = nn.ModuleDict(
            {
                str(index): (
                    Nemotron4ShortcutMoEBlock(config, layer_type, moe_config, backend, dtype)
                    if layer_type in SHORTCUT_LAYER_TYPES
                    else Nemotron4Block(config, layer_type, backend, dtype)
                )
                for index, layer_type in enumerate(config.layer_types)
            }
        )
        self.residual_readout = Nemotron4WideResidualRead(config.wide_residual_num_streams)
        self.regions = block_stream_regions(config, backend)
        self.norm = initialize_rms_norm_module(
            backend.rms_norm, config.hidden_size, eps=config.rms_norm_eps, dtype=dtype
        )

    def indexers(self) -> list[Nemotron4IndexerBase]:
        """Return the indexers of the attention blocks, in layer order."""
        return [indexer for layer in self.layers.values() for indexer in layer.indexers()]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        rows: Nemotron4PackedRows | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the blocks this module holds.

        Args:
            input_ids: Token IDs of shape [batch, sequence] when this module holds the token embedding;
                otherwise the wide residual of shape [batch, sequence, num_streams * hidden] handed over by
                the previous pipeline stage.
            attention_mask: Optional boolean tensor of shape [batch, sequence], true for valid tokens.
            padding_mask: Optional boolean tensor of shape [batch, sequence], true for padding.
            rows: Optional layout of packed rows; without it every row is one document.
            inputs_embeds: Optional tensor of shape [batch, sequence, hidden] that stands in for the embedding of
                ``input_ids``: the token embeddings with the image features in the places of the image tokens.

        Returns:
            The final normed hidden states of shape [batch, sequence, hidden] in the dtype of the norm weight
            when this module holds the final norm; otherwise the wide residual of shape [batch, sequence,
            num_streams * hidden] for the next pipeline stage.
        """
        streams = input_ids
        if self.embed_tokens is not None:
            embeds = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
            if self.config.residual_in_fp32:
                # The streams stay FP32 through the blocks; every branch reads them into the parameter dtype.
                embeds = embeds.float()
            # Every stream starts as a copy of the token embedding.
            streams = embeds.repeat(1, 1, self.config.wide_residual_num_streams)
        for layer in self.layers.values():
            streams = layer(streams, attention_mask, padding_mask, rows)
        if self.norm is None:
            output = streams
        elif self.regions is not None:
            output = self.regions.read_norm(streams, self.residual_readout(logits=True), self.norm.weight)
        else:
            output = self.norm(read_streams(streams, self.residual_readout()).to(self.norm.weight.dtype))
        return output


class Nemotron4Model(nn.Module):
    """Container that gives the text decoder the checkpoint's ``model.language_model`` prefix.

    The checkpoint's vision tower and multimodal projector are siblings of ``language_model``; they are built
    only for image inputs.
    """

    def __init__(
        self,
        config: Nemotron4Config,
        moe_config: MoEConfig,
        backend: BackendConfig,
        dtype: torch.dtype,
        build_vision_tower: bool,
    ) -> None:
        super().__init__()
        self.vision_tower = self.multi_modal_projector = None
        if build_vision_tower:
            self.vision_tower = Nemotron4VisionTower(config.vision_config, backend, dtype)
            self.multi_modal_projector = Nemotron4MultiModalProjector(config, backend, dtype)
        self.language_model = Nemotron4TextModel(config.text_config, moe_config, backend, dtype)


class Nemotron4ForConditionalGeneration(HFCheckpointingMixin, nn.Module, MoEFSDPSyncMixin):
    """Nemotron Shortcut causal language model, with the checkpoint's vision tower when it is asked for.

    Without ``build_vision_tower`` only the text weights are built and loaded. A checkpoint with multi-token
    prediction depths gets its prediction head, which runs in training mode; pass
    ``num_nextn_predict_layers: 0`` in the text configuration to leave it out. Sparse attention is not
    implemented and is rejected by name.
    """

    tie_word_embeddings_support: TieSupport = TieSupport.UNTIED_ONLY
    _keep_in_fp32_modules_strict = list(FP32_STATE_NAMES)
    # The FP32 logit and decay modules of all blocks form one FSDP unit per name instead of one per block and
    # name; the parallelizer keeps these units as full copies on every rank.
    _fsdp_shard_across_blocks = (
        "residual_connection",
        "mixer_residual_connection",
        "moe_residual_connection",
        "shortcut_read",
        "mixer._fp32_params",
    )
    parallelizer = PARALLELIZER
    # Packed rows: the model builds the per-document attention masks and offsets from the loader's lengths.
    _owns_packed_attention: bool = True
    # The rows keep their [batch, sequence] shape for every attention backend: the shared batch preparation
    # leaves them to this class's sharder without context parallelism as well.
    supports_thd: bool = True
    # Context parallelism: the model shards the batch into contiguous token slices and moves the inputs of
    # its sequence mixers between the ranks itself (see cp.py), for plain and for packed rows.
    _owns_cp_attention: bool = True
    # Pipeline stages run this class's own forward: a stage without the token embedding takes the wide
    # residual, and one without the head returns it.
    _pp_keep_self_forward: bool = True
    _pp_return_hidden_states_supported: bool = True
    _pp_return_hidden_states: bool = False

    @dataclass(frozen=True)
    class ModelCapabilities:
        """Parallelism axes this class has been qualified for."""

        supports_tp: bool = False
        supports_cp: bool = True
        supports_thd: bool = True
        supports_pp: bool = True
        supports_ep: bool = True
        # The prediction depths read tokens and targets that the recipe shifts on the whole rows, inside each
        # document, before the batch is sharded (prepare_mtp_inputs_for_cp).
        supports_mtp_cp: bool = True
        # On a pipeline the first stage embeds those tokens and the loss of the last stage reads those targets.
        supports_mtp_cp_pp: bool = True

    @classmethod
    def from_config(
        cls,
        config: Nemotron4Config,
        backend: BackendConfig | None = None,
        *,
        logits_dtype: torch.dtype | None = torch.float32,
        build_vision_tower: bool = False,
        mtp_loss_scaling_factor: float = 0.1,
        indexer_loss_coeff: float | None = None,
        indexer_use_sparse_loss: bool = False,
    ) -> Nemotron4ForConditionalGeneration:
        """Construct from the config resolved by AutoModel's public loader."""
        return cls(
            config,
            backend,
            logits_dtype=logits_dtype,
            build_vision_tower=build_vision_tower,
            mtp_loss_scaling_factor=mtp_loss_scaling_factor,
            indexer_loss_coeff=indexer_loss_coeff,
            indexer_use_sparse_loss=indexer_use_sparse_loss,
        )

    def __init__(
        self,
        config: Nemotron4Config,
        backend: BackendConfig | None = None,
        *,
        logits_dtype: torch.dtype | None = torch.float32,
        build_vision_tower: bool = False,
        mtp_loss_scaling_factor: float = 0.1,
        indexer_loss_coeff: float | None = None,
        indexer_use_sparse_loss: bool = False,
    ) -> None:
        """Build the text decoder and, on request, the vision tower and the multimodal projector.

        Args:
            config: Checkpoint configuration.
            backend: Kernel choices of the layers; the defaults when None.
            logits_dtype: Dtype of the logits; None keeps the compute dtype.
            build_vision_tower: Build and load the checkpoint's vision tower and projector, for image inputs.
                Every forward then runs the tower, on one blank image when its tokens hold no image, so that
                all ranks take part in the tower's FSDP exchanges.
            mtp_loss_scaling_factor: Weight of the summed losses of the multi-token prediction depths, each
                depth weighted by this value divided by the number of depths.
            indexer_loss_coeff: Weight of the loss that trains the indexer of sparse attention, in every
                attention layer, to predict the attention weights. None or 0 disables the loss and freezes
                the indexer.
            indexer_use_sparse_loss: Compare the indexer and the attention over the selected keys of every
                query instead of all the keys it may see.

        Raises:
            ValueError: If ``build_vision_tower`` is set and the configuration has no ``vision_config``, or
                ``indexer_loss_coeff`` is negative.
        """
        super().__init__()
        if build_vision_tower and not config.vision_config:
            raise ValueError("Nemotron Shortcut build_vision_tower needs the checkpoint's vision_config")
        config.validate_architecture()
        config.require_supported()
        reject_unsupported_tie_word_embeddings(type(self), config)
        self.config = config
        text_config = config.text_config
        backend = backend or BackendConfig()
        if backend.gate_precision is None:
            # The router is precision-sensitive: near-tied experts change with BF16 scores.
            backend = replace(backend, gate_precision=torch.float32)
        self.backend = backend
        dtype = dtype_from_str(config.dtype, torch.bfloat16)
        self.moe_config = text_config.build_moe_config(dtype)
        self.model = Nemotron4Model(config, self.moe_config, backend, dtype, build_vision_tower)
        self.lm_head = LMHead(text_config.hidden_size, text_config.vocab_size, dtype=dtype, logits_dtype=logits_dtype)
        # One symbol per depth: attention followed by the MoE is one layer of the prediction head.
        self.mtp_config = MTPConfig(
            num_layers=text_config.num_nextn_predict_layers,
            layer_pattern="E",
            loss_scaling_factor=mtp_loss_scaling_factor,
            use_repeated_layer=text_config.mtp_use_repeated_layer,
        )
        self.mtp = None
        if self.mtp_config.enabled:
            self.mtp = nemotron4_mtp(text_config, self.moe_config, backend, dtype, self.mtp_config)
        if indexer_loss_coeff is not None and indexer_loss_coeff < 0:
            raise ValueError(f"Nemotron Shortcut indexer_loss_coeff must not be negative, got {indexer_loss_coeff}")
        if indexer_loss_coeff:
            indexers = self.model.language_model.indexers()
            if self.mtp is not None:
                indexers += [indexer for layer in self.mtp.layers for indexer in layer.indexers()]
            for indexer in indexers:
                indexer.enable_loss(indexer_loss_coeff, indexer_use_sparse_loss)
        if self.backend.enable_hf_state_dict_adapter:
            self.state_dict_adapter = Nemotron4StateDictAdapter(
                keep_vision=build_vision_tower, keep_mtp=self.mtp is not None
            )

    def get_input_embeddings(self) -> nn.Embedding:
        """Return the token embedding, which is not tied to the output projection."""
        return self.model.language_model.embed_tokens

    def get_output_embeddings(self) -> LMHead:
        """Return the output projection."""
        return self.lm_head

    def prepare_model_inputs_for_cp(
        self, batch: dict[str, BatchValue], *, num_chunks: int = 1
    ) -> dict[str, ContextParallelSharder]:
        """Return the batch sharder of Nemotron Shortcut's context parallelism.

        Args:
            batch: Full-sequence batch; unchanged until the returned sharder is invoked.
            num_chunks: Accepted for the recipe's hook contract and unused.

        Returns:
            Mapping with one ``cp_sharder``, which keeps one contiguous token slice per rank.
        """
        del batch, num_chunks
        return {
            "cp_sharder": ContextParallelSharder(
                shard_batch=self._shard_batch_for_cp, local_token_global_indices=contiguous_local_indices
            )
        }

    def _shard_batch_for_cp(
        self,
        cp_mesh: DeviceMesh | None,
        tp_mesh: DeviceMesh | None,
        batch: dict[str, BatchValue],
        *,
        loss_mask: torch.Tensor | None = None,
        padding_token_id: int = 0,
    ) -> tuple[Callable[[], contextlib.AbstractContextManager[None]], dict[str, BatchValue], ShardLayout]:
        """Shard a batch for context parallelism; image tokens are numbered on the whole rows first.

        Args:
            cp_mesh: One-dimensional context-parallel mesh, or None without context parallelism.
            tp_mesh: Tensor-parallel mesh; passed through to the shared sharder.
            batch: Full-sequence batch of :func:`shard_batch_for_nemotron4_cp`; with images also
                ``pixel_values`` and ``image_sizes``, which stay whole.
            loss_mask: Optional tensor of shape [batch, sequence], sharded with the batch.
            padding_token_id: Token appended where the sequence is extended to a multiple of the shard length.

        Returns:
            The result of :func:`shard_batch_for_nemotron4_cp`; with images the batch also holds this rank's
            slice of ``image_feature_index``, of shape [batch, padded_sequence / cp_size]. Without context
            parallelism, packed rows of a model with a multi-token prediction head get ``_packed_seq_ids`` of
            shape [batch, sequence]: a number per token that is equal for the tokens of one document, which
            the recipe's loss reads. Under context parallelism the loss gets the targets of
            :meth:`prepare_mtp_inputs_for_cp` instead.
        """
        if cp_mesh is not None and cp_mesh.size() > 1 and self.model.vision_tower is not None:
            if batch.get("pixel_values") is not None:
                batch["image_feature_index"] = self._image_feature_index(
                    batch["input_ids"],
                    batch.get("image_sizes"),
                    batch.get("attention_mask"),
                    batch.get("padding_mask"),
                    batch.get("seq_lens"),
                    batch.get("seq_lens_padded"),
                )
            elif bool((batch["input_ids"] == self.config.image_token_id).any()):
                raise ValueError("Nemotron Shortcut image tokens need pixel_values and image_sizes")
        if self.mtp is not None and batch.get("seq_lens") is not None and (cp_mesh is None or cp_mesh.size() == 1):
            # The loss of the prediction depths drops the targets that lie in another document: it reads the
            # document of every token here.
            batch["_packed_seq_ids"] = self._document_ids(
                batch["seq_lens"], batch.get("seq_lens_padded"), batch["input_ids"].shape[1]
            )
        # A shard holds at least the convolution's left context.
        return shard_batch_for_nemotron4_cp(
            cp_mesh,
            tp_mesh,
            batch,
            loss_mask=loss_mask,
            padding_token_id=padding_token_id,
            pad_multiple=self.config.text_config.gdp_conv_kernel,
        )

    @staticmethod
    def _document_ids(seq_lens: torch.Tensor, seq_lens_padded: torch.Tensor | None, sequence: int) -> torch.Tensor:
        """Number the documents of packed rows token by token.

        Args:
            seq_lens: Integer tensor of shape [batch, max_documents] with the lengths of the packed documents.
            seq_lens_padded: Optional integer tensor of shape [batch, max_documents] with the span of every
                document.
            sequence: Number of tokens in a whole row.

        Returns:
            Integer tensor of shape [batch, sequence]: equal numbers for the tokens of one document. A
            document's padding and the row's tail count as documents of their own.
        """
        lengths = seq_lens.clamp_min(0)
        spans = lengths if seq_lens_padded is None else seq_lens_padded.clamp_min(0)
        starts = spans.cumsum(dim=-1) - spans
        bounds = torch.stack((starts, starts + lengths), dim=-1).flatten(1)
        token = torch.arange(sequence, device=bounds.device).expand(bounds.shape[0], -1)
        return torch.searchsorted(bounds, token.contiguous(), right=True)

    def prepare_mtp_inputs_for_cp(
        self, batch: dict[str, BatchValue], *, ignore_index: int = -100
    ) -> MTPContextParallelInputs | None:
        """Shift the tokens and targets of every prediction depth on the whole rows, before they are sharded.

        Depth ``k`` at token ``i`` reads token ``i + k`` and is trained on label ``i + k``. The shift is made
        inside each document: where token ``i + k`` lies in another document, in padding or past the row, the
        token is 0 and the target is ``ignore_index``. The recipe shards the results with the batch sharder of
        :meth:`prepare_model_inputs_for_cp`, so every rank holds the slice of its own tokens.

        Args:
            batch: Full-sequence batch with ``input_ids`` and ``labels`` of shape [batch, sequence]; packed rows
                carry ``seq_lens`` and ``seq_lens_padded`` of shape [batch, max_documents]. Not changed.
            ignore_index: Target value that the loss skips.

        Returns:
            Per depth the shifted token IDs, positions, targets and validity masks, each of shape
            [batch, sequence]; None for a model without the prediction head.
        """
        if not self.mtp_config.enabled:
            # A pipeline stage without the prediction block still shifts: the first stage embeds the tokens.
            return None
        # The shared helper reads the document of every token from a batch entry and writes positions back;
        # neither belongs in the batch the forward receives.
        numbered = dict(batch)
        if batch.get("seq_lens") is not None:
            numbered["_packed_seq_ids"] = self._document_ids(
                batch["seq_lens"], batch.get("seq_lens_padded"), batch["input_ids"].shape[1]
            )
        return prepare_mtp_context_parallel_inputs(
            numbered, num_depths=self.mtp_config.num_layers, ignore_index=ignore_index
        )

    def _image_grids(self, image_sizes: torch.Tensor | None) -> list[tuple[int, int]]:
        """Return the patch rows and columns of every image.

        Args:
            image_sizes: Integer tensor of shape [images, 2] with the height and width of every image in pixels.

        Returns:
            One pair of patch rows and columns per image.

        Raises:
            ValueError: If the sizes are missing or not integers of shape [images, 2], or a side is not a positive
                multiple of the pixels that one image token covers, or exceeds the tower's ``image_size``.
        """
        if (
            image_sizes is None
            or image_sizes.dim() != 2
            or image_sizes.shape[1] != 2
            or image_sizes.is_floating_point()
        ):
            got = "none" if image_sizes is None else f"{image_sizes.dtype} of shape {tuple(image_sizes.shape)}"
            raise ValueError(f"Nemotron Shortcut pixel_values need integer image_sizes of shape [images, 2], got {got}")
        patch, limit = self.config.vision_config["patch_size"], self.config.vision_config["image_size"]
        cell = patch * self.config.spatial_merge_size
        grids = []
        for index, (height, width) in enumerate(image_sizes.tolist()):
            if height <= 0 or width <= 0 or height % cell or width % cell or max(height, width) > limit:
                raise ValueError(
                    f"Nemotron Shortcut image {index} of the batch is {height} x {width} pixels; both sides must be "
                    f"positive multiples of {cell}, at most {limit}"
                )
            grids.append((height // patch, width // patch))
        return grids

    def _image_feature_index(
        self,
        input_ids: torch.Tensor,
        image_sizes: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        padding_mask: torch.Tensor | None,
        seq_lens: torch.Tensor | None,
        seq_lens_padded: torch.Tensor | None,
    ) -> torch.Tensor:
        """Number the image tokens of whole rows in feature order; see :func:`image_feature_index`.

        Args:
            input_ids: Token IDs of shape [batch, sequence], whole rows.
            image_sizes: Integer tensor of shape [images, 2] with the height and width of every image in pixels.
            attention_mask: Optional tensor of shape [batch, sequence], nonzero for valid tokens.
            padding_mask: Optional boolean tensor of shape [batch, sequence], true for padding.
            seq_lens: Optional integer tensor of shape [batch, max_documents] with the lengths of packed documents.
            seq_lens_padded: Optional integer tensor of shape [batch, max_documents] with their spans.

        Returns:
            Int64 tensor of shape [batch, sequence]: the feature index at image tokens, -1 elsewhere.
        """
        if seq_lens is not None:
            rows, valid = Nemotron4PackedRows.from_lengths(seq_lens, seq_lens_padded, input_ids.shape[1])
            # The first token of a document's segment names the document.
            document = torch.arange(input_ids.numel(), device=input_ids.device).view_as(input_ids) - rows.position
        else:
            valid = torch.ones_like(input_ids, dtype=torch.bool)
            if attention_mask is not None:
                valid = attention_mask != 0
            elif padding_mask is not None:
                valid = ~padding_mask.bool()
            document = torch.arange(input_ids.shape[0], device=input_ids.device).unsqueeze(-1).expand_as(input_ids)
        merge = self.config.spatial_merge_size
        merged_grids = [(rows // merge, columns // merge) for rows, columns in self._image_grids(image_sizes)]
        return image_feature_index(
            input_ids, document.masked_fill(~valid, -1), merged_grids, self.config.image_token_id
        )

    def _embed_with_images(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None,
        image_sizes: torch.Tensor | None,
        feature_index: torch.Tensor | None,
    ) -> torch.Tensor:
        """Embed the tokens and put the image features in the places of the image tokens.

        Only the images with a token among ``input_ids`` are encoded, each on its own, so a rank of a
        context-parallel group encodes the images of its slice. Without such an image one blank image is
        encoded and adds zero, which keeps this rank in the tower's FSDP exchanges of the step.

        Args:
            input_ids: Token IDs of shape [batch, sequence]; under context parallelism this rank's slice.
            pixel_values: Optional tensor of shape [images, channels, max_height, max_width] with all images of
                the batch, each in the top left corner.
            image_sizes: Integer tensor of shape [images, 2] with the height and width of every image in pixels.
            feature_index: Int64 tensor of shape [batch, sequence] from :func:`image_feature_index`, sliced like
                ``input_ids``; None without images.

        Returns:
            Tensor of shape [batch, sequence, hidden].
        """
        embeds = self.model.language_model.embed_tokens(input_ids)
        tower, projector = self.model.vision_tower, self.model.multi_modal_projector
        merge = self.config.spatial_merge_size
        place = None
        if pixel_values is not None:
            grids = self._image_grids(image_sizes)
            channels = tower.patch_conv.in_channels
            height = max((rows for rows, _ in grids), default=0) * tower.patch_size
            width = max((columns for _, columns in grids), default=0) * tower.patch_size
            if (
                pixel_values.dim() != 4
                or tuple(pixel_values.shape[:2]) != (len(grids), channels)
                or pixel_values.shape[2] < height
                or pixel_values.shape[3] < width
            ):
                raise ValueError(
                    f"Nemotron Shortcut image_sizes describe {len(grids)} images of up to {height} x {width} pixels with "
                    f"{channels} channels; pixel_values has shape {tuple(pixel_values.shape)}"
                )
            place = (feature_index >= 0).flatten().nonzero().squeeze(-1)
        if place is None or not place.numel():
            blank = embeds.new_zeros(
                (1, tower.patch_conv.in_channels, merge * tower.patch_size, merge * tower.patch_size)
            )
            return embeds + projector(tower(blank, [(merge, merge)]), [(merge, merge)]).sum() * 0
        counts = torch.tensor([rows * columns // merge**2 for rows, columns in grids], device=place.device)
        feature = feature_index.flatten()[place]
        image = torch.repeat_interleave(torch.arange(len(grids), device=place.device), counts)[feature]
        encoded = torch.unique(image)
        encoded_grids = [grids[index] for index in encoded.tolist()]
        features = projector(tower(pixel_values[encoded], encoded_grids), encoded_grids)
        # Row of every feature among the features of the encoded images.
        starts = counts.cumsum(0) - counts
        encoded_starts = torch.zeros_like(counts)
        encoded_starts[encoded] = counts[encoded].cumsum(0) - counts[encoded]
        row = encoded_starts[image] + feature - starts[image]
        return embeds.flatten(0, 1).index_copy(0, place, features[row].to(embeds.dtype)).view_as(embeds)

    def forward(
        self,
        input_ids: torch.Tensor,
        *mtp_embed_inputs: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
        seq_lens_padded: torch.Tensor | None = None,
        qkv_format: Literal["thd"] | None = None,
        cp_context: Nemotron4CPContext | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        output_hidden_states: bool | None = None,
        pixel_values: torch.Tensor | None = None,
        image_sizes: torch.Tensor | None = None,
        image_feature_index: torch.Tensor | None = None,
        mtp_per_depth_input_ids: tuple[torch.Tensor, ...] | None = None,
        mtp_per_depth_position_ids: tuple[torch.Tensor, ...] | None = None,
        _packed_seq_ids: torch.Tensor | None = None,
    ) -> Nemotron4CausalLMOutput | torch.Tensor | tuple[torch.Tensor, ...]:
        """Produce next-token logits; the recipe owns the label shift and the loss.

        Args:
            input_ids: Token IDs of shape [batch, sequence]; on a pipeline stage without the token embedding,
                the wide residual of shape [batch, sequence, num_streams * hidden] from the previous stage.
            *mtp_embed_inputs: On a pipeline stage after the first, for a model with a multi-token prediction
                head: per depth ``k`` the embedding of token ``i + k`` at token ``i``, of shape [batch,
                sequence, hidden] and zero-token past the row, as the first stage made it. Not accepted
                otherwise.
            attention_mask: Optional tensor of shape [batch, sequence]: 1 or true for valid tokens, 0 for
                padding. Rows must be right-padded. With a mask each row is one document; document ids of
                packed rows (values above 1) are rejected, packed rows are described by ``seq_lens``.
            padding_mask: Optional boolean tensor of shape [batch, sequence], true for padding; derived from
                ``attention_mask`` when omitted, and the reverse.
            position_ids: Accepted from the packed-sequence loader and unused: the model has no positional
                encoding.
            seq_lens: Optional integer tensor of shape [batch, max_documents] from the packed-sequence (THD)
                loader: the lengths of the documents packed into each row, negative in unused slots. Each
                document is mixed and attended on its own; the masks are derived from the lengths.
            seq_lens_padded: Optional integer tensor of shape [batch, max_documents]: the span of every
                document in its row, at least its length. The rest of a span and of the row is padding.
            qkv_format: Accepted from the packed-sequence loader and unused: rows stay [batch, sequence].
            cp_context: Place of this process in the context-parallel group, from the batch sharder of
                :meth:`prepare_model_inputs_for_cp`. ``input_ids`` then holds this rank's contiguous slice of
                the tokens, of shape [batch, sequence / cp_size], and ``seq_lens`` describes the whole rows.
            logits_to_keep: Number of trailing tokens, or integer token indices of shape
                [selected_sequence], to project.
            output_hidden_states: Accepted for the recipe's fused loss; the hidden states are always returned.
            pixel_values: Optional tensor of shape [images, channels, max_height, max_width] with the images of
                the batch in the order of their tokens, each in the top left corner; needs a model built with
                ``build_vision_tower``. Under context parallelism every rank receives all images.
            image_sizes: Integer tensor of shape [images, 2] with the height and width of every image in pixels,
                multiples of the pixels one image token covers; required with ``pixel_values``.
            image_feature_index: Under context parallelism this rank's slice, of shape [batch, sequence], of the
                image-token numbering that the batch sharder made on the whole rows; derived here and not
                accepted otherwise.
            mtp_per_depth_input_ids: Under context parallelism, for a model that trains its multi-token
                prediction head: per depth this rank's slice, of shape [batch, sequence], of the token IDs that
                :meth:`prepare_mtp_inputs_for_cp` shifted on the whole rows. Not accepted otherwise: without
                context parallelism the head shifts the row itself.
            mtp_per_depth_position_ids: Accepted with ``mtp_per_depth_input_ids`` and unused.
            _packed_seq_ids: Accepted and unused: the document numbers of shape [batch, sequence] that
                :meth:`_shard_batch_for_cp` adds for the recipe's loss without context parallelism, which a
                pipeline schedule hands to every stage. The last stage numbers the documents from ``seq_lens``.

        Returns:
            Model output with FP32 ``logits`` of shape [batch, selected_sequence, vocab] and ``hidden_states``
            holding the final normed hidden states of shape [batch, sequence, hidden]. A pipeline stage without
            the head returns the wide residual of shape [batch, sequence, num_streams * hidden] in both fields;
            the last stage returns only the hidden states when the recipe's fused loss asks for them. In
            training mode a model with a multi-token prediction head adds ``mtp_per_depth_h``, the hidden states
            of every prediction depth, each of shape [batch, sequence, hidden], and ``mtp_loss_scaling_factor``.
            On a pipeline a model with a multi-token prediction head returns tuples: ``(wide residual,
            *mtp_embed_inputs)`` from a stage without the head, and from the last stage ``(logits,
            *mtp_per_depth_h, documents)``, where ``documents`` is an int32 tensor of shape [batch, sequence]
            that numbers the documents of the microbatch for the loss. In evaluation mode the last stage puts
            the embeddings it received in the places of ``mtp_per_depth_h``.

        Raises:
            ValueError: If a mask is not [batch, sequence], a mask is given together with ``seq_lens``,
                ``cp_context`` comes without ``seq_lens``, a model that trains its
                multi-token prediction head gets ``cp_context`` without ``mtp_per_depth_input_ids`` or the
                reverse, the number of ``mtp_embed_inputs`` is not the number of depths a stage after the first
                expects (none anywhere else), the fused loss is asked of a staged prediction head,
                the last pipeline stage of a model that trains its prediction depths lacks the ``mtp`` block,
                ``pixel_values`` reach a model
                without the vision tower or come without the sharder's numbering under context parallelism, or
                an image does not have its complete grid of image tokens inside one document.
        """
        if cp_context is not None and seq_lens is None:
            raise ValueError("Nemotron Shortcut context parallelism needs the seq_lens its batch sharder writes")
        del output_hidden_states, position_ids, qkv_format, mtp_per_depth_position_ids, _packed_seq_ids
        if pixel_values is not None and self.model.vision_tower is None:
            raise ValueError("Nemotron Shortcut image inputs need a model built with build_vision_tower=True")
        for name, mask in (("attention_mask", attention_mask), ("padding_mask", padding_mask)):
            if mask is not None and mask.shape != input_ids.shape[:2]:
                raise ValueError(
                    f"Nemotron Shortcut expects {name} of shape [batch, sequence], got {tuple(mask.shape)}"
                )
        inputs_embeds = None
        if self.model.vision_tower is not None:
            if cp_context is None:
                if image_feature_index is not None:
                    raise ValueError(
                        "Nemotron Shortcut takes image_feature_index from its context-parallel sharder only"
                    )
                if pixel_values is None and bool((input_ids == self.config.image_token_id).any()):
                    raise ValueError("Nemotron Shortcut image tokens need pixel_values and image_sizes")
            if pixel_values is not None and image_feature_index is None:
                if cp_context is not None:
                    raise ValueError(
                        "Nemotron Shortcut images under context parallelism need the image_feature_index its batch "
                        "sharder writes"
                    )
                image_feature_index = self._image_feature_index(
                    input_ids, image_sizes, attention_mask, padding_mask, seq_lens, seq_lens_padded
                )
            inputs_embeds = self._embed_with_images(input_ids, pixel_values, image_sizes, image_feature_index)
        rows = None
        if seq_lens is not None:
            if attention_mask is not None or padding_mask is not None:
                raise ValueError(
                    "Nemotron Shortcut derives the masks of packed rows from seq_lens; pass no mask with it"
                )
            local = input_ids.shape[1]
            if cp_context is None:
                rows, attention_mask = Nemotron4PackedRows.from_lengths(seq_lens, seq_lens_padded, local)
            else:
                rows, valid = Nemotron4PackedRows.from_lengths(seq_lens, seq_lens_padded, local * cp_context.size)
                rows = replace(rows, cp=cp_context)
                attention_mask = valid[:, cp_context.rank * local : (cp_context.rank + 1) * local]
            padding_mask = ~attention_mask
        elif attention_mask is not None:
            if attention_mask.dtype != torch.bool:
                # Checked on the device, without a host synchronization.
                torch._assert_async(
                    (attention_mask <= 1).all(),
                    "Nemotron Shortcut takes a 0/1 attention_mask; document ids of packed rows are not supported, "
                    "pass seq_lens",
                )
            attention_mask = attention_mask != 0
            if padding_mask is None:
                padding_mask = ~attention_mask
        elif padding_mask is not None:
            attention_mask = ~padding_mask.bool()
        hidden = self.model.language_model(input_ids, attention_mask, padding_mask, rows, inputs_embeds)
        embed_tokens = self.model.language_model.embed_tokens
        staged_depths = 0
        if self.mtp_config.enabled and (self.lm_head is None or embed_tokens is None):
            staged_depths = self.mtp_config.num_layers
            if embed_tokens is not None:
                if (cp_context is None) != (mtp_per_depth_input_ids is None):
                    raise ValueError(
                        "Nemotron Shortcut multi-token prediction under context parallelism reads the token IDs that "
                        "prepare_mtp_inputs_for_cp shifts on the whole rows, and takes them in no other case"
                    )
                # Only this stage holds the token embedding; the stage with the prediction head reads these. A
                # context-parallel rank cannot shift its own slice: the tokens after its last one are on the
                # next rank.
                shifted = mtp_per_depth_input_ids or tuple(
                    roll_tensor(input_ids, shifts=-depth, dim=-1) for depth in range(1, staged_depths + 1)
                )
                mtp_embed_inputs = tuple(embed_tokens(ids) for ids in shifted)
        if len(mtp_embed_inputs) != staged_depths:
            raise ValueError(
                f"Nemotron Shortcut takes the shifted-token embeddings of its {staged_depths} prediction depths from the "
                f"previous pipeline stage only, got {len(mtp_embed_inputs)}"
            )
        if self.lm_head is None:
            if staged_depths:
                return (hidden, *mtp_embed_inputs)
            return Nemotron4CausalLMOutput(logits=hidden, hidden_states=hidden)
        if self._pp_return_hidden_states:
            if staged_depths:
                raise ValueError(
                    "Nemotron Shortcut multi-token prediction on a pipeline needs a loss that takes logits "
                    "(MaskedCrossEntropy), not the fused linear cross-entropy"
                )
            return hidden
        logits = self.lm_head(slice_logits_to_keep(hidden, logits_to_keep))
        if staged_depths:
            # The loss of this microbatch masks the targets that a depth would read from another document. Under
            # context parallelism it gets the targets of prepare_mtp_inputs_for_cp instead, and this rank's
            # slice of the numbering keeps the stage's outputs the same.
            if seq_lens is None:
                documents = torch.ones(input_ids.shape[:2], dtype=torch.int32, device=logits.device)
            else:
                local = input_ids.shape[1]
                ranks, rank = (1, 0) if cp_context is None else (cp_context.size, cp_context.rank)
                documents = self._document_ids(seq_lens, seq_lens_padded, local * ranks)
                documents = documents[:, rank * local : (rank + 1) * local].to(torch.int32)
            if not self.training:
                # Evaluation has no prediction-depth loss; the stage keeps the number of tensors it declares.
                return (logits, *mtp_embed_inputs, documents)
            if self.mtp is None:
                raise ValueError(
                    "The last pipeline stage holds the prediction depths: list 'mtp' in that stage's "
                    "module_fqns_per_model_part"
                )
            mtp_per_depth_h = self.mtp(
                hidden,
                embed_inputs=mtp_embed_inputs,
                attention_mask=attention_mask,
                padding_mask=padding_mask,
                rows=rows,
            )
            return (logits, *mtp_per_depth_h, documents)
        if self.mtp is None or not self.training:
            return Nemotron4CausalLMOutput(logits=logits, hidden_states=hidden)
        if (cp_context is None) != (mtp_per_depth_input_ids is None):
            raise ValueError(
                "Nemotron Shortcut multi-token prediction under context parallelism reads the token IDs that "
                "prepare_mtp_inputs_for_cp shifts on the whole rows, and takes them in no other case"
            )
        # Every depth conditions on plain token embeddings, at image tokens as well.
        if mtp_per_depth_input_ids is None:
            tokens = {"input_ids": input_ids, "embed_fn": embed_tokens}
        else:
            # A rank cannot shift its own slice: the tokens after its last one are on the next rank.
            tokens = {"embed_inputs": tuple(embed_tokens(ids) for ids in mtp_per_depth_input_ids)}
        mtp_per_depth_h = self.mtp(
            hidden, **tokens, attention_mask=attention_mask, padding_mask=padding_mask, rows=rows
        )
        return Nemotron4CausalLMOutput(
            logits=logits,
            hidden_states=hidden,
            mtp_per_depth_h=mtp_per_depth_h,
            mtp_loss_scaling_factor=self.mtp_config.loss_scaling_factor,
        )

    def customize_pipeline_stage_modules(
        self,
        module_names_per_stage: list[list[str]],
        *,
        layers_prefix: str,
        text_model: nn.Module | None = None,
    ) -> list[list[str]]:
        """Keep the final stream readout on the last pipeline stage, beside the final norm and the head.

        Args:
            module_names_per_stage: The planner's module names, one list per stage; it knows the token
                embedding, the blocks, the final norm and the head.
            layers_prefix: Name prefix of the text decoder, ending in ``.``.
            text_model: Unused; the readout's location is fixed by this class.

        Returns:
            Copies of the per-stage lists with the readout and, when the model has one, the multi-token
            prediction head appended to the last stage.

        Raises:
            NotImplementedError: If the vision tower is built; it is not staged for a pipeline.
        """
        del text_model
        if self.model.vision_tower is not None:
            raise NotImplementedError(
                "Nemotron Shortcut build_vision_tower is not implemented with pipeline parallelism"
            )
        stage_modules = [list(modules) for modules in module_names_per_stage]
        stage_modules[-1].append(f"{layers_prefix}residual_readout")
        if self.mtp is not None:
            stage_modules[-1].append("mtp")
        return stage_modules

    def get_pipeline_stage_metas(
        self, *, is_first: bool, microbatch_size: int, seq_len: int, dtype: torch.dtype
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Describe what this pipeline stage receives and sends.

        Args:
            is_first: Whether this stage holds the token embedding.
            microbatch_size: Number of rows in one pipeline microbatch.
            seq_len: Tokens per row.
            dtype: Compute dtype of the pipeline. The wide residual crosses a stage boundary in it, or in FP32
                with ``residual_in_fp32``.

        Returns:
            Input and output meta tensors: token IDs [batch, sequence] into the first stage, the wide residual
            [batch, sequence, num_streams * hidden] between stages, and from the last stage the logits [batch,
            sequence, vocab] or, for the recipe's fused loss, the hidden states [batch, sequence, hidden]. A
            model with a multi-token prediction head adds one [batch, sequence, hidden] tensor per depth to
            everything but the token IDs, and an int32 [batch, sequence] document numbering after the last
            stage's outputs.
        """
        config = self.config.text_config
        stream_width = config.wide_residual_num_streams * config.hidden_size
        stream_dtype = torch.float32 if config.residual_in_fp32 else dtype
        if is_first:
            inputs = torch.empty((microbatch_size, seq_len), device="meta", dtype=torch.long)
        else:
            inputs = torch.empty((microbatch_size, seq_len, stream_width), device="meta", dtype=stream_dtype)
        if self.lm_head is None:
            width, output_dtype = stream_width, stream_dtype
        elif self._pp_return_hidden_states:
            width, output_dtype = config.hidden_size, dtype
        else:
            width, output_dtype = config.vocab_size, self.lm_head.logits_dtype or dtype
        outputs = torch.empty((microbatch_size, seq_len, width), device="meta", dtype=output_dtype)
        if not self.mtp_config.enabled:
            return (inputs,), (outputs,)
        depths = tuple(
            torch.empty((microbatch_size, seq_len, config.hidden_size), device="meta", dtype=dtype)
            for _ in range(self.mtp_config.num_layers)
        )
        if self.lm_head is None:
            return ((inputs,) if is_first else (inputs, *depths)), (outputs, *depths)
        documents = torch.empty((microbatch_size, seq_len), device="meta", dtype=torch.int32)
        return (inputs, *depths), (outputs, *depths, documents)

    @torch.no_grad()
    def initialize_weights(
        self, buffer_device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        """Initialize every parameter and routing buffer without a checkpoint.

        Projections are normal with ``initializer_range``; the output projection of every residual branch uses
        that value divided by ``sqrt(num_residual_layers)``. Norm weights are one. Read logits start at an even
        mix whose weights sum to ``num_streams / (num_streams - 1)``, write logits are spread around zero,
        retention starts at ``wide_residual_retention_init``, and the GDP decay parameters are sampled from the
        configured time-step and ``A`` ranges. The router correction bias is zero.

        Args:
            buffer_device: Device for parameters and buffers; None keeps the parameters' device.
            dtype: Unused; storage precision is the one the constructor established from the configuration.
                The values are written in that precision: a whole-model FP32 pass would double the footprint
                of the parameter shells that the loader materializes before it reads a checkpoint.
        """
        del dtype
        parameter_device = next(self.parameters()).device
        device = buffer_device or parameter_device
        if parameter_device != device:
            self.to_empty(device=device)
        config = self.config.text_config
        std = config.initializer_range
        output_std = std / math.sqrt(config.num_residual_layers)
        num_streams = config.wide_residual_num_streams
        forget_ratio = (1.0 - config.wide_residual_retention_init) / config.wide_residual_retention_max_forget
        scale = config.wide_residual_streamwise_sigmoid_init_scale
        log_step_min, log_step_max = math.log(config.gdp_time_step_min), math.log(config.gdp_time_step_max)
        for name, parameter in self.named_parameters():
            if name.endswith(("read_logit", "shortcut_read.logit", "residual_readout.logit")):
                parameter.fill_(math.log(1.0 / (num_streams - 1)))
            elif name.endswith("write_logit"):
                parameter.copy_(torch.linspace(-scale, scale, num_streams))
            elif name.endswith("retention_logit"):
                parameter.fill_(math.log((1.0 - forget_ratio) / forget_ratio))
            elif name.endswith("dt_bias"):
                time_step = torch.exp(torch.rand(parameter.shape) * (log_step_max - log_step_min) + log_step_min)
                time_step = time_step.clamp(min=config.gdp_time_step_floor)
                # Inverse of softplus, so that softplus(dt_bias) is the sampled time step.
                parameter.copy_(time_step + torch.log(-torch.expm1(-time_step)))
            elif name.endswith("A_log"):
                parameter.copy_(torch.empty(parameter.shape).uniform_(*config.gdp_a_init_range).log())
            elif name.endswith(".bias"):
                parameter.zero_()
            elif parameter.ndim == 1:
                parameter.fill_(1.0)
            elif name.endswith(_OUTPUT_PROJECTION_SUFFIXES):
                nn.init.normal_(parameter, std=output_std)
            else:
                nn.init.normal_(parameter, std=std)
        for name, buffer in self.named_buffers():
            if name.endswith("e_score_correction_bias"):
                buffer.zero_()

    def update_moe_gate_bias(self) -> None:
        """Keep the checkpoint's router correction biases fixed during fine-tuning."""
        return


ModelClass = Nemotron4ForConditionalGeneration
