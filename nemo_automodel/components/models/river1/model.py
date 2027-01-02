# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""River-1 text training with stage-local, row-sharded conditional memory.

Training uses the reference's set_eval_numerics(False) precision contract.

Architecture reference (modeling_river1.py)
https://huggingface.co/riverai-org/River-1-Base/tree/ddbd2d063c14c2d8f905eba3088f02e3214776cc
River-1 Open Model License Agreement, Copyright © River AI Inc.
"""

from __future__ import annotations

import logging
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.utils import cached_file

from nemo_automodel.components.distributed.context_parallel.sharder import ContextParallelSharder
from nemo_automodel.components.models.common import BackendConfig, HFCheckpointingMixin
from nemo_automodel.components.models.common.lm_head import LMHead, slice_logits_to_keep
from nemo_automodel.components.models.common.tie_word_embeddings import (
    TieSupport,
    reject_unsupported_tie_word_embeddings,
)
from nemo_automodel.components.models.common.utils import cast_model_to_dtype
from nemo_automodel.components.models.inkling2.context_parallel import gather_sequence
from nemo_automodel.components.moe.config import MoEOverrides, routing_replay_enabled
from nemo_automodel.components.moe.fsdp_mixin import MoEFSDPSyncMixin
from nemo_automodel.components.moe.layers import MoE
from nemo_automodel.shared.utils import dtype_from_str

from . import fused
from .attention import River1Attention, batch_layout
from .backend import is_fused
from .config import River1Config
from .cp import CPBatch, prepare_cp_inputs
from .engram import River1Engram
from .fsdp import PARALLELIZER, engram_owner_parameters
from .layers import (
    River1FinalBlock,
    River1FinalMHC,
    River1GatedRMSNorm,
    River1MHC,
    River1NormGate,
    River1RMSNorm,
    River1ShortConv,
)
from .moe import River1Gate, River1MLP, river_moe_config
from .packing import prepare_inputs
from .pipeline import River1PipelineMixin
from .state_dict_adapter import River1StateDictAdapter

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase, ProcessorMixin

    from .export import River1MetadataExporter

logger = logging.getLogger(__name__)


class River1Layer(nn.Module):
    """Read and update residual streams for attention and the latent MoE."""

    def __init__(self, config: River1Config, layer_idx: int, backend: BackendConfig) -> None:
        super().__init__()
        self.engram = River1Engram(config, layer_idx, is_fused(backend)) if layer_idx in config.engram_layers else None
        self.attn = River1Attention(config, layer_idx, backend)
        self.sconv_attn = River1ShortConv(config.hidden_size, config.short_conv_kernel)
        self.mlp = River1MLP(config, layer_idx, backend)
        self.sconv_mlp = River1ShortConv(config.hidden_size, config.short_conv_kernel)
        self._nemo_disable_activation_checkpointing = False

    @property
    def self_attn(self) -> River1Attention:
        """Expose the existing attention to MoE context-parallel setup without duplicate weights."""
        return self.attn

    @property
    def moe(self) -> MoE:
        """Expose the native expert block to the EP parallelizer without registering it twice."""
        return self.mlp.moe

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        docs: torch.Tensor,
        input_ids: torch.Tensor,
        layout: fused.BatchLayout | None = None,
        memory: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the two residual updates in checkpoint order.

        Args:
            x: Local residual streams [batch, local_sequence, streams, hidden].
            positions: Global integer rotary positions [batch, sequence].
            docs: Globally numbered document IDs [batch, sequence].
            input_ids: Vocabulary IDs [batch, sequence] used by Engram.
            layout: Batch metadata that selects the fused path for unsharded rows.
            memory: Optional Engram embeddings [batch, local_sequence, width] fetched by the caller.

        Returns:
            Updated streams [batch, local_sequence, streams, hidden].
        """
        if layout is not None:
            return self._forward_fused(x, positions, docs, input_ids, layout, memory)
        if self.engram is not None:
            x = self.engram(x, input_ids, docs)
        read, post, mixing = self.attn.mhc(x)
        branch = self.sconv_attn(self.attn(read, positions, docs), docs)
        x = self.attn.mhc.post(x, branch, post, mixing)
        read, post, mixing = self.mlp.mhc(x)
        branch = self.mlp(read)
        return self.mlp.mhc.post(x, self.sconv_mlp(branch, docs), post, mixing)

    def _forward_fused(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        docs: torch.Tensor,
        input_ids: torch.Tensor,
        layout: fused.BatchLayout,
        memory: torch.Tensor | None,
    ) -> torch.Tensor:
        with fused.outside_dispatch_modes():
            if self.engram is not None:
                x = self.engram(x, input_ids, docs, memory)
            read, post, mixing = self.attn.mhc(x)
            branch = self.sconv_attn(self.attn(read, positions, docs, layout), docs, layout)
            x = self.attn.mhc.post(x, branch, post, mixing)
            read, post, mixing = self.mlp.mhc(x)
        branch = self.mlp(read)
        with fused.outside_dispatch_modes():
            return self.mlp.mhc.post(x, self.sconv_mlp(branch, docs, layout), post, mixing)


class River1Model(nn.Module):
    """Text backbone, optionally trimmed to one pipeline stage."""

    def __init__(
        self, config: River1Config, backend: BackendConfig, *, revision: str | None, engram_source: str | None = None
    ) -> None:
        super().__init__()
        self.config = config
        self.cp_mesh: DeviceMesh | None = None
        self.fused = is_fused(backend)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        gate = config.gated_norm_rank if "embedding" in config.gated_norm_sites else None
        self.embed = River1GatedRMSNorm(config.hidden_size, config.layer_norm_eps, gate, self.fused)
        self.layers = nn.ModuleDict({str(i): River1Layer(config, i, backend) for i in range(config.num_hidden_layers)})
        self.final = River1FinalBlock(config, self.fused)
        self.engram_snapshot_dir: Path | None = None
        source = engram_source or config.name_or_path
        if config.engram_layers and source:
            relative_asset = Path(config.engram_file)
            if not relative_asset.parts or relative_asset.is_absolute() or ".." in relative_asset.parts:
                raise ValueError(f"Invalid relative River-1 Engram asset path: {config.engram_file!r}")
            path = Path(cached_file(source, config.engram_file, revision=revision)).absolute()
            # Keep the snapshot path. Resolving this symlink would lead into the Hub's shared blobs directory.
            self.engram_snapshot_dir = path.parents[len(relative_asset.parts) - 1]
            for layer in self.layers.values():
                if layer.engram is not None:
                    layer.engram.attach_asset(path)

    def forward(
        self, x: torch.Tensor, input_ids: torch.Tensor, positions: torch.Tensor, docs: torch.Tensor
    ) -> torch.Tensor:
        """Run every locally owned layer, retaining document and token identities.

        Args:
            x: Token IDs [batch, sequence] or incoming streams [batch, sequence, streams, hidden].
            input_ids: Original vocabulary IDs [batch, sequence].
            positions: Document-relative positions [batch, sequence].
            docs: Globally numbered document IDs [batch, sequence].

        Returns:
            Streams [batch, sequence, streams, hidden] or final states [batch, sequence, hidden].
        """
        if self.embed_tokens is not None:
            x = self.embed(self.embed_tokens(input_ids))
            x = x.unsqueeze(2).expand(-1, -1, self.config.mhc_streams, -1).contiguous()
        if self.cp_mesh is not None:
            # PP carries only this rank's integer metadata. Recover the document layout
            # once per stage, keeping embeddings and the four residual streams local.
            metadata = torch.stack((input_ids, positions, docs), dim=-1)
            input_ids, positions, docs = gather_sequence(metadata, self.cp_mesh, differentiable=False).unbind(-1)
        if self.fused and (self.cp_mesh is None or self.cp_mesh.size() == 1):
            layout = batch_layout(positions, docs, self.config)
            for layer in self.layers.values():
                # The owner exchange synchronizes with the host; keep it out of the checkpoint recompute.
                memory = None if layer.engram is None else layer.engram.lookup(input_ids, docs, x.size(1))
                x = layer(x, positions, docs, input_ids, layout, memory)
        else:
            for layer in self.layers.values():
                x = layer(x, positions, docs, input_ids)
        return self.final(x) if self.final is not None else x


class River1ForCausalLM(River1PipelineMixin, HFCheckpointingMixin, PreTrainedModel, MoEFSDPSyncMixin):
    """Unquantized River-1 training, with FP32 controllers, initial routers and logits."""

    config_class = River1Config
    base_model_prefix = "model"
    tie_word_embeddings_support = TieSupport.UNTIED_ONLY
    _keep_in_fp32_modules_strict = ["mhc", "router_bias"]
    _owns_packed_attention = True
    _owns_cp_attention = True
    _packed_cp_attn_backends = ("eager", "sdpa", "torch", "te")
    _supports_sdpa = True

    @dataclass(frozen=True)
    class ModelCapabilities:
        """River-1 uses per-stage expert and memory ownership."""

        supports_tp: bool = False
        supports_cp: bool = True
        supports_pp: bool = True
        supports_ep: bool = True
        supports_thd: bool = True

    def __init__(
        self,
        config: River1Config,
        backend: BackendConfig | None = None,
        *,
        moe_overrides: MoEOverrides | None = None,
        revision: str | None = None,
        engram_source: str | None = None,
        logits_dtype: torch.dtype | None = torch.float32,
    ) -> None:
        """Build the model.

        Args:
            config: River-1 architecture.
            backend: Execution options; defaults to portable PyTorch kernels.
            moe_overrides: Optional routing replay settings.
            revision: Hub revision of the Engram hash asset.
            engram_source: Hub id or directory holding the Engram hash asset, for builds from a
                configuration whose ``name_or_path`` stays empty so that no weights are fetched.
            logits_dtype: Output dtype of the LM head.
        """
        reject_unsupported_tie_word_embeddings(type(self), config)
        if moe_overrides:
            config = copy(config)
            config.enable_routing_replay = routing_replay_enabled(moe_overrides)
        super().__init__(config)
        self.backend = backend or BackendConfig(
            attn="sdpa", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch", rope_fusion=False
        )
        if self.backend.rms_norm != "torch_fp32":
            raise ValueError("River-1 requires rms_norm='torch_fp32' to preserve the reference reduction precision")
        if self.backend.dispatcher == "mok":
            raise ValueError(
                "River-1 does not support dispatcher='mok': MoK lacks latent experts and "
                "shared experts wider than one routed expert"
            )
        if config.numerical_contract.get("fp8_gemms", "off") != "off":
            logger.info("River-1 training disables the checkpoint's evaluation-only NVFP4/MXFP8 emulation")
        self._keep_in_fp32_modules_strict = [
            *self._keep_in_fp32_modules_strict,
            *(f"layers.{i}.mlp.moe.gate.router" for i in range(config.router_fp32_first_layers)),
        ]
        self.cp_mesh: DeviceMesh | None = None
        self.moe_config = river_moe_config(config, fused_weighting=is_fused(self.backend))
        self.model = River1Model(config, self.backend, revision=revision, engram_source=engram_source)
        if is_fused(self.backend):
            # One resident FSDP unit for every block's small FP32 controllers.
            self._fsdp_shard_across_blocks = ("mhc",)
        self.lm_head = LMHead(config.hidden_size, config.vocab_size, logits_dtype=logits_dtype)
        if self.backend.enable_hf_state_dict_adapter:
            self.state_dict_adapter = River1StateDictAdapter(config, self.backend)
        dtype = dtype_from_str(config.dtype, torch.get_default_dtype())
        cast_model_to_dtype(self, dtype)
        if not self.lm_head.weight.is_meta:
            self.initialize_weights(dtype=dtype)

    def set_cp_mesh(self, cp_mesh: DeviceMesh) -> None:
        """Bind a stage's contiguous CP mesh to its sequence-dependent modules."""
        self.cp_mesh = cp_mesh
        self.model.cp_mesh = cp_mesh
        for module in self.model.modules():
            if isinstance(module, (River1Attention, River1ShortConv, River1Engram)):
                module.cp_mesh = cp_mesh

    def prepare_model_inputs_for_cp(self, batch: CPBatch, *, num_chunks: int = 1) -> dict[str, ContextParallelSharder]:
        """Return a contiguous sharder that assigns document IDs before dividing the sequence."""
        return prepare_cp_inputs(batch, num_chunks=num_chunks)

    def get_input_embeddings(self) -> nn.Embedding:
        """Return the vocabulary embedding owned by the first stage."""
        return self.model.embed_tokens

    def get_output_embeddings(self) -> LMHead:
        """Return the separate output projection owned by the last stage."""
        return self.lm_head

    def _get_consolidated_hf_metadata_exporter(
        self, *, tokenizer: PreTrainedTokenizerBase | ProcessorMixin | None, original_model_path: str | None
    ) -> River1MetadataExporter:
        """Keep the hash metadata next to the consolidated table weights."""
        from .export import River1MetadataExporter

        return River1MetadataExporter(self, snapshot_dir=self.model.engram_snapshot_dir)

    def _nemo_prepare_model_owned_dtensors(self, fsdp_mesh: DeviceMesh) -> set[nn.Parameter]:
        """Keep the table DTensors bound by the parallelizer out of enclosing FSDP units."""
        return engram_owner_parameters(self)

    def forward(
        self,
        input_ids: torch.Tensor,
        metadata: torch.Tensor | None = None,
        *,
        position_ids: torch.Tensor | None = None,
        seq_idx: torch.Tensor | None = None,
        river_doc_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
        seq_lens_padded: torch.Tensor | None = None,
        cu_seqlens_padded: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        output_hidden_states: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | CausalLMOutputWithPast:
        """Run training on token rows, flattened THD input, or one pipeline payload.

        Args:
            input_ids: Integer [batch, sequence] or [tokens] input. Later stages receive
                residual streams [batch, sequence, streams, hidden] here.
            metadata: Pipeline [batch, sequence, 3] IDs, positions and document IDs.
            position_ids: Rotary positions [batch, sequence] or [tokens].
            seq_idx: Document IDs [batch, sequence] or [tokens].
            river_doc_ids: Precomputed global document numbers [batch, local_sequence] from the CP sharder.
            attention_mask: Validity or document IDs [batch, sequence], or block-causal
                NEAT mask [batch, 1, sequence, sequence].
            cu_seqlens: Cumulative real token offsets [documents + 1].
            seq_lens: Real lengths [batch, documents].
            seq_lens_padded: Physical lengths [batch, documents].
            cu_seqlens_padded: Physical token offsets [documents + 1].
            padding_mask: Padding indicators [batch, sequence] or [tokens].
            loss_mask: Supervision mask [batch, sequence] passed through the pipeline.
                The recipe consumes it in the loss, and context tokens remain visible.
            logits_to_keep: Suffix length or indices [kept] to project.
            output_hidden_states: Include final states for chunked linear loss.

        Returns:
            Logits [batch, sequence, vocab] or [tokens, vocab], optionally wrapped with
            matching final hidden states [..., hidden]. Intermediate stages return
            residual streams and metadata with the shapes above. Fused PP loss
            receives the final [batch, sequence, hidden] states directly.
        """
        flattened = input_ids.ndim == 1
        if self.model.embed_tokens is not None:
            tokens = torch.atleast_2d(input_ids)
            if river_doc_ids is not None:
                if position_ids is None or river_doc_ids.shape != tokens.shape or position_ids.shape != tokens.shape:
                    raise ValueError("River-1 requires aligned local token IDs, positions and document IDs")
                positions, docs = position_ids, river_doc_ids
            elif self.cp_mesh is not None and self.cp_mesh.size() > 1:
                raise ValueError("River-1 CP requires global document IDs from prepare_model_inputs_for_cp")
            else:
                positions, docs = prepare_inputs(
                    tokens,
                    position_ids,
                    seq_idx,
                    attention_mask,
                    cu_seqlens,
                    seq_lens,
                    seq_lens_padded,
                    cu_seqlens_padded,
                    padding_mask,
                )
        else:
            if metadata is None or metadata.shape != (*input_ids.shape[:2], 3) or metadata.dtype != torch.long:
                raise ValueError("River-1 pipeline requires int64 token metadata [batch, sequence, 3]")
            tokens, positions, docs = metadata.unbind(-1)
        hidden = self.model(input_ids, tokens, positions, docs)
        if self.lm_head is None:
            if metadata is None:
                metadata = torch.stack((tokens, positions, docs), dim=-1).long()
            return hidden.contiguous(), metadata
        if self._pp_return_hidden_states:
            return hidden
        if flattened:
            hidden = hidden.squeeze(0)
        logits = self.lm_head(slice_logits_to_keep(hidden, logits_to_keep))
        if output_hidden_states:
            return CausalLMOutputWithPast(logits=logits, hidden_states=hidden)
        return logits

    @torch.no_grad()
    def initialize_weights(
        self, buffer_device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        """Initialize the materialized stage, including previously empty meta tensors."""
        device = buffer_device or next(self.parameters()).device
        std = self.config.initializer_range
        for module in self.modules():
            if isinstance(module, (River1MHC, River1FinalMHC, River1NormGate, River1ShortConv, River1RMSNorm)):
                module.reset_parameters()
            elif isinstance(module, (nn.Embedding, LMHead)):
                nn.init.normal_(module.weight, std=std)
            elif isinstance(module, River1Attention):
                for parameter in module.parameters(recurse=False):
                    nn.init.normal_(parameter, std=std)
                for projection in module.children():
                    if isinstance(projection, nn.Linear):
                        nn.init.normal_(projection.weight, std=std)
            elif isinstance(module, River1Engram):
                module.init_weights()
            elif isinstance(module, River1MLP):
                module.moe.init_weights(device, init_std=std)
                if isinstance(module.moe.gate, River1Gate):
                    nn.init.normal_(module.moe.gate.router, std=std)
                    module.moe.gate.router_bias.zero_()


River1ForCausalLM.parallelizer = PARALLELIZER
ModelClass = River1ForCausalLM
