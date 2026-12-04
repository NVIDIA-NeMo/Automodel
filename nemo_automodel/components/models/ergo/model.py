# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Ergo causal model with an FP32 residual stream."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from transformers.modeling_outputs import CausalLMOutputWithPast

from nemo_automodel.components.distributed.context_parallel.sharder import (
    ContextParallelSharder,
    contiguous_local_indices,
    round_robin_local_indices,
    shard_batch_aux_only,
    shard_sequence_for_cp_contiguous,
    shard_sequence_for_cp_round_robin,
)
from nemo_automodel.components.models.common import BackendConfig, HFCheckpointingMixin, LMHead, slice_logits_to_keep
from nemo_automodel.components.models.common.packing import prepare_packed_metadata
from nemo_automodel.components.models.common.tie_word_embeddings import (
    TieSupport,
    reject_unsupported_tie_word_embeddings,
)
from nemo_automodel.components.models.common.utils import cast_model_to_dtype
from nemo_automodel.components.models.ergo.config import ErgoConfig
from nemo_automodel.components.models.ergo.context_parallel import shard_batch, shard_te_batch
from nemo_automodel.components.models.ergo.layers import ErgoBlock, ErgoRMSNorm, ErgoTokenEmbedding
from nemo_automodel.components.models.ergo.magi_cp import prepare_magi_inputs
from nemo_automodel.components.models.ergo.parallelization import ErgoParallelizer
from nemo_automodel.components.models.ergo.rope import ErgoRotaryFrequencies
from nemo_automodel.components.models.ergo.state_dict_adapter import ErgoStateDictAdapter
from nemo_automodel.components.moe.fsdp_mixin import MoEFSDPSyncMixin
from nemo_automodel.components.utils.model_utils import squeeze_input_for_thd
from nemo_automodel.shared.utils import dtype_from_str

if TYPE_CHECKING:
    from nemo_automodel.components.models.ergo.sglang_reference import ErgoSGLangReference


class ErgoModel(nn.Module):
    """Embedding, globally numbered decoder blocks and final normalization."""

    def __init__(self, config: ErgoConfig, backend: BackendConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.config = config
        self.backend = backend
        self.cp_mesh: DeviceMesh | None = None
        self.sglang_reference: ErgoSGLangReference | None = None
        if config.sglang_reference:
            from nemo_automodel.components.models.ergo.sglang_reference import ErgoSGLangReference

            self.sglang_reference = ErgoSGLangReference(config, backend, dtype)
        self.embed_tokens = ErgoTokenEmbedding(config.vocab_size, config.hidden_size)
        rotary_frequencies = ErgoRotaryFrequencies(config)
        self.layers = nn.ModuleDict(
            {
                str(i): ErgoBlock(config, i, backend, dtype, rotary_frequencies=rotary_frequencies)
                for i in range(config.num_hidden_layers)
            }
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        **attn_kwargs: Any,
    ) -> torch.Tensor:
        """Return FP32 states, preserving CP-local token ownership.

        Args:
            input_ids: Integer IDs [batch, global_sequence] on the first stage,
                or FP32 residuals [batch, local_sequence, hidden] on later stages.
                Packed TE IDs remain global [1, tokens] with local indices in
                metadata; later stages receive [1, local_tokens, hidden].
            position_ids: Integer RoPE positions matching local token axes.
            attention_mask: Local document IDs [batch, local_sequence], or a
                boolean allow-mask [batch, 1, sequence, sequence] without CP.
            padding_mask: Boolean padding indicators matching local token axes.
            **attn_kwargs: Backend-specific packed attention metadata. The
                ergo_local_indices map selects stage-zero IDs exactly once.
                Magi adds the step's ergo_magi_plans and this microbatch's
                index ergo_magi_microbatch [1], resolved here to ergo_magi_plan.

        Returns:
            FP32 states [batch, local_sequence, hidden] or [tokens, hidden].
            The opt-in SGLang reference returns its fused BF16 norm output.
        """
        if self.sglang_reference is not None:
            if attention_mask is not None or padding_mask is not None or attn_kwargs:
                raise ValueError(
                    "Ergo sglang_reference supports unpadded single-request prefill without attention metadata"
                )
            return self.sglang_reference.hidden_states(self, input_ids, position_ids)
        packed = attn_kwargs.get("qkv_format") == "thd"
        local_indices = attn_kwargs.pop("ergo_local_indices", None)
        magi_microbatch = attn_kwargs.pop("ergo_magi_microbatch", None)
        if magi_microbatch is not None:
            # Resolve the plan once per stage, outside the checkpointed layers.
            attn_kwargs["ergo_magi_plan"] = attn_kwargs.pop("ergo_magi_plans").select(magi_microbatch)
        if packed and local_indices is not None and self.embed_tokens is not None:
            input_ids = input_ids.reshape(-1).index_select(0, local_indices.reshape(-1))
        if packed:
            input_ids, position_ids, padding_mask, attn_kwargs = squeeze_input_for_thd(
                input_ids, position_ids, padding_mask, attn_kwargs
            )
            attention_mask = None
            if self.backend.attn == "fa4":
                prepared = prepare_packed_metadata(self, (input_ids,), {**attn_kwargs, "padding_mask": padding_mask})
                if prepared is not None:
                    _, attn_kwargs = prepared
                    attn_kwargs.pop("padding_mask")
        if self.embed_tokens is None:
            if input_ids.ndim != (2 if packed else 3) or not input_ids.is_floating_point():
                raise ValueError("An Ergo middle/final PP stage expects floating residuals matching its token layout")
            residual = input_ids.float()
        else:
            if input_ids.ndim != (1 if packed else 2) or input_ids.is_floating_point():
                raise ValueError("Ergo expects [batch, sequence] token IDs or native THD [tokens] IDs")
            residual = self.embed_tokens(input_ids).float()
            if not packed and self.cp_mesh is not None:
                shard = (
                    shard_sequence_for_cp_contiguous
                    if self.backend.attn == "sdpa"
                    else shard_sequence_for_cp_round_robin
                )
                residual, _, _ = shard(self.cp_mesh, residual)
        token_shape = residual.shape[:-1]
        if position_ids is None:
            position_ids = torch.arange(token_shape[1], device=residual.device).expand(token_shape)
        if position_ids.shape != token_shape:
            raise ValueError("Ergo position_ids must match the token shape")
        if padding_mask is None and attention_mask is not None and attention_mask.ndim == 2:
            padding_mask = attention_mask == 0
        if (
            attention_mask is None
            and padding_mask is not None
            and not packed
            and (self.cp_mesh is None or self.backend.attn == "sdpa")
        ):
            attention_mask = (~padding_mask.bool()).long()
        if (
            self.backend.attn == "fa4"
            and not packed
            and attention_mask is not None
            and attention_mask.ndim == 2
            and bool((attention_mask == 1).all())
        ):
            # Rows without padding take FA4's dense causal kernel. With a mask, every layer would convert the
            # batch to variable-length segments and gather and scatter its queries, keys and values.
            attention_mask = None
        for layer in self.layers.values():
            residual = layer(residual, position_ids, attention_mask, padding_mask, **attn_kwargs)
        return self.norm(residual) if self.norm is not None else residual


class ErgoForCausalLM(HFCheckpointingMixin, nn.Module, MoEFSDPSyncMixin):
    """Train the floating Ergo target through the standard AutoModel factory."""

    tie_word_embeddings_support: TieSupport = TieSupport.UNTIED_ONLY
    _pp_keep_self_forward: bool = True
    _pp_return_hidden_states_supported: bool = True
    _pp_return_hidden_states: bool = False
    parallelizer = ErgoParallelizer()
    _keep_in_fp32_modules_strict = [
        "embed_tokens",
        "attention_norm",
        "q_norm",
        "k_norm",
        "post_attention_norm",
        "post_attention_residual",
        "ffn_norm",
        "post_ffn_norm",
        "post_ffn_residual",
        "output_transform",
        "shared_norm",
        "feed_forward.gate.weight",
        "feed_forward.gate.e_score_correction_bias",
        "model.norm",
    ]
    _packed_cp_attn_backends = ("sdpa", "te", "magi")
    packed_mask_type = "document_ids"

    @property
    def supports_thd(self) -> bool:
        """TE owns packed preparation at CP1 as well as CP>1, including PP; Magi owns it under CP."""
        return self.backend.attn in ("te", "magi")

    @property
    def _owns_cp_attention(self) -> bool:
        """SDPA owns document-preserving CP; TE retains its packed alignment."""
        return self.backend.attn == "sdpa"

    @property
    def requires_thd_batch_preparation(self) -> bool:
        """Request CP1 raw-batch conversion for FA4; TE owns its CP partitioning."""
        return self.backend.attn == "fa4"

    @dataclass(frozen=True)
    class ModelCapabilities:
        """Conservative qualification declarations, separate from runtime inference.

        The shared factory infers executable axes from the MoE mixin/backend;
        these declarations alone do not reject an experimental topology.
        """

        supports_tp: bool = False
        supports_cp: bool = True
        supports_thd: bool = True
        supports_pp: bool = False
        supports_ep: bool = False

    @classmethod
    def from_config(
        cls,
        config: ErgoConfig,
        backend: BackendConfig | None = None,
        *,
        logits_dtype: torch.dtype | None = torch.float32,
    ) -> ErgoForCausalLM:
        """Construct from the config resolved by AutoModel's public loader."""
        return cls(config, backend, logits_dtype=logits_dtype)

    def __init__(
        self,
        config: ErgoConfig,
        backend: BackendConfig | None = None,
        *,
        logits_dtype: torch.dtype | None = torch.float32,
    ) -> None:
        super().__init__()
        config.validate_architecture()
        reject_unsupported_tie_word_embeddings(type(self), config)
        self.config = config
        if config.sglang_reference and logits_dtype != torch.float32:
            raise ValueError("Ergo sglang_reference requires FP32 logits")
        self.backend = replace(backend or BackendConfig(), gate_precision=torch.float32)
        self.compute_dtype = dtype_from_str(config.compute_dtype or config.dtype, torch.bfloat16)
        self.moe_config = config.build_moe_config(self.compute_dtype)
        self.model = ErgoModel(config, self.backend, self.compute_dtype)
        self.lm_head = LMHead(
            config.hidden_size, config.vocab_size, dtype=self.compute_dtype, logits_dtype=logits_dtype
        )
        if self.backend.enable_hf_state_dict_adapter:
            self.state_dict_adapter = ErgoStateDictAdapter(config, self.moe_config, self.backend, self.compute_dtype)
        # PP checkpoint loading skips random initialization. Establish master
        # storage precision now, before sharding, independently of branch compute.
        storage_dtype = dtype_from_str(config.dtype, self.compute_dtype)
        if any(parameter.dtype != storage_dtype for parameter in self.parameters()):
            cast_model_to_dtype(self, storage_dtype, skip_modules=("output_transform", "gate"))

    def get_input_embeddings(self) -> nn.Embedding:
        """Return the untied FP32 token embedding."""
        return self.model.embed_tokens

    def prepare_model_inputs_for_cp(self, batch: dict[str, Any], *, num_chunks: int = 1) -> dict[str, Any]:
        """Select model-owned SDPA sharding or shared TE partitioning.

        Args:
            batch: Global IDs and auxiliaries [batch, sequence]. SDPA accepts
                document-ID attention masks; TE uses THD for packed documents.
            num_chunks: Positive number of pipeline microbatches.

        Returns:
            A weight-free sharder descriptor and optional padding mask. BSHD
            keeps global IDs for embedding and shards auxiliaries to
            [batch, padded_sequence / CP]. Packed TE also keeps IDs global and
            supplies local indices for stage zero; later stages keep local residuals.
        """
        if num_chunks < 1:
            raise ValueError("Ergo CP requires num_chunks >= 1")
        if self.backend.attn == "sdpa":
            return {
                "cp_sharder": ContextParallelSharder(
                    shard_batch=shard_batch, local_token_global_indices=contiguous_local_indices
                )
            }
        if self.backend.attn == "magi":
            return prepare_magi_inputs(self.model, batch, num_chunks=num_chunks)
        if self.backend.attn != "te":
            raise ValueError("Ergo context parallelism requires SDPA, TE or Magi attention")
        if batch.get("qkv_format") == "thd":
            return {"cp_sharder": ContextParallelSharder(shard_batch=partial(shard_te_batch, num_chunks=num_chunks))}
        prepared = {
            "cp_sharder": ContextParallelSharder(
                shard_batch=shard_batch_aux_only,
                local_token_global_indices=round_robin_local_indices,
            )
        }
        mask = batch.get("attention_mask")
        if mask is not None:
            if mask.ndim != 2 or torch.any((mask != 0) & (mask != 1)):
                raise ValueError("Ergo BSHD CP requires a binary right-padding mask; packed documents require THD")
            if torch.any(mask[:, 1:] > mask[:, :-1]):
                raise ValueError("Ergo BSHD CP requires right padding")
            if batch.get("padding_mask") is None:
                prepared["padding_mask"] = ~mask.bool()
        return prepared

    def get_output_embeddings(self) -> LMHead:
        """Return the untied output projection."""
        return self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        output_hidden_states: bool | None = None,
        **attn_kwargs: Any,
    ) -> CausalLMOutputWithPast | torch.Tensor:
        """Produce logits; unshifted HF labels are optional outside the recipe.

        Standard training recipes own the shift and loss. They do not pass HF
        labels here. The final normalized hidden states are also returned for
        the shared fused/chunked loss path.

        Args:
            input_ids: Global token IDs [batch, sequence] on stage zero or
                CP-local FP32 residuals [batch, local_sequence, hidden] later.
            position_ids: Integer RoPE positions matching local token axes.
            attention_mask: Local document IDs [batch, local_sequence], or a
                CP1 boolean allow-mask [batch, 1, sequence, sequence].
            padding_mask: Boolean padding indicators matching local token axes.
            labels: Unshifted HF labels [batch, sequence], CP1 only. CP recipes
                shift labels before partitioning and compute loss externally.
            logits_to_keep: Number of trailing tokens or integer token indices
                [selected_sequence] to project.
            output_hidden_states: Accepted for Hugging Face compatibility.
            **attn_kwargs: Backend-specific packed attention metadata.

        Returns:
            Model output containing local logits [batch, selected_sequence,
            vocab], local hidden states [batch, local_sequence, hidden], and an
            optional scalar CP1 loss. Non-final PP stages return FP32 residuals
            in both output fields; fused-loss PP returns only local hidden states.
        """
        del output_hidden_states
        if self.model.sglang_reference is not None:
            if not isinstance(logits_to_keep, int) or logits_to_keep != 0 or labels is not None:
                raise ValueError("Ergo sglang_reference requires all-position logits without training labels")
        if labels is not None and self.model.cp_mesh is not None and self.model.cp_mesh.size() > 1:
            raise ValueError("Ergo CP requires recipe-owned shifted labels and external loss")
        hidden = self.model(input_ids, position_ids, attention_mask, padding_mask, **attn_kwargs)
        if hidden.ndim == 2:
            hidden = hidden.unsqueeze(0)
        if self.lm_head is None:
            if labels is not None:
                raise ValueError("Only Ergo's final pipeline stage can compute a language-model loss")
            return CausalLMOutputWithPast(logits=hidden, hidden_states=hidden)
        hidden = hidden.to(self.compute_dtype)
        if self._pp_return_hidden_states:
            if labels is not None:
                raise ValueError("Pipeline hidden-state output requires an external loss")
            return hidden
        if self.model.sglang_reference is not None:
            logits = self.model.sglang_reference.logits(hidden, self.lm_head.weight)
        else:
            logits = self.lm_head(slice_logits_to_keep(hidden, logits_to_keep))
        loss = None
        if labels is not None:
            if logits.shape[:2] != labels.shape:
                raise ValueError("HF labels require unsliced logits matching [batch, sequence]")
            loss = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, self.config.vocab_size), labels[:, 1:].reshape(-1), ignore_index=-100
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits, hidden_states=hidden)

    def get_pipeline_stage_metas(
        self, *, is_first: bool, microbatch_size: int, seq_len: int, dtype: torch.dtype
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Describe token inputs, FP32 residual transport, and final logits.

        Args:
            is_first: Whether this stage owns the token embedding.
            microbatch_size: Number of sequences in one pipeline microbatch.
            seq_len: Global tokens per sequence before CP padding.
            dtype: Framework compute dtype for a final projection without a logits override.

        Returns:
            Input/output meta tensors: IDs [B,S], CP-local residuals [B,L,H],
            or logits [B,L,V], where L is padded_sequence / CP.
        """
        cp_size = self.model.cp_mesh.size() if self.model.cp_mesh is not None else 1
        local_seq_len = ((seq_len + 2 * cp_size - 1) // (2 * cp_size)) * 2 if cp_size > 1 else seq_len
        shape = (microbatch_size, local_seq_len)
        inputs = torch.empty(
            (microbatch_size, seq_len) if is_first else (*shape, self.config.hidden_size),
            device="meta",
            dtype=torch.long if is_first else torch.float32,
        )
        hidden_output = self.lm_head is None or self._pp_return_hidden_states
        width = self.config.hidden_size if hidden_output else self.config.vocab_size
        output_dtype = (
            torch.float32
            if self.lm_head is None
            else (self.compute_dtype if hidden_output else self.lm_head.logits_dtype or dtype)
        )
        outputs = torch.empty((*shape, width), device="meta", dtype=output_dtype)
        return (inputs,), (outputs,)

    @torch.no_grad()
    def initialize_weights(
        self, buffer_device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        """Materialize and initialize every parameter and routing buffer.

        Storage and compute precision are the ones the constructor established from the configuration
        (``dtype`` and ``compute_dtype``); this method changes neither.

        Args:
            buffer_device: Device for parameters and buffers; None keeps the parameters' device.
            dtype: Unused. The checkpoint loader passes the dtype of the model's first parameter, the token
                embedding, which is FP32 at every storage precision and so says nothing about the model.
        """
        del dtype
        parameter_device = next(self.parameters()).device
        device = buffer_device or parameter_device
        # The public loader materializes sharded storage before calling this
        # hook. Preserve those allocations and the FSDP parameter ownership.
        if parameter_device != device:
            self.to_empty(device=device)
        # Names here are this family's checkpoint schema, not an inference of
        # another model's precision policy. All scale holders are initialized.
        for name, parameter in self.named_parameters():
            if name.endswith(".scale"):
                parameter.fill_(0.0 if "residual.scale" in name else 1.0)
            elif parameter.ndim == 1:
                parameter.fill_(1.0)
            else:
                nn.init.normal_(parameter, std=self.config.initializer_range)
        for name, buffer in self.named_buffers():
            if name.endswith("e_score_correction_bias"):
                buffer.zero_()

    def update_moe_gate_bias(self) -> None:
        """Keep source correction biases fixed during fine-tuning."""
        return


ModelClass = ErgoForCausalLM
