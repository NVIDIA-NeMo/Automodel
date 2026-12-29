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

"""MiniMax M3 (mixed sparse/dense MoE) text backbone.

Stage 1 implements ``MiniMaxM3TextModel`` and the standalone
``MiniMaxM3SparseForCausalLM`` so the language path can be parity-tested against
the sglang reference before the vision tower / VLM wrapper (Stage 3) embeds the
text model as ``language_model``.
"""

from copy import copy
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn as nn

from nemo_automodel.components.distributed.context_parallel.sharder import (
    ContextParallelSharder,
    round_robin_local_indices,
    shard_batch_aux_only,
    shard_sequence_for_cp_round_robin,
)
from nemo_automodel.components.distributed.pipelining.media import next_vlm_media_chunk
from nemo_automodel.components.models.common import (
    BackendConfig,
    get_rope_config,
)
from nemo_automodel.components.models.common.hf_checkpointing_mixin import HFCheckpointingMixin
from nemo_automodel.components.models.common.lm_head import LMHead
from nemo_automodel.components.models.common.packing import PackedMaskType
from nemo_automodel.components.models.common.tie_word_embeddings import (
    TieSupport,
    reject_unsupported_tie_word_embeddings,
)
from nemo_automodel.components.models.common.utils import cast_model_to_dtype
from nemo_automodel.components.models.gpt_oss.rope_utils import RotaryEmbedding, position_ids_to_freqs_cis
from nemo_automodel.components.models.minimax_m3_vl.config import MiniMaxM3VLConfig, MiniMaxM3VLTextConfig
from nemo_automodel.components.models.minimax_m3_vl.layers import Block, MiniMaxM3MSAAttention, MiniMaxM3RMSNorm
from nemo_automodel.components.models.minimax_m3_vl.msa import MSAMicrobatch
from nemo_automodel.components.models.minimax_m3_vl.mtp import MiniMaxM3MTP
from nemo_automodel.components.models.minimax_m3_vl.state_dict_adapter import (
    MiniMaxM3StateDictAdapter,
    MiniMaxM3VLStateDictAdapter,
)
from nemo_automodel.components.models.minimax_m3_vl.vision_encoder import MiniMaxM3VisionModel
from nemo_automodel.components.moe.config import MoEConfig, MoEOverrides
from nemo_automodel.components.moe.fsdp_mixin import MoEFSDPSyncMixin
from nemo_automodel.components.utils.model_utils import squeeze_input_for_thd
from nemo_automodel.shared.utils import dtype_from_str as get_dtype


@dataclass
class MiniMaxM3CausalLMOutput:
    """Forward output carrying the primary logits and optional per-depth MTP logits."""

    logits: torch.Tensor
    mtp_per_depth_logits: list[torch.Tensor] | None = None


def build_moe_config(config: Any, dtype: torch.dtype) -> MoEConfig:
    """Build the routed-expert ``MoEConfig`` for the M3 backbone.

    Shared experts are handled in :class:`~...layers.Block` (SwiGLU-OAI), so
    ``n_shared_experts`` is 0 here. Routed experts use the ``swigluoai``
    activation ``gate * sigmoid(alpha * gate) * (up + 1)`` over the concatenated
    grouped gate/up projection produced by ``MoESplitExpertsStateDictMixin``.
    """
    return MoEConfig(
        dim=config.hidden_size,
        inter_dim=config.intermediate_size,
        moe_inter_dim=config.intermediate_size,
        n_routed_experts=config.num_local_experts,
        n_shared_experts=0,
        n_activated_experts=config.num_experts_per_tok,
        n_expert_groups=0,
        n_limited_groups=0,
        train_gate=True,
        gate_bias_update_factor=1e-3,
        score_func="sigmoid" if str(getattr(config, "scoring_func", "sigmoid")).lower() != "softmax" else "softmax",
        route_scale=float(getattr(config, "routed_scaling_factor", 1.0)),
        aux_loss_coeff=0.0,
        norm_topk_prob=True,
        router_bias=False,
        expert_bias=False,
        expert_activation="swigluoai",
        activation_alpha=float(getattr(config, "swiglu_alpha", 1.702)),
        activation_limit=float(getattr(config, "swiglu_limit", 7.0)),
        softmax_before_topk=False,
        force_e_score_correction_bias=bool(getattr(config, "use_routing_bias", True)),
        # Released MiniMax-M3 checkpoints store the router gate weight in fp32
        # (same 1e-3-quantized correction-bias lattice as MiniMax-M2.7); allocate
        # it fp32 so every construction path keeps the gate's FSDP dtype group
        # uniform with its fp32 bias buffer (AMINT-286 pattern).
        gate_dtype=torch.float32,
        router_weights_fp32=True,
        dtype=dtype,
    )


class MiniMaxM3TextModel(nn.Module):
    """Embedding + decoder stack + final norm for the M3 text backbone."""

    def __init__(
        self,
        config: MiniMaxM3VLTextConfig,
        backend: BackendConfig,
        *,
        moe_config: MoEConfig | None = None,
        moe_overrides: MoEOverrides | None = None,
    ) -> None:
        super().__init__()
        self.backend = backend
        # MiniMax M3 routes experts in fp32 (sglang hardcodes the router gate to
        # fp32: projection + sigmoid + correction-bias add). Forcing it here avoids
        # bf16 top-k drift -> different expert selection -> different logits. Set
        # before the decoder/MTP blocks (which build the MoE gates) are constructed.
        if self.backend.gate_precision is None:
            self.backend.gate_precision = torch.float32
        self.config = config
        self.config.num_experts = getattr(config, "num_local_experts", getattr(config, "num_experts", None))

        dtype = get_dtype(getattr(config, "torch_dtype", "bfloat16"), torch.bfloat16)
        if moe_config is not None and moe_overrides is not None:
            raise ValueError("Cannot pass both moe_config and moe_overrides; use one or the other.")
        self.moe_config = moe_config or build_moe_config(config, dtype)
        if moe_overrides:
            self.moe_config = replace(self.moe_config, **moe_overrides)

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, dtype=dtype)

        self.layers = torch.nn.ModuleDict()
        for layer_id in range(config.num_hidden_layers):
            self.layers[str(layer_id)] = Block(layer_id, config, self.moe_config, backend)
        msa_layers = [b.self_attn for b in self.layers.values() if isinstance(b.self_attn, MiniMaxM3MSAAttention)]
        # Decided here, on the whole model, so every pipeline stage's deep copy carries the same answer.
        self.uses_msa = bool(msa_layers)
        self._msa_forced_blocks = (
            (msa_layers[0].indexer.init_blocks, msa_layers[0].indexer.local_blocks) if msa_layers else (0, 0)
        )
        if self.uses_msa and int(getattr(config, "num_mtp_modules", 0) or 0) > 0:
            raise NotImplementedError("MiniMax M3 MSA sparse attention supports MTP0 only; set num_mtp_modules=0")
        if self.uses_msa and len(msa_layers) != len(self.layers) and backend.attn != "te":
            raise NotImplementedError(
                "MiniMax M3 backend.sparse_attn='msa' packs its dense attention layers to [tokens, hidden], "
                "so they isolate documents with cu_seqlens and need a varlen backend: set backend.attn='te' "
                f"(got backend.attn={backend.attn!r}). backend.attn='sdpa' ignores cu_seqlens entirely "
                "and backend.attn='flex' rejects grouped-query attention."
            )

        gemma = getattr(config, "use_gemma_norm", False)
        self.norm = MiniMaxM3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, gemma=gemma, compile_norm=backend.compile_norm
        )

        self.max_seq_len = config.max_position_embeddings
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)

        if not hasattr(config, "rope_parameters") or config.rope_parameters is None:
            rotary_dim = getattr(config, "rotary_dim", self.head_dim)
            config.rope_parameters = {
                "rope_theta": getattr(config, "rope_theta", 5000000.0),
                "rope_type": "default",
                "partial_rotary_factor": rotary_dim / self.head_dim,
            }

        base, rope_scaling, partial_rotary_factor = get_rope_config(config)
        self.rotary_emb = RotaryEmbedding(
            head_dim=self.head_dim,
            base=base,
            dtype=torch.float32,
            initial_context_length=rope_scaling.get("original_max_position_embeddings", 4096),
            scaling_factor=rope_scaling.get("factor", 1.0),
            ntk_alpha=rope_scaling.get("beta_slow", 1.0),
            ntk_beta=rope_scaling.get("beta_fast", 32.0),
            partial_rotary_factor=partial_rotary_factor,
            device=torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"),
        )

        # Multi-token prediction (DeepSeek-V3 style); shares the main lm_head.
        num_mtp = int(getattr(config, "num_mtp_modules", 0) or 0)
        self.mtp = None
        if num_mtp > 0:
            # Rollouts only supply expert IDs for the decoder.
            mtp_moe_config = replace(self.moe_config, enable_routing_replay=False)
            self.mtp = MiniMaxM3MTP(config, mtp_moe_config, backend, num_mtp)

    def make_freqs_cis(self, position_ids: torch.Tensor, **attn_kwargs: Any) -> torch.Tensor:
        return position_ids_to_freqs_cis(
            self.rotary_emb,
            position_ids,
            qkv_format=attn_kwargs.get("qkv_format", "bshd"),
            for_fused_rope=self.backend.rope_fusion,
            cp_size=attn_kwargs.get("cp_size", 1),
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        *,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **attn_kwargs: Any,
    ) -> torch.Tensor:
        """Map ids/positions/padding[B,S], embeds[B,S,H] and mask[B,S] or [B,1,S,S] to hidden[B,S,H]."""
        # Pipeline stages after the first receive the previous stage's hidden
        # states in the input_ids slot (a float tensor) with embed_tokens=None.
        if inputs_embeds is None and input_ids is not None and torch.is_floating_point(input_ids):
            inputs_embeds = input_ids
            input_ids = None
        h = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)

        if position_ids is None:
            position_ids = torch.arange(0, h.shape[1], device=h.device).unsqueeze(0).expand(h.shape[0], -1)

        msa = None
        if self.uses_msa:
            # Every stage builds it (memoized on the batch tensor): with 28 virtual stages over 60 layers,
            # virtual stage 0 holds only the dense layers 0-2 and still needs it to pack them.
            msa = MSAMicrobatch.build(
                h,
                packed_seq_ids=attn_kwargs.pop("_packed_seq_ids", None),
                attention_mask=attention_mask,
                padding_mask=padding_mask,
                attn_kwargs=attn_kwargs,
                forced_blocks=self._msa_forced_blocks,
            )
            # Plan block selection before the decoder blocks: built lazily inside an activation-checkpointed
            # block, its one-time ops would be saved by the checkpoint forward and never replayed by the
            # recompute, shifting every later saved op of that block.
            msa.prepare_selection()
            # Canonical ids still own padding for the MoE router. Every attention layer packs, so
            # document isolation travels as cu_seqlens and no attention mask may survive: a non-None
            # mask makes the TE backend silently drop cu_seqlens (attention/utils.py:135-143).
            attention_mask, padding_mask = None, msa.padding_mask
            attn_kwargs["cu_seqlens"], attn_kwargs["max_seqlen"] = msa.cu_seqlens, msa.max_seqlen

        freqs_cis = self.make_freqs_cis(position_ids, **attn_kwargs)

        for layer in self.layers.values():
            h = layer(
                x=h,
                freqs_cis=freqs_cis,
                attention_mask=attention_mask,
                padding_mask=padding_mask,
                # Dense layers pack too: they isolate documents with cu_seqlens, not a 4-D mask.
                msa=msa,
                # Forwarded so CP-aware sparse attention can derive per-document
                # boundaries (position_ids reset to 0 per packed document) for
                # block-diagonal masking; ignored/popped by the eager path.
                position_ids=position_ids,
                **attn_kwargs,
            )

        # norm is None on non-final pipeline stages.
        return self.norm(h) if self.norm is not None else h

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device | None = None) -> None:
        buffer_device = buffer_device or torch.device(
            f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
        )
        # embed_tokens / norm / layers can be None under meta-device + PP/sharded
        # init (the framework calls init_weights tolerating absent modules), so
        # guard each (matching minimax_m2 / step3p7).
        with buffer_device:
            if self.embed_tokens is not None:
                nn.init.normal_(self.embed_tokens.weight)
            if self.norm is not None:
                self.norm.reset_parameters()
            self.rotary_emb.device = buffer_device
        for layer in self.layers.values():
            if layer is not None:
                layer.init_weights(buffer_device=buffer_device)
        if self.mtp is not None:
            self.mtp.init_weights(buffer_device)

    def mtp_logits(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        lm_head: nn.Module,
        *,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        **attn_kwargs: Any,
    ) -> list[torch.Tensor]:
        """Per-depth MTP logits from the final hidden states (shares ``lm_head``)."""
        if position_ids is None:
            position_ids = (
                torch.arange(0, hidden_states.shape[1], device=hidden_states.device)
                .unsqueeze(0)
                .expand(hidden_states.shape[0], -1)
            )
        freqs_cis = self.make_freqs_cis(position_ids, **attn_kwargs)
        return self.mtp(
            hidden_states,
            input_ids=input_ids,
            embed_fn=self.embed_tokens,
            lm_head=lm_head,
            freqs_cis=freqs_cis,
            attention_mask=attention_mask,
            padding_mask=padding_mask,
            **attn_kwargs,
        )


class MiniMaxM3SparseForCausalLM(HFCheckpointingMixin, nn.Module, MoEFSDPSyncMixin):
    """Standalone M3 text backbone for causal LM (Stage 1 parity target)."""

    tie_word_embeddings_support: TieSupport = TieSupport.UNTIED_ONLY

    _keep_in_fp32_modules_strict = ["mlp.gate.weight", "mlp.gate.e_score_correction_bias"]
    _pp_keep_self_forward: bool = True

    @classmethod
    def from_config(
        cls, config: Any, moe_config: MoEConfig | None = None, backend: BackendConfig | None = None, **kwargs
    ):
        return cls(config, moe_config, backend, **kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, *model_args, **kwargs):
        config = MiniMaxM3VLTextConfig.from_pretrained(pretrained_model_name_or_path)
        return cls.from_config(config, *model_args, **kwargs)

    def __init__(
        self,
        config: MiniMaxM3VLTextConfig,
        moe_config: MoEConfig | None = None,
        backend: BackendConfig | None = None,
        *,
        moe_overrides: MoEOverrides | None = None,
        logits_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        reject_unsupported_tie_word_embeddings(type(self), config)
        self.backend = copy(backend) if backend is not None else BackendConfig()
        self.model = MiniMaxM3TextModel(
            config, backend=self.backend, moe_config=moe_config, moe_overrides=moe_overrides
        )
        self.lm_head = LMHead(config.hidden_size, config.vocab_size, dtype=torch.bfloat16, logits_dtype=logits_dtype)
        if self.backend.enable_hf_state_dict_adapter:
            self.state_dict_adapter = MiniMaxM3StateDictAdapter(
                self.config,
                self.model.moe_config,
                self.backend,
                dtype=get_dtype(getattr(config, "torch_dtype", "bfloat16"), torch.bfloat16),
            )

    @property
    def consumes_packed_seq_ids(self) -> bool:
        """Whether the packed loader should hand this model ``_packed_seq_ids`` (the compact document map)
        for every pack, single-document ones included, instead of a ``[batch, 1, sequence, sequence]`` mask."""
        return self.model.uses_msa

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        **attn_kwargs: Any,
    ) -> torch.Tensor | MiniMaxM3CausalLMOutput:
        """Map ids/positions/padding[B,S] and mask[B,S] or [B,1,S,S] to logits[B,S,V] or MTP logits; MSA uses BSHD."""
        if attn_kwargs.get("qkv_format") == "thd":
            input_ids, position_ids, padding_mask, attn_kwargs = squeeze_input_for_thd(
                input_ids, position_ids, padding_mask, attn_kwargs
            )
            attention_mask = None

        hidden = self.model(
            input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            padding_mask=padding_mask,
            **attn_kwargs,
        )
        logits = self.lm_head(hidden) if self.lm_head else hidden
        if attn_kwargs.get("qkv_format") == "thd":
            return logits.unsqueeze(0)
        if self.model.mtp is not None and self.training and input_ids is not None:
            mtp_logits = self.model.mtp_logits(
                hidden,
                input_ids,
                self.lm_head,
                position_ids=position_ids,
                attention_mask=attention_mask,
                padding_mask=padding_mask,
                **attn_kwargs,
            )
            return MiniMaxM3CausalLMOutput(logits=logits, mtp_per_depth_logits=mtp_logits)
        return logits

    @torch.no_grad()
    def initialize_weights(
        self, buffer_device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        buffer_device = buffer_device or torch.device(
            f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
        )
        with buffer_device:
            self.model.init_weights(buffer_device=buffer_device)
            final_out_std = self.config.hidden_size**-0.5
            if self.lm_head is not None:
                nn.init.trunc_normal_(
                    self.lm_head.weight, mean=0.0, std=final_out_std, a=-3 * final_out_std, b=3 * final_out_std
                )
        # Preserve the declared FP32 gates. After FSDP wrapping, restoring
        # DTensor .data after a cast cannot restore its local shard.
        cast_model_to_dtype(self, dtype, skip_modules=("gate",))
        with buffer_device:
            self.model.rotary_emb.device = buffer_device


class MiniMaxM3SparseForConditionalGeneration(HFCheckpointingMixin, nn.Module, MoEFSDPSyncMixin):
    """MiniMax M3 VL: CLIP-style vision tower + projector/merger + M3 text backbone.

    Vision features (``vision_tower(pixel_values, grid_thw)``) are spliced into
    the text embeddings at ``image_token_index`` / ``video_token_index``
    positions, then run through the (sparse/dense MoE) language model + lm_head.
    """

    tie_word_embeddings_support: TieSupport = TieSupport.UNTIED_ONLY

    # Pipeline-parallel routing: keep this VLM's own forward (which splices vision
    # features) instead of letting patch_hf_model_for_pp swap in the generic
    # CausalLM forward (which would drop pixel_values). MTP per-depth outputs are
    # logits (shared lm_head); rotary buffers stay fp32. "rotary_emb" covers the text
    # rope; "inv_freq" additionally pins the vision tower's rotary buffer
    # (vision_encoder.py) fp32 — the bf16 cast would otherwise round it and degrade
    # vision RoPE (see llama/rope_utils.py).
    _keep_in_fp32_modules = ["rotary_emb", "inv_freq"]
    _keep_in_fp32_modules_strict = ["mlp.gate.weight", "mlp.gate.e_score_correction_bias"]
    _pp_keep_self_forward: bool = True
    mtp_outputs_are_logits = True
    # Opt into context parallelism on the SDPA attention backend (M3's block-sparse DSA
    # bias is an explicit additive mask that only SDPA accepts, not TE). Dense layers use
    # the standard CP path (mask-strip hook + is_causal); sparse layers require the
    # CP-aware indexer attention for a correct global-sequence bias.
    _supports_cp_sdpa = True
    # MiniMaxM3CPSparseAttention derives per-document ids from the packed position ids
    # and builds its own block mask, so packing needs no packing-aware attention backend.
    _owns_packed_attention = True
    # The same attention shards the packed sequence in forward and carries the document
    # boundaries into every layer, so it owns the packed CP path end to end.
    _owns_cp_attention = True
    # CP submesh, installed by the MoE parallelizer's apply_cp when context
    # parallelism is active; None (default) means the forward embeds and shards
    # nothing for CP. See prepare_model_inputs_for_cp / forward.
    cp_mesh = None

    @dataclass(frozen=True)
    class ModelCapabilities:
        """Declared parallelism capabilities for this model class.

        Mirrors the MiniMax M2 backbone: PP + EP are validated; TP is unsupported
        by the custom MoE parallelizer. Context parallelism is supported via the
        CP-aware block-sparse DSA attention (dense layers use the standard CP
        path; sparse layers gather K/V and rebuild the global block-sparse mask
        using FlexAttention).
        """

        supports_tp: bool = False
        supports_cp: bool = True
        supports_pp: bool = True
        supports_ep: bool = True

    @classmethod
    def from_config(
        cls, config: Any, moe_config: MoEConfig | None = None, backend: BackendConfig | None = None, **kwargs
    ):
        return cls(config, moe_config, backend, **kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, *model_args, **kwargs):
        config = MiniMaxM3VLConfig.from_pretrained(pretrained_model_name_or_path)
        return cls.from_config(config, *model_args, **kwargs)

    def __init__(
        self,
        config: MiniMaxM3VLConfig,
        moe_config: MoEConfig | None = None,
        backend: BackendConfig | None = None,
        *,
        moe_overrides: MoEOverrides | None = None,
        logits_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        reject_unsupported_tie_word_embeddings(type(self), config)
        text_config = config.text_config
        self.backend = copy(backend) if backend is not None else BackendConfig()
        self.model = MiniMaxM3TextModel(
            text_config, backend=self.backend, moe_config=moe_config, moe_overrides=moe_overrides
        )
        self.lm_head = LMHead(
            text_config.hidden_size, text_config.vocab_size, dtype=torch.bfloat16, logits_dtype=logits_dtype
        )
        self.vision_tower = MiniMaxM3VisionModel(
            config.vision_config,
            text_config.hidden_size,
            config.projector_hidden_size,
            projector_hidden_act=config.projector_hidden_act,
            multimodal_projector_bias=config.multimodal_projector_bias,
            patch_merge_bias=getattr(config, "patch_merge_bias", config.multimodal_projector_bias),
        )
        self.image_token_index = config.image_token_index
        self.video_token_index = config.video_token_index
        self.vocab_size = text_config.vocab_size
        if self.backend.enable_hf_state_dict_adapter:
            self.state_dict_adapter = MiniMaxM3VLStateDictAdapter(
                config,
                self.model.moe_config,
                self.backend,
                dtype=get_dtype(getattr(text_config, "torch_dtype", "bfloat16"), torch.bfloat16),
            )

    @property
    def packed_mask_type(self) -> PackedMaskType:
        """Keep document IDs compact until each CP rank has its local queries."""
        if self.backend.attn == "sdpa" and self.cp_mesh is not None and self.cp_mesh.size() > 1:
            return "document_ids"
        return "block_causal"

    @property
    def consumes_packed_seq_ids(self) -> bool:
        """Whether the packed loader should hand this model ``_packed_seq_ids`` (the compact document map)
        for every pack, single-document ones included, instead of a ``[batch, 1, sequence, sequence]`` mask."""
        return self.model.uses_msa

    @property
    def language_model(self):
        return self.model

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def get_dspark_target_feature_modules(self, layer_ids: list[int]) -> tuple[nn.Module, ...]:
        """Return modules whose inputs are the DSpark target features of ``layer_ids``.

        The feature of layer ``i`` is the residual stream entering layer ``i + 1``.
        For the last layer that is the stream entering the final norm, so the
        draft sees the same unnormalized last-layer state as at serving time
        instead of the normalized hidden state that feeds ``lm_head``. Each
        decoder block's input norm and the final norm take that stream as their
        first positional argument.

        Args:
            layer_ids: Strictly increasing decoder-layer indices in
                ``[-1, num_hidden_layers)``; ``-1`` selects the stream entering
                layer 0.

        Returns:
            Modules ordered like ``layer_ids``. Each receives a tensor of shape
            [batch, sequence, hidden] as its first forward argument.

        Raises:
            ValueError: If the indices are duplicated, unsorted, or outside the
                decoder depth, or this rank does not hold the final norm.
        """
        num_layers = len(self.model.layers)
        if layer_ids != sorted(set(layer_ids)):
            raise ValueError(f"DSpark target layer IDs must be strictly increasing, got {layer_ids}")
        if any(type(layer_id) is not int or not -1 <= layer_id < num_layers for layer_id in layer_ids):
            raise ValueError(f"DSpark target layer IDs must be integers in [-1, {num_layers}), got {layer_ids}")
        if self.model.norm is None:
            raise ValueError("DSpark target features need the final norm, which this pipeline stage does not hold")
        return tuple(
            self.model.norm if layer_id == num_layers - 1 else self.model.layers[str(layer_id + 1)].input_layernorm
            for layer_id in layer_ids
        )

    def customize_pipeline_stage_modules(
        self,
        module_names_per_stage: list[list[str]],
        *,
        layers_prefix: str,
        text_model: nn.Module | None = None,
    ) -> list[list[str]]:
        """Rewrite auto-generated pipeline FQNs to M3's real module paths.

        M3's text stack lives directly under ``self.model`` and the vision tower
        is a top-level sibling (``vision_tower``). The framework, seeing the
        ``language_model`` property, derives a nested ``model.language_model.``
        prefix for the text modules and a ``model.`` prefix for the multimodal
        encoders. Map both back to M3's actual paths so per-stage module nulling
        keeps/drops the correct submodules.
        """
        if getattr(self.model, "mtp", None) is not None:
            raise NotImplementedError(
                "MiniMax M3 VL does not support MTP modules under pipeline parallelism yet; "
                "set text_config.num_mtp_modules=0 for pp_size>1 runs."
            )
        from nemo_automodel.components.distributed.pipelining.hf_utils import MULTIMODAL_SUFFIXES

        text_prefix = "model."  # M3's text stack lives directly under self.model
        fixed: list[list[str]] = []
        for stage in module_names_per_stage:
            names: list[str] = []
            for name in stage:
                if layers_prefix != text_prefix and name.startswith(layers_prefix):
                    names.append(text_prefix + name[len(layers_prefix) :])
                elif name.startswith(text_prefix) and name[len(text_prefix) :] in MULTIMODAL_SUFFIXES:
                    names.append(name[len(text_prefix) :])
                else:
                    names.append(name)
            fixed.append(names)
        return fixed

    def _is_pipeline_parallel_stage(self) -> bool:
        """True when this is a partial pipeline stage (some text modules nulled)."""
        if self.lm_head is None:
            return True
        if getattr(self.model, "embed_tokens", None) is None:
            return True
        try:
            return len(self.model.layers) != int(self.config.text_config.num_hidden_layers)
        except (TypeError, AttributeError):
            return False

    def get_pipeline_stage_metas(
        self,
        *,
        is_first: bool,
        microbatch_size: int,
        seq_len: int,
        dtype: torch.dtype,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Per-stage input/output meta tensors for the PP schedule's shape inference.

        First stage consumes the FULL token ids ``[mb, seq]``; later stages
        consume hidden states. The final stage (owning ``lm_head``) emits logits;
        earlier stages emit hidden states.

        Under context parallelism the first stage embeds the full sequence and
        shards it to this rank's round-robin chunk pair inside forward
        (see :func:`shard_sequence_for_cp_round_robin`), so every stage output and every
        later-stage input carries the LOCAL (padded-to-``2*cp`` then ``//cp``)
        sequence length while the first stage's input stays full-length. At
        ``cp_size == 1`` the lengths coincide and the layout is symmetric.
        """
        text_config = self.config.text_config
        hidden_size = text_config.hidden_size
        vocab_size = text_config.vocab_size

        cp_size = self.cp_mesh.size() if self.cp_mesh is not None else 1
        local_seq_len = seq_len
        if cp_size > 1:
            padded_seq_len = seq_len + (-seq_len) % (2 * cp_size)
            local_seq_len = padded_seq_len // cp_size

        def meta(*shape: int) -> torch.Tensor:
            return torch.empty(*shape, device="meta", dtype=dtype)

        # Inter-stage tensors (hidden states) carry the model/activation dtype the
        # framework passes in. token ids are always long.
        if is_first:
            inputs_meta = (torch.empty(microbatch_size, seq_len, device="meta", dtype=torch.long),)
        else:
            inputs_meta = (meta(microbatch_size, local_seq_len, hidden_size),)

        if self.lm_head is not None:
            # Logits follow lm_head's own param dtype, which may diverge from the
            # model dtype if lm_head is ever kept in fp32 (_keep_in_fp32_modules);
            # deriving it here keeps the schedule's output buffer correctly sized.
            head_dtype = self.lm_head.logits_dtype or self.lm_head.weight.dtype
            outputs_meta = (torch.empty(microbatch_size, local_seq_len, vocab_size, device="meta", dtype=head_dtype),)
        else:
            outputs_meta = (meta(microbatch_size, local_seq_len, hidden_size),)
        return inputs_meta, outputs_meta

    @staticmethod
    def _to_grid_list(grid_thw) -> list[list[int]]:
        if isinstance(grid_thw, torch.Tensor):
            return grid_thw.detach().cpu().to(torch.int64).tolist()
        return [list(map(int, g)) for g in grid_thw]

    def _splice_multimodal(
        self,
        inputs_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        grid_thw,
        token_index: int,
    ) -> torch.Tensor:
        # The vision tower's bidirectional patch attention is not CP-sharded; when
        # this embed+splice runs in-forward under an active CP ring context it must
        # suspend the ring dispatcher, or torch's load-balanced ring SDPA rejects
        # the non-causal attention. No-op when CP is inactive.
        from nemo_automodel.components.models.minimax_m3_vl.cp_sparse_attn import local_sdpa_context

        with local_sdpa_context(self.cp_mesh):
            features = self.vision_tower(pixel_values, self._to_grid_list(grid_thw))
        mask = input_ids == token_index
        expected = int(mask.sum().item())
        if features.shape[0] != expected:
            raise ValueError(
                f"MiniMax M3 VL: got {features.shape[0]} vision tokens for {expected} placeholder positions "
                f"(token_index={token_index})."
            )
        inputs_embeds[mask] = features.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        return inputs_embeds

    def _embed_and_splice(
        self,
        input_ids: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw=None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw=None,
    ) -> torch.Tensor:
        """Embed token ids and splice vision/video features into the embeddings.

        Shared by ``forward`` and ``prepare_model_inputs_for_cp`` so the splice logic
        lives in one place.
        """
        inputs_embeds = self.model.embed_tokens(input_ids)
        if pixel_values is not None or pixel_values_videos is not None:
            inputs_embeds = inputs_embeds.clone()
        if pixel_values is not None:
            inputs_embeds = self._splice_multimodal(
                inputs_embeds, input_ids, pixel_values, image_grid_thw, self.image_token_index
            )
        if pixel_values_videos is not None:
            inputs_embeds = self._splice_multimodal(
                inputs_embeds, input_ids, pixel_values_videos, video_grid_thw, self.video_token_index
            )
        return inputs_embeds

    def prepare_model_inputs_for_cp(
        self,
        batch: dict[str, Any],
        *,
        num_chunks: int = 1,
    ) -> dict[str, Any]:
        """Return a sharder-only CP backend; embed + splice + shard happen in forward.

        The returned :class:`ContextParallelSharder` round-robin-shards only the
        no-grad aux streams (labels/position_ids/loss_mask/padding_mask) via
        :func:`shard_batch_aux_only`, leaving ``input_ids`` and the multimodal inputs
        full-length; the forward then embeds + splices and calls
        :func:`shard_sequence_for_cp_round_robin` per microbatch, so embeddings and vision stay
        trainable under CP. Nothing is consumed here.
        Defining this method is the opt-in signal the recipe checks
        (``hasattr(model, "prepare_model_inputs_for_cp")``).

        Args:
            batch: The full-sequence batch; left intact (nothing consumed).
            num_chunks: Accepted for hook-signature parity; unused (round-robin CP).
        """
        del batch, num_chunks
        return {
            "cp_sharder": ContextParallelSharder(
                shard_batch=shard_batch_aux_only,
                local_token_global_indices=round_robin_local_indices,
            )
        }

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw=None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw=None,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        logits_to_keep: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | MiniMaxM3CausalLMOutput | dict[str, torch.Tensor]:
        """Run one MiniMax-M3 VL microbatch, consuming staged PP media when present.

        Args:
            input_ids: Token IDs of shape [batch, sequence] on the first stage,
                with one placeholder per merged vision token, or float hidden
                states of shape [batch, sequence, hidden] from the previous
                pipeline stage. Under CP they stay full-length until the
                embeddings are sharded here.
            pixel_values: Optional image patch rows of shape
                [patches, patch_features], where patch_features is
                channels * temporal_patch_size * patch_size**2 and each image's
                time * height * width patches are concatenated in image order.
                When both media inputs are None, the next staged PP media chunk
                is used.
            image_grid_thw: Optional tensor of shape [images, 3], or a list of
                [time, height, width] triples, storing each image's patch grid.
            pixel_values_videos: Optional video patch rows of shape
                [patches, patch_features], laid out like pixel_values.
            video_grid_thw: Optional tensor of shape [videos, 3], or a list of
                [time, height, width] triples, storing each video's patch grid.
            position_ids: Optional tensor of shape [batch, sequence]; under CP,
                sequence is the local shard.
            attention_mask: Optional mask of shape [batch, sequence] or
                [batch, 1, sequence, sequence].
            inputs_embeds: Optional tensor of shape [batch, sequence, hidden].
            logits_to_keep: When set outside pipeline parallelism, skip the LM
                head and return hidden states for the fused loss.
            **kwargs: Attention metadata forwarded to the text model.

        Returns:
            Logits of shape [batch, sequence, vocab], or hidden states of shape
            [batch, sequence, hidden] on a pipeline stage without the LM head;
            under CP, sequence is the local shard. When logits_to_keep is set outside pipeline parallelism,
            a dict whose "hidden_states" has shape [batch, sequence, hidden].
            During MTP training, a MiniMaxM3CausalLMOutput that also carries the
            per-depth MTP logits.
        """
        is_pp_stage = self._is_pipeline_parallel_stage()

        # Authoritative MTP-under-PP guard: keyed on the config (which survives the
        # splitter nulling the mtp module) and is_pp_stage, so it fires for both the
        # auto-generated split (also caught earlier in customize_pipeline_stage_modules)
        # and a manually supplied module_fqns_per_model_part that bypasses that hook.
        if is_pp_stage and int(getattr(self.config.text_config, "num_mtp_modules", 0) or 0) > 0:
            raise NotImplementedError(
                "MiniMax M3 VL does not support MTP modules under pipeline parallelism yet; "
                "set text_config.num_mtp_modules=0 for pp_size>1 runs."
            )

        if (
            pixel_values is None
            and pixel_values_videos is None
            and input_ids is not None
            and not torch.is_floating_point(input_ids)
        ):
            media = next_vlm_media_chunk(self)
            if media is not None:
                pixel_values, image_grid_thw = media.pixel_values, media.image_grid
                pixel_values_videos, video_grid_thw = media.pixel_values_videos, media.video_grid

        cp_size = self.cp_mesh.size() if self.cp_mesh is not None else 1

        # Media under CP×PP rides the same per-microbatch side channel as cp1×PP:
        # stage_vlm_media_for_pp stashed grid-aware pixel chunks (pulled just above),
        # and the embed + vision splice below runs on this microbatch's FULL sequence
        # before shard_sequence_for_cp_round_robin shards it. So the CP shard composes with the
        # media staging without changing the stage metas (the first-stage input is
        # still input_ids [mb, S]; media never enters the stage tensor stream).

        # Pipeline stages after the first receive the previous stage's hidden
        # states in the input_ids slot (a float tensor); route them straight to
        # the text model (no embedding / vision splicing on non-first stages).
        if inputs_embeds is None and input_ids is not None and torch.is_floating_point(input_ids):
            inputs_embeds = input_ids
            input_ids = None

        if inputs_embeds is None:
            inputs_embeds = self._embed_and_splice(
                input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
            )
            # Per-microbatch CP: keep this rank's round-robin chunk pair of the
            # freshly embedded full sequence (aux streams + ring-SDPA context aligned
            # by shard_batch_aux_only). Differentiable: gradients reach embeddings/vision.
            if cp_size > 1:
                inputs_embeds, _, _ = shard_sequence_for_cp_round_robin(self.cp_mesh, inputs_embeds, seq_dim=1)

        packed_ids = kwargs.get("_packed_seq_ids")
        if cp_size > 1 and self.backend.attn == "sdpa" and packed_ids is not None:
            # Every PP stage receives the full document map and local hidden states.
            # Match the embedding sharder's trailing padding, including for ragged packs.
            packed_ids = packed_ids.to(inputs_embeds.device)
            local_ids, _, padded_length = shard_sequence_for_cp_round_robin(self.cp_mesh, packed_ids, seq_dim=1)
            if padded_length != packed_ids.size(1):
                packed_ids = torch.nn.functional.pad(packed_ids, (0, padded_length - packed_ids.size(1)))
            kwargs["cp_document_ids"] = packed_ids
            kwargs["packed_cp_mesh"] = self.cp_mesh
            local_padding = local_ids == 0
            padding = kwargs.get("padding_mask")
            kwargs["padding_mask"] = local_padding if padding is None else padding | local_padding

        hidden = self.model(
            None,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            **kwargs,
        )
        # Fused-loss path: hand back hidden states and skip lm_head, so the
        # [tokens, vocab_size] logits tensor is never materialised. Requesting this
        # alongside MTP raises rather than returning something mtp_logits cannot
        # consume, matching the MTP-under-PP guard above.
        if logits_to_keep is not None and not is_pp_stage:
            if self.model.mtp is not None and self.training and input_ids is not None:
                raise NotImplementedError(
                    "logits_to_keep (fused-loss path) is not supported together with MTP "
                    "modules, which need full logits; set text_config.num_mtp_modules=0."
                )
            return {"hidden_states": hidden}

        # lm_head is None on non-final pipeline stages -> forward hidden states.
        logits = self.lm_head(hidden) if self.lm_head is not None else hidden

        # Pipeline stages return a plain tensor; the schedule wires each stage's
        # output to the next stage's input and only the final stage owns lm_head.
        if is_pp_stage:
            return logits

        if self.model.mtp is not None and self.training and input_ids is not None:
            mtp_logits = self.model.mtp_logits(
                hidden, input_ids, self.lm_head, position_ids=position_ids, attention_mask=attention_mask, **kwargs
            )
            return MiniMaxM3CausalLMOutput(logits=logits, mtp_per_depth_logits=mtp_logits)
        return logits

    @torch.no_grad()
    def initialize_weights(
        self, buffer_device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        buffer_device = buffer_device or torch.device(
            f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
        )
        with buffer_device:
            self.model.init_weights(buffer_device=buffer_device)
            if self.lm_head is not None:
                final_out_std = self.config.text_config.hidden_size**-0.5
                nn.init.trunc_normal_(
                    self.lm_head.weight, mean=0.0, std=final_out_std, a=-3 * final_out_std, b=3 * final_out_std
                )
        # Preserve the declared FP32 gates. After FSDP wrapping, restoring
        # DTensor .data after a cast cannot restore its local shard.
        cast_model_to_dtype(self, dtype, skip_modules=("gate",))
        with buffer_device:
            self.model.rotary_emb.device = buffer_device


ModelClass = MiniMaxM3SparseForConditionalGeneration
