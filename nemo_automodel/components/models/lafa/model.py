# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
#
# Provenance: the model and its training forward are adapted from large-flow-lms
# (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0:
#   src/lafa/flow_model.py (FlowModelWrapper: _setup_dit_adaln lines 168-195, with the shared adaLN of
#     _precompute_shared_adaln lines 295-304, the residual _setup_self_cond lines
#     197-207, _interpolate lines 251-253, _prepare_flow_input lines 601-667, _answer_corruption_mask lines 676-678,
#     _apply_training_self_condition and _apply_self_cond lines 868-917, _forward_backbone lines 919-955, and the
#     training forward's packed pass lines 1258-1289)
#   src/lafa/modeling_lafa.py (LafaForCausalLM class attributes, lines 30-35)
#   src/lafa/base_wrapper.py (the backbone wrapper; its no-op _init_weights, lines 42-43, is replaced by Lafa's own
#     initialisation)

"""Lafa: a Qwen2 or Qwen3 causal LM trained by block-wise flow matching in embedding space.

``forward`` is the training forward; ``decode`` is the cached inference pass that
:func:`~nemo_automodel.components.models.lafa.generate.generate_lafa` drives.

A training forward packs the clean sequence and a noised copy of it, ``[clean L | noisy L]``, into one backbone pass.
Every decoder layer is modulated by the flow time of each position through adaLN, one per layer or one shared by all
layers; the clean half is at time 1. The forward returns the packed logits, the clean token embeddings and, on request,
the expected embeddings; :class:`~nemo_automodel.components.models.lafa.loss.LafaLoss` computes the losses from them.

Parameter names follow the original checkpoints (``backbone.model.*``, ``backbone.lm_head``, ``time_embed``,
``adaln_layers.<i>``, ``sc_lin_a``, ``sc_lin_b``, ``_embed_init_norm``), so they load without a state-dict adapter. A
shared adaLN is ``adaln_layers.0`` alone, as in the original.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen3Config
from transformers.cache_utils import Cache
from transformers.modeling_utils import PreTrainedModel

from nemo_automodel.components.models.common import (
    BackendConfig,
    HFCheckpointingMixin,
    LMHead,
    initialize_rms_norm_module,
)
from nemo_automodel.components.models.common.tie_word_embeddings import (
    TieSupport,
    reject_unsupported_tie_word_embeddings,
)
from nemo_automodel.components.models.common.utils import cast_model_to_dtype
from nemo_automodel.components.models.lafa.attention_mask import create_lafa_packed_attention_mask
from nemo_automodel.components.models.lafa.config import LafaConfig, LafaFlowSettings
from nemo_automodel.components.models.lafa.layers import (
    LafaAdaLN,
    LafaDecoderLayer,
    LafaEmbedding,
    LafaModulation,
    LafaQwen3DecoderLayer,
    LafaRotaryEmbedding,
    LafaTimestepEmbedder,
)
from nemo_automodel.components.utils.model_utils import _full_tensor

__all__ = ["LafaForCausalLM", "LafaOutput"]

# The values of ``LafaConfig.rotary_rounding_dtype``.
_ROUNDING_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


class LafaModel(nn.Module):
    """The decoder stack: token embedding, time-modulated decoder layers, final norm and RoPE.

    The decoder layer follows the backbone's ``model_type``: ``LafaDecoderLayer`` for qwen2 (a ``Qwen2Config``),
    ``LafaQwen3DecoderLayer`` for qwen3 (a ``Qwen3Config``). The parameter names are the backbone's, so its checkpoint's
    ``model.*`` weights load unchanged. The stack does not compute the modulation; its caller passes one per layer.
    """

    def __init__(
        self,
        config: Qwen2Config | Qwen3Config,
        backend: BackendConfig,
        rotary_buffer_dtype: Literal["model", "float32"],
    ) -> None:
        """Build the stack.

        Args:
            config: The backbone configuration.
            backend: Selects the attention, RMSNorm and RoPE kernels.
            rotary_buffer_dtype: ``LafaConfig.rotary_buffer_dtype``, the rounding of the RoPE frequencies.
        """
        super().__init__()
        self.embed_tokens = LafaEmbedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        layers: list[LafaDecoderLayer | LafaQwen3DecoderLayer]
        if config.model_type == "qwen3":
            layers = [LafaQwen3DecoderLayer(config, index, backend) for index in range(config.num_hidden_layers)]
        else:
            layers = [LafaDecoderLayer(config, index, backend) for index in range(config.num_hidden_layers)]
        self.layers = nn.ModuleList(layers)
        self.norm = initialize_rms_norm_module(
            backend.rms_norm, config.hidden_size, eps=config.rms_norm_eps, device=None
        )
        self.rotary_emb = LafaRotaryEmbedding(config, rotary_buffer_dtype, backend.rope_fusion)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        *,
        modulations: Sequence[LafaModulation],
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: Cache | None = None,
    ) -> torch.Tensor:
        """Run the decoder layers on embeddings.

        Args:
            inputs_embeds: Input embeddings, Tensor of shape [batch, sequence, hidden].
            modulations: One modulation per decoder layer, each broadcastable to [batch, sequence, hidden]. A model
                with one
                adaLN shared by every layer passes the same modulation for each.
            attention_mask: Additive attention mask, Tensor of shape [1, 1, sequence, sequence].
            position_ids: Position ids, Long Tensor of shape [batch, sequence].
            past_key_values: KV cache of the tokens before these, which every layer appends to; None for none. The
                mask then has [batch, 1, sequence, cached + sequence].

        Returns:
            The final-normed hidden states, Tensor of shape [batch, sequence, hidden].

        Raises:
            ValueError: If the number of modulations differs from the number of layers.
        """
        if len(modulations) != len(self.layers):
            raise ValueError(
                f"Lafa needs one modulation per decoder layer ({len(self.layers)}), got {len(modulations)}."
            )
        hidden_states = inputs_embeds
        self.rotary_emb.set_weight_dtype(self.embed_tokens.weight.dtype)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer, modulation in zip(self.layers, modulations):
            hidden_states = layer(
                hidden_states,
                modulation=modulation,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=past_key_values is not None,
            )
        return self.norm(hidden_states)


class LafaBackbone(nn.Module):
    """The wrapped causal LM: the decoder stack and its untied LM head, as the original's ``backbone``."""

    def __init__(
        self,
        config: Qwen2Config | Qwen3Config,
        backend: BackendConfig,
        rotary_buffer_dtype: Literal["model", "float32"],
        *,
        logits_dtype: torch.dtype | None,
    ) -> None:
        """Build the stack and the head.

        Args:
            config: The backbone configuration.
            backend: Selects the decoder stack's kernels.
            rotary_buffer_dtype: ``LafaConfig.rotary_buffer_dtype``, the rounding of the RoPE frequencies.
            logits_dtype: Dtype of the logits; None keeps the head weight's dtype.
        """
        super().__init__()
        self.model = LafaModel(config, backend, rotary_buffer_dtype)
        self.lm_head = LMHead(config.hidden_size, config.vocab_size, logits_dtype=logits_dtype)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        *,
        modulations: Sequence[LafaModulation],
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: Cache | None = None,
    ) -> torch.Tensor:
        """Compute logits from embeddings; the arguments are those of ``LafaModel.forward``.

        Returns:
            Logits, Tensor of shape [batch, sequence, vocab].
        """
        hidden_states = self.model(
            inputs_embeds,
            modulations=modulations,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
        )
        return self.lm_head(hidden_states)


class LafaOutput(NamedTuple):
    """Output of a Lafa training forward: what the Lafa losses need.

    A tuple, not a dataclass: before torch 2.13, FSDP2 does not look inside a dataclass for a module's output tensors.

    Attributes:
        logits: Tensor of shape [batch, 2 * sequence, vocab]: the packed sequence's logits, clean half first.
        clean_embeddings: Tensor of shape [batch, sequence, hidden]: the clean tokens' embeddings, in the graph.
        expected_embeddings: Tensor of shape [batch, sequence, hidden]: the softmax of the noisy half's logits times
            the embedding table, in the graph; ``None`` unless the forward was asked for it.
    """

    logits: torch.Tensor
    clean_embeddings: torch.Tensor
    expected_embeddings: torch.Tensor | None


class LafaForCausalLM(HFCheckpointingMixin, PreTrainedModel):
    """Lafa on a Qwen2 or Qwen3 backbone, with one adaLN per decoder layer or one shared by all of them.

    The released checkpoints cover the combinations: lafa-0.5B (Qwen2, per layer), lafa-7B (Qwen2, shared) and
    lafa-8B (Qwen3, shared). ``forward`` is the training forward and ``decode`` the inference pass. Two-time distilled
    students are not ported yet.
    """

    config_class = LafaConfig
    base_model_prefix = "backbone"
    _no_split_modules = ["LafaDecoderLayer", "LafaQwen3DecoderLayer", "LafaAdaLN"]
    _keep_in_fp32_modules = ["rotary_emb"]
    # The packed [clean | noisy] mask is a dense additive mask, which FlashAttention cannot take.
    _supports_sdpa = True
    _supports_flash_attn = False
    _supports_flex_attn = False
    tie_word_embeddings_support: TieSupport = TieSupport.UNTIED_ONLY
    # FSDP wraps the decoder layers. Structural discovery would pick adaln_layers: it is as long and less nested.
    parallel_layer_groups = {"language": ("backbone.model.layers",)}
    # Registered in ``__init__``; declared here so the buffer is read by attribute, not by string name.
    _embed_init_norm: torch.Tensor

    @dataclass(frozen=True)
    class ModelCapabilities:
        """Declared parallelism capabilities: FSDP only for now."""

        supports_tp: bool = False
        supports_cp: bool = False
        supports_pp: bool = False
        supports_ep: bool = False

    def __init__(
        self,
        config: LafaConfig,
        backend: BackendConfig | None = None,
        *,
        logits_dtype: torch.dtype | None = None,
    ) -> None:
        """Build the backbone, the time embedder, the adaLNs and the self-conditioning layers.

        With ``flow_config.adaln_share_layers`` there is one adaLN, ``adaln_layers.0``; otherwise one per decoder
        layer.

        Args:
            config: The Lafa configuration.
            backend: Selects the kernels; defaults to ``BackendConfig()``.
            logits_dtype: Dtype of the logits; None keeps the head weight's dtype.

        Raises:
            NotImplementedError: If ``config`` ties the word embeddings or asks for two-time conditioning, which is
                not ported yet.
        """
        reject_unsupported_tie_word_embeddings(type(self), config)
        flow = config.flow_settings
        # ``LafaConfig.validate_architecture`` has already restricted the backbone to a Qwen2 or Qwen3 configuration.
        # A copy: the attention implementation set below must not reach the caller's configuration object.
        backbone_config = deepcopy(config.backbone_config)
        if flow.two_time:
            raise NotImplementedError("Lafa two-time conditioning (`two_time`, distilled students) is not ported yet.")
        super().__init__(config)
        # Transformers sets the attention implementation on declared sub-configs only.
        backbone_config._attn_implementation = config._attn_implementation
        self.backend = backend or BackendConfig()
        self.flow: LafaFlowSettings = flow
        hidden_size = backbone_config.hidden_size

        self.backbone = LafaBackbone(
            backbone_config, self.backend, config.rotary_buffer_dtype, logits_dtype=logits_dtype
        )
        if config.rotary_rounding_dtype is not None:
            self.backbone.model.rotary_emb.set_declared_dtype(_ROUNDING_DTYPES[config.rotary_rounding_dtype])
        self.time_embed = LafaTimestepEmbedder(hidden_size, self.backend)
        self.adaln_layers = nn.ModuleList(
            [
                LafaAdaLN(
                    hidden_size,
                    self.backend,
                    no_shift=flow.adaln_no_shift,
                    init_scale=flow.adaln_init_scale,
                    gate_init=flow.adaln_gate_init,
                )
                for _ in range(1 if flow.adaln_share_layers else backbone_config.num_hidden_layers)
            ]
        )
        # Residual self-conditioning; zero weights make it the identity.
        self.sc_lin_a = nn.Linear(hidden_size, hidden_size, bias=False) if flow.enable_self_cond else None
        self.sc_lin_b = nn.Linear(hidden_size, hidden_size, bias=False) if flow.enable_self_cond else None
        # Row norms of the embedding table. Every released Lafa checkpoint holds this buffer, so it is persistent;
        # zeros mean the norms are not captured yet.
        self.register_buffer("_embed_init_norm", torch.zeros(backbone_config.vocab_size, 1), persistent=True)
        # The original freezes these two weights when the flags are set (flow_model.py lines 139-148). The tied
        # embedding is rejected above, so the two weights are separate parameters.
        self.backbone.model.embed_tokens.weight.requires_grad_(not flow.freeze_embed)
        self.backbone.lm_head.weight.requires_grad_(not flow.freeze_lm_head)

        self.post_init()
        if config.dtype is not None:
            cast_model_to_dtype(self, config.dtype)

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Initialise one module as the original does; Transformers calls this for every module, children first.

        The backbone's linears and embedding take N(0, ``initializer_range``) of the backbone configuration; norms and
        RoPE take Transformers' default. The Lafa modules are initialised when the model itself comes, last:
        Transformers skips modules that hold no parameter of their own, such as the time embedder and the adaLNs, and
        initialises their linears as plain linears first. The model then resets the time embedder and the adaLNs to
        their own initialisation, the self-conditioning layers to zero and the embedding-norm buffer to zero.

        Args:
            module: The module to initialise.
        """
        std = self.config.backbone_config.initializer_range
        if module is self:
            self.time_embed.reset_parameters()
            for adaln in self.adaln_layers:
                adaln.reset_parameters()
            for linear in (self.sc_lin_a, self.sc_lin_b):
                if linear is not None:
                    nn.init.zeros_(linear.weight)
            nn.init.zeros_(self._embed_init_norm)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=std)
            if module.padding_idx is not None:
                nn.init.zeros_(module.weight[module.padding_idx])
        else:
            super()._init_weights(module)

    @property
    def embed_init_norm(self) -> torch.Tensor:
        """The captured row norms of the token embedding: Tensor of shape [vocab, 1], all zero until captured.

        A persistent buffer, so the checkpoint saves it. FSDP2 replicates it; it is not sharded like the embedding.
        """
        return self._embed_init_norm

    def get_input_embeddings(self) -> nn.Module:
        """Return the token embedding."""
        return self.backbone.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        """Replace the token embedding."""
        self.backbone.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        """Return the LM head."""
        return self.backbone.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        """Replace the LM head."""
        self.backbone.lm_head = new_embeddings

    def _layer_modulations(self, time_embedding: torch.Tensor) -> list[LafaModulation]:
        """Compute each decoder layer's modulation from the time embedding.

        A shared adaLN is computed once and its modulation passed to every layer. The original calls it in each layer
        instead, which gives the same tensors.

        Args:
            time_embedding: Time embedding, Tensor of shape [batch, sequence, hidden].

        Returns:
            One modulation per decoder layer.
        """
        if self.flow.adaln_share_layers:
            return [self.adaln_layers[0](time_embedding)] * self.config.backbone_config.num_hidden_layers
        return [adaln(time_embedding) for adaln in self.adaln_layers]

    def _self_conditioning_layers(self) -> tuple[nn.Linear, nn.Linear]:
        """Return ``(sc_lin_a, sc_lin_b)``.

        Raises:
            ValueError: If the model was built without self-conditioning.
        """
        if self.sc_lin_a is None or self.sc_lin_b is None:
            raise ValueError("Lafa self-conditioning needs `flow_config.enable_self_cond`, which this model has off.")
        return self.sc_lin_a, self.sc_lin_b

    def decode(
        self,
        inputs_embeds: torch.Tensor,
        t: torch.Tensor,
        *,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: Cache,
    ) -> torch.Tensor:
        """Run one inference pass over new positions, after the cached ones.

        The cache grows by these positions; a caller that only wants a prediction crops it afterwards. For a single
        process: under FSDP2 use ``forward``.

        Args:
            inputs_embeds: Embeddings of the new positions, Tensor of shape [batch, sequence, hidden].
            t: Flow time of each of them, Tensor of shape [batch, sequence], in [0, 1]; 1 is clean.
            attention_mask: Additive mask, Tensor of shape [batch, 1, sequence, cached + sequence]. The attention
                layers add no causal mask of their own.
            position_ids: Position ids, Long Tensor of shape [batch, sequence].
            past_key_values: The KV cache.

        Returns:
            Logits, Tensor of shape [batch, sequence, vocab].
        """
        modulations = self._layer_modulations(self.time_embed(t.to(inputs_embeds.dtype)))
        return self.backbone(
            inputs_embeds,
            modulations=modulations,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
        )

    def self_condition(self, noisy: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        """Add the previous prediction to noisy embeddings, as the training forward's self-conditioning does.

        Args:
            noisy: Noisy embeddings, Tensor of shape [batch, sequence, hidden].
            previous: The previous expected embeddings, of the same shape.

        Returns:
            Tensor of the same shape.

        Raises:
            ValueError: If the model was built without self-conditioning.
        """
        sc_lin_a, sc_lin_b = self._self_conditioning_layers()
        return noisy + sc_lin_a(noisy) + sc_lin_b(previous)

    def forward(
        self,
        input_ids: torch.Tensor,
        answer_mask: torch.Tensor,
        *,
        t: torch.Tensor,
        noise: torch.Tensor,
        self_condition: bool = False,
        expected_embeddings: bool = False,
    ) -> LafaOutput:
        """Run one training forward on the packed ``[clean | noisy]`` sequence.

        Answer positions of the noisy half are corrupted to ``(1 - t) * noise + t * clean``; prompt and padding
        positions stay clean at time 1, as does the whole clean half. The caller draws ``t`` and ``noise``.

        Args:
            input_ids: Token ids, Long Tensor of shape [batch, sequence]; ``sequence`` is a positive multiple of
                ``flow_config.bd_size``.
            answer_mask: Bool Tensor of shape [batch, sequence], True at answer positions.
            t: Flow time of each position, Tensor of shape [batch, sequence], in [0, 1]; only answer positions are
                read.
            noise: The noise ``e_0``, already scaled, Tensor of shape [batch, sequence, hidden]; cast to the
                embedding dtype.
            self_condition: Run the self-conditioning pass: a no-grad forward whose noisy-half predictions are fed
                back through ``sc_lin_a`` and ``sc_lin_b`` before the main forward. The caller decides per step. Under FSDP2
                the pass gathers the sharded embedding, a collective, so every rank must pass the same value.
            expected_embeddings: Also return the noisy half's expected embeddings, for the denoising error. Under
                FSDP2 this is a second forward of the embedding, so every rank must pass the same value.

        Returns:
            The packed logits and the embeddings; see :class:`LafaOutput`.

        Raises:
            ValueError: If the shapes disagree, ``answer_mask`` is not bool, ``sequence`` is not a positive multiple
                of ``bd_size``, or ``self_condition`` is set on a model without self-conditioning.
        """
        flow = self.flow
        if answer_mask.shape != input_ids.shape or answer_mask.dtype != torch.bool:
            raise ValueError(
                f"Lafa answer_mask must be a bool Tensor of the input_ids shape {tuple(input_ids.shape)}, got "
                f"{answer_mask.dtype} {tuple(answer_mask.shape)}."
            )
        batch_size, length = input_ids.shape
        if length < flow.bd_size or length % flow.bd_size != 0:
            raise ValueError(
                f"Lafa training sequences must be a positive multiple of bd_size ({flow.bd_size}) long, got {length}."
            )
        if t.shape != input_ids.shape:
            raise ValueError(f"Lafa t must have shape {tuple(input_ids.shape)}, got {tuple(t.shape)}.")
        self_conditioning_layers = self._self_conditioning_layers() if self_condition else None
        device = input_ids.device

        embed_tokens = self.backbone.model.embed_tokens
        clean = embed_tokens(input_ids)
        if noise.shape != clean.shape:
            raise ValueError(f"Lafa noise must have shape {tuple(clean.shape)}, got {tuple(noise.shape)}.")
        noise = noise.to(clean.dtype)

        # Corrupt the answer positions; prompt and padding positions stay clean at time 1.
        time = t.unsqueeze(-1).to(clean.dtype)
        noisy = torch.where(answer_mask.unsqueeze(-1), (1 - time) * noise + time * clean, clean)
        t = torch.where(answer_mask, t, torch.ones_like(t))
        time_embedding = self.time_embed(torch.cat([torch.ones_like(t), t], dim=1))
        modulations = self._layer_modulations(time_embedding)

        # The noisy half reuses the clean half's positions.
        positions = torch.arange(length, device=device)
        position_ids = torch.cat([positions, positions]).unsqueeze(0).expand(batch_size, -1)
        attention_mask = create_lafa_packed_attention_mask(length, flow.bd_size, device=device, dtype=clean.dtype)

        if self_conditioning_layers is not None:
            sc_lin_a, sc_lin_b = self_conditioning_layers
            with torch.no_grad():
                bootstrap_logits = self.backbone(
                    torch.cat([clean, noisy], dim=1),
                    modulations=modulations,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                )
                probs = F.softmax(bootstrap_logits[:, length:].float(), dim=-1).to(clean.dtype)
                # Under FSDP2 the embedding is a sharded DTensor outside its own forward: gather it once for this pass, in
                # the dtype of `probs`, which is the compute dtype.
                previous = probs @ _full_tensor(embed_tokens.weight).to(probs.dtype)
            noisy = noisy + sc_lin_a(noisy) + sc_lin_b(previous)
            noisy = torch.where(answer_mask.unsqueeze(-1), noisy, clean)

        logits = self.backbone(
            torch.cat([clean, noisy], dim=1),
            modulations=modulations,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        expected = None
        if expected_embeddings:
            # Through the embedding's own forward, so that FSDP2 reduces the table's gradient like any other.
            expected = embed_tokens(probs=F.softmax(logits[:, length:], dim=-1))
        return LafaOutput(logits=logits, clean_embeddings=clean, expected_embeddings=expected)


ModelClass = LafaForCausalLM
