# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

"""Thin NeMo wrapper around HuggingFace ``Gemma4AssistantForCausalLM``.

The HF implementation in ``transformers.models.gemma4_assistant`` is used as-is,
except that the ordered-embedding output head scores the full vocabulary (see
:class:`Gemma4DrafterFullVocabEmbedder`). The wrapper adds
:class:`HFCheckpointingMixin` so the drafter participates in NeMo's distributed
checkpointing pipeline and gives us a stable native class name for the model
registry.
"""

from dataclasses import dataclass
from typing import Literal, get_args

import torch

from nemo_automodel.components.models.common.hf_checkpointing_mixin import HFCheckpointingMixin
from nemo_automodel.components.models.common.lm_head import LMHead
from nemo_automodel.components.models.common.tie_word_embeddings import (
    TieSupport,
    reject_unsupported_tie_word_embeddings,
)
from nemo_automodel.shared.import_utils import UnavailableError, safe_import_from

Gemma4DrafterServingBackend = Literal["hf", "vllm"]
_VALID_SERVING_BACKENDS: tuple[str, ...] = get_args(Gemma4DrafterServingBackend)

_GEMMA4_ASSISTANT_MSG = "transformers.models.gemma4_assistant is not available."
_GEMMA4_ASSISTANT_MODELING = "transformers.models.gemma4_assistant.modeling_gemma4_assistant"

_HAS_CONFIG, Gemma4AssistantConfig = safe_import_from(
    "transformers.models.gemma4_assistant.configuration_gemma4_assistant",
    "Gemma4AssistantConfig",
    msg=_GEMMA4_ASSISTANT_MSG,
)
_HAS_CAUSAL_LM, HFGemma4AssistantForCausalLM = safe_import_from(
    _GEMMA4_ASSISTANT_MODELING, "Gemma4AssistantForCausalLM", msg=_GEMMA4_ASSISTANT_MSG
)
_HAS_MASKED_EMBEDDER, HFGemma4AssistantMaskedEmbedder = safe_import_from(
    _GEMMA4_ASSISTANT_MODELING, "Gemma4AssistantMaskedEmbedder", msg=_GEMMA4_ASSISTANT_MSG
)
_GEMMA4_ASSISTANT_HF_AVAILABLE = _HAS_CONFIG and _HAS_CAUSAL_LM and _HAS_MASKED_EMBEDDER


if _GEMMA4_ASSISTANT_HF_AVAILABLE:

    class Gemma4DrafterFullVocabEmbedder(HFGemma4AssistantMaskedEmbedder):
        """Ordered-embedding head that scores the full vocabulary.

        The HF ordered head scores only the tokens of the top-k centroid clusters and gives every
        other token a constant logit without gradient, so training through it diverges (issue
        #4022). This head keeps the ``centroids`` and ``token_ordering`` state of the HF head, so
        checkpoints and exports are unchanged, but always returns full-vocabulary logits, in both
        training and eval mode. Only an exported checkpoint reloaded by HF or vLLM uses the ordered
        head.
        """

        # The ``logits_dtype`` of the head whose weight the HF forward passes in.
        logits_dtype: torch.dtype | None = None

        def forward(self, hidden_states: torch.Tensor, lm_head_weight: torch.Tensor) -> torch.Tensor:
            """Score every vocabulary token.

            Args:
                hidden_states: Drafter hidden states of shape ``[batch, seq_len, hidden_size]``.
                lm_head_weight: Tied output embedding of shape ``[vocab_size, hidden_size]``.

            Returns:
                Logits of shape ``[batch, seq_len, vocab_size]``, ``hidden_states @ lm_head_weight.T``,
                in ``logits_dtype`` when it is set.
            """
            return LMHead.linear(hidden_states, lm_head_weight, logits_dtype=self.logits_dtype)

    class Gemma4DrafterForCausalLM(HFCheckpointingMixin, HFGemma4AssistantForCausalLM):
        """NeMo subclass of HuggingFace ``Gemma4AssistantForCausalLM``.

        Inherits the HF forward. The subclass exists so that:
            * the drafter participates in NeMo distributed checkpointing via
              :class:`HFCheckpointingMixin`;
            * the architecture can be registered in NeMo's ``MODEL_ARCH_MAPPING``
              under a stable native class name;
            * a drafter with ``use_ordered_embeddings`` trains on full-vocabulary
              logits (:class:`Gemma4DrafterFullVocabEmbedder`);
            * a full-sequence training forward sees only the target KV that exists
              when the drafter is served (:meth:`create_attention_masks`).
        """

        # Only tied Gemma4 assistant checkpoints ship; untying is unsupported.
        tie_word_embeddings_support: TieSupport = TieSupport.TIED_ONLY
        _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

        def __init__(
            self,
            config: Gemma4AssistantConfig,
            *,
            logits_dtype: torch.dtype | None = None,
            serving_backend: Gemma4DrafterServingBackend = "hf",
        ) -> None:
            if serving_backend not in _VALID_SERVING_BACKENDS:
                raise ValueError(f"serving_backend must be one of {_VALID_SERVING_BACKENDS}, got {serving_backend!r}.")
            reject_unsupported_tie_word_embeddings(type(self), config)
            super().__init__(config)
            self._serving_backend: Gemma4DrafterServingBackend = serving_backend
            self.lm_head = LMHead.from_linear(self.lm_head, logits_dtype=logits_dtype)
            if self.masked_embedding is not None:
                # Reuse the initialized HF centroids and token ordering so the state dict is unchanged.
                full_vocab_head = Gemma4DrafterFullVocabEmbedder(config)
                full_vocab_head.centroids = self.masked_embedding.centroids
                full_vocab_head.token_ordering = self.masked_embedding.token_ordering
                full_vocab_head.logits_dtype = logits_dtype
                self.masked_embedding = full_vocab_head
            self.tie_weights()

        @property
        def serving_backend(self) -> Gemma4DrafterServingBackend:
            """Serving contract (``"hf"`` or ``"vllm"``) matched by training attention masks."""
            return self._serving_backend

        @serving_backend.setter
        def serving_backend(self, value: Gemma4DrafterServingBackend) -> None:
            if value not in _VALID_SERVING_BACKENDS:
                raise ValueError(f"serving_backend must be one of {_VALID_SERVING_BACKENDS}, got {value!r}.")
            self._serving_backend = value

        def create_attention_masks(
            self,
            inputs_embeds: torch.Tensor,
            attention_mask: torch.Tensor | None,
            shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]],
        ) -> dict[str, torch.Tensor | None]:
            """Build the masks from drafter queries to the shared target KV.

            The HF masks are bidirectional because generation passes one query and a KV cache that
            ends before it. A training forward passes one query per token and the KV of the whole
            sequence, so the same masks would expose future tokens. Query ``i`` holds token ``i``,
            which the target has not processed yet at serving time, so it may attend only to KV
            positions ``j < i``. In sliding layers, ``serving_backend="hf"`` keeps the newest
            ``sliding_window + 1`` keys (inclusive distance from the newest key), whereas
            ``serving_backend="vllm"`` keeps the newest ``sliding_window`` keys (matching vLLM
            ``>=0.21.0`` V1 ``Gemma4Proposer`` with FlashAttention ``(sliding_window - 1, 0)``).
            A query without any visible position attends to itself, which keeps the softmax finite.

            Args:
                inputs_embeds: Tensor of shape ``[batch, sequence, hidden]`` of projected queries.
                attention_mask: Optional tensor of shape ``[batch, kv_sequence]``, nonzero for
                    unpadded target KV positions (``kv_sequence == sequence`` in training).
                shared_kv_states: Target ``(key, value)`` pairs per layer type, where ``key`` and
                    ``value`` are each a tensor of shape ``[batch, kv_heads, kv_sequence, head_dim]``
                    and ``kv_heads`` is the number of target key/value attention heads.

            Returns:
                Mapping from layer type to attention mask: for ``sequence > 1``, a tensor of shape
                ``[batch, 1, sequence, kv_sequence]`` (additive for ``"eager"``, boolean for
                ``"sdpa"``); for ``sequence == 1``, the HF mask (tensor of shape
                ``[batch, 1, 1, kv_sequence]`` or ``None``).
            """
            batch, num_queries = inputs_embeds.shape[:2]
            if num_queries == 1:
                return super().create_attention_masks(inputs_embeds, attention_mask, shared_kv_states)

            config = self.config.get_text_config()
            attn_implementation = config._attn_implementation
            if attn_implementation not in ("eager", "sdpa"):
                raise NotImplementedError(
                    "Gemma4 drafter training needs an explicit causal mask over the target KV; "
                    f"use attn_implementation 'eager' or 'sdpa', got {attn_implementation!r}."
                )
            for layer_type, (key, _) in shared_kv_states.items():
                if key.shape[2] != num_queries:
                    raise ValueError(
                        f"Gemma4 drafter training needs one target KV position per query, got "
                        f"{key.shape[2]} {layer_type} positions for {num_queries} queries."
                    )

            positions = torch.arange(num_queries, device=inputs_embeds.device)
            distance = positions[:, None] - positions[None, :]
            itself = distance == 0
            sliding_limit = config.sliding_window if self.serving_backend == "vllm" else config.sliding_window + 1
            allowed = {
                "full_attention": distance > 0,
                "sliding_attention": (distance > 0) & (distance <= sliding_limit),
            }
            masks = {}
            for layer_type, mask in allowed.items():
                mask = mask.expand(batch, 1, num_queries, num_queries)
                if attention_mask is not None:
                    mask = mask & attention_mask[:, None, None, :].to(device=mask.device, dtype=torch.bool)
                mask = mask | (itself & ~mask.any(dim=-1, keepdim=True))
                if attn_implementation == "eager":
                    blocked = torch.finfo(inputs_embeds.dtype).min
                    mask = torch.zeros_like(mask, dtype=inputs_embeds.dtype).masked_fill(~mask, blocked)
                masks[layer_type] = mask
            return masks

        def tie_weights(self, *_args: set[str] | bool | None, **_kwargs: set[str] | bool | None) -> None:
            """Tie ``lm_head`` to the drafter token embedding."""
            self.lm_head.weight = self.model.embed_tokens.weight

        @dataclass(frozen=True)
        class ModelCapabilities:
            """Declared parallelism capabilities for this model class."""

            supports_tp: bool = False
            supports_cp: bool = False
            supports_pp: bool = False
            supports_ep: bool = False

        @classmethod
        def from_config(cls, config: Gemma4AssistantConfig, **kwargs):
            return cls(config, **kwargs)

    ModelClass = Gemma4DrafterForCausalLM
else:

    class Gemma4DrafterForCausalLM:
        """Placeholder raised when ``transformers.models.gemma4_assistant`` is unavailable."""

        @dataclass(frozen=True)
        class ModelCapabilities:
            """Declared parallelism capabilities for this model class."""

            supports_tp: bool = False
            supports_cp: bool = False
            supports_pp: bool = False
            supports_ep: bool = False

        def __init__(self, *args, **kwargs):
            raise UnavailableError(
                "transformers.models.gemma4_assistant is not available. "
                "Install transformers>=5.8.0.dev (e.g. from the cloned "
                "transformers TOT) to use the Gemma4 drafter."
            )

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            raise UnavailableError(
                "transformers.models.gemma4_assistant is not available. "
                "Install transformers>=5.8.0.dev (e.g. from the cloned "
                "transformers TOT) to use the Gemma4 drafter."
            )


__all__ = ["Gemma4DrafterForCausalLM", "Gemma4DrafterServingBackend"]
