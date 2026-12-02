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

"""
Qwen3 reranker model for cross-encoder reranking tasks.

Unlike the bidirectional encoders in this package (e.g. ``llama_bidirectional``),
the Qwen3 reranker keeps the standard **causal** attention of ``Qwen3ForCausalLM``
and adds **no new classification head**. Instead, it reuses the language-model head
and turns reranking into a binary "yes"/"no" next-token prediction, exactly as the
official ``Qwen/Qwen3-Reranker-*`` models are trained and used.

Score convention
~~~~~~~~~~~~~~~~
``forward`` returns a single **raw logit** per query-document pair at the final
(non-padding) token position::

    score(query, doc) = logit("yes") - logit("no")          # unbounded log-odds

This is the "raw logit difference" described in the official model card. Two
downstream consumers use it:

* **Inference** — apply a sigmoid to recover the exact probability produced by
  the official ``compute_logits`` reference implementation::

      p(yes) = sigmoid(score) = softmax([logit("no"), logit("yes")])[yes]

  (The serialized checkpoint is a plain ``Qwen3ForCausalLM``; running the
  official ``compute_logits`` on it reproduces this same ``p(yes)``.)

* **Training** — ``TrainCrossEncoderRecipe`` reshapes the raw scores with
  ``logits.view(-1, n_passages)``, divides by the recipe-level ``temperature``, and
  applies ``F.cross_entropy(..., labels=0)``: a single softmax over each query's
  candidate passages (a listwise contrastive loss). Temperature is a property of the
  training objective, not of the model, so it lives in the recipe config and never
  touches ``forward``; inference scores keep their full discriminative range.

The model is auto-discovered by ``ModelRegistry`` via the ``ModelClass`` export.
"""

from copy import deepcopy
from dataclasses import dataclass
from os import PathLike
from typing import Any

import torch
import torch.nn.functional as F
from transformers import PretrainedConfig
from transformers.modeling_outputs import SequenceClassifierOutputWithPast
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
from transformers.utils import can_return_tuple, logging

from nemo_automodel.components.models.common.lm_head import LMHead
from nemo_automodel.components.models.common.tie_word_embeddings import (
    TieSupport,
    reject_tie_word_embeddings_flip,
    reject_unsupported_tie_word_embeddings,
)

logger = logging.get_logger(__name__)


def _validate_reranker_options(
    *, num_labels: int | None = None, pooling: str | None = None, temperature: float | None = None
) -> None:
    """Reject classifier options that cannot describe a single raw yes/no score."""
    if num_labels not in (None, 1):
        raise ValueError("Qwen3 causal reranking returns one score per pair; num_labels must be 1.")
    if pooling is not None:
        raise ValueError("Qwen3 causal reranking scores the final prompt token; pooling is not supported.")
    if temperature is not None:
        raise ValueError(
            "Qwen3 causal reranking returns raw scores; set temperature on the training recipe, not model."
        )


class Qwen3RerankerConfig(Qwen3Config):
    """Configuration for :class:`Qwen3RerankerForCausalReranking`.

    Extends :class:`Qwen3Config` with the token ids used for the binary
    "yes"/"no" relevance decision.

    Checkpoints are serialized as plain ``Qwen3ForCausalLM`` (``model_type:
    "qwen3"``) so they load in vLLM and stock HF Transformers without custom
    code. ``yes_token_id`` / ``no_token_id`` are preserved as extra JSON fields;
    ``PretrainedConfig.__init__`` stores unknown keys as instance attributes so
    they survive the config round-trip.
    """

    def __init__(
        self,
        yes_token_id: int | None = None,
        no_token_id: int | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        self.yes_token_id = yes_token_id
        self.no_token_id = no_token_id
        num_labels = kwargs.pop("num_labels", None)
        super().__init__(**kwargs)
        # A causal checkpoint's default label map does not describe reranker outputs.
        self.num_labels = 1 if num_labels is None else num_labels

    def to_dict(self) -> dict:
        """Serialize as a plain ``Qwen3ForCausalLM`` config.

        Routing does not depend on this: the class is resolved through
        ``ModelRegistry`` by architecture name. Rewriting the serialized identity
        is what lets saved checkpoints load in vLLM and plain HF Transformers
        without ``trust_remote_code``, as standard ``Qwen3ForCausalLM`` weights.
        """
        output = super().to_dict()
        # Rewrite identity to standard Qwen3ForCausalLM.
        output["model_type"] = "qwen3"
        output["architectures"] = ["Qwen3ForCausalLM"]
        output.pop("auto_map", None)
        # Convert rope_parameters dict → flat rope_theta + rope_scaling, which
        # is the format vLLM's Qwen3 backend and the stock HF config use.
        rope_params = output.pop("rope_parameters", None)
        if rope_params and isinstance(rope_params, dict):
            output.setdefault("rope_theta", rope_params.get("rope_theta", 1_000_000))
            # Carry the scaling across rather than dropping it with the dict it lived in.
            # rope_parameters nests the scaling config; popping the dict and then defaulting
            # rope_scaling to None silently discards a non-default RoPE scale, so the saved
            # checkpoint reloads in HF or vLLM with different position encoding than it was
            # trained with. Everything except rope_theta and the type discriminator is the
            # scaling payload.
            scaling = {k: v for k, v in rope_params.items() if k not in ("rope_theta", "rope_type", "type")}
            rope_type = rope_params.get("rope_type") or rope_params.get("type")
            if scaling:
                if rope_type:
                    scaling["rope_type"] = rope_type
                output.setdefault("rope_scaling", scaling)
        output.setdefault("rope_scaling", None)
        # vLLM manages its own KV cache; ensure use_cache is True.
        output["use_cache"] = True
        return output


def _last_token_indices(attention_mask: torch.Tensor) -> torch.Tensor:
    """Return the index of the last attended token for each row.

    Padding-side agnostic: the result is the highest position index that the mask
    attends to, so left padding resolves to the final position and right padding to
    the last real token, with no assumption about which side a batch uses.

    Args:
        attention_mask: Tensor of shape [batch, sequence], 1 for attended tokens and
            0 for padding. Each row is expected to attend to at least one token.

    Returns:
        Tensor of shape [batch] holding the last attended index per row.
    """
    # Branchless on purpose. Deciding the padding side from a tensor value forces a
    # device-to-host sync on CUDA and a graph break under torch.compile. Masking the
    # position indices and taking the row max is a single fused op that needs neither, and
    # it is decided PER ROW: a batch mixing left- and right-padded rows resolves each one
    # correctly, where a whole-batch padding-side guess would mislabel the minority.
    #
    # A row with an all-zero mask yields -1, which would silently index the last position.
    # Callers pass masks with at least one attended token per row; this mirrors the prior
    # behavior rather than paying for a check on every forward.
    positions = torch.arange(attention_mask.shape[-1], device=attention_mask.device)
    return positions.masked_fill(~attention_mask.bool(), -1).amax(dim=-1)


class Qwen3RerankerForCausalReranking(Qwen3ForCausalLM):
    """Qwen3 causal LM repurposed as a pointwise reranker.

    Scores each query-document pair with the raw logit difference
    ``logit("yes") - logit("no")`` at the final non-padding position. Apply a
    sigmoid to recover ``p(yes)`` (the official ``compute_logits`` output);
    ``TrainCrossEncoderRecipe`` consumes the raw score directly. Attention remains
    causal and the pretrained ``lm_head`` is reused (no new parameters).

    Why this subclasses ``Qwen3ForCausalLM`` rather than ``Qwen3PreTrainedModel``
    ------------------------------------------------------------------------
    Qwen3-Reranker is a causal LM, not a sequence-classification model. Its
    published ``config.json`` declares ``architectures: ["Qwen3ForCausalLM"]``, the
    model card loads it with ``AutoModelForCausalLM``, and the official
    ``compute_logits`` scores by reading full-vocabulary next-token logits at the
    final position (``model(**inputs).logits[:, -1, :]``) and indexing the "yes" /
    "no" ids. Reranking here IS next-token prediction; there is no classification
    head. Subclassing the causal LM keeps that identity, reuses upstream's
    ``model`` + ``lm_head`` construction and weight tying instead of duplicating
    it, and keeps the state-dict keys (``model.*``, ``lm_head.*``) byte-identical
    to the backbone.

    Checkpoints saved from this class deserialize as plain ``Qwen3ForCausalLM``
    (see :meth:`Qwen3RerankerConfig.to_dict`), so a finetuned model loads and
    scores through the stock HuggingFace and vLLM paths exactly like the backbone,
    with no custom code and no ``trust_remote_code``.

    Training-time forward contract
    ------------------------------
    :meth:`forward` is overridden for training and returns pooled scores of shape
    ``[batch, 1]`` rather than ``[batch, sequence, vocab]``, and ``labels`` are
    binary relevance targets rather than next-token ids. Generation APIs are
    therefore not usable on an instance of this class -- ``logits_to_keep`` is
    rejected rather than silently ignored so that a mistaken ``generate()`` call
    fails with a clear message. This affects the in-process training object only;
    the saved checkpoint is a standard causal LM with full generation behavior.
    """

    config_class = Qwen3RerankerConfig
    # The published Qwen3-Reranker checkpoints set tie_word_embeddings=True, and the class
    # reuses the backbone's lm_head rather than adding a head of its own, so both the tied
    # and untied layouts load. Declared explicitly because the registry requires every
    # lm_head-bearing class to state its support rather than defaulting silently.
    tie_word_embeddings_support: TieSupport = TieSupport.BOTH
    # Declared rather than inherited so the alias this class relies on is stated where the
    # policy is: scoring reads the yes/no rows of lm_head, so which tensor lm_head.weight
    # aliases is load-bearing here, not incidental.
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: Qwen3RerankerConfig, *, logits_dtype: torch.dtype | None = None) -> None:
        _validate_reranker_options(
            num_labels=config.num_labels,
            pooling=getattr(config, "pooling", None),
            temperature=getattr(config, "temperature", None),
        )
        # Before super().__init__, on the original config, so an unsupported tie_word_embeddings
        # fails at construction rather than after the weights have loaded. BOTH accepts either
        # setting, so this never fires for this class today -- it is here so that narrowing the
        # policy later cannot silently produce a model with a randomly-initialised head.
        reject_unsupported_tie_word_embeddings(type(self), config)
        super().__init__(config)
        self.lm_head = LMHead.from_linear(self.lm_head, logits_dtype=logits_dtype)

    @dataclass(frozen=True)
    class ModelCapabilities:
        """Declared parallelism capabilities for this model class."""

        supports_tp: bool = False
        supports_cp: bool = False
        supports_pp: bool = False
        supports_ep: bool = False

    @classmethod
    def supports_config(cls, config: PretrainedConfig) -> bool:
        """Use causal reranking only for checkpoints declaring a compatible LM head."""
        return bool(set(config.architectures or ()) & {"Qwen3ForCausalLM", cls.__name__})

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | PathLike[str] | None,
        *args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> "Qwen3RerankerForCausalReranking":
        """Load weights and resolve the "yes"/"no" token ids if not already set.

        Explicit ``yes_token_id``/``no_token_id`` (e.g. from the recipe YAML or a
        saved config) take precedence; otherwise they are resolved from the
        tokenizer of ``pretrained_model_name_or_path``.

        In-memory loads use ``config.name_or_path`` to locate the tokenizer.
        A checkpoint's saved embedding ties cannot be overridden in either direction.
        """
        _validate_reranker_options(
            num_labels=kwargs.pop("num_labels", None),
            pooling=kwargs.pop("pooling", None),
            temperature=kwargs.pop("temperature", None),
        )
        hub_kwargs = {
            key: kwargs[key]
            for key in ("cache_dir", "force_download", "local_files_only", "token", "revision", "subfolder")
            if key in kwargs
        }
        trust_remote_code = kwargs.get("trust_remote_code", False)
        checkpoint_config = None
        if pretrained_model_name_or_path is not None:
            checkpoint_config = cls.config_class.from_pretrained(pretrained_model_name_or_path, **hub_kwargs)

        config = kwargs.pop("config", None)
        if isinstance(config, PretrainedConfig):
            config = deepcopy(config)
            if not isinstance(config, cls.config_class):
                attn_implementation = config._attn_implementation
                config = cls.config_class.from_dict(config.to_dict())
                config._attn_implementation = attn_implementation
        else:
            config, kwargs = cls.config_class.from_pretrained(
                config or pretrained_model_name_or_path, return_unused_kwargs=True, **kwargs
            )
        for name in ("tie_word_embeddings", "yes_token_id", "no_token_id"):
            if name in kwargs:
                setattr(config, name, kwargs.pop(name))
        if checkpoint_config is not None:
            reject_tie_word_embeddings_flip(checkpoint_config, config, cls.__name__)

        if getattr(config, "yes_token_id", None) is None or getattr(config, "no_token_id", None) is None:
            from transformers import AutoTokenizer

            tokenizer_source = pretrained_model_name_or_path or config.name_or_path
            if not tokenizer_source:
                raise ValueError("Set yes_token_id/no_token_id or config.name_or_path for in-memory reranker loading.")
            tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_source, trust_remote_code=trust_remote_code, **hub_kwargs
            )
            if getattr(config, "yes_token_id", None) is None:
                config.yes_token_id = tokenizer.convert_tokens_to_ids("yes")
            if getattr(config, "no_token_id", None) is None:
                config.no_token_id = tokenizer.convert_tokens_to_ids("no")
            logger.info(
                "Resolved reranker tokens: yes_token_id=%s, no_token_id=%s", config.yes_token_id, config.no_token_id
            )
        # Config loading consumes Hub options that the weight loader still needs.
        kwargs.update(hub_kwargs)
        return super().from_pretrained(pretrained_model_name_or_path, *args, config=config, **kwargs)

    def tie_weights(self, *_args: set[str] | bool | None, **_kwargs: set[str] | bool | None) -> None:
        """Alias ``lm_head`` to the input embeddings when the config asks for it.

        Declared model-locally rather than inherited: transformers v5 does not reliably tie a
        custom model from the dict-shaped ``_tied_weights_keys`` alone, so the config flag is
        honoured explicitly (mirroring ``Qwen2ForCausalLM``). This matters here because
        scoring reads the yes/no rows of ``lm_head``; if the tie silently failed to apply, the
        head would drift from the embeddings it is supposed to share and the published
        checkpoint's scores would not reproduce.
        """
        if getattr(self.config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> SequenceClassifierOutputWithPast:
        """Score each query-document pair at its last attended token.

        Args:
            input_ids: Tensor of shape [batch, sequence]; omit when inputs_embeds is given.
            attention_mask: Tensor of shape [batch, sequence], with 1 for attended tokens
                and 0 for padding. Left or right padding is supported; every row must
                attend to at least one token.
            position_ids: Optional tensor of shape [batch, sequence].
            inputs_embeds: Optional tensor of shape [batch, sequence, hidden].
            labels: Optional tensor of shape [batch] containing binary relevance classes
                (0 for no, 1 for yes), not next-token IDs. The training recipe instead
                computes its own loss over each query's candidate passages.
            **kwargs: Hugging Face decoder options. Per-position vocabulary logits and
                generation through this training class are unsupported.

        Returns:
            SequenceClassifierOutputWithPast with logits of shape [batch, 1], holding
            logit(yes) - logit(no) in the LM head's output dtype. With labels, loss is a
            float32 scalar. When requested, hidden_states contains tensors of shape
            [batch, sequence, hidden], and attentions contains tensors of shape
            [batch, heads, sequence, key_sequence]. past_key_values is the decoder's
            Hugging Face cache, whose keys and values have shape
            [batch, key_value_heads, cached_sequence, head_dim] per layer.
        """
        if attention_mask is None:
            raise ValueError("attention_mask is required to locate the final token for yes/no scoring")
        if getattr(self.config, "yes_token_id", None) is None or getattr(self.config, "no_token_id", None) is None:
            raise ValueError(
                "yes_token_id/no_token_id are unset on the config. Build the model via "
                "from_pretrained (which resolves them) or set them explicitly."
            )

        # kwargs may carry logits_to_keep / use_cache etc.; drop the ones that do not apply
        # to the bare decoder forward. A non-zero logits_to_keep is a generation caller
        # asking for per-position vocabulary logits, which this forward does not produce --
        # it returns one pooled score per row. Silently dropping it would hand that caller a
        # [batch, 1] tensor where it expects [batch, kept, vocab], so reject it by name
        # instead. 0 / None are upstream's own defaults and are accepted.
        for name in ("logits_to_keep", "num_logits_to_keep"):
            requested = kwargs.pop(name, None)
            if requested:
                raise ValueError(
                    f"{type(self).__name__}.forward() does not support {name}={requested!r}: it "
                    "returns one pooled yes/no score per row, not per-position vocabulary "
                    "logits, so generation APIs cannot run on this class. Save the checkpoint "
                    "and reload it as a standard Qwen3ForCausalLM to generate or to score with "
                    "the official compute_logits."
                )

        # The decoder call below pins return_dict=True: last_hidden_state is only reachable
        # on a ModelOutput, and with config.use_return_dict False the decoder would hand back
        # a plain tuple and the attribute access would raise. That is independent of the shape
        # WE return, which @can_return_tuple resolves from config/return_dict for us. Popped
        # from kwargs first so an explicit caller value cannot override it.
        kwargs.pop("return_dict", None)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state

        # Gather the final non-padding hidden state per row, then project only
        # those positions through the LM head (avoids a full-sequence vocab matmul).
        batch_size = hidden_states.shape[0]
        last_idx = _last_token_indices(attention_mask)
        last_hidden = hidden_states[torch.arange(batch_size, device=hidden_states.device), last_idx]

        last_logits = self.lm_head(last_hidden)  # [B, vocab]
        yes_no_logits = torch.stack(
            [last_logits[:, self.config.no_token_id], last_logits[:, self.config.yes_token_id]],
            dim=-1,
        )  # [B, 2] ordered as (no, yes)
        # Raw logit difference (log-odds). The HF docs describe this as "raw logit
        # differences"; apply sigmoid to get p(yes) = softmax([no, yes])[1], which
        # matches the official compute_logits inference function.
        # Temperature is applied by the training recipe before cross_entropy — here
        # we return raw logits so the recipe doesn't double-softmax.
        score = (yes_no_logits[:, 1] - yes_no_logits[:, 0]).to(last_logits.dtype)

        pooled_logits = score.unsqueeze(-1)  # [B, 1]

        loss = None
        if labels is not None:
            # Standalone pointwise binary yes/no objective. The recipe pops labels
            # and computes its own listwise loss, so this branch is for direct callers.
            labels = labels.to(yes_no_logits.device).view(-1)
            loss = F.cross_entropy(yes_no_logits.float(), labels)

        return SequenceClassifierOutputWithPast(
            loss=loss,
            logits=pooled_logits,
            past_key_values=getattr(outputs, "past_key_values", None),
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
        )


# Export for ModelRegistry auto-discovery
ModelClass = [Qwen3RerankerForCausalReranking]


__all__ = [
    "Qwen3RerankerForCausalReranking",
    "Qwen3RerankerConfig",
    "ModelClass",
]
