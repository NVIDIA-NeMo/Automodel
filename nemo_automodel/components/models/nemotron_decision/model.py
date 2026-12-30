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

"""Native ``NemotronForDecision``: a bidirectional Ministral 3 encoder with the decision readout head.

Nemotron 3.5 Decision checkpoints ship ``architectures: ["NemotronForDecision"]`` with remote code that needs a newer
Transformers than this repository pins. This class loads the same checkpoint natively: the encoder is
``Ministral3BidirectionalModel`` (non-causal attention over the whole sequence) under ``model`` and the head under
``lm_head``, the standard Transformers names current checkpoints store their weights under.

Earlier checkpoints, and stages saved before this class took the standard names, store the weights as ``encoder.*``
and ``diffusion_head.*``. Both load (see ``EARLIER_WEIGHT_NAMES``); saved checkpoints use the standard names.

A checkpoint saved from this class carries the base checkpoint's files and the read layout of its stage (see
``DecisionCheckpointFiles``), so it is servable as saved.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from transformers import PreTrainedModel
from transformers.modeling_outputs import BaseModelOutput, MaskedLMOutput
from transformers.models.ministral3.configuration_ministral3 import Ministral3Config

from nemo_automodel.components.models.common.lm_head import LMHead
from nemo_automodel.components.models.common.tie_word_embeddings import TieSupport
from nemo_automodel.components.models.ministral_bidirectional.model import Ministral3BidirectionalModel
from nemo_automodel.components.models.nemotron_decision.packed import ReadLayout
from nemo_automodel.components.models.nemotron_decision.serving_prompt import DECISION_CONFIG_FILE

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase, ProcessorMixin

ARCHITECTURE = "NemotronForDecision"
# Weight names of earlier checkpoints and stages, mapped to this module's (the standard Transformers names).
EARLIER_WEIGHT_NAMES = {r"^encoder\.": "model.", r"^diffusion_head\.": "lm_head."}
# Base-checkpoint files a saved checkpoint replaces (weights, their index, caches and receipts of earlier exports).
_NOT_COPIED = ("*.safetensors", "*.safetensors.index.json", ".cache", "merge-receipt.json", "export-receipt.json")
# ``decision_attention_layout`` values the Nemotron Decision serving container reads (config.json or decision.json).
# Packed read: one shared state that attends only to itself.
ATTENTION_LAYOUT_PACKED = "state_sees_no_questions"
# Single read: one state copy per question. ``config.json`` spelling, and the ``decision.json`` spelling of released
# checkpoints for the same read.
ATTENTION_LAYOUT_SINGLE = "state_sees_own_question"
ATTENTION_LAYOUT_SINGLE_DECISION_JSON = "state_sees_paired_question"
_SINGLE_READ_LAYOUTS = (ATTENTION_LAYOUT_SINGLE, ATTENTION_LAYOUT_SINGLE_DECISION_JSON)


def write_read_layout(output_dir: Path, read_layout: ReadLayout | None) -> None:
    """Record the read layout in the ``config.json`` and ``decision.json`` of a checkpoint directory.

    ``config.json`` gets ``prompt_format``, ``packed_read``, the ``read_layout`` block and ``decision_attention_layout``.
    Keys of a ``read_layout`` the base already declares (for example a ``reference`` packer file it ships) are kept
    unless the new block sets them.

    The serving container takes its default read from ``decision_attention_layout``, which released checkpoints set in
    ``decision.json`` (single read). When the base ships a ``decision.json``, its ``decision_attention_layout`` is set
    to the checkpoint's default read, so a stage trained packed is served packed without a per-request ``read_kwargs``. A
    single-read value the base already has is kept as written.

    ``None`` leaves the copied configuration and ``decision.json`` byte-identical.
    """
    if read_layout is None:
        return
    packed = bool(read_layout["packed_read"])
    path = output_dir / "config.json"
    config = json.loads(path.read_text())
    config["prompt_format"] = read_layout["prompt_format"]
    config["packed_read"] = read_layout["packed_read"]
    config["read_layout"] = {**(config.get("read_layout") or {}), **read_layout}
    config["decision_attention_layout"] = ATTENTION_LAYOUT_PACKED if packed else ATTENTION_LAYOUT_SINGLE
    path.write_text(json.dumps(config, indent=2) + "\n")

    decision_path = output_dir / DECISION_CONFIG_FILE
    if not decision_path.exists():
        return
    decision = json.loads(decision_path.read_text())
    current = decision.get("decision_attention_layout")
    if packed:
        wanted = ATTENTION_LAYOUT_PACKED
    elif current in _SINGLE_READ_LAYOUTS:
        wanted = current
    else:
        wanted = ATTENTION_LAYOUT_SINGLE_DECISION_JSON
    if current != wanted:
        decision["decision_attention_layout"] = wanted
        decision_path.write_text(json.dumps(decision, indent=2) + "\n")


class DecisionCheckpointFiles:
    """Write the files that make saved weights a complete Nemotron Decision checkpoint.

    The checkpointer's metadata hook (see ``NemotronForDecision``). The base checkpoint's files (configuration,
    tokenizer, model code, ``decision.json`` and ``decision_template.jinja``; no weights) are copied unchanged, then
    the stage's read layout is recorded (see :func:`write_read_layout`).
    """

    def __init__(self, base_dir: Path, read_layout: ReadLayout | None) -> None:
        """Store the source of the files.

        Args:
            base_dir: Checkpoint the model was loaded from.
            read_layout: The read layout of the stage being trained; ``None`` keeps the base's files unchanged.
        """
        self._base_dir = base_dir
        self._read_layout = read_layout

    def validate(
        self, *, tokenizer: PreTrainedTokenizerBase | ProcessorMixin | None, original_model_path: str | None
    ) -> None:
        """Check that the base checkpoint is still there before any rank writes."""
        if not (self._base_dir / "config.json").is_file():
            raise FileNotFoundError(f"{self._base_dir / 'config.json'} is missing")

    def save(
        self,
        *,
        hf_metadata_dir: str,
        tokenizer: PreTrainedTokenizerBase | ProcessorMixin | None,
        original_model_path: str | None,
        v4_compatible: bool,
    ) -> None:
        """Copy the base checkpoint's files into ``hf_metadata_dir`` and record the read layout there."""
        shutil.copytree(
            self._base_dir, hf_metadata_dir, ignore=shutil.ignore_patterns(*_NOT_COPIED), dirs_exist_ok=True
        )
        write_read_layout(Path(hf_metadata_dir), self._read_layout)


class NemotronForDecision(PreTrainedModel):
    """Bidirectional Ministral 3 encoder plus a vocabulary head read at the decision mask token."""

    config_class = Ministral3Config
    base_model_prefix = "model"
    _no_split_modules = ["Ministral3DecoderLayer"]
    _supports_sdpa = True
    tie_word_embeddings_support: TieSupport = TieSupport.UNTIED_ONLY
    _checkpoint_conversion_mapping = EARLIER_WEIGHT_NAMES
    # The read layout of the stage being trained, set by the recipe; every saved checkpoint records it.
    read_layout: ReadLayout | None = None

    @dataclass(frozen=True)
    class ModelCapabilities:
        """Declared parallelism capabilities for this model class."""

        supports_tp: bool = False
        supports_cp: bool = False
        supports_pp: bool = False
        supports_ep: bool = False

    def __init__(self, config: Ministral3Config, *, logits_dtype: torch.dtype | None = None, **kwargs: Any) -> None:
        """Build the encoder and head.

        Args:
            config: Ministral 3 text config of the checkpoint; ``is_causal`` is forced to ``False``.
            logits_dtype: Dtype of the head's logits; ``None`` keeps the head weight's dtype.
            **kwargs: Unused loader options.
        """
        config.is_causal = False
        super().__init__(config)
        self.model = Ministral3BidirectionalModel(config)
        self.lm_head = LMHead(config.hidden_size, config.vocab_size, logits_dtype=logits_dtype)
        self.post_init()

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> NemotronForDecision:
        """Load a checkpoint with either weight layout (see ``_checkpoint_conversion_mapping``)."""
        kwargs.setdefault("key_mapping", cls._checkpoint_conversion_mapping)
        return super().from_pretrained(*args, **kwargs)

    @classmethod
    def supports_config(cls, config: Any) -> bool:
        """True for text Ministral 3 decision checkpoints (no vision tower, no quantization)."""
        return (
            getattr(config, "model_type", None) == "ministral3"
            and not getattr(config, "vision_config", None)
            and not getattr(config, "quantization_config", None)
        )

    def _get_consolidated_hf_metadata_exporter(
        self, *, tokenizer: PreTrainedTokenizerBase | ProcessorMixin | None, original_model_path: str | None
    ) -> DecisionCheckpointFiles | None:
        """The checkpointer's metadata hook: a saved checkpoint carries the base's files and this stage's read.

        Returns ``None`` (the checkpointer's generated configuration) for a model that was not loaded from a
        checkpoint.
        """
        if original_model_path is None:
            return None
        return DecisionCheckpointFiles(Path(original_model_path), self.read_layout)

    def get_input_embeddings(self) -> nn.Embedding:
        """Token embeddings of the encoder."""
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        """Replace the encoder's token embeddings."""
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> LMHead:
        """The decision readout head."""
        return self.lm_head

    def set_output_embeddings(self, value: nn.Linear) -> None:
        """Replace the decision readout head."""
        self.lm_head = value

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        output_last_hidden_states_only: bool = False,
        **kwargs: Any,
    ) -> BaseModelOutput | MaskedLMOutput:
        """Read the sequence bidirectionally.

        Args:
            input_ids: Token ids ``[batch, sequence]``.
            attention_mask: Optional padding mask ``[batch, sequence]``, or a dense boolean mask
                ``[batch, 1, sequence, sequence]`` (``True`` = the query attends to the key) such as a packed read's
                (see ``packed.py``). Eager attention gets the boolean mask as its additive equivalent.
            position_ids: Optional positions ``[batch, sequence]``; defaults to ``0..sequence-1``.
            inputs_embeds: Optional embeddings instead of ``input_ids``.
            output_last_hidden_states_only: Return the encoder's last hidden state without projecting the
                ``[batch, sequence, vocab]`` logits.
            **kwargs: Passed to the encoder (``use_cache`` is ignored; decision reads keep no cache).

        Returns:
            ``BaseModelOutput(last_hidden_state)`` or ``MaskedLMOutput(logits)``.
        """
        kwargs.pop("use_cache", None)
        if (
            attention_mask is not None
            and attention_mask.dim() == 4
            and attention_mask.dtype == torch.bool
            and self.config._attn_implementation == "eager"
        ):
            dtype = self.model.embed_tokens.weight.dtype if inputs_embeds is None else inputs_embeds.dtype
            attention_mask = torch.zeros(attention_mask.shape, dtype=dtype, device=attention_mask.device).masked_fill(
                ~attention_mask, torch.finfo(dtype).min
            )
        hidden = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=False,
            **kwargs,
        ).last_hidden_state
        if output_last_hidden_states_only:
            return BaseModelOutput(last_hidden_state=hidden)
        return MaskedLMOutput(logits=self.lm_head(hidden))
