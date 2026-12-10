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

"""Nemotron 3.5 Decision reads: the checkpoint's serving prompt, one question per read, the frozen head at the mask."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from transformers import AutoConfig, PreTrainedTokenizerBase

from nemo_automodel.components.checkpoint.utils import unwrap_ddp_model
from nemo_automodel.components.models.common.decision_reader import DecisionReader, DecisionReaderConfig
from nemo_automodel.components.models.nemotron_decision.packed_layout import (
    PackedRead,
    build_packed_read,
    packed_option_logits,
    state_prefix_ids,
)
from nemo_automodel.components.models.nemotron_decision.records import encode_question, has_media
from nemo_automodel.components.models.nemotron_decision.scorer import (
    full_finetune_trainable,
    gather_head_rows,
    option_logits,
    require_decision_config,
)
from nemo_automodel.components.models.nemotron_decision.serving_prompt import (
    DecisionContract,
    PreparedQuestion,
    readout_token_ids,
)

STAGE_FORMAT = "nemotron-decision-stage-v1"


class NemotronDecisionReader(DecisionReader[PreparedQuestion]):
    """Reads questions through a Nemotron 3.5 Decision checkpoint's own decision contract."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: PreTrainedTokenizerBase,
        contract: DecisionContract,
        *,
        mask_token_id: int,
        token_ids: tuple[int, ...],
        head_rows: torch.Tensor,
        max_tokens: int,
        max_input_tokens: int,
        device: torch.device,
    ) -> None:
        """Store the checkpoint contract and the frozen head rows.

        Args:
            model: Backbone as the recipe runs it; reads run their forward through it.
            tokenizer: Tokenizer of the checkpoint.
            contract: The checkpoint's decision contract.
            mask_token_id: The checkpoint's mask token.
            token_ids: Vocabulary IDs of every option code the contract can use.
            head_rows: Frozen decision-head rows of ``token_ids``, shape ``[len(token_ids), hidden]``.
            max_tokens: Longest read to accept, mask included.
            max_input_tokens: The checkpoint's read limit.
            device: Device of the reads.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.contract = contract
        self.mask_token_id = mask_token_id
        self.token_ids = token_ids
        self.head_rows = {token: head_rows[i] for i, token in enumerate(token_ids)}
        self.max_tokens = max_tokens
        self.max_input_tokens = max_input_tokens
        self.device = device

    def encode(
        self, record: dict[str, Any], question_id: str, *, shuffle_seed: int | None = None
    ) -> PreparedQuestion | None:
        """Encode one question as its serving prompt (see ``DecisionReader.encode``)."""
        return encode_question(
            self.tokenizer,
            self.contract,
            record,
            question_id,
            mask_token_id=self.mask_token_id,
            max_tokens=self.max_tokens,
            shuffle_seed=shuffle_seed,
        )

    def logits(self, read: PreparedQuestion) -> torch.Tensor:
        """Option logits at the mask, fp32 tensor of shape ``[options]`` in prompt order."""
        return option_logits(
            self.model,
            read.input_ids,
            read.code_token_ids,
            mask_token_id=self.mask_token_id,
            rows=self.head_rows,
            device=self.device,
        )

    def encode_packed(self, record: dict[str, Any], *, shuffle_seed: int | None = None) -> PackedRead | None:
        """Encode every readable question of a record as one packed read (state once, one mask per question).

        Questions this model cannot read are left out of the pack, under the same rule as ``encode``; the
        caller counts them as skipped by comparing against the record's question count. Packed reads need a
        separator contract: a checkpoint without ``state_end_token_id`` cannot be read packed.

        Args:
            record: Validated SystemOne record.
            shuffle_seed: Option-shuffle seed applied to every question, or ``None`` for the checkpoint's
                option order.

        Returns:
            The packed read, or ``None`` when the record carries media, no question is readable, or the
            packed read is longer than ``max_tokens``.

        Raises:
            ValueError: If the checkpoint's contract has no state separator.
        """
        if has_media(record):
            return None
        if self.contract.state_end_token_id is None:
            raise ValueError("packed reads need a checkpoint with state_end_token_id (a separator contract)")
        try:
            prefix = state_prefix_ids(self.tokenizer, self.contract, record["state"], mask_token_id=self.mask_token_id)
        except ValueError:
            return None
        questions = []
        for question_id in record["questions"]:
            prompt = encode_question(
                self.tokenizer,
                self.contract,
                record,
                question_id,
                mask_token_id=self.mask_token_id,
                max_tokens=self.max_tokens,
                shuffle_seed=shuffle_seed,
            )
            if prompt is not None:
                questions.append(prompt)
        if not questions:
            return None
        try:
            return build_packed_read(
                questions,
                state_prefix_length=len(prefix),
                mask_token_id=self.mask_token_id,
                max_tokens=self.max_tokens,
            )
        except ValueError:
            return None

    def packed_logits(self, read: PackedRead) -> list[torch.Tensor]:
        """Option logits of every question of a packed read: one forward, the head read at every mask.

        Args:
            read: A packed read returned by ``encode_packed``.

        Returns:
            One fp32 tensor of shape ``[options]`` per question, in the read's question order, each in its
            question's prompt order.
        """
        return packed_option_logits(self.model, read, rows=self.head_rows, device=self.device)

    def identity(self) -> dict[str, Any]:
        """Stage fields that pin the readout contract (unchanged from the recipe's original identity)."""
        return {
            "format": STAGE_FORMAT,
            "mask_token_id": self.mask_token_id,
            "readout_token_ids_sha256": hashlib.sha256(json.dumps(list(self.token_ids)).encode()).hexdigest(),
            "decision_contract_sha256": self.contract.sha256,
        }


@dataclass
class NemotronDecisionReaderConfig(DecisionReaderConfig[PreparedQuestion]):
    """Read Nemotron 3.5 Decision checkpoints; the recipe's default ``reader``."""

    def prepare(self, model_path: str, revision: str | None) -> None:
        """Reject a checkpoint this reader cannot train, before its weights load.

        Rejects an unsupported architecture, a checkpoint without a decision contract, and a contract whose readout
        token is not the model config's mask token.
        """
        config = AutoConfig.from_pretrained(model_path, revision=revision)
        require_decision_config(config)
        DecisionContract.from_pretrained(model_path, revision=revision).check_readout(int(config.mask_token_id))

    def _build(
        self,
        model: nn.Module,
        tokenizer: PreTrainedTokenizerBase,
        *,
        model_path: str,
        revision: str | None,
        max_tokens: int,
        peft: bool,
        device: torch.device,
    ) -> NemotronDecisionReader:
        """Check the loaded checkpoint, freeze everything but the trained scope, and gather the head rows."""
        native = unwrap_ddp_model(model)
        require_decision_config(native.config)
        if not peft:
            for name, parameter in native.named_parameters():
                parameter.requires_grad_(full_finetune_trainable(name))
        head = native.get_output_embeddings()
        if head is None or any(parameter.requires_grad for parameter in head.parameters()):
            raise ValueError("the decision head must exist and stay frozen; exclude it from peft target modules")
        if any(p.requires_grad for p in native.get_input_embeddings().parameters()):
            raise ValueError("the input embeddings must stay frozen")
        contract = DecisionContract.from_pretrained(model_path, revision=revision)
        token_ids = tuple(readout_token_ids(tokenizer, contract))
        return NemotronDecisionReader(
            model,
            tokenizer,
            contract,
            mask_token_id=int(native.config.mask_token_id),
            token_ids=token_ids,
            head_rows=gather_head_rows(native, token_ids).to(device),
            max_tokens=max_tokens,
            max_input_tokens=min(contract.max_input_tokens, int(native.config.max_position_embeddings)),
            device=device,
        )
