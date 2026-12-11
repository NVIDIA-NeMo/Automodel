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

"""Nemotron 3.5 Decision reads: the checkpoint's serving prompt, the frozen head at the mask.

A read is one question by default. With ``json-sep`` prompts the state ends at the state-end token, and a packed read
holds several questions of one state, each read at its own mask (see ``packed.py``).
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from transformers import AutoConfig, PreTrainedTokenizerBase

from nemo_automodel.components.checkpoint.utils import unwrap_ddp_model
from nemo_automodel.components.models.common.decision_reader import DecisionReader, DecisionReaderConfig
from nemo_automodel.components.models.nemotron_decision.export import ReadLayout, read_layout_block
from nemo_automodel.components.models.nemotron_decision.packed import PackedRead, pack_prompts, shared_state_length
from nemo_automodel.components.models.nemotron_decision.records import encode_question
from nemo_automodel.components.models.nemotron_decision.scorer import (
    full_finetune_trainable,
    gather_head_rows,
    option_logits,
    packed_option_logits,
    require_decision_config,
)
from nemo_automodel.components.models.nemotron_decision.serving_prompt import (
    DEFAULT_STATE_END_TOKEN,
    PROMPT_FORMATS,
    DecisionContract,
    PreparedQuestion,
    readout_token_ids,
)

logger = logging.getLogger(__name__)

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
        prompt_format: str,
        state_end_token: str,
        state_end_token_id: int | None,
    ) -> None:
        """Store the checkpoint contract, the prompt format and the frozen head rows.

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
            prompt_format: ``json`` or ``json-sep`` (see ``serving_prompt.py``).
            state_end_token: The token that closes the state in ``json-sep`` prompts.
            state_end_token_id: Its vocabulary ID for ``json-sep`` prompts; ``None`` for ``json``.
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
        self.prompt_format = prompt_format
        self.state_end_token = state_end_token
        self.state_end_token_id = state_end_token_id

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
            prompt_format=self.prompt_format,
            state_end_token=self.state_end_token,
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

    def state_length(self, reads: Sequence[PreparedQuestion]) -> int:
        """``|S|`` of ``json-sep`` reads that share one state (see ``packed.shared_state_length``)."""
        if self.state_end_token_id is None:
            raise ValueError("packed reads need json-sep prompts")
        return shared_state_length([read.input_ids for read in reads], self.state_end_token_id)

    def pack(self, reads: Sequence[PreparedQuestion]) -> PackedRead:
        """The packed read of ``json-sep`` reads that share one state, in ``reads`` order (see ``packed.py``)."""
        prompts = [read.input_ids for read in reads]
        return pack_prompts(prompts, state_length=self.state_length(reads), mask_token_id=self.mask_token_id)

    def packed_logits(self, reads: Sequence[PreparedQuestion]) -> list[torch.Tensor]:
        """Option logits of the questions of one packed read.

        Returns:
            One fp32 tensor of shape ``[options]`` per read, in ``reads`` order, each in its read's prompt order.
        """
        return packed_option_logits(
            self.model,
            self.pack(reads),
            [read.code_token_ids for read in reads],
            rows=self.head_rows,
            device=self.device,
        )

    def read_layout(self, *, packed_read: bool) -> ReadLayout | None:
        """The ``read_layout`` block of ``json-sep`` stages and their exports; ``None`` for ``json`` prompts.

        Args:
            packed_read: The default read of the exported checkpoint (``True``: packed; ``False``: one question per
                read).
        """
        if self.state_end_token_id is None:
            return None
        return read_layout_block(
            packed_read=packed_read,
            prompt_format=self.prompt_format,
            state_end_token=self.state_end_token,
            state_end_token_id=self.state_end_token_id,
            mask_token=self.tokenizer.convert_ids_to_tokens(self.mask_token_id),
            mask_token_id=self.mask_token_id,
        )

    def identity(self) -> dict[str, Any]:
        """Stage fields that pin the readout contract (unchanged from the recipe's original identity).

        A ``json-sep`` prompt adds its prompt format and state-end token. The read (packed or one question per read)
        is not part of the identity, so a packed stage also loads for single reads; ``json`` prompts add no keys.
        """
        identity = {
            "format": STAGE_FORMAT,
            "mask_token_id": self.mask_token_id,
            "readout_token_ids_sha256": hashlib.sha256(json.dumps(list(self.token_ids)).encode()).hexdigest(),
            "decision_contract_sha256": self.contract.sha256,
        }
        if self.prompt_format != "json":
            identity["prompt_format"] = self.prompt_format
            identity["state_end_token_id"] = self.state_end_token_id
        return identity


@dataclass
class NemotronDecisionReaderConfig(DecisionReaderConfig[PreparedQuestion]):
    """Read Nemotron 3.5 Decision checkpoints; the recipe's default ``reader``.

    Attributes:
        prompt_format: ``json`` (the checkpoint's prompt) or ``json-sep`` (the state closed by the state-end token,
            as packed reads need); see ``serving_prompt.py``.
        state_end_token: The state-end token of ``json-sep`` prompts. ``None`` takes the checkpoint's: its
            ``decision.json`` separator, else the ``read_layout.state_end_token`` of its configuration, else
            ``<SPECIAL_101>``.
    """

    prompt_format: str = "json"
    state_end_token: str | None = None

    def prepare(self, model_path: str, revision: str | None) -> None:
        """Reject a checkpoint or prompt format this reader cannot train, before its weights load.

        Rejects an unknown prompt format, an unsupported architecture or declared read layout, a checkpoint without a
        decision contract, and a contract whose readout token is not the model config's mask token.
        """
        if self.prompt_format not in PROMPT_FORMATS:
            raise ValueError(f"data.prompt_format must be one of {PROMPT_FORMATS}, got {self.prompt_format!r}")
        config = AutoConfig.from_pretrained(model_path, revision=revision)
        require_decision_config(config)
        DecisionContract.from_pretrained(model_path, revision=revision).check_readout(int(config.mask_token_id))
        declared_format = getattr(config, "prompt_format", None)
        if declared_format is not None and declared_format != self.prompt_format:
            logger.warning(
                "the checkpoint declares prompt_format=%r but data.prompt_format=%r",
                declared_format,
                self.prompt_format,
            )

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
        state_end_token, state_end_token_id = self.state_end_token or DEFAULT_STATE_END_TOKEN, None
        if self.prompt_format == "json-sep":
            if self.state_end_token is not None:
                state_end_token = self.state_end_token
            elif contract.state_end_token_id is not None:
                state_end_token = tokenizer.convert_ids_to_tokens(contract.state_end_token_id)
            else:
                declared_layout = getattr(native.config, "read_layout", None) or {}
                state_end_token = declared_layout.get("state_end_token") or DEFAULT_STATE_END_TOKEN
            if state_end_token not in tokenizer.added_tokens_encoder:
                raise ValueError(f"the tokenizer has no {state_end_token!r} token for json-sep prompts")
            state_end_token_id = int(tokenizer.convert_tokens_to_ids(state_end_token))
            if contract.state_end_token_id not in (None, state_end_token_id):
                raise ValueError(
                    f"data.state_end_token {state_end_token!r} is not the checkpoint's state_end_token_id "
                    f"{contract.state_end_token_id}"
                )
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
            prompt_format=self.prompt_format,
            state_end_token=state_end_token,
            state_end_token_id=state_end_token_id,
        )
