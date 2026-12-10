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

"""Model-owned reads for decision post-training.

The decision recipe reads every question of a SystemOne record on its own. A ``DecisionReader`` owns the two
model-specific steps of a read: encoding one question as model input, and returning that question's option logits.
``DecisionReaderConfig`` is the YAML ``reader:`` block; the recipe calls ``prepare`` before it loads the model and
``build`` after.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import torch
from torch import nn
from transformers import PreTrainedTokenizerBase


@dataclass(frozen=True)
class DecisionRead:
    """One question encoded for a model.

    Attributes:
        question_id: Key of the question in its record.
        labels: Option IDs in the order of the model's logits.
    """

    question_id: str
    labels: tuple[str, ...]


ReadT = TypeVar("ReadT", bound=DecisionRead)


class DecisionReader(ABC, Generic[ReadT]):
    """Encodes questions for one model and scores them (see the module docstring).

    Attributes:
        max_input_tokens: Longest read the checkpoint accepts.
    """

    max_input_tokens: int

    @abstractmethod
    def encode(self, record: dict[str, Any], question_id: str, *, shuffle_seed: int | None = None) -> ReadT | None:
        """Encode one question of a validated SystemOne record.

        Args:
            record: Validated SystemOne record that holds the question.
            question_id: Key of the question in ``record["questions"]``.
            shuffle_seed: Option-shuffle seed, or ``None`` for the model's own option order.

        Returns:
            The read, or ``None`` when this model cannot read the question; the recipe counts those as skipped.
        """

    @abstractmethod
    def logits(self, read: ReadT) -> torch.Tensor:
        """Score one read.

        Args:
            read: A read returned by ``encode``.

        Returns:
            fp32 tensor of shape ``[options]`` in ``read.labels`` order.
        """

    @abstractmethod
    def identity(self) -> dict[str, Any]:
        """Model-specific stage fields; the recipe refuses to load a stage whose identity differs."""


@dataclass
class DecisionReaderConfig(ABC, Generic[ReadT]):
    """YAML ``reader:`` block of the decision recipe."""

    @abstractmethod
    def prepare(self, model_path: str, revision: str | None) -> None:
        """Run the checks and setup that must happen before the model is loaded.

        Args:
            model_path: Checkpoint directory or Hub ID.
            revision: Checkpoint revision, or ``None``.
        """

    def build(
        self,
        model: nn.Module,
        tokenizer: PreTrainedTokenizerBase,
        *,
        model_path: str,
        revision: str | None,
        max_tokens: int,
        peft: bool,
        device: torch.device,
    ) -> DecisionReader[ReadT]:
        """Check the checkpoint contract, set the trainable parameters, and return the reader.

        Args:
            model: The model as the recipe runs it (DDP or FSDP2); reads run their forward through it.
            tokenizer: Tokenizer of the checkpoint.
            model_path: Checkpoint directory or Hub ID.
            revision: Checkpoint revision, or ``None``.
            max_tokens: Longest read to accept (``data.max_tokens``).
            peft: Whether a PEFT adapter is configured.
            device: Device of the reads.

        Returns:
            The reader.

        Raises:
            ValueError: If ``max_tokens`` exceeds the checkpoint's read limit, or the checkpoint or configuration is
                outside the reader's contract.
        """
        reader = self._build(
            model,
            tokenizer,
            model_path=model_path,
            revision=revision,
            max_tokens=max_tokens,
            peft=peft,
            device=device,
        )
        if not 0 < max_tokens <= reader.max_input_tokens:
            raise ValueError(f"data.max_tokens must be in [1, {reader.max_input_tokens}] (the checkpoint's read limit)")
        return reader

    @abstractmethod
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
    ) -> DecisionReader[ReadT]:
        """Model-specific part of ``build`` (same arguments)."""
