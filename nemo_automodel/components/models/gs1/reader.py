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

"""GS1 decision reads: the checkpoint's own compiler, one question per read, the native decision head."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, cast

import torch
from pydantic import BaseModel
from torch import nn
from transformers import PreTrainedTokenizerBase

from nemo_automodel.components.checkpoint.utils import unwrap_ddp_model
from nemo_automodel.components.models.common.decision_reader import DecisionRead, DecisionReader, DecisionReaderConfig
from nemo_automodel.components.models.gs1.compat import ensure_gs1_transformers_compat
from nemo_automodel.shared.import_utils import safe_import

STAGE_FORMAT = "gs1-decision-stage-v1"


class GS1Branch(Protocol):
    """Compiler metadata consumed by ``GS1Model.forward`` and its readout."""

    suffix: tuple[int, ...]
    token_roles: tuple[str, ...]
    candidates: tuple[str, ...]
    decision_position: int
    option_spans: tuple[tuple[int, int], ...]
    option_starts: tuple[int, ...]
    question_end_position: int
    question_start_position: int
    question_span: tuple[int, int]
    state_evidence_start: int
    visual_inputs: dict[str, Any] | None  # processor outputs (``pixel_values``, ...) of an image state


class GS1CompiledRequest(Protocol):
    """Compiled shared state and native decision branches."""

    state: tuple[int, ...]
    branches: tuple[GS1Branch, ...]


class GS1Compiler(Protocol):
    """Public compiler interface exposed by GS1 checkpoints."""

    def compile(self, request: BaseModel) -> GS1CompiledRequest: ...


class GS1DecisionModel(Protocol):
    """Native checkpoint methods needed to build the reader."""

    def decision_compiler(self, tokenizer: PreTrainedTokenizerBase, *, max_context: int) -> GS1Compiler: ...


@dataclass(frozen=True)
class GS1Read(DecisionRead):
    """One compiled question: the shared state followed by the question's branch, unpadded.

    Attributes:
        input_ids: State tokens followed by the branch suffix.
        branch: The compiler's branch of the question; ``labels`` is its ``candidates``.
        state_length: Number of state tokens at the start of ``input_ids``.
    """

    input_ids: tuple[int, ...]
    branch: GS1Branch
    state_length: int


class GS1DecisionReader(DecisionReader[GS1Read]):
    """Reads questions through a GS1 checkpoint's own request schema, compiler and decision head."""

    def __init__(
        self,
        model: nn.Module,
        compiler: GS1Compiler,
        request_type: type[BaseModel],
        *,
        model_id: str,
        max_input_tokens: int,
        device: torch.device,
    ) -> None:
        """Store the checkpoint's compiler and request schema.

        Args:
            model: The model as the recipe runs it; reads run their forward through it.
            compiler: The checkpoint's compiler, limited to the recipe's ``data.max_tokens``.
            request_type: The checkpoint's ``schema.DecisionRequest``.
            model_id: Model name written into each request.
            max_input_tokens: The checkpoint's read limit (``inference_limits.max_context``).
            device: Device of the reads.
        """
        self.model = model
        self.compiler = compiler
        self.request_type = request_type
        self.model_id = model_id
        self.max_input_tokens = max_input_tokens
        self.device = device

    def encode(self, record: dict[str, Any], question_id: str, *, shuffle_seed: int | None = None) -> GS1Read | None:
        """Compile one question with the record's state (see ``DecisionReader.encode``).

        Returns ``None`` for requests the checkpoint's schema or compiler rejects (including reads longer than
        ``data.max_tokens``; the compiler never truncates), for branches that need visual inputs (this reader passes
        token IDs only) and for questions with fewer than two candidates.

        Raises:
            ValueError: If ``shuffle_seed`` is set: the compiler fixes the candidate order.
        """
        if shuffle_seed is not None:
            raise ValueError("GS1 reads keep the compiler's candidate order; set train.canonical_fraction: 1.0")
        try:
            request = self.request_type.model_validate(
                {
                    "model": self.model_id,
                    "state": record["state"],
                    "questions": {question_id: record["questions"][question_id]},
                }
            )
            compiled = self.compiler.compile(request)
        except ValueError:  # pydantic's ValidationError is a ValueError
            return None
        branch = compiled.branches[0]
        if branch.visual_inputs is not None or len(branch.candidates) < 2:
            return None
        return GS1Read(
            question_id=question_id,
            labels=tuple(branch.candidates),
            input_ids=(*compiled.state, *branch.suffix),
            branch=branch,
            state_length=len(compiled.state),
        )

    def logits(self, read: GS1Read) -> torch.Tensor:
        """Candidate logits of one unpadded single-branch forward, fp32 tensor of shape ``[candidates]``."""
        input_ids = torch.tensor([read.input_ids], dtype=torch.long, device=self.device)
        output = self.model(input_ids=input_ids, branch=read.branch, state_length=read.state_length)
        return output.logits.float()

    def identity(self) -> dict[str, Any]:
        """Stage fields of a GS1 stage."""
        return {"format": STAGE_FORMAT}


@dataclass
class GS1ReaderConfig(DecisionReaderConfig[GS1Read]):
    """Read GS1 checkpoints (``reader: {_target_: ...GS1ReaderConfig}``); full fine-tuning only."""

    def prepare(self, model_path: str, revision: str | None) -> None:
        """Check the checkpoint code's dependency and patch Transformers before the checkpoint code loads."""
        del revision, model_path
        available, _ = safe_import("typesafe_sdk")
        if not available:
            raise RuntimeError("GS1 checkpoint code requires typesafe-sdk==0.7.0; install it with uv")
        ensure_gs1_transformers_compat()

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
    ) -> GS1DecisionReader:
        """Build the checkpoint's compiler and load its request schema from the same code revision."""
        if peft:
            raise ValueError("GS1 post-training is full fine-tuning; set peft: null")
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        native = unwrap_ddp_model(model)
        return GS1DecisionReader(
            model,
            cast(GS1DecisionModel, native).decision_compiler(tokenizer, max_context=max_tokens),
            get_class_from_dynamic_module("schema.DecisionRequest", model_path, revision=revision),
            model_id=model_path,
            max_input_tokens=int(native.config.inference_limits["max_context"]),
            device=device,
        )
