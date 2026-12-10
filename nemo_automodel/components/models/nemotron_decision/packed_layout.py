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

"""The packed (state-blind) layout of a Nemotron Decision record: state once, every question with its own mask.

Separator-trained checkpoints after the released one are trained and served always packed:

* one sequence per state; the state is closed by the separator token (``state_end_token_id``), then every
  question of the record follows with its own mask token;
* the state attends only to itself; each question attends to the state and to itself, never to other questions;
* question positions restart after the state, so a question gets the same inputs at any question count and the
  state is computed once;
* the head is read at every mask token and the loss is computed per question.

This module builds that layout from the per-question prompts ``prepare_question`` already renders: for a
separator contract a prepared prompt is ``state_ids + [separator] + question_body`` (mask excluded), and the
state prefix is identical for every question of a record, which ``build_packed_read`` asserts rather than
assumes. The single-question read is untouched; packed reads are built only when a caller opts in.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import torch
from torch import nn

from nemo_automodel.components.models.nemotron_decision.serving_prompt import (
    DecisionContract,
    JsonValue,
    PreparedQuestion,
    render_decision_ids,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


@dataclass(frozen=True)
class PackedRead:
    """One record in the packed layout, with the per-pair attention mask the encoder must apply.

    Attributes:
        questions: The record's prepared questions, in record order.
        input_ids: State prefix, then each question body followed by its mask token.
        position_ids: State positions ``0..S-1``; every question restarts at ``S``.
        attention_mask: Bool tensor ``[sequence, sequence]``; entry ``[i, j]`` is True when position ``i`` may
            attend to position ``j`` (same segment, or ``j`` in the state segment).
        mask_positions: Absolute index of each question's mask token, in question order.
        state_length: Length of the state prefix, separator included.
    """

    questions: tuple[PreparedQuestion, ...]
    input_ids: tuple[int, ...]
    position_ids: tuple[int, ...]
    attention_mask: torch.Tensor
    mask_positions: tuple[int, ...]
    state_length: int


def state_prefix_ids(
    tokenizer: PreTrainedTokenizerBase, contract: DecisionContract, state: JsonValue, *, mask_token_id: int
) -> tuple[int, ...]:
    """Token ids of ``state_ids + [separator]`` for ``state`` under a separator contract.

    Raises:
        ValueError: If the contract has no state separator, or the rendered state part already contains the
            separator or the mask token.
    """
    separator = contract.state_end_token_id
    if separator is None:
        raise ValueError("the packed layout needs a checkpoint with state_end_token_id (a separator contract)")
    state_content = json.dumps({"state": state}, ensure_ascii=False, allow_nan=False)[:-1]
    state_ids = render_decision_ids(tokenizer, contract.template, state_content, decision_part="state")
    if separator in state_ids or mask_token_id in state_ids:
        raise ValueError("the state part of the decision template must render without the separator or mask token")
    return tuple(int(t) for t in (*state_ids, separator))


def build_packed_read(
    questions: Sequence[PreparedQuestion],
    *,
    state_prefix_length: int,
    mask_token_id: int,
    max_tokens: int,
) -> PackedRead:
    """Assemble one record's prepared questions into a packed read.

    Args:
        questions: Every readable question of one record, prepared with the same contract and state.
        state_prefix_length: Length of ``state_ids + [separator]`` (see ``state_prefix_ids``).
        mask_token_id: The checkpoint's mask token, appended after each question body.
        max_tokens: Longest read to accept, packed masks included.

    Returns:
        The packed read.

    Raises:
        ValueError: If there are no questions, the state prefixes differ, a prompt contains the mask token, a
            question body is empty, or the packed read is longer than ``max_tokens``.
    """
    if not questions:
        raise ValueError("a packed read needs at least one question")
    prefix = questions[0].input_ids[:state_prefix_length]
    if len(prefix) != state_prefix_length:
        raise ValueError("a prepared prompt is shorter than the state prefix")
    bodies = []
    for question in questions:
        if question.input_ids[:state_prefix_length] != prefix:
            raise ValueError(f"question {question.question_id!r} does not share the record's state prefix")
        if mask_token_id in question.input_ids:
            raise ValueError(f"question {question.question_id!r} prompt contains the mask token")
        body = question.input_ids[state_prefix_length:]
        if not body:
            raise ValueError(f"question {question.question_id!r} has an empty question body")
        bodies.append(body)
    lengths = [len(body) + 1 for body in bodies]
    total = state_prefix_length + sum(lengths)
    if total > max_tokens:
        raise ValueError(f"packed read of {total} tokens exceeds max_tokens={max_tokens}")
    input_ids: list[int] = list(prefix)
    mask_positions: list[int] = []
    for body in bodies:
        input_ids.extend(body)
        input_ids.append(mask_token_id)
        mask_positions.append(len(input_ids) - 1)
    segments = [0] * state_prefix_length
    for index, length in enumerate(lengths):
        segments.extend([index + 1] * length)
    segment = torch.tensor(segments, dtype=torch.long)
    attention_mask = (segment.unsqueeze(0) == segment.unsqueeze(1)) | (segment.unsqueeze(0) == 0)
    position_ids: list[int] = list(range(state_prefix_length))
    for length in lengths:
        position_ids.extend(state_prefix_length + offset for offset in range(length))
    return PackedRead(
        questions=tuple(questions),
        input_ids=tuple(input_ids),
        position_ids=tuple(position_ids),
        attention_mask=attention_mask,
        mask_positions=tuple(mask_positions),
        state_length=state_prefix_length,
    )


def packed_option_logits(
    model: nn.Module,
    read: PackedRead,
    *,
    rows: dict[int, torch.Tensor],
    device: torch.device,
) -> list[torch.Tensor]:
    """Option logits of every question of a packed read: one forward, the head read at every mask.

    The block mask goes to the model as a prepared 4D ``attention_mask`` of shape
    ``[1, 1, sequence, sequence]`` (bool, True where a position may attend). The pinned Transformers'
    ``create_bidirectional_mask`` returns a 4D mask unchanged, and SDPA applies it as given, so the
    encoder uses this pair mask instead of building one from a 2D padding mask; the single-question
    path, which passes no 4D mask, is unaffected. Eager attention would add the bool mask to the
    scores and mask nothing, so callers must run SDPA (the recipe refuses anything else at setup).

    Args:
        model: Backbone returning the last hidden state (``output_last_hidden_states_only=True``).
        read: The packed read to score.
        rows: Frozen head rows by vocabulary id, each of shape ``[hidden]``.
        device: Device of the token ids.

    Returns:
        One fp32 tensor of shape ``[options]`` per question, in question order.
    """
    ids = torch.tensor([read.input_ids], dtype=torch.long, device=device)
    positions = torch.tensor([read.position_ids], dtype=torch.long, device=device)
    pair_mask = read.attention_mask.to(device).reshape(1, 1, len(read.input_ids), len(read.input_ids))
    output = model(
        input_ids=ids,
        attention_mask=pair_mask,
        position_ids=positions,
        output_last_hidden_states_only=True,
        use_cache=False,
    )
    hidden = output.last_hidden_state
    logits = []
    for question, position in zip(read.questions, read.mask_positions):
        last = hidden[0, position]
        weight = torch.stack([rows[int(token)] for token in question.code_token_ids]).to(
            device=last.device, dtype=last.dtype
        )
        logits.append((weight @ last).float())
    return logits
