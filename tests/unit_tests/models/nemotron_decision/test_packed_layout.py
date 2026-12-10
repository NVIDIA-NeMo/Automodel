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

"""Packed (state-blind) layout: rendering, block mask, restarted positions, per-question readout."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import PreTrainedTokenizerFast

from nemo_automodel.components.models.nemotron_decision.packed_layout import (
    build_packed_read,
    packed_option_logits,
    state_prefix_ids,
)
from nemo_automodel.components.models.nemotron_decision.serving_prompt import DecisionContract, prepare_question
from tests.unit_tests.models.nemotron_decision.char_tokenizer import (
    MASK,
    SEPARATOR,
    SEPARATOR_TEMPLATE,
    char_tokenizer,
    write_contract,
)

STATE = {"ticket": "refund"}
CHOICE = {
    "type": "choice",
    "instructions": "Which team should handle this ticket?",
    "criteria": {"operations": "Outages and incidents", "billing": "Payments and refunds"},
}
NOUL = {"type": "noul", "instructions": "Is a refund due?"}


@pytest.fixture(scope="module")
def tok():
    return char_tokenizer()


@pytest.fixture()
def contract(tmp_path: Path):
    tok = char_tokenizer()
    return DecisionContract.from_pretrained(
        write_contract(
            tmp_path / "ckpt",
            template=SEPARATOR_TEMPLATE,
            state_end_token_id=tok.convert_tokens_to_ids(SEPARATOR),
        )
    )


def _packed(tok: PreTrainedTokenizerFast, contract: DecisionContract, questions: dict):
    mask_id = tok.convert_tokens_to_ids(MASK)
    prefix = state_prefix_ids(tok, contract, STATE, mask_token_id=mask_id)
    prepared = [
        prepare_question(tok, contract, STATE, qid, question, mask_token_id=mask_id)
        for qid, question in questions.items()
    ]
    return build_packed_read(prepared, state_prefix_length=len(prefix), mask_token_id=mask_id, max_tokens=131072)


def test_state_is_rendered_once_and_every_question_gets_a_mask(tok, contract):
    read = _packed(tok, contract, {"q1": CHOICE, "q2": NOUL})
    prefix_len = read.state_length
    assert read.input_ids[:prefix_len] == read.questions[0].input_ids[:prefix_len]
    assert read.input_ids.count(tok.convert_tokens_to_ids(MASK)) == 2
    assert len(read.mask_positions) == 2
    for question, position in zip(read.questions, read.mask_positions):
        assert read.input_ids[position] == tok.convert_tokens_to_ids(MASK)
        body = read.input_ids[prefix_len:position] if question is read.questions[0] else None
        assert body is None or tuple(body) == question.input_ids[prefix_len:]


def test_block_mask_and_restarted_positions(tok, contract):
    read = _packed(tok, contract, {"q1": CHOICE, "q2": NOUL})
    state = read.state_length
    first_mask = read.mask_positions[0]
    # State rows attend only to the state.
    assert not read.attention_mask[:state, state:].any()
    # The first question attends to the state and itself, never to the second question.
    assert read.attention_mask[first_mask, : first_mask + 1].all()
    assert not read.attention_mask[first_mask, first_mask + 1 :].any()
    # Positions restart after the state for the second question.
    second_start = first_mask + 1
    assert read.position_ids[second_start] == state
    assert read.position_ids[read.mask_positions[1]] == state + (read.mask_positions[1] - second_start)


def test_mismatched_state_prefix_is_rejected(tok, contract):
    mask_id = tok.convert_tokens_to_ids(MASK)
    one = prepare_question(tok, contract, STATE, "q1", CHOICE, mask_token_id=mask_id)
    other = prepare_question(tok, contract, {"ticket": "other"}, "q2", NOUL, mask_token_id=mask_id)
    prefix = state_prefix_ids(tok, contract, STATE, mask_token_id=mask_id)
    with pytest.raises(ValueError, match="state prefix"):
        build_packed_read([one, other], state_prefix_length=len(prefix), mask_token_id=mask_id, max_tokens=131072)


class _StubModel(torch.nn.Module):
    """Backbone stub: hidden row of a position is its float index, repeated."""

    def forward(self, *, input_ids, attention_mask, position_ids, **kwargs):
        length = input_ids.shape[1]
        assert attention_mask.dtype == torch.bool and attention_mask.shape == (1, 1, length, length)
        length = input_ids.shape[1]
        hidden = torch.arange(length, dtype=torch.float32).reshape(1, length, 1).expand(1, length, 2).clone()
        return type("Out", (), {"last_hidden_state": hidden})()


def test_packed_option_logits_reads_every_mask(tok, contract):
    read = _packed(tok, contract, {"q1": CHOICE, "q2": NOUL})
    rows = {token: torch.tensor([1.0, 0.0]) for token in read.questions[0].code_token_ids}
    rows.update({token: torch.tensor([0.0, 1.0]) for token in read.questions[1].code_token_ids})
    logits = packed_option_logits(_StubModel(), read, rows=rows, device=torch.device("cpu"))
    assert len(logits) == 2
    assert logits[0].tolist() == [float(read.mask_positions[0])] * len(read.questions[0].code_token_ids)
    assert logits[1].tolist() == [float(read.mask_positions[1])] * len(read.questions[1].code_token_ids)
