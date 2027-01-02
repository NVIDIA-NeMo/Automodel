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

"""``PipelineCausalLMLoss`` accepts three last-stage output forms.

``output`` is bare hidden states, a Hugging Face model output, or the MTP tuple
``(logits, *mtp_per_depth_h[, seq_idx])`` whose optional tail is an ``[B, S]``
int32 tensor. ``_extract_seq_idx_tail`` strips that tail and must leave every
other form untouched; these tests pin that contract, which the ``output``
annotations now state.
"""

import torch
from transformers.utils import ModelOutput

from nemo_automodel.components.loss.mtp import PipelineCausalLMLoss

_B, _S, _H = 2, 4, 8


def test_int32_tail_of_an_mtp_tuple_is_split_from_the_outputs():
    logits = torch.zeros(_B, _S, _H)
    mtp_hidden = torch.zeros(_B, _S, _H)
    seq_idx = torch.zeros(_B, _S, dtype=torch.int32)

    tail, rest = PipelineCausalLMLoss._extract_seq_idx_tail((logits, mtp_hidden, seq_idx))

    assert tail is seq_idx
    assert isinstance(rest, tuple) and len(rest) == 2
    assert rest[0] is logits and rest[1] is mtp_hidden


def test_an_mtp_tuple_without_an_int32_tail_is_returned_whole():
    logits = torch.zeros(_B, _S, _H)
    mtp_hidden = torch.zeros(_B, _S, _H)
    output = (logits, mtp_hidden)

    tail, rest = PipelineCausalLMLoss._extract_seq_idx_tail(output)

    assert tail is None
    assert rest is output


def test_only_an_int32_matrix_counts_as_the_tail():
    logits = torch.zeros(_B, _S, _H)
    for not_a_tail in (
        torch.zeros(_B, _S, dtype=torch.int64),  # token ids, not document ids
        torch.zeros(_B, _S, _H, dtype=torch.int32),  # wrong rank
    ):
        output = (logits, not_a_tail)

        tail, rest = PipelineCausalLMLoss._extract_seq_idx_tail(output)

        assert tail is None
        assert rest is output


def test_hidden_states_and_model_outputs_pass_through():
    hidden = torch.zeros(_B, _S, _H)
    model_output = ModelOutput(logits=torch.zeros(_B, _S, _H))

    for output in (hidden, model_output):
        tail, rest = PipelineCausalLMLoss._extract_seq_idx_tail(output)

        assert tail is None
        assert rest is output
