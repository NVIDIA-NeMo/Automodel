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
#
# Provenance: fixtures/attention_masks.npz holds masks produced by the original code of large-flow-lms
# (https://github.com/lafa-gh/large-flow-lms) at commit 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0:
# src/lafa/attention.py create_packed_attention_mask (grid.*) and src/lafa/flow_model.py
# FlowModelWrapper._prepare_flow_input (split.*). fixtures/reference.npz holds the mask the original fed its backbone in
# one training forward. Both were written by nemo_fixtures/generate_reference.py of
# https://github.com/pyther-hub/large-flow-lms, branch nemo-fixture-generator (it imports the original code);
# attention_masks.json and reference.json record its settings and versions.

"""Lafa's packed ``[clean | noisy]`` attention mask, compared entry by entry with the original's masks."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from nemo_automodel.components.models.lafa.attention_mask import create_lafa_packed_attention_mask

pytestmark = pytest.mark.cpu_only

FIXTURES = Path(__file__).with_name("fixtures")
MASKS = np.load(FIXTURES / "attention_masks.npz", allow_pickle=False)
MASK_METADATA = json.loads((FIXTURES / "attention_masks.json").read_text())
REFERENCE = np.load(FIXTURES / "reference.npz", allow_pickle=False)
GRID = sorted(name for name in MASKS.files if name.startswith("grid."))
SPLITS = sorted(MASK_METADATA["splits"])


def _allowed(seq_len: int, block_size: int) -> np.ndarray:
    mask = create_lafa_packed_attention_mask(seq_len, block_size)
    return (mask == 0)[0, 0].numpy()


def test_matches_reference_forward_mask():
    expected = torch.from_numpy(REFERENCE["attention_mask"])

    mask = create_lafa_packed_attention_mask(16, 4)

    assert mask.shape == expected.shape == (1, 1, 32, 32)
    assert torch.equal(mask, expected)


@pytest.mark.parametrize("name", GRID)
def test_matches_original_for_lengths_and_block_sizes(name):
    _, length, block_size = name.split(".")
    seq_len, block = int(length.removeprefix("L")), int(block_size.removeprefix("B"))

    np.testing.assert_array_equal(_allowed(seq_len, block), MASKS[name])


@pytest.mark.parametrize("name", SPLITS)
def test_matches_original_for_prompt_answer_splits(name):
    split = MASK_METADATA["splits"][name]

    np.testing.assert_array_equal(_allowed(split["seq_len"], split["block_size"]), MASKS[f"split.{name}"])


def test_rules_on_a_small_example():
    # L=5, block size 2: blocks {0, 1}, {2, 3} and a shorter last block {4}. Rows are queries, columns keys,
    # each ordered clean 0-4 then noisy 0-4.
    expected = np.array(
        [
            # clean keys | noisy keys
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # clean 0: causal
            [1, 1, 0, 0, 0, 0, 0, 0, 0, 0],  # clean 1
            [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],  # clean 2
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],  # clean 3
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],  # clean 4
            [0, 0, 0, 0, 0, 1, 1, 0, 0, 0],  # noisy 0: no clean prefix, its own block
            [0, 0, 0, 0, 0, 1, 1, 0, 0, 0],  # noisy 1
            [1, 1, 0, 0, 0, 0, 0, 1, 1, 0],  # noisy 2: clean block 0, its own block
            [1, 1, 0, 0, 0, 0, 0, 1, 1, 0],  # noisy 3
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 1],  # noisy 4: clean blocks 0-1, its own (short) block
        ],
        dtype=bool,
    )

    np.testing.assert_array_equal(_allowed(5, 2), expected)


def test_dtype_and_values():
    mask = create_lafa_packed_attention_mask(13, 4, dtype=torch.bfloat16)

    assert mask.dtype == torch.bfloat16
    assert bool(((mask == 0) | (mask == float("-inf"))).all())
    assert bool((mask == 0).any(dim=-1).all()), "a query row with no visible key gives NaN attention"


@pytest.mark.parametrize(("seq_len", "block_size"), [(16, 0), (0, 4)], ids=["zero-block-size", "zero-length"])
def test_invalid_sizes_are_rejected(seq_len, block_size):
    with pytest.raises(ValueError, match="at least 1"):
        create_lafa_packed_attention_mask(seq_len, block_size)
