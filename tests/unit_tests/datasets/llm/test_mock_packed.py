# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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
# ========================================================================
# test_gaussian_packer.py
# ========================================================================
import random

import numpy as np
import pytest
import torch

from nemo_automodel.components.datasets.llm import mock_packed
from nemo_automodel.components.datasets.llm.megatron.gpt_dataset import GPTDataset

# ------------------------------------------------------------------------
# System-under-test
# ------------------------------------------------------------------------
from nemo_automodel.components.datasets.llm.mock_packed import (
    build_packed_dataset,  # main API
    gen_sentence_ids,  # helper (for distribution test)
    make_vocab,  # helper
    mock_packed_thd_collater,
)
from nemo_automodel.components.datasets.mockable import MockSamples


# ------------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------------
def _check_block(example, eos_id: int):
    """Verify internal consistency of one packed block."""
    L = len(example["input_ids"])

    # 1) All sequence-like columns have same length (=block_size)
    for k in ("attention_mask", "labels", "position_ids"):
        assert len(example[k]) == L

    # 2) attention_mask is all ones, labels == input_ids
    assert all(x == 1 for x in example["attention_mask"])
    assert example["labels"] == example["input_ids"]

    # 3) position_ids reset to 0 after every <eos>
    pos = 0
    for tid, pid in zip(example["input_ids"], example["position_ids"]):
        assert pid == pos
        pos = 0 if tid == eos_id else pos + 1


# ------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 123])
def test_basic_packing(seed):
    """Dataset has correct size and every block passes consistency check."""
    NUM_BLOCKS = 4
    BLOCK_SIZE = 32
    VOCAB_SIZE = 100

    ds = build_packed_dataset(
        num_blocks=NUM_BLOCKS,
        block_size=BLOCK_SIZE,
        mean_len=10,
        std_len=3,
        seed=seed,
        vocab_size=VOCAB_SIZE,
    )

    vocab = make_vocab(VOCAB_SIZE)

    # correct number of rows
    assert len(ds) == NUM_BLOCKS

    eos_id = vocab["<eos>"]
    for ex in ds:
        # each block is exactly BLOCK_SIZE long
        assert len(ex["input_ids"]) == BLOCK_SIZE
        _check_block(ex, eos_id)


@pytest.mark.parametrize("mean_len", [20, 200])
def test_blocks_are_filled_when_sentences_do_not_fit(monkeypatch: pytest.MonkeyPatch, mean_len: int) -> None:
    """Sentences of 21 or 65 tokens never add up to 32, so the last one of each block is cut."""
    calls = 0

    def limited_gen_sentence_ids(*args: object) -> list[int]:
        nonlocal calls
        calls += 1
        assert calls <= 100, "build_packed_dataset does not finish"
        return gen_sentence_ids(*args)

    monkeypatch.setattr(mock_packed, "gen_sentence_ids", limited_gen_sentence_ids)

    ds = build_packed_dataset(num_blocks=3, block_size=32, mean_len=mean_len, std_len=0)

    assert len(ds) == 3
    for ex in ds:
        assert len(ex["input_ids"]) == 32
        _check_block(ex, eos_id=1)


def test_gaussian_length_distribution():
    """Sentence-length sampler should roughly match requested μ, σ."""
    MEAN, STD = 20, 5
    TRUNC = 64
    N = 10_000

    vocab = make_vocab(50)
    # collect raw sentence lengths (exclude the trailing <eos>)
    lengths = [len(gen_sentence_ids(vocab, MEAN, STD, TRUNC)) - 1 for _ in range(N)]

    mu_emp, sigma_emp = np.mean(lengths), np.std(lengths)

    # empirical mean / std should be close (within ≈⅓ σ)
    assert abs(mu_emp - MEAN) < STD / 3
    assert abs(sigma_emp - STD) < STD / 3


@pytest.mark.cpu_only
def test_mock_thd_documents_are_independent_of_batch_order() -> None:
    """A CP replica or a different local batch must see identical documents for each row."""
    data = GPTDataset.mocked(MockSamples(151936, 65, num_samples=2))
    rows = [data[0], data[1]]
    state = random.getstate()
    batch = mock_packed_thd_collater(rows)
    reverse = mock_packed_thd_collater(rows[::-1])
    assert random.getstate() == state
    assert batch["qkv_format"] == "thd"
    assert torch.equal(batch["seq_lens"], batch["seq_lens_padded"])
    assert (batch["seq_lens"] == -1000).any()
    for i, row in enumerate(rows):
        single = mock_packed_thd_collater([row])
        assert torch.equal(batch["input_ids"][i], row["input_ids"])
        for key in ("input_ids", "labels", "position_ids"):
            assert torch.equal(batch[key][i], single[key][0])
            assert torch.equal(batch[key][i], reverse[key][1 - i])
        lengths = [n for n in batch["seq_lens"][i].tolist() if n != -1000]
        assert lengths == single["seq_lens"][0].tolist()
        assert 2 <= len(lengths) <= 8 and min(lengths) > 0 and sum(lengths) == 64
        start = 0
        for n in lengths:
            end = start + n
            assert torch.equal(batch["position_ids"][i, start:end], torch.arange(n))
            assert torch.equal(batch["labels"][i, start : end - 1], row["input_ids"][start + 1 : end])
            assert batch["labels"][i, end - 1] == -100
            start = end
        assert all(torch.equal(tensor, data[i][key]) for key, tensor in row.items())


@pytest.mark.cpu_only
def test_mock_thd_allows_single_token_documents() -> None:
    """A singleton contributes no target, and every row needs at least one valid target."""
    row = GPTDataset.mocked(MockSamples(16, 4))[0]
    batch = mock_packed_thd_collater([row])
    assert sorted(batch["seq_lens"][0].tolist()) == [1, 2]
    assert (batch["labels"] == -100).sum() == 2
    with pytest.raises(ValueError, match="three tokens"):
        mock_packed_thd_collater([{key: tensor[:2] for key, tensor in row.items()}])
