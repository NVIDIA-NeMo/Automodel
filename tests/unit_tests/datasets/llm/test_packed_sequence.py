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

import os
import signal
import subprocess
import sys
import textwrap

import pytest
from datasets import Dataset

from nemo_automodel.components.datasets.llm.packed_sequence import pack_dataset, tokenize_dataset_parallel

pytestmark = pytest.mark.cpu_only


class _FakeTokenizingDataset:
    """Minimal map-style dataset that "tokenizes" lazily in ``__getitem__``.

    Each row is a deterministic function of the index so that both order and
    per-index content can be asserted after parallel materialization.
    """

    def __init__(self, n: int, with_loss_mask: bool = True):
        self.n = n
        self.with_loss_mask = with_loss_mask

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict:
        # Sequence protocol: raise IndexError so ``for row in ds`` terminates.
        if idx >= self.n:
            raise IndexError(idx)
        row = {"input_ids": [idx, idx + 1, idx + 2], "labels": [-100, idx + 1, idx + 2]}
        if self.with_loss_mask:
            row["loss_mask"] = [0, 1, 1]
        return row


class _RemappingDataset(_FakeTokenizingDataset):
    """``__getitem__`` returns a different index's content (skip-advance style).

    Mirrors ``ColumnMappedTextInstructionDataset``'s fallback where ``ds[i]`` may
    return a neighbouring row, so ``__getitem__`` is not the identity on ``idx``.
    Parallel materialization must still reproduce ``ds[i]`` exactly.
    """

    def __getitem__(self, idx: int) -> dict:
        if idx >= self.n:
            raise IndexError(idx)
        return super().__getitem__((idx + 1) % self.n)


@pytest.fixture
def base_dataset():
    """Sample dataset with 4 sequences of varying lengths"""
    return Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3], [4, 5, 6, 7], [8, 9], [10, 11, 12, 13, 14]],
            "labels": [[1, 2, 3], [4, 5, 6, 7], [8, 9], [10, 11, 12, 13, 14]],
        }
    )


def test_basic_packing(base_dataset):
    """Test basic packing without splitting across packs"""
    packed_ds = pack_dataset(base_dataset, split="train", packed_sequence_size=10, max_packs=None)

    assert len(packed_ds) == 2
    # Check packed_ds[0] is [1,2,3,4,5,6,7,8,9] plus [0] for padding
    assert packed_ds[0]["input_ids"] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
    # seq_lens contains only attention-participating lengths; trailing padding doesn't add a new sequence
    assert packed_ds[0]["seq_lens"] == [3, 4, 2]
    # seq_lens_padded augments the last sequence span with trailing pack padding
    assert packed_ds[0]["seq_lens_padded"] == [3, 4, 3]
    # pos_ids of the last seq continue into padded tokens.
    # See packed sequence implementation: nemo_automodel/datasets/llm/packed_sequence.py#L228-L234
    assert packed_ds[0]["position_ids"] == [0, 1, 2, 0, 1, 2, 3, 0, 1, 2]
    assert packed_ds[1]["input_ids"] == [10, 11, 12, 13, 14, 0, 0, 0, 0, 0]
    # labels are padded with CROSS_ENTROPY_IGNORE_IDX i.e -100
    assert packed_ds[1]["labels"] == [10, 11, 12, 13, 14, -100, -100, -100, -100, -100]


@pytest.mark.parametrize(
    "max_packs,expected",
    [
        (2, 2),
        (3, 3),
    ],
)
def test_packing_respects_max_packs(base_dataset, max_packs, expected):
    """Test packing with different max_packs configurations"""
    packed_ds = pack_dataset(base_dataset, split="train", packed_sequence_size=5, max_packs=max_packs)
    assert len(packed_ds) == expected


def test_loss_mask_handling():
    """Test handling of loss masks with different configurations"""
    ds_with_mask = Dataset.from_dict(
        {"input_ids": [[1, 2, 3], [4, 5, 6]], "labels": [[1, 2, 3], [4, 5, 6]], "loss_mask": [[1, 1, 0], [1, 1, 1]]}
    )

    packed_ds = pack_dataset(ds_with_mask, split="train", packed_sequence_size=5, max_packs=None)
    assert packed_ds[0]["labels"][-3:] == [-100] * 3
    assert packed_ds[0]["labels"][:2] != [-100] * 2
    assert packed_ds[1]["labels"][:3] != [-100] * 3
    assert packed_ds[1]["labels"][-2:] == [-100] * 2


def test_position_id_wrapping(base_dataset):
    """Test position ID generation with wrapping"""
    packed_ds = pack_dataset(base_dataset, split="train", packed_sequence_size=5, max_packs=None)
    assert packed_ds[0]["position_ids"] == [0, 1, 2, 3, 4]


def test_exact_fit():
    """Test sequence that exactly fills pack size"""
    exact_fit_ds = Dataset.from_dict({"input_ids": [[1, 2, 3, 4, 5]], "labels": [[1, 2, 3, 4, 5]]})

    packed_ds = pack_dataset(exact_fit_ds, split="train", packed_sequence_size=5, max_packs=None)
    assert len(packed_ds) == 1
    assert packed_ds[0]["input_ids"] == [1, 2, 3, 4, 5]


def test_error_on_oversized_sequence():
    """Test error when sequence is too long and split disabled"""
    oversized_ds = Dataset.from_dict({"input_ids": [[1, 2, 3, 4, 5, 6]], "labels": [[1, 2, 3, 4, 5, 6]]})

    with pytest.raises(ValueError):
        pack_dataset(oversized_ds, split="train", packed_sequence_size=5, max_packs=None, drop_long_samples=False)


def test_seq_lens_padded():
    """
    Test seq_lens_padded is automatically generated from seq_lens.

    When packing sequences, seq_lens contains the actual sequence lengths,
    and seq_lens_padded adds pack-level padding to the last sequence.

    Example: sequences [3, 2, 4] tokens that pack to size 13
    - seq_lens: [3, 2, 4] (actual sequence lengths, sum = 9)
    - seq_lens_padded: [3, 2, 8] (last sequence includes 4 padding tokens to reach size 13)
    """
    # Dataset with sequences of varying lengths
    ds = Dataset.from_dict(
        {
            "input_ids": [
                [1, 2, 3],  # 3 tokens
                [4, 5],  # 2 tokens
                [6, 7, 8, 9],  # 4 tokens
            ],
            "labels": [[1, 2, 3], [4, 5], [6, 7, 8, 9]],
        }
    )

    packed_ds = pack_dataset(
        ds,
        split="train",
        packed_sequence_size=13,
        max_packs=None,
        padding_idx=0,
    )

    assert len(packed_ds) == 1
    # Verify seq_lens (actual sequence lengths: 3 + 2 + 4 = 9 tokens)
    import torch

    seq_lens = packed_ds[0]["seq_lens"]
    if isinstance(seq_lens, torch.Tensor):
        seq_lens = seq_lens.tolist()
    assert seq_lens == [3, 2, 4]

    # Verify seq_lens_padded (last sequence includes padding: 3 + 2 + 8 = 13 tokens)
    assert "seq_lens_padded" in packed_ds[0]
    seq_lens_padded = packed_ds[0]["seq_lens_padded"]
    if isinstance(seq_lens_padded, torch.Tensor):
        seq_lens_padded = seq_lens_padded.tolist()
    assert seq_lens_padded == [3, 2, 8]  # Last element is 4 + 4 padding

    # Verify all tokens are packed correctly with padding
    input_ids = packed_ds[0]["input_ids"]
    if isinstance(input_ids, torch.Tensor):
        input_ids = input_ids.tolist()
    assert input_ids == [1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0, 0, 0]


def test_seq_lens_padded_multiple_packs():
    """Test seq_lens_padded across multiple packs"""
    ds = Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3], [4, 5, 6, 7, 8]],
            "labels": [[1, 2, 3], [4, 5, 6, 7, 8]],
        }
    )

    packed_ds = pack_dataset(
        ds,
        split="train",
        packed_sequence_size=7,
        max_packs=None,
        padding_idx=0,
    )

    # First pack should have seq_lens and seq_lens_padded
    assert "seq_lens_padded" in packed_ds[0]
    # Second pack should also have seq_lens_padded
    assert "seq_lens_padded" in packed_ds[1]

    import torch

    # Check that seq_lens_padded is correct for both packs
    seq_lens_padded_0 = packed_ds[0]["seq_lens_padded"]
    if isinstance(seq_lens_padded_0, torch.Tensor):
        seq_lens_padded_0 = seq_lens_padded_0.tolist()

    seq_lens_padded_1 = packed_ds[1]["seq_lens_padded"]
    if isinstance(seq_lens_padded_1, torch.Tensor):
        seq_lens_padded_1 = seq_lens_padded_1.tolist()

    # First pack should have sequences with padding
    # Second pack should have sequences with padding
    assert len(seq_lens_padded_0) > 0
    assert len(seq_lens_padded_1) > 0


def test_seq_lens_padded_always_present(base_dataset):
    """seq_lens_padded is always generated and present in outputs"""
    packed_ds = pack_dataset(
        base_dataset,
        split="train",
        packed_sequence_size=10,
        max_packs=None,
    )

    # Verify seq_lens_padded is in output
    assert "seq_lens_padded" in packed_ds[0]
    assert "seq_lens_padded" in packed_ds[1]

    import torch

    # Verify seq_lens vs seq_lens_padded for each pack
    for i in range(len(packed_ds)):
        seq_lens = packed_ds[i]["seq_lens"]
        seq_lens_padded = packed_ds[i]["seq_lens_padded"]

        if isinstance(seq_lens, torch.Tensor):
            seq_lens = seq_lens.tolist()
        if isinstance(seq_lens_padded, torch.Tensor):
            seq_lens_padded = seq_lens_padded.tolist()

        # seq_lens and seq_lens_padded should have the same length
        assert len(seq_lens) == len(seq_lens_padded)

        # The last element of seq_lens_padded should be >= the last element of seq_lens
        # (includes padding)
        assert seq_lens_padded[-1] >= seq_lens[-1]

        # All non-last elements should be the same
        assert seq_lens[:-1] == seq_lens_padded[:-1]


def test_seq_lens_padded_exact_fit():
    """Test seq_lens_padded when sequences exactly fit the pack size (no padding needed)"""
    exact_fit_ds = Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3], [4, 5]],  # Total = 5 tokens
            "labels": [[1, 2, 3], [4, 5]],
        }
    )

    packed_ds = pack_dataset(
        exact_fit_ds,
        split="train",
        packed_sequence_size=5,
        max_packs=None,
    )

    assert len(packed_ds) == 1
    import torch

    seq_lens = packed_ds[0]["seq_lens"]
    seq_lens_padded = packed_ds[0]["seq_lens_padded"]

    if isinstance(seq_lens, torch.Tensor):
        seq_lens = seq_lens.tolist()
    if isinstance(seq_lens_padded, torch.Tensor):
        seq_lens_padded = seq_lens_padded.tolist()

    # When no padding is needed, seq_lens and seq_lens_padded should be identical
    assert seq_lens == [3, 2]
    assert seq_lens_padded == [3, 2]


def test_seq_lens_padded_multiple_packs():
    """Test seq_lens_padded across multiple packs"""
    ds = Dataset.from_dict(
        {
            "input_ids": [[1, 2], [3, 4], [5, 6], [7, 8]],
            "labels": [[1, 2], [3, 4], [5, 6], [7, 8]],
        }
    )

    packed_ds = pack_dataset(
        ds,
        split="train",
        packed_sequence_size=5,
        max_packs=None,
    )

    # Should create 2 packs: [1,2,3,4,0] and [5,6,7,8,0]
    assert len(packed_ds) == 2

    import torch

    # Check first pack
    seq_lens_0 = packed_ds[0]["seq_lens"]
    seq_lens_padded_0 = packed_ds[0]["seq_lens_padded"]
    if isinstance(seq_lens_0, torch.Tensor):
        seq_lens_0 = seq_lens_0.tolist()
    if isinstance(seq_lens_padded_0, torch.Tensor):
        seq_lens_padded_0 = seq_lens_padded_0.tolist()

    assert seq_lens_0 == [2, 2]
    assert seq_lens_padded_0 == [2, 3]  # Last sequence includes 1 padding token

    # Check second pack
    seq_lens_1 = packed_ds[1]["seq_lens"]
    seq_lens_padded_1 = packed_ds[1]["seq_lens_padded"]
    if isinstance(seq_lens_1, torch.Tensor):
        seq_lens_1 = seq_lens_1.tolist()
    if isinstance(seq_lens_padded_1, torch.Tensor):
        seq_lens_padded_1 = seq_lens_padded_1.tolist()

    assert seq_lens_1 == [2, 2]
    assert seq_lens_padded_1 == [2, 3]  # Last sequence includes 1 padding token


def test_seq_lens_padded_sum():
    """Test that sum of seq_lens_padded equals packed_sequence_size"""
    ds = Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3], [4, 5], [6]],
            "labels": [[1, 2, 3], [4, 5], [6]],
        }
    )

    packed_sequence_size = 10
    packed_ds = pack_dataset(
        ds,
        split="train",
        packed_sequence_size=packed_sequence_size,
        max_packs=None,
    )

    assert len(packed_ds) == 1
    import torch

    seq_lens_padded = packed_ds[0]["seq_lens_padded"]
    if isinstance(seq_lens_padded, torch.Tensor):
        seq_lens_padded = seq_lens_padded.tolist()

    # Sum of seq_lens_padded should equal packed_sequence_size
    assert sum(seq_lens_padded) == packed_sequence_size
    assert seq_lens_padded == [3, 2, 5]  # 1 token + 4 padding = 5


def test_cp_aware_packing_basic():
    """Test basic CP-aware packing with cp_size=2

    When cp_size > 1:
    - seq_lens contains original lengths
    - seq_lens_padded contains CP-padded lengths plus final pack-level padding
    """
    ds = Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3], [4, 5, 6, 7, 8]],  # lengths: 3, 5
            "labels": [[1, 2, 3], [4, 5, 6, 7, 8]],
        }
    )

    packed_ds = pack_dataset(
        ds,
        split="train",
        packed_sequence_size=16,
        max_packs=None,
        cp_size=2,
    )

    import torch

    assert len(packed_ds) == 1

    # seq_lens should contain original lengths
    seq_lens = packed_ds[0]["seq_lens"]
    if isinstance(seq_lens, torch.Tensor):
        seq_lens = seq_lens.tolist()
    assert seq_lens == [3, 5]  # Original lengths

    # seq_lens_padded should contain CP-padded lengths (3->4, 5->8) plus pack padding
    seq_lens_padded = packed_ds[0]["seq_lens_padded"]
    if isinstance(seq_lens_padded, torch.Tensor):
        seq_lens_padded = seq_lens_padded.tolist()
    assert seq_lens_padded == [4, 12]  # 4 (CP-padded), 8 (CP-padded) + 4 (pack padding) = 12
    assert sum(seq_lens_padded) == 16


def test_cp_aware_packing_different_cp_sizes():
    """Test CP-aware packing with different cp_size values"""
    ds = Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3, 4, 5]],  # length: 5
            "labels": [[1, 2, 3, 4, 5]],
        }
    )

    # Test with cp_size=2 (divisibility factor = 4)
    packed_ds = pack_dataset(
        ds,
        split="train",
        packed_sequence_size=10,
        cp_size=2,
    )

    import torch

    seq_lens = packed_ds[0]["seq_lens"]
    if isinstance(seq_lens, torch.Tensor):
        seq_lens = seq_lens.tolist()
    assert seq_lens == [5]  # Original length

    seq_lens_padded = packed_ds[0]["seq_lens_padded"]
    if isinstance(seq_lens_padded, torch.Tensor):
        seq_lens_padded = seq_lens_padded.tolist()
    assert seq_lens_padded == [10]  # 5 -> 8 (CP-padded) + 2 (pack padding) = 10

    # Test with cp_size=4 (divisibility factor = 8)
    packed_ds = pack_dataset(
        ds,
        split="train",
        packed_sequence_size=16,
        cp_size=4,
    )

    seq_lens = packed_ds[0]["seq_lens"]
    if isinstance(seq_lens, torch.Tensor):
        seq_lens = seq_lens.tolist()
    assert seq_lens == [5]  # Original length

    seq_lens_padded = packed_ds[0]["seq_lens_padded"]
    if isinstance(seq_lens_padded, torch.Tensor):
        seq_lens_padded = seq_lens_padded.tolist()
    assert seq_lens_padded == [16]  # 5 -> 8 (CP-padded) + 8 (pack padding) = 16


def test_cp_aware_packing_no_cp():
    """Test that cp_size=1 (default) behaves like regular packing"""
    ds = Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3], [4, 5]],
            "labels": [[1, 2, 3], [4, 5]],
        }
    )

    packed_ds = pack_dataset(
        ds,
        split="train",
        packed_sequence_size=10,
        cp_size=1,  # Default: no CP
    )

    import torch

    # seq_lens should contain original lengths (no CP padding)
    seq_lens = packed_ds[0]["seq_lens"]
    if isinstance(seq_lens, torch.Tensor):
        seq_lens = seq_lens.tolist()
    assert seq_lens == [3, 2]


def test_cp_aware_packing_multiple_packs():
    """Test CP-aware packing across multiple packs"""
    ds = Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]],  # lengths: 5, 5
            "labels": [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]],
        }
    )

    packed_ds = pack_dataset(
        ds,
        split="train",
        packed_sequence_size=10,
        cp_size=2,
    )

    import torch

    # Should create at least 2 packs
    assert len(packed_ds) >= 2

    # Verify that seq_lens exists
    seq_lens_0 = packed_ds[0]["seq_lens"]
    if isinstance(seq_lens_0, torch.Tensor):
        seq_lens_0 = seq_lens_0.tolist()

    # Should have at least one sequence
    assert len(seq_lens_0) > 0


def test_cp_aware_packing_exact_fit():
    """Test CP-aware packing when sequences exactly fit after CP padding"""
    ds = Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3, 4]],  # length: 4 (already divisible by 4)
            "labels": [[1, 2, 3, 4]],
        }
    )

    packed_ds = pack_dataset(
        ds,
        split="train",
        packed_sequence_size=4,
        cp_size=2,
    )

    import torch

    # seq_lens should be 4 (already divisible by 4, no additional padding needed)
    seq_lens = packed_ds[0]["seq_lens"]
    if isinstance(seq_lens, torch.Tensor):
        seq_lens = seq_lens.tolist()
    assert seq_lens == [4]

    # seq_lens_padded should also be 4 (no pack-level padding needed)
    seq_lens_padded = packed_ds[0]["seq_lens_padded"]
    if isinstance(seq_lens_padded, torch.Tensor):
        seq_lens_padded = seq_lens_padded.tolist()
    assert seq_lens_padded == [4]


def test_cp_aware_packing_multiple_sequences():
    """Test CP-aware packing with multiple sequences in one pack"""
    ds = Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3], [4, 5], [6]],  # lengths: 3, 2, 1
            "labels": [[1, 2, 3], [4, 5], [6]],
        }
    )

    packed_ds = pack_dataset(
        ds,
        split="train",
        packed_sequence_size=20,
        cp_size=2,
    )

    import torch

    # seq_lens should contain original lengths
    seq_lens = packed_ds[0]["seq_lens"]
    if isinstance(seq_lens, torch.Tensor):
        seq_lens = seq_lens.tolist()
    assert seq_lens == [3, 2, 1]  # Original lengths

    # seq_lens_padded should contain CP-padded lengths (each divisible by 4)
    seq_lens_padded = packed_ds[0]["seq_lens_padded"]
    if isinstance(seq_lens_padded, torch.Tensor):
        seq_lens_padded = seq_lens_padded.tolist()
    # 3->4, 2->4, 1->4 (CP-padded) + 8 (pack padding to reach 20) = [4, 4, 12]
    assert seq_lens_padded == [4, 4, 12]

    # All should be divisible by 2*cp_size = 4
    for length in seq_lens_padded:
        assert length % 4 == 0


@pytest.mark.parametrize("long_first", [False, True])
@pytest.mark.parametrize(
    ("size", "alignment", "short", "long"),
    [
        (10, {"cp_size": 2}, 4, 9),  # 9 fits in 10, but pads to 12
        (35, {"cp_size": 3, "pad_to_multiple_of": 5}, 30, 31),  # 31 fits in 35, but pads to 60
    ],
)
def test_sample_longer_than_pack_after_alignment(size, alignment, short, long, long_first):
    """A sample that exceeds the pack only once aligned is dropped or rejected, never split across packs."""
    lengths = [long, short] if long_first else [short, long]
    rows = [list(range(1, n + 1)) for n in lengths]
    ds = Dataset.from_dict({"input_ids": rows, "labels": rows})

    packed_ds = pack_dataset(ds, split="train", packed_sequence_size=size, **alignment)

    assert len(packed_ds) == 1
    assert packed_ds[0]["input_ids"] == list(range(1, short + 1)) + [0] * (size - short)
    assert packed_ds[0]["seq_lens"] == [short]
    assert packed_ds[0]["seq_lens_padded"] == [size]

    with pytest.raises(ValueError, match="too long"):
        pack_dataset(ds, split="train", packed_sequence_size=size, drop_long_samples=False, **alignment)


def _materialize_serial(ds):
    """Reference: exactly what the serial packing loop consumes."""
    return [ds[i] for i in range(len(ds))]


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("n", [13, 2500])
def test_tokenize_dataset_parallel_matches_serial(num_proc, n):
    """Parallel materialization is row-for-row identical to serial iteration, across several chunks too."""
    ds = _FakeTokenizingDataset(n=n)
    serial = _materialize_serial(ds)

    materialized = tokenize_dataset_parallel(ds, num_proc=num_proc)

    assert len(materialized) == len(serial)
    for i in range(len(serial)):
        row = materialized[i]
        assert set(row.keys()) == set(serial[i].keys())
        for key in serial[i]:
            assert list(row[key]) == list(serial[i][key]), (i, key)


def test_tokenize_dataset_parallel_preserves_getitem_semantics():
    """A dataset whose __getitem__ remaps the index is reproduced faithfully."""
    ds = _RemappingDataset(n=7)
    serial = _materialize_serial(ds)

    materialized = tokenize_dataset_parallel(ds, num_proc=2)

    assert [row["input_ids"] for row in materialized] == [row["input_ids"] for row in serial]
    # Row i must carry row (i+1)'s content, not row i's raw index.
    assert materialized[0]["input_ids"] == [1, 2, 3]


def test_tokenize_dataset_parallel_no_loss_mask():
    """Datasets without a loss_mask column materialize without inventing keys."""
    ds = _FakeTokenizingDataset(n=5, with_loss_mask=False)

    materialized = tokenize_dataset_parallel(ds, num_proc=2)

    assert set(materialized.column_names) == {"input_ids", "labels"}
    assert len(materialized) == 5


@pytest.mark.parametrize("with_loss_mask", [False, True])
def test_pack_over_pretokenized_matches_lazy(with_loss_mask):
    """thd packing the pre-tokenized dataset yields identical packs to packing the lazy one.

    Covers the ``loss_mask`` branch (``sample.pop("loss_mask")``) once rows come
    from a materialized HF ``Dataset`` column instead of the lazy dict.
    """
    ds = _FakeTokenizingDataset(n=20, with_loss_mask=with_loss_mask)

    packs_lazy = pack_dataset(ds, split="train", packed_sequence_size=8)
    packs_pre = pack_dataset(tokenize_dataset_parallel(ds, num_proc=2), split="train", packed_sequence_size=8)

    assert len(packs_lazy) == len(packs_pre)
    for i in range(len(packs_lazy)):
        for key in ("input_ids", "labels", "position_ids", "seq_lens"):
            assert list(packs_lazy[i][key]) == list(packs_pre[i][key]), (i, key)


def test_neat_pack_over_pretokenized_matches_lazy():
    """neat (greedy-knapsack) packing is identical whether tokenized lazily or in parallel."""
    from nemo_automodel.components.datasets.llm.neat_packing import neat_pack_dataset

    ds = _FakeTokenizingDataset(n=20, with_loss_mask=True)

    packs_lazy = neat_pack_dataset(ds, split="train", pack_size=8)
    packs_pre = neat_pack_dataset(tokenize_dataset_parallel(ds, num_proc=2), split="train", pack_size=8)

    assert len(packs_lazy) == len(packs_pre)
    assert packs_lazy.column_names == packs_pre.column_names
    for i in range(len(packs_lazy)):
        for key in packs_lazy.column_names:
            assert list(packs_lazy[i][key]) == list(packs_pre[i][key]), (i, key)


class _FailingDataset(_FakeTokenizingDataset):
    """Raises for one index, like a malformed sample in a lazily tokenizing dataset."""

    def __getitem__(self, idx: int) -> dict:
        if idx == 5:
            raise RuntimeError("malformed sample 5")
        return super().__getitem__(idx)


class _ProcessRecordingDataset(_FakeTokenizingDataset):
    """Records which process tokenized each row."""

    def __getitem__(self, idx: int) -> dict:
        row = super().__getitem__(idx)
        row["input_ids"] = [os.getpid()] * len(row["input_ids"])
        return row


@pytest.mark.parametrize(("n", "in_this_process"), [(1000, True), (2500, False)], ids=["one-chunk", "three-chunks"])
def test_tokenize_dataset_parallel_starts_no_more_workers_than_chunks(n, in_this_process):
    """A dataset of a single 1,024-row chunk is tokenized here instead of forking a pool."""
    rows = tokenize_dataset_parallel(_ProcessRecordingDataset(n), num_proc=8)

    assert len(rows) == n
    assert ({row["input_ids"][0] for row in rows} == {os.getpid()}) is in_this_process


def test_tokenize_dataset_parallel_propagates_worker_errors() -> None:
    """A worker's exception reaches the caller instead of being dropped or hanging the pool."""
    with pytest.raises(RuntimeError, match="malformed sample 5"):
        tokenize_dataset_parallel(_FailingDataset(n=2050), num_proc=2)


def test_neat_pack_num_proc_matches_serial():
    """neat packing gives the same packs whether its num_proc workers or this process tokenize."""
    from nemo_automodel.components.datasets.llm.neat_packing import neat_pack_dataset

    ds = _FakeTokenizingDataset(n=2500, with_loss_mask=True)

    serial = neat_pack_dataset(ds, split="train", pack_size=8)
    parallel = neat_pack_dataset(ds, split="train", pack_size=8, num_proc=3)

    assert parallel.to_list() == serial.to_list()


class _WorkerIdentityDataset(_FakeTokenizingDataset):
    def __getitem__(self, idx: int) -> dict:
        return {**super().__getitem__(idx), "worker_pid": os.getpid()}


def test_parallel_tokenization_runs_in_children() -> None:
    materialized = tokenize_dataset_parallel(_WorkerIdentityDataset(n=2050), num_proc=2)

    assert len(materialized) == 2050
    assert all(pid != os.getpid() for pid in materialized["worker_pid"])


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("case", ["nullable_metadata", "empty_lists", "integer_width"])
def test_materialization_reconciles_chunk_schemas(num_proc: int, case: str) -> None:
    rows = [{"input_ids": [7], "labels": [11]} for _ in range(1025)]
    if case == "nullable_metadata":
        dataset = Dataset.from_dict(
            {"input_ids": [[7]] * 1025, "labels": [[11]] * 1025, "meta": [None] * 1024 + [{"source": "x"}]}
        )
        rows = dataset.to_list()
    elif case == "empty_lists":
        rows[:1024] = [{"input_ids": [], "labels": []} for _ in range(1024)]
        dataset = rows
    else:
        rows[-1]["input_ids"] = [2**31]
        dataset = rows

    materialized = tokenize_dataset_parallel(dataset, num_proc=num_proc)

    assert materialized.to_list() == rows


def _run_tokenization_subprocess(script: str) -> None:
    """Bound hangs and kill the entire worker group if a regression prevents shutdown."""
    with subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    ) as process:
        try:
            output, _ = process.communicate(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate()
            pytest.fail(f"Tokenization subprocess hung:\n{output}")
        assert process.returncode == 0, output


def test_tokenization_reports_dead_worker() -> None:
    _run_tokenization_subprocess(
        """
        import os
        import signal
        from concurrent.futures.process import BrokenProcessPool
        from nemo_automodel.components.datasets.llm.packed_sequence import tokenize_dataset_parallel

        class Rows:
            def __len__(self):
                return 2050

            def __getitem__(self, index):
                if index == 5:
                    os.kill(os.getpid(), signal.SIGKILL)
                return {"input_ids": [index], "labels": [index]}

        try:
            tokenize_dataset_parallel(Rows(), num_proc=2)
        except BrokenProcessPool:
            pass
        else:
            raise AssertionError("A killed worker must fail materialization")
        """
    )


@pytest.mark.parametrize("parallelism", [None, "false", "true"])
def test_forked_tokenizer_is_safe_after_parent_encoding(
    monkeypatch: pytest.MonkeyPatch, parallelism: str | None
) -> None:
    monkeypatch.setenv("RAYON_NUM_THREADS", "2")
    if parallelism is None:
        monkeypatch.delenv("TOKENIZERS_PARALLELISM", raising=False)
    else:
        monkeypatch.setenv("TOKENIZERS_PARALLELISM", parallelism)
    _run_tokenization_subprocess(
        """
        import os
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from nemo_automodel.components.datasets.llm.packed_sequence import tokenize_dataset_parallel

        tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        tokenizer.encode_batch(["hello world"] * 64)
        parent_setting = os.environ.get("TOKENIZERS_PARALLELISM")

        class Rows:
            def __len__(self):
                return 2050

            def __getitem__(self, index):
                ids = tokenizer.encode_batch(["hello world", "hello world"])[0].ids
                return {"input_ids": ids, "labels": ids}

        result = tokenize_dataset_parallel(Rows(), num_proc=2)
        assert len(result) == 2050
        assert result[0] == result[-1] == {"input_ids": [1, 2], "labels": [1, 2]}
        assert os.environ.get("TOKENIZERS_PARALLELISM") == parent_setting
        """
    )


def test_pack_dataset_does_not_mutate_input_samples():
    """pack_dataset must not pop loss_mask or overwrite labels in caller-provided dicts."""
    import copy

    samples = [
        {"input_ids": [1, 2, 3, 4], "labels": [1, 2, 3, 4], "loss_mask": [0, 1, 1, 0]},
        {"input_ids": [5, 6], "labels": [5, 6], "loss_mask": [1, 0]},
    ]
    snapshot = copy.deepcopy(samples)

    first_packed = pack_dataset(samples, split="train", packed_sequence_size=8)
    assert samples == snapshot

    second_packed = pack_dataset(samples, split="train", packed_sequence_size=8)
    assert samples == snapshot
    assert second_packed.to_list() == first_packed.to_list()
    assert first_packed[0]["labels"][:4] == [-100, 2, 3, -100]


@pytest.mark.parametrize("cp_size", [1, 2])
def test_pack_dataset_repeated_calls_preserve_loss_mask_and_labels(cp_size: int):
    """Re-packing an in-memory list[dict] with CP padding keeps inputs intact."""
    import copy

    samples = [
        {"input_ids": [10, 11, 12], "labels": [10, 11, 12], "loss_mask": [0, 0, 1]},
        {"input_ids": [20, 21, 22, 23], "labels": [20, 21, 22, 23], "loss_mask": [0, 1, 1, 0]},
    ]
    snapshot = copy.deepcopy(samples)

    packed_1 = pack_dataset(samples, split="train", packed_sequence_size=16, cp_size=cp_size)
    packed_2 = pack_dataset(samples, split="train", packed_sequence_size=16, cp_size=cp_size)

    assert samples == snapshot
    assert packed_2.to_list() == packed_1.to_list()


def test_fill_labels_with_cross_entropy_ignore_idx_does_not_mutate_input():
    from nemo_automodel.components.datasets.llm.packed_sequence import _fill_labels_with_cross_entropy_ignore_idx

    original = [1, 2, 3, 4]
    result = _fill_labels_with_cross_entropy_ignore_idx(original, [0, 1, 0, 1])

    assert result == [-100, 2, -100, 4]
    assert original == [1, 2, 3, 4]
    assert result is not original
