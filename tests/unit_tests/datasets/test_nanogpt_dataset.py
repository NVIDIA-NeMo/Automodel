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
import itertools
import os
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from torch.utils.data import get_worker_info

from nemo_automodel.components.datasets.llm.nanogpt_dataset import (
    NanogptDataset,
    MAGIC,
    VERSION,
    load_bin_shard,
    _get_start_end_pos_single_file,
    _get_next_bos_position,
    _get_worker_id_and_total_workers,
    _bos_index_matches,
)


def _make_fake_shard(tmpdir: Path, tokens: np.ndarray) -> Path:
    """Create a binary shard with the required header and *tokens* (uint16)."""
    shard_path = tmpdir / "shard.bin"
    header = np.zeros(256, dtype=np.int32)
    header[0] = MAGIC
    header[1] = VERSION
    header[2] = len(tokens)
    header[3] = 2
    with open(shard_path, "wb") as f:
        f.write(header.tobytes())
        f.write(tokens.astype(np.uint16).tobytes())
    return shard_path


def test_nanogpt_dataset_iteration():
    # Create a tiny synthetic shard: BOS + 4 tokens → exactly one sample when seq_len=4
    bos = 50256
    toks = np.array([bos, 1, 2, 3, 4], dtype=np.uint16)

    with tempfile.TemporaryDirectory() as tmp:
        shard = _make_fake_shard(Path(tmp), toks)
        ds = NanogptDataset(str(shard), seq_len=4, align_to_bos=True, bos_token=bos)
        samples = []
        # Take only one sample since it's an infinite iterator
        for i, sample in enumerate(ds):
            if i >= 1:
                break
            samples.append(sample)

        assert len(samples) == 1
        sample = samples[0]
        assert isinstance(sample, dict)
        assert "input_ids" in sample
        assert "labels" in sample

        input_ids = sample["input_ids"]
        labels = sample["labels"]

        # Data should be lists of integers
        assert isinstance(input_ids, list)
        assert isinstance(labels, list)

        # Inputs/labels length must equal seq_len
        assert len(input_ids) == 4 and len(labels) == 4

        # Check shifting logic: labels[0] should equal input_ids[1] in original token stream
        assert labels[0] == 1 and labels[-1] == 4
        assert input_ids == [bos, 1, 2, 3]  # BOS + first 3 tokens
        assert labels == [1, 2, 3, 4]       # Next 4 tokens (shifted by 1)


def test_nanogpt_dataset_len():
    # Test that __len__ raises NotImplementedError
    bos = 50256
    toks = np.concatenate([[bos], np.arange(1, 9, dtype=np.uint16)])

    with tempfile.TemporaryDirectory() as tmp:
        shard = _make_fake_shard(Path(tmp), toks)
        ds = NanogptDataset(str(shard), seq_len=4, align_to_bos=False)
        try:
            len(ds)
            assert False, "Should have raised NotImplementedError"
        except NotImplementedError:
            pass  # Expected


def test_load_bin_shard():
    """Test the load_bin_shard function directly."""
    tokens = np.array([1, 2, 3, 4, 5], dtype=np.uint16)

    with tempfile.TemporaryDirectory() as tmp:
        shard_path = _make_fake_shard(Path(tmp), tokens)
        loaded_tokens = load_bin_shard(shard_path)

        # Should be a torch tensor
        assert isinstance(loaded_tokens, torch.Tensor)
        assert loaded_tokens.dtype == torch.uint16
        assert loaded_tokens.shape == (5,)

        # Values should match
        assert torch.equal(loaded_tokens, torch.from_numpy(tokens))


def test_nanogpt_dataset_getitem():
    """Test that __getitem__ raises NotImplementedError."""
    tokens = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.uint16)

    with tempfile.TemporaryDirectory() as tmp:
        shard_path = _make_fake_shard(Path(tmp), tokens)
        ds = NanogptDataset(str(shard_path), seq_len=4, align_to_bos=False)

        # Test that __getitem__ raises NotImplementedError
        try:
            ds[0]
            assert False, "Should have raised NotImplementedError"
        except NotImplementedError:
            pass  # Expected


def test_nanogpt_dataset_error_conditions():
    """Test various error conditions."""
    tokens = np.array([1, 2, 3, 4, 5], dtype=np.uint16)

    with tempfile.TemporaryDirectory() as tmp:
        shard_path = _make_fake_shard(Path(tmp), tokens)

        # Test that align_to_bos=True requires bos_token
        try:
            ds = NanogptDataset(str(shard_path), seq_len=4, align_to_bos=True, bos_token=None)
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "bos_token must be provided when align_to_bos is True" in str(e)


def test_nanogpt_dataset_no_files_error():
    """Test FileNotFoundError when no files match pattern."""
    try:
        ds = NanogptDataset("/nonexistent/path/*.bin", seq_len=4)
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError as e:
        assert "No files matched pattern" in str(e)


def test_get_start_end_pos_single_file():
    """Test _get_start_end_pos_single_file function."""

    # Test evenly divisible case
    start, end = _get_start_end_pos_single_file(1000, 4, 0)  # worker 0 of 4
    assert start == 0
    assert end == 250

    start, end = _get_start_end_pos_single_file(1000, 4, 1)  # worker 1 of 4
    assert start == 250
    assert end == 500

    start, end = _get_start_end_pos_single_file(1000, 4, 2)  # worker 2 of 4
    assert start == 500
    assert end == 750

    # Last worker gets remaining tokens
    start, end = _get_start_end_pos_single_file(1000, 4, 3)  # worker 3 of 4 (last)
    assert start == 750
    assert end == 1000

    # Test non-evenly divisible case
    start, end = _get_start_end_pos_single_file(1003, 4, 0)  # worker 0 of 4
    assert start == 0
    assert end == 250  # 1003 // 4 = 250

    start, end = _get_start_end_pos_single_file(1003, 4, 3)  # last worker gets remainder
    assert start == 750
    assert end == 1003  # Gets all remaining tokens

    # Single worker case
    start, end = _get_start_end_pos_single_file(1000, 1, 0)
    assert start == 0
    assert end == 1000

    # Edge case: more workers than tokens
    start, end = _get_start_end_pos_single_file(2, 4, 0)
    assert start == 0
    assert end == 0  # 2 // 4 = 0

    start, end = _get_start_end_pos_single_file(2, 4, 3)  # last worker
    assert start == 0
    assert end == 2


def test_get_next_bos_position():
    """Test _get_next_bos_position function."""
    bos_token = 50256

    # Create test tokens: [1, BOS, 2, 3, BOS, 4, 5]
    tokens = torch.tensor([1, bos_token, 2, 3, bos_token, 4, 5], dtype=torch.int32)

    # Test with index file (bos_positions provided)
    bos_positions = np.array([1, 4])  # BOS at positions 1 and 4

    # Starting from position 0, should find BOS at position 1
    pos = _get_next_bos_position(tokens, bos_token, bos_positions, 0, len(tokens))
    assert pos == 1

    # Starting from position 2, should find BOS at position 4
    pos = _get_next_bos_position(tokens, bos_token, bos_positions, 2, len(tokens))
    assert pos == 4

    # Starting from position 5, should return max_pos (no more BOS tokens)
    pos = _get_next_bos_position(tokens, bos_token, bos_positions, 5, len(tokens))
    assert pos == len(tokens)

    # Test with max_pos limiting search
    pos = _get_next_bos_position(tokens, bos_token, bos_positions, 0, 3)
    assert pos == 1  # Found BOS at position 1, which is < 3

    pos = _get_next_bos_position(tokens, bos_token, bos_positions, 2, 4)
    assert pos == 4  # max_pos is 4, BOS at position 4 is not included (< max_pos), so returns max_pos

    # Test without index file (linear search)
    pos = _get_next_bos_position(tokens, bos_token, None, 0, len(tokens))
    assert pos == 1

    pos = _get_next_bos_position(tokens, bos_token, None, 2, len(tokens))
    assert pos == 4

    pos = _get_next_bos_position(tokens, bos_token, None, 5, len(tokens))
    assert pos == len(tokens)  # No BOS found after position 5

    # Test with tokens that don't contain BOS
    no_bos_tokens = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32)
    pos = _get_next_bos_position(no_bos_tokens, bos_token, None, 0, len(no_bos_tokens))
    assert pos == len(no_bos_tokens)

    # Test empty bos_positions array
    empty_bos_positions = np.array([])
    pos = _get_next_bos_position(tokens, bos_token, empty_bos_positions, 0, len(tokens))
    assert pos == len(tokens)


def test_get_worker_id_and_total_workers():
    """Test _get_worker_id_and_total_workers function."""

    # No DataLoader worker info (single-process loader), no data-parallel split
    assert _get_worker_id_and_total_workers(None) == (0, 1)

    mock_worker = Mock()
    # DataLoader workers but no data-parallel split
    mock_worker.num_workers, mock_worker.id = 4, 2
    assert _get_worker_id_and_total_workers(mock_worker) == (2, 4)

    # Data-parallel split, one DataLoader worker: rank 1 * 1 worker + worker 0, 3 ranks * 1 worker
    mock_worker.num_workers, mock_worker.id = 1, 0
    assert _get_worker_id_and_total_workers(mock_worker, 3, 1) == (1, 3)

    # Both: rank 2 * 2 workers + worker 1 = 5, 3 ranks * 2 workers = 6
    mock_worker.num_workers, mock_worker.id = 2, 1
    assert _get_worker_id_and_total_workers(mock_worker, 3, 2) == (5, 6)

    # The split comes only from the arguments; torch.distributed is never queried.
    with (
        patch("torch.distributed.is_initialized", side_effect=AssertionError("queried torch.distributed")),
        patch("torch.distributed.get_world_size", side_effect=AssertionError("queried torch.distributed")),
        patch("torch.distributed.get_rank", side_effect=AssertionError("queried torch.distributed")),
    ):
        assert _get_worker_id_and_total_workers(mock_worker) == (1, 2)
        assert _get_worker_id_and_total_workers(None, 4, 3) == (3, 4)


def test_bos_index_matches():
    bos = 50256
    tokens = torch.tensor([bos, 1, 2, bos, 3], dtype=torch.int32)

    assert _bos_index_matches(np.array([0, 3], dtype=np.int32), tokens, bos)
    assert _bos_index_matches(np.array([], dtype=np.int32), tokens, bos)
    assert not _bos_index_matches(np.array([0, 2], dtype=np.int32), tokens, bos)  # last entry is not BOS
    assert not _bos_index_matches(np.array([1024, 1030], dtype=np.int32), tokens, bos)  # stale byte offsets
    assert not _bos_index_matches(np.array([3, 1, 0], dtype=np.int32), tokens, bos)  # BOS at both ends, but unordered
    assert not _bos_index_matches(np.array([0, 3, 3], dtype=np.int32), tokens, bos)  # repeated entry


def test_stale_bos_index_falls_back_to_linear_search(tmp_path, caplog):
    bos = 50256
    shard = _make_fake_shard(tmp_path, np.array([9, bos, 1, 2, 3, 4], dtype=np.uint16))
    # Old writer layout: byte offset of the chunk (header included) plus the token index.
    np.array([1024 + 1], dtype=np.int32).tofile(shard.with_suffix(".bos.idx"))

    ds = NanogptDataset(str(shard), seq_len=4, align_to_bos=True, bos_token=bos)
    with caplog.at_level("WARNING"):
        sample = next(iter(ds))

    assert sample["input_ids"] == [bos, 1, 2, 3]
    assert "falling back to linear BOS search" in caplog.text


def test_mixed_width_bos_index_falls_back_to_linear_search(tmp_path, caplog):
    # With NumPy 1.x the old writer appended int64 byte offsets once the file position reached 2**31, after
    # the int32 offsets of earlier chunks. Both ends of the decoded index point at BOS tokens of this shard.
    bos = 50256
    toks = np.zeros(1024 + 8, dtype=np.uint16)
    toks[[0, 1024]] = bos
    toks[1:4], toks[1025:1028] = [1, 2, 3], [4, 5, 6]
    shard = _make_fake_shard(tmp_path, toks)
    index = shard.with_suffix(".bos.idx")
    index.write_bytes(np.array([1024, 2048], dtype=np.int32).tobytes() + np.array([2**31], dtype=np.int64).tobytes())
    assert np.fromfile(index, dtype=np.int32).tolist() == [1024, 2048, -(2**31), 0]

    ds = NanogptDataset(str(shard), seq_len=4, align_to_bos=True, bos_token=bos)
    with caplog.at_level("WARNING"):
        samples = iter(ds)
        first, second = next(samples), next(samples)

    assert first["input_ids"] == [bos, 1, 2, 3]
    assert second["input_ids"] == [bos, 4, 5, 6]
    assert "falling back to linear BOS search" in caplog.text


def test_nanogpt_dataset_raises_when_no_sample_possible():
    # A shard with exactly seq_len tokens cannot yield a sample (needs seq_len + 1); must not spin forever.
    toks = np.arange(4, dtype=np.uint16)
    with tempfile.TemporaryDirectory() as tmp:
        shard = _make_fake_shard(Path(tmp), toks)
        ds = NanogptDataset(str(shard), seq_len=4)
        with pytest.raises(ValueError, match="no sample fits"):
            next(iter(ds))


def test_nanogpt_dataset_raises_when_align_to_bos_finds_no_bos():
    # Plenty of tokens, but no BOS present: alignment skips to the end, so no sample can ever be produced.
    toks = np.arange(1, 101, dtype=np.uint16)
    with tempfile.TemporaryDirectory() as tmp:
        shard = _make_fake_shard(Path(tmp), toks)
        ds = NanogptDataset(str(shard), seq_len=4, align_to_bos=True, bos_token=0)
        with pytest.raises(ValueError, match="no sample fits"):
            next(iter(ds))


def _write_shard(path: Path, tokens: np.ndarray) -> None:
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2], header[3] = MAGIC, VERSION, len(tokens), 2
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(tokens.astype(np.uint16).tobytes())


@pytest.mark.parametrize("world_size, n_shards", [(2, 3), (4, 6), (8, 12)])
def test_nanogpt_dataset_ranks_read_every_token_of_uneven_shards(tmp_path, world_size, n_shards):
    # The shard count does not divide evenly across the data-parallel ranks, so some ranks own
    # exactly one shard. Those ranks must still read that whole shard, not a 1/world_size slice.
    seq_len, samples_per_shard = 3, 10
    tokens_per_shard = samples_per_shard * (seq_len + 1)
    for s in range(n_shards):
        _write_shard(tmp_path / f"shard_{s:02d}.bin", s * 1000 + np.arange(tokens_per_shard))

    seen = set()
    for rank in range(world_size):
        ds = NanogptDataset(str(tmp_path / "shard_*.bin"), seq_len=seq_len).shard(world_size, rank)
        it = iter(ds)
        # One pass over this rank's shards (the iterator is infinite, so take exactly that many samples).
        for _ in range(len(range(rank, n_shards, world_size)) * samples_per_shard):
            seen.update(next(it)["input_ids"])

    # Each sample reads seq_len inputs and then skips one token, so the inputs of a shard are every
    # token except the last of each (seq_len + 1)-token window.
    expected = {
        s * 1000 + i for s in range(n_shards) for i in range(tokens_per_shard) if i % (seq_len + 1) != seq_len
    }
    assert expected - seen == set()


def _first_inputs(ds: NanogptDataset, world_size: int, rank: int) -> list[int]:
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=world_size),
        patch("torch.distributed.get_rank", return_value=rank),
    ):
        return next(iter(ds))["input_ids"]


@pytest.mark.parametrize("n_shards", [1, 4])
def test_nanogpt_dataset_shard_follows_data_parallel_rank_not_global_rank(tmp_path, n_shards):
    # 4 global ranks = 2 data-parallel ranks x 2 tensor-parallel peers (global rank = dp_rank * 2 + tp_rank).
    # The loader shards by data-parallel rank, so tensor-parallel peers must read the same tokens.
    for s in range(n_shards):
        _write_shard(tmp_path / f"shard_{s:02d}.bin", s * 1000 + np.arange(400))
    pattern = str(tmp_path / "shard_*.bin")

    inputs = {}
    for rank in range(4):
        dp_rank = rank // 2
        ds = NanogptDataset(pattern, seq_len=4).shard(2, dp_rank)
        inputs[rank] = _first_inputs(ds, world_size=4, rank=rank)

    assert inputs[0] == inputs[1]
    assert inputs[2] == inputs[3]
    assert inputs[0] != inputs[2]


def test_nanogpt_dataset_shuffled_peers_read_same_tokens_without_workers(tmp_path):
    # With shuffle_files and no DataLoader workers, the tensor-parallel peers of one data-parallel rank run in
    # separate processes; their shuffled file order must not depend on the process id.
    for s in range(7):
        _write_shard(tmp_path / f"shard_{s:02d}.bin", s * 1000 + np.arange(40))
    pattern = str(tmp_path / "shard_*.bin")

    def first_batches(rank: int, pid: int) -> list[list[int]]:
        ds = NanogptDataset(pattern, seq_len=4, shuffle_files=True).shard(2, rank // 2)
        with (
            patch("os.getpid", return_value=pid),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=4),
            patch("torch.distributed.get_rank", return_value=rank),
        ):
            # 4 shards x 8 samples per shard: more than one pass, so the per-pass reshuffle is covered too.
            return [s["input_ids"] for s in itertools.islice(iter(ds), 40)]

    assert first_batches(0, pid=101) == first_batches(1, pid=202)
    assert first_batches(2, pid=303) == first_batches(3, pid=404)


def test_nanogpt_dataset_without_shard_reads_every_shard_on_each_rank(tmp_path):
    # Used without the data-parallel loader, the dataset does not split by the global rank: every rank reads
    # every shard, and the caller shards it with shard() if it wants a split.
    for s in range(2):
        _write_shard(tmp_path / f"shard_{s:02d}.bin", s * 1000 + np.arange(400))
    pattern = str(tmp_path / "shard_*.bin")
    assert _first_inputs(NanogptDataset(pattern, seq_len=4), 2, 0) == _first_inputs(
        NanogptDataset(pattern, seq_len=4), 2, 1
    )


def test_nanogpt_dataset_mock_shard_follows_data_parallel_rank():
    from nemo_automodel.components.datasets.mockable import MockSamples

    samples = MockSamples(1000, 5)
    first = [_first_inputs(NanogptDataset.mocked(samples).shard(2, rank // 2), 4, rank) for rank in range(4)]
    assert first[0] == first[1]
    assert first[2] == first[3]
    assert first[0] != first[2]


@pytest.mark.parametrize("num_shards, index", [(0, 0), (2, 2), (2, -1)])
def test_nanogpt_dataset_shard_rejects_invalid_arguments(tmp_path, num_shards, index):
    _write_shard(tmp_path / "shard.bin", np.arange(100))
    with pytest.raises(ValueError, match="num_shards"):
        NanogptDataset(str(tmp_path / "shard.bin"), seq_len=4).shard(num_shards, index)
