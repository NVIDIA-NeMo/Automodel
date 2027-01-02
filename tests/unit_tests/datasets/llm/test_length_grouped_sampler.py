# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Tests for LengthGroupedSampler stateful checkpoint/resume logic."""

from nemo_automodel.components.datasets.llm.length_grouped_sampler import LengthGroupedSampler

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_dataset(lengths):
    """Create a simple list dataset with given token lengths."""
    return [{"input_ids": list(range(length))} for length in lengths]


def _collect(sampler):
    """Exhaust a sampler and return all indices as a list."""
    return list(sampler)


# ---------------------------------------------------------------------------
# state_dict / load_state_dict
# ---------------------------------------------------------------------------


class TestStateDictBasic:
    def test_state_dict_initial(self):
        ds = _make_dataset([10, 20, 30, 40])
        sampler = LengthGroupedSampler(ds, batch_size=2, seed=0, num_replicas=1, rank=0)
        state = sampler.state_dict()
        assert state == {"yielded": 0, "epoch": 0}

    def test_state_dict_after_full_iteration(self):
        ds = _make_dataset([10, 20, 30, 40])
        sampler = LengthGroupedSampler(ds, batch_size=2, seed=0, num_replicas=1, rank=0)
        _collect(sampler)
        state = sampler.state_dict()
        assert state["yielded"] == len(sampler)
        assert state["epoch"] == 0

    def test_state_dict_after_set_epoch(self):
        ds = _make_dataset([10, 20, 30, 40])
        sampler = LengthGroupedSampler(ds, batch_size=2, seed=0, num_replicas=1, rank=0)
        sampler.set_epoch(3)
        _collect(sampler)
        state = sampler.state_dict()
        assert state["epoch"] == 3

    def test_load_state_dict_restores_epoch(self):
        ds = _make_dataset([10, 20, 30, 40])
        sampler = LengthGroupedSampler(ds, batch_size=2, seed=0, num_replicas=1, rank=0)
        sampler.load_state_dict({"yielded": 0, "epoch": 5})
        assert sampler.epoch == 5


# ---------------------------------------------------------------------------
# Mid-epoch resume
# ---------------------------------------------------------------------------


class TestMidEpochResume:
    def test_resume_yields_remaining_indices(self):
        """Interrupting at index K and resuming should yield the remaining N-K indices."""
        ds = _make_dataset([5, 10, 15, 20, 25, 30, 35, 40])
        sampler = LengthGroupedSampler(ds, batch_size=2, seed=42, num_replicas=1, rank=0)

        # Full pass to get reference order
        full = _collect(sampler)

        # Simulate interruption after 3 samples
        stop_after = 3
        sampler2 = LengthGroupedSampler(ds, batch_size=2, seed=42, num_replicas=1, rank=0)
        partial = []
        for i, idx in enumerate(sampler2):
            partial.append(idx)
            if i + 1 == stop_after:
                break

        # Save state and resume
        state = sampler2.state_dict()
        assert state["yielded"] == stop_after

        sampler3 = LengthGroupedSampler(ds, batch_size=2, seed=42, num_replicas=1, rank=0)
        sampler3.load_state_dict(state)
        remaining = _collect(sampler3)

        assert partial + remaining == full

    def test_resume_at_zero_gives_full_epoch(self):
        ds = _make_dataset([10, 20, 30, 40])
        sampler = LengthGroupedSampler(ds, batch_size=2, seed=7, num_replicas=1, rank=0)
        full = _collect(sampler)

        sampler2 = LengthGroupedSampler(ds, batch_size=2, seed=7, num_replicas=1, rank=0)
        sampler2.load_state_dict({"yielded": 0, "epoch": 0})
        resumed = _collect(sampler2)

        assert resumed == full

    def test_resume_at_end_yields_nothing(self):
        ds = _make_dataset([10, 20, 30, 40])
        sampler = LengthGroupedSampler(ds, batch_size=2, seed=0, num_replicas=1, rank=0)
        n = len(sampler)
        sampler.load_state_dict({"yielded": n, "epoch": 0})
        assert _collect(sampler) == []

    def test_resume_preserves_epoch_seed(self):
        """Resuming at epoch 2 should produce the same order as a fresh epoch 2 run."""
        ds = _make_dataset([5, 10, 15, 20, 25, 30, 35, 40])
        sampler_fresh = LengthGroupedSampler(ds, batch_size=2, seed=0, num_replicas=1, rank=0)
        sampler_fresh.set_epoch(2)
        full_epoch2 = _collect(sampler_fresh)

        # Resume at epoch 2 from halfway
        mid = len(full_epoch2) // 2
        sampler_resume = LengthGroupedSampler(ds, batch_size=2, seed=0, num_replicas=1, rank=0)
        sampler_resume.load_state_dict({"yielded": mid, "epoch": 2})
        remaining = _collect(sampler_resume)

        assert remaining == full_epoch2[mid:]


# ---------------------------------------------------------------------------
# Yielded counter
# ---------------------------------------------------------------------------


class TestYieldedTracking:
    def test_yielded_increments(self):
        ds = _make_dataset([10, 20, 30, 40])
        sampler = LengthGroupedSampler(ds, batch_size=2, seed=0, num_replicas=1, rank=0)
        it = iter(sampler)
        next(it)
        assert sampler.yielded == 1
        next(it)
        assert sampler.yielded == 2

    def test_yielded_resets_on_new_iter(self):
        ds = _make_dataset([10, 20, 30, 40])
        sampler = LengthGroupedSampler(ds, batch_size=2, seed=0, num_replicas=1, rank=0)
        _collect(sampler)
        assert sampler.yielded == len(sampler)
        # Generator body runs on first next(), which resets yielded to 0 then increments to 1
        it = iter(sampler)
        next(it)
        assert sampler.yielded == 1

    def test_next_yielded_consumed_once(self):
        """_next_yielded should be consumed on first __iter__ call, not persist."""
        ds = _make_dataset([10, 20, 30, 40])
        sampler = LengthGroupedSampler(ds, batch_size=2, seed=0, num_replicas=1, rank=0)
        sampler.load_state_dict({"yielded": 2, "epoch": 0})

        # First iteration skips 2
        first = _collect(sampler)
        assert len(first) == len(sampler) - 2

        # Second iteration without another load_state_dict should yield all
        second = _collect(sampler)
        assert len(second) == len(sampler)


def test_first_sample_does_not_read_the_whole_shard(monkeypatch) -> None:
    import torch

    sampler = LengthGroupedSampler(_make_dataset([2] * 32), batch_size=4, num_replicas=1, rank=0)
    reads = []
    index_select = torch.index_select

    def record_gather(input, dim, index):
        result = index_select(input, dim, index)
        reads.append(result.numel())
        return result

    monkeypatch.setattr(torch, "index_select", record_gather)
    first = next(iter(sampler))
    assert first in sampler.sorted_indices
    assert sum(reads) == sampler.batch_size


def test_grouped_batches_and_resume_across_refills() -> None:
    import torch
    from torch.utils.data import BatchSampler

    for bs in (1, 8):
        n = 8193
        sampler = LengthGroupedSampler(
            _make_dataset([1] * n), batch_size=bs, seed=17, num_replicas=1, rank=0, drop_last=False
        )
        sampler.set_epoch(4)
        chunks = [list(range(i, min(i + bs, n))) for i in range(0, n, bs)]
        order = torch.randperm(len(chunks), generator=torch.Generator().manual_seed(21)).tolist()
        expected = [idx for ci in order for idx in chunks[ci]]
        batches = BatchSampler(sampler, bs, drop_last=False)
        assert list(batches) == [expected[i : i + bs] for i in range(0, n, bs)]
        for offset in (4096, 4097, 4105, n - 1, n):
            iterator = iter(sampler)
            for _ in range(offset):
                next(iterator)
            state = sampler.state_dict()
            assert state == {"epoch": 4, "yielded": offset}
            sampler.load_state_dict(state)
            assert list(sampler) == expected[offset:]
            assert sampler.state_dict() == {"epoch": 4, "yielded": n}


def test_resume_after_shuffled_short_chunk(monkeypatch):
    import torch

    # Rank 1 owns five samples. Put the one-sample tail first, then resume
    # halfway through the following full chunk.
    sampler = LengthGroupedSampler(
        _make_dataset(range(1, 12)), batch_size=2, seed=0, num_replicas=2, rank=1, drop_last=False
    )
    monkeypatch.setattr(torch, "randperm", lambda n, *, generator: torch.tensor([2, 0, 1]))
    expected = [1, 9, 7, 5, 3]
    assert list(sampler) == expected
    sampler.load_state_dict({"yielded": 2, "epoch": 0})
    assert list(sampler) == expected[2:]
    assert sampler.yielded == len(expected)


# ---------------------------------------------------------------------------
# Length computation
# ---------------------------------------------------------------------------


class _LazyTokenizingDataset:
    """Stand-in for ChatDataset: raw rows in ``.dataset``, tokenization in ``__getitem__``."""

    def __init__(self, lengths):
        self.dataset = [{"messages": [{"role": "user", "content": "x" * n}], "n_tokens": n} for n in lengths]

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        n = self.dataset[idx]["n_tokens"]
        return {"input_ids": list(range(n)), "labels": list(range(n))}


class _TruncatingWrapper:
    """Wrapper that is 1:1 with its inner list but shortens ``input_ids``."""

    def __init__(self, lengths, cap):
        self.dataset = _make_dataset(lengths)
        self.cap = cap

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return {"input_ids": self.dataset[idx]["input_ids"][: self.cap]}


class TestComputeLengths:
    def test_plain_list_dataset(self):
        lengths = [10, 20, 30, 40]
        assert LengthGroupedSampler._compute_lengths(_make_dataset(lengths)) == lengths

    def test_lazily_tokenized_dataset_uses_getitem(self):
        """Raw rows in `.dataset` lack `input_ids`; lengths must come from `__getitem__`."""
        lengths = [8, 128, 16, 64]
        ds = _LazyTokenizingDataset(lengths)
        assert LengthGroupedSampler._compute_lengths(ds) == lengths

    def test_lazily_tokenized_dataset_is_length_grouped(self):
        ds = _LazyTokenizingDataset([8, 128, 16, 64, 4, 256, 32, 512])
        sampler = LengthGroupedSampler(ds, batch_size=2, seed=0, num_replicas=1, rank=0)
        # Descending length order: 512, 256, 128, 64, 32, 16, 8, 4
        assert sampler.sorted_indices == [7, 5, 1, 3, 6, 2, 0, 4]

    def test_shorter_subset_reads_selected_samples(self):
        from torch.utils.data import Subset

        ds = Subset(_make_dataset([10, 20, 30, 40]), [3, 1])
        assert LengthGroupedSampler._compute_lengths(ds) == [40, 20]

    def test_equal_length_permutation_subset_follows_index_mapping(self):
        """A full-length ``Subset`` reorders samples without changing ``len``."""
        from torch.utils.data import Subset

        ds = Subset(_make_dataset([10, 20, 30, 40]), [3, 1, 0, 2])
        assert LengthGroupedSampler._compute_lengths(ds) == [40, 20, 10, 30]

    def test_equal_length_subset_with_repeated_indices(self):
        """Repeated indices also keep ``len`` while changing the samples."""
        from torch.utils.data import Subset

        ds = Subset(_make_dataset([10, 20, 30, 40]), [0, 0, 3, 3])
        assert LengthGroupedSampler._compute_lengths(ds) == [10, 10, 40, 40]

    def test_length_changing_wrapper_is_measured_through_getitem(self):
        """A 1:1 wrapper may still rewrite ``input_ids``; measure what it returns."""
        ds = _TruncatingWrapper([10, 20, 30, 40], cap=16)
        assert LengthGroupedSampler._compute_lengths(ds) == [10, 16, 16, 16]

    def test_permuted_subset_is_grouped_on_its_own_order(self):
        """End to end: grouping must follow the samples the sampler will yield."""
        from torch.utils.data import Subset

        ds = Subset(_make_dataset([8, 128, 16, 64]), [3, 1, 0, 2])
        # ds[i] lengths are [64, 128, 8, 16]; descending order is 128, 64, 16, 8.
        sampler = LengthGroupedSampler(ds, batch_size=1, seed=0, num_replicas=1, rank=0)
        assert sampler.sorted_indices == [1, 0, 3, 2]

    def test_tensor_input_ids(self):
        import torch

        ds = [{"input_ids": torch.arange(n)} for n in (10, 20, 30)]
        assert LengthGroupedSampler._compute_lengths(ds) == [10, 20, 30]

    def test_missing_input_ids_warns(self, caplog):
        ds = [{"text": "a"}, {"text": "b"}]
        with caplog.at_level("WARNING"):
            assert LengthGroupedSampler._compute_lengths(ds) == [0, 0]
        assert "Length grouping will have no effect" in caplog.text

    def test_empty_dataset_does_not_warn(self, caplog):
        with caplog.at_level("WARNING"):
            assert LengthGroupedSampler._compute_lengths([]) == []
        assert "Length grouping will have no effect" not in caplog.text
