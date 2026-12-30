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

"""Unit tests for PackedBalancedSampler."""

from collections import Counter

import pytest
import torch

from nemo_automodel.components.datasets.llm.packed_balanced_sampler import PackedBalancedSampler


def _make_thd_dataset(doc_len_lists: list[list[int]]) -> list[dict[str, list[int]]]:
    return [{"seq_lens": lens, "input_ids": list(range(sum(lens)))} for lens in doc_len_lists]


def _make_neat_dataset(doc_len_lists: list[list[int]]) -> list[dict[str, list[int]]]:
    rows = []
    for lens in doc_len_lists:
        mask = [doc_id for doc_id, length in enumerate(lens, start=1) for _ in range(length)] + [0, 0]
        rows.append({"attention_mask": mask, "input_ids": list(range(len(mask)))})
    return rows


def test_cost_extraction_thd_neat_sentinels_and_fallbacks():
    doc_lens = [[16], [8, 8], [4, 4, 4, 4]]
    thd = PackedBalancedSampler(_make_thd_dataset(doc_lens), num_replicas=1, rank=0)
    neat = PackedBalancedSampler(_make_neat_dataset(doc_lens), num_replicas=1, rank=0)
    assert thd.costs == neat.costs == [256, 128, 64]

    # -1000 sentinels and 0 padding in seq_lens are ignored.
    sentinel_ds = [{"seq_lens": [8, 4, -1000, 0], "input_ids": [0] * 12}]
    assert PackedBalancedSampler(sentinel_ds, num_replicas=1, rank=0).costs == [80]

    # Binary 1D attention_mask treats all 1s as one sequence; 2D attention_mask falls back to input_ids.
    mixed = [
        {"attention_mask": [1, 1, 1, 0, 0], "input_ids": [0] * 5},
        {"attention_mask": torch.ones((4, 4), dtype=torch.bool), "input_ids": [0] * 4},
        {"input_ids": [0] * 5},
    ]
    assert PackedBalancedSampler(mixed, num_replicas=1, rank=0).costs == [9, 16, 25]


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_disjoint_equal_length_sharding_and_epoch_determinism(world_size: int):
    templates = [[16], [8, 8], [4, 4, 4, 4], [2] * 8]
    ds = _make_thd_dataset([templates[i % len(templates)] for i in range(32)])

    samplers = [PackedBalancedSampler(ds, seed=7, num_replicas=world_size, rank=r) for r in range(world_size)]
    per_rank = [list(s) for s in samplers]
    assert len({len(x) for x in per_rank}) == 1
    assert Counter(i for xs in per_rank for i in xs) == Counter(range(32))

    assert [list(s) for s in samplers] == per_rank
    for s in samplers:
        s.set_epoch(1)
    epoch1 = [list(s) for s in samplers]
    assert Counter(i for xs in epoch1 for i in xs) == Counter(range(32))
    assert epoch1 != per_rank


def test_empty_and_small_datasets_with_drop_last_false():
    empty = PackedBalancedSampler([], num_replicas=4, rank=0, drop_last=False)
    assert len(empty) == 0 and list(empty) == []

    # n = 1 < num_replicas = 4: drop_last=True yields 0; drop_last=False pads cyclically without crashing.
    ds1 = _make_thd_dataset([[16]])
    for r in range(4):
        s_drop = PackedBalancedSampler(ds1, num_replicas=4, rank=r, drop_last=True)
        assert len(s_drop) == 0 and list(s_drop) == []
        s_keep = PackedBalancedSampler(ds1, num_replicas=4, rank=r, drop_last=False)
        assert len(s_keep) == 1 and list(s_keep) == [0]


def test_wave_balancing_reduces_attention_skew_vs_random():
    doc_lens = [[16]] * 4 + [[8, 8]] * 4 + [[2] * 8] * 8
    ds = _make_thd_dataset(doc_lens)
    samplers = [PackedBalancedSampler(ds, seed=0, num_replicas=4, rank=r, window_steps=4) for r in range(4)]
    rank_costs = [[samplers[0].costs[i] for i in list(s)] for s in samplers]

    assert [sum(c) for c in rank_costs] == [448, 448, 448, 448]
    for step in range(4):
        assert len({rank_costs[r][step] for r in range(4)}) == 1


def test_state_dict_resave_and_set_epoch_cursor_reset():
    ds = _make_thd_dataset([[16], [8, 8], [4] * 4, [2] * 8] * 4)
    s = PackedBalancedSampler(ds, seed=3, num_replicas=2, rank=1)
    full = list(s)

    it = iter(s)
    prefix = [next(it), next(it), next(it)]
    state = s.state_dict()
    assert state == {"yielded": 3, "epoch": 0}

    restored = PackedBalancedSampler(ds, seed=3, num_replicas=2, rank=1)
    restored.load_state_dict(state)
    # Re-saving before iterating preserves the loaded offset.
    assert restored.state_dict() == state
    assert prefix + list(restored) == full

    # Advancing epoch after load_state_dict clears the previous epoch's resume offset.
    restored.load_state_dict(state)
    restored.set_epoch(1)
    assert restored.state_dict() == {"yielded": 0, "epoch": 1}
    assert len(list(restored)) == len(full)

    # Exhausting epoch 0 then calling set_epoch(1) resets the live cursor before iteration.
    live = PackedBalancedSampler(ds, seed=3, num_replicas=2, rank=1)
    _ = list(live)
    live.set_epoch(1)
    snap = live.state_dict()
    assert snap == {"yielded": 0, "epoch": 1}
    fresh = PackedBalancedSampler(ds, seed=3, num_replicas=2, rank=1)
    fresh.load_state_dict(snap)
    assert list(fresh) == list(live)


def test_reserves_incomplete_batch_tail_before_cost_sorting():
    # 6 packs across 2 DP ranks (3 packs/rank) with local batch_size=2:
    # 4 heavy packs (1x8) and 2 light packs (4x2). Reserving the partial tail from epoch
    # order keeps cost sorting from always putting the 2 light packs in the dropped tail.
    ds = _make_thd_dataset([[8], [8], [8], [8], [2, 2, 2, 2], [2, 2, 2, 2]])
    dropped_tails = set()
    for seed in (0, 7):
        for epoch in (0, 1, 2):
            samplers = [PackedBalancedSampler(ds, batch_size=2, seed=seed, num_replicas=2, rank=r) for r in range(2)]
            for s in samplers:
                s.set_epoch(epoch)
            per_rank = [list(s) for s in samplers]
            # Every rank yields 3 packs; keeping all packs preserves all 6 indices.
            assert Counter(i for xs in per_rank for i in xs) == Counter(range(6))
            # Tail dropped by DataLoader(drop_last=True) is the 3rd pack on each rank.
            dropped_tails.add(frozenset(xs[2] for xs in per_rank))
    assert len(dropped_tails) > 1


def test_honors_shuffle_false_and_stable_equal_cost_ties():
    ds = _make_thd_dataset([[8], [4, 4], [2] * 4, [8], [4, 4], [2] * 4])
    # shuffle=False with world_size=1 preserves exact source order across seeds/epochs.
    for seed in (0, 7):
        s = PackedBalancedSampler(ds, seed=seed, num_replicas=1, rank=0, shuffle=False)
        for epoch in (0, 1, 2):
            s.set_epoch(epoch)
            assert list(s) == [0, 1, 2, 3, 4, 5]

    # shuffle=True with equal-cost packs breaks ties via shuffled incoming order (not index).
    eq_ds = _make_thd_dataset([[8]] * 4)
    schedules = set()
    for seed in (0, 1, 2, 3):
        for epoch in (0, 1):
            pair = []
            for r in range(2):
                s = PackedBalancedSampler(eq_ds, seed=seed, num_replicas=2, rank=r, shuffle=True)
                s.set_epoch(epoch)
                pair.append(tuple(s))
            schedules.add(tuple(pair))
    assert len(schedules) > 1


def test_columnar_fast_paths_for_seq_lens_and_attention_mask():
    class ColumnarThd:
        column_names = ("seq_lens", "input_ids")

        def __len__(self):
            return 2

        def __getitem__(self, key):
            if key == "seq_lens":
                return [torch.tensor([16]), torch.tensor([8, 8])]
            raise AssertionError("row-by-row fallback should not be called")

    class ColumnarNeat:
        column_names = ("attention_mask", "input_ids")

        def __len__(self):
            return 2

        def __getitem__(self, key):
            if key == "attention_mask":
                return [[1, 1, 1, 2, 2, 0], [1, 1, 1, 1, 0, 0]]
            raise AssertionError("row-by-row fallback should not be called")

    assert PackedBalancedSampler(ColumnarThd(), num_replicas=1, rank=0).costs == [256, 128]
    assert PackedBalancedSampler(ColumnarNeat(), num_replicas=1, rank=0).costs == [13, 16]


def test_parallel_aware_dataloader_wires_balance_packed_ranks():
    pytest.importorskip("torchdata")
    from nemo_automodel.components.datasets.loader import ParallelAwareDataloader

    ds = _make_thd_dataset([[16], [8, 8], [4] * 4, [2] * 8] * 2)
    dl = ParallelAwareDataloader(
        ds,
        dp_rank=0,
        dp_world_size=2,
        batch_size=2,
        balance_packed_ranks=True,
        collate_fn=lambda xs: xs,
    )
    assert isinstance(dl.sampler, PackedBalancedSampler)
    assert len(list(dl)) == 2

    with pytest.raises(ValueError, match="mutually exclusive"):
        ParallelAwareDataloader(
            ds, dp_rank=0, dp_world_size=2, batch_size=1, group_by_length=True, balance_packed_ranks=True
        )
