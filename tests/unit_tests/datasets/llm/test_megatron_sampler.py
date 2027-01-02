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

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchdata.stateful_dataloader import StatefulDataLoader

from nemo_automodel.components.datasets.llm.megatron.sampler import (
    MegatronPretrainingRandomSampler,
    MegatronPretrainingSampler,
    MegatronSamplerConfig,
)
from nemo_automodel.components.training.step_scheduler import StepScheduler

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("rank", [0, 1])
def test_epoch_budget_includes_complete_microbatches_after_last_global_batch(rank: int) -> None:
    config = MegatronSamplerConfig(micro_batch_size=2, global_batch_size=8)
    sampler = config.build(dataset_len=13, rank=rank, world_size=2)
    loader = DataLoader(TensorDataset(torch.arange(13)), batch_sampler=sampler)
    scheduler = StepScheduler(
        global_batch_size=8, local_batch_size=2, dp_size=2, dataloader=loader, num_epochs=1, preemption_signal=None
    )

    # Only the thirteenth sample is short of a complete data-parallel micro-batch.
    steps = [[batch.tolist() for (batch,) in step] for step in scheduler]
    expected = [[[0, 1], [4, 5]], [[8, 9]]] if rank == 0 else [[[2, 3], [6, 7]], [[10, 11]]]
    assert steps == expected
    assert len(loader) == 3


@pytest.mark.parametrize(
    "rank,drop_last,global_batch_size,pad,expected",
    [
        (0, True, None, False, [[0, 1], [4, 5]]),
        (0, False, 8, False, [[0, 1], [4, 5], [8]]),
        (1, False, 8, False, [[2, 3], [6, 7], []]),
        (0, False, 8, True, [[0, 1], [4, 5], [8, -1], [-4, -5]]),
        (1, False, 8, True, [[2, 3], [6, 7], [-2, -3], [-6, -7]]),
    ],
)
def test_sequential_length_matches_tail_policy(
    rank: int, drop_last: bool, global_batch_size: int | None, pad: bool, expected: list[list[int]]
) -> None:
    sampler = MegatronPretrainingSampler(
        total_samples=9,
        micro_batch_size=2,
        data_parallel_rank=rank,
        data_parallel_size=2,
        global_batch_size=global_batch_size,
        drop_last=drop_last,
        pad_samples_to_global_batch_size=pad,
    )
    assert len(sampler) == len(expected)
    assert list(sampler) == expected


@pytest.mark.parametrize("global_batch_size", [None, 4])
@pytest.mark.parametrize("drop_last", [True, False])
def test_random_length_tracks_remaining_microbatches(global_batch_size: int | None, drop_last: bool) -> None:
    sampler = MegatronPretrainingRandomSampler(
        total_samples=3,
        micro_batch_size=1,
        data_parallel_rank=0,
        data_parallel_size=1,
        drop_last=drop_last,
        global_batch_size=global_batch_size,
    )
    assert len(sampler) == 3
    first = next(iter(sampler))
    assert len(sampler) == 2
    assert sorted(first + [index for batch in sampler for index in batch]) == [0, 1, 2]
    assert len(sampler) == 3


def test_cyclic_sampler_preserves_shuffle_after_partial_iteration() -> None:
    """A new iterator continues at the next micro-batch even across list blocks."""
    sampler = MegatronPretrainingRandomSampler(
        total_samples=10_003, micro_batch_size=3, data_parallel_rank=1, data_parallel_size=2, seed=42
    )
    # Drop one sample, then give each rank 5,001 IDs. The last block is short.
    expected = torch.randperm(5001, generator=torch.Generator().manual_seed(42)) + 5001
    first = next(iter(sampler))
    assert first == expected[:3].tolist()
    assert list(sampler) == expected[3:].view(-1, 3).tolist()


def test_random_sampler_drops_incomplete_first_microbatch() -> None:
    sampler = MegatronSamplerConfig(micro_batch_size=2, global_batch_size=8, dataloader_type="cyclic").build(
        dataset_len=3, rank=0, world_size=2
    )
    assert len(sampler) == 0
    assert next(iter(sampler), None) is None


@pytest.mark.parametrize("size,cut,workers", [(25, 4, 0), (25, 6, 0), (21, 3, 0), (25, 4, 1), (21, 3, 1)])
def test_cyclic_resume_preserves_epoch_shuffle(size: int, cut: int, workers: int) -> None:
    """Restore mid-epoch, at a complete boundary, or during a partial final update."""

    def build():
        config = MegatronSamplerConfig(micro_batch_size=2, global_batch_size=8, dataloader_type="cyclic")
        sampler = config.build(dataset_len=size, rank=1, world_size=2)
        loader = StatefulDataLoader(range(size), batch_sampler=sampler, collate_fn=list, num_workers=workers)
        scheduler = StepScheduler(8, 2, 2, loader, num_epochs=3, preemption_signal=None)
        return loader, scheduler

    def updates(scheduler):
        for epoch in scheduler.epochs:
            scheduler.set_epoch(epoch)
            for group in scheduler:
                yield epoch, group

    loader, scheduler = build()
    stream = updates(scheduler)
    for _ in range(cut):
        next(stream)

    loader_state, scheduler_state = loader.state_dict(), scheduler.state_dict()
    expected = list(stream)
    restored, resumed = build()
    restored.load_state_dict(loader_state)
    resumed.load_state_dict(scheduler_state)
    if workers:
        # An immediate re-save can start prefetching before the next set_epoch.
        from tqdm import tqdm

        resumed.dataloader = tqdm(restored, disable=True)
        restored.state_dict()
    assert list(updates(resumed)) == expected
