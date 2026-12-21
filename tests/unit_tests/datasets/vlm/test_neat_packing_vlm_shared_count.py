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

"""Ranks holding the same samples split packing's length estimation and still build one plan."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nemo_automodel.components.datasets.vlm.neat_packing_vlm import neat_pack_dataset_vlm

pytestmark = [pytest.mark.cpu_only, pytest.mark.timeout(120)]

N_SAMPLES = 9


class CountingProcessor:
    """Counts a sample's tokens from the number in its text and records which samples it counted."""

    def __init__(self, fail_on: int | None = None) -> None:
        self.counted: list[int] = []
        self.fail_on = fail_on

    def estimate_packed_tokens(self, conversation: list[dict]) -> tuple[int, int]:
        index = int(conversation[0]["content"].split()[1])
        if index == self.fail_on:
            raise ValueError(f"cannot count sample {index}")
        self.counted.append(index)
        return 10 + 7 * (index % 100), 0


class _Samples(list):
    """Raw samples standing in for PreTokenizedDatasetWrapper, whose fake-image flag the packer reads."""

    inject_fake_images = False


def _samples(offset: int = 0) -> list[dict]:
    return [
        {"conversation": [{"role": "user", "content": f"sample {offset + i}"}, {"role": "assistant", "content": "ok"}]}
        for i in range(N_SAMPLES)
    ]


def _plan(samples: list[dict], processor: CountingProcessor) -> list[list[int]]:
    packed = neat_pack_dataset_vlm(
        _Samples(samples), pack_size=128, ds_raw=samples, processor=processor, balance_media_tokens=False
    )
    return sorted(sorted(bin_) for bin_ in packed.bins)


def shared_count_worker(rank: int, folder: str, expected: list[list[int]]) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + str(Path(folder) / "rendezvous"),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        # The same samples on both ranks: each counts every other one, and both get the one-process plan.
        processor = CountingProcessor()
        assert _plan(_samples(), processor) == expected
        assert processor.counted == list(range(rank, N_SAMPLES, 2))

        # Each rank holds its own shard (shard_data): each counts all of its samples.
        processor = CountingProcessor()
        assert _plan(_samples(offset=100 * rank), processor) == expected
        assert processor.counted == [100 * rank + i for i in range(N_SAMPLES)]

        # A failure on one rank stops both, instead of leaving the other waiting for its counts.
        error, message = (ValueError, "cannot count sample 3") if rank == 1 else (RuntimeError, "another rank")
        with pytest.raises(error, match=message):
            _plan(_samples(), CountingProcessor(fail_on=3))
    finally:
        dist.destroy_process_group()


def test_ranks_split_length_estimation_and_build_the_same_plan(tmp_path: Path) -> None:
    processor = CountingProcessor()
    expected = _plan(_samples(), processor)
    assert processor.counted == list(range(N_SAMPLES))
    mp.spawn(shared_count_worker, args=(str(tmp_path), expected), nprocs=2, join=True)
