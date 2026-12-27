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

"""VLM meta datasets are split across data-parallel ranks once, at their sample ratios."""

import json
from collections import Counter
from datetime import timedelta
from pathlib import Path

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler

from nemo_automodel.components.datasets.vlm.datasets import MetaDatasetConfig, _read_jsonl_byte_range
from nemo_automodel.components.datasets.vlm.loader import RankLocalSampler, _data_parallel_sampler

pytestmark = [pytest.mark.cpu_only, pytest.mark.timeout(120)]

RATIOS = {"full": 1.0, "half": 0.5, "double": 2.0}


def _write_sources(folder: Path, rows: int = 100) -> Path:
    """Write one JSONL source per ratio in RATIOS, ``rows`` records each, and their meta JSON."""
    meta = {}
    for name, ratio in RATIOS.items():
        records = [
            {"messages": [{"role": "user", "content": f"{name} {i}"}, {"role": "assistant", "content": "ok"}]}
            for i in range(rows)
        ]
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
        meta[name] = {"file_name": f"{name}.jsonl", "sample_ratio": ratio}
    (folder / "meta.json").write_text(json.dumps(meta))
    return folder / "meta.json"


def _source(example: dict) -> str:
    return example["conversation"][0]["content"][0]["text"].split()[0]


@pytest.mark.parametrize("world_size", [1, 2, 3, 5, 8])
def test_byte_ranges_parse_every_line_once(tmp_path: Path, world_size: int) -> None:
    # Lines of uneven length, multibyte text, blank lines, one line spanning several
    # ranks' ranges, and no final newline.
    records = [{"i": i, "text": "é" * (i % 7) + "x" * (5000 if i == 17 else i * 37 % 300)} for i in range(40)]
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    lines[10:10] = [""]
    lines[25:25] = ["   "]
    path = tmp_path / "data.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    parsed = [line for rank in range(world_size) for line in _read_jsonl_byte_range(str(path), rank, world_size)]
    assert [record["i"] for _, record in parsed] == list(range(40))
    # Offsets are each line's position in the file, so they don't depend on the rank count.
    data = path.read_bytes()
    assert all(json.loads(data[offset:].split(b"\n", 1)[0]) == record for offset, record in parsed)


def test_without_shard_data_every_rank_builds_the_same_samples(tmp_path: Path) -> None:
    config = MetaDatasetConfig(path_or_dataset=str(_write_sources(tmp_path)))
    built = [config.build(rank=rank, world_size=4) for rank in range(4)]
    assert all(dataset == built[0] for dataset in built[1:])
    assert Counter(map(_source, built[0])) == {"full": 100, "half": 50, "double": 200}


@pytest.mark.parametrize("shard_data", [False, True])
def test_each_pass_trains_every_source_at_its_ratio(tmp_path: Path, shard_data: bool) -> None:
    config = MetaDatasetConfig(path_or_dataset=str(_write_sources(tmp_path)), shard_data=shard_data)
    world_size, trained = 4, Counter()
    for rank in range(world_size):
        dataset = config.build(rank=rank, world_size=world_size)
        sampler = _data_parallel_sampler(
            dataset, config, dp_rank=rank, dp_world_size=world_size, shuffle=True, process_group=None
        )
        assert isinstance(sampler, RankLocalSampler if shard_data else DistributedSampler)
        trained.update(_source(dataset[index]) for index in sampler)
    # One pass over every rank trains each source at its ratio: 100, 50 and 200 samples.
    # Within a few without shard_data (DistributedSampler pads to equal shares). With it,
    # each of the 100 "half" lines is kept with probability 0.5, so within three standard
    # deviations (15); whole ratios are exact.
    assert trained["full"] == 100 and abs(trained["double"] - 200) <= world_size
    assert abs(trained["half"] - 50) <= (15 if shard_data else world_size)


@pytest.mark.parametrize("ratio", [0.25, 1.5])
def test_a_small_source_keeps_its_share_however_many_ranks_split_it(tmp_path: Path, ratio: float) -> None:
    # Per-rank sampling used to keep at least one sample per rank (ratios below 1) and
    # drop each rank's fractional extra (above 1), so small sources drifted with the
    # rank count. Each line's copies now depend only on the line.
    records = [
        {"messages": [{"role": "user", "content": f"q {i}"}, {"role": "assistant", "content": "ok"}]}
        for i in range(120)
    ]
    (tmp_path / "small.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
    (tmp_path / "meta.json").write_text(json.dumps({"small": {"file_name": "small.jsonl", "sample_ratio": ratio}}))
    config = MetaDatasetConfig(path_or_dataset=str(tmp_path / "meta.json"), shard_data=True)
    kept = {
        world_size: Counter(
            example["conversation"][0]["content"][0]["text"]
            for rank in range(world_size)
            for example in config.build(rank=rank, world_size=world_size)
        )
        for world_size in (2, 8, 64, 512)
    }
    assert all(counts == kept[2] for counts in kept.values())
    # 120 lines at the ratio: 30 or 180 in expectation, within three standard deviations.
    assert abs(sum(kept[2].values()) - 120 * ratio) <= 3 * (120 * (ratio % 1) * (1 - ratio % 1)) ** 0.5


def test_rank_local_sampler_reshuffles_each_epoch() -> None:
    sampler = RankLocalSampler(10, 7)
    first = list(sampler)
    assert len(first) == len(sampler) == 7 and len(set(first)) == 7 and set(first) <= set(range(10))
    assert list(sampler) == first
    sampler.set_epoch(1)
    assert list(sampler) != first
    assert list(RankLocalSampler(10, 7, shuffle=False)) == list(range(7))
    with pytest.raises(ValueError, match="num_samples"):
        RankLocalSampler(3, 4)


@pytest.mark.parametrize("epoch", [0, 1])
def test_ranks_are_at_the_same_place_of_their_datasets(epoch: int) -> None:
    # Packs are sorted by cost, so ranks only get similar ones together if their orders agree,
    # even though their datasets differ in length.
    lengths, fewest = [1000, 1003, 1041], 1000
    orders = []
    for length in lengths:
        sampler = RankLocalSampler(length, fewest)
        sampler.set_epoch(epoch)
        order = list(sampler)
        assert len(set(order)) == fewest and 0 <= min(order) and max(order) < length
        orders.append([index / length for index in order])
    for places in zip(*orders):
        assert max(places) - min(places) < 2 / fewest


def test_the_samples_left_out_change_between_epochs() -> None:
    sampler = RankLocalSampler(13, 10)
    left_out = set()
    for epoch in range(40):
        sampler.set_epoch(epoch)
        left_out |= set(range(13)) - set(sampler)
    assert len(left_out) > 3


@pytest.mark.parametrize("length", [20, 25, 30, 100])
def test_every_sample_is_drawn_in_some_epoch(length: int) -> None:
    # Also when a rank holds two or more times as many samples as it draws in an epoch.
    sampler = RankLocalSampler(length, 10)
    drawn = set()
    for epoch in range(200):
        sampler.set_epoch(epoch)
        order = list(sampler)
        assert len(set(order)) == 10
        drawn |= set(order)
    assert drawn == set(range(length))


def test_rank_local_sampler_with_nothing_to_sample() -> None:
    assert list(RankLocalSampler(3, 0)) == []


def _fewest_worker(rank: int, folder: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method="file://" + str(Path(folder) / "rendezvous"),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        dataset = list(range(10 + 3 * rank))  # rank 0 holds 10 samples, rank 1 holds 13
        config = MetaDatasetConfig(path_or_dataset="unused.json", shard_data=True)
        sampler = _data_parallel_sampler(
            dataset, config, dp_rank=rank, dp_world_size=2, shuffle=True, process_group=None
        )
        indices = list(sampler)
        assert len(sampler) == len(indices) == 10
        assert len(set(indices)) == 10 and set(indices) <= set(dataset)
    finally:
        dist.destroy_process_group()


def test_partitioned_ranks_take_the_same_number_of_samples(tmp_path: Path) -> None:
    mp.spawn(_fewest_worker, args=(str(tmp_path),), nprocs=2, join=True)
