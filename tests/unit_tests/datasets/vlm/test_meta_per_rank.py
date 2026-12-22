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
    parsed = [record for rank in range(world_size) for record in _read_jsonl_byte_range(str(path), rank, world_size)]
    assert [record["i"] for record in parsed] == list(range(40))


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
    # Within a few: DistributedSampler pads to equal shares, and per-rank sampling floors.
    for name, ratio in RATIOS.items():
        assert abs(trained[name] - 100 * ratio) <= world_size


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
