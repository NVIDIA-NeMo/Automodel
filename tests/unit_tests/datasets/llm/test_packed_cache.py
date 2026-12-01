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

from pathlib import Path

import pytest
from datasets import Dataset
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import IterableDataset

from nemo_automodel.components.datasets.llm.packed_cache import load_or_pack, packed_dataset_key
from nemo_automodel.components.datasets.loader import DataloaderConfig, NeatPackingConfig, ThdPackingConfig


class _CountingDataset(TorchDataset):
    """Lazily "tokenizing" map-style dataset that counts its ``__getitem__`` calls."""

    def __init__(self, n: int, offset: int = 0):
        self.n, self.offset, self.calls = n, offset, 0

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict:
        if idx >= self.n:
            raise IndexError(idx)
        self.calls += 1
        ids = [self.offset + idx + j for j in range(1 + idx % 5)]
        return {"input_ids": ids, "labels": ids}


class _StreamingDataset(IterableDataset):
    def __iter__(self):
        return iter({"input_ids": [i, i], "labels": [i, i]} for i in range(20))


def _entries(cache_dir: Path) -> list[str]:
    return sorted(path.name for path in cache_dir.iterdir())


@pytest.mark.parametrize(
    "config", [NeatPackingConfig(packed_sequence_size=8), ThdPackingConfig(packed_sequence_size=8)], ids=["neat", "thd"]
)
def test_second_build_loads_the_saved_packs(tmp_path, config):
    config.cache_dir = str(tmp_path)
    first, _ = config.build(_CountingDataset(300))

    dataset = _CountingDataset(300)
    second, _ = config.build(dataset)

    assert second.to_list() == first.to_list()
    assert dataset.calls <= 64  # only the samples the key reads, no repacking
    assert len(_entries(tmp_path)) == 1  # one entry and no staging directory left behind
    assert second.cache_files  # memory-mapped from the entry


def test_key_follows_packing_settings_and_sample_content(tmp_path):
    for size, offset in ((8, 0), (16, 0), (8, 1)):
        NeatPackingConfig(packed_sequence_size=size, cache_dir=str(tmp_path)).build(_CountingDataset(300, offset))

    assert len(_entries(tmp_path)) == 3


def test_cached_packs_match_uncached(tmp_path):
    uncached, _ = NeatPackingConfig(packed_sequence_size=8).build(_CountingDataset(50))
    cached, _ = NeatPackingConfig(packed_sequence_size=8, cache_dir=str(tmp_path)).build(_CountingDataset(50))

    assert cached.to_list() == uncached.to_list()


def test_entry_published_by_another_run_wins(tmp_path):
    key = packed_dataset_key(_CountingDataset(10), {"strategy": "neat"})
    theirs = Dataset.from_dict({"input_ids": [[1, 2]]})
    mine = Dataset.from_dict({"input_ids": [[3, 4]]})

    def pack_while_another_run_publishes():
        theirs.save_to_disk(str(tmp_path / key))
        return mine

    result = load_or_pack(str(tmp_path), key, pack_while_another_run_publishes)

    assert result.to_list() == theirs.to_list()
    assert _entries(tmp_path) == [key]


def test_unusable_cache_dir_packs_without_saving(tmp_path):
    not_a_directory = tmp_path / "cache"
    not_a_directory.write_text("")
    uncached, _ = NeatPackingConfig(packed_sequence_size=8).build(_CountingDataset(50))

    packed, _ = NeatPackingConfig(packed_sequence_size=8, cache_dir=str(not_a_directory)).build(_CountingDataset(50))

    assert packed.to_list() == uncached.to_list()


def test_streaming_dataset_is_packed_without_the_cache(tmp_path):
    packed, _ = NeatPackingConfig(packed_sequence_size=8, cache_dir=str(tmp_path)).build(_StreamingDataset())

    assert len(packed) == 5
    assert _entries(tmp_path) == []


class _RecordingContext:
    """Rank-ordering context stand-in that records whether it is entered."""

    def __init__(self):
        self.entered = False

    def __enter__(self):
        self.entered = True

    def __exit__(self, *exc_info):
        self.entered = False


@pytest.mark.parametrize("cache", [False, True])
def test_dataloader_packs_inside_the_build_context_only_when_caching(tmp_path, monkeypatch, cache):
    context = _RecordingContext()
    packed_while_entered = []

    def fake_neat_pack_dataset(dataset, **_):
        packed_while_entered.append(context.entered)
        return Dataset.from_dict({"input_ids": [[1]], "labels": [[1]], "attention_mask": [[1]], "position_ids": [[0]]})

    monkeypatch.setattr("nemo_automodel.components.datasets.llm.neat_packing.neat_pack_dataset", fake_neat_pack_dataset)

    class _StaticDatasetConfig:
        def build(self):
            return _CountingDataset(10)

    config = DataloaderConfig(
        dataset_config=_StaticDatasetConfig(),
        packing=NeatPackingConfig(packed_sequence_size=8, cache_dir=str(tmp_path) if cache else None),
        shuffle=False,
    )
    config.build(dp_rank=0, dp_world_size=1, dataset_build_context=context)

    assert packed_while_entered == [cache]
