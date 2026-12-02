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

import importlib.metadata
import os
import pickle
from contextlib import contextmanager
from pathlib import Path

import datasets.config
import pytest
from datasets import Dataset
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import IterableDataset

from nemo_automodel.components.datasets.llm.packed_cache import load_or_pack, packed_dataset_key
from nemo_automodel.components.datasets.loader import DataloaderConfig, NeatPackingConfig, ThdPackingConfig

pytestmark = pytest.mark.cpu_only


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
@pytest.mark.parametrize("one_shot", [False, True])
def test_dataloader_packs_inside_the_build_context_only_when_caching(tmp_path, monkeypatch, cache, one_shot):
    context = _RecordingContext()
    packed_while_entered = []

    @contextmanager
    def once():
        with context:
            yield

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
    config.build(dp_rank=0, dp_world_size=1, dataset_build_context=once() if one_shot else context)

    assert packed_while_entered == [cache]
    assert not context.entered


class _OptionalMaskDataset(TorchDataset):
    def __init__(self, mask: int) -> None:
        self.mask = mask

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> dict:
        if index >= 2:
            raise IndexError(index)
        if index == 0:
            return {"input_ids": [1], "labels": [11]}
        return {"input_ids": [2], "labels": [22], "loss_mask": [self.mask]}


@pytest.mark.parametrize("config_type", [NeatPackingConfig, ThdPackingConfig])
def test_sampled_optional_masks_invalidate_cache(
    tmp_path: Path, config_type: type[NeatPackingConfig | ThdPackingConfig]
) -> None:
    config = config_type(packed_sequence_size=4, cache_dir=str(tmp_path))
    masked, _ = config.build(_OptionalMaskDataset(0))
    cached_changed, _ = config.build(_OptionalMaskDataset(1))
    uncached_changed, _ = config_type(packed_sequence_size=4).build(_OptionalMaskDataset(1))

    assert cached_changed.to_list() == uncached_changed.to_list()
    assert cached_changed.to_list() != masked.to_list()
    assert len(_entries(tmp_path)) == 2


@pytest.mark.parametrize(
    "filename,manifest",
    [
        ("state.json", "{}"),
        ("state.json", "null"),
        ("state.json", '{"_data_files": []}'),
        ("dataset_info.json", "null"),
        ("dataset_info.json", "[]"),
        ("dataset_info.json", '{"features": []}'),
    ],
)
def test_unreadable_manifest_rebuilds_in_memory(tmp_path: Path, filename: str, manifest: str) -> None:
    key = "corrupt"
    Dataset.from_dict({"input_ids": [[1]]}).save_to_disk(str(tmp_path / key))
    (tmp_path / key / filename).write_text(manifest)
    fresh = Dataset.from_dict({"input_ids": [[2]]})
    calls = []

    def pack() -> Dataset:
        calls.append(True)
        return fresh

    result = load_or_pack(str(tmp_path), key, pack)

    assert result is fresh
    assert calls == [True]


def test_unreadable_concurrent_winner_keeps_our_result(tmp_path: Path) -> None:
    key = "winner"
    mine = Dataset.from_dict({"input_ids": [[3, 4]]})

    def publish_unreadable_winner() -> Dataset:
        Dataset.from_dict({"input_ids": [[1, 2]]}).save_to_disk(str(tmp_path / key))
        (tmp_path / key / "state.json").write_text("{}")
        return mine

    result = load_or_pack(str(tmp_path), key, publish_unreadable_winner)

    assert result is mine
    assert _entries(tmp_path) == [key]


def test_failed_reload_after_publication_keeps_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mine = Dataset.from_dict({"input_ids": [[3, 4]]})

    def cannot_read(
        dataset_path: str | bytes | os.PathLike,
        keep_in_memory: bool | None = None,
        storage_options: dict | None = None,
    ) -> Dataset:
        raise OSError("storage became unreadable")

    monkeypatch.setattr(Dataset, "load_from_disk", staticmethod(cannot_read))

    assert load_or_pack(str(tmp_path), "unreadable", lambda: mine) is mine


def test_empty_packed_result_does_not_publish_unloadable_entry(tmp_path: Path) -> None:
    uncached, _ = NeatPackingConfig(packed_sequence_size=8, max_packs=0).build(_CountingDataset(10))
    cached, _ = NeatPackingConfig(packed_sequence_size=8, max_packs=0, cache_dir=str(tmp_path)).build(
        _CountingDataset(10)
    )

    assert cached.to_list() == uncached.to_list() == []
    assert cached.features == uncached.features
    assert _entries(tmp_path) == []


def test_cache_forces_mmap_despite_global_in_memory_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(datasets.config, "IN_MEMORY_MAX_SIZE", 1 << 30)
    packed = Dataset.from_dict({"input_ids": [list(range(1000))] * 100})
    miss = load_or_pack(str(tmp_path), "mapped", lambda: packed)

    def unexpected_pack() -> Dataset:
        raise AssertionError("A readable cache hit must not pack again")

    hit = load_or_pack(str(tmp_path), "mapped", unexpected_pack)

    for result in (miss, hit):
        assert result.cache_files
        assert result.to_list() == packed.to_list()
        assert len(pickle.dumps(result)) < 10_000


@pytest.mark.parametrize("config_type", [NeatPackingConfig, ThdPackingConfig])
def test_hf_map_dataset_is_cached(tmp_path: Path, config_type: type[NeatPackingConfig | ThdPackingConfig]) -> None:
    source = Dataset.from_dict({"input_ids": [[1, 2], [3]], "labels": [[11, 22], [33]]})
    config = config_type(packed_sequence_size=4, cache_dir=str(tmp_path))
    first, _ = config.build(source)
    second, _ = config.build(source)
    expected, _ = config_type(packed_sequence_size=4).build(source)

    assert first.to_list() == second.to_list() == expected.to_list()
    assert first.cache_files and second.cache_files
    assert len(_entries(tmp_path)) == 1


def test_dependency_version_invalidates_key(monkeypatch: pytest.MonkeyPatch) -> None:
    original_version = importlib.metadata.version
    description = {"strategy": "neat", "split": ["train"]}
    original = packed_dataset_key(_CountingDataset(10), description)

    def changed_version(distribution_name: str) -> str:
        version = original_version(distribution_name)
        return version + ".changed" if distribution_name == "datasets" else version

    monkeypatch.setattr(importlib.metadata, "version", changed_version)

    assert packed_dataset_key(_CountingDataset(10), description) != original


def test_cache_hit_refreshes_modification_time(tmp_path: Path) -> None:
    packed = Dataset.from_dict({"input_ids": [[1, 2]]})
    load_or_pack(str(tmp_path), "mtime", lambda: packed)
    entry = tmp_path / "mtime"
    os.utime(entry, (1, 1))

    load_or_pack(str(tmp_path), "mtime", lambda: packed)

    assert entry.stat().st_mtime > 1
