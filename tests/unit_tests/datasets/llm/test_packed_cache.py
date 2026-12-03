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

import errno
import importlib.metadata
import importlib.resources
import os
import pickle
import types
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import datasets.config
import pytest
from datasets import Dataset
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import IterableDataset

from nemo_automodel.components.datasets.llm.packed_cache import load_or_pack, packed_dataset_key
from nemo_automodel.components.datasets.loader import (
    DataloaderConfig,
    NeatPackingConfig,
    ThdPackingConfig,
    make_dataset_config,
)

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


class _ConstantDataset(TorchDataset):
    """``n`` identical samples, so datasets of different lengths have the same sampled rows."""

    def __init__(self, n: int) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict:
        if idx >= self.n:
            raise IndexError(idx)
        return {"input_ids": [1, 2, 3], "labels": [1, 2, 3]}


class _MalformedSampleDataset(TorchDataset):
    """100 four-token samples; reading sample ``bad`` raises, as a malformed record would."""

    def __init__(self, bad: int) -> None:
        self.bad = bad

    def __len__(self) -> int:
        return 100

    def __getitem__(self, idx: int) -> dict:
        if idx >= 100:
            raise IndexError(idx)
        if idx == self.bad:
            raise ValueError(f"malformed sample {idx}")
        return {"input_ids": [idx] * 4, "labels": [idx] * 4}


class _TruncatingDataset(TorchDataset):
    """300 two-token samples, except sample 1, which has 12 tokens cut to ``seq_length``.

    The cache key samples 64 evenly spaced rows of 300, and sample 1 is not one of them.
    """

    def __init__(self, seq_length: int) -> None:
        self.seq_length = seq_length

    def __len__(self) -> int:
        return 300

    def __getitem__(self, idx: int) -> dict:
        if idx >= 300:
            raise IndexError(idx)
        ids = list(range(12 if idx == 1 else 2))[: self.seq_length]
        return {"input_ids": ids, "labels": ids}


@dataclass
class _TruncatingDatasetConfig:
    seq_length: int

    def build(self) -> _TruncatingDataset:
        return _TruncatingDataset(self.seq_length)


def _entries(cache_dir: Path) -> list[str]:
    return sorted(path.name for path in cache_dir.iterdir())


def _deny_lookups(monkeypatch: pytest.MonkeyPatch, entry: Path) -> None:
    """Make status checks of ``entry`` fail as they do in a cache directory without search permission."""
    is_dir = Path.is_dir

    def denied(path: Path, *args: bool, **kwargs: bool) -> bool:
        if path == entry:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        return is_dir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "is_dir", denied)


def _deny_saves(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``save_to_disk`` fail as it does in a cache directory without write permission."""

    def denied(
        self: Dataset,
        dataset_path: str | bytes | os.PathLike,
        max_shard_size: str | int | None = None,
        num_shards: int | None = None,
        num_proc: int | None = None,
        storage_options: dict | None = None,
    ) -> None:
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(dataset_path))

    monkeypatch.setattr(Dataset, "save_to_disk", denied)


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


@pytest.mark.parametrize(
    "config_type,fields,build_args",
    [
        pytest.param(ThdPackingConfig, {"pad_to_multiple_of": 2}, {}, id="thd-pad_to_multiple_of"),
        pytest.param(ThdPackingConfig, {"max_packs": 3}, {}, id="thd-max_packs"),
        pytest.param(ThdPackingConfig, {}, {"pad_token_id": 7}, id="thd-padding_idx"),
        pytest.param(ThdPackingConfig, {}, {"cp_size": 2}, id="thd-cp_size"),
        pytest.param(NeatPackingConfig, {"max_packs": 3}, {}, id="neat-max_packs"),
        pytest.param(NeatPackingConfig, {}, {"pad_token_id": 7}, id="neat-padding_idx"),
    ],
)
def test_changed_packing_setting_misses(
    tmp_path: Path,
    config_type: type[NeatPackingConfig | ThdPackingConfig],
    fields: dict[str, int],
    build_args: dict[str, int],
) -> None:
    config = config_type(packed_sequence_size=8, cache_dir=str(tmp_path))
    first, _ = config.build(_CountingDataset(50))

    changed = replace(config, **fields)
    cached, _ = changed.build(_CountingDataset(50), **build_args)
    uncached, _ = replace(changed, cache_dir=None).build(_CountingDataset(50), **build_args)

    assert uncached.to_list() != first.to_list()  # the setting changes the packs
    assert cached.to_list() == uncached.to_list()


def test_neat_drop_long_samples_misses(tmp_path: Path) -> None:
    NeatPackingConfig(packed_sequence_size=4, cache_dir=str(tmp_path)).build(_CountingDataset(50))

    # Samples of 5 tokens: an uncached build raises, so a cached one must not load the entry above.
    with pytest.raises(ValueError, match="too long"):
        NeatPackingConfig(packed_sequence_size=4, drop_long_samples=False, cache_dir=str(tmp_path)).build(
            _CountingDataset(50)
        )


def test_sample_count_outside_the_sampled_rows_misses(tmp_path: Path) -> None:
    config = NeatPackingConfig(packed_sequence_size=8, cache_dir=str(tmp_path))
    config.build(_ConstantDataset(100))

    cached, _ = config.build(_ConstantDataset(200))
    uncached, _ = NeatPackingConfig(packed_sequence_size=8).build(_ConstantDataset(200))

    assert cached.to_list() == uncached.to_list()
    assert len(_entries(tmp_path)) == 2


def test_packing_code_change_invalidates_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package_name = "nemo_automodel.components.datasets.llm"
    description = {"strategy": "neat"}
    original = packed_dataset_key(_CountingDataset(10), description)
    for module in importlib.resources.files(package_name).iterdir():
        if module.name.endswith(".py"):
            (tmp_path / module.name).write_bytes(module.read_bytes())
    files = importlib.resources.files
    monkeypatch.setattr(importlib.resources, "files", lambda name: tmp_path if name == package_name else files(name))
    assert packed_dataset_key(_CountingDataset(10), description) == original  # the copy reads the same

    with (tmp_path / "neat_packing.py").open("a") as module:
        module.write("\n# A change to the packing code.\n")

    assert packed_dataset_key(_CountingDataset(10), description) != original


def _loader_packs(
    config_type: type[NeatPackingConfig | ThdPackingConfig], cache_dir: str | None, seq_length: int
) -> list[dict]:
    config = DataloaderConfig(
        dataset_config=_TruncatingDatasetConfig(seq_length),
        packing=config_type(packed_sequence_size=16, cache_dir=cache_dir),
        shuffle=False,
    )
    return config.build(dp_rank=0, dp_world_size=1).dataset.to_list()


@pytest.mark.parametrize("config_type", [NeatPackingConfig, ThdPackingConfig])
def test_dataset_setting_outside_the_sampled_rows_misses(
    tmp_path: Path, config_type: type[NeatPackingConfig | ThdPackingConfig]
) -> None:
    first = _loader_packs(config_type, str(tmp_path), seq_length=8)
    assert first == _loader_packs(config_type, None, seq_length=8)
    updated = _loader_packs(config_type, None, seq_length=16)
    assert updated != first  # only sample 1 changes, and the key does not sample it

    assert _loader_packs(config_type, str(tmp_path), seq_length=16) == updated
    assert _loader_packs(config_type, str(tmp_path), seq_length=8) == first
    assert len(_entries(tmp_path)) == 2


def _constant_dataset(n: int) -> _ConstantDataset:
    return _ConstantDataset(n)


def _other_constant_dataset(n: int) -> _ConstantDataset:
    return _ConstantDataset(n)


def _function_target_entries(cache_dir: Path, factory: Callable[[int], _ConstantDataset]) -> list[str]:
    """Build a dataset ``_target_`` with no typed config through the cache, and list the entries afterwards."""
    config = DataloaderConfig(
        dataset_config=make_dataset_config(factory, {"n": 100}),
        packing=NeatPackingConfig(packed_sequence_size=16, cache_dir=str(cache_dir)),
        shuffle=False,
    )
    config.build(dp_rank=0, dp_world_size=1)
    return _entries(cache_dir)


def test_function_target_shares_one_entry_across_processes(tmp_path: Path) -> None:
    # Another rank or a later run imports the factory at another address. A copy of the function object, with
    # the same import path, stands in for it here.
    elsewhere = types.FunctionType(_constant_dataset.__code__, _constant_dataset.__globals__)
    assert repr(elsewhere) != repr(_constant_dataset)

    first = _function_target_entries(tmp_path, _constant_dataset)
    assert len(first) == 1
    assert _function_target_entries(tmp_path, elsewhere) == first
    # Another target whose samples are the same is still another dataset setting.
    assert len(_function_target_entries(tmp_path, _other_constant_dataset)) == 2


def test_cached_packs_match_uncached(tmp_path):
    uncached, _ = NeatPackingConfig(packed_sequence_size=8).build(_CountingDataset(50))
    cached, _ = NeatPackingConfig(packed_sequence_size=8, cache_dir=str(tmp_path)).build(_CountingDataset(50))

    assert cached.to_list() == uncached.to_list()


def test_thd_keeps_positional_document_alignment() -> None:
    config = ThdPackingConfig(8, None, False, 1, 4)
    packed, _ = config.build(_ConstantDataset(2))

    assert packed[0]["seq_lens_padded"] == [4, 4]


def test_neat_keeps_positional_drop_long_samples() -> None:
    config = NeatPackingConfig(2, None, False, 1, False)

    with pytest.raises(ValueError, match="too long"):
        config.build(_ConstantDataset(1))


def test_thd_cache_ignores_unused_metadata(tmp_path: Path) -> None:
    class DatasetWithMetadata(_CountingDataset):
        def __getitem__(self, idx: int) -> dict:
            return {**super().__getitem__(idx), "source_path": Path(f"corpus/{idx}.json")}

    config = ThdPackingConfig(packed_sequence_size=8)
    uncached, _ = config.build(DatasetWithMetadata(8))
    cached_config = replace(config, cache_dir=str(tmp_path))
    cached, _ = cached_config.build(DatasetWithMetadata(8))
    reloaded, _ = cached_config.build(DatasetWithMetadata(8))

    assert cached.to_list() == reloaded.to_list() == uncached.to_list()
    assert len(_entries(tmp_path)) == 1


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


def test_unsearchable_cache_dir_packs_once_without_the_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _deny_lookups(monkeypatch, tmp_path / "key")
    _deny_saves(monkeypatch)
    fresh = Dataset.from_dict({"input_ids": [[2]]})
    calls = []

    def pack() -> Dataset:
        calls.append(True)
        return fresh

    assert load_or_pack(str(tmp_path), "key", pack) is fresh
    assert calls == [True]


def test_lookup_denied_after_a_failed_save_keeps_the_packs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fresh = Dataset.from_dict({"input_ids": [[2]]})
    calls = []

    def pack_while_the_cache_becomes_unsearchable() -> Dataset:
        calls.append(True)
        _deny_lookups(monkeypatch, tmp_path / "key")
        _deny_saves(monkeypatch)
        return fresh

    assert load_or_pack(str(tmp_path), "key", pack_while_the_cache_becomes_unsearchable) is fresh
    assert calls == [True]


def test_streaming_dataset_is_packed_without_the_cache(tmp_path):
    packed, _ = NeatPackingConfig(packed_sequence_size=8, cache_dir=str(tmp_path)).build(_StreamingDataset())

    assert len(packed) == 5
    assert _entries(tmp_path) == []


def test_capped_thd_key_reads_only_samples_that_packing_reads(tmp_path: Path) -> None:
    # One pack of four tokens: THD stops after reading samples 0 and 1, so sample 99 never fails it.
    config = ThdPackingConfig(packed_sequence_size=4, max_packs=1)
    uncached, _ = config.build(_MalformedSampleDataset(bad=99))

    cached, _ = replace(config, cache_dir=str(tmp_path)).build(_MalformedSampleDataset(bad=99))
    hit, _ = replace(config, cache_dir=str(tmp_path)).build(_MalformedSampleDataset(bad=99))

    assert cached.to_list() == hit.to_list() == uncached.to_list()
    assert len(uncached) == 1
    assert hit.cache_files  # capped builds still reuse their entry


@pytest.mark.parametrize("cache", [False, True])
def test_capped_thd_raises_on_a_malformed_sample_it_reads(tmp_path: Path, cache: bool) -> None:
    # THD reads sample 1 to close its one pack; the key samples only sample 0, so packing must raise.
    config = ThdPackingConfig(packed_sequence_size=4, max_packs=1, cache_dir=str(tmp_path) if cache else None)

    with pytest.raises(ValueError, match="malformed sample 1"):
        config.build(_MalformedSampleDataset(bad=1))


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
