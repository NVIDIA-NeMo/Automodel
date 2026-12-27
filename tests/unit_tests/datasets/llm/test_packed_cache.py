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
import json
import os
import pickle
import textwrap
import types
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path
from threading import Barrier

import datasets.config
import pytest
from datasets import Dataset, DatasetDict
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import IterableDataset

from nemo_automodel.components.config.loader import load_yaml_config
from nemo_automodel.components.datasets.llm.packed_cache import dataset_cache_dir, load_or_pack, packed_dataset_key
from nemo_automodel.components.datasets.loader import (
    DataloaderConfig,
    NeatPackingConfig,
    ThdPackingConfig,
    make_dataset_config,
)
from nemo_automodel.recipes._typed_config import RecipeConfig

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


@dataclass
class _StaticDatasetConfig:
    def build(self) -> _CountingDataset:
        return _CountingDataset(10)


def _keep(sample: dict) -> dict:
    return sample


@dataclass
class _MappedDatasetConfig:
    """Dataset settings holding a function, whose repr shows its address."""

    transform: Callable[[dict], dict]

    def build(self) -> _ConstantDataset:
        return _ConstantDataset(10)


@dataclass
class _MappedNeatPackingConfig(NeatPackingConfig):
    """Packing settings holding a function, whose repr shows its address."""

    transform: Callable[[dict], dict] = _keep


def _entries(cache_dir: Path) -> list[str]:
    return sorted(path.name for path in cache_dir.iterdir())


def _deny_lookups(monkeypatch: pytest.MonkeyPatch, entry: Path) -> None:
    """Make status checks of ``entry`` fail as they do in a cache directory without search permission."""
    stat = os.stat

    def denied(
        path: int | str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> os.stat_result:
        if str(path) == str(entry):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        return stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(os, "stat", denied)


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
    config = replace(config, cache_dir=str(tmp_path))
    first, _ = config.build(_CountingDataset(300))

    dataset = _CountingDataset(300)
    second, _ = config.build(dataset)

    assert second.to_list() == first.to_list()
    assert dataset.calls <= 64  # only the samples the key reads, no repacking
    assert len(_entries(tmp_path)) == 1  # one entry and no staging directory left behind
    assert second.cache_files  # memory-mapped from the entry


@pytest.mark.parametrize("config_type", [ThdPackingConfig, NeatPackingConfig])
def test_output_formats_share_one_entry(
    tmp_path: Path, config_type: type[NeatPackingConfig | ThdPackingConfig]
) -> None:
    for output_format in ("thd", "batched"):
        config_type(packed_sequence_size=8, cache_dir=str(tmp_path), output_format=output_format).build(
            _CountingDataset(50)
        )
    assert len(_entries(tmp_path)) == 1


@pytest.mark.parametrize("config_type", [ThdPackingConfig, NeatPackingConfig])
def test_cache_uses_the_selected_hf_dataset_split(
    tmp_path: Path, config_type: type[ThdPackingConfig | NeatPackingConfig]
) -> None:
    dataset = DatasetDict(
        train=Dataset.from_dict({"input_ids": [[1, 2]], "labels": [[11, 12]]}),
        validation=Dataset.from_dict({"input_ids": [[3, 4]], "labels": [[13, 14]]}),
    )
    uncached = config_type(packed_sequence_size=4)
    cached = replace(uncached, cache_dir=str(tmp_path))

    for split in ("train", "validation"):
        expected, _ = uncached.build(dataset, split=split)
        packed, _ = cached.build(dataset, split=split)
        assert packed.to_list() == expected.to_list()
        assert packed.cache_files

    assert len(_entries(tmp_path)) == 2


def test_cache_directory_accepts_a_literal_address_prefix(tmp_path: Path) -> None:
    settings = "DatasetConfig(path='corpus at 0x/archive.jsonl')"
    first = dataset_cache_dir(str(tmp_path), settings)

    assert Path(first).parent == tmp_path
    assert first == dataset_cache_dir(str(tmp_path), settings)


def test_opaque_dataset_factory_does_not_need_a_repr_without_caching() -> None:
    class OpaqueFactory:
        def __repr__(self) -> str:
            raise RuntimeError("This factory has no usable repr")

        def __call__(self) -> _ConstantDataset:
            return _ConstantDataset(2)

    config = DataloaderConfig(dataset_config=make_dataset_config(OpaqueFactory()), shuffle=False)
    loader = config.build(dp_rank=0, dp_world_size=1)

    assert len(loader.dataset) == 2


def test_changed_typed_file_target_invalidates_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nemo_automodel.components.config.loader.ENABLE_USER_MODULES", True)
    cache_dir = tmp_path / "caches"
    yaml_path = tmp_path / "recipe.yaml"

    for token in (1000, 2000):
        dataset_path = tmp_path / f"dataset_{token}.py"
        dataset_path.write_text(
            textwrap.dedent(f"""\
            from dataclasses import dataclass

            @dataclass
            class CustomDatasetConfig:
                count: int

                def build(self):
                    tokens = list(range(self.count))
                    tokens[1] = {token}
                    return [{{"input_ids": [item], "labels": [item]}} for item in tokens]
            """)
        )
        yaml_path.write_text(
            f"dataset:\n  _target_: {dataset_path}:CustomDatasetConfig\n  count: 300\n"
            "dataloader:\n  shuffle: false\npacked_sequence:\n  packed_sequence_size: 300\n"
            f"  cache_dir: {cache_dir}\n"
        )
        config = RecipeConfig(load_yaml_config(yaml_path)).dataloader
        loader = config.build(dp_rank=0, dp_world_size=1)
        assert loader.dataset[0]["input_ids"][:3] == [0, token, 2]

    assert len(_entries(cache_dir)) == 2


@pytest.mark.parametrize("config_type", [NeatPackingConfig, ThdPackingConfig])
@pytest.mark.parametrize("changed_setting", ["vocabulary", "chat_template", "dataset_template_file"])
def test_tokenizer_setting_outside_the_sampled_rows_misses(
    tmp_path: Path, config_type: type[NeatPackingConfig | ThdPackingConfig], changed_setting: str
) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from nemo_automodel.components.datasets.llm.chat_dataset import ChatDatasetConfig

    data_path = tmp_path / "data.jsonl"
    with data_path.open("w") as file:
        for index in range(300):
            # The key's 64 evenly spaced rows skip index 1.
            messages = [
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "rare" if index == 1 else "ordinary"},
            ]
            file.write(json.dumps({"messages": messages}) + "\n")

    template = (
        "{% for message in messages %}{% if message.role == 'assistant' %}"
        "{% generation %}{{ message.content }} {% endgeneration %}"
        "{% else %}{{ message.content }} {% endif %}{% endfor %}"
    )
    cache_dir = tmp_path / "caches"
    template_path = tmp_path / "chat_template.jinja"

    def build(*, changed: bool, cached: bool) -> list[dict]:
        vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "question": 3, "ordinary": 4, "rare": 5, "replacement": 6}
        chat_template = template
        if changed and changed_setting == "vocabulary":
            vocab["rare"], vocab["replacement"] = vocab["replacement"], vocab["rare"]
        if changed and changed_setting != "vocabulary":
            chat_template = template.replace(
                "{% generation %}{{ message.content }}",
                "{% generation %}{{ 'replacement' if message.content == 'rare' else message.content }}",
            )
        raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        dataset_template = None
        if changed_setting == "dataset_template_file":
            template_path.write_text(chat_template)
            dataset_template = str(template_path)
            chat_template = template
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]", chat_template=chat_template
        )
        config = DataloaderConfig(
            dataset_config=ChatDatasetConfig(
                path_or_dataset_id=str(data_path), split="train", chat_template=dataset_template
            ),
            packing=config_type(packed_sequence_size=16, cache_dir=str(cache_dir) if cached else None),
            shuffle=False,
        )
        return config.build(dp_rank=0, dp_world_size=1, tokenizer=tokenizer).dataset.to_list()

    first = build(changed=False, cached=True)
    expected = build(changed=True, cached=False)
    assert expected != first
    assert build(changed=True, cached=True) == expected
    assert build(changed=False, cached=True) == first
    assert len(_entries(cache_dir)) == 2


def test_key_follows_packing_settings_and_sample_content(tmp_path):
    for size, offset in ((8, 0), (16, 0), (8, 1)):
        NeatPackingConfig(packed_sequence_size=size, cache_dir=str(tmp_path)).build(_CountingDataset(300, offset))

    assert len(_entries(tmp_path)) == 3


@pytest.mark.parametrize(
    "config_type,fields,build_args",
    [
        pytest.param(ThdPackingConfig, {"pad_to_multiple_of": 2}, {}, id="thd-pad_to_multiple_of"),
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


@pytest.mark.parametrize(
    "package,module",
    [
        ("nemo_automodel.components.datasets", "loader.py"),
        ("nemo_automodel.components.datasets.llm", "chat_dataset.py"),
    ],
)
def test_dataset_code_change_invalidates_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, package: str, module: str
) -> None:
    settings = {"strategy": "neat"}
    original = packed_dataset_key(_CountingDataset(10), settings)
    for source in importlib.resources.files(package).iterdir():
        if source.name.endswith(".py"):
            (tmp_path / source.name).write_bytes(source.read_bytes())
    files = importlib.resources.files
    monkeypatch.setattr(importlib.resources, "files", lambda name: tmp_path if name == package else files(name))
    assert packed_dataset_key(_CountingDataset(10), settings) == original  # the copy reads the same

    with (tmp_path / module).open("a") as copy:
        copy.write("\n# A change to the dataset code.\n")

    assert packed_dataset_key(_CountingDataset(10), settings) != original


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
    assert len(_entries(tmp_path)) == 2  # one directory per dataset configuration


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


def test_dataset_settings_holding_a_function_raise(tmp_path: Path) -> None:
    config = DataloaderConfig(
        dataset_config=_MappedDatasetConfig(_keep),
        packing=NeatPackingConfig(packed_sequence_size=8, cache_dir=str(tmp_path)),
        shuffle=False,
    )

    with pytest.raises(ValueError, match="differs between processes"):
        config.build(dp_rank=0, dp_world_size=1)
    assert _entries(tmp_path) == []


def test_packing_settings_holding_a_function_raise(tmp_path: Path) -> None:
    config = _MappedNeatPackingConfig(packed_sequence_size=8, cache_dir=str(tmp_path))

    with pytest.raises(ValueError, match="differs between processes"):
        config.build(_CountingDataset(10))
    assert _entries(tmp_path) == []


def test_cached_packs_match_uncached(tmp_path):
    uncached, _ = NeatPackingConfig(packed_sequence_size=8).build(_CountingDataset(50))
    cached, _ = NeatPackingConfig(packed_sequence_size=8, cache_dir=str(tmp_path)).build(_CountingDataset(50))

    assert cached.to_list() == uncached.to_list()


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


def test_concurrent_saves_use_separate_staging_directories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save = Dataset.save_to_disk
    saving = Barrier(2, timeout=15)
    paths = []

    @wraps(save)
    def synchronized_save(self, dataset_path, *args, **kwargs):
        paths.append(dataset_path)
        saving.wait()
        return save(self, dataset_path, *args, **kwargs)

    monkeypatch.setattr(Dataset, "save_to_disk", synchronized_save)
    rows = {"input_ids": [[1, 2], [3, 4]]}

    def build() -> Dataset:
        return load_or_pack(str(tmp_path), "key", lambda: Dataset.from_dict(rows))

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(build)
        second = pool.submit(build)
        assert first.result()[:] == second.result()[:] == rows

    assert len(set(paths)) == 2
    assert _entries(tmp_path) == ["key"]


def test_unusable_cache_dir_packs_without_saving(tmp_path):
    not_a_directory = tmp_path / "cache"
    not_a_directory.write_text("")
    uncached, _ = NeatPackingConfig(packed_sequence_size=8).build(_CountingDataset(50))

    packed, _ = NeatPackingConfig(packed_sequence_size=8, cache_dir=str(not_a_directory)).build(_CountingDataset(50))

    assert packed.to_list() == uncached.to_list()


def test_unsearchable_cache_dir_packs_once_without_the_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Both lookups of the entry, before packing and after the failed save, find it unsearchable.
    _deny_lookups(monkeypatch, tmp_path / "key")
    _deny_saves(monkeypatch)
    fresh = Dataset.from_dict({"input_ids": [[2]]})
    calls = []

    def pack() -> Dataset:
        calls.append(True)
        return fresh

    assert load_or_pack(str(tmp_path), "key", pack) is fresh
    assert calls == [True]


def test_streaming_dataset_with_cache_raises(tmp_path):
    with pytest.raises(TypeError, match="map-style"):
        NeatPackingConfig(packed_sequence_size=8, cache_dir=str(tmp_path)).build(_StreamingDataset())

    assert _entries(tmp_path) == []


def test_capped_thd_does_not_read_unused_suffix(tmp_path: Path) -> None:
    # One pack of four tokens: THD stops after reading samples 0 and 1, so sample 99 never fails it.
    config = ThdPackingConfig(packed_sequence_size=4, max_packs=1)
    uncached, _ = config.build(_MalformedSampleDataset(bad=99))

    with_cache_dir, _ = replace(config, cache_dir=str(tmp_path)).build(_MalformedSampleDataset(bad=99))

    assert with_cache_dir.to_list() == uncached.to_list()
    assert len(uncached) == 1
    assert _entries(tmp_path) == []


def test_capped_thd_rebuilds_when_contributing_file_rows_change(tmp_path: Path) -> None:
    data_path = tmp_path / "records.json"
    cache_dir = tmp_path / "cache"

    class FileDataset(TorchDataset):
        def __init__(self, path: Path) -> None:
            self.rows = json.loads(path.read_text())

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, list[int]]:
            tokens = self.rows[index]
            return {"input_ids": tokens, "labels": tokens}

    config = ThdPackingConfig(packed_sequence_size=4, max_packs=1, cache_dir=str(cache_dir))
    first_row = [1, 2, 3, 4, 5]
    data_path.write_text(json.dumps([first_row, [11, 12, 13, 14], [15, 16], [17, 18], [19, 20], [21, 22]]))
    first, _ = config.build(FileDataset(data_path))
    assert first[0]["input_ids"] == [11, 12, 13, 14]

    data_path.write_text(json.dumps([first_row, [91, 92, 93, 94], [95, 96], [97, 98], [99, 100], [101, 102]]))
    second, _ = config.build(FileDataset(data_path))
    uncached, _ = replace(config, cache_dir=None).build(FileDataset(data_path))

    assert second[0]["input_ids"] == [91, 92, 93, 94]
    assert second.to_list() == uncached.to_list()
    assert not cache_dir.exists()


@pytest.mark.parametrize("cache", [False, True])
def test_capped_thd_raises_on_a_malformed_sample_it_reads(tmp_path: Path, cache: bool) -> None:
    # THD reads sample 1 to close its one pack, so packing must raise.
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


def test_capped_thd_loader_packs_after_leaving_build_context(tmp_path: Path) -> None:
    context = _RecordingContext()

    class OutsideBuildContextDataset(_CountingDataset):
        def __getitem__(self, idx: int) -> dict:
            assert not context.entered
            return super().__getitem__(idx)

    @dataclass
    class DatasetConfig:
        factory: Callable[[int], OutsideBuildContextDataset]

        def build(self) -> OutsideBuildContextDataset:
            return self.factory(20)

    config = DataloaderConfig(
        dataset_config=DatasetConfig(lambda n: OutsideBuildContextDataset(n)),
        packing=ThdPackingConfig(packed_sequence_size=8, max_packs=1, cache_dir=str(tmp_path)),
        shuffle=False,
    )
    loader = config.build(dp_rank=0, dp_world_size=1, dataset_build_context=context)

    assert len(loader.dataset) == 1
    assert _entries(tmp_path) == []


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
