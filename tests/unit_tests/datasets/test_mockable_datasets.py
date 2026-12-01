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

"""Pretraining datasets serve mock tokens with ``mock: true`` and read no files."""

import inspect
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.datasets.llm import megatron_dataset, nanogpt_dataset
from nemo_automodel.components.datasets.llm.megatron.gpt_dataset import GPTDataset
from nemo_automodel.components.datasets.llm.megatron_dataset import MegatronPretraining, MegatronPretrainingConfig
from nemo_automodel.components.datasets.llm.nanogpt_dataset import NanogptDataset, NanogptDatasetConfig
from nemo_automodel.components.datasets.llm.neat_packing import neat_pack_dataset
from nemo_automodel.components.datasets.loader import DatasetBuildSchedule, make_dataset_config
from nemo_automodel.components.datasets.mockable import MockableDataset, MockableDatasetConfig, MockSamples
from nemo_automodel.recipes._typed_config import RecipeConfig

pytestmark = pytest.mark.cpu_only

SPECIAL_IDS = [0, 1, 2]
TOKENIZER = SimpleNamespace(vocab_size=64, all_special_ids=SPECIAL_IDS, pad_token_id=0, eos_token_id=1)
SCHEDULE = DatasetBuildSchedule(local_batch_size=2, global_batch_size=8, max_steps=5, val_check_interval=2)
MEGATRON = "nemo_automodel.components.datasets.llm.megatron_dataset.MegatronPretraining"
NANOGPT = "nemo_automodel.components.datasets.llm.nanogpt_dataset.NanogptDataset"


def test_mock_samples_walk_the_vocabulary_without_the_excluded_ids():
    samples = MockSamples(8, length=5, excluded_ids=[0, 3, 100], num_samples=4)

    assert samples[0].tolist() == [1, 2, 4, 5, 6]
    # The walk wraps around the vocabulary.
    assert samples[1].tolist() == [7, 1, 2, 4, 5]
    assert samples[0].dtype == np.int64
    assert len(samples) == 4
    # A finite set of samples ends, so iterating its dataset ends; negative indices count from the end.
    assert samples[-1].tolist() == samples[3].tolist()
    with pytest.raises(IndexError):
        samples[4]
    assert MockSamples(8, length=5)[1000].size == 5
    with pytest.raises(ValueError, match="read-only"):
        samples[0][0] = 7
    with pytest.raises(ValueError, match="no token id is left"):
        MockSamples(2, length=4, excluded_ids=[0, 1])
    with pytest.raises(TypeError, match="no length"):
        len(MockSamples(8, length=5))


class _Real(MockableDataset):
    """A dataset that reads its data and has no mock methods."""

    def __init__(self, path: str) -> None:
        self.path = path

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> str:
        return f"{self.path}[{index}]"


class _Mockable(_Real):
    def mock_len(self) -> int:
        return len(self.mock_samples)

    def mock_getitem(self, idx: int) -> list[int]:
        return self.mock_samples[idx].tolist()


def test_the_mock_knob_skips_init_and_swaps_in_the_mock_methods():
    samples = MockSamples(8, length=3, num_samples=5)

    mock = _Mockable("data", mock=samples)

    assert mock.is_mock and mock.mock_samples is samples
    assert not hasattr(mock, "path")
    assert len(mock) == 5
    assert mock[1] == samples[1].tolist()
    real = _Mockable("data")
    assert not real.is_mock and len(real) == 1 and real[1] == "data[1]"
    # mocked() is the typed form of the knob, and needs no data arguments.
    typed = _Mockable.mocked(samples)
    assert typed.is_mock and not hasattr(typed, "path") and len(typed) == 5
    with pytest.raises(TypeError, match="_Real cannot serve mock data"):
        _Real.mocked(samples)
    # The knob leaves the signature of the dataset's own __init__ as it is.
    assert list(inspect.signature(_Real).parameters) == ["path"]


def test_a_dataset_without_mock_methods_loads_its_data_and_warns(caplog):
    with caplog.at_level(logging.WARNING):
        dataset = _Real("data", mock=MockSamples(8, length=3))

    assert not dataset.is_mock and dataset[0] == "data[0]"
    assert "_Real cannot serve mock data, so it loads its data" in caplog.text


def test_the_config_s_mock_samples_walk_the_tokenizer_s_vocabulary_without_its_special_tokens():
    def walk(config: MockableDatasetConfig, tokenizer: SimpleNamespace | None, length: int) -> list[int]:
        return config.mock_samples(tokenizer, length)[0].tolist()

    assert walk(MockableDatasetConfig(mock=True), TOKENIZER, 61) == list(range(3, 64))
    assert walk(MockableDatasetConfig(mock=True, mock_vocab_size=5), TOKENIZER, 6) == [3, 4, 3, 4, 3, 4]
    assert walk(MockableDatasetConfig(mock=True, mock_vocab_size=3), None, 3) == [0, 1, 2]
    with pytest.raises(ValueError, match="mock_vocab_size"):
        MockableDatasetConfig(mock=True).mock_samples(None, 3)


def test_mock_is_a_field_only_of_datasets_that_can_mock():
    config = make_dataset_config(MEGATRON, {"paths": "/missing/text_document", "mock": True})
    assert isinstance(config, MegatronPretrainingConfig) and config.mock

    with pytest.raises(TypeError, match="unexpected dataset config field.*mock"):
        make_dataset_config("nemo_automodel.components.datasets.llm.hellaswag.HellaSwag", {"mock": True})


def _megatron_mock(split: str = "train", schedule: DatasetBuildSchedule = SCHEDULE, **fields) -> GPTDataset:
    fields = {"paths": "/missing/text_document", "seq_length": 16, **fields}
    config = MegatronPretrainingConfig(splits_to_build=split, mock=True, **fields)
    return config.build(tokenizer=TOKENIZER, training_schedule=schedule)


@pytest.mark.parametrize(
    "split, fields, expected",
    [
        ("train", {}, 40),
        ("train", {"num_train_samples": 100}, 100),
        ("validation", {"num_val_samples": 7}, 7),
        ("test", {"num_test_samples": 9}, 9),
    ],
)
def test_a_mock_split_is_as_long_as_the_run_s_draw_from_it(split, fields, expected):
    dataset = _megatron_mock(split, **fields)

    assert isinstance(dataset, GPTDataset) and dataset.is_mock
    assert len(dataset) == expected


@pytest.mark.parametrize(
    "split, schedule, match",
    [
        ("train", DatasetBuildSchedule(2, 8, None, None), "max_steps or num_train_samples"),
        ("validation", SCHEDULE, "num_val_samples"),
        ("test", SCHEDULE, "num_test_samples"),
        (None, SCHEDULE, "set splits_to_build"),
        (["train"], SCHEDULE, "set splits_to_build"),
    ],
)
def test_mock_megatron_data_needs_one_split_of_known_size(split, schedule, match):
    with pytest.raises(ValueError, match=match):
        _megatron_mock(split, schedule)


def test_mock_samples_are_what_the_real_dataset_makes_of_their_tokens(monkeypatch):
    # The settings the real dataset uses, from a MegatronPretraining over missing files.
    monkeypatch.setattr(megatron_dataset, "compile_helper", lambda: None)
    monkeypatch.setattr(megatron_dataset, "validate_dataset_asset_accessibility", lambda *args, **kwargs: None)
    real = MegatronPretraining(paths=["/missing/text_document"], seq_length=16, tokenizer=TOKENIZER)
    dataset = _megatron_mock()
    # A real GPTDataset whose documents hold the mock token ids.
    gpt_dataset = GPTDataset.__new__(GPTDataset)
    gpt_dataset.config = real.gpt_dataset_config
    gpt_dataset.masks_and_position_ids_are_cacheable = False
    gpt_dataset._pad_token_id = TOKENIZER.pad_token_id
    gpt_dataset._eos_token_id = TOKENIZER.eos_token_id
    gpt_dataset._query_document_sample_shuffle_indices = lambda idx: (dataset.mock_samples[idx].copy(), None)

    for index in (3, None):
        sample, expected = dataset[index], gpt_dataset[index]
        assert sample.keys() == expected.keys()
        for key, value in expected.items():
            assert sample[key].dtype == value.dtype
            assert torch.equal(sample[key], value), key


def test_iterating_a_mock_split_ends_after_its_samples():
    dataset = _megatron_mock()

    assert len(list(dataset)) == len(dataset) == 40
    with pytest.raises(IndexError):
        dataset[len(dataset)]
    # NEAT packing reads every sample of a split with a for loop: 40 samples of 16 tokens fill 20 packs of 32.
    assert len(neat_pack_dataset(dataset, "train", pack_size=32)) == 20


def test_mock_megatron_samples_differ_by_index_only():
    train = _megatron_mock()

    assert torch.equal(_megatron_mock()[3]["input_ids"], train[3]["input_ids"])
    assert not torch.equal(train[4]["input_ids"], train[3]["input_ids"])
    assert not torch.isin(train[3]["input_ids"], torch.tensor(SPECIAL_IDS)).any()


def test_mock_megatron_data_reads_no_files(monkeypatch):
    def no_files(*args, **kwargs):
        raise AssertionError("mock data must not read data files")

    monkeypatch.setattr(megatron_dataset, "MegatronPretraining", no_files)
    monkeypatch.setattr(megatron_dataset, "compile_helper", no_files)
    monkeypatch.setattr(GPTDataset, "_build_document_sample_shuffle_indices", no_files)

    assert len(_megatron_mock(paths="/missing/*_text_document*")) == 40


def test_mock_nanogpt_samples_have_the_real_fields():
    config = NanogptDatasetConfig(file_pattern="/missing/fineweb_train_*.bin", seq_len=8, mock=True)

    sample = next(iter(config.build(tokenizer=TOKENIZER)))

    assert sample.keys() == {"input_ids", "labels"}
    assert all(type(token) is int for token in sample["input_ids"] + sample["labels"])
    assert len(sample["input_ids"]) == len(sample["labels"]) == 8
    assert sample["labels"][:-1] == sample["input_ids"][1:]
    assert not set(sample["input_ids"] + sample["labels"]) & set(SPECIAL_IDS)
    with pytest.raises(FileNotFoundError):
        NanogptDatasetConfig(file_pattern="/missing/fineweb_train_*.bin", seq_len=8).build()


def test_ranks_and_workers_take_turns_along_the_mock_nanogpt_walk(monkeypatch):
    samples = MockSamples(64, length=9)
    monkeypatch.setattr(nanogpt_dataset, "_get_worker_id_and_total_workers", lambda worker: (1, 3))

    stream = iter(NanogptDataset("/missing/*.bin", 8, mock=samples))

    for index in (1, 4, 7):
        assert next(stream)["input_ids"] == samples[index][:-1].tolist()


def _recipe_loader(dataset: dict, **step_scheduler):
    raw = {
        "dataset": dataset,
        "dataloader": {"dataloader_type": "single"} if dataset["_target_"] == MEGATRON else {},
        "step_scheduler": {"local_batch_size": 2, "global_batch_size": 8, **step_scheduler},
    }
    return RecipeConfig(ConfigNode(raw)).dataloader


def test_a_mock_megatron_recipe_loads_batches_without_its_data():
    dataset = {
        "_target_": MEGATRON,
        "paths": "/missing/*_text_document*",
        "seq_length": 16,
        "splits_to_build": "train",
        "mock": True,
    }
    loader = _recipe_loader(dataset, max_steps=3).build(tokenizer=TOKENIZER, dp_rank=1, dp_world_size=2)

    batches = list(loader)

    # 3 steps of 8 samples, read by 2 ranks in micro-batches of 2.
    assert len(batches) == 6
    assert batches[0]["input_ids"].shape == batches[0]["labels"].shape == (2, 16)


def test_a_mock_nanogpt_recipe_loads_batches_without_its_data():
    dataset = {
        "_target_": NANOGPT,
        "file_pattern": "/missing/fineweb_train_*.bin",
        "seq_len": 8,
        "mock": True,
        "mock_vocab_size": 50,
    }
    loader = _recipe_loader(dataset).build(dp_rank=0, dp_world_size=1)

    batch = next(iter(loader))

    assert batch["input_ids"].shape == batch["labels"].shape == (2, 8)


@pytest.mark.parametrize("benchmark", [False, True])
@pytest.mark.parametrize("dataset_mock", [None, False, True])
@pytest.mark.parametrize("domain_mixture", [False, True])
def test_a_benchmark_run_mocks_the_data_unless_the_dataset_sets_mock(benchmark, dataset_mock, domain_mixture):
    dataset = {"_target_": MEGATRON, "paths": "/missing/text_document", "splits_to_build": "train"}
    validation = {**dataset, "splits_to_build": "validation", "num_val_samples": 4}
    if dataset_mock is not None:
        dataset["mock"] = validation["mock"] = dataset_mock
    raw = {
        "dataset": dataset,
        "validation_dataset": validation,
        "step_scheduler": {"local_batch_size": 2, "global_batch_size": 8, "max_steps": 5},
    }
    if benchmark:
        raw["benchmark"] = True
    if domain_mixture:
        raw["domain_mixture"] = {"domains": [{"name": "web", "path": "/missing/text_document", "sampling_weight": 1.0}]}

    config = RecipeConfig(ConfigNode(raw))

    expected = dataset_mock if dataset_mock is not None else benchmark and not domain_mixture
    assert config.dataloader is not None
    assert config.dataloader.dataset_config.mock is expected
    assert config.validation_dataloaders["default"].dataset_config.mock is expected


def test_the_benchmark_switch_preserves_real_domain_mixture_data(tmp_path):
    recipe = tmp_path / "domain_recipe.yaml"
    recipe.write_text(
        "step_scheduler: {global_batch_size: 8, local_batch_size: 2, max_steps: 1000}\n"
        f"dataset: {{_target_: {MEGATRON}, paths: /missing/text_document, splits_to_build: train}}\n"
        "domain_mixture:\n"
        "  domains: [{name: web, path: /missing/text_document, sampling_weight: 1.0}]\n"
    )

    config = RecipeConfig(
        parse_args_and_load_config(
            argv=["--config", str(recipe), "--benchmark", "--ci.perf_testing.schedule", "nightly"]
        )
    )

    assert config.benchmark_summary is not None
    assert config.dataloader is not None
    assert config.dataloader.dataset_config.mock is False


def test_a_benchmark_run_leaves_datasets_that_cannot_mock_as_they_are():
    target = "nemo_automodel.components.datasets.llm.mock_iterable_dataset.MockIterableDataset"
    raw = {"benchmark": True, "dataset": {"_target_": target}, "step_scheduler": {"global_batch_size": 8}}

    config = RecipeConfig(ConfigNode(raw)).dataloader

    assert config is not None and not isinstance(config.dataset_config, MockableDatasetConfig)


def test_the_benchmark_switch_hands_mock_data_to_the_recipe_s_dataset(tmp_path):
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        "step_scheduler: {global_batch_size: 8, local_batch_size: 2, max_steps: 1000}\n"
        f"dataset: {{_target_: {MEGATRON}, paths: /missing/text_document, seq_length: 16, splits_to_build: train}}\n"
        "dataloader: {dataloader_type: single}\n"
        "ci: {perf_testing: {schedule: nightly}}\n"
    )

    config = RecipeConfig(parse_args_and_load_config(argv=["--config", str(recipe), "--benchmark"])).dataloader
    assert config is not None
    dataset = config.build(tokenizer=TOKENIZER, dp_rank=0, dp_world_size=1).dataset

    # The benchmark's 50 steps of 8 samples, none of them read from files.
    assert isinstance(dataset, GPTDataset) and dataset.is_mock and len(dataset) == 400
