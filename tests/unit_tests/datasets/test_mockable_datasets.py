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

import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.datasets.llm import megatron_dataset, nanogpt_dataset
from nemo_automodel.components.datasets.llm.megatron.gpt_dataset import GPTDataset
from nemo_automodel.components.datasets.llm.megatron_dataset import MegatronPretraining, MegatronPretrainingConfig
from nemo_automodel.components.datasets.llm.nanogpt_dataset import NanogptDataset, NanogptDatasetConfig
from nemo_automodel.components.datasets.loader import DatasetBuildSchedule, make_dataset_config
from nemo_automodel.components.datasets.mockable import MockableDataset, MockableDatasetConfig, MockTokens
from nemo_automodel.recipes._typed_config import RecipeConfig

pytestmark = pytest.mark.cpu_only

SPECIAL_IDS = [0, 1, 2]
TOKENIZER = SimpleNamespace(
    vocab_size=64, all_special_ids=SPECIAL_IDS, pad_token_id=0, eos_token_id=1, name_or_path="tiny"
)
SCHEDULE = DatasetBuildSchedule(local_batch_size=2, global_batch_size=8, max_steps=5, val_check_interval=2)
MEGATRON = "nemo_automodel.components.datasets.llm.megatron_dataset.MegatronPretraining"
NANOGPT = "nemo_automodel.components.datasets.llm.nanogpt_dataset.NanogptDataset"


def _megatron_mock(split: str = "train", schedule: DatasetBuildSchedule = SCHEDULE, **fields) -> GPTDataset:
    fields = {"paths": "/missing/text_document", "seq_length": 16, **fields}
    config = MegatronPretrainingConfig(splits_to_build=split, mock=True, **fields)
    return config.build(tokenizer=TOKENIZER, training_schedule=schedule)


def test_mock_tokens_walk_the_vocabulary_without_the_excluded_ids():
    tokens = MockTokens(8, length=5, excluded_ids=[0, 3, 100])

    assert tokens.sample(0).tolist() == [1, 2, 4, 5, 6]
    # The walk wraps around the vocabulary.
    assert tokens.sample(1).tolist() == [7, 1, 2, 4, 5]
    assert tokens.sample(0).dtype == np.int64
    with pytest.raises(ValueError, match="read-only"):
        tokens.sample(0)[0] = 7


def test_mock_tokens_need_an_id_to_walk():
    with pytest.raises(ValueError, match="no token id is left"):
        MockTokens(2, length=4, excluded_ids=[0, 1])


class _Loads(MockableDataset):
    """A dataset that cannot serve mock data."""


class _Mocks(MockableDataset):
    def sample_from_tokens(self, ids: np.ndarray) -> list[int]:
        return ids.tolist()


def test_only_a_dataset_that_makes_samples_from_tokens_serves_mock_tokens(caplog):
    tokens = MockTokens(8, length=3)
    assert _Mocks(tokens).mock_tokens is tokens
    assert _Mocks().mock_tokens is None

    with caplog.at_level(logging.WARNING):
        assert _Loads(tokens).mock_tokens is None
    assert "_Loads cannot serve mock data, so it loads its data" in caplog.text


def test_the_mock_vocabulary_is_the_tokenizer_s_without_its_special_tokens():
    def walk(config: MockableDatasetConfig, tokenizer: SimpleNamespace | None, length: int) -> list[int]:
        tokens = config.mock_tokens(tokenizer, length)
        assert tokens is not None
        return tokens.sample(0).tolist()

    assert walk(MockableDatasetConfig(mock=True), TOKENIZER, 61) == list(range(3, 64))
    assert walk(MockableDatasetConfig(mock=True, mock_vocab_size=5), TOKENIZER, 2) == [3, 4]
    assert walk(MockableDatasetConfig(mock=True, mock_vocab_size=3), None, 3) == [0, 1, 2]
    assert MockableDatasetConfig().mock_tokens(TOKENIZER, 3) is None
    with pytest.raises(ValueError, match="mock_vocab_size"):
        MockableDatasetConfig(mock=True).mock_tokens(None, 3)


def test_mock_is_a_field_only_of_datasets_that_can_mock():
    config = make_dataset_config(MEGATRON, {"paths": "/missing/text_document", "mock": True})
    assert isinstance(config, MegatronPretrainingConfig) and config.mock

    with pytest.raises(TypeError, match="unexpected dataset config field.*mock"):
        make_dataset_config("nemo_automodel.components.datasets.llm.hellaswag.HellaSwag", {"mock": True})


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

    assert isinstance(dataset, GPTDataset) and dataset.mock_tokens is not None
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


def _gpt_dataset_reading(text: np.ndarray, config) -> GPTDataset:
    """A GPTDataset whose every document query returns ``text``."""
    dataset = GPTDataset.__new__(GPTDataset)
    dataset.config = config
    dataset.masks_and_position_ids_are_cacheable = False
    dataset._pad_token_id = TOKENIZER.pad_token_id
    dataset._eos_token_id = TOKENIZER.eos_token_id
    dataset._query_document_sample_shuffle_indices = lambda idx: (text.copy(), None)
    return dataset


@pytest.mark.parametrize("create_attention_mask", [False, True])
def test_mock_samples_are_what_the_real_dataset_makes_of_their_tokens(monkeypatch, create_attention_mask):
    # The settings the real dataset uses, from a MegatronPretraining over missing files.
    monkeypatch.setattr(megatron_dataset, "compile_helper", lambda: None)
    monkeypatch.setattr(megatron_dataset, "validate_dataset_asset_accessibility", lambda *args, **kwargs: None)
    real = MegatronPretraining(
        paths=["/missing/text_document"],
        seq_length=16,
        tokenizer=TOKENIZER,
        create_attention_mask=create_attention_mask,
    )
    mock = _megatron_mock(create_attention_mask=create_attention_mask)
    assert mock.mock_tokens is not None
    text = mock.mock_tokens.sample(3)

    sample = mock[3]
    expected = _gpt_dataset_reading(text, real.gpt_dataset_config)[3]

    assert sample.keys() == expected.keys()
    for key, value in expected.items():
        assert sample[key].dtype == value.dtype
        assert torch.equal(sample[key], value), key
    assert torch.equal(sample["input_ids"], torch.from_numpy(text[:-1]))


def test_the_real_dataset_masks_trailing_padding_and_padding_samples(monkeypatch):
    monkeypatch.setattr(megatron_dataset, "compile_helper", lambda: None)
    monkeypatch.setattr(megatron_dataset, "validate_dataset_asset_accessibility", lambda *args, **kwargs: None)
    config = MegatronPretraining(paths=["/missing/text_document"], seq_length=4, tokenizer=TOKENIZER).gpt_dataset_config
    dataset = _gpt_dataset_reading(np.array([5, 6, 7, 0, 0]), config)

    sample = dataset[0]

    assert sample["input_ids"].tolist() == [5, 6, 7, 0]
    assert sample["labels"].tolist() == [6, 7, 0, 0]
    assert sample["loss_mask"].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert dataset[None]["loss_mask"].tolist() == [0.0, 0.0, 0.0, 0.0]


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
    dataset = NanogptDatasetConfig(file_pattern="/missing/fineweb_train_*.bin", seq_len=8, mock=True).build(
        tokenizer=TOKENIZER
    )

    sample = next(iter(dataset))

    assert sample.keys() == {"input_ids", "labels"}
    assert all(type(token) is int for token in sample["input_ids"] + sample["labels"])
    assert len(sample["input_ids"]) == len(sample["labels"]) == 8
    assert sample["labels"][:-1] == sample["input_ids"][1:]
    assert not set(sample["input_ids"] + sample["labels"]) & set(SPECIAL_IDS)
    with pytest.raises(FileNotFoundError):
        NanogptDatasetConfig(file_pattern="/missing/fineweb_train_*.bin", seq_len=8).build()


def test_ranks_and_workers_take_turns_along_the_mock_nanogpt_walk(monkeypatch):
    tokens = MockTokens(64, length=9)
    monkeypatch.setattr(nanogpt_dataset, "_get_worker_id_and_total_workers", lambda worker: (1, 3))

    stream = iter(NanogptDataset("/missing/*.bin", 8, mock_tokens=tokens))

    for index in (1, 4, 7):
        assert next(stream)["input_ids"] == tokens.sample(index)[:-1].tolist()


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
