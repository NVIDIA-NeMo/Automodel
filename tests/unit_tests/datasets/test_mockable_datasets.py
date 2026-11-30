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

"""Pretraining datasets serve random tokens with ``mock: true`` and read no files."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.datasets.llm import megatron_dataset, nanogpt_dataset
from nemo_automodel.components.datasets.llm.megatron.gpt_dataset import GPTDataset
from nemo_automodel.components.datasets.llm.megatron_dataset import (
    MegatronPretraining,
    MegatronPretrainingConfig,
    MockGPTDataset,
    _num_samples_per_split,
)
from nemo_automodel.components.datasets.llm.nanogpt_dataset import MockNanogptDataset, NanogptDatasetConfig
from nemo_automodel.components.datasets.loader import DatasetBuildSchedule, make_dataset_config
from nemo_automodel.components.datasets.mockable import MockableDatasetConfig, MockTokens
from nemo_automodel.recipes._typed_config import RecipeConfig

pytestmark = pytest.mark.cpu_only

SPECIAL_IDS = [0, 1, 2]
TOKENIZER = SimpleNamespace(vocab_size=64, all_special_ids=SPECIAL_IDS, pad_token_id=0, eos_token_id=1)
SCHEDULE = DatasetBuildSchedule(local_batch_size=2, global_batch_size=8, max_steps=5, val_check_interval=2)
MEGATRON = "nemo_automodel.components.datasets.llm.megatron_dataset.MegatronPretraining"
NANOGPT = "nemo_automodel.components.datasets.llm.nanogpt_dataset.NanogptDataset"


def _megatron_mock(split: str = "train", **fields) -> MockGPTDataset:
    fields = {"paths": "/missing/text_document", "seq_length": 16, **fields}
    config = MegatronPretrainingConfig(splits_to_build=split, mock=True, **fields)
    return config.build(tokenizer=TOKENIZER, training_schedule=SCHEDULE)


def test_mock_tokens_draw_every_id_but_the_excluded_ones():
    tokens = MockTokens(8, excluded_ids=[0, 3, 100])

    ids = tokens.sample(np.random.default_rng(0), 2000)

    assert ids.dtype == np.int64
    assert set(ids.tolist()) == {1, 2, 4, 5, 6, 7}


def test_mock_tokens_need_an_id_to_draw():
    with pytest.raises(ValueError, match="no token id is left"):
        MockTokens(2, excluded_ids=[0, 1])


def test_the_mock_vocabulary_is_the_tokenizer_s_without_its_special_tokens():
    assert MockableDatasetConfig().mock_tokens(TOKENIZER).allowed_ids.tolist() == list(range(3, 64))
    assert MockableDatasetConfig(mock_vocab_size=5).mock_tokens(TOKENIZER).allowed_ids.tolist() == [3, 4]
    assert MockableDatasetConfig(mock_vocab_size=3).mock_tokens(None).allowed_ids.tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="mock_vocab_size"):
        MockableDatasetConfig().mock_tokens(None)


def test_mock_is_a_field_only_of_datasets_that_can_mock():
    config = make_dataset_config(MEGATRON, {"paths": "/missing/text_document", "mock": True})
    assert isinstance(config, MegatronPretrainingConfig) and config.mock

    with pytest.raises(TypeError, match="unexpected dataset config field.*mock"):
        make_dataset_config("nemo_automodel.components.datasets.llm.hellaswag.HellaSwag", {"mock": True})


@pytest.mark.parametrize(
    "counts, expected",
    [
        ({}, (40, 16, None)),
        ({"max_steps": None}, (None, None, None)),
        ({"max_steps": -1, "num_val_samples": 7}, (None, 7, None)),
        # Explicit training samples set the number of steps that size the validation split.
        ({"num_train_samples": 100}, (100, 48, None)),
        ({"num_val_samples": 7, "num_test_samples": 9}, (40, 7, 9)),
        ({"limit_val_batches": 3}, (40, 48, None)),
        ({"limit_val_batches": 0.5, "num_val_samples": 7}, (40, None, None)),
    ],
)
def test_samples_per_split(counts, expected):
    arguments = {
        "max_steps": 5,
        "global_batch_size": 8,
        "val_check_interval": 2,
        "limit_val_batches": 1,
        "num_train_samples": None,
        "num_val_samples": None,
        "num_test_samples": None,
        **counts,
    }
    assert _num_samples_per_split(**arguments) == expected


@pytest.fixture
def real_megatron(monkeypatch):
    """A MegatronPretraining over missing files that records the sample counts it asks its builder for."""
    requested = []

    class RecordingBuilder:
        def __init__(self, sizes, is_built_on_rank, config, enabled_splits):
            requested.append(sizes)

        def build(self):
            return None, None, None

    monkeypatch.setattr(megatron_dataset, "compile_helper", lambda: None)
    monkeypatch.setattr(megatron_dataset, "validate_dataset_asset_accessibility", lambda *args, **kwargs: None)
    monkeypatch.setattr(megatron_dataset, "BlendedMegatronDatasetBuilder", RecordingBuilder)
    dataset = MegatronPretraining(
        paths=["/missing/text_document"],
        seq_length=16,
        tokenizer=TOKENIZER,
        micro_batch_size=SCHEDULE.local_batch_size,
        global_batch_size=SCHEDULE.global_batch_size,
        num_test_samples=24,
        trainer_max_steps=SCHEDULE.max_steps,
        trainer_val_check_interval=SCHEDULE.val_check_interval,
    )
    return dataset, requested


def test_each_mock_split_is_as_long_as_the_real_draw(real_megatron):
    real, requested = real_megatron
    real.build()

    mocks = [_megatron_mock(split, num_test_samples=24) for split in ("train", "validation", "test")]

    assert requested == [[len(mock) for mock in mocks]] == [[40, 16, 24]]


@pytest.mark.parametrize("create_attention_mask", [False, True])
def test_mock_samples_are_what_the_gpt_dataset_makes_of_their_tokens(real_megatron, create_attention_mask):
    real, _ = real_megatron
    real.create_attention_mask = create_attention_mask
    sample = _megatron_mock(create_attention_mask=create_attention_mask)[3]
    text = torch.cat([sample["input_ids"], sample["labels"][-1:]]).numpy()

    gpt_dataset = GPTDataset.__new__(GPTDataset)
    gpt_dataset.config = real.gpt_dataset_config
    gpt_dataset.masks_and_position_ids_are_cacheable = False
    gpt_dataset._pad_token_id = TOKENIZER.pad_token_id
    gpt_dataset._eos_token_id = TOKENIZER.eos_token_id
    gpt_dataset._query_document_sample_shuffle_indices = lambda idx: (text, None)
    expected = gpt_dataset[0]

    assert sample.keys() == expected.keys()
    for key, value in expected.items():
        assert sample[key].dtype == value.dtype
        assert torch.equal(sample[key], value), key


def test_mock_megatron_samples_are_fixed_by_seed_split_and_index():
    train = _megatron_mock()
    first = train[3]["input_ids"]

    assert torch.equal(_megatron_mock()[3]["input_ids"], first)
    assert torch.equal(train[-1]["input_ids"], train[len(train) - 1]["input_ids"])
    assert not torch.equal(train[4]["input_ids"], first)
    assert not torch.equal(_megatron_mock(seed=7)[3]["input_ids"], first)
    assert not torch.equal(_megatron_mock("validation")[3]["input_ids"], first)
    assert not torch.isin(first, torch.tensor(SPECIAL_IDS)).any()
    with pytest.raises(IndexError):
        train[len(train)]


def test_mock_megatron_data_reads_no_files(monkeypatch):
    def no_files(*args, **kwargs):
        raise AssertionError("mock data must not read data files")

    monkeypatch.setattr(megatron_dataset, "MegatronPretraining", no_files)
    monkeypatch.setattr(megatron_dataset, "compile_helper", no_files)

    assert len(_megatron_mock(paths="/missing/*_text_document*")) == 40


@pytest.mark.parametrize(
    "paths, expected_ids",
    [
        ("/missing/*_text_document*", None),
        (["/missing/web"], None),
        (["3", "/missing/web", "1", "/missing/code"], {0, 1}),
        (["/missing/web", "/missing/code", "/missing/math"], {0, 1, 2}),
        ({"train": ["1", "/missing/web", "1", "/missing/code"], "validation": ["/missing/web"]}, {0, 1}),
    ],
)
def test_mock_samples_name_their_corpus_when_paths_blend_several(paths, expected_ids):
    dataset = _megatron_mock(paths=paths)
    samples = [dataset[i] for i in range(len(dataset))]

    if expected_ids is None:
        assert "dataset_id" not in samples[0]
    else:
        assert all(type(sample["dataset_id"]) is np.int16 for sample in samples)
        assert {int(sample["dataset_id"]) for sample in samples} == expected_ids


@pytest.mark.parametrize(
    "split, fields, schedule, match",
    [
        ("train", {}, DatasetBuildSchedule(2, 8, None, None), "max_steps or num_train_samples"),
        ("validation", {"trainer_limit_val_batches": 0.5}, SCHEDULE, "num_val_samples"),
        ("test", {}, SCHEDULE, "num_test_samples"),
        (None, {}, SCHEDULE, "set splits_to_build"),
        (["train"], {}, SCHEDULE, "set splits_to_build"),
    ],
)
def test_mock_megatron_data_needs_one_split_of_known_size(split, fields, schedule, match):
    config = MegatronPretrainingConfig(paths="/missing/text_document", splits_to_build=split, mock=True, **fields)

    with pytest.raises(ValueError, match=match):
        config.build(tokenizer=TOKENIZER, training_schedule=schedule)


def test_mock_nanogpt_samples_have_the_real_fields():
    dataset = NanogptDatasetConfig(file_pattern="/missing/fineweb_train_*.bin", seq_len=8, mock=True).build(
        tokenizer=TOKENIZER
    )
    assert isinstance(dataset, MockNanogptDataset)

    sample = next(iter(dataset))

    assert sample.keys() == {"input_ids", "labels"}
    assert all(type(token) is int for token in sample["input_ids"] + sample["labels"])
    assert len(sample["input_ids"]) == len(sample["labels"]) == 8
    assert sample["labels"][:-1] == sample["input_ids"][1:]
    assert not set(sample["input_ids"] + sample["labels"]) & set(SPECIAL_IDS)


def test_mock_nanogpt_samples_start_at_bos_when_aligned():
    config = NanogptDatasetConfig(
        file_pattern="/missing/*.bin", seq_len=8, bos_token=63, align_to_bos=True, mock=True, mock_vocab_size=63
    )
    stream = iter(config.build())

    assert all(next(stream)["input_ids"][0] == 63 for _ in range(3))
    with pytest.raises(ValueError, match="bos_token must be provided"):
        MockNanogptDataset(8, MockTokens(8), align_to_bos=True)


def test_each_rank_and_worker_draws_its_own_mock_nanogpt_stream(monkeypatch):
    dataset = MockNanogptDataset(8, MockTokens(64))

    def first_sample(global_worker_id):
        monkeypatch.setattr(nanogpt_dataset, "_get_worker_id_and_total_workers", lambda worker: (global_worker_id, 2))
        return next(iter(dataset))

    assert first_sample(0) == first_sample(0)
    assert first_sample(0) != first_sample(1)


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
        "paths": ["3", "/missing/web", "1", "/missing/code"],
        "seq_length": 16,
        "splits_to_build": "train",
        "mock": True,
    }
    loader = _recipe_loader(dataset, max_steps=3).build(tokenizer=TOKENIZER, dp_rank=1, dp_world_size=2)

    batches = list(loader)

    # 3 steps of 8 samples, read by 2 ranks in micro-batches of 2.
    assert len(batches) == 6
    assert batches[0]["input_ids"].shape == batches[0]["labels"].shape == (2, 16)
    assert batches[0]["dataset_id"].shape == (2,)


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
