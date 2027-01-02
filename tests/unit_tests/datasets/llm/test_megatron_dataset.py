# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import json
from types import SimpleNamespace

import pytest
import torch

from nemo_automodel.components.datasets.llm import megatron_dataset
from nemo_automodel.components.datasets.llm.formatting_utils import _get_right_trailing_pad_mask
from nemo_automodel.components.datasets.llm.megatron_dataset import (
    MegatronPretrainingConfig,
    get_list_of_files,
    try_load_blend_from_json,
)
from nemo_automodel.components.datasets.loader import DatasetBuildSchedule


class TestGetRightTrailingPadMask:
    """Unit tests for _get_right_trailing_pad_mask."""

    # --- pad_token_id == eos_token_id (positional trailing-run logic) ---

    def test_overlap_no_trailing_pad(self):
        seq = torch.tensor([10, 20, 30, 99])
        mask = _get_right_trailing_pad_mask(seq, pad_token_id=99, eos_token_id=99)
        assert mask.tolist() == [False, False, False, False]

    def test_overlap_single_trailing_pad(self):
        seq = torch.tensor([10, 20, 99])
        mask = _get_right_trailing_pad_mask(seq, pad_token_id=99, eos_token_id=99)
        assert mask.tolist() == [False, False, False]

    def test_overlap_multiple_trailing_pads(self):
        seq = torch.tensor([10, 20, 99, 99, 99])
        mask = _get_right_trailing_pad_mask(seq, pad_token_id=99, eos_token_id=99)
        assert mask.tolist() == [False, False, False, True, True]

    def test_overlap_mid_sequence_pad_tokens_untouched(self):
        seq = torch.tensor([10, 99, 20, 99, 99, 99])
        mask = _get_right_trailing_pad_mask(seq, pad_token_id=99, eos_token_id=99)
        assert mask.tolist() == [False, False, False, False, True, True]

    def test_overlap_all_pad_tokens(self):
        seq = torch.tensor([99, 99, 99, 99])
        mask = _get_right_trailing_pad_mask(seq, pad_token_id=99, eos_token_id=99)
        assert mask.tolist() == [False, True, True, True]

    def test_overlap_single_element(self):
        seq = torch.tensor([99])
        mask = _get_right_trailing_pad_mask(seq, pad_token_id=99, eos_token_id=99)
        assert mask.tolist() == [False]

    def test_overlap_no_pad_tokens_at_all(self):
        seq = torch.tensor([10, 20, 30])
        mask = _get_right_trailing_pad_mask(seq, pad_token_id=99, eos_token_id=99)
        assert mask.tolist() == [False, False, False]

    # --- pad_token_id != eos_token_id (simple equality fallback) ---

    def test_distinct_simple_equality(self):
        seq = torch.tensor([10, 0, 20, 0, 0])
        mask = _get_right_trailing_pad_mask(seq, pad_token_id=0, eos_token_id=2)
        assert mask.tolist() == [False, True, False, True, True]

    def test_distinct_no_pad(self):
        seq = torch.tensor([10, 20, 30])
        mask = _get_right_trailing_pad_mask(seq, pad_token_id=0, eos_token_id=2)
        assert mask.tolist() == [False, False, False]

    def test_distinct_eos_not_masked(self):
        seq = torch.tensor([10, 2, 0, 0])
        mask = _get_right_trailing_pad_mask(seq, pad_token_id=0, eos_token_id=2)
        assert mask.tolist() == [False, False, True, True]

    # --- eos_token_id=None (simple equality fallback) ---

    def test_eos_none_falls_back_to_equality(self):
        seq = torch.tensor([10, 99, 20, 99, 99])
        mask = _get_right_trailing_pad_mask(seq, pad_token_id=99, eos_token_id=None)
        assert mask.tolist() == [False, True, False, True, True]


def test_try_load_blend_from_json_success(tmp_path):
    """Test loading a valid JSON blend file with split normalization."""
    blend_config = {
        "train": ["30", "path/to/dataset1", "70", "path/to/dataset2"],
        "valid": ["path/to/val_dataset"],
        "test": ["path/to/test_dataset"],
    }

    json_file = tmp_path / "blend.json"
    with open(json_file, "w") as f:
        json.dump(blend_config, f)

    result = try_load_blend_from_json(json_file)

    assert result is not None
    assert "train" in result
    assert "validation" in result  # 'valid' normalized to 'validation'
    assert "test" in result
    assert result["validation"] == ["path/to/val_dataset"]


def test_try_load_blend_from_json_non_json_returns_none(tmp_path):
    """Test that non-JSON files return None."""
    text_file = tmp_path / "not_json.txt"
    text_file.write_text("some text")

    assert try_load_blend_from_json(text_file) is None


def test_try_load_blend_from_json_file_not_found(tmp_path):
    """Test that FileNotFoundError is raised for non-existent JSON files."""
    with pytest.raises(FileNotFoundError, match="Blend JSON file not found"):
        try_load_blend_from_json(tmp_path / "nonexistent.json")


def test_try_load_blend_from_json_invalid_json(tmp_path):
    """Test that ValueError is raised for malformed JSON."""
    json_file = tmp_path / "invalid.json"
    json_file.write_text("{'invalid': json}")

    with pytest.raises(ValueError, match="Invalid JSON in blend file"):
        try_load_blend_from_json(json_file)


def test_try_load_blend_from_json_invalid_root_type(tmp_path):
    """Test that ValueError is raised when the JSON root is neither dict nor list."""
    json_file = tmp_path / "scalar.json"
    with open(json_file, "w") as f:
        json.dump("just-a-string", f)

    with pytest.raises(ValueError, match="Blend JSON file must contain a list or dictionary"):
        try_load_blend_from_json(json_file)


def test_get_list_of_files_raises_for_empty_glob(tmp_path):
    """Test that get_list_of_files raises when a glob pattern matches no files."""
    # Create a glob pattern that matches nothing in the tmp directory
    pattern = str(tmp_path / "no_match_*.bin")
    with pytest.raises(ValueError, match="No files matching glob"):
        get_list_of_files(pattern)


@pytest.mark.parametrize("split_index,split_name", [(0, "train"), (1, "validation")])
def test_two_source_split_uses_supported_blend_config(monkeypatch, split_index, split_name):
    """A two-source train or validation split builds through the supported blend fields.

    Regression: the builder used to reach an ``elif self.config.multiple_validation_sets``
    branch for any multi-prefix split and raise ``AttributeError``, since that field exists
    on NeMo's dataset config but not on ``BlendedMegatronDatasetConfig``.
    """
    from nemo_automodel.components.datasets.llm.megatron.builder import BlendedMegatronDatasetBuilder
    from nemo_automodel.components.datasets.llm.megatron.gpt_dataset import BlendedMegatronDatasetConfig

    blends = [None, None, None]
    blends[split_index] = (["python", "english"], [0.8, 0.2])
    config = BlendedMegatronDatasetConfig(
        random_seed=1, sequence_length=8, blend_per_split=blends, tokenizer=SimpleNamespace(name_or_path="fixture")
    )
    sizes = [None, None, None]
    sizes[split_index] = 10
    builder = BlendedMegatronDatasetBuilder(sizes, lambda: True, config, enabled_splits=[split_name])
    sources = [list(range(20)), list(range(20))]
    split_sources = [None, None, None]
    split_sources[split_index] = sources
    monkeypatch.setattr(builder, "_build_megatron_datasets_parallel", lambda *args: split_sources)
    captured = {}

    def capture(cls, rank, sync, datasets, weights, size, cfg):
        captured.update(weights=weights, size=size, datasets=datasets)
        return "blended"

    monkeypatch.setattr(builder, "build_generic_dataset", capture)
    result = builder._build_blended_dataset_splits()
    assert result[split_index] == "blended"
    assert captured == {"weights": [0.8, 0.2], "size": 10, "datasets": sources}


@pytest.mark.parametrize("val_check_interval,expected_samples", [(200, 8), (None, 8), (50, 16)])
def test_validation_split_has_a_batch_when_training_is_shorter_than_one_interval(
    monkeypatch, val_check_interval, expected_samples
):
    """A run shorter than one validation interval still validates at its last step.

    Regression: ``max_steps // val_check_interval`` was 0 for such a run (an unset interval counts as 1000),
    so the validation split had no samples and the Megatron sampler raised ``no sample to consume: 0``.
    """
    requested = {}

    class RecordingBuilder:
        def __init__(self, sizes, is_built_on_rank, config, enabled_splits):
            requested["sizes"] = sizes

        def build(self):
            return None, "validation split", None

    monkeypatch.setattr(megatron_dataset, "compile_helper", lambda: None)
    monkeypatch.setattr(megatron_dataset, "validate_dataset_asset_accessibility", lambda *args, **kwargs: None)
    monkeypatch.setattr(megatron_dataset, "BlendedMegatronDatasetBuilder", RecordingBuilder)
    config = MegatronPretrainingConfig(paths=["/missing/text_document"], seq_length=16, splits_to_build="validation")
    schedule = DatasetBuildSchedule(
        local_batch_size=2, global_batch_size=8, max_steps=100, val_check_interval=val_check_interval
    )

    assert config.build(tokenizer=SimpleNamespace(name_or_path="fixture"), training_schedule=schedule) == (
        "validation split"
    )
    assert requested["sizes"][1] == expected_samples
