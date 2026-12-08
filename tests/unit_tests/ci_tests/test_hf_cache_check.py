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

"""Tests for ``tests/ci_tests/utils/hf_cache_check.py``."""

import sys
from pathlib import Path

import pytest
import yaml

UTILS_DIR = Path(__file__).resolve().parents[3] / "tests" / "ci_tests" / "utils"
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

import hf_cache_check  # noqa: E402

LLM_RECIPE = {
    "model": {
        "_target_": "nemo_automodel.NeMoAutoModelForCausalLM.from_pretrained",
        "pretrained_model_name_or_path": "meta-llama/Llama-3.2-1B",
    },
    "dataset": {"path_or_dataset": "rowan/hellaswag"},
    "ci": {
        "checkpoint_robustness": {
            "model": {
                "pretrained_model_name_or_path": "meta-llama/Llama-3.2-3B-Instruct",
            },
            "tokenizer_name": "meta-llama/Llama-3.2-3B-Instruct",
        },
    },
}

VLM_RECIPE = {
    "model": {
        "_target_": "nemo_automodel.NeMoAutoModelForImageTextToText.from_pretrained",
        "pretrained_model_name_or_path": "Qwen/Qwen3-VL-4B-Thinking",
    },
    "processor": {
        "_target_": "transformers.AutoProcessor.from_pretrained",
        "pretrained_model_name_or_path": "Qwen/Qwen3-VL-4B-Thinking",
    },
    "dataset": {"path_or_dataset": "mmoukouba/MedPix-VQA"},
}

LOCAL_PATH_RECIPE = {
    "model": {"pretrained_model_name_or_path": "/opt/checkpoints/local"},
    "processor": {"pretrained_model_name_or_path": "./relative/path"},
    "ci": {"checkpoint_robustness": {"tokenizer_name": "meta-llama/Llama-3.2-1B"}},
}


def _write_recipe(tmp_path: Path, name: str, recipe: dict) -> Path:
    path = tmp_path / name
    # sort_keys=False preserves insertion order so the walker's output is stable
    # (real recipes are hand-authored top-down; sorted dumps would obscure that).
    path.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Recipe walker
# ---------------------------------------------------------------------------


def test_extract_repo_ids_llm_recipe(tmp_path):
    path = _write_recipe(tmp_path, "llm.yaml", LLM_RECIPE)
    assert hf_cache_check._extract_repo_ids(path) == [
        "meta-llama/Llama-3.2-1B",
        "meta-llama/Llama-3.2-3B-Instruct",
    ]


def test_extract_repo_ids_vlm_recipe_dedupes(tmp_path):
    # model + processor reference the same repo — expect one entry.
    path = _write_recipe(tmp_path, "vlm.yaml", VLM_RECIPE)
    assert hf_cache_check._extract_repo_ids(path) == ["Qwen/Qwen3-VL-4B-Thinking"]


def test_extract_repo_ids_skips_local_paths(tmp_path):
    # Absolute and relative filesystem paths are not HF repo IDs; the tokenizer
    # string is the only genuine repo id and should survive.
    path = _write_recipe(tmp_path, "local.yaml", LOCAL_PATH_RECIPE)
    assert hf_cache_check._extract_repo_ids(path) == ["meta-llama/Llama-3.2-1B"]


DATASET_RECIPE = {
    "dataset": {
        "_target_": "nemo_automodel.components.datasets.vlm.datasets.make_spider_dataset",
        "path_or_dataset": "xlangai/spider",
        "schema_dataset": "richardr1126/spider-schema",
    },
    "validation_dataset": {"path_or_dataset": "xlangai/spider", "split": "validation"},
    "kd_dataset": {"dataset_name": "julien-c/synthtraces", "revision": "refs/convert/parquet"},
    "eval_dataset": {"path_or_dataset_id": "data/frozen_tulu3.jsonl"},
    "packed_dataset": {"dataset_name": "squad"},
}


def test_extract_dataset_ids(tmp_path):
    # Deduplicated across blocks; local data files and bare names are not Hub IDs.
    path = _write_recipe(tmp_path, "datasets.yaml", DATASET_RECIPE)
    assert hf_cache_check._extract_dataset_ids(path) == [
        "xlangai/spider",
        "richardr1126/spider-schema",
        "julien-c/synthtraces",
    ]


def test_extract_repo_ids_ignores_datasets(tmp_path):
    path = _write_recipe(tmp_path, "datasets.yaml", DATASET_RECIPE)
    assert hf_cache_check._extract_repo_ids(path) == []


@pytest.mark.parametrize(
    "value,expected",
    [
        ("meta-llama/Llama-3.2-1B", True),
        ("Qwen/Qwen3-VL-4B-Thinking", True),
        ("/opt/checkpoints/local", False),
        ("./relative/path", False),
        ("no-slash", False),
        ("too/many/slashes", False),
        ("", False),
        ("has space/name", False),
    ],
)
def test_is_hf_repo_id(value, expected):
    assert hf_cache_check._is_hf_repo_id(value) is expected


# ---------------------------------------------------------------------------
# Cache inspection
# ---------------------------------------------------------------------------


def _seed_cache(hf_home: Path, repo_id: str, with_file: bool = True) -> None:
    """Create a ``$HF_HOME/hub/models--<org>--<name>/snapshots/<rev>/`` layout."""
    folder = "models--" + repo_id.replace("/", "--")
    rev_dir = hf_home / "hub" / folder / "snapshots" / "abc123"
    rev_dir.mkdir(parents=True, exist_ok=True)
    if with_file:
        (rev_dir / "config.json").write_text("{}", encoding="utf-8")
        (rev_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")


def _seed_dataset(hf_home: Path, folder: str) -> None:
    """Create a prepared builder ``$HF_HOME/datasets/<folder>/<config>/<version>/<hash>/``."""
    (hf_home / "datasets" / folder / "default" / "0.0.0" / "abc123").mkdir(parents=True)


def test_check_cache_partitions_hits_and_misses(tmp_path):
    hf_home = tmp_path / "hf_home"
    _seed_cache(hf_home, "meta-llama/Llama-3.2-1B")
    _seed_dataset(hf_home, "rowan___hellaswag")
    # 3B-Instruct is deliberately left un-seeded so it registers as missing.

    recipe = _write_recipe(tmp_path, "llm.yaml", LLM_RECIPE)
    cached, missing = hf_cache_check.check_cache(recipe, hf_home)

    assert cached == ["meta-llama/Llama-3.2-1B", "datasets/rowan/hellaswag"]
    assert missing == ["meta-llama/Llama-3.2-3B-Instruct"]


def test_check_cache_empty_snapshot_dir_counts_as_missing(tmp_path):
    hf_home = tmp_path / "hf_home"
    _seed_cache(hf_home, "meta-llama/Llama-3.2-1B", with_file=False)
    _seed_cache(hf_home, "meta-llama/Llama-3.2-3B-Instruct", with_file=False)
    _seed_dataset(hf_home, "rowan___hellaswag")

    recipe = _write_recipe(tmp_path, "llm.yaml", LLM_RECIPE)
    cached, missing = hf_cache_check.check_cache(recipe, hf_home)

    assert cached == ["datasets/rowan/hellaswag"]
    assert set(missing) == {
        "meta-llama/Llama-3.2-1B",
        "meta-llama/Llama-3.2-3B-Instruct",
    }


def test_check_cache_snapshot_without_tokenizer_counts_as_missing(tmp_path):
    hf_home = tmp_path / "hf_home"
    _seed_cache(hf_home, "meta-llama/Llama-3.2-1B")
    _seed_cache(hf_home, "meta-llama/Llama-3.2-3B-Instruct", with_file=False)
    rev_dir = hf_home / "hub" / "models--meta-llama--Llama-3.2-3B-Instruct" / "snapshots" / "abc123"
    (rev_dir / "config.json").write_text("{}", encoding="utf-8")
    (rev_dir / "model.safetensors").write_bytes(b"")
    _seed_dataset(hf_home, "rowan___hellaswag")

    recipe = _write_recipe(tmp_path, "llm.yaml", LLM_RECIPE)
    cached, missing = hf_cache_check.check_cache(recipe, hf_home)

    assert cached == ["meta-llama/Llama-3.2-1B", "datasets/rowan/hellaswag"]
    assert missing == ["meta-llama/Llama-3.2-3B-Instruct"]


@pytest.mark.parametrize("asset", ["tekken.json", "vocab.json", "spiece.model"])
def test_check_cache_non_prefixed_tokenizer_asset_counts_as_cached(tmp_path, asset):
    hf_home = tmp_path / "hf_home"
    _seed_cache(hf_home, "meta-llama/Llama-3.2-1B")
    _seed_cache(hf_home, "meta-llama/Llama-3.2-3B-Instruct", with_file=False)
    rev_dir = hf_home / "hub" / "models--meta-llama--Llama-3.2-3B-Instruct" / "snapshots" / "abc123"
    (rev_dir / "config.json").write_text("{}", encoding="utf-8")
    (rev_dir / asset).write_text("{}", encoding="utf-8")
    _seed_dataset(hf_home, "rowan___hellaswag")

    recipe = _write_recipe(tmp_path, "llm.yaml", LLM_RECIPE)
    cached, missing = hf_cache_check.check_cache(recipe, hf_home)

    assert cached == ["meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-3B-Instruct", "datasets/rowan/hellaswag"]
    assert missing == []


def test_check_cache_dataset_needs_prepared_builder(tmp_path):
    # Raw Hub files alone do not load offline (the eos CI cache held exactly this for
    # glaive_toolcall_en, and offline load_dataset raised ConnectionError).
    hf_home = tmp_path / "hf_home"
    _seed_cache(hf_home, "Qwen/Qwen2.5-3B")
    raw = hf_home / "hub" / "datasets--llamafactory--glaive_toolcall_en" / "snapshots" / "8e31881f"
    raw.mkdir(parents=True)
    (raw / "glaive_toolcall_en_1k.json").write_text("[]", encoding="utf-8")
    recipe = _write_recipe(
        tmp_path,
        "agent.yaml",
        {
            "model": {"pretrained_model_name_or_path": "Qwen/Qwen2.5-3B"},
            "dataset": {"dataset_name": "llamafactory/glaive_toolcall_en", "split": "train"},
        },
    )

    assert hf_cache_check.check_cache(recipe, hf_home) == (
        ["Qwen/Qwen2.5-3B"],
        ["datasets/llamafactory/glaive_toolcall_en"],
    )
    _seed_dataset(hf_home, "llamafactory___glaive_toolcall_en")
    assert hf_cache_check.check_cache(recipe, hf_home) == (
        ["Qwen/Qwen2.5-3B", "datasets/llamafactory/glaive_toolcall_en"],
        [],
    )


@pytest.mark.parametrize(
    "dataset_id,folder",
    [
        ("mmoukouba/MedPix-VQA", "mmoukouba___med_pix-vqa"),
        ("google/IFEval", "google___if_eval"),
        ("Rowan/hellaswag", "Rowan___hellaswag"),
    ],
)
def test_dataset_folder_matches_offline_load_dataset(tmp_path, dataset_id, folder):
    # The cache lookup must agree with the one offline load_dataset performs.
    from datasets.load import CachedDatasetModuleFactory

    datasets_dir = tmp_path / "datasets"
    assert hf_cache_check._dataset_folder(dataset_id) == folder
    with pytest.raises(FileNotFoundError):
        CachedDatasetModuleFactory(dataset_id, cache_dir=str(datasets_dir)).get_module()
    assert not hf_cache_check._has_prepared_dataset(datasets_dir / folder)

    _seed_dataset(tmp_path, folder)
    CachedDatasetModuleFactory(dataset_id, cache_dir=str(datasets_dir)).get_module()
    assert hf_cache_check._has_prepared_dataset(datasets_dir / folder)


# ---------------------------------------------------------------------------
# CLI exit codes — inverted convention:
#   0 = MISS DETECTED (caller should flip HF_HUB_OFFLINE=0)
#   1 = do nothing (all cached, HF_HOME unset, recipe missing, exception)
# ---------------------------------------------------------------------------


def test_main_exits_zero_only_when_miss_detected(tmp_path, monkeypatch):
    hf_home = tmp_path / "hf_home"
    _seed_cache(hf_home, "meta-llama/Llama-3.2-1B")  # only one of two seeded
    monkeypatch.setenv("HF_HOME", str(hf_home))
    recipe = _write_recipe(tmp_path, "llm.yaml", LLM_RECIPE)

    monkeypatch.setattr(sys, "argv", ["hf_cache_check.py", "--config", str(recipe)])
    assert hf_cache_check.main() == hf_cache_check.EXIT_MISS_DETECTED


def test_main_exits_nonzero_when_all_cached(tmp_path, monkeypatch):
    hf_home = tmp_path / "hf_home"
    _seed_cache(hf_home, "Qwen/Qwen3-VL-4B-Thinking")
    _seed_dataset(hf_home, "mmoukouba___med_pix-vqa")
    monkeypatch.setenv("HF_HOME", str(hf_home))
    recipe = _write_recipe(tmp_path, "vlm.yaml", VLM_RECIPE)

    monkeypatch.setattr(sys, "argv", ["hf_cache_check.py", "--config", str(recipe)])
    assert hf_cache_check.main() == hf_cache_check.EXIT_DO_NOTHING


def test_main_exits_zero_when_only_a_dataset_is_missing(tmp_path, monkeypatch):
    hf_home = tmp_path / "hf_home"
    _seed_cache(hf_home, "Qwen/Qwen3-VL-4B-Thinking")
    monkeypatch.setenv("HF_HOME", str(hf_home))
    recipe = _write_recipe(tmp_path, "vlm.yaml", VLM_RECIPE)

    monkeypatch.setattr(sys, "argv", ["hf_cache_check.py", "--config", str(recipe)])
    assert hf_cache_check.main() == hf_cache_check.EXIT_MISS_DETECTED


def test_main_exits_nonzero_when_hf_home_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    recipe = _write_recipe(tmp_path, "llm.yaml", LLM_RECIPE)

    monkeypatch.setattr(sys, "argv", ["hf_cache_check.py", "--config", str(recipe)])
    assert hf_cache_check.main() == hf_cache_check.EXIT_DO_NOTHING


def test_main_exits_nonzero_when_recipe_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    monkeypatch.setattr(sys, "argv", ["hf_cache_check.py", "--config", str(tmp_path / "does_not_exist.yaml")])
    assert hf_cache_check.main() == hf_cache_check.EXIT_DO_NOTHING


def test_exit_codes_are_distinct():
    # A collision would defeat the shim's binary decision.
    assert hf_cache_check.EXIT_MISS_DETECTED != hf_cache_check.EXIT_DO_NOTHING
