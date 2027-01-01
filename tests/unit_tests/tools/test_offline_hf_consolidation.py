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
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from transformers import AutoConfig, LlamaConfig


def test_copy_metadata_files_copies_and_preserves_source(tmp_path):
    from tools.offline_hf_consolidation import copy_metadata_files

    meta_dir = tmp_path / ".hf_metadata"
    out_dir = tmp_path / "out"
    meta_dir.mkdir()
    out_dir.mkdir()

    # Files: mapping (should be skipped) and another metadata file (should be moved)
    (meta_dir / "fqn_to_file_index_mapping.json").write_text(json.dumps({"layer.weight": 0}))
    (meta_dir / "config.json").write_text("{}")

    copy_metadata_files(str(meta_dir), str(out_dir))

    # Input metadata directory is preserved for repeatable offline export.
    assert meta_dir.exists()
    assert (meta_dir / "config.json").exists()
    assert (meta_dir / "fqn_to_file_index_mapping.json").exists()
    # Non-mapping files copied.
    assert (out_dir / "config.json").exists()
    # Mapping file should not be copied into the output directory here
    assert not (out_dir / "fqn_to_file_index_mapping.json").exists()


@pytest.mark.parametrize("config_name", ["config.json", "config.v5.json"])
def test_cast_dtype_is_the_dtype_transformers_reads_from_the_exported_config(tmp_path: Path, config_name: str) -> None:
    """The checkpointer writes ``dtype``, which Transformers prefers over the older ``torch_dtype`` key."""
    from tools.offline_hf_consolidation import copy_metadata_files

    meta_dir = tmp_path / ".hf_metadata"
    out_dir = tmp_path / "out"
    meta_dir.mkdir()
    out_dir.mkdir()
    (meta_dir / config_name).write_text(LlamaConfig(dtype=torch.float32).to_json_string(use_diff=False))

    copy_metadata_files(str(meta_dir), str(out_dir), cast_dtype=torch.bfloat16)

    assert AutoConfig.from_pretrained(out_dir / config_name).dtype == torch.bfloat16
    assert AutoConfig.from_pretrained(meta_dir / config_name).dtype == torch.float32


@pytest.mark.cpu_only
@pytest.mark.parametrize("timeout_args, expected_timeout", [([], 30), (["--timeout-minutes", "7"], 7)])
def test_main_happy_path_calls_consolidate_and_copies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timeout_args: list[str],
    expected_timeout: int,
) -> None:
    from tools import offline_hf_consolidation as script

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    meta_dir = in_dir / ".hf_metadata"
    meta_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    mapping = {"layer.weight": 0}
    (meta_dir / "fqn_to_file_index_mapping.json").write_text(json.dumps(mapping))
    (meta_dir / "config.json").write_text("{}")

    # Make input dir itself exist (the script expects it)
    in_dir.mkdir(exist_ok=True)

    # Patch out distributed and consolidation side effects
    initialize = Mock()
    monkeypatch.setattr(script, "initialize_distributed", initialize)
    monkeypatch.setattr(script, "get_world_size_safe", lambda: 1)
    monkeypatch.setattr(script, "get_rank_safe", lambda: 0)

    captured = {}

    def fake_consolidate(input_dir, output_dir, fqn_to_index_mapping, num_threads, cast_dtype, fqn_to_dtype_mapping):
        captured["args"] = (
            input_dir,
            output_dir,
            fqn_to_index_mapping,
            num_threads,
            cast_dtype,
            fqn_to_dtype_mapping,
        )

    monkeypatch.setattr(script, "consolidate_safetensors_files_on_every_rank", fake_consolidate)

    # Provide CLI args; force backend to gloo to avoid depending on CUDA availability
    argv = [
        "prog",
        "--model-name",
        "meta-llama/Llama-3.2-1B",
        "--input-dir",
        str(in_dir),
        "--output-dir",
        str(out_dir),
        "--num-threads",
        "2",
        "--backend",
        "gloo",
    ] + timeout_args
    monkeypatch.setattr(sys, "argv", argv)

    script.main()
    initialize.assert_called_once_with("gloo", timeout_minutes=expected_timeout)

    # Consolidation called with expected arguments
    assert "args" in captured
    called_in_dir, called_out_dir, called_mapping, called_threads, called_cast_dtype, called_dtype_mapping = captured[
        "args"
    ]
    assert Path(called_in_dir) == in_dir
    assert Path(called_out_dir) == out_dir
    assert called_mapping == mapping
    assert called_threads == 2
    assert called_cast_dtype is None
    assert called_dtype_mapping is None

    # Metadata copied (except mapping) and source metadata dir preserved.
    assert (out_dir / "config.json").exists()
    assert not (out_dir / "fqn_to_file_index_mapping.json").exists()
    assert meta_dir.exists()
    assert (meta_dir / "config.json").exists()
    assert (meta_dir / "fqn_to_file_index_mapping.json").exists()


def test_main_raises_if_missing_metadata(tmp_path, monkeypatch):
    from tools import offline_hf_consolidation as script

    in_dir = tmp_path / "in_no_meta"
    out_dir = tmp_path / "out_no_meta"
    in_dir.mkdir()

    monkeypatch.setattr(script, "initialize_distributed", Mock())
    monkeypatch.setattr(script, "get_world_size_safe", lambda: 1)
    monkeypatch.setattr(script, "get_rank_safe", lambda: 0)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--model-name",
            "meta-llama/Llama-3.2-1B",
            "--input-dir",
            str(in_dir),
            "--output-dir",
            str(out_dir),
            "--backend",
            "gloo",
        ],
    )

    with pytest.raises(FileNotFoundError):
        script.main()
