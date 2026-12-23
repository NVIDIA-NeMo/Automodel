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
"""Tests for the video preprocessing CLI."""

import importlib.util
import json
import sys
from types import ModuleType
from unittest.mock import patch

import pytest

if "cv2" not in sys.modules and importlib.util.find_spec("cv2") is None:
    sys.modules["cv2"] = ModuleType("cv2")

from tools.diffusion import preprocessing_multiprocess


@pytest.mark.parametrize("processor", ["ltx2", "ltx2.5"])
def test_video_cli_accepts_ltx_processors(tmp_path, monkeypatch, processor):
    argv = ["preprocessing_multiprocess.py", "video", "--video_dir", str(tmp_path), "--output_dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*argv, "--processor", processor])

    with patch.object(preprocessing_multiprocess, "preprocess_video_dataset") as preprocess:
        preprocessing_multiprocess.main()

    assert preprocess.call_args.kwargs["processor_name"] == processor


def _preprocess(tmp_path, processor):
    """Run the driver up to its GPU check, which comes after the cache check and fails here."""
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    with patch.object(preprocessing_multiprocess.torch.cuda, "device_count", return_value=0):
        preprocessing_multiprocess.preprocess_video_dataset(
            video_dir=str(video_dir), output_dir=str(tmp_path / "cache"), processor_name=processor
        )


@pytest.mark.parametrize(("cached", "requested"), [("ltx2", "ltx2.5"), ("ltx2.5", "ltx2")])
def test_video_preprocessing_refuses_another_processors_cache(tmp_path, cached, requested):
    # Clip files do not have the processor in their names, and metadata.json is written last. An
    # interrupted run over another processor's cache would leave mixed clips under the old metadata.
    metadata_file = tmp_path / "cache" / "metadata.json"
    metadata_file.parent.mkdir()
    metadata_file.write_text(json.dumps({"processor": cached, "shards": []}))

    with pytest.raises(ValueError, match=f"--processor '{cached}'.*different --output_dir"):
        _preprocess(tmp_path, requested)

    assert json.loads(metadata_file.read_text())["processor"] == cached


@pytest.mark.parametrize(
    ("metadata", "requested"),
    [
        (None, "ltx2.5"),
        ('{"shards": []}', "ltx2.5"),
        ('{"processor": "ltx2.5", "shards": []}', "ltx2.5"),
        ('{"processor": "wan", "shards": []}', "wan2.1"),  # two names of one processor
        ('{"processor": "ltx2", "sha', "ltx2.5"),  # an interrupted write, which no loader can read
        ("", "ltx2.5"),
    ],
)
def test_video_preprocessing_accepts_new_or_matching_cache(tmp_path, metadata, requested):
    if metadata is not None:
        (tmp_path / "cache").mkdir()
        (tmp_path / "cache" / "metadata.json").write_text(metadata)

    with pytest.raises(RuntimeError, match="No GPUs available"):
        _preprocess(tmp_path, requested)
