# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""How many frames of a clip the video preprocessing CLI encodes."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

cv2 = pytest.importorskip("cv2")

from tools.diffusion import preprocessing_multiprocess as pm
from tools.diffusion.processors.hunyuan import HunyuanVideoProcessor
from tools.diffusion.processors.wan import WanProcessor

pytestmark = pytest.mark.cpu_only

CLIP_FRAMES = 33


class _InlinePool:
    """Stand-in for a ``multiprocessing`` pool that works in the calling process."""

    def __init__(self, processes):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        pass

    def starmap(self, func, args):
        return [func(*arg) for arg in args]


@pytest.fixture
def frame_counts(tmp_path, monkeypatch):
    """Return a function that preprocesses one clip and returns ``num_frames`` of every cached sample."""
    (tmp_path / "videos").mkdir()
    writer = cv2.VideoWriter(str(tmp_path / "videos" / "clip.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 24, (32, 32))
    for _ in range(CLIP_FRAMES):
        writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    writer.release()

    # Everything but the models runs for real: argument parsing, video decoding and frame selection.
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(pm.multiprocessing, "get_context", lambda method: SimpleNamespace(Pool=_InlinePool))
    for processor in (WanProcessor, HunyuanVideoProcessor):
        for method in ("load_models", "encode_text", "encode_video", "get_cache_data"):
            monkeypatch.setattr(processor, method, lambda self, *args, **kwargs: {})
    monkeypatch.setattr(HunyuanVideoProcessor, "encode_first_frame", lambda self, *args: None)

    def run(*args):
        cache = tmp_path / "cache"
        argv = ["--video_dir", str(tmp_path / "videos"), "--output_dir", str(cache), "--height", "16", "--width", "16"]
        monkeypatch.setattr(sys, "argv", ["preprocessing_multiprocess", "video", *argv, *args])
        pm.main()
        shards = json.loads((cache / "metadata.json").read_text())["shards"]
        return [item["num_frames"] for shard in shards for item in json.loads((cache / shard).read_text())]

    return run


@pytest.mark.parametrize("processor", ["wan", "hunyuan"])
def test_video_mode_encodes_the_full_video_by_default(frame_counts, processor):
    assert frame_counts("--processor", processor) == [CLIP_FRAMES]


def test_ltx2_without_a_frame_count_stops_before_writing(frame_counts, tmp_path):
    with pytest.raises(ValueError, match="--target_frames or --num_frames"):
        frame_counts("--processor", "ltx2")
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("option", ["--target_frames", "--num_frames"])
def test_video_mode_uses_the_requested_frame_count(frame_counts, option):
    assert frame_counts("--processor", "wan", option, "17") == [17]


@pytest.mark.parametrize("args, samples", [([], 10), (["--num_frames", "4"], 4)])
def test_frames_mode_caches_one_sample_per_frame(frame_counts, args, samples):
    assert frame_counts("--processor", "wan", "--mode", "frames", *args) == [1] * samples
