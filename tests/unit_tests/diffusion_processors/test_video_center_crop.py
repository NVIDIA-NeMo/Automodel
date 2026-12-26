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

"""Every video loader returns frames of exactly the requested size."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from tools.diffusion.preprocessing_multiprocess import _extract_evenly_spaced_frames
from tools.diffusion.processors.ltx2 import LTX2Processor
from tools.diffusion.processors.wan import WanProcessor

NUM_FRAMES = 9


class _FakeCapture:
    """A ``cv2.VideoCapture`` over white frames, so the test needs no codec."""

    size = (0, 0)

    def __init__(self, path):
        width, height = self.size
        self._props = {
            cv2.CAP_PROP_FPS: 24.0,
            cv2.CAP_PROP_FRAME_COUNT: NUM_FRAMES,
            cv2.CAP_PROP_FRAME_WIDTH: width,
            cv2.CAP_PROP_FRAME_HEIGHT: height,
        }

    def isOpened(self):
        return True

    def get(self, prop):
        return self._props[prop]

    def set(self, prop, value):
        return True

    def read(self):
        width, height = self.size
        return True, np.full((height, width, 3), 255, dtype=np.uint8)

    def release(self):
        pass


def _evenly_spaced(target_size):
    return _extract_evenly_spaced_frames("clip.mp4", NUM_FRAMES, target_size)[0]


def _base_loader(target_size):
    return WanProcessor().load_video_frames("clip.mp4", target_size, num_frames=NUM_FRAMES)[0]


def _ltx2_loader(target_size):
    video, first_frame = LTX2Processor().load_video("clip.mp4", target_size, num_frames=NUM_FRAMES)
    assert video.shape == (1, 3, NUM_FRAMES, *target_size)
    return [first_frame]


@pytest.mark.parametrize("load", [_evenly_spaced, _base_loader, _ltx2_loader])
@pytest.mark.parametrize(
    "source, target",
    [
        ((832, 480), (960, 544)),  # int(832 * (960 / 832)) == 959
        ((480, 832), (544, 960)),
        ((1280, 720), (960, 544)),
    ],
)
def test_center_crop_returns_the_target_size(monkeypatch, load, source, target):
    monkeypatch.setattr(_FakeCapture, "size", source)
    monkeypatch.setattr(cv2, "VideoCapture", _FakeCapture)
    width, height = target

    frames = load((height, width))

    assert {frame.shape for frame in frames} == {(height, width, 3)}
