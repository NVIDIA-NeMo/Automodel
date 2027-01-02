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

"""Tests for FrameSampler and video frame-reading helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from nemo_automodel.components.datasets.multimodal import video
from nemo_automodel.components.datasets.multimodal.video import FrameSampler, get_frame_indices

pytestmark = pytest.mark.cpu_only


def _make_frame_folder(root: Path, count: int, size: tuple[int, int] = (8, 8)) -> str:
    for idx in range(count):
        Image.new("RGB", size, color=(idx % 256, 0, 0)).save(root / f"frame_{idx}.jpg")
    return f"{root}/"


def _make_png_frame_folder(root: Path, count: int, size: tuple[int, int] = (8, 8)) -> str:
    for idx in range(count):
        Image.new("RGB", size, color=(idx % 256, (idx // 256) % 256, 0)).save(root / f"frame_{idx}.png")
    return f"{root}/"


def _frame_pixel_ids(frames: list[Image.Image]) -> list[int]:
    ids: list[int] = []
    for frame in frames:
        pixel = frame.getpixel((0, 0))
        assert isinstance(pixel, tuple)
        ids.append(int(pixel[0]))
    return ids


class _FakeBatch:
    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def asnumpy(self) -> np.ndarray:
        return self._array


class _FakeVideoReader:
    def __init__(self, vlen: int, fps: float = 30.0, height: int = 8, width: int = 8) -> None:
        self._vlen = vlen
        self._fps = fps
        self._height = height
        self._width = width
        self.last_batch_indices: list[int] | None = None

    def __len__(self) -> int:
        return self._vlen

    def get_avg_fps(self) -> float:
        return self._fps

    def get_batch(self, indices: list[int]) -> _FakeBatch:
        self.last_batch_indices = list(indices)
        arr = np.zeros((len(indices), self._height, self._width, 3), dtype=np.uint8)
        for out_idx, frame_idx in enumerate(indices):
            arr[out_idx, :, :, 0] = frame_idx % 256
        return _FakeBatch(arr)


def test_frame_sampler_default_args_folder(tmp_path: Path) -> None:
    folder = _make_frame_folder(tmp_path, count=60)
    frames = FrameSampler()(folder)
    assert len(frames) == 60
    assert all(isinstance(frame, Image.Image) for frame in frames)


def test_frame_sampler_default_args_short_folder(tmp_path: Path) -> None:
    folder = _make_frame_folder(tmp_path, count=3)
    frames = FrameSampler()(folder)
    assert len(frames) == 3


def test_frame_sampler_fps_mode_respects_max_num_frames_folder(tmp_path: Path) -> None:
    folder = _make_png_frame_folder(tmp_path, count=60)
    frames = FrameSampler(max_num_frames=10, sample="fps1")(folder)
    ids = _frame_pixel_ids(frames)
    assert len(frames) == 10
    assert len(set(ids)) == 10
    assert ids == [2, 8, 14, 20, 26, 32, 38, 44, 50, 56]


def test_frame_sampler_fps_mode_unlimited_folder(tmp_path: Path) -> None:
    folder = _make_png_frame_folder(tmp_path, count=60)
    frames = FrameSampler(sample="fps1")(folder)
    ids = _frame_pixel_ids(frames)
    assert len(frames) == 60
    assert ids == list(range(60))


def test_frame_sampler_fps1_short_folder_preserves_unique_pixel_ids(tmp_path: Path) -> None:
    folder = _make_png_frame_folder(tmp_path, count=4)
    frames_fps1 = FrameSampler(max_num_frames=8, sample="fps1")(folder)
    assert _frame_pixel_ids(frames_fps1) == [0, 1, 2, 3]

    frames_capped = FrameSampler(max_num_frames=2, sample="fps1")(folder)
    assert _frame_pixel_ids(frames_capped) == [0, 2]

    frames_fps05 = FrameSampler(max_num_frames=8, sample="fps0.5")(folder)
    assert _frame_pixel_ids(frames_fps05) == [1, 3]


def test_frame_sampler_fps_mode_samples_even_when_vlen_le_max(tmp_path: Path) -> None:
    folder = _make_png_frame_folder(tmp_path, count=10)
    frames = FrameSampler(max_num_frames=20, sample="fps0.5")(folder)
    assert _frame_pixel_ids(frames) == [1, 3, 5, 7, 9]

    long_dir = tmp_path / "long"
    long_dir.mkdir(exist_ok=True)
    long_folder = _make_png_frame_folder(long_dir, count=60)
    long_frames = FrameSampler(max_num_frames=10, sample="fps0.5")(long_folder)
    assert _frame_pixel_ids(long_frames) == [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]


def test_frame_sampler_max_less_than_min_does_not_crash(tmp_path: Path) -> None:
    folder = _make_frame_folder(tmp_path, count=60)
    frames = FrameSampler(max_num_frames=4)(folder)
    assert len(frames) == 4


def test_frame_sampler_bounded_rand_preserves_bagel_range(tmp_path: Path) -> None:
    folder = _make_frame_folder(tmp_path, count=60)
    sampler = FrameSampler(max_num_frames=12, min_num_frames=8, sample="rand")
    counts = [len(sampler(folder)) for _ in range(10)]
    assert all(8 <= count <= 12 for count in counts)


def test_frame_sampler_empty_folder(tmp_path: Path) -> None:
    folder = f"{tmp_path}/"
    assert FrameSampler()(folder) == []
    assert FrameSampler(max_num_frames=4)(folder) == []
    assert FrameSampler(max_num_frames=4, sample="fps1")(folder) == []


def test_get_frame_indices_empty_video_does_not_raise() -> None:
    assert get_frame_indices(num_frames=8, vlen=0, sample="rand") == []
    assert get_frame_indices(num_frames=8, vlen=0, sample="middle") == []


def test_frame_sampler_decord_default_and_fps_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    readers: list[_FakeVideoReader] = []

    def _make_reader(vlen: int = 60, fps: float = 1.0) -> _FakeVideoReader:
        reader = _FakeVideoReader(vlen=vlen, fps=fps)
        readers.append(reader)
        return reader

    class _FakeDecord:
        def __init__(self, reader: _FakeVideoReader) -> None:
            self._reader = reader
            self.VideoReader = lambda path, num_threads=1: self._reader

    monkeypatch.setattr(video, "decord", _FakeDecord(_make_reader(vlen=60, fps=1.0)))
    frames = FrameSampler()("sample.mp4")
    assert len(frames) == 60

    monkeypatch.setattr(video, "decord", _FakeDecord(_make_reader(vlen=60, fps=1.0)))
    frames = FrameSampler(max_num_frames=10, sample="fps1")("sample.mp4")
    assert len(frames) == 10
    assert readers[-1].last_batch_indices is not None
    assert len(readers[-1].last_batch_indices) == 10

    monkeypatch.setattr(video, "decord", _FakeDecord(_make_reader(vlen=60, fps=1.0)))
    frames = FrameSampler(sample="fps1")("sample.mp4")
    assert len(frames) == 59

    monkeypatch.setattr(video, "decord", _FakeDecord(_make_reader(vlen=60, fps=30.0)))
    frames = FrameSampler(max_num_frames=4)("sample.mp4")
    assert len(frames) == 4


def test_read_frames_decord_clip_and_empty_fps(monkeypatch: pytest.MonkeyPatch) -> None:
    reader = _FakeVideoReader(vlen=120, fps=10.0)
    monkeypatch.setattr(video, "decord", type("_Decord", (), {"VideoReader": lambda p, num_threads=1: reader}))

    frames = video.read_frames_decord(
        "sample.mp4",
        num_frames=4,
        sample="fps10",
        clip=(2.0, 4.0),
        min_num_frames=8,
    )
    assert len(frames) == 4
    assert reader.last_batch_indices is not None
    assert all(20 <= idx < 40 for idx in reader.last_batch_indices)

    short_reader = _FakeVideoReader(vlen=2, fps=1.0)
    monkeypatch.setattr(video, "decord", type("_Decord", (), {"VideoReader": lambda p, num_threads=1: short_reader}))
    assert FrameSampler(sample="fps0.1")("short.mp4") == []
    assert short_reader.last_batch_indices is None
