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

"""Tests for sampling BAGEL videos stored as individual frames."""

from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from nemo_automodel.components.datasets.multimodal.video import read_frames_folder


@pytest.mark.parametrize(("count", "expected"), [(12, [1, 5, 9]), (3, [0, 1, 2]), (2, [0, 1])])
def test_open_only_selected_frames(tmp_path: Path, count: int, expected: list[int]) -> None:
    for index in reversed(range(count)):
        Image.new("L", (4, 4), index).save(tmp_path / f"frame_{index}.jpg", quality=100)

    with patch.object(Image, "open", wraps=Image.open) as opened:
        frames = read_frames_folder(str(tmp_path), num_frames=3, min_num_frames=3, sample="middle")

    assert opened.call_count == len(expected)
    assert [frame.getpixel((0, 0)) for frame in frames] == [(i, i, i) for i in expected]
