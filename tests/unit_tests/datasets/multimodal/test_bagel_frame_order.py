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

"""Tests for the order of BAGEL frame-folder images."""

import pytest

from nemo_automodel.components.datasets.multimodal.video import sort_frames


@pytest.mark.parametrize("name", ["clip_{}.jpg", "clip_{}.jpeg", "clip_{}.png", "clip_{}.JPG", "clip-{}.jpg", "{}.jpg"])
def test_frames_are_sorted_by_number(name: str) -> None:
    ordered = [name.format(i) for i in (1, 2, 10, 100)]

    assert sort_frames([ordered[2], ordered[0], ordered[3], ordered[1]]) == ordered


def test_names_without_a_number_come_first() -> None:
    assert sort_frames(["clip_1.jpg", "cover.jpg"]) == ["cover.jpg", "clip_1.jpg"]
