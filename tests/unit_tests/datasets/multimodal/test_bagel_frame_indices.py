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

"""Tests for BAGEL random sampling across frame intervals."""

from unittest.mock import patch

import pytest

from nemo_automodel.components.datasets.multimodal.video import get_frame_indices


@pytest.mark.parametrize(("length", "count", "expected"), [(6, 3, [1, 3, 5]), (5, 3, [0, 2, 4]), (2, 3, [0, 1, 1])])
def test_random_sampling_includes_interval_end(length: int, count: int, expected: list[int]) -> None:
    # Choose the last candidate deterministically, including in one-frame intervals.
    with patch("random.choice", side_effect=lambda candidates: candidates[-1]) as choose:
        indices = get_frame_indices(count, length, sample="rand")

    assert choose.call_count == min(count, length)
    assert indices == expected
