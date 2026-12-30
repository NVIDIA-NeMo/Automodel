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

"""Tests for transparent images in BAGEL datasets."""

import io

import pytest
from PIL import Image

from nemo_automodel.components.datasets.multimodal.utils import pil_img2rgb


@pytest.mark.parametrize(
    "mode, clear, solid, expected",
    [
        ("LA", (0, 0), (40, 255), (40, 40, 40)),
        ("RGBA", (0, 0, 0, 0), (10, 20, 30, 255), (10, 20, 30)),
        ("L", 255, 40, (40, 40, 40)),
        ("RGB", (255, 255, 255), (10, 20, 30), (10, 20, 30)),
    ],
)
def test_transparent_pixels_become_white(
    mode: str, clear: int | tuple[int, ...], solid: int | tuple[int, ...], expected: tuple[int, int, int]
) -> None:
    """A PNG with a transparent (or white) left pixel and a solid right pixel."""
    image = Image.new(mode, (2, 1), clear)
    image.putpixel((1, 0), solid)
    png = io.BytesIO()
    image.save(png, format="PNG")

    rgb = pil_img2rgb(Image.open(png))

    assert rgb.mode == "RGB"
    assert [rgb.getpixel((x, 0)) for x in range(2)] == [(255, 255, 255), expected]
