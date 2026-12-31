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

"""Images are encoded upright, also when a camera stored them sideways."""

from types import SimpleNamespace

import pytest
from PIL import Image

pytest.importorskip("cv2")

from nemo_automodel.components.datasets.diffusion.multi_tier_bucketing import MultiTierBucketCalculator
from tools.diffusion import preprocessing_multiprocess as pm


@pytest.mark.parametrize(
    ("orientation", "size"), [(None, (256, 128)), (1, (256, 128)), (6, (128, 256)), (8, (128, 256))]
)
def test_process_image_applies_exif_orientation(tmp_path, monkeypatch, orientation, size):
    exif = Image.Exif()
    if orientation is not None:
        exif[0x0112] = orientation
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (256, 128)).save(path, exif=exif)
    encoded = []
    processor = SimpleNamespace(
        model_type="flux",
        target_resolution=lambda width, height, bucket: bucket["resolution"],
        preprocess_image=lambda image: encoded.append(image.size),
        encode_image=lambda *args: None,
        encode_text=lambda *args: {},
        get_cache_data=lambda *args: {},
    )
    monkeypatch.setattr(pm, "_worker_processor", processor)
    monkeypatch.setattr(pm, "_worker_calculator", MultiTierBucketCalculator(quantization=64, max_pixels=256 * 128))

    result = pm._process_image((str(path), str(tmp_path / "cache"), False, "a photo"))

    assert encoded == [size]
    assert result["original_resolution"] == list(size)
    assert result["bucket_resolution"] == list(size)
