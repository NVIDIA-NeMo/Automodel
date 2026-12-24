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

"""Tests for image placeholders in BAGEL SFT conversations."""

import json

import pytest
import torch
from PIL import Image

from nemo_automodel.components.datasets.multimodal.datasets import SftJSONLIterableDataset


class _Tokenizer:
    def encode(self, text):
        return list(range(len(text.split())))


class _Transform:
    stride = 14

    def __call__(self, image, img_num=1):
        """Return a zero tensor of shape [channels, height, width]."""
        return torch.zeros(3, 28, 28)


@pytest.mark.parametrize(
    ("num_images", "human_turns", "expected"),
    [
        (1, ["<image> first", "<image> again"], ["vit_image", "text", "text", "text", "text"]),
        (2, ["<image> first", "<image> second"], ["vit_image", "text", "text", "vit_image", "text", "text"]),
        (1, ["<image> <image> both"], ["vit_image", "text", "text"]),
    ],
)
def test_sft_plans_at_most_one_entry_per_image(tmp_path, num_images, human_turns, expected):
    names = [f"{i}.png" for i in range(num_images)]
    for name in names:
        Image.new("RGB", (28, 28)).save(tmp_path / name)
    conversations = []
    for turn in human_turns:
        conversations += [{"from": "human", "value": turn}, {"from": "gpt", "value": "answer"}]
    jsonl = tmp_path / "data.jsonl"
    jsonl.write_text(json.dumps({"image": names, "conversations": conversations}) + "\n")

    dataset = SftJSONLIterableDataset(
        dataset_name="sft",
        transform=_Transform(),
        tokenizer=_Tokenizer(),
        frame_sampler=None,
        jsonl_path_list=[str(jsonl)],
        data_dir_list=[str(tmp_path)],
        num_used_data=[1],
    )
    sample = next(iter(dataset))

    assert [item["type"] for item in sample["sequence_plan"]] == expected
    assert len(sample["image_tensor_list"]) == expected.count("vit_image")
