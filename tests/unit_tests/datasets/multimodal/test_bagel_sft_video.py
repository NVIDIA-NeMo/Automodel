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

"""Tests for video placeholders in BAGEL SFT conversations."""

import json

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


def _dataset(tmp_path, rows):
    jsonl = tmp_path / "data.jsonl"
    jsonl.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return SftJSONLIterableDataset(
        dataset_name="sft",
        transform=_Transform(),
        tokenizer=_Tokenizer(),
        frame_sampler=lambda path: [Image.new("RGB", (28, 28))] * 2,
        jsonl_path_list=[str(jsonl)],
        data_dir_list=[str(tmp_path)],
        num_used_data=[len(rows)],
    )


def _turns(*human_turns):
    conversations = []
    for turn in human_turns:
        conversations += [{"from": "human", "value": turn}, {"from": "gpt", "value": "answer"}]
    return conversations


def test_sft_keeps_video_referenced_after_the_first_turn(tmp_path):
    rows = [
        {"video": "clip.mp4", "conversations": _turns("hello", "<video> describe it")},
        {"conversations": _turns("text only")},
    ]
    samples = iter(_dataset(tmp_path, rows))

    video_samples = [sample for sample in (next(samples), next(samples)) if sample["image_tensor_list"]]

    assert len(video_samples) == 1
    assert [item["type"] for item in video_samples[0]["sequence_plan"]] == [
        "text",
        "text",
        "vit_image",
        "vit_image",
        "text",
        "text",
    ]


def test_sft_drops_video_that_no_turn_references(tmp_path):
    rows = [{"video": "clip.mp4", "conversations": _turns("hello", "bye")}, {"conversations": _turns("text only")}]
    samples = iter(_dataset(tmp_path, rows))

    assert [len(next(samples)["image_tensor_list"]) for _ in range(2)] == [0, 0]
    assert len(next(samples)["sequence_plan"]) == 2


def test_sft_ignores_video_tag_in_assistant_turn(tmp_path):
    reply_only = _turns("hello")
    reply_only[1]["value"] = "literal <video> tag"
    reply_then_human = _turns("hello", "<video> describe it")
    reply_then_human[1]["value"] = "literal <video> tag"
    rows = [
        {"video": "clip.mp4", "conversations": reply_only},
        {"video": "clip.mp4", "conversations": reply_then_human},
    ]
    samples = iter(_dataset(tmp_path, rows))

    for _ in range(2):
        assert [(item["type"], item["loss"]) for item in next(samples)["sequence_plan"]] == [
            ("text", 0),
            ("text", 1),
            ("vit_image", 0),
            ("vit_image", 0),
            ("text", 0),
            ("text", 1),
        ]
