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

"""Meta-dataset ``data_augment`` flags and the per-image seeds handed to processors."""

import json
import logging

import pytest

from nemo_automodel.components.datasets.vlm import image_augment
from nemo_automodel.components.datasets.vlm.datasets import make_meta_dataset


def _row(text: str) -> dict:
    return {
        "messages": [{"role": "user", "content": f"<image>{text}"}, {"role": "assistant", "content": "ok"}],
        "images": ["a.png"],
    }


def test_meta_dataset_flags_every_sample_of_a_data_augment_source(tmp_path):
    (tmp_path / "plain.jsonl").write_text(json.dumps(_row("one")) + "\n")
    (tmp_path / "jitter.jsonl").write_text("".join(json.dumps(_row(text)) + "\n" for text in ("two", "three")))
    meta = {
        "plain": {"file_name": "plain.jsonl", "media_dir": str(tmp_path)},
        "jitter": {"file_name": "jitter.jsonl", "media_dir": str(tmp_path), "data_augment": True},
    }
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(json.dumps(meta))
    examples = make_meta_dataset(str(meta_path))
    assert sorted(bool(example.get("data_augment")) for example in examples) == [False, True, True]

    meta["jitter"]["data_augment"] = "yes"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="'data_augment' must be a boolean"):
        make_meta_dataset(str(meta_path))


def test_seeds_are_stable_per_sample_and_image(caplog):
    class Augments:
        def augmented_image_size(self, height, width, seed):
            return height, width

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "a.png"},
                {"type": "text", "text": "hi"},
                {"type": "image", "image": "b.png"},
            ],
        },
        {"role": "assistant", "content": "ok"},
    ]
    seeded = image_augment.attach_image_augment_seeds(conversation, 3, Augments())
    seeds = [item["augment_seed"] for item in seeded[0]["content"] if item["type"] == "image"]
    assert seeds == [image_augment.image_augment_seed(3, 0), image_augment.image_augment_seed(3, 1)]
    assert len(set(seeds)) == 2
    assert image_augment.attach_image_augment_seeds(conversation, 3, Augments()) == seeded
    assert image_augment.attach_image_augment_seeds(conversation, 4, Augments()) != seeded
    assert all("augment_seed" not in item for item in conversation[0]["content"])

    # A processor that cannot augment gets the conversation unchanged, with one warning.
    class Plain:
        pass

    image_augment._warned_processors.discard("Plain")
    with caplog.at_level(logging.WARNING, logger=image_augment.__name__):
        assert image_augment.attach_image_augment_seeds(conversation, 3, Plain()) == conversation
        image_augment.attach_image_augment_seeds(conversation, 3, Plain())
    assert sum("does not implement image augmentation" in record.message for record in caplog.records) == 1
