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

"""make_meta_dataset keeps records already in Automodel's conversation format as written."""

import json
from pathlib import Path

import pytest

from nemo_automodel.components.datasets.vlm.datasets import make_meta_dataset

RECORD = {
    "conversation": [
        {"role": "system", "content": "Answer briefly."},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "charts/0.png", "height": 400, "width": 776},
                {"type": "text", "text": "\nWhat does <image> mean here?"},
                {"type": "image", "image": "/abs/1.png"},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "A tag."}], "reasoning_content": "It is text."},
    ],
    "mm_inputs_meta": {"images_meta": [[400, 776], [10, 10]]},
}


def _meta(tmp_path: Path, records: list[dict], **config) -> str:
    (tmp_path / "data.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"source": {"file_name": "data.jsonl", "media_dir": "/media", **config}}))
    return str(meta)


def test_conversation_records_are_kept_as_written(tmp_path: Path) -> None:
    (example,) = make_meta_dataset(_meta(tmp_path, [RECORD]))
    system, user, assistant = example["conversation"]
    assert system == RECORD["conversation"][0]
    # Relative media paths join media_dir; text keeps its whitespace and literal tags.
    assert user["content"] == [
        {"type": "image", "image": "/media/charts/0.png", "height": 400, "width": 776},
        {"type": "text", "text": "\nWhat does <image> mean here?"},
        {"type": "image", "image": "/abs/1.png"},
    ]
    assert assistant == RECORD["conversation"][2]
    assert example["mm_inputs_meta"] == RECORD["mm_inputs_meta"]
    # The record read from disk is the only copy changed.
    assert RECORD["conversation"][1]["content"][0]["image"] == "charts/0.png"


def test_conversation_records_keep_their_chat_template_kwargs(tmp_path: Path) -> None:
    options = {"tools": [{"type": "function", "function": {"name": "done"}}], "reasoning_effort": "low"}
    (example,) = make_meta_dataset(_meta(tmp_path, [{**RECORD, "chat_template_kwargs": options}]))
    assert example["chat_template_kwargs"] == options
    with pytest.raises(ValueError, match="'chat_template_kwargs' must be an object"):
        make_meta_dataset(_meta(tmp_path, [{**RECORD, "chat_template_kwargs": ["tools"]}]))


def test_conversation_records_take_source_options(tmp_path: Path) -> None:
    examples = make_meta_dataset(_meta(tmp_path, [RECORD, RECORD], sample_ratio=1.5, data_augment=True))
    assert len(examples) == 3 and all(example["data_augment"] for example in examples)


def test_sharegpt_records_and_a_conversation_column_still_convert(tmp_path: Path) -> None:
    sharegpt = {
        "conversation": [{"role": "user", "content": "<image>Describe."}, {"role": "assistant", "content": "A cat."}],
        "images": ["cat.png"],
    }
    (example,) = make_meta_dataset(_meta(tmp_path, [sharegpt], columns={"messages": "conversation"}))
    assert example["conversation"][0]["content"] == [
        {"type": "image", "image": "/media/cat.png"},
        {"type": "text", "text": "Describe."},
    ]


@pytest.mark.parametrize(
    "conversation",
    [[], [{"sender": "user", "fragments": [{"t": "text", "value": "hi"}]}], "hello"],
)
def test_malformed_conversation_records_are_rejected(tmp_path: Path, conversation) -> None:
    with pytest.raises(ValueError, match="Dataset 'source'"):
        make_meta_dataset(_meta(tmp_path, [{"conversation": conversation}]))
