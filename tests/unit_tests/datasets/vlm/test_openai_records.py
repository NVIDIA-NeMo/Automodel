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

"""make_meta_dataset reads OpenAI chat records from sources with "format": "openai"."""

import copy
import json
from pathlib import Path

import pytest

from nemo_automodel.components.datasets.vlm.datasets import make_meta_dataset

pytestmark = pytest.mark.cpu_only

TOOLS = [{"type": "function", "function": {"name": "ls", "description": "List.", "parameters": {"type": "object"}}}]
RECORD = {
    "messages": [
        {"role": "system", "content": "Use tools."},
        {"role": "user", "content": "Literal <image> text\n"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "look",
            "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "ls", "arguments": {"path": "/"}}}],
            "train_on_message": False,
        },
        {"role": "tool", "content": "bin", "tool_call_id": "c0"},
        {"role": "assistant", "content": "One folder.", "train_on_message": True},
    ],
    "tools": TOOLS,
    "chat_template_kwargs": {"reasoning_effort": "low"},
    "reasoning_effort": "medium",
    "metadata": {"source": "x"},
}


def _load(tmp_path: Path, *records: dict, **config) -> list[dict]:
    (tmp_path / "data.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"source": {"file_name": "data.jsonl", "format": "openai", **config}}))
    return make_meta_dataset(str(meta))


def _changed(**fields) -> dict:
    return {**copy.deepcopy(RECORD), **fields}


def _with_message(index: int, **fields) -> dict:
    record = copy.deepcopy(RECORD)
    record["messages"][index].update(fields)
    return record


def test_record_keeps_every_rendered_field(tmp_path: Path) -> None:
    (example,) = _load(tmp_path, RECORD)
    assert example["conversation"] == RECORD["messages"]
    # The chat template's own effort level wins over the coarser top-level one; metadata is dropped.
    assert example["chat_template_kwargs"] == {"reasoning_effort": "low", "tools": TOOLS}
    assert set(example) == {"conversation", "chat_template_kwargs"}


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"chat_template_kwargs": {}, "reasoning_effort": "max"}, "max"),
        ({"chat_template_kwargs": {"reasoning_effort": None}, "reasoning_effort": "high"}, "high"),
        ({"chat_template_kwargs": None, "reasoning_effort": None, "enable_thinking": False}, "none"),
        ({"chat_template_kwargs": None, "reasoning_effort": None, "enable_thinking": True}, None),
    ],
)
def test_effort_falls_back_to_the_records_own_fields(tmp_path: Path, fields: dict, expected: str | None) -> None:
    (example,) = _load(tmp_path, _changed(tools=None, **fields))
    assert example.get("chat_template_kwargs") == (None if expected is None else {"reasoning_effort": expected})


def test_content_and_arguments_are_normalized(tmp_path: Path) -> None:
    record = _with_message(1, content=[{"type": "text", "text": "a"}, {"type": "input_text", "text": "b"}])
    record["messages"][2]["content"] = None
    record["messages"][2]["tool_calls"][0]["function"]["arguments"] = '{"path": "/"}'
    (example,) = _load(tmp_path, record)
    assert example["conversation"][1]["content"] == "ab"
    assert example["conversation"][2] == RECORD["messages"][2]


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (_changed(messages=[]), "non-empty list"),
        (_with_message(1, content=[{"type": "image_url", "image_url": {}}]), "content must be text"),
        (_with_message(2, tool_calls=[{"function": {"name": "ls", "arguments": "[1]"}}]), "must be an object"),
        (_with_message(2, tool_calls=[{"function": {"name": "ls", "arguments": "{"}}]), "OpenAI chat record"),
        (_with_message(2, tool_calls=[{"function": {}}]), "'function' object with a name"),
        (_with_message(2, train_on_message=None), "message 2: every assistant message needs a boolean"),
        (_with_message(2, train_on_message=0), "message 2: every assistant message needs a boolean"),
        (_with_message(1, train_on_message=True), "message 1: 'train_on_message' is only for assistant"),
        (_with_message(4, train_on_message=False), "no assistant message"),
        (_changed(tools={"a": 1}), "'tools' a list"),
    ],
)
def test_malformed_records_are_rejected(tmp_path: Path, record: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message) as error:
        _load(tmp_path, record)
    assert "Dataset 'source'" in str(error.value)


def test_format_is_checked_and_flags_need_it(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown 'format' 'chatml'"):
        _load(tmp_path, RECORD, format="chatml")
    # Read as ShareGPT, the record would lose its tool turns and train the masked one.
    with pytest.raises(ValueError, match='set "format": "openai"'):
        _load(tmp_path, RECORD, format=None)


def test_conversation_records_are_checked_for_flags_too(tmp_path: Path) -> None:
    messages = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b", "train_on_message": True},
        {"role": "assistant", "content": "c"},
    ]
    with pytest.raises(ValueError, match="message 2: every assistant message"):
        _load(tmp_path, {"conversation": messages}, format=None)
    messages[2]["train_on_message"] = False
    (example,) = _load(tmp_path, {"conversation": messages}, format=None)
    assert example["conversation"] == messages
