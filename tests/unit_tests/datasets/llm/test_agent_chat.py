#!/usr/bin/env python3
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import dataclasses
import json
import logging
import pickle

import pytest

from nemo_automodel.components.datasets.llm import agent_chat


def test_json_load_if_str_roundtrip_and_passthrough():
    payload = {"a": 1, "b": "two"}
    assert agent_chat._json_load_if_str(json.dumps(payload)) == payload
    assert agent_chat._json_load_if_str(payload) is payload


def test_sharegpt_to_chatml_maps_all_roles():
    conversations = [
        {"from": "system", "value": "sys"},
        {"from": "human", "value": "hi"},
        {"from": "gpt", "value": "hello"},
        {"from": "function_call", "value": '{"name":"f","arguments":{}}'},
        {"from": "observation", "value": "obs"},
    ]
    out = agent_chat._sharegpt_to_chatml(conversations)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool_call", "tool_response"]
    assert out[1]["content"] == "hi"
    assert out[3]["content"] == '{"name":"f","arguments":{}}'


def test_sharegpt_to_chatml_rejects_unknown_role():
    with pytest.raises(ValueError, match="Unsupported sharegpt role"):
        agent_chat._sharegpt_to_chatml([{"from": "narrator", "value": "x"}])


@pytest.mark.parametrize(
    "example",
    [
        {"messages": [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}]},
        {"conversations": [{"from": "human", "value": "question"}, {"from": "gpt", "value": "answer"}]},
        {
            "messages": [
                {"role": "user", "content": "question"},
                {"role": "tool_call", "content": '{"name":"f","arguments":{}}'},
                {"role": "tool_response", "content": "result"},
            ]
        },
        {
            "conversations": [
                {"from": "human", "value": "question"},
                {"from": "function_call", "value": '{"name":"f","arguments":{}}'},
                {"from": "observation", "value": "result"},
            ]
        },
    ],
)
def test_has_assistant_message_accepts_supported_schemas(example):
    assert agent_chat._has_assistant_message(example)


@pytest.mark.parametrize(
    "example",
    [
        {},
        {"messages": "invalid"},
        {"messages": [{"role": "user", "content": "question"}, "invalid"]},
        {"conversations": "invalid"},
        {"conversations": [{"from": "human", "value": "question"}, "invalid"]},
    ],
)
def test_has_assistant_message_rejects_incomplete_examples(example):
    assert not agent_chat._has_assistant_message(example)


def test_trim_after_last_assistant_removes_incomplete_tail():
    messages = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "unfinished"},
    ]

    assert agent_chat._trim_after_last_assistant(messages) == messages[:2]


def test_trim_after_last_assistant_keeps_trailing_tool_call():
    messages = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "follow-up"},
        {"role": "tool_call", "content": '{"name":"f","arguments":{}}'},
        {"role": "tool_call", "content": '{"name":"g","arguments":{}}'},
        {"role": "tool_response", "content": "f result"},
        {"role": "tool_response", "content": "g result"},
    ]

    assert agent_chat._trim_after_last_assistant(messages) == messages[:5]


def test_trim_after_last_assistant_leaves_user_only_trace_unchanged():
    messages = [{"role": "user", "content": "question"}]

    assert agent_chat._trim_after_last_assistant(messages) is messages


def test_convert_messages_collapses_parallel_tool_calls_and_pairs_responses():
    messages = [
        {"role": "user", "content": "weather in BJ and SH?"},
        {"role": "tool_call", "content": '{"name":"aqi","arguments":{"city":"BJ"}}'},
        {"role": "tool_call", "content": '{"name":"aqi","arguments":{"city":"SH"}}'},
        {"role": "tool_response", "content": "BJ=10"},
        {"role": "tool_response", "content": "SH=72"},
        {"role": "assistant", "content": "BJ good, SH mild."},
    ]
    out = agent_chat._convert_messages(messages, example_id=42)

    # user / assistant(2 tool_calls) / tool / tool / assistant
    assert [m["role"] for m in out] == ["user", "assistant", "tool", "tool", "assistant"]

    assistant_call = out[1]
    assert assistant_call["content"] == ""
    assert len(assistant_call["tool_calls"]) == 2
    assert [c["function"]["name"] for c in assistant_call["tool_calls"]] == ["aqi", "aqi"]
    assert [c["id"] for c in assistant_call["tool_calls"]] == ["call_42_0", "call_42_1"]
    # arguments stay as JSON strings when input was a dict
    assert assistant_call["tool_calls"][0]["function"]["arguments"] == '{"city": "BJ"}'

    # tool_response pairs in order with the prior tool_call ids
    assert out[2]["tool_call_id"] == "call_42_0" and out[2]["content"] == "BJ=10"
    assert out[3]["tool_call_id"] == "call_42_1" and out[3]["content"] == "SH=72"

    assert out[4]["role"] == "assistant" and out[4]["content"] == "BJ good, SH mild."


def test_convert_messages_passes_string_arguments_through_unchanged():
    raw_args = '{"city":"BJ"}'
    messages = [
        {"role": "user", "content": "?"},
        {"role": "tool_call", "content": json.dumps({"name": "aqi", "arguments": raw_args})},
    ]
    out = agent_chat._convert_messages(messages)
    assert out[1]["tool_calls"][0]["function"]["arguments"] == raw_args


def test_convert_messages_preserves_openai_tool_calls_and_results():
    messages = [
        {"role": "user", "content": "Inspect the repository."},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "I should list the files.",
            "tool_calls": [
                {
                    "id": "call_synth_1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": {"command": "ls"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_synth_1", "name": "bash", "content": "README.md"},
        {"role": "assistant", "content": "The repository contains a README."},
    ]

    out = agent_chat._convert_messages(messages, example_id="session")

    assert out[1] == {
        "role": "assistant",
        "content": "",
        "reasoning_content": "I should list the files.",
        "tool_calls": [
            {
                "id": "call_synth_1",
                "type": "function",
                "function": {"name": "bash", "arguments": '{"command": "ls"}'},
            }
        ],
    }
    assert out[2] == {"role": "tool", "content": "README.md", "tool_call_id": "call_synth_1", "name": "bash"}


def test_convert_messages_generates_missing_openai_tool_call_id():
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}],
        },
        {"role": "tool", "content": "contents"},
    ]

    out = agent_chat._convert_messages(messages, example_id="trace")

    assert out[0]["tool_calls"][0]["id"] == "call_trace_0"
    assert out[1]["tool_call_id"] == "call_trace_0"


def test_convert_messages_accepts_empty_openai_tool_calls():
    out = agent_chat._convert_messages([{"role": "assistant", "content": "done", "tool_calls": []}])

    assert out == [{"role": "assistant", "content": "done", "tool_calls": []}]


@pytest.mark.parametrize(
    ("tool_calls", "match"),
    [
        ({}, "must be a list"),
        (["bad"], "must be an object"),
        ([{}], "missing `function`"),
        ([{"function": {}}], "missing function `name`"),
    ],
)
def test_convert_messages_rejects_malformed_openai_tool_calls(tool_calls, match):
    with pytest.raises(ValueError, match=match):
        agent_chat._convert_messages([{"role": "assistant", "content": "", "tool_calls": tool_calls}])


def test_convert_messages_merges_tool_calls_into_prior_assistant_turn():
    # Datasets like Swift's agent traces emit an assistant "think/text" turn
    # immediately followed by tool_call turns. Logically they are one
    # assistant message; emitting two consecutive assistant turns would
    # diverge from what the model produces at inference and may render as
    # two separate `<|im_start|>assistant` blocks under some chat templates.
    messages = [
        {"role": "user", "content": "click button"},
        {"role": "assistant", "content": "<think>I should click at (1, 2).</think>"},
        {"role": "tool_call", "content": '{"name":"click","arguments":{"x":1,"y":2}}'},
        {"role": "tool_response", "content": "ok"},
        {"role": "assistant", "content": "done"},
    ]
    out = agent_chat._convert_messages(messages, example_id="abc")

    # user / assistant(think + tool_calls) / tool / assistant — not 5 turns
    assert [m["role"] for m in out] == ["user", "assistant", "tool", "assistant"]

    merged = out[1]
    assert merged["content"] == "<think>I should click at (1, 2).</think>"
    assert len(merged["tool_calls"]) == 1
    assert merged["tool_calls"][0]["function"]["name"] == "click"
    assert merged["tool_calls"][0]["id"] == "call_abc_0"
    assert out[2]["tool_call_id"] == "call_abc_0"


def test_convert_messages_does_not_merge_when_prior_assistant_already_has_tool_calls():
    # Two distinct rounds of tool calls separated by a tool_response must
    # stay as two assistant turns; merging would conflate independent calls.
    messages = [
        {"role": "user", "content": "?"},
        {"role": "tool_call", "content": '{"name":"a","arguments":{}}'},
        {"role": "tool_response", "content": "ra"},
        {"role": "tool_call", "content": '{"name":"b","arguments":{}}'},
        {"role": "tool_response", "content": "rb"},
    ]
    out = agent_chat._convert_messages(messages)
    assert [m["role"] for m in out] == ["user", "assistant", "tool", "assistant", "tool"]
    assert out[1]["tool_calls"][0]["function"]["name"] == "a"
    assert out[3]["tool_calls"][0]["function"]["name"] == "b"


def test_convert_messages_rejects_unknown_role():
    with pytest.raises(ValueError, match="Unsupported role"):
        agent_chat._convert_messages([{"role": "narrator", "content": "x"}])


def test_convert_messages_requires_tool_call_name():
    with pytest.raises(ValueError, match="tool_call missing `name`"):
        agent_chat._convert_messages([{"role": "tool_call", "content": "{}"}])


def test_format_example_builds_chat_payload_for_chatml(monkeypatch):
    captured = {}

    def fake_format_chat_template(**kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(agent_chat, "format_chat_template", fake_format_chat_template)

    class Tok:
        eos_token_id = 7
        pad_token_id = 3

    tok = Tok()
    example = {
        "id": 5,
        "tools": '[{"type":"function","function":{"name":"aqi","parameters":{}}}]',
        "messages": [
            {"role": "user", "content": "weather?"},
            {"role": "tool_call", "content": '{"name":"aqi","arguments":{"city":"BJ"}}'},
            {"role": "tool_response", "content": "ok"},
            {"role": "assistant", "content": "done"},
        ],
    }

    result = agent_chat._format_example(
        example,
        tok,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        seq_length=16,
        padding=False,
        truncation=False,
    )

    assert result == {"ok": True}
    assert captured["tokenizer"] is tok
    assert captured["seq_length"] == 16
    assert captured["answer_only_loss_mask"] is True

    tools = captured["tools"]
    assert tools[0]["function"]["name"] == "aqi"

    formatted = captured["formatted_text"]
    assert [m["role"] for m in formatted] == ["user", "assistant", "tool", "assistant"]
    assert formatted[1]["tool_calls"][0]["id"] == "call_5_0"
    assert formatted[2]["tool_call_id"] == "call_5_0"


def test_format_example_supports_sharegpt_input(monkeypatch):
    captured = {}

    def fake_format_chat_template(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(agent_chat, "format_chat_template", fake_format_chat_template)

    class Tok:
        eos_token_id = 0
        pad_token_id = 0

    example = {
        "tools": [],  # empty list should normalize to None
        "conversations": [
            {"from": "human", "value": "hi"},
            {"from": "gpt", "value": "hello"},
        ],
    }

    agent_chat._format_example(example, Tok(), 0, 0)

    assert captured["tools"] is None
    assert [m["role"] for m in captured["formatted_text"]] == ["user", "assistant"]


def test_format_example_trims_incomplete_last_turn(monkeypatch):
    captured = {}

    def fake_format_chat_template(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(agent_chat, "format_chat_template", fake_format_chat_template)

    class Tok:
        eos_token_id = 0
        pad_token_id = 0

    example = {
        "messages": [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "unfinished"},
        ]
    }

    agent_chat._format_example(example, Tok(), 0, 0, trim_incomplete_last_turn=True)

    assert captured["formatted_text"] == example["messages"][:2]


def test_format_example_trim_keeps_sharegpt_tool_call_target(monkeypatch):
    captured = {}

    def fake_format_chat_template(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(agent_chat, "format_chat_template", fake_format_chat_template)

    class Tok:
        eos_token_id = 0
        pad_token_id = 0

    example = {
        "conversations": [
            {"from": "human", "value": "question"},
            {"from": "gpt", "value": "answer"},
            {"from": "human", "value": "follow-up"},
            {"from": "function_call", "value": '{"name":"f","arguments":{}}'},
            {"from": "observation", "value": "result"},
        ]
    }

    agent_chat._format_example(example, Tok(), 0, 0, trim_incomplete_last_turn=True)

    formatted = captured["formatted_text"]
    assert [m["role"] for m in formatted] == ["user", "assistant", "user", "assistant"]
    assert formatted[-1]["tool_calls"][0]["function"]["name"] == "f"


def test_format_example_rejects_missing_messages_and_conversations():
    class Tok:
        eos_token_id = 0
        pad_token_id = 0

    with pytest.raises(ValueError, match="missing both `messages` and `conversations`"):
        agent_chat._format_example({}, Tok(), 0, 0)


def test_format_example_rejects_non_list_tools():
    class Tok:
        eos_token_id = 0
        pad_token_id = 0

    example = {"tools": '{"not": "a list"}', "messages": [{"role": "user", "content": "x"}]}
    with pytest.raises(ValueError, match="`tools` must be a list"):
        agent_chat._format_example(example, Tok(), 0, 0)


def test_make_agent_chat_dataset_requires_exactly_one_source():
    class Tok:
        eos_token_id = 0
        pad_token_id = 0

    with pytest.raises(ValueError, match="Exactly one of"):
        agent_chat.make_agent_chat_dataset(Tok())
    with pytest.raises(ValueError, match="Exactly one of"):
        agent_chat.make_agent_chat_dataset(Tok(), dataset_name="foo", path="bar.json")


def test_make_agent_chat_dataset_loads_hub_split_with_limit(monkeypatch):
    rows = [
        {
            "id": 0,
            "messages": [{"role": "user", "content": "q0"}, {"role": "assistant", "content": "a0"}],
            "tools": [],
        },
        {"id": 1, "messages": [{"role": "user", "content": "q1"}], "tools": []},
    ]
    captured_load = {}

    class DummyDataset:
        def __init__(self, items):
            self.items = items

        def __getitem__(self, idx):
            return self.items[idx]

        def __len__(self):
            return len(self.items)

        def filter(self, predicate):
            return DummyDataset([item for item in self.items if predicate(item)])

    def fake_load_dataset(name_or_loader, split=None, data_files=None, revision=None):
        captured_load["name"] = name_or_loader
        captured_load["split"] = split
        captured_load["data_files"] = data_files
        captured_load["revision"] = revision
        return DummyDataset(rows)

    monkeypatch.setattr(agent_chat, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(agent_chat, "_add_pad_token", lambda tok: 13)
    monkeypatch.setattr(agent_chat, "_format_example", lambda ex, *a, **kw: {"formatted": ex["id"]})

    class Tok:
        eos_token_id = 5

    ds = agent_chat.make_agent_chat_dataset(
        tokenizer=Tok(),
        dataset_name="dummy/agent",
        split="train",
        revision="refs/convert/parquet",
        filter_no_assistant=True,
        limit_dataset_samples=2,
    )

    assert captured_load["name"] == "dummy/agent"
    assert captured_load["split"] == "train[:2]"
    assert captured_load["revision"] == "refs/convert/parquet"
    assert [ds[i] for i in range(len(ds))] == [{"formatted": 0}]


def test_make_agent_chat_dataset_filters_overlong_examples(monkeypatch):
    rows = [
        {"id": 0, "messages": [{"role": "assistant", "content": "short"}], "tools": []},
        {"id": 1, "messages": [{"role": "assistant", "content": "long"}], "tools": []},
        {"id": 2, "messages": [{"role": "assistant", "content": "exact"}], "tools": []},
    ]

    class DummyDataset:
        def __init__(self, items):
            self.items = items

        def __getitem__(self, idx):
            return self.items[idx]

        def __len__(self):
            return len(self.items)

        def filter(self, predicate):
            return DummyDataset([item for item in self.items if predicate(item)])

    monkeypatch.setattr(agent_chat, "load_dataset", lambda *args, **kwargs: DummyDataset(rows))
    monkeypatch.setattr(agent_chat, "_add_pad_token", lambda tokenizer: 0)

    def fake_format(example, *args, seq_length=None, truncation=False, **kwargs):
        length = {0: 2, 1: 6, 2: 4}[example["id"]]
        if truncation and seq_length is not None:
            length = min(length, seq_length)
        return {"input_ids": list(range(length)), "labels": list(range(length))}

    monkeypatch.setattr(agent_chat, "_format_example", fake_format)

    ds = agent_chat.make_agent_chat_dataset(
        tokenizer=object(),
        dataset_name="dummy/agent",
        seq_length=4,
        truncation=True,
        filter_overlong=True,
    )

    # id=1 renders to seq_length + 1 tokens under the probe budget and is dropped;
    # id=2 lands on exactly seq_length, which fits, so it is kept.
    assert len(ds) == 2
    assert ds[0]["input_ids"] == [0, 1]
    assert ds[1]["input_ids"] == [0, 1, 2, 3]


def test_make_agent_chat_dataset_filter_overlong_requires_seq_length():
    with pytest.raises(ValueError, match="requires `seq_length`"):
        agent_chat.make_agent_chat_dataset(
            tokenizer=object(),
            dataset_name="dummy/agent",
            filter_overlong=True,
        )


def test_make_agent_chat_dataset_applies_chat_template_override(monkeypatch, tmp_path):
    template_path = tmp_path / "chat_template.jinja"
    template_path.write_text("{% generation %}{{ message.reasoning_content }}{% endgeneration %}")

    class DummyDataset:
        def __getitem__(self, idx):
            return {"id": idx}

        def __len__(self):
            return 1

    monkeypatch.setattr(agent_chat, "load_dataset", lambda *args, **kwargs: DummyDataset())
    monkeypatch.setattr(agent_chat, "_add_pad_token", lambda tokenizer: 0)
    monkeypatch.setattr(agent_chat, "_format_example", lambda example, *args, **kwargs: example)

    class Tokenizer:
        eos_token_id = 0
        chat_template = "original"

    tokenizer = Tokenizer()
    agent_chat.make_agent_chat_dataset(
        tokenizer=tokenizer,
        dataset_name="dummy/agent",
        chat_template=str(template_path),
    )

    assert tokenizer.chat_template == template_path.read_text()


def test_convert_messages_orphan_tool_response_gets_synthetic_id():
    # tool_response that does not follow a tool_call group must fall back to a
    # synthetic tool_call_id rather than silently reusing IDs from an earlier
    # tool_call group.
    messages = [
        {"role": "tool_call", "content": '{"name":"f","arguments":{}}'},
        {"role": "tool_response", "content": "ok"},
        {"role": "assistant", "content": "done"},
        {"role": "tool_response", "content": "orphan"},
    ]
    out = agent_chat._convert_messages(messages, example_id=7)

    paired_id = out[1]["tool_call_id"]
    orphan_id = out[3]["tool_call_id"]
    assert paired_id == out[0]["tool_calls"][0]["id"]
    assert orphan_id != paired_id
    assert "response" in orphan_id


def test_convert_messages_tool_call_with_none_content_is_rejected():
    # A tool_call dict with ``content: None`` must surface as a clear
    # ValueError about the missing ``name`` rather than an AttributeError.
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "tool_call", "content": None},
    ]
    with pytest.raises(ValueError, match="tool_call missing `name`"):
        agent_chat._convert_messages(messages)


def test_format_example_accepts_empty_tools_string(monkeypatch):
    # ``tools: ""`` (used by some on-disk ShareGPT exports to mean "no tools")
    # must be normalized to ``None`` rather than crashing ``json.loads("")``.
    captured = {}

    def fake_format_chat_template(**kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(agent_chat, "format_chat_template", fake_format_chat_template)

    class Tok:
        eos_token_id = 5
        pad_token_id = 0

    agent_chat._format_example(
        {"tools": "", "messages": [{"role": "user", "content": "hi"}]},
        Tok(),
        eos_token_id=5,
        pad_token_id=0,
    )
    assert captured["tools"] is None


# ---------- _extract_eval_samples_from_example ----------


def test_extract_eval_samples_single_toolcall():
    example = {
        "id": 42,
        "tools": json.dumps([{"name": "get_weather"}]),
        "messages": [
            {"role": "user", "content": "weather?"},
            {"role": "tool_call", "content": json.dumps({"name": "get_weather", "arguments": {"city": "Tokyo"}})},
            {"role": "tool_response", "content": "sunny"},
            {"role": "assistant", "content": "It is sunny."},
        ],
    }
    samples = agent_chat._extract_eval_samples_from_example(example)
    assert len(samples) == 1
    s = samples[0]
    assert s["example_id"] == 42
    assert s["turn_index"] == 0
    assert s["tools"] == [{"name": "get_weather"}]
    assert s["gt_tool_calls"] == [{"name": "get_weather", "arguments": {"city": "Tokyo"}}]
    # prompt is just the user turn — assistant tool_call comes next.
    assert s["prompt_messages"] == [{"role": "user", "content": "weather?"}]


def test_extract_eval_samples_multiple_toolcall_positions():
    example = {
        "id": "abc",
        "tools": [{"name": "f"}, {"name": "g"}],
        "messages": [
            {"role": "user", "content": "do two things"},
            {"role": "tool_call", "content": json.dumps({"name": "f", "arguments": {"x": 1}})},
            {"role": "tool_response", "content": "ok"},
            {"role": "assistant", "content": "first done"},
            {"role": "tool_call", "content": json.dumps({"name": "g", "arguments": {"y": 2}})},
            {"role": "tool_response", "content": "ok"},
            {"role": "assistant", "content": "all done"},
        ],
    }
    samples = agent_chat._extract_eval_samples_from_example(example)
    assert len(samples) == 2
    assert [s["turn_index"] for s in samples] == [0, 1]
    assert samples[0]["gt_tool_calls"] == [{"name": "f", "arguments": {"x": 1}}]
    assert samples[1]["gt_tool_calls"] == [{"name": "g", "arguments": {"y": 2}}]
    # Second sample's prompt is longer than first's.
    assert len(samples[1]["prompt_messages"]) > len(samples[0]["prompt_messages"])


def test_extract_eval_samples_parallel_calls_in_one_turn():
    example = {
        "id": 1,
        "tools": [{"name": "a"}, {"name": "b"}],
        "messages": [
            {"role": "user", "content": "do both"},
            {"role": "tool_call", "content": json.dumps({"name": "a", "arguments": {}})},
            {"role": "tool_call", "content": json.dumps({"name": "b", "arguments": {"k": 1}})},
            {"role": "tool_response", "content": "r1"},
            {"role": "tool_response", "content": "r2"},
            {"role": "assistant", "content": "done"},
        ],
    }
    samples = agent_chat._extract_eval_samples_from_example(example)
    # Parallel calls collapse into one assistant turn -> one eval sample.
    assert len(samples) == 1
    assert samples[0]["gt_tool_calls"] == [
        {"name": "a", "arguments": {}},
        {"name": "b", "arguments": {"k": 1}},
    ]


def test_extract_eval_samples_no_toolcalls_returns_empty():
    example = {
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
    }
    assert agent_chat._extract_eval_samples_from_example(example) == []


def test_extract_eval_samples_sharegpt_schema():
    example = {
        "id": 7,
        "tools": json.dumps([{"name": "search"}]),
        "conversations": [
            {"from": "human", "value": "find cats"},
            {"from": "function_call", "value": json.dumps({"name": "search", "arguments": {"q": "cats"}})},
            {"from": "observation", "value": "10 results"},
            {"from": "gpt", "value": "ok"},
        ],
    }
    samples = agent_chat._extract_eval_samples_from_example(example)
    assert len(samples) == 1
    assert samples[0]["gt_tool_calls"] == [{"name": "search", "arguments": {"q": "cats"}}]
    assert samples[0]["prompt_messages"] == [{"role": "user", "content": "find cats"}]


def test_extract_eval_samples_empty_tools_field_becomes_none():
    example = {
        "tools": "",
        "messages": [
            {"role": "user", "content": "x"},
            {"role": "tool_call", "content": json.dumps({"name": "f", "arguments": {}})},
            {"role": "tool_response", "content": "ok"},
        ],
    }
    samples = agent_chat._extract_eval_samples_from_example(example)
    assert len(samples) == 1
    assert samples[0]["tools"] is None


def test_extract_eval_samples_args_already_dict():
    # _convert_messages JSON-encodes dict args, but our normalizer must
    # round-trip them back to a dict so the evaluator can compare directly.
    example = {
        "messages": [
            {"role": "user", "content": "x"},
            {"role": "tool_call", "content": {"name": "f", "arguments": {"a": 1}}},
            {"role": "tool_response", "content": "ok"},
        ],
    }
    samples = agent_chat._extract_eval_samples_from_example(example)
    assert samples[0]["gt_tool_calls"] == [{"name": "f", "arguments": {"a": 1}}]


def test_format_example_forwards_train_on_last_turn_only(monkeypatch):
    # The last-turn restriction now lives in ``format_chat_template`` so it acts
    # on the hole-free assistant mask before reasoning_content is masked.
    # ``_format_example`` must forward the flag rather than post-process labels.
    captured = {}

    def fake_format_chat_template(**kwargs):
        captured.update(kwargs)
        return {"input_ids": [10, 11], "labels": [-100, 1]}

    monkeypatch.setattr(agent_chat, "format_chat_template", fake_format_chat_template)

    class Tok:
        eos_token_id = 0
        pad_token_id = 0

    example = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "x"}]}

    agent_chat._format_example(example, Tok(), 0, 0)
    assert captured["train_on_last_turn_only"] is False

    agent_chat._format_example(example, Tok(), 0, 0, train_on_last_turn_only=True)
    assert captured["train_on_last_turn_only"] is True


def test_convert_messages_preserves_assistant_reasoning_content():
    messages = [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4", "reasoning_content": "add two and two"},
    ]
    out = agent_chat._convert_messages(messages)
    assert out[1]["content"] == "4"
    assert out[1]["reasoning_content"] == "add two and two"


def test_convert_messages_reasoning_survives_tool_call_merge():
    # An assistant reasoning turn immediately followed by a tool_call group
    # merges into one assistant message that keeps the reasoning trace.
    messages = [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "reasoning_content": "I should call the weather tool"},
        {"role": "tool_call", "content": '{"name":"aqi","arguments":{"city":"BJ"}}'},
    ]
    out = agent_chat._convert_messages(messages, example_id=1)
    assert [m["role"] for m in out] == ["user", "assistant"]
    assert out[1]["reasoning_content"] == "I should call the weather tool"
    assert out[1]["tool_calls"][0]["function"]["name"] == "aqi"


def test_sharegpt_to_chatml_passes_reasoning_content_through():
    out = agent_chat._sharegpt_to_chatml([{"from": "gpt", "value": "hi", "reasoning_content": "be polite"}])
    assert out[0] == {"role": "assistant", "content": "hi", "reasoning_content": "be polite"}


def test_format_example_forwards_mask_reasoning_content(monkeypatch):
    captured = {}

    def fake_format_chat_template(**kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(agent_chat, "format_chat_template", fake_format_chat_template)

    class Tok:
        eos_token_id = 0
        pad_token_id = 0

    example = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}

    agent_chat._format_example(example, Tok(), 0, 0)
    assert captured["mask_reasoning_content"] is False

    agent_chat._format_example(example, Tok(), 0, 0, mask_reasoning_content=True)
    assert captured["mask_reasoning_content"] is True


def test_format_example_forwards_mask_generation_prompt(monkeypatch):
    captured = {}

    def fake_format_chat_template(**kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(agent_chat, "format_chat_template", fake_format_chat_template)

    class Tok:
        eos_token_id = 0
        pad_token_id = 0

    example = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}

    agent_chat._format_example(example, Tok(), 0, 0)
    assert captured["mask_generation_prompt"] is False

    agent_chat._format_example(example, Tok(), 0, 0, mask_generation_prompt=True)
    assert captured["mask_generation_prompt"] is True


def test_agent_chat_config_forwards_mask_generation_prompt(monkeypatch):
    captured = {}

    def fake_make(tokenizer, **kwargs):
        captured.update(kwargs)
        return "dataset"

    monkeypatch.setattr(agent_chat, "make_agent_chat_dataset", fake_make)
    cfg = agent_chat.AgentChatConfig(dataset_name="x", mask_generation_prompt=True)
    assert cfg.build(tokenizer=object()) == "dataset"
    assert captured["mask_generation_prompt"] is True
    assert agent_chat.AgentChatConfig(dataset_name="x").mask_generation_prompt is False


def test_agent_chat_config_positional_layout_is_unchanged():
    # The dataclass is not keyword-only, so the new field must come after every pre-existing
    # one: a positional construction written against the old layout keeps its meaning.
    cfg = agent_chat.AgentChatConfig(
        "x",  # dataset_name
        None,  # path
        "train",  # split
        None,  # revision
        False,  # filter_no_assistant
        False,  # filter_overlong
        False,  # trim_incomplete_last_turn
        None,  # chat_template
        64,  # seq_length
        None,  # limit_dataset_samples
        False,  # padding
        False,  # truncation
        False,  # mask_reasoning_content
        True,  # train_on_last_turn_only
        True,  # drop_history_reasoning_content
        True,  # truncate_history
    )
    assert cfg.train_on_last_turn_only is True
    assert cfg.drop_history_reasoning_content is True
    assert cfg.truncate_history is True
    assert cfg.mask_generation_prompt is False
    assert [f.name for f in dataclasses.fields(agent_chat.AgentChatConfig)][-1] == "mask_generation_prompt"


def test_convert_messages_drops_history_reasoning_keeps_last():
    # Two assistant turns each carry reasoning; only the final one should keep it.
    messages = [
        {"role": "user", "content": "weather BJ?"},
        {"role": "assistant", "content": "Beijing is sunny", "reasoning_content": "first thought"},
        {"role": "user", "content": "and SH?"},
        {"role": "assistant", "content": "Shanghai is rainy", "reasoning_content": "second thought"},
    ]
    out = agent_chat._convert_messages(messages, drop_history_reasoning_content=True)
    assistants = [m for m in out if m["role"] == "assistant"]
    assert "reasoning_content" not in assistants[0]
    assert assistants[1]["reasoning_content"] == "second thought"


def test_convert_messages_keeps_all_reasoning_by_default():
    messages = [
        {"role": "user", "content": "weather BJ?"},
        {"role": "assistant", "content": "Beijing is sunny", "reasoning_content": "first thought"},
        {"role": "user", "content": "and SH?"},
        {"role": "assistant", "content": "Shanghai is rainy", "reasoning_content": "second thought"},
    ]
    out = agent_chat._convert_messages(messages)
    assistants = [m for m in out if m["role"] == "assistant"]
    assert assistants[0]["reasoning_content"] == "first thought"
    assert assistants[1]["reasoning_content"] == "second thought"


def test_convert_messages_drop_history_reasoning_handles_tool_call_turn():
    # The final assistant turn is a tool_call merge; its reasoning must survive
    # while an earlier assistant turn's reasoning is dropped.
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello", "reasoning_content": "greet back"},
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "reasoning_content": "call the tool"},
        {"role": "tool_call", "content": '{"name":"aqi","arguments":{"city":"BJ"}}'},
    ]
    out = agent_chat._convert_messages(messages, example_id=1, drop_history_reasoning_content=True)
    assistants = [m for m in out if m["role"] == "assistant"]
    assert "reasoning_content" not in assistants[0]
    assert assistants[1]["reasoning_content"] == "call the tool"
    assert assistants[1]["tool_calls"][0]["function"]["name"] == "aqi"


def test_format_example_forwards_drop_history_reasoning_content(monkeypatch):
    captured = {}

    def fake_convert_messages(messages, example_id=None, drop_history_reasoning_content=False):
        captured["drop_history_reasoning_content"] = drop_history_reasoning_content
        return [{"role": "user", "content": "hi"}]

    def fake_format_chat_template(**kwargs):
        return {"ok": True}

    monkeypatch.setattr(agent_chat, "_convert_messages", fake_convert_messages)
    monkeypatch.setattr(agent_chat, "format_chat_template", fake_format_chat_template)

    class Tok:
        eos_token_id = 0
        pad_token_id = 0

    example = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}

    agent_chat._format_example(example, Tok(), 0, 0)
    assert captured["drop_history_reasoning_content"] is False

    agent_chat._format_example(example, Tok(), 0, 0, drop_history_reasoning_content=True)
    assert captured["drop_history_reasoning_content"] is True


def test_format_example_malformed_tools_json_reports_example_id():
    # A row whose `tools` is malformed JSON must fail with the example id, not an
    # opaque JSONDecodeError surfacing deep in the lazy dataloader map.
    class Tok:
        eos_token_id = 0
        pad_token_id = 0

    example = {"id": 99, "tools": "{not valid json", "messages": [{"role": "user", "content": "hi"}]}
    with pytest.raises(ValueError, match="id=99"):
        agent_chat._format_example(example, Tok(), 0, 0)


def test_format_example_malformed_tool_call_reports_example_id():
    # A malformed tool_call payload must also surface the example id.
    class Tok:
        eos_token_id = 0
        pad_token_id = 0

    example = {
        "id": "abc",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "tool_call", "content": "{bad json"},
        ],
    }
    with pytest.raises(ValueError, match="id='abc'"):
        agent_chat._format_example(example, Tok(), 0, 0)


def test_format_example_wraps_missing_fields_with_example_id():
    # The existing field-validation errors keep their text but gain the id tag.
    class Tok:
        eos_token_id = 0
        pad_token_id = 0

    with pytest.raises(ValueError, match="missing both `messages` and `conversations`"):
        agent_chat._format_example({"id": 7}, Tok(), 0, 0)
    with pytest.raises(ValueError, match="id=7"):
        agent_chat._format_example({"id": 7}, Tok(), 0, 0)


class _LenTok:
    """Tokenizer stub whose rendered length equals the total content words.

    ``apply_chat_template`` returns one id per whitespace token across all
    message contents, so a test controls the rendered length precisely.
    """

    def apply_chat_template(
        self,
        messages,
        tools=None,
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=False,
        padding=False,
        truncation=None,
        max_length=None,
    ):
        self.max_lengths = getattr(self, "max_lengths", [])
        self.max_lengths.append(max_length)
        n = sum(len(str(m.get("content", "")).split()) for m in messages)
        if truncation and max_length is not None:
            n = min(n, max_length)
        return {"input_ids": list(range(n)), "attention_mask": [1] * n}


def test_truncate_messages_to_fit_unchanged_when_already_fits():
    tok = _LenTok()
    messages = [
        {"role": "user", "content": "a b"},
        {"role": "assistant", "content": "c"},
    ]
    assert agent_chat._truncate_messages_to_fit(tok, messages, None, seq_length=100) == messages


def test_truncate_messages_to_fit_drops_oldest_exchanges():
    tok = _LenTok()
    messages = [
        {"role": "system", "content": "s"},  # 1
        {"role": "user", "content": "a a a"},  # 3  exchange 1
        {"role": "assistant", "content": "b"},  # 1
        {"role": "user", "content": "c c c"},  # 3  exchange 2
        {"role": "assistant", "content": "d"},  # 1
        {"role": "user", "content": "e"},  # 1  exchange 3 (final)
        {"role": "assistant", "content": "f"},  # 1
    ]
    # full = 11; budget 6: system(1) + ex3(2) = 3 fits, + ex2(4) = 7 overflows.
    out = agent_chat._truncate_messages_to_fit(tok, messages, None, seq_length=6)
    assert [m["role"] for m in out] == ["system", "user", "assistant"]
    assert out[1]["content"] == "e"


def test_truncate_messages_to_fit_returns_final_exchange_when_nothing_fits():
    tok = _LenTok()
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c c c c c"},
        {"role": "assistant", "content": "d d d d d"},
    ]
    # final exchange alone = system(1) + 5 + 5 = 11 > budget 4; minimal suffix kept.
    out = agent_chat._truncate_messages_to_fit(tok, messages, None, seq_length=4)
    assert [m["role"] for m in out] == ["system", "user", "assistant"]
    assert out[1]["content"] == "c c c c c"
    assert set(tok.max_lengths) == {5}


def test_truncate_messages_to_fit_no_user_boundary_unchanged():
    tok = _LenTok()
    messages = [
        {"role": "system", "content": "s s s"},
        {"role": "assistant", "content": "a a a"},
    ]
    assert agent_chat._truncate_messages_to_fit(tok, messages, None, seq_length=1) == messages


def test_format_example_truncate_history_runs_before_render(monkeypatch):
    # _format_example must truncate the converted messages before handing them
    # to format_chat_template, so only the kept suffix is rendered/supervised.
    tok = _LenTok()
    captured = {}

    def fake_format_chat_template(**kwargs):
        captured.update(kwargs)
        return {"input_ids": [1], "labels": [-100]}

    monkeypatch.setattr(agent_chat, "format_chat_template", fake_format_chat_template)

    example = {
        "messages": [
            {"role": "user", "content": "old old old"},
            {"role": "assistant", "content": "x"},
            {"role": "user", "content": "new"},
            {"role": "assistant", "content": "y"},
        ]
    }
    agent_chat._format_example(example, tok, 0, 0, seq_length=3, truncate_history=True)
    assert [m["role"] for m in captured["formatted_text"]] == ["user", "assistant"]
    assert captured["formatted_text"][0]["content"] == "new"


def _patch_minimal_loader(monkeypatch):
    """Patch load_dataset / pad-token / formatter so dataset build does no real work."""

    class DummyDataset:
        def __init__(self, items):
            self.items = items

        def __getitem__(self, idx):
            return self.items[idx]

        def __len__(self):
            return len(self.items)

    monkeypatch.setattr(
        agent_chat, "load_dataset", lambda *a, **k: DummyDataset([{"id": 0, "messages": [], "tools": []}])
    )
    monkeypatch.setattr(agent_chat, "_add_pad_token", lambda tok: 0)
    monkeypatch.setattr(agent_chat, "_format_example", lambda ex, *a, **kw: {"formatted": ex["id"]})


def test_make_agent_chat_dataset_warns_when_seq_length_inert(monkeypatch, caplog):
    # seq_length is forwarded to apply_chat_template(max_length=...), which the
    # tokenizer ignores unless truncation is on or padding == "max_length". With
    # the defaults the cap silently does nothing, so the builder must warn.
    _patch_minimal_loader(monkeypatch)

    class Tok:
        eos_token_id = 0

    with caplog.at_level(logging.WARNING, logger="nemo_automodel.components.datasets.llm.agent_chat"):
        agent_chat.make_agent_chat_dataset(tokenizer=Tok(), dataset_name="dummy/agent", seq_length=4096)
    assert any("has no effect" in r.getMessage() for r in caplog.records)


def test_make_agent_chat_dataset_no_warning_when_seq_length_used(monkeypatch, caplog):
    # When truncation is enabled (or padding == "max_length") the cap is real, so
    # there must be no spurious warning.
    _patch_minimal_loader(monkeypatch)

    class Tok:
        eos_token_id = 0

    with caplog.at_level(logging.WARNING, logger="nemo_automodel.components.datasets.llm.agent_chat"):
        agent_chat.make_agent_chat_dataset(
            tokenizer=Tok(), dataset_name="dummy/agent", seq_length=4096, truncation=True
        )
    assert not any("has no effect" in r.getMessage() for r in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="nemo_automodel.components.datasets.llm.agent_chat"):
        agent_chat.make_agent_chat_dataset(
            tokenizer=Tok(), dataset_name="dummy/agent", seq_length=4096, padding="max_length"
        )
    assert not any("has no effect" in r.getMessage() for r in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="nemo_automodel.components.datasets.llm.agent_chat"):
        agent_chat.make_agent_chat_dataset(tokenizer=Tok(), dataset_name="dummy/agent")
    assert not any("has no effect" in r.getMessage() for r in caplog.records)


def test_format_example_warns_and_keeps_when_all_labels_masked(monkeypatch, caplog):
    # If truncation drops every assistant token the loss mask is all-ignore. A
    # single such sample is harmless (it contributes nothing to the batch-normalized
    # loss), so the renderer warns with the id and returns the sample as-is rather
    # than hard-failing the run.
    monkeypatch.setattr(
        agent_chat,
        "format_chat_template",
        lambda **kw: {"input_ids": [1, 2, 3], "labels": [-100, -100, -100]},
    )

    class Tok:
        eos_token_id = 0
        pad_token_id = 0

    example = {"id": 123, "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "x"}]}
    with caplog.at_level(logging.WARNING, logger="nemo_automodel.components.datasets.llm.agent_chat"):
        result = agent_chat._format_example(example, Tok(), 0, 0)
    # Sample is kept unchanged (not dropped, not raised on).
    assert result["labels"] == [-100, -100, -100]
    # Warning fired and names the offending example id.
    warnings = [r.getMessage() for r in caplog.records if "no supervised tokens" in r.getMessage()]
    assert warnings and "123" in warnings[0]


def test_format_example_ok_when_some_label_supervised(monkeypatch):
    # A sample with at least one supervised label passes through unchanged.
    monkeypatch.setattr(
        agent_chat,
        "format_chat_template",
        lambda **kw: {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
    )

    class Tok:
        eos_token_id = 0
        pad_token_id = 0

    example = {"id": 1, "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "x"}]}
    assert agent_chat._format_example(example, Tok(), 0, 0)["labels"] == [-100, 2, 3]


def test_reasoning_content_coerced_to_str_via_both_paths():
    # Non-string reasoning_content is coerced consistently whether it enters
    # through the sharegpt converter or the chatml message converter.
    sharegpt = agent_chat._sharegpt_to_chatml([{"from": "gpt", "value": "hi", "reasoning_content": 123}])
    chatml = agent_chat._convert_messages([{"role": "assistant", "content": "hi", "reasoning_content": 123}])
    assert sharegpt[0]["reasoning_content"] == "123"
    assert chatml[0]["reasoning_content"] == "123"


def test_reasoning_content_helper_treats_empty_as_absent():
    assert agent_chat._reasoning_content({"reasoning_content": ""}) is None
    assert agent_chat._reasoning_content({}) is None
    assert agent_chat._reasoning_content({"reasoning_content": "x"}) == "x"


class _PicklableChatTokenizer:
    """Minimal picklable chat tokenizer stub."""

    eos_token_id = 2
    pad_token_id = 1
    eos_token = "</s>"
    pad_token = "<pad>"
    chat_template = "{{ messages }}{% generation %}"

    def apply_chat_template(
        self,
        messages,
        tools=None,
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=False,
        padding=False,
        truncation=False,
        max_length=None,
        **kwargs,
    ):
        ids = []
        masks = []
        for idx, msg in enumerate(messages):
            is_assistant = msg.get("role") == "assistant"
            tokens = [10 + idx] + [100 + ord(ch) for ch in str(msg.get("content", ""))]
            for call in msg.get("tool_calls", ()):
                tokens.extend(200 + ord(ch) for ch in str(call["function"]["name"]))
            ids.extend(tokens)
            masks.extend([1 if is_assistant else 0] * len(tokens))
        ids.append(self.eos_token_id)
        masks.append(1)
        result = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if return_assistant_tokens_mask:
            result["assistant_masks"] = masks
        return result if return_dict else ids


def test_make_agent_chat_dataset_pickle_roundtrip(monkeypatch):
    rows = [
        {
            "id": 0,
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok"},
            ],
        }
    ]
    monkeypatch.setattr(agent_chat, "load_dataset", lambda *args, **kwargs: rows)
    ds = agent_chat.make_agent_chat_dataset(tokenizer=_PicklableChatTokenizer(), dataset_name="dummy/agent")
    restored = pickle.loads(pickle.dumps(ds))  # noqa: S301
    assert len(restored) == len(ds)
    assert restored[0] == ds[0]


@pytest.mark.parametrize("mask_generation_prompt", [False, True])
def test_make_agent_chat_dataset_forwards_mask_generation_prompt(monkeypatch, mask_generation_prompt):
    rows = [
        {
            "id": 0,
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok"},
            ],
        }
    ]
    captured = {}

    def fake_format_chat_template(**kwargs):
        captured.update(kwargs)
        return {"input_ids": [1], "labels": [1]}

    monkeypatch.setattr(agent_chat, "load_dataset", lambda *args, **kwargs: rows)
    monkeypatch.setattr(agent_chat, "format_chat_template", fake_format_chat_template)
    ds = agent_chat.make_agent_chat_dataset(
        tokenizer=_PicklableChatTokenizer(),
        dataset_name="dummy/agent",
        mask_generation_prompt=mask_generation_prompt,
    )
    ds[0]
    assert captured["mask_generation_prompt"] is mask_generation_prompt
