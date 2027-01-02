#!/usr/bin/env python3
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

import dataclasses
import json

import pytest

import nemo_automodel.components.datasets.llm.chat_dataset as tcd
from nemo_automodel.components.datasets.llm.formatting_utils import _resolve_chat_template


def test_is_hf_repo_id_and_as_iter_and_normalize():
    # _is_hf_repo_id basic behavior
    assert tcd._is_hf_repo_id("org/name") is True
    # local-like path should be False (Path exists check may vary, so use a name with no slash)
    assert tcd._is_hf_repo_id("localpath") is False

    # _as_iter yields strings and rejects non-strings
    assert list(tcd._as_iter("a")) == ["a"]
    assert list(tcd._as_iter(["a", "b"])) == ["a", "b"]
    with pytest.raises(ValueError):
        list(tcd._as_iter(["a", 1]))

    # _normalize_messages converts content to string and validates roles
    msgs = [
        {"role": "system", "content": 123},
        {"role": "user", "content": None},
        {"role": "assistant", "content": True},
    ]
    norm = tcd._normalize_messages(msgs)
    assert [m["role"] for m in norm] == ["system", "user", "assistant"]
    assert [m["content"] for m in norm] == ["123", "", "True"]

    with pytest.raises(ValueError):
        tcd._normalize_messages([{"role": "badrole", "content": "x"}])


def test_normalize_messages_supports_reasoning_and_tool_call_fields():
    msgs = [
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "think step",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"city": "Seattle"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": None},
    ]

    norm = tcd._normalize_messages(msgs)
    assert norm[0]["content"] == ""
    assert norm[0]["reasoning_content"] == "think step"
    assert norm[0]["tool_calls"][0]["function"]["arguments"] == '{"city": "Seattle"}'
    assert norm[1]["content"] == ""

    none_reasoning = tcd._normalize_messages([{"role": "assistant", "content": "", "reasoning_content": None}])
    assert none_reasoning[0]["reasoning_content"] == ""


@pytest.mark.parametrize("no_calls", [None, []])
def test_normalize_messages_drops_tool_calls_without_calls(no_calls):
    msgs = [
        {"role": "user", "content": "hi", "tool_calls": no_calls},
        {"role": "assistant", "content": "hello", "tool_calls": no_calls},
    ]
    assert tcd._normalize_messages(msgs) == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    assert msgs[1]["tool_calls"] == no_calls  # input rows are left untouched


def test_normalize_tool_calls_autofills_missing_id_and_type():
    msgs = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "fn_a", "arguments": {"x": 1}}},
                {"id": "", "type": "", "function": {"name": "fn_b", "arguments": "{}"}},
            ],
        }
    ]
    norm = tcd._normalize_messages(msgs)
    calls = norm[0]["tool_calls"]
    assert calls[0]["id"] == "call_0"
    assert calls[0]["type"] == "function"
    assert calls[0]["function"]["arguments"] == '{"x": 1}'
    assert calls[1]["id"] == "call_1"
    assert calls[1]["type"] == "function"


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"city": "北京", "note": "São Paulo"}, '{"city": "北京", "note": "São Paulo"}'),
        # The tokenizer rejects a lone surrogate, so only that character stays escaped.
        ({"city": "北京", "note": "\ud83d"}, r'{"city": "北京", "note": "\ud83d"}'),
    ],
    ids=["non_ascii", "lone_surrogate"],
)
def test_normalize_tool_calls_preserves_unicode_in_dict_arguments(arguments, expected):
    msgs = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "get_weather", "arguments": arguments}}],
        }
    ]
    norm = tcd._normalize_messages(msgs)
    # Chat templates print the string as is, so \uXXXX escapes would become training text.
    assert norm[0]["tool_calls"][0]["function"]["arguments"] == expected


@pytest.mark.parametrize(
    ("message", "error_pattern"),
    [
        (
            [{"role": "assistant", "content": "", "reasoning_content": 1}],
            "reasoning_content",
        ),
        (
            [{"role": "assistant", "content": "", "tool_calls": "bad"}],
            "tool_calls",
        ),
        (
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": 123, "type": "function", "function": {"name": "fn", "arguments": "{}"}}],
                }
            ],
            "tool_calls\\[0\\]\\.id",
        ),
        (
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "call_1", "type": 1, "function": {"name": "fn", "arguments": "{}"}}],
                }
            ],
            "tool_calls\\[0\\]\\.type",
        ),
        (
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {"arguments": "{}"}}],
                }
            ],
            "function.name",
        ),
        (
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "fn"}}],
                }
            ],
            "function.arguments",
        ),
        (
            [{"role": "tool", "content": "result"}],
            "tool_call_id",
        ),
    ],
)
def test_normalize_messages_rejects_malformed_reasoning_and_tool_fields(message, error_pattern):
    with pytest.raises(ValueError, match=error_pattern):
        tcd._normalize_messages(message)


def test_load_jsonl_preserves_unicode_line_separators_inside_strings(tmp_path):
    path = tmp_path / "unicode-separator.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": "before\u2028after"}]},
        {"messages": [{"role": "assistant", "content": "before\u2029after"}]},
    ]
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    assert tcd._load_openai_messages(str(path)) == rows


def test_load_openai_messages_local_and_errors(tmp_path, monkeypatch):
    # Create local files: JSONL and JSON
    jsonl = tmp_path / "data.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                json.dumps({"messages": [{"role": "user", "content": "u1"}]}),
                json.dumps({"messages": [{"role": "assistant", "content": "a1"}]}),
            ]
        ),
        encoding="utf-8",
    )

    json_file = tmp_path / "data.json"
    json_file.write_text(
        json.dumps(
            [
                {"messages": [{"role": "user", "content": "u2"}]},
                {"messages": [{"role": "assistant", "content": "a2"}]},
            ]
        ),
        encoding="utf-8",
    )

    rows = tcd._load_openai_messages([str(jsonl), str(json_file)])
    assert len(rows) == 4
    assert rows[0]["messages"][0]["content"] == "u1"

    # Missing file
    with pytest.raises(FileNotFoundError):
        tcd._load_openai_messages([str(jsonl), str(json_file), str(tmp_path / "missing.json")])

    # No files
    with pytest.raises(RuntimeError):
        tcd._load_openai_messages([])

    # HF branch: force as repo-id and ensure delegated call is returned.
    # Default shuffle_seed is None so no .shuffle() call is made.
    monkeypatch.setattr(tcd, "_is_hf_repo_id", lambda v: True)
    sentinel = object()
    monkeypatch.setattr(tcd, "load_dataset", lambda *a, **k: sentinel)
    assert tcd._load_openai_messages("org/name", split="train") is sentinel


def test_load_openai_messages_local_skip_invalid_samples(tmp_path):
    jsonl = tmp_path / "broken.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                json.dumps({"messages": [{"role": "user", "content": "ok-1"}]}),
                '{"messages":[{"role":"user","content":"unterminated}]',
                json.dumps({"messages": [{"role": "assistant", "content": "ok-2"}]}),
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(json.JSONDecodeError):
        tcd._load_openai_messages(str(jsonl), skip_invalid_samples=False)

    rows = tcd._load_openai_messages(str(jsonl), skip_invalid_samples=True)
    assert len(rows) == 2
    assert rows[0]["messages"][0]["content"] == "ok-1"
    assert rows[1]["messages"][0]["content"] == "ok-2"


def test_load_openai_messages_keeps_rows_with_unicode_line_separators(tmp_path):
    # JSON allows raw U+2028/U+2029/U+0085 inside strings; str.splitlines() would cut these rows in half.
    row = {"messages": [{"role": "user", "content": "a\u2028b\u2029c\u0085d"}, {"role": "assistant", "content": "ok"}]}
    jsonl = tmp_path / "data.jsonl"
    jsonl.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    rows = tcd._load_openai_messages(str(jsonl))

    assert len(rows) == 1
    assert rows[0]["messages"][0]["content"] == "a\u2028b\u2029c\u0085d"


@pytest.mark.parametrize(
    ("split", "expected"),
    [
        (None, (None, None)),
        ("train", ("train", None)),
        ("train[:]", ("train", (None, None))),
        ("train[1024:]", ("train", ("1024", None))),
        ("validation[:-5%]", ("validation", (None, "-5%"))),
        ("train[-10:90%]", ("train", ("-10", "90%"))),
        ("train[bad:]", ("train[bad:]", None)),
    ],
)
def test_parse_split_slice(
    split: str | None, expected: tuple[str | None, tuple[str | None, str | None] | None]
) -> None:
    assert tcd._parse_split_slice(split) == expected


@pytest.mark.parametrize("suffix", [".jsonl", ".json"])
def test_load_openai_messages_local_applies_split_slice(tmp_path, suffix):
    data = [{"messages": [{"role": "user", "content": f"q{i}"}]} for i in range(10)]
    fp = tmp_path / f"data{suffix}"
    if suffix == ".jsonl":
        fp.write_text("\n".join(json.dumps(r) for r in data), encoding="utf-8")
    else:
        fp.write_text(json.dumps(data), encoding="utf-8")

    def contents(rows):
        return [r["messages"][0]["content"] for r in rows]

    assert contents(tcd._load_openai_messages(str(fp), split="train[:2]")) == ["q0", "q1"]
    assert contents(tcd._load_openai_messages(str(fp), split="train[8:]")) == ["q8", "q9"]
    assert contents(tcd._load_openai_messages(str(fp), split="train[3:5]")) == ["q3", "q4"]
    # A plain split name keeps every row.
    assert len(tcd._load_openai_messages(str(fp), split="train")) == 10


@pytest.mark.parametrize(
    ("split", "expected"),
    [
        ("train[-2:]", ["q8", "q9"]),
        ("train[:-8]", ["q0", "q1"]),
        ("train[-3:-1]", ["q7", "q8"]),
        ("train[:20%]", ["q0", "q1"]),
        ("train[80%:]", ["q8", "q9"]),
        ("train[-25%:]", ["q8", "q9"]),
        ("train[:33%]", ["q0", "q1", "q2"]),
    ],
)
def test_load_openai_messages_local_applies_negative_and_percent_slices(tmp_path, split, expected):
    """Local files honor the same slice syntax ``datasets`` accepts, instead of returning every row."""
    fp = tmp_path / "data.jsonl"
    fp.write_text(
        "\n".join(json.dumps({"messages": [{"role": "user", "content": f"q{i}"}]}) for i in range(10)),
        encoding="utf-8",
    )
    rows = tcd._load_openai_messages(str(fp), split=split)
    assert [r["messages"][0]["content"] for r in rows] == expected


def _write_numbered_jsonl(fp, num_rows):
    fp.write_text(
        "\n".join(json.dumps({"messages": [{"role": "user", "content": f"q{i}"}]}) for i in range(num_rows)),
        encoding="utf-8",
    )


def test_load_openai_messages_local_mixed_unit_slice_matches_datasets(tmp_path):
    """If either bound has ``%`` both are percents, as in ``datasets``."""
    fp = tmp_path / "data.jsonl"
    _write_numbered_jsonl(fp, 200)
    rows = tcd._load_openai_messages(str(fp), split="train[10:50%]")
    assert [r["messages"][0]["content"] for r in rows] == [f"q{i}" for i in range(20, 100)]


@pytest.mark.parametrize("split", ["train[50%:150]", "train[:150%]"])
def test_load_openai_messages_local_rejects_out_of_range_percent(tmp_path, split):
    fp = tmp_path / "data.jsonl"
    _write_numbered_jsonl(fp, 200)
    with pytest.raises(ValueError, match="Percent slice boundaries"):
        tcd._load_openai_messages(str(fp), split=split)


def test_load_openai_messages_local_rejects_unparsed_slice(tmp_path):
    fp = tmp_path / "data.jsonl"
    fp.write_text(json.dumps({"messages": [{"role": "user", "content": "q"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported split slice"):
        tcd._load_openai_messages(str(fp), split="train[:1.5%]")


@pytest.mark.parametrize(
    ("split", "expected"),
    [("train[:10%]", list(range(10))), ("train[95%:]", list(range(95, 100))), ("train[-5:]", list(range(95, 100)))],
)
def test_load_openai_messages_hf_shuffles_before_percent_and_negative_slices(monkeypatch, split, expected):
    """Percent and negative slices are applied after the shuffle, like absolute ones."""
    monkeypatch.setattr(tcd, "_is_hf_repo_id", lambda v: True)
    calls = {}

    class _FakeDataset:
        def __len__(self):
            return 100

        def shuffle(self, seed=None):
            calls["shuffle_seed"] = seed
            return self

        def select(self, indices):
            calls["select_indices"] = list(indices)
            return self

    def _load_dataset(*args, **kwargs):
        calls["split"] = kwargs["split"]
        return _FakeDataset()

    monkeypatch.setattr(tcd, "load_dataset", _load_dataset)
    tcd._load_openai_messages("org/name", split=split, shuffle_seed=42)
    assert calls["split"] == "train"
    assert calls["shuffle_seed"] == 42
    assert calls["select_indices"] == expected


def test_load_openai_messages_hf_shuffle_and_slice(monkeypatch):
    """Verify that HF datasets are shuffled before slicing."""
    monkeypatch.setattr(tcd, "_is_hf_repo_id", lambda v: True)

    call_log = {}

    class _FakeDataset:
        def __init__(self, items):
            self._items = items

        def __len__(self):
            return len(self._items)

        def shuffle(self, seed=None):
            call_log["shuffle_seed"] = seed
            return self

        def select(self, indices):
            call_log["select_indices"] = list(indices)
            return _FakeDataset([self._items[i] for i in indices])

    fake_ds = _FakeDataset(list(range(100)))
    monkeypatch.setattr(tcd, "load_dataset", lambda *a, **k: fake_ds)

    # Default (shuffle_seed=None) — no shuffling
    result = tcd._load_openai_messages("org/name", split="train")
    assert "shuffle_seed" not in call_log
    assert result is fake_ds

    # With shuffle seed — shuffle then return
    call_log.clear()
    result = tcd._load_openai_messages("org/name", split="train", shuffle_seed=42)
    assert call_log["shuffle_seed"] == 42
    assert "select_indices" not in call_log

    # Split with slice — shuffle then select
    call_log.clear()
    result = tcd._load_openai_messages("org/name", split="train[10:20]", shuffle_seed=42)
    assert call_log["shuffle_seed"] == 42
    assert call_log["select_indices"] == list(range(10, 20))

    # Custom seed
    call_log.clear()
    tcd._load_openai_messages("org/name", split="train", shuffle_seed=123)
    assert call_log["shuffle_seed"] == 123


def test_tool_calling_chat_dataset_happy_path_and_edge_cases(monkeypatch):
    # Stub tokenizer
    class Tok:
        eos_token_id = 1
        chat_template = "{{ default }}"

    tok = Tok()

    # Monkeypatch helpers used inside the module under test
    monkeypatch.setattr(tcd, "_has_chat_template", lambda _tok: True)
    monkeypatch.setattr(tcd, "_add_pad_token", lambda _tok: 3)

    calls = []

    def fake_format(tokenizer, normalized, eos_id, pad_id, **kwargs):
        calls.append(
            {
                "normalized": normalized,
                "eos": eos_id,
                "pad": pad_id,
                "kwargs": kwargs,
            }
        )
        return {"input_ids": [1, 2], "labels": [0, 1], "attention_mask": [1, 1]}

    monkeypatch.setattr(tcd, "format_chat_template", fake_format)

    # Three rows exercising the supported `tools` shapes:
    #  - native list (passes through)
    #  - JSON-encoded string (parsed back to a list — common JSONL layout)
    #  - empty list (normalized to None)
    tools_list = [{"type": "function", "function": {"name": "t"}}]
    dataset_rows = [
        {
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
            ],
            "tools": tools_list,
        },
        {
            "messages": [
                {"role": "user", "content": 7},
                {"role": "assistant", "content": 8},
            ],
            "tools": json.dumps(tools_list),
        },
        {
            "messages": [
                {"role": "user", "content": "noop"},
                {"role": "assistant", "content": "ok"},
            ],
            "tools": [],
        },
    ]

    monkeypatch.setattr(tcd, "_load_openai_messages", lambda *a, **k: dataset_rows)

    ds = tcd.ChatDataset(
        "ignored",
        tok,
        seq_length=16,
        start_of_turn_token="<|sot|>",
        chat_template="{{ override }}",
        mask_reasoning_content=True,
        mask_generation_prompt=True,
    )

    # init effects
    assert ds.pad_token_id == 3  # from _add_pad_token
    assert tok.chat_template == "{{ override }}"
    assert len(ds) == 3

    item0 = ds[0]
    item1 = ds[1]
    item2 = ds[2]
    assert item0["input_ids"] == [1, 2] and item1["attention_mask"] == [1, 1]
    assert item2["input_ids"] == [1, 2]

    # tools shapes flow through correctly:
    #  - row 0: list passed verbatim
    #  - row 1: JSON string parsed back to the same list
    #  - row 2: empty list normalized to None
    assert calls[0]["kwargs"]["tools"] == tools_list
    assert calls[1]["kwargs"]["tools"] == tools_list
    assert calls[2]["kwargs"]["tools"] is None
    assert calls[0]["kwargs"]["mask_reasoning_content"] is True
    assert calls[0]["kwargs"]["mask_generation_prompt"] is True

    # Bad row: messages not a list → ValueError
    monkeypatch.setattr(tcd, "_load_openai_messages", lambda *a, **k: [{"messages": "oops"}])
    ds_bad = tcd.ChatDataset("ignored", tok)
    with pytest.raises(ValueError):
        _ = ds_bad[0]


def test_chat_dataset_rejects_invalid_tools_field(monkeypatch):
    class Tok:
        eos_token_id = 1
        chat_template = "{{ default }}"

    tok = Tok()
    monkeypatch.setattr(tcd, "_has_chat_template", lambda _tok: True)
    monkeypatch.setattr(tcd, "_add_pad_token", lambda _tok: 0)
    monkeypatch.setattr(
        tcd,
        "format_chat_template",
        lambda *a, **k: {"input_ids": [], "labels": [], "attention_mask": []},
    )

    base_messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
    ]

    # Non-string, non-list `tools` (e.g. a dict) used to be silently nulled,
    # which left tool_calls in messages without a matching schema. Now it
    # surfaces a ValueError so misconfigured datasets fail loudly.
    monkeypatch.setattr(
        tcd,
        "_load_openai_messages",
        lambda *a, **k: [{"messages": base_messages, "tools": {"not": "alist"}}],
    )
    ds = tcd.ChatDataset("ignored", tok)
    with pytest.raises(ValueError, match="`tools` must be a list"):
        _ = ds[0]

    # Malformed JSON string is also surfaced rather than dropped.
    monkeypatch.setattr(
        tcd,
        "_load_openai_messages",
        lambda *a, **k: [{"messages": base_messages, "tools": "[not json"}],
    )
    ds_bad_json = tcd.ChatDataset("ignored", tok)
    with pytest.raises(ValueError, match="not valid JSON"):
        _ = ds_bad_json[0]


def test_chat_dataset_skip_invalid_samples_does_not_filter_structured_bad_rows(monkeypatch):
    """skip_invalid_samples only affects JSONL parse errors, not invalid message rows after load."""

    class Tok:
        eos_token_id = 1
        chat_template = "{{ default }}"

    tok = Tok()
    monkeypatch.setattr(tcd, "_has_chat_template", lambda _tok: True)
    monkeypatch.setattr(tcd, "_add_pad_token", lambda _tok: 3)
    monkeypatch.setattr(
        tcd, "format_chat_template", lambda *a, **k: {"input_ids": [1], "labels": [1], "attention_mask": [1]}
    )

    dataset_rows = [
        {"messages": [{"role": "user", "content": "ok"}]},
        {"messages": "bad"},
        {"messages": [{"role": "assistant", "content": "ok2"}]},
    ]
    monkeypatch.setattr(tcd, "_load_openai_messages", lambda *a, **k: dataset_rows)

    ds = tcd.ChatDataset("ignored", tok, skip_invalid_samples=True)
    assert len(ds) == 3
    assert ds[0]["input_ids"] == [1]
    with pytest.raises(ValueError):
        _ = ds[1]
    assert ds[2]["attention_mask"] == [1]


def test_resolve_chat_template_none():
    assert _resolve_chat_template(None) is None


def test_resolve_chat_template_plain_text_file(tmp_path):
    template = "{% for msg in messages %}{{ msg.content }}{% endfor %}"
    f = tmp_path / "template.jinja"
    f.write_text(template, encoding="utf-8")
    assert _resolve_chat_template(str(f)) == template


def test_resolve_chat_template_json_file(tmp_path):
    template = "{% for msg in messages %}{{ msg.role }}: {{ msg.content }}{% endfor %}"
    f = tmp_path / "tokenizer_config.json"
    f.write_text(json.dumps({"chat_template": template, "other_key": 123}), encoding="utf-8")
    assert _resolve_chat_template(str(f)) == template


@pytest.mark.parametrize(
    "content",
    [
        json.dumps({"model_type": "llama", "vocab_size": 32000}),
        json.dumps({"chat_template": [{"name": "default", "template": "{{ messages }}"}]}),
        "",
    ],
    ids=["json-without-key", "json-named-templates", "empty-file"],
)
def test_resolve_chat_template_file_without_a_template_raises(tmp_path, content):
    f = tmp_path / "template.json"
    f.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="holds no Jinja template"):
        _resolve_chat_template(str(f))


def test_resolve_chat_template_literal_string():
    template = "{% for msg in messages %}{{ msg.content }}{% endfor %}"
    assert _resolve_chat_template(template) == template


def test_resolve_chat_template_nonexistent_path_raises():
    with pytest.raises(ValueError, match="neither an existing file nor a Jinja template"):
        _resolve_chat_template("/no/such/file/template.jinja")


def test_tool_calling_chat_dataset_errors(monkeypatch):
    # No tokenizer
    with pytest.raises(ValueError):
        tcd.ChatDataset("ignored", None)

    # Tokenizer provided but missing chat template support
    class Tok:
        eos_token_id = 1
        chat_template = None

    monkeypatch.setattr(tcd, "_has_chat_template", lambda _tok: False)
    with pytest.raises(ValueError):
        tcd.ChatDataset("ignored", Tok())


class TestParquetLoading:
    """Tests for local Parquet/directory loading in _load_openai_messages.

    Addresses review comment: the Parquet loading branch needs test coverage.
    """

    def test_load_parquet_directory(self, tmp_path):
        """Loading a directory containing .parquet files should work."""
        from datasets import Dataset

        data = [
            {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]},
            {"messages": [{"role": "user", "content": "bye"}, {"role": "assistant", "content": "goodbye"}]},
        ]
        ds = Dataset.from_list(data)
        ds.to_parquet(tmp_path / "data.parquet")

        result = tcd._load_openai_messages(str(tmp_path), split="train")
        assert len(result) == 2
        assert result[0]["messages"][0]["content"] == "hi"

    def test_load_parquet_with_split_slice(self, tmp_path):
        """Split slicing like 'train[:1]' should work on local Parquet datasets."""
        from datasets import Dataset

        data = [
            {"messages": [{"role": "user", "content": f"msg{i}"}, {"role": "assistant", "content": f"reply{i}"}]}
            for i in range(5)
        ]
        ds = Dataset.from_list(data)
        ds.to_parquet(tmp_path / "data.parquet")

        result = tcd._load_openai_messages(str(tmp_path), split="train[:2]")
        assert len(result) == 2

    def test_load_single_parquet_file(self, tmp_path):
        """Loading a single .parquet file path should work via data_files."""
        from datasets import Dataset

        data = [
            {"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]},
            {"messages": [{"role": "user", "content": "ping"}, {"role": "assistant", "content": "pong"}]},
            {"messages": [{"role": "user", "content": "foo"}, {"role": "assistant", "content": "bar"}]},
        ]
        ds = Dataset.from_list(data)
        pq_file = tmp_path / "single.parquet"
        ds.to_parquet(pq_file)

        result = tcd._load_openai_messages(str(pq_file), split="train")
        assert len(result) == 3
        assert result[0]["messages"][0]["content"] == "hello"
        assert result[2]["messages"][1]["content"] == "bar"

    def test_parquet_tool_calls_only_on_calling_turn(self, tmp_path):
        """Arrow fills `tool_calls` with null on the other turns; they must still normalize."""
        from datasets import Dataset

        tool_call = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
        messages = [
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "", "tool_calls": [tool_call]},
            {"role": "tool", "content": "sunny", "tool_call_id": "call_1"},
            {"role": "assistant", "content": "It is sunny."},
        ]
        Dataset.from_list([{"messages": messages}]).to_parquet(tmp_path / "data.parquet")

        row = tcd._load_openai_messages(str(tmp_path), split="train")[0]
        assert row["messages"][3]["tool_calls"] is None

        normalized = tcd._normalize_messages(row["messages"])
        assert ["tool_calls" in m for m in normalized] == [False, True, False, False]
        assert normalized[1]["tool_calls"] == [tool_call]

    def test_directory_without_parquet_falls_through(self, tmp_path):
        """A directory without .parquet files should not be handled by the Parquet path."""
        (tmp_path / "data.jsonl").write_text('{"messages": [{"role": "user", "content": "hi"}]}\n')

        # Should fall through to JSON/JSONL loading or HF hub path, not the Parquet path
        result = tcd._load_openai_messages(str(tmp_path / "data.jsonl"), split="train")
        assert len(result) == 1


# ---------------------------------------------------------------------------
# ShareGPT `conversations` -> OpenAI `messages` auto-conversion
# ---------------------------------------------------------------------------


def test_conversations_to_messages_maps_sharegpt_roles():
    conversations = [
        {"from": "system", "value": "be nice"},
        {"from": "human", "value": "hi"},
        {"from": "gpt", "value": "hello"},
    ]
    out = tcd._conversations_to_messages(conversations)
    assert out == [
        {"role": "system", "content": "be nice"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]


def test_conversations_to_messages_passes_openai_role_content_through():
    # Some datasets just rename the column but keep OpenAI {role, content} turns.
    conversations = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    out = tcd._conversations_to_messages(conversations)
    assert out == conversations


def test_conversations_to_messages_rejects_unknown_role():
    with pytest.raises(ValueError, match="Unsupported ShareGPT role"):
        tcd._conversations_to_messages([{"from": "function_call", "value": "{}"}])


def test_conversations_to_messages_rejects_bad_shapes():
    with pytest.raises(ValueError, match="must be a list"):
        tcd._conversations_to_messages({"from": "human", "value": "hi"})
    with pytest.raises(ValueError, match="must be a dict"):
        tcd._conversations_to_messages(["not a dict"])


def test_getitem_auto_converts_conversations(monkeypatch):
    # A row carrying `conversations` (and no `messages`) must be converted and
    # routed through format_chat_template as OpenAI messages.
    captured = {}

    def _fake_format(tokenizer, normalized, *args, **kwargs):
        captured["normalized"] = normalized
        return {"input_ids": [1], "labels": [1]}

    monkeypatch.setattr(tcd, "format_chat_template", _fake_format)

    ds = tcd.ChatDataset.__new__(tcd.ChatDataset)
    ds.dataset = [{"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "hello"}]}]
    ds.tokenizer = type("Tok", (), {"eos_token_id": 0})()
    ds.pad_token_id = 0
    ds.seq_length = None
    ds.padding = False
    ds.truncation = False
    ds.mask_reasoning_content = False
    ds.mask_history = False
    ds.unshifted = False
    ds.mask_generation_prompt = False
    ds.chat_template_kwargs = {}

    out = ds[0]
    assert out == {"input_ids": [1], "labels": [1]}
    assert [m["role"] for m in captured["normalized"]] == ["user", "assistant"]
    assert captured["normalized"][0]["content"] == "hi"


def test_getitem_still_rejects_rows_without_messages_or_conversations(monkeypatch):
    monkeypatch.setattr(tcd, "format_chat_template", lambda *a, **k: {})
    ds = tcd.ChatDataset.__new__(tcd.ChatDataset)
    ds.dataset = [{"something_else": []}]
    ds.tokenizer = type("Tok", (), {"eos_token_id": 0})()
    ds.pad_token_id = 0
    with pytest.raises(ValueError, match="`messages`.*or a `conversations`"):
        _ = ds[0]


def test_chat_dataset_config_forwards_mask_generation_prompt(monkeypatch):
    captured = {}

    class _FakeChatDataset:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(tcd, "ChatDataset", _FakeChatDataset)
    tcd.ChatDatasetConfig(path_or_dataset_id="ignored", mask_generation_prompt=True).build(tokenizer=object())
    assert captured["mask_generation_prompt"] is True
    assert tcd.ChatDatasetConfig(path_or_dataset_id="ignored").mask_generation_prompt is False


def test_chat_dataset_config_positional_layout_is_unchanged():
    # The dataclass is not keyword-only, so the new field must come after every pre-existing
    # one: a positional construction written against the old layout keeps its meaning.
    cfg = tcd.ChatDatasetConfig(
        "ignored",  # path_or_dataset_id
        "train",  # split
        None,  # name
        64,  # seq_length
        "do_not_pad",  # padding
        "do_not_truncate",  # truncation
        None,  # start_of_turn_token
        None,  # chat_template
        None,  # shuffle_seed
        False,  # mask_reasoning_content
        True,  # mask_history
        True,  # unshifted
        True,  # skip_invalid_samples
    )
    assert cfg.mask_history is True
    assert cfg.unshifted is True
    assert cfg.skip_invalid_samples is True
    assert cfg.mask_generation_prompt is False
    assert cfg.chat_template_kwargs is None
    assert [f.name for f in dataclasses.fields(tcd.ChatDatasetConfig)][-2:] == [
        "mask_generation_prompt",
        "chat_template_kwargs",
    ]


def _word_level_chat_tokenizer():
    """In-memory word-level tokenizer whose template renders every assistant turn as
    ``<s_assistant> <think> {reasoning} </think> {content} <eot>``."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = ["<pad>", "<unk>", "<eos>", "<s_user>", "<s_assistant>", "<think>", "</think>", "<eot>"]
    words += ["hi", "why", "R1", "R2", "R3", "ANS1", "ANS2"]
    backend = Tokenizer(models.WordLevel(vocab={w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    tok.chat_template = (
        "{% for m in messages %}<s_{{ m.role }}> "
        "{% if m.role == 'assistant' %}<think> {{ m.reasoning_content or '' }} </think> {% endif %}"
        "{{ m.content }} <eot> {% endfor %}"
    )
    return tok


@pytest.mark.parametrize("unshifted", [False, True])
def test_mask_history_keeps_final_turn_prefix_before_masked_reasoning(tmp_path, unshifted):
    # Regression: mask_history used to keep only the last contiguous supervised run of the
    # finished labels, so the hole left by mask_reasoning_content in the final turn was
    # taken for a turn boundary and "<s_assistant> <think>" lost its supervision.
    tok = _word_level_chat_tokenizer()
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ANS1", "reasoning_content": "R1"},
        {"role": "user", "content": "why"},
        {"role": "assistant", "content": "ANS2", "reasoning_content": "R2 R3"},
    ]
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"messages": messages}) + "\n")

    ds = tcd.ChatDataset(str(path), tok, mask_history=True, mask_reasoning_content=True, unshifted=unshifted)
    sample = ds[0]

    if unshifted:
        supervised_ids = [t for t, m in zip(sample["input_ids"], sample["loss_mask"]) if m]
    else:
        supervised_ids = [label for label in sample["labels"] if label != -100]
    assert tok.convert_ids_to_tokens(supervised_ids) == ["<s_assistant>", "<think>", "</think>", "ANS2", "<eot>"]
