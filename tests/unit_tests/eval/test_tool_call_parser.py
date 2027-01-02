# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import time

import pytest

from nemo_automodel.components.eval.tool_call_parser import (
    ParsedToolCall,
    compute_sample_metrics,
    parse_tool_calls,
)

# ---------- parse_tool_calls: wrapper formats ----------


def test_parse_qwen_single_call():
    text = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "get_weather"
    assert calls[0].arguments == {"city": "Tokyo"}
    assert calls[0].arguments_valid_json is True


def test_parse_qwen_string_encoded_arguments():
    text = '<tool_call>{"name": "calc", "arguments": "{\\"a\\": 1, \\"b\\": 2}"}</tool_call>'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].arguments == {"a": 1, "b": 2}
    assert calls[0].arguments_valid_json is True


def test_parse_qwen_multiple_calls():
    text = (
        '<tool_call>{"name": "a", "arguments": {}}</tool_call>\n'
        '<tool_call>{"name": "b", "arguments": {"x": 1}}</tool_call>'
    )
    calls = parse_tool_calls(text)
    assert [c.name for c in calls] == ["a", "b"]


def test_parse_qwen_malformed_json_records_invalid():
    text = "<tool_call>{not json}</tool_call>"
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name is None
    assert calls[0].arguments_valid_json is False


# Qwen3-Coder / Qwen3.5 / Nemotron 3 write one tag per argument; GLM-4.5+ writes key/value pairs.
FUNCTION_TAG_CALL = (
    "<tool_call>\n<function=book>\n<parameter=city>\nNew York\n</parameter>\n<parameter=nights>\n3\n</parameter>\n"
    '<parameter=refundable>\nTrue\n</parameter>\n<parameter=guests>\n[{"name": "Ana"}]\n</parameter>\n'
    "<parameter=zip>\n10001\n</parameter>\n</function>\n</tool_call>"
)
ARG_KEY_CALL = (
    "<tool_call>book\n<arg_key>city</arg_key>\n<arg_value>New York</arg_value>\n<arg_key>nights</arg_key>\n"
    "<arg_value>3</arg_value>\n<arg_key>refundable</arg_key>\n<arg_value>true</arg_value>\n<arg_key>guests</arg_key>\n"
    '<arg_value>[{"name": "Ana"}]</arg_value>\n<arg_key>zip</arg_key>\n<arg_value>10001</arg_value>\n</tool_call>'
)
BOOK_ARGUMENTS = {"city": "New York", "nights": 3, "refundable": True, "guests": [{"name": "Ana"}], "zip": "10001"}
BOOK_TOOL = {
    "name": "book",
    "parameters": {"type": "object", "properties": {"nights": {"type": "integer"}, "zip": {"type": "string"}}},
}


@pytest.mark.parametrize("text", [FUNCTION_TAG_CALL, ARG_KEY_CALL, ARG_KEY_CALL.replace("\n", "")])
@pytest.mark.parametrize("tool", [BOOK_TOOL, {"type": "function", "function": BOOK_TOOL}])
def test_parse_tagged_arguments(text, tool):
    calls = parse_tool_calls(text, tools=[tool])
    assert calls == [ParsedToolCall(name="book", arguments=BOOK_ARGUMENTS, arguments_valid_json=True, raw=text)]
    metrics = compute_sample_metrics(calls, [{"name": "book", "arguments": BOOK_ARGUMENTS}])
    assert set(metrics.values()) == {1.0}


def test_parse_tagged_arguments_without_a_schema_reads_values_as_json():
    (call,) = parse_tool_calls(FUNCTION_TAG_CALL)
    assert call.arguments == {**BOOK_ARGUMENTS, "zip": 10001}


@pytest.mark.parametrize(
    "text",
    [
        "<tool_call>\n<function=now>\n</function>\n</tool_call>\n<tool_call>\n<function=today>\n</function>\n</tool_call>",
        "<tool_call>now\n</tool_call>\n<tool_call>today</tool_call>",
    ],
)
def test_parse_tagged_parallel_calls_without_arguments(text):
    calls = parse_tool_calls(text)
    assert [(c.name, c.arguments, c.arguments_valid_json) for c in calls] == [("now", {}, True), ("today", {}, True)]


def test_parse_function_tag_keeps_inner_newlines():
    text = "<tool_call>\n<function=run>\n<parameter=code>\n\nif x:\n    y()\n\n</parameter>\n</function>\n</tool_call>"
    assert parse_tool_calls(text)[0].arguments == {"code": "\nif x:\n    y()\n"}


def test_parse_function_tag_without_layout_newlines_keeps_the_value():
    # MiMo templates write the value right after the tag, so its last newline is part of the argument.
    text = "<tool_call><function=write><parameter=content>a = 1\nb = 2\n</parameter></function></tool_call>"
    assert parse_tool_calls(text)[0].arguments == {"content": "a = 1\nb = 2\n"}


@pytest.mark.parametrize(
    "text",
    [
        "<tool_call>\n<function=book>\n<parameter=city>\nParis\n</function>\n</tool_call>",
        "<tool_call>\n<function=book>\n<parameter=city>\nParis\n</parameter>\n</tool_call>",
        "<tool_call>book\n<arg_key>city</arg_key>\n<arg_value>Paris\n</tool_call>",
    ],
)
def test_parse_tagged_malformed_arguments_keep_the_name(text):
    (call,) = parse_tool_calls(text)
    assert (call.name, call.arguments, call.arguments_valid_json) == ("book", {}, False)


def test_parse_llama_python_tag():
    text = '<|python_tag|>{"name": "search", "parameters": {"q": "cats"}}<|eom_id|>'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "search"
    assert calls[0].arguments == {"q": "cats"}
    assert calls[0].arguments_valid_json is True


def test_parse_llama_python_tag_no_closing():
    text = '<|python_tag|>{"name": "search", "parameters": {"q": "cats"}}'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "search"


def test_parse_mistral_tool_calls_array():
    text = '[TOOL_CALLS][{"name": "a", "arguments": {"k": 1}},{"name": "b", "arguments": {}}]'
    calls = parse_tool_calls(text)
    assert [c.name for c in calls] == ["a", "b"]
    assert calls[0].arguments == {"k": 1}


def test_parse_mistral_v11_named_call():
    # Ministral 3 / Devstral 2 chat templates render ``[TOOL_CALLS]NAME[ARGS]{...}``.
    text = '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "units": {"temp": "C"}}</s>'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "get_weather"
    assert calls[0].arguments == {"city": "Paris", "units": {"temp": "C"}}
    assert calls[0].arguments_valid_json
    assert calls[0].raw == '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "units": {"temp": "C"}}'


def test_parse_mistral_v11_parallel_calls_and_call_id():
    text = '[TOOL_CALLS]a[ARGS]{"k": 1}[TOOL_CALLS]b[CALL_ID]abc123XYZ[ARGS]{}'
    calls = parse_tool_calls(text)
    assert [c.name for c in calls] == ["a", "b"]
    assert calls[0].arguments == {"k": 1}
    assert calls[1].arguments == {}
    metrics = compute_sample_metrics(calls, [{"name": "a", "arguments": {"k": 1}}, {"name": "b", "arguments": {}}])
    assert metrics["name_correct"] == 1.0
    assert metrics["args_exact_match"] == 1.0


def test_parse_mistral_v11_truncated_args_keeps_name():
    calls = parse_tool_calls('[TOOL_CALLS]search[ARGS]{"q": "ca')
    assert len(calls) == 1
    assert calls[0].name == "search"
    assert calls[0].arguments == {}
    assert not calls[0].arguments_valid_json


def test_parse_harmony_gpt_oss():
    text = '<|channel|>commentary to=functions.lookup <|message|>{"city": "Paris"}'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "lookup"
    assert calls[0].arguments == {"city": "Paris"}


def test_parse_harmony_constrain_token():
    # Harmony spec example: a ``<|constrain|>json`` token between the recipient and ``<|message|>``.
    text = (
        "<|channel|>analysis<|message|>Need to use function get_weather.<|end|>"
        "<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json"
        '<|message|>{"location":"San Francisco"}<|call|>'
    )
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "get_weather"
    assert calls[0].arguments == {"location": "San Francisco"}


def test_parse_harmony_recipient_in_role_header():
    # Harmony also allows the recipient in the role section of the header.
    text = (
        "<|start|>assistant to=functions.lookup_weather<|channel|>commentary <|constrain|>json"
        '<|message|>{"location": "San Francisco"}<|call|>'
    )
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "lookup_weather"
    assert calls[0].arguments == {"location": "San Francisco"}


def test_parse_harmony_recipient_in_role_header_after_generation_prompt():
    # The GPT-OSS chat template's generation prompt ends with ``<|start|>assistant``,
    # so the decoded completion starts at the recipient.
    text = ' to=functions.get_weather<|channel|>commentary json<|message|>{"location": "San Francisco"}<|call|>'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "get_weather"
    assert calls[0].arguments == {"location": "San Francisco"}


def test_parse_harmony_multiple_calls():
    text = (
        "<|start|>assistant<|channel|>commentary to=functions.get_weather<|constrain|>json"
        '<|message|>{"city": "Paris"}<|call|>'
        "<|start|>assistant to=functions.get_time<|channel|>commentary <|constrain|>json"
        '<|message|>{"tz": "CET"}<|call|>'
    )
    calls = parse_tool_calls(text)
    assert [c.name for c in calls] == ["get_weather", "get_time"]
    assert [c.arguments for c in calls] == [{"city": "Paris"}, {"tz": "CET"}]


def test_parse_harmony_final_channel_is_not_a_call():
    # Function calls go to the commentary channel; a final-channel message is an answer.
    for text in (
        '<|start|>assistant<|channel|>final to=functions.f<|message|>{"k": 1}<|return|>',
        '<|start|>assistant to=functions.f<|channel|>final<|message|>{"k": 1}<|return|>',
    ):
        assert parse_tool_calls(text) == []


def test_parse_harmony_non_functions_recipient_is_not_a_call():
    # A built-in tool call, and a tool response addressed back to the assistant.
    for text in (
        '<|start|>assistant<|channel|>commentary to=browser.search <|constrain|>json<|message|>{"q": "x"}<|call|>',
        '<|start|>functions.get_weather to=assistant<|channel|>commentary<|message|>{"sunny": true}<|end|>',
    ):
        assert parse_tool_calls(text) == []


def test_parse_harmony_call_does_not_cross_a_message_boundary():
    # The recipient's message ends at <|end|>; the next message's body is not its arguments.
    text = (
        "<|start|>assistant<|channel|>commentary to=functions.get_weather<|end|>"
        '<|start|>assistant<|channel|>final<|message|>{"city": "Paris"}<|return|>'
    )
    assert [c.name for c in parse_tool_calls(text)] == []


def test_parse_harmony_long_unterminated_header_stays_linear():
    # Without the guard after the name, the regex backtracks quadratically (about 7s at this size).
    text = "<|channel|>commentary to=functions." + "a" * 20000
    start = time.perf_counter()
    parse_tool_calls(text)
    assert time.perf_counter() - start < 1.0


def test_parse_generic_json_fallback():
    text = 'I think I should call {"name": "tool", "arguments": {"k": 1}} now.'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "tool"
    assert calls[0].arguments == {"k": 1}


def test_parse_braces_in_strings_are_ignored():
    text = 'noise {"name": "t", "arguments": {"q": "a { brace }"}} more'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].arguments == {"q": "a { brace }"}


def test_parse_no_call_returns_empty():
    assert parse_tool_calls("just a plain answer, no tools.") == []


def test_parse_empty_string():
    assert parse_tool_calls("") == []


def test_parse_qwen_wins_over_generic_fallback():
    text = '<tool_call>{"name": "wrapped", "arguments": {}}</tool_call>\n{"name": "stray", "arguments": {}}'
    calls = parse_tool_calls(text)
    assert [c.name for c in calls] == ["wrapped"]


# ---------- compute_sample_metrics ----------


def _call(name, args, valid=True):
    return ParsedToolCall(name=name, arguments=args, arguments_valid_json=valid, raw="")


def test_metrics_perfect_match():
    pred = [_call("f", {"a": 1, "b": 2})]
    gt = [{"name": "f", "arguments": {"a": 1, "b": 2}}]
    m = compute_sample_metrics(pred, gt)
    assert m["has_call"] == 1.0
    assert m["name_correct"] == 1.0
    assert m["args_json_valid"] == 1.0
    assert m["args_field_recall"] == 1.0
    assert m["args_field_precision"] == 1.0
    assert m["args_exact_match"] == 1.0


def test_metrics_wrong_name():
    pred = [_call("g", {"a": 1})]
    gt = [{"name": "f", "arguments": {"a": 1}}]
    m = compute_sample_metrics(pred, gt)
    assert m["name_correct"] == 0.0
    # args_exact_match is independent of name — args still match.
    assert m["args_exact_match"] == 1.0
    assert m["args_field_recall"] == 1.0


def test_metrics_partial_args_recall_precision():
    pred = [_call("f", {"a": 1, "x": 9})]
    gt = [{"name": "f", "arguments": {"a": 1, "b": 2}}]
    m = compute_sample_metrics(pred, gt)
    assert m["args_field_recall"] == pytest.approx(0.5)
    assert m["args_field_precision"] == pytest.approx(0.5)
    assert m["args_exact_match"] == 0.0


def test_metrics_invalid_json_args():
    pred = [_call(None, {}, valid=False)]
    gt = [{"name": "f", "arguments": {"a": 1}}]
    m = compute_sample_metrics(pred, gt)
    assert m["has_call"] == 1.0
    assert m["args_json_valid"] == 0.0
    assert m["args_field_recall"] == 0.0


def test_metrics_no_pred_call():
    pred = []
    gt = [{"name": "f", "arguments": {"a": 1}}]
    m = compute_sample_metrics(pred, gt)
    assert m["has_call"] == 0.0
    assert m["name_correct"] == 0.0
    assert m["args_field_recall"] == 0.0


def test_metrics_empty_gt_args():
    pred = [_call("f", {})]
    gt = [{"name": "f", "arguments": {}}]
    m = compute_sample_metrics(pred, gt)
    assert m["args_exact_match"] == 1.0
    assert m["args_field_recall"] == 1.0
    assert m["args_field_precision"] == 1.0


def test_metrics_gt_args_as_json_string():
    pred = [_call("f", {"a": 1})]
    gt = [{"name": "f", "arguments": '{"a": 1}'}]
    m = compute_sample_metrics(pred, gt)
    assert m["args_exact_match"] == 1.0


def test_metrics_no_gt():
    assert compute_sample_metrics([_call("f", {})], []) == {
        "has_call": 0.0,
        "name_correct": 0.0,
        "args_json_valid": 0.0,
        "args_field_recall": 0.0,
        "args_field_precision": 0.0,
        "args_exact_match": 0.0,
    }


# ---------- nested JSON arguments survive balanced extraction ----------


def test_parse_qwen_nested_object_args():
    text = '<tool_call>{"name": "search", "arguments": {"query": {"text": "x", "lang": "en"}}}</tool_call>'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "search"
    assert calls[0].arguments == {"query": {"text": "x", "lang": "en"}}
    assert calls[0].arguments_valid_json is True


def test_parse_harmony_nested_object_args():
    text = '<|channel|>commentary to=functions.search <|message|>{"query": {"text": "x", "lang": "en"}, "k": 5}'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "search"
    assert calls[0].arguments == {"query": {"text": "x", "lang": "en"}, "k": 5}


def test_parse_llama_nested_object_args():
    text = '<|python_tag|>{"name": "search", "parameters": {"filter": {"a": 1, "b": [2, 3]}}}<|eom_id|>'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].arguments == {"filter": {"a": 1, "b": [2, 3]}}


def test_parse_mistral_array_valued_arguments():
    text = '[TOOL_CALLS][{"name": "f", "arguments": {"items": [1, 2, 3], "meta": {"k": "v"}}}]'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].arguments == {"items": [1, 2, 3], "meta": {"k": "v"}}


def test_parse_harmony_brace_in_string_does_not_truncate():
    text = '<|channel|>commentary to=functions.echo <|message|>{"text": "value with } closing brace inside"}'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].arguments == {"text": "value with } closing brace inside"}


# ---------- parallel tool calls: multi-GT alignment ----------


def test_metrics_parallel_pred_matches_all_gt():
    pred = [_call("a", {"x": 1}), _call("b", {"y": 2})]
    gt = [
        {"name": "a", "arguments": {"x": 1}},
        {"name": "b", "arguments": {"y": 2}},
    ]
    m = compute_sample_metrics(pred, gt)
    assert m["has_call"] == 1.0
    assert m["name_correct"] == 1.0
    assert m["args_exact_match"] == 1.0


def test_metrics_missing_second_parallel_call_penalized():
    # Model emits only the first of two expected parallel calls.
    # Position 0 scores 1.0, position 1 is missing -> 0.0; mean is 0.5.
    pred = [_call("a", {"x": 1})]
    gt = [
        {"name": "a", "arguments": {"x": 1}},
        {"name": "b", "arguments": {"y": 2}},
    ]
    m = compute_sample_metrics(pred, gt)
    assert m["has_call"] == pytest.approx(0.5)
    assert m["name_correct"] == pytest.approx(0.5)
    assert m["args_exact_match"] == pytest.approx(0.5)


def test_metrics_extra_pred_calls_are_ignored():
    pred = [_call("a", {"x": 1}), _call("b", {"y": 2}), _call("c", {})]
    gt = [{"name": "a", "arguments": {"x": 1}}]
    m = compute_sample_metrics(pred, gt)
    # Only first position is scored; extras don't drag the mean down.
    assert m["name_correct"] == 1.0
    assert m["args_exact_match"] == 1.0


def test_metrics_first_wrong_second_right():
    pred = [_call("wrong", {}), _call("b", {"y": 2})]
    gt = [
        {"name": "a", "arguments": {"x": 1}},
        {"name": "b", "arguments": {"y": 2}},
    ]
    m = compute_sample_metrics(pred, gt)
    assert m["name_correct"] == pytest.approx(0.5)
    assert m["args_exact_match"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "10001"),
        ({"oneOf": [{"type": "null"}, {"enum": ["10001", "94105"]}]}, "10001"),
        ({"enum": ["10001", "94105", None]}, "10001"),
        ({"const": "10001"}, "10001"),
        ({"anyOf": [{"type": "string"}, {"type": "integer"}]}, 10001),
        ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, 10001),
        ({"enum": [10001, 94105]}, 10001),
        ({"description": "no type given"}, 10001),
        ({"anyOf": [{"type": ["string", "integer"], "enum": [10001, "Z1"]}, {"type": "null"}]}, 10001),
        ({"anyOf": [{"type": ["string", "null"]}]}, "10001"),
    ],
)
def test_tagged_value_follows_schemas_without_a_top_level_type(schema, expected):
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"properties": {"zip": schema}}}}]
    text = "<tool_call><function=f><parameter=zip>\n10001\n</parameter></function></tool_call>"
    assert parse_tool_calls(text, tools=tools)[0].arguments == {"zip": expected}


@pytest.mark.parametrize("text", ["None", "null"])
@pytest.mark.parametrize(
    ("schema", "nullable"),
    [
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, True),
        ({"oneOf": [{"type": "null"}, {"enum": ["10001", "94105"]}]}, True),
        ({"enum": ["10001", "94105", None]}, True),
        ({"anyOf": [{"type": ["string", "null"]}]}, True),
        ({"anyOf": [{"type": "string"}, {"enum": ["10001"]}]}, False),
        ({"enum": ["None", "null"]}, False),
        ({"type": "string"}, False),
    ],
)
def test_tagged_null_is_a_string_only_when_the_schema_has_no_null(schema, nullable, text):
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"properties": {"zip": schema}}}}]
    call = f"<tool_call><function=f><parameter=zip>\n{text}\n</parameter></function></tool_call>"
    assert parse_tool_calls(call, tools=tools)[0].arguments == {"zip": None if nullable else text}
