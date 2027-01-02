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


DSML_ARGUMENTS = (
    '<｜DSML｜parameter name="city" string="true">New York</｜DSML｜parameter>\n'
    '<｜DSML｜parameter name="zip" string="true">10001</｜DSML｜parameter>\n'
    '<｜DSML｜parameter name="nights" string="false">3</｜DSML｜parameter>\n'
    '<｜DSML｜parameter name="guests" string="false">[{"name": "Ana"}]</｜DSML｜parameter>\n'
)
DEEPSEEK_V32_CALLS = (
    f'<｜DSML｜function_calls>\n<｜DSML｜invoke name="book">\n{DSML_ARGUMENTS}</｜DSML｜invoke>\n'
    '<｜DSML｜invoke name="now">\n\n</｜DSML｜invoke>\n</｜DSML｜function_calls><｜end▁of▁sentence｜>'
)
MINIMAX_M2_CALLS = (
    '<minimax:tool_call>\n<invoke name="book">\n<parameter name="city">New York</parameter>\n'
    '<parameter name="zip">10001</parameter>\n<parameter name="nights">3</parameter>\n'
    '<parameter name="guests">[{"name": "Ana"}]</parameter>\n</invoke>\n<invoke name="now">\n</invoke>\n'
    "</minimax:tool_call>[e~["
)
BOOK_JSON = '{"city": "New York", "zip": "10001", "nights": 3, "guests": [{"name": "Ana"}]}'
DEEPSEEK_V3_CALLS = (
    f"<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>book\n```json\n{BOOK_JSON}\n```<｜tool▁call▁end｜>\n"
    "<｜tool▁call▁begin｜>function<｜tool▁sep｜>now\n```json\n{}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
)
DEEPSEEK_V31_CALLS = (
    f"<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>book<｜tool▁sep｜>{BOOK_JSON}<｜tool▁call▁end｜>"
    "<｜tool▁call▁begin｜>now<｜tool▁sep｜>{}<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
)
KIMI_K2_CALLS = (
    f"<|tool_calls_section_begin|><|tool_call_begin|>functions.book:0<|tool_call_argument_begin|>{BOOK_JSON}<|tool_call_end|>"
    "<|tool_call_begin|>functions.now:1<|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|>"
)


@pytest.mark.parametrize(
    "text",
    [
        DEEPSEEK_V32_CALLS,
        DEEPSEEK_V32_CALLS.replace("function_calls>", "tool_calls>"),
        DEEPSEEK_V32_CALLS.replace("｜DSML｜", "｜DSML｜ ").replace("function_calls>", "calls>"),
        MINIMAX_M2_CALLS,
        DEEPSEEK_V3_CALLS,
        DEEPSEEK_V31_CALLS,
        KIMI_K2_CALLS,
    ],
    ids=["deepseek_v32", "deepseek_v4", "deepseek_v41", "minimax_m2", "deepseek_v3", "deepseek_v31", "kimi_k2"],
)
def test_parse_calls_with_the_name_outside_the_arguments(text):
    tools = [
        {"type": "function", "function": {"name": "book", "parameters": {"properties": {"zip": {"type": "string"}}}}}
    ]
    calls = parse_tool_calls("I will book it.\n" + text, tools=tools)
    assert [(call.name, call.arguments, call.arguments_valid_json) for call in calls] == [
        ("book", {"city": "New York", "zip": "10001", "nights": 3, "guests": [{"name": "Ana"}]}, True),
        ("now", {}, True),
    ]


@pytest.mark.parametrize(
    "text",
    [
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="book">\n<｜DSML｜ parameter name="city" string="true">New Yo',
        '<minimax:tool_call>\n<invoke name="book">\n<parameter name="city">Paris</parameter>\n<parameter name="ni',
        '<minimax:tool_call>\n<invoke name="book">\n<city>Paris</city>\n</invoke>\n</minimax:tool_call>',
        '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>book\n```json\n{"city": "New Yo',
        '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>book<｜tool▁sep｜>{"city": Paris}<｜tool▁call▁end｜>',
        '<|tool_calls_section_begin|><|tool_call_begin|>functions.book:0<|tool_call_argument_begin|>{"city": "New Yo',
    ],
)
def test_parse_calls_with_the_name_outside_malformed_arguments_keep_the_name(text):
    [call] = parse_tool_calls(text)
    assert (call.name, call.arguments, call.arguments_valid_json) == ("book", {}, False)


def test_parse_invoke_reads_a_marked_string_verbatim():
    text = (
        '<｜DSML｜invoke name="write">\n<｜DSML｜parameter name="content" string="true">\n{"a": 1}\n</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>"
    )
    assert parse_tool_calls(text)[0].arguments == {"content": '\n{"a": 1}\n'}


@pytest.mark.parametrize(
    ("value", "expected"), [("null", None), ("3", 3), ("true", True), ('["a"]', ["a"]), ('"a"', "a")]
)
def test_parse_invoke_reads_a_value_marked_as_json_without_the_schema(value, expected):
    schema = {"type": ["string", "null", "integer", "boolean", "array"]}
    tools = [{"type": "function", "function": {"name": "echo", "parameters": {"properties": {"v": schema}}}}]
    text = f'<｜DSML｜invoke name="echo">\n<｜DSML｜parameter name="v" string="false">{value}</｜DSML｜parameter>\n</｜DSML｜invoke>'
    [call] = parse_tool_calls(text, tools=tools)
    assert (call.arguments, call.arguments_valid_json) == ({"v": expected}, True)


def test_parse_invoke_flags_a_value_marked_as_json_that_is_not_json():
    text = '<｜DSML｜invoke name="echo">\n<｜DSML｜parameter name="v" string="false">Paris</｜DSML｜parameter>\n</｜DSML｜invoke>'
    [call] = parse_tool_calls(text)
    assert (call.name, call.arguments, call.arguments_valid_json) == ("echo", {}, False)


INVOKE_QUOTE = '<invoke name="x"></invoke>'
DSML_QUOTE = '<｜DSML｜invoke name="x"><｜DSML｜parameter name="k" string="true">1</｜DSML｜parameter></｜DSML｜invoke>'
KIMI_QUOTE = "<|tool_call_begin|>functions.x:0<|tool_call_argument_begin|>{}<|tool_call_end|>"
DEEPSEEK_QUOTE = "<｜tool▁call▁begin｜>x<｜tool▁sep｜>{}<｜tool▁call▁end｜>"


@pytest.mark.parametrize(
    ("template", "quote"),
    [
        ('<invoke name="write">\n<parameter name="text">QUOTE</parameter>\n</invoke>', INVOKE_QUOTE),
        ('<invoke name="write">\n<parameter name="text">QUOTE</parameter>\n</invoke>', DSML_QUOTE),
        (
            '<｜DSML｜invoke name="write">\n<｜DSML｜parameter name="text" string="true">QUOTE</｜DSML｜parameter>\n</｜DSML｜invoke>',
            '<invoke name="x"><parameter name="k">1</parameter></invoke>',
        ),
        (
            '<|tool_call_begin|>functions.write:0<|tool_call_argument_begin|>{"text": "QUOTE"}<|tool_call_end|>',
            KIMI_QUOTE,
        ),
        ('<｜tool▁call▁begin｜>write<｜tool▁sep｜>{"text": "QUOTE"}<｜tool▁call▁end｜>', DEEPSEEK_QUOTE),
        ('[TOOL_CALLS]write[ARGS]{"text": "QUOTE"}', KIMI_QUOTE),
        ('[TOOL_CALLS][{"name": "write", "arguments": {"text": "QUOTE"}}]', DEEPSEEK_QUOTE),
        ('<|python_tag|>{"name": "write", "parameters": {"text": "QUOTE"}}', KIMI_QUOTE),
        ('{"name": "write", "arguments": {"text": "QUOTE"}}', DEEPSEEK_QUOTE),
    ],
)
def test_parse_calls_ignores_call_syntax_quoted_in_an_argument(template, quote):
    [call] = parse_tool_calls(template.replace("QUOTE", quote))
    assert (call.name, call.arguments, call.arguments_valid_json) == ("write", {"text": quote}, True)


@pytest.mark.parametrize("quote", [KIMI_QUOTE, DEEPSEEK_QUOTE])
def test_parse_named_call_ignores_call_syntax_quoted_in_a_list_argument(quote):
    text = f'<|tool_call_begin|>functions.write:0<|tool_call_argument_begin|>{{"lines": ["{quote}"]}}<|tool_call_end|>'
    [call] = parse_tool_calls(text)
    assert (call.name, call.arguments) == ("write", {"lines": [quote]})


@pytest.mark.parametrize(
    "template",
    [
        '[TOOL_CALLS][{"name": "write", "arguments": {"lines": ["a", "QUOTE"]}}]',
        '[TOOL_CALLS]write[ARGS]{"lines": ["a", "QUOTE"]}</s>',
        '<|python_tag|>{"name": "write", "parameters": {"lines": ["a", "QUOTE"]}}<|eom_id|>',
        '{"name": "write", "arguments": {"lines": ["a", "QUOTE"]}}',
    ],
)
@pytest.mark.parametrize("quote", [KIMI_QUOTE, DEEPSEEK_QUOTE])
def test_parse_json_call_ignores_call_syntax_quoted_in_a_list_argument(template, quote):
    [call] = parse_tool_calls(template.replace("QUOTE", quote))
    assert (call.name, call.arguments) == ("write", {"lines": ["a", quote]})


@pytest.mark.parametrize("prose", ['Search for `"error": "`. ', 'The key is "id": "', '{"status": "'])
@pytest.mark.parametrize(
    "call_text",
    [
        '<|tool_call_begin|>functions.search:0<|tool_call_argument_begin|>{"q": "logs"}<|tool_call_end|>',
        '<｜tool▁call▁begin｜>search<｜tool▁sep｜>{"q": "logs"}<｜tool▁call▁end｜>',
        '<｜tool▁call▁begin｜>function<｜tool▁sep｜>search\n```json\n{"q": "logs"}\n```<｜tool▁call▁end｜>',
    ],
)
def test_parse_named_call_after_an_unfinished_json_field_in_prose(prose, call_text):
    [call] = parse_tool_calls(prose + call_text)
    assert (call.name, call.arguments) == ("search", {"q": "logs"})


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
