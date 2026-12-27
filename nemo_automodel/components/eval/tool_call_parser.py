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
"""Generic tool-call parser for evaluating agent SFT outputs.

Different chat templates wrap tool calls in different syntax:

* Qwen / Hermes / Gemma 3 / GLM-4:
  ``<tool_call>{"name": ..., "arguments": ...}</tool_call>``
* Qwen3-Coder / Qwen3.5 / Nemotron 3:
  ``<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>``
* GLM-4.5+: ``<tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value></tool_call>``
* Llama 3.1+: ``<|python_tag|>{"name": ..., "parameters": ...}<|eom_id|>``
* Mistral: ``[TOOL_CALLS][{...}, {...}]``, or one ``[TOOL_CALLS]NAME[ARGS]{...}``
  per call on v11+ tokenizers (Ministral 3, Devstral 2)
* Gemma 4: ``<|tool_call>call:NAME{KEY:<|"|>VALUE<|"|>}<tool_call|>``
* FunctionGemma: ``<start_function_call>call:NAME{KEY:<escape>VALUE<escape>}<end_function_call>``
* Harmony / GPT-OSS: ``<|channel|>commentary to=functions.NAME<|message|>{...}``,
  or ``to=functions.NAME<|channel|>commentary<|message|>{...}`` with the recipient
  in the role section, optionally with ``<|constrain|>json`` before ``<|message|>``

This parser tries each known wrapper, then falls back to a generic JSON
object scan. It is intentionally permissive: malformed JSON, missing
wrappers, or unknown formats degrade gracefully and never raise.

The companion :func:`compute_sample_metrics` compares parser output
against ground-truth tool calls and produces 0/1 (or fractional)
indicators that average cleanly across a dataset.
"""

import json
import logging
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeAlias

logger = logging.getLogger(__name__)


# Values returned by the standard JSON decoder.
JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


@dataclass
class ParsedToolCall:
    """One tool call extracted from generated text.

    Attributes:
        name: function name if extracted, otherwise ``None``.
        arguments: parsed arguments dict; empty when JSON is invalid.
        arguments_valid_json: ``True`` if ``arguments`` parsed cleanly.
        raw: the source substring this was parsed from.
    """

    name: str | None
    arguments: dict[str, JsonValue]
    arguments_valid_json: bool
    raw: str


# Harmony / GPT-OSS prefix anchor; the JSON body is then extracted with a
# balanced-brace scanner so nested ``{...}`` arguments survive. The recipient
# may sit in the channel section (``<|channel|>commentary to=functions.NAME``)
# or in the role section (``to=functions.NAME<|channel|>commentary``), and a
# ``<|constrain|>json`` token may precede ``<|message|>``. ``(?![\w\-])`` keeps
# the name from backtracking into the header, which would be quadratic.
_HARMONY_ANCHOR_RE = re.compile(
    r"(?P<chan><\|channel\|>\s*commentary\s+)?to=functions\.(?P<name>[\w\-]+)(?![\w\-])"
    r"(?(chan)|\s*<\|channel\|>\s*commentary\b)"
    r"(?:[^<]|<\|constrain\|>)*<\|message\|>\s*",
)
# Qwen / Hermes / Gemma 3 / GLM-4. The closing ``</tool_call>``
# is a strong anchor so non-greedy capture is safe here.
_QWEN_RE = re.compile(r"<tool_call>\s*(.+?)\s*</tool_call>", re.DOTALL)
# Tagged bodies of a ``<tool_call>``: the call, one argument, and what must follow the last argument.
# Templates put one newline on each side of a ``<parameter>`` value; any other newline belongs to the value.
_TAGGED_CALL_FORMATS = (
    (
        re.compile(r"<function=(?P<name>[^>\s]+)>\s*(?P<body>.*)", re.DOTALL),
        re.compile(r"<parameter=(?P<key>[^>]+)>\n?(?P<value>.*?)\n?</parameter>\s*", re.DOTALL),
        "</function>",
    ),
    (
        re.compile(r"(?P<name>[\w\-.]+)\s*(?P<body>(?:<arg_key>.*)?)", re.DOTALL),
        re.compile(r"<arg_key>(?P<key>.*?)</arg_key>\s*<arg_value>(?P<value>.*?)</arg_value>\s*", re.DOTALL),
        "",
    ),
)
# Python spellings that templates write for non-string values with ``value | string``.
_PYTHON_LITERALS: dict[str, bool | None] = {"True": True, "False": False, "None": None}
# Llama 3.1+: ``<|python_tag|>{...}<|eom_id|>`` (closing tag optional at EOS).
# The body is a balanced object: locate the start ``{`` and scan for its match
# so nested ``{...}`` arguments aren't truncated.
_LLAMA_ANCHOR_RE = re.compile(r"<\|python_tag\|>\s*")
# Mistral: ``[TOOL_CALLS][{...}, {...}]``. Balanced-bracket scanner finds the
# end of the array regardless of nesting.
_MISTRAL_ANCHOR_RE = re.compile(r"\[TOOL_CALLS\]\s*")
# Mistral v11+ tokenizers (Ministral 3, Devstral 2) drop the JSON array and
# emit ``[TOOL_CALLS]NAME[ARGS]{...}`` for each call, with an optional
# ``[CALL_ID]ID`` between the name and ``[ARGS]``.
_MISTRAL_NAMED_CALL_RE = re.compile(r"(?P<name>[\w\-.]+)(?:\[CALL_ID\][^\[]*)?\[ARGS\]\s*")
# Gemma 4 and FunctionGemma: the opening marker, the marker on both sides of a string, and the closing marker.
_GEMMA_FORMATS = (
    ("<|tool_call>", '<|"|>', "<tool_call|>"),
    ("<start_function_call>", "<escape>", "<end_function_call>"),
)
_GEMMA_CALL_RE = re.compile(r"call:(?P<name>[\w\-.]+)(?P<arguments>\{.*)", re.DOTALL)
# What keeps the text outside Gemma strings from being JSON: bare keys, and ``None`` for null in FunctionGemma.
_GEMMA_NON_JSON_RE = re.compile(r"(?<=[{,])(?P<key>[^{},:]+):|None")


def _extract_balanced(text: str, start: int, opener: str, closer: str) -> str | None:
    """Return the substring from ``text[start]`` (which must be ``opener``)
    through its matching ``closer``, skipping over chars inside JSON strings.

    Returns ``None`` if ``text[start]`` is not ``opener`` or the span is
    unbalanced.
    """
    if start >= len(text) or text[start] != opener:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == opener:
            depth += 1
        elif c == closer:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _coerce_args(args_value: JsonValue) -> tuple[dict[str, JsonValue], bool]:
    """Normalize an ``arguments`` field to a dict.

    Accepts a dict (passthrough) or a JSON-encoded string. Returns the
    parsed dict alongside a flag indicating whether the source was a
    well-formed JSON object.
    """
    if isinstance(args_value, dict):
        return args_value, True
    if isinstance(args_value, str):
        try:
            parsed: JsonValue = json.loads(args_value)
        except json.JSONDecodeError:
            return {}, False
        if isinstance(parsed, dict):
            return parsed, True
        return {}, False
    return {}, False


def _from_call_object(obj: dict[str, JsonValue], raw: str) -> ParsedToolCall | None:
    """Build a :class:`ParsedToolCall` from a ``{"name": ..., "arguments": ...}`` dict.

    Llama 3.1 emits ``parameters`` instead of ``arguments``; both are accepted.
    Returns ``None`` when ``name`` is missing or non-string.
    """
    name = obj.get("name")
    if not isinstance(name, str) or not name:
        return None
    args_raw = obj.get("arguments", obj.get("parameters", {}))
    args, valid = _coerce_args(args_raw)
    return ParsedToolCall(name=name, arguments=args, arguments_valid_json=valid, raw=raw)


def _iter_balanced_json_objects(text: str) -> Iterator[str]:
    """Yield substrings that look like balanced top-level JSON objects.

    Skips characters inside JSON string literals (so braces inside strings
    don't unbalance the count). Designed for fallback extraction when no
    known wrapper matches.
    """
    depth = 0
    start = -1
    in_str = False
    escape = False
    for i, c in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            if depth == 0:
                start = i
            depth += 1
        elif c == "}":
            if depth == 0:
                continue
            depth -= 1
            if depth == 0 and start >= 0:
                yield text[start : i + 1]
                start = -1


def _parameter_schemas(tools: Sequence[Mapping[str, JsonValue]] | None, name: str) -> dict[str, JsonValue]:
    """Return the JSON schema of each parameter of tool ``name``, or ``{}`` when it is not declared."""
    for tool in tools or ():
        function = tool.get("function", tool)
        if isinstance(function, Mapping) and function.get("name") == name:
            parameters = function.get("parameters")
            properties = parameters.get("properties") if isinstance(parameters, dict) else None
            return properties if isinstance(properties, dict) else {}
    return {}


def _tagged_value(text: str, schema: JsonValue) -> JsonValue:
    """Read an argument written as plain text: verbatim for a string parameter, otherwise as JSON if it parses."""
    declared = schema.get("type") if isinstance(schema, dict) else None
    if declared == "string" or (isinstance(declared, list) and "string" in declared):
        return text
    if text in _PYTHON_LITERALS:
        return _PYTHON_LITERALS[text]
    try:
        value: JsonValue = json.loads(text)
    except ValueError:
        return text
    return value


def _parse_tagged_call(inner: str, raw: str, tools: Sequence[Mapping[str, JsonValue]] | None) -> ParsedToolCall | None:
    """Parse a ``<tool_call>`` body that tags each argument instead of holding a JSON object.

    Returns ``None`` when ``inner`` is in neither tagged format. A call whose arguments are cut short or
    malformed keeps its name, with ``arguments_valid_json=False``.
    """
    for call_re, argument_re, closer in _TAGGED_CALL_FORMATS:
        call = call_re.fullmatch(inner)
        if call is None:
            continue
        name, body = call["name"], call["body"]
        schemas = _parameter_schemas(tools, name)
        arguments: dict[str, JsonValue] = {}
        end = 0
        while argument := argument_re.match(body, end):
            arguments[argument["key"]] = _tagged_value(argument["value"], schemas.get(argument["key"]))
            end = argument.end()
        if body[end:] != closer:
            return ParsedToolCall(name=name, arguments={}, arguments_valid_json=False, raw=raw)
        return ParsedToolCall(name=name, arguments=arguments, arguments_valid_json=True, raw=raw)
    return None


def _parse_qwen_style(text: str, tools: Sequence[Mapping[str, JsonValue]] | None = None) -> list[ParsedToolCall]:
    calls: list[ParsedToolCall] = []
    for m in _QWEN_RE.finditer(text):
        inner = m.group(1)
        try:
            obj: JsonValue = json.loads(inner)
        except json.JSONDecodeError:
            tagged = _parse_tagged_call(inner, m.group(0), tools)
            calls.append(tagged or ParsedToolCall(name=None, arguments={}, arguments_valid_json=False, raw=m.group(0)))
            continue
        if isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    parsed = _from_call_object(item, m.group(0))
                    if parsed is not None:
                        calls.append(parsed)
        elif isinstance(obj, dict):
            parsed = _from_call_object(obj, m.group(0))
            if parsed is not None:
                calls.append(parsed)
    return calls


def _parse_llama_style(text: str) -> list[ParsedToolCall]:
    calls: list[ParsedToolCall] = []
    for m in _LLAMA_ANCHOR_RE.finditer(text):
        body = _extract_balanced(text, m.end(), "{", "}")
        if body is None:
            continue
        raw_span = text[m.start() : m.end() + len(body)]
        try:
            obj: JsonValue = json.loads(body)
        except json.JSONDecodeError:
            calls.append(ParsedToolCall(name=None, arguments={}, arguments_valid_json=False, raw=raw_span))
            continue
        if isinstance(obj, dict):
            parsed = _from_call_object(obj, raw_span)
            if parsed is not None:
                calls.append(parsed)
    return calls


def _parse_mistral_style(text: str) -> list[ParsedToolCall]:
    calls: list[ParsedToolCall] = []
    for m in _MISTRAL_ANCHOR_RE.finditer(text):
        named = _MISTRAL_NAMED_CALL_RE.match(text, m.end())
        if named is not None:
            body = _extract_balanced(text, named.end(), "{", "}")
            if body is None:
                # The name was emitted but the arguments are not a complete object
                # (e.g. generation hit max_new_tokens); keep the call so the name is scored.
                raw_span = text[m.start() : named.end()]
                calls.append(
                    ParsedToolCall(name=named.group("name"), arguments={}, arguments_valid_json=False, raw=raw_span)
                )
                continue
            args, valid = _coerce_args(body)
            raw_span = text[m.start() : named.end() + len(body)]
            calls.append(
                ParsedToolCall(name=named.group("name"), arguments=args, arguments_valid_json=valid, raw=raw_span)
            )
            continue
        body = _extract_balanced(text, m.end(), "[", "]")
        if body is None:
            continue
        try:
            arr: JsonValue = json.loads(body)
        except json.JSONDecodeError:
            continue
        raw_span = text[m.start() : m.end() + len(body)]
        if isinstance(arr, list):
            for item in arr:
                if isinstance(item, dict):
                    parsed = _from_call_object(item, raw_span)
                    if parsed is not None:
                        calls.append(parsed)
    return calls


def _gemma_arguments_to_json(arguments: str, quote: str) -> str:
    """Rewrite the ``{KEY:VALUE,...}`` of a Gemma call, whose strings are enclosed in ``quote``, as JSON."""
    inner = arguments[1:-1].strip()
    if inner.startswith("{"):
        # FunctionGemma's template puts arguments given as a JSON string between its own braces.
        return inner
    parts = arguments.split(quote)
    parts[::2] = [
        _GEMMA_NON_JSON_RE.sub(lambda m: f"{json.dumps(m['key'].strip())}:" if m["key"] else "null", part)
        for part in parts[::2]
    ]
    parts[1::2] = [json.dumps(part) for part in parts[1::2]]
    return "".join(parts)


def _parse_gemma_style(text: str) -> list[ParsedToolCall]:
    calls: list[ParsedToolCall] = []
    for opener, quote, closer in _GEMMA_FORMATS:
        for chunk in text.split(opener)[1:]:
            body, closed, _ = chunk.partition(closer)
            call = _GEMMA_CALL_RE.match(body)
            if call is None:
                continue
            # Without the closing marker the call was cut short; keep it so the name is scored.
            args, valid = _coerce_args(_gemma_arguments_to_json(call["arguments"], quote)) if closed else ({}, False)
            calls.append(
                ParsedToolCall(
                    name=call["name"], arguments=args, arguments_valid_json=valid, raw=opener + body + closed
                )
            )
    return calls


def _parse_harmony_style(text: str) -> list[ParsedToolCall]:
    calls: list[ParsedToolCall] = []
    for m in _HARMONY_ANCHOR_RE.finditer(text):
        body = _extract_balanced(text, m.end(), "{", "}")
        if body is None:
            continue
        args, valid = _coerce_args(body)
        raw_span = text[m.start() : m.end() + len(body)]
        calls.append(
            ParsedToolCall(
                name=m.group("name"),
                arguments=args,
                arguments_valid_json=valid,
                raw=raw_span,
            )
        )
    return calls


def _parse_generic_json(text: str) -> list[ParsedToolCall]:
    """Last-resort fallback: scan for any JSON object with a ``name`` field."""
    calls: list[ParsedToolCall] = []
    for raw_json in _iter_balanced_json_objects(text):
        try:
            obj: JsonValue = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "name" in obj:
            parsed = _from_call_object(obj, raw_json)
            if parsed is not None:
                calls.append(parsed)
    return calls


def parse_tool_calls(text: str, tools: Sequence[Mapping[str, JsonValue]] | None = None) -> list[ParsedToolCall]:
    """Extract every tool call from a generated model response.

    Wrappers are tried in order of specificity; the first wrapper that
    yields any match wins. If no wrapper matches, a generic JSON-object
    scan is used. Returns an empty list when no plausible tool call is
    present.

    Args:
        text: raw decoded text from ``model.generate()``.
        tools: tool definitions the model was given. Tagged formats write argument values as plain text, so
            the schemas tell the string ``"10001"`` from the number. JSON formats do not need them.

    Returns:
        Parsed tool calls in document order. Possibly empty.
    """
    if not text:
        return []

    return (
        _parse_harmony_style(text)
        or _parse_qwen_style(text, tools)
        or _parse_llama_style(text)
        or _parse_mistral_style(text)
        or _parse_gemma_style(text)
        or _parse_generic_json(text)
    )


def _coerce_gt_args(args_value: JsonValue) -> dict[str, JsonValue]:
    """Normalize a ground-truth ``arguments`` field to a dict."""
    if isinstance(args_value, dict):
        return args_value
    if isinstance(args_value, str):
        try:
            parsed: JsonValue = json.loads(args_value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _score_one_pair(pred: ParsedToolCall | None, gt: Mapping[str, JsonValue]) -> dict[str, float]:
    """Score a single (pred, gt) tool-call pair. ``pred`` may be ``None``."""
    metrics = {
        "has_call": 0.0,
        "name_correct": 0.0,
        "args_json_valid": 0.0,
        "args_field_recall": 0.0,
        "args_field_precision": 0.0,
        "args_exact_match": 0.0,
    }
    if pred is None:
        return metrics

    gt_name = gt.get("name")
    gt_args = _coerce_gt_args(gt.get("arguments", {}))

    metrics["has_call"] = 1.0
    metrics["name_correct"] = 1.0 if pred.name == gt_name else 0.0
    metrics["args_json_valid"] = 1.0 if pred.arguments_valid_json else 0.0

    pred_keys = set(pred.arguments.keys()) if pred.arguments_valid_json else set()
    gt_keys = set(gt_args.keys())

    if gt_keys:
        metrics["args_field_recall"] = len(pred_keys & gt_keys) / len(gt_keys)
    else:
        metrics["args_field_recall"] = 1.0 if not pred_keys else 0.0

    if pred_keys:
        metrics["args_field_precision"] = len(pred_keys & gt_keys) / len(pred_keys)
    else:
        metrics["args_field_precision"] = 1.0 if not gt_keys else 0.0

    if pred.arguments_valid_json and pred.arguments == gt_args:
        metrics["args_exact_match"] = 1.0
    return metrics


def compute_sample_metrics(
    pred_calls: Sequence[ParsedToolCall],
    gt_calls: Sequence[Mapping[str, JsonValue]],
) -> dict[str, float]:
    """Compute per-sample tool-call metrics across all GT positions.

    Predicted calls are aligned **positionally** against the ground-truth
    list: ``pred_calls[i]`` is scored against ``gt_calls[i]``. Missing
    predictions (``i >= len(pred_calls)``) contribute zeros across every
    metric for that position, so a model that emits only one of two
    parallel tool calls is correctly penalized on the missing call.

    Extra predictions beyond ``len(gt_calls)`` are ignored. All values
    are in ``[0.0, 1.0]`` so callers can ``mean()`` across a dataset.

    Returned keys:

    * ``has_call``: prediction exists at this position.
    * ``name_correct``: predicted call name equals GT name.
    * ``args_json_valid``: prediction had valid JSON arguments.
    * ``args_field_recall``: fraction of GT argument keys present in pred.
    * ``args_field_precision``: fraction of pred argument keys present in GT.
    * ``args_exact_match``: pred arguments dict equals GT arguments dict.

    Args:
        pred_calls: output of :func:`parse_tool_calls`.
        gt_calls: ground-truth list of ``{"name": str, "arguments": dict|str}``.
    """
    metric_keys = (
        "has_call",
        "name_correct",
        "args_json_valid",
        "args_field_recall",
        "args_field_precision",
        "args_exact_match",
    )
    if not gt_calls:
        return {k: 0.0 for k in metric_keys}

    sums = {k: 0.0 for k in metric_keys}
    for i, gt in enumerate(gt_calls):
        pred = pred_calls[i] if i < len(pred_calls) else None
        per = _score_one_pair(pred, gt)
        for k in metric_keys:
            sums[k] += per[k]

    n = len(gt_calls)
    return {k: sums[k] / n for k in metric_keys}
