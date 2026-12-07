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

import json
from pathlib import Path

import pytest

from nemo_automodel.components.datasets.llm import formatting_utils


class _CountingTokenizer:
    """Minimal tokenizer stub: each message renders to a fixed token count.

    Records how many times ``apply_chat_template`` is called so a test can
    assert the mask builder skips the full-conversation re-tokenization.
    """

    def __init__(self, tokens_per_message=2):
        self.calls = 0
        self.tokens_per_message = tokens_per_message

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
        self.calls += 1
        n = len(messages) * self.tokens_per_message
        return {"input_ids": list(range(n)), "attention_mask": [1] * n}


def _conversation():
    return [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": "d"},
    ]


def test_multiturn_mask_unpadded_full_ids_matches_recompute():
    # Passing unpadded_full_ids must produce a byte-identical mask to the recompute path.
    formatted = _conversation()
    input_ids = list(range(2 * len(formatted)))

    baseline = formatting_utils._build_multiturn_assistant_mask(_CountingTokenizer(), formatted, input_ids)
    optimized = formatting_utils._build_multiturn_assistant_mask(
        _CountingTokenizer(), formatted, input_ids, unpadded_full_ids=list(input_ids)
    )
    assert optimized == baseline
    # assistant turns at idx 1 (tokens [2, 4)) and idx 3 (tokens [6, 8))
    assert baseline == [0, 0, 1, 1, 0, 0, 1, 1]


def test_multiturn_mask_unpadded_full_ids_skips_full_retokenize():
    # When the dialogue ends on an assistant turn, the closing boundary is the
    # full conversation and must be served from unpadded_full_ids, not a fresh call.
    formatted = _conversation()
    input_ids = list(range(2 * len(formatted)))

    baseline_tok = _CountingTokenizer()
    formatting_utils._build_multiturn_assistant_mask(baseline_tok, formatted, input_ids)

    optimized_tok = _CountingTokenizer()
    formatting_utils._build_multiturn_assistant_mask(
        optimized_tok, formatted, input_ids, unpadded_full_ids=list(input_ids)
    )
    assert optimized_tok.calls == baseline_tok.calls - 1


def test_multiturn_mask_requires_assistant():
    # The no-assistant guard is preserved.
    formatted = [{"role": "user", "content": "a"}]
    with pytest.raises(AssertionError, match="At least one assistant message"):
        formatting_utils._build_multiturn_assistant_mask(_CountingTokenizer(), formatted, [0, 1])


def test_mask_labels_to_last_turn_keeps_only_final_run():
    # Two supervised runs separated by an ignored run; only the last survives.
    labels = [-100, 1, 2, -100, -100, 3, 4, -100]
    formatting_utils._mask_labels_to_last_turn(labels)
    assert labels == [-100, -100, -100, -100, -100, 3, 4, -100]


def test_mask_labels_to_last_turn_single_run_unchanged():
    labels = [-100, -100, 5, 6, 7]
    formatting_utils._mask_labels_to_last_turn(labels)
    assert labels == [-100, -100, 5, 6, 7]


def test_mask_labels_to_last_turn_no_supervised_tokens_is_noop():
    labels = [-100, -100, -100]
    formatting_utils._mask_labels_to_last_turn(labels)
    assert labels == [-100, -100, -100]


def test_mask_labels_to_last_turn_on_binary_mask():
    # On a 0/1 assistant mask (ignore_index=0): keep only the last run of 1s.
    mask = [0, 1, 1, 0, 1, 1, 1, 0]
    formatting_utils._mask_labels_to_last_turn(mask, ignore_index=0)
    assert mask == [0, 0, 0, 0, 1, 1, 1, 0]


def test_is_consistent_render_prefix():
    is_prefix = formatting_utils._is_consistent_render_prefix
    assert is_prefix([], [1, 2, 3])  # empty prefix is trivially consistent
    assert is_prefix([1], [1, 2, 3])  # single-token exact prefix
    assert is_prefix([1, 2], [1, 2, 3])  # exact token prefix
    assert not is_prefix([9], [1, 2, 3])  # single-token divergence still moves the boundary
    assert not is_prefix([1, 9], [1, 2, 3])  # divergence at the final prefix token
    assert not is_prefix([1, 9, 3], [1, 2, 3])  # divergence before the final token
    assert not is_prefix([1, 2, 3, 4], [1, 2, 3])  # prefix render longer than the full render
    assert is_prefix([1, 9], [1, 2, 3], trailing_token_id=9)  # known standalone terminator
    assert not is_prefix([9], [1, 2, 3], trailing_token_id=9)  # no content to validate before terminator


class _RewritingTokenizer:
    """Simulates Qwen3-style chat templates that rewrite earlier turns.

    Assistant reasoning tokens render only for turns after the last user
    message. Once a later user turn arrives, earlier assistant turns re-render
    without their reasoning tokens, so a prefix render is not a token prefix of
    the full-conversation render.
    """

    _ROLE_TOKEN = 90
    _REASONING_TOKEN = 91
    eos_token_id = 2
    chat_template = "<dummy reasoning_content template without generation keyword>"

    def __init__(self):
        self._vocab = {}
        self._cursor = 100

    def _id_for_token(self, tok):
        if tok not in self._vocab:
            self._vocab[tok] = self._cursor
            self._cursor += 1
        return self._vocab[tok]

    def apply_chat_template(self, messages, **kwargs):
        last_user = max((i for i, msg in enumerate(messages) if msg["role"] == "user"), default=-1)
        ids = []
        for i, msg in enumerate(messages):
            ids.append(self._ROLE_TOKEN)
            if msg["role"] == "assistant" and i > last_user and msg.get("reasoning_content"):
                ids.extend([self._REASONING_TOKEN] * len(msg["reasoning_content"].split()))
            ids.extend(self._id_for_token(tok) for tok in str(msg["content"]).split())
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _rewriting_conversation():
    return [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1 done", "reasoning_content": "step one two"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2 done", "reasoning_content": "step three"},
    ]


def test_multiturn_mask_raises_on_rewriting_template():
    # A prefix render that is not a token prefix of the full render would put
    # assistant spans at the wrong positions; the builder must refuse instead.
    tok = _RewritingTokenizer()
    formatted = _rewriting_conversation()
    full_ids = tok.apply_chat_template(formatted)["input_ids"]

    with pytest.raises(ValueError, match="rewrites earlier turns"):
        formatting_utils._build_multiturn_assistant_mask(tok, formatted, full_ids)


def test_format_chat_template_raises_on_rewriting_template():
    # End to end: the default answer-only path surfaces the template problem
    # instead of silently supervising tool/user tokens.
    tok = _RewritingTokenizer()
    with pytest.raises(ValueError, match="rewrites earlier turns"):
        formatting_utils.format_chat_template(
            tok,
            formatted_text=_rewriting_conversation(),
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.eos_token_id,
            answer_only_loss_mask=True,
        )


def test_reasoning_mask_ignores_absent_rewritten_turns_and_masks_stable_ones(caplog):
    # The early assistant turn is re-rendered without reasoning in the full
    # conversation (nothing to mask there); the final turn is stable and its
    # reasoning tokens must still be masked.
    tok = _RewritingTokenizer()
    formatted = _rewriting_conversation()
    full_ids = tok.apply_chat_template(formatted)["input_ids"]

    with caplog.at_level("WARNING"):
        mask = formatting_utils._build_reasoning_mask(tok, formatted, full_ids)

    assert "Could not isolate reasoning_content tokens for assistant message 1" in caplog.text
    reasoning_positions = [i for i, token in enumerate(full_ids) if token == tok._REASONING_TOKEN]
    assert reasoning_positions  # the final turn's reasoning is rendered
    assert [i for i, value in enumerate(mask) if value] == reasoning_positions

    # Passing the reference render explicitly must not change the result.
    explicit = formatting_utils._build_reasoning_mask(tok, formatted, full_ids, unpadded_full_ids=list(full_ids))
    assert explicit == mask


class _HeaderRewritingTokenizer(_RewritingTokenizer):
    """Rewrites a header based on message count while preserving all reasoning."""

    truncation_side = "right"

    def apply_chat_template(self, messages, **kwargs):
        ids = [len(messages)]
        for msg in messages:
            ids.append(self._ROLE_TOKEN)
            if msg["role"] == "assistant" and msg.get("reasoning_content"):
                ids.extend([self._REASONING_TOKEN] * len(msg["reasoning_content"].split()))
            ids.extend(self._id_for_token(tok) for tok in str(msg["content"]).split())
        if kwargs.get("truncation") is True and kwargs.get("max_length") is not None:
            if self.truncation_side == "left":
                ids = ids[-kwargs["max_length"] :]
            else:
                ids = ids[: kwargs["max_length"]]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_reasoning_mask_uses_full_render_when_prefix_header_is_rewritten():
    tok = _HeaderRewritingTokenizer()
    formatted = _rewriting_conversation()
    full_ids = tok.apply_chat_template(formatted)["input_ids"]

    mask = formatting_utils._build_reasoning_mask(tok, formatted, full_ids)

    reasoning_positions = [i for i, token in enumerate(full_ids) if token == tok._REASONING_TOKEN]
    assert reasoning_positions
    assert [i for i, value in enumerate(mask) if value] == reasoning_positions


def test_reasoning_mask_maps_untruncated_span_into_right_truncated_render():
    tok = _HeaderRewritingTokenizer()
    formatted = _rewriting_conversation()
    full_ids = tok.apply_chat_template(formatted, truncation=True, max_length=8)["input_ids"]

    mask = formatting_utils._build_reasoning_mask(
        tok,
        formatted,
        full_ids,
        truncation=True,
        seq_length=8,
        unpadded_full_ids=full_ids,
    )

    reasoning_positions = [i for i, token in enumerate(full_ids) if token == tok._REASONING_TOKEN]
    assert reasoning_positions
    assert [i for i, value in enumerate(mask) if value] == reasoning_positions


def test_reasoning_mask_maps_untruncated_span_into_left_truncated_render():
    tok = _HeaderRewritingTokenizer()
    tok.truncation_side = "left"
    formatted = _rewriting_conversation()
    full_ids = tok.apply_chat_template(formatted, truncation=True, max_length=8)["input_ids"]

    mask = formatting_utils._build_reasoning_mask(
        tok,
        formatted,
        full_ids,
        truncation=True,
        seq_length=8,
        unpadded_full_ids=full_ids,
    )

    reasoning_positions = [i for i, token in enumerate(full_ids) if token == tok._REASONING_TOKEN]
    assert reasoning_positions
    assert [i for i, value in enumerate(mask) if value] == reasoning_positions


def test_reasoning_mask_rejects_noncontiguous_truncation_window():
    tok = _HeaderRewritingTokenizer()

    with pytest.raises(ValueError, match="not a contiguous prefix or suffix"):
        formatting_utils._build_reasoning_mask(
            tok,
            _rewriting_conversation(),
            [12345],
            truncation=True,
            seq_length=1,
            unpadded_full_ids=[12345],
        )


class _GenerationBlockTokenizer(_RewritingTokenizer):
    """A rewriting template that ALSO wraps assistant turns in ``{% generation %}``.

    Same rewrite behavior as :class:`_RewritingTokenizer` (a prefix render is not a
    token prefix of the full render, so ``_build_multiturn_assistant_mask`` would
    refuse), but because the template contains the generation keyword the tokenizer
    returns ``assistant_masks`` directly and the prefix-arithmetic fallback is never
    consulted. This is the contract the shipped Gemma4 CoderForge template relies on.
    """

    chat_template = "<dummy template with {% generation %}...{% endgeneration %}>"

    def apply_chat_template(self, messages, return_assistant_tokens_mask=False, **kwargs):
        last_user = max((i for i, msg in enumerate(messages) if msg["role"] == "user"), default=-1)
        ids, amask = [], []
        for i, msg in enumerate(messages):
            is_asst = msg["role"] == "assistant"
            ids.append(self._ROLE_TOKEN)  # role header is the generation prompt, never supervised
            amask.append(0)
            if is_asst and i > last_user and msg.get("reasoning_content"):
                reasoning = [self._REASONING_TOKEN] * len(msg["reasoning_content"].split())
                ids.extend(reasoning)
                amask.extend([1] * len(reasoning))
            content = [self._id_for_token(tok) for tok in str(msg["content"]).split()]
            ids.extend(content)
            amask.extend([1 if is_asst else 0] * len(content))
        out = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if return_assistant_tokens_mask:
            out["assistant_masks"] = amask
        return out


def test_format_chat_template_generation_block_uses_direct_assistant_mask():
    # The same conversation that raises with a no-generation template
    # (test_format_chat_template_raises_on_rewriting_template) now succeeds: a
    # generation-block template returns the assistant mask directly, so the
    # prefix-arithmetic fallback is never reached and labels supervise exactly the
    # assistant tokens (role header and user/tool tokens stay -100).
    tok = _GenerationBlockTokenizer()
    formatted = _rewriting_conversation()

    out = formatting_utils.format_chat_template(
        tok,
        formatted_text=formatted,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.eos_token_id,
        answer_only_loss_mask=True,
    )

    full = tok.apply_chat_template(formatted, return_assistant_tokens_mask=True)
    ids, amask = full["input_ids"], full["assistant_masks"]
    # Standard shifted NTP: labels drop the first token; labels[i] supervises ids[i+1].
    expected = [ids[i + 1] if amask[i + 1] else -100 for i in range(len(ids) - 1)]
    assert out["labels"] == expected
    assert any(label != -100 for label in out["labels"])  # assistant content is supervised
    assert tok._ROLE_TOKEN not in out["labels"]  # role-header/scaffolding tokens are not


GEMMA4_CODERFORGE_TEMPLATE = (
    Path(__file__).parents[4] / "examples/long_context_validation/gemma4_31B/gemma4_coderforge_chat_template.jinja"
)


def _render_gemma4_coderforge(messages, **template_kwargs):
    """Render ``messages`` with the shipped CoderForge template; return the text and its supervised spans."""
    from transformers.utils.chat_template_utils import render_jinja_template

    rendered, spans = render_jinja_template(
        conversations=[messages],
        chat_template=GEMMA4_CODERFORGE_TEMPLATE.read_text(),
        return_assistant_tokens_mask=True,
        bos_token="<bos>",
        **template_kwargs,
    )
    text = rendered[0]
    return text, [text[start:end] for start, end in spans[0]]


def test_shipped_gemma4_coderforge_template_has_generation_block():
    # Guard the shipped artifact: the recipe/validate/check_masking point ChatDataset
    # at this file, and it must trip the generation-keyword path (GENERATION_REGEX)
    # with balanced tags, or ChatDataset silently falls back to the guarded builder.
    template = GEMMA4_CODERFORGE_TEMPLATE.read_text()
    assert formatting_utils.GENERATION_REGEX.search(template) is not None
    assert template.count("{% generation %}") == template.count("{% endgeneration %}") >= 1


def test_shipped_gemma4_coderforge_template_supervises_only_model_spans():
    # ChatDataset stores tool-call arguments as JSON strings; NeMoAutoTokenizer decodes them for
    # Gemma4 with tool_call_arguments_as_dicts before rendering. The result must be the native
    # Gemma4 tool format (tool results inside the model turn), and only model output plus the
    # <|tool_response> stop token after the tool calls is supervised, never the tool payloads,
    # role headers, or non-model turns. The expected text is the upstream google/gemma-4-31B-it
    # template's rendering of the same conversation.
    from nemo_automodel._transformers.tokenization.tool_call_arguments import tool_call_arguments_as_dicts

    def call(i, cmd):
        return {"id": f"c{i}", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"cmd": cmd})}}

    messages = [
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": "Fix the bug."},
        {"role": "assistant", "content": "", "reasoning_content": "Look first.", "tool_calls": [call(0, "ls")]},
        {"role": "tool", "tool_call_id": "c0", "content": "a.py"},
        {"role": "assistant", "content": "", "tool_calls": [call(1, "cat a.py")]},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "print(1)"}]},
        {"role": "assistant", "content": "Done."},
    ]
    text, supervised = _render_gemma4_coderforge(tool_call_arguments_as_dicts(messages))

    assert text == (
        "<bos><|turn>system\nYou are an agent.<turn|>\n<|turn>user\nFix the bug.<turn|>\n<|turn>model\n"
        "<|channel>thought\nLook first.\n<channel|>"
        '<|tool_call>call:bash{cmd:<|"|>ls<|"|>}<tool_call|>'
        '<|tool_response>response:bash{value:<|"|>a.py<|"|>}<tool_response|>'
        '<|tool_call>call:bash{cmd:<|"|>cat a.py<|"|>}<tool_call|>'
        '<|tool_response>response:bash{value:<|"|>print(1)<|"|>}<tool_response|>'
        "Done.<turn|>\n"
    )
    assert supervised == [
        '<|channel>thought\nLook first.\n<channel|><|tool_call>call:bash{cmd:<|"|>ls<|"|>}<tool_call|>',
        "<|tool_response>",
        '<|tool_call>call:bash{cmd:<|"|>cat a.py<|"|>}<tool_call|>',
        "<|tool_response>",
        "Done.<turn|>\n",
    ]

    # Without the decoding the template refuses the JSON strings instead of rendering a non-native format.
    with pytest.raises(Exception, match="must be a JSON object"):
        _render_gemma4_coderforge(messages)


def test_shipped_gemma4_coderforge_template_supervises_dangling_tool_call_stop_token():
    # A trajectory that ends on a tool call (no tool result yet) closes the model turn with the
    # <|tool_response> stop token, which the model generates and so must be supervised.
    messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "bash", "arguments": {}}}]},
    ]
    text, supervised = _render_gemma4_coderforge(messages)
    assert text == "<bos><|turn>user\ngo<turn|>\n<|turn>model\n<|tool_call>call:bash{}<tool_call|><|tool_response>"
    assert supervised == ["<|tool_call>call:bash{}<tool_call|>", "<|tool_response>"]


def test_shipped_gemma4_coderforge_template_keeps_text_with_its_own_call():
    # OpenHands writes an assistant message's text before its tool call, and the serving loop sends it
    # back that way. The text is trained in the same model output as its own call, not after the call's
    # tool result, and the prompt for the next step ends exactly where the training text continues.
    def call(i, cmd):
        return {"id": f"c{i}", "type": "function", "function": {"name": "bash", "arguments": {"cmd": cmd}}}

    messages = [
        {"role": "user", "content": "Fix the bug."},
        {"role": "assistant", "content": "Look first:", "tool_calls": [call(0, "ls")]},
        {"role": "tool", "tool_call_id": "c0", "content": "a.py"},
        {"role": "assistant", "content": "Clean up:", "tool_calls": [call(1, "rm t.py")]},
    ]
    text, supervised = _render_gemma4_coderforge(messages)

    assert text == (
        "<bos><|turn>user\nFix the bug.<turn|>\n<|turn>model\n"
        'Look first:<|tool_call>call:bash{cmd:<|"|>ls<|"|>}<tool_call|>'
        '<|tool_response>response:bash{value:<|"|>a.py<|"|>}<tool_response|>'
        'Clean up:<|tool_call>call:bash{cmd:<|"|>rm t.py<|"|>}<tool_call|><|tool_response>'
    )
    assert supervised == [
        'Look first:<|tool_call>call:bash{cmd:<|"|>ls<|"|>}<tool_call|>',
        "<|tool_response>",
        'Clean up:<|tool_call>call:bash{cmd:<|"|>rm t.py<|"|>}<tool_call|>',
        "<|tool_response>",
    ]

    prompt, _ = _render_gemma4_coderforge(messages[:3], add_generation_prompt=True, enable_thinking=False)
    assert text.startswith(prompt) and prompt.endswith("<tool_response|>")


def test_named_chat_template_resolution_is_shared_and_preserves_tool_preference():
    resolve = formatting_utils.resolve_chat_template_string
    assert resolve(None) is None
    assert resolve({}) is None
    assert resolve("literal") == "literal"
    assert resolve({"named": "first", "later": "second"}) == "first"
    assert resolve({"named": "first", "default": "default"}) == "default"
    assert resolve({"default": "default", "tool_use": "tools"}, tools=[]) == "tools"


# Mirrors the tool-call line of Qwen2.5 and Llama 3.1 templates: ``arguments | tojson``.
_TOJSON_ARGUMENTS_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m.tool_calls %}{% for tc in m.tool_calls %}"
    '<tool_call>{"name": "{{ tc.function.name }}", "arguments": {{ tc.function.arguments | tojson }}}</tool_call>'
    "{% endfor %}"
    "{% else %}[{{ m.role }}]{{ m.content }}{% endif %}"
    "{% endfor %}"
)
# Mirrors Qwen3: a string is pasted verbatim and only a mapping goes through ``tojson``.
_STRING_AWARE_ARGUMENTS_TEMPLATE = _TOJSON_ARGUMENTS_TEMPLATE.replace(
    "{{ tc.function.arguments | tojson }}",
    "{% if tc.function.arguments is string %}{{ tc.function.arguments }}"
    "{% else %}{{ tc.function.arguments | tojson }}{% endif %}",
)


def _byte_level_tokenizer(chat_template):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", pad_token="<pad>")
    tok.chat_template = chat_template
    return tok


def _tool_call_conversation():
    # The form ChatDataset and the agent datasets produce: OpenAI-style JSON-string arguments.
    return [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})},
                }
            ],
        },
    ]


def _render_formatted(tok, messages):
    sample = formatting_utils.format_chat_template(tok, messages, tok.eos_token_id, tok.pad_token_id, unshifted=True)
    ids = [token for token, keep in zip(sample["input_ids"], sample["attention_mask"]) if keep]
    return tok.decode(ids)


@pytest.mark.parametrize("chat_template", [_TOJSON_ARGUMENTS_TEMPLATE, _STRING_AWARE_ARGUMENTS_TEMPLATE])
def test_format_chat_template_renders_string_tool_arguments_as_an_object(chat_template):
    tok = _byte_level_tokenizer(chat_template)
    messages = _tool_call_conversation()
    snapshot = json.loads(json.dumps(messages))

    text = _render_formatted(tok, messages)

    assert '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>' in text
    assert "\\" not in text
    assert messages == snapshot


def test_template_json_encodes_string_arguments_probe():
    from nemo_automodel._transformers.tokenization.tool_call_arguments import (
        template_json_encodes_string_arguments,
        wrap_tokenizer,
    )

    tok = _byte_level_tokenizer(_TOJSON_ARGUMENTS_TEMPLATE)
    assert template_json_encodes_string_arguments(tok, _TOJSON_ARGUMENTS_TEMPLATE)
    assert not template_json_encodes_string_arguments(tok, _STRING_AWARE_ARGUMENTS_TEMPLATE)
    assert not template_json_encodes_string_arguments(tok, "{{ messages[0].content }}")
    assert not template_json_encodes_string_arguments(tok, "{{ raise_exception('no tools') }}")
    # A wrapped instance still reports what the template itself does.
    assert template_json_encodes_string_arguments(wrap_tokenizer(tok), _TOJSON_ARGUMENTS_TEMPLATE)
