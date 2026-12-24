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

from typing import List

import pytest
import torch

from nemo_automodel.components.eval import tool_call_evaluator as ev_mod
from nemo_automodel.components.eval.tool_call_evaluator import ToolCallAccuracyEvaluator

# ---------- fakes ----------


class FakeTokenizer:
    """Minimal tokenizer that renders prompts to text via apply_chat_template
    (matching real HF tokenizers under ``tokenize=False``), tokenizes via
    ``__call__`` to ids, and decodes by looking up a per-sample response
    from a script."""

    def __init__(self):
        self.eos_token_id = 0
        self.pad_token_id = 0
        self._next_call = 0
        self.responses: List[str] = []
        self.prompts_seen: List[list] = []
        self.tools_seen: List = []

    def apply_chat_template(self, messages, *, add_generation_prompt, tokenize, tools=None):
        # Record what we were asked to render.
        self.prompts_seen.append(messages)
        self.tools_seen.append(tools)
        # Real tokenizers return text when ``tokenize=False``; mimic that.
        return repr((messages, tools))

    def __call__(self, text, *, add_special_tokens=False):
        ids = [(ord(c) % 250) + 1 for c in text]
        return {"input_ids": ids}

    def decode(self, ids, *, skip_special_tokens=False):
        # Pop the next scripted response. Index by the order generate()
        # was called.
        if self._next_call < len(self.responses):
            resp = self.responses[self._next_call]
            self._next_call += 1
            return resp
        return ""


class FakeModel:
    """Stub model that records generate() calls and emits a sentinel
    response sequence per call. The decoded text comes from the
    tokenizer's scripted ``responses`` list, not from the token ids."""

    def __init__(self):
        self._param = torch.nn.Parameter(torch.zeros(1))
        self.generate_calls = 0

    def parameters(self):
        yield self._param

    def generate(self, *, input_ids, attention_mask, max_new_tokens, do_sample, pad_token_id):
        self.generate_calls += 1
        # Append max_new_tokens zeros so the evaluator can slice off the
        # new portion; the decoded text is scripted in the tokenizer.
        new = torch.zeros((input_ids.shape[0], max_new_tokens), dtype=input_ids.dtype, device=input_ids.device)
        return torch.cat([input_ids, new], dim=1)


def _stub_samples():
    return [
        {
            "prompt_messages": [{"role": "user", "content": "what's the weather?"}],
            "tools": [{"name": "get_weather"}],
            "gt_tool_calls": [{"name": "get_weather", "arguments": {"city": "Tokyo"}}],
            "example_id": 1,
            "turn_index": 0,
        },
        {
            "prompt_messages": [{"role": "user", "content": "math"}],
            "tools": [{"name": "calc"}],
            "gt_tool_calls": [{"name": "calc", "arguments": {"a": 1, "b": 2}}],
            "example_id": 2,
            "turn_index": 0,
        },
    ]


def _make_evaluator(monkeypatch, **overrides):
    monkeypatch.setattr(ev_mod, "make_agent_chat_eval_samples", lambda **_: _stub_samples())
    kwargs = dict(path="dummy")
    kwargs.update(overrides)
    return ToolCallAccuracyEvaluator(**kwargs)


# ---------- tests ----------


def test_constructor_requires_one_source():
    with pytest.raises(ValueError):
        ToolCallAccuracyEvaluator()
    with pytest.raises(ValueError):
        ToolCallAccuracyEvaluator(dataset_name="x", path="y")


def test_evaluate_perfect_predictions(monkeypatch):
    evaluator = _make_evaluator(monkeypatch)
    tok = FakeTokenizer()
    tok.responses = [
        '<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>',
        '<tool_call>{"name": "calc", "arguments": {"a": 1, "b": 2}}</tool_call>',
    ]
    model = FakeModel()

    metrics = evaluator.evaluate(model, tok)

    assert metrics["tool_call/_count"] == 2.0
    assert metrics["tool_call/has_call"] == 1.0
    assert metrics["tool_call/name_correct"] == 1.0
    assert metrics["tool_call/args_json_valid"] == 1.0
    assert metrics["tool_call/args_exact_match"] == 1.0


def test_evaluate_reads_tagged_arguments_with_the_tool_schema(monkeypatch):
    """Tagged formats carry no types, so ``"94016"`` is only a string because the sample's tool says so."""
    sample = {
        "prompt_messages": [{"role": "user", "content": "weather in 94016?"}],
        "tools": [{"name": "get_weather", "parameters": {"properties": {"zip": {"type": "string"}}}}],
        "gt_tool_calls": [{"name": "get_weather", "arguments": {"zip": "94016"}}],
    }
    ev = _make_evaluator(monkeypatch)
    monkeypatch.setattr(ev, "_load_samples", lambda: [sample])
    tok = FakeTokenizer()
    tok.responses = [
        "<tool_call>\n<function=get_weather>\n<parameter=zip>\n94016\n</parameter>\n</function>\n</tool_call>"
    ]
    out = ev.evaluate(FakeModel(), tok)
    assert {k: out[f"tool_call/{k}"] for k in ev.METRIC_KEYS} == dict.fromkeys(ev.METRIC_KEYS, 1.0)


def test_evaluate_partial_predictions(monkeypatch):
    evaluator = _make_evaluator(monkeypatch)
    tok = FakeTokenizer()
    tok.responses = [
        # right name, wrong args
        '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>',
        # wrong name, right args
        '<tool_call>{"name": "wrong", "arguments": {"a": 1, "b": 2}}</tool_call>',
    ]
    model = FakeModel()

    metrics = evaluator.evaluate(model, tok)

    assert metrics["tool_call/has_call"] == 1.0
    assert metrics["tool_call/name_correct"] == 0.5
    assert metrics["tool_call/args_exact_match"] == 0.5  # only second has args match


def test_evaluate_no_tool_call_emitted(monkeypatch):
    evaluator = _make_evaluator(monkeypatch)
    tok = FakeTokenizer()
    tok.responses = [
        "I think the weather is nice today.",
        "Sure, the answer is 3.",
    ]
    model = FakeModel()

    metrics = evaluator.evaluate(model, tok)

    assert metrics["tool_call/has_call"] == 0.0
    assert metrics["tool_call/name_correct"] == 0.0
    assert metrics["tool_call/_count"] == 2.0


def test_evaluate_malformed_json(monkeypatch):
    evaluator = _make_evaluator(monkeypatch)
    tok = FakeTokenizer()
    tok.responses = [
        "<tool_call>not json at all</tool_call>",
        '<tool_call>{"name": "calc", "arguments": {"a": 1, "b": 2}}</tool_call>',
    ]
    model = FakeModel()

    metrics = evaluator.evaluate(model, tok)

    # First has parsed wrapper (has_call=1) but invalid JSON; second perfect.
    assert metrics["tool_call/has_call"] == 1.0
    assert metrics["tool_call/args_json_valid"] == 0.5


def test_evaluate_sample_sharding(monkeypatch):
    evaluator_r0 = _make_evaluator(monkeypatch, sample_shard=(0, 2))
    evaluator_r1 = _make_evaluator(monkeypatch, sample_shard=(1, 2))

    tok0 = FakeTokenizer()
    tok0.responses = ['<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>']
    tok1 = FakeTokenizer()
    tok1.responses = ['<tool_call>{"name": "calc", "arguments": {"a": 1, "b": 2}}</tool_call>']

    m0 = evaluator_r0.evaluate(FakeModel(), tok0)
    m1 = evaluator_r1.evaluate(FakeModel(), tok1)

    # Two samples, sharded across two ranks → 1 per rank.
    assert m0["tool_call/_count"] == 1.0
    assert m1["tool_call/_count"] == 1.0


def test_evaluate_skips_long_prompts(monkeypatch):
    evaluator = _make_evaluator(monkeypatch, max_prompt_tokens=10)
    tok = FakeTokenizer()
    tok.responses = ["never reached"]
    model = FakeModel()

    metrics = evaluator.evaluate(model, tok)

    # Stub prompts render to long strings (well over 10 tokens), so both
    # samples are skipped.
    assert metrics["tool_call/_count"] == 0.0
    assert model.generate_calls == 0


def test_evaluate_handles_generate_exception(monkeypatch):
    evaluator = _make_evaluator(monkeypatch)
    tok = FakeTokenizer()
    tok.responses = ['<tool_call>{"name": "calc", "arguments": {"a": 1, "b": 2}}</tool_call>']

    class FlakyModel(FakeModel):
        def generate(self, **kwargs):
            self.generate_calls += 1
            if self.generate_calls == 1:
                raise RuntimeError("CUDA OOM (simulated)")
            return super().generate(**kwargs)

    model = FlakyModel()
    metrics = evaluator.evaluate(model, tok)

    # Sample 1: generate raises -> skipped; decode never advances.
    # Sample 2: generate succeeds; decode returns responses[0], which is
    # the calc tool_call matching the second sample's ground truth.
    assert metrics["tool_call/_count"] == 1.0
    assert metrics["tool_call/name_correct"] == 1.0


def test_evaluate_passes_tools_to_template(monkeypatch):
    evaluator = _make_evaluator(monkeypatch)
    tok = FakeTokenizer()
    tok.responses = ["", ""]
    evaluator.evaluate(FakeModel(), tok)

    assert tok.tools_seen[0] == [{"name": "get_weather"}]
    assert tok.tools_seen[1] == [{"name": "calc"}]


def test_evaluate_empty_eval_set(monkeypatch):
    monkeypatch.setattr(ev_mod, "make_agent_chat_eval_samples", lambda **_: [])
    evaluator = ToolCallAccuracyEvaluator(path="dummy")
    metrics = evaluator.evaluate(FakeModel(), FakeTokenizer())

    assert metrics["tool_call/_count"] == 0.0
    # All metrics default to 0 when nothing scored.
    assert metrics["tool_call/name_correct"] == 0.0


def test_evaluate_skips_when_chat_template_returns_non_string(monkeypatch):
    """Regression: some templates return list[int] or list[str] under
    ``tokenize=True``; we use ``tokenize=False`` and require a string."""
    evaluator = _make_evaluator(monkeypatch)

    class BadTokenizer(FakeTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            return [101, 102, 103]  # ints, not a string

    tok = BadTokenizer()
    tok.responses = ["unused", "unused"]
    metrics = evaluator.evaluate(FakeModel(), tok)

    assert metrics["tool_call/_count"] == 0.0


def test_metric_prefix_is_applied(monkeypatch):
    evaluator = _make_evaluator(monkeypatch, metric_prefix="eval/agent")
    tok = FakeTokenizer()
    tok.responses = ["", ""]
    metrics = evaluator.evaluate(FakeModel(), tok)
    assert "eval/agent/_count" in metrics
    assert "eval/agent/name_correct" in metrics


def test_metric_keys_match_evaluate_mean_metrics(monkeypatch):
    # The recipe all-reduces a FIXED key set (``METRIC_KEYS``) across DP ranks to
    # avoid collective desync from the data-dependent ``_skip_<reason>`` keys.
    # Guard that METRIC_KEYS matches the mean-metrics evaluate() actually emits,
    # so a newly added metric cannot silently escape the reduction.
    evaluator = _make_evaluator(monkeypatch)
    tok = FakeTokenizer()
    tok.responses = ["", ""]
    metrics = evaluator.evaluate(FakeModel(), tok)

    prefix = evaluator.metric_prefix
    mean_keys = {k for k in metrics if not k.rsplit("/", 1)[-1].startswith("_")}
    expected = {f"{prefix}/{name}" for name in ToolCallAccuracyEvaluator.METRIC_KEYS}
    assert mean_keys == expected


def test_sample_shard_property_round_trips_and_drives_sharding(monkeypatch):
    # The recipe injects the shard after construction via the public property;
    # it must round-trip and actually drive _iter_my_samples partitioning.
    evaluator = _make_evaluator(monkeypatch)
    assert evaluator.sample_shard is None

    evaluator.sample_shard = (1, 4)
    assert evaluator.sample_shard == (1, 4)

    evaluator._samples_cache = [{"i": i} for i in range(8)]
    assert evaluator._iter_my_samples() == [{"i": 1}, {"i": 5}]


@pytest.mark.cpu_only
@pytest.mark.parametrize("output_kind", ["model_output", "tensor", "tuple", "list"])
def test_manual_greedy_matches_real_transformers_model(output_kind):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(17)
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=16,
            n_positions=16,
            n_embd=8,
            n_layer=1,
            n_head=1,
            eos_token_id=None,
            pad_token_id=0,
            bos_token_id=1,
        )
    ).eval()
    input_ids = torch.tensor([[1, 3], [1, 4]])
    attention_mask = torch.ones_like(input_ids)
    original_ids, original_mask = input_ids.clone(), attention_mask.clone()

    def forward(*, input_ids, attention_mask):
        output = model(input_ids=input_ids, attention_mask=attention_mask)
        if output_kind == "tensor":
            return output.logits
        if output_kind == "tuple":
            return (output.logits,)
        if output_kind == "list":
            return [output.logits]
        return output

    evaluator = ToolCallAccuracyEvaluator(path="unused.jsonl")
    with torch.inference_mode():
        actual = evaluator._greedy_generate_manual(forward, input_ids, attention_mask, 3, None)
        expected = model.generate(
            input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=3, do_sample=False, use_cache=False
        )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(input_ids, original_ids)
    torch.testing.assert_close(attention_mask, original_mask)
    assert actual.shape == (2, 5)
    assert evaluator._greedy_generate_manual(forward, input_ids, attention_mask, 0, None) is input_ids


@pytest.mark.cpu_only
def test_render_prompt_with_real_transformers_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1, "assistant": 2}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['content'] }} {% endfor %}"
        "{% if add_generation_prompt %}assistant{% endif %}"
    )
    evaluator = ToolCallAccuracyEvaluator(path="unused.jsonl")
    assert evaluator._render_prompt_ids(
        tokenizer,
        {
            "prompt_messages": [{"role": "user", "content": "hello"}],
            "tools": None,
        },
    ) == [1, 2]
