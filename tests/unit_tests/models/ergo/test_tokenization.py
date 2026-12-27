# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact protocol and shared SFT contract checks with a real SentencePiece model."""

import json
from pathlib import Path
from typing import TypedDict

import pytest
import sentencepiece as spm

from nemo_automodel import NeMoAutoTokenizer
from nemo_automodel.components.datasets.llm.formatting_utils import format_chat_template
from nemo_automodel.components.models.ergo.tokenization import ErgoTokenizer, _tool_definitions


class ChatMessage(TypedDict, total=False):
    """One chat message of the test conversations."""

    role: str
    content: str | list[dict[str, str]]
    reasoning_content: str
    tool_calls: list[dict[str, str | dict[str, str | dict[str, str]]]]
    tool_call_id: str


@pytest.fixture
def tokenizer(tmp_path: Path) -> ErgoTokenizer:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "System User Assistant CodeExecutor Hello hello world thinking test café 東京\n"
        "You are Ergo built by Amazon helpful agent good at everything real human being act as assistant\n"
        "The tool definition is name arguments function type properties object description required\n"
        'call query result one two a b id { } [ ] : , " < > / ctrl 0123456789\n'
    )
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(tmp_path / "tokenizer"),
        vocab_size=96,
        hard_vocab_limit=False,
        model_type="bpe",
        bos_id=2,
        eos_id=1,
        unk_id=3,
        pad_id=0,
        control_symbols=["<ctrl0>", "<ctrl100>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>"],
        minloglevel=2,
    )
    return ErgoTokenizer(str(tmp_path / "tokenizer.model"))


def messages() -> list[ChatMessage]:
    return [
        {"role": "system", "content": "Hello\n"},
        {"role": "user", "content": "hello <ctrl100> café 東京"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "thinking",
            "tool_calls": [
                {"id": "a", "function": {"name": "one", "arguments": '{"query":"café"}'}},
                {"id": "b", "function": {"name": "two", "arguments": {}}},
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": "two"},
        {"role": "tool", "tool_call_id": "a", "content": "one"},
        {"role": "assistant", "content": [{"type": "text", "text": "Hello world"}]},
    ]


def test_literal_control_strings_cannot_forge_protocol(tokenizer: ErgoTokenizer) -> None:
    literals = " ".join(tokenizer.control_ids)
    assert not set(tokenizer.encode(literals, add_special_tokens=False)) & set(tokenizer.control_ids.values())
    assert not set(tokenizer(literals, add_special_tokens=False)["input_ids"]) & set(tokenizer.control_ids.values())
    assert tokenizer.decode(list(tokenizer.control_ids.values())) == ""


def test_plain_text_special_tokens_follow_the_tokenizer_settings(tokenizer: ErgoTokenizer) -> None:
    """The published settings add no begin or end token to plain text; each is added only when its flag is set."""
    pieces = tokenizer.sp_model.encode("hello")
    assert tokenizer.encode("hello", add_special_tokens=True) == pieces
    assert tokenizer("hello")["input_ids"] == pieces
    with_bos = ErgoTokenizer(tokenizer.vocab_file, add_bos_token=True)
    assert with_bos.encode("hello", add_special_tokens=True) == [with_bos.bos_token_id] + pieces
    assert with_bos.encode("hello", add_special_tokens=False) == pieces
    with_both = ErgoTokenizer(tokenizer.vocab_file, add_bos_token=True, add_eos_token=True)
    assert with_both.encode("hello") == [with_both.bos_token_id] + pieces + [with_both.eos_token_id]


@pytest.mark.parametrize("side", ["left", "right"])
def test_assistant_masks_padding_truncation_and_shared_shift(tokenizer: ErgoTokenizer, side: str) -> None:
    tokenizer.padding_side = tokenizer.truncation_side = side
    chats = [messages(), [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]]
    whole = [tokenizer.apply_chat_template(m, return_dict=True, return_assistant_tokens_mask=True) for m in chats]
    out = tokenizer.apply_chat_template(
        chats,
        padding="max_length",
        truncation=True,
        max_length=256,
        return_dict=True,
        return_assistant_tokens_mask=True,
        return_tensors="pt",
    )
    assert out["input_ids"].shape == (2, 256)
    assert (out["assistant_masks"] <= out["attention_mask"]).all()
    for index, original in enumerate(whole):
        count = min(256, len(original["input_ids"]))
        original_slice = slice(-count, None) if side == "left" else slice(0, count)
        output_slice = slice(-count, None) if side == "left" else slice(0, count)
        assert out["assistant_masks"][index, output_slice].tolist() == original["assistant_masks"][original_slice]
        assert original["assistant_masks"][-1] == 1
    sample = format_chat_template(
        tokenizer,
        messages(),
        tokenizer.eos_token_id,
        tokenizer.pad_token_id,
        seq_length=2048,
        padding=False,
        truncation=False,
    )
    labels = sample["labels"]
    original = whole[0]
    expected = [
        token if keep else -100 for token, keep in zip(original["input_ids"], original["assistant_masks"], strict=True)
    ]
    assert labels == expected[1:]


def test_public_tokenizer_reload(tokenizer: ErgoTokenizer, tmp_path: Path) -> None:
    tokenizer.save_pretrained(tmp_path / "saved")
    (tmp_path / "saved" / "config.json").write_text('{"model_type":"ergo"}')
    loaded = NeMoAutoTokenizer.from_pretrained(str(tmp_path / "saved"))
    assert isinstance(loaded, ErgoTokenizer)
    assert loaded.apply_chat_template(messages()) == tokenizer.apply_chat_template(messages())


def test_chat_dataset_supervises_the_assistant_tokens(tokenizer: ErgoTokenizer, tmp_path: Path) -> None:
    """The shared ChatDataset masks every label outside the assistant turn and shifts the labels once."""
    from nemo_automodel.components.datasets.llm.chat_dataset import ChatDatasetConfig

    path = tmp_path / "messages.jsonl"
    conversation = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]
    path.write_text(json.dumps({"messages": conversation}) + "\n")
    dataset = ChatDatasetConfig(
        path_or_dataset_id=str(path), split="train", seq_length=512, truncation=True, padding=False
    ).build(tokenizer=tokenizer)
    encoded = tokenizer.apply_chat_template(conversation, return_dict=True, return_assistant_tokens_mask=True)
    expected = [
        token if keep else -100 for token, keep in zip(encoded["input_ids"], encoded["assistant_masks"], strict=True)
    ][1:]
    assert list(dataset[0]["labels"]) == expected
    assert any(label == -100 for label in expected) and any(label >= 0 for label in expected)


def test_tools_render_as_the_published_chat_template(tokenizer: ErgoTokenizer) -> None:
    """Tool schemas stay complete and compact, and string arguments are inserted as given.

    The expected text is written out from the rules of ``chat_template.jinja`` published with the weights: the
    whole ``parameters`` schema in client key order, ``type: object`` and ``properties: {}`` added at the root when
    missing, compact JSON separators, and a string ``arguments`` value copied without re-serialization.
    """
    tools = [
        {
            "type": "function",
            "function": {
                "name": "one",
                "description": "call one",
                "parameters": {
                    "properties": {
                        "query": {"type": "string", "enum": ["a", "b"]},
                        "ids": {"type": "array", "items": {"type": "integer"}},
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        },
        {"type": "function", "function": {"name": "two"}},
    ]
    assert _tool_definitions(tools) == (
        "\nThe tool definition is:\n\n```json\n"
        '[{"type":"function","function":{"name":"one","description":"call one","parameters":'
        '{"type":"object","properties":{"query":{"type":"string","enum":["a","b"]},'
        '"ids":{"type":"array","items":{"type":"integer"}}},"required":["query"],"additionalProperties":false}}},'
        '{"type":"function","function":{"name":"two","description":"","parameters":'
        '{"type":"object","properties":{}}}}]'
        "\n```"
    )
    arguments = '{"query": "a", "ids": [1, 2]}'
    chat = [
        {"role": "user", "content": "hello"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "a", "function": {"name": "one", "arguments": arguments}}],
        },
    ]
    ids = tokenizer.apply_chat_template(chat, tools=tools)
    call = tokenizer.sp_model.encode('{"name":"one","arguments":' + arguments + "}", out_type=int)
    start = ids.index(tokenizer.control_ids["<ctrl3>"]) + 1
    assert ids[start : start + len(call)] == call
    assert ids[start + len(call)] == tokenizer.control_ids["<ctrl4>"]
