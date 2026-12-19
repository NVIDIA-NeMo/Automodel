# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SentencePiece and token-level chat formatting for Ergo.

The chat protocol implemented here (speaker labels, the default system prompt, the CONTROL token boundaries,
tool definitions and tool calls) is the one of the chat template published with the weights:
Amazon-FMR/Ergo-bf16 at revision f47e685ec4b5095a0880e05cc514a4026859f9ed,
https://huggingface.co/Amazon-FMR/Ergo-bf16/tree/f47e685ec4b5095a0880e05cc514a4026859f9ed
Original files: ``chat_template.jinja`` (the protocol) and ``tokenizer.model`` (the SentencePiece model this
tokenizer loads), under the Amazon Ergo Open-Weights License (``LICENSE.md`` of that repository).

CONTROL boundaries are inserted by ID; encoding literal message text never creates these boundaries.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeAlias

from transformers import BatchEncoding, PreTrainedTokenizer

from nemo_automodel.shared.import_utils import safe_import

HAVE_SENTENCEPIECE, spm = safe_import("sentencepiece")

DEFAULT_SYSTEM_PROMPT = (
    "You are Ergo, a model built by Amazon. You are a helpful agent that is good "
    "at everything. Do not present yourself as a real human being; act as a "
    "helpful assistant."
)
SPEAKERS = {
    "system": "System",
    "developer": "System",
    "user": "User",
    "assistant": "Assistant",
    "tool": "CodeExecutor",
    "function": "CodeExecutor",
}
# A descriptor for the shared data formatter's generation/reasoning feature
# discovery. This tokenizer executes its ID protocol, never this Jinja string.
CHAT_PROTOCOL = "{# Ergo token-ID protocol; reasoning_content #}{% generation %}{% endgeneration %}"

JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


def _text(content: str | list[str | Mapping[str, str]] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces = []
        for part in content:
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, Mapping) and part.get("type") == "text":
                pieces.append(part["text"])
            else:
                raise ValueError("Ergo supports text message parts only")
        return "".join(pieces)
    raise ValueError("Ergo content must be text or a list of text parts")


def _ordered_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    ordered = []
    index = 0
    while index < len(messages):
        message = dict(messages[index])
        ordered.append(message)
        index += 1
        if message["role"] == "assistant" and message.get("tool_calls"):
            positions = {call.get("id"): i for i, call in enumerate(message["tool_calls"])}
            start = index
            while index < len(messages) and messages[index]["role"] in ("tool", "function"):
                index += 1
            ordered.extend(
                sorted(
                    (dict(m) for m in messages[start:index]),
                    key=lambda m: positions.get(m.get("tool_call_id"), len(positions)),
                )
            )
    if not any(m["role"] in ("system", "developer") for m in ordered):
        ordered.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
    return ordered


def _tool_definitions(tools: Sequence[Mapping[str, Any]]) -> str:
    definitions = []
    for tool in tools:
        function = tool["function"]
        parameters = function.get("parameters") or {}
        # Keep the complete schema in client key order and add the missing root defaults.
        schema: dict[str, JsonValue] = {} if "type" in parameters else {"type": "object"}
        if "type" not in parameters and "properties" not in parameters:
            schema["properties"] = {}
        for key, value in parameters.items():
            schema[key] = value
            if key == "type" and "properties" not in parameters:
                schema["properties"] = {}
        definitions.append(
            {
                "type": "function",
                "function": {
                    "name": function["name"],
                    "description": function.get("description") or "",
                    "parameters": schema,
                },
            }
        )
    payload = json.dumps(definitions, ensure_ascii=False, separators=(",", ":"))
    return f"\nThe tool definition is:\n\n```json\n{payload}\n```"


class ErgoTokenizer(PreTrainedTokenizer):
    """HF tokenizer using explicit CONTROL IDs and exact assistant token masks."""

    vocab_files_names = {"vocab_file": "tokenizer.model"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self, vocab_file: str, *, add_bos_token: bool = False, add_eos_token: bool = False, **kwargs: Any
    ) -> None:
        """Load the SentencePiece model and the plain-text special-token settings.

        Args:
            vocab_file: Path of the SentencePiece ``tokenizer.model``.
            add_bos_token: Whether plain-text encoding with special tokens starts with BOS. The published
                ``tokenizer_config.json`` sets it to false, which is the default here.
            add_eos_token: Whether plain-text encoding with special tokens ends with ``eos_token_id``; false as
                published.
            **kwargs: Remaining ``PreTrainedTokenizer`` options, such as the special-token strings.
        """
        if not HAVE_SENTENCEPIECE:
            raise ImportError("ErgoTokenizer requires sentencepiece")
        self.vocab_file = vocab_file
        self.add_bos_token = add_bos_token
        self.add_eos_token = add_eos_token
        self.sp_model = spm.SentencePieceProcessor(model_file=vocab_file)
        self.control_ids = {
            piece: self.sp_model.piece_to_id(piece)
            for piece in ("<ctrl0>", "<ctrl100>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>")
        }
        for piece, index in self.control_ids.items():
            if self.sp_model.id_to_piece(index) != piece or not self.sp_model.is_control(index):
                raise ValueError(f"Ergo chat requires SentencePiece CONTROL piece {piece}")
        special_ids = {
            "bos": self.sp_model.bos_id(),
            "eos": self.sp_model.eos_id(),
            "pad": self.sp_model.pad_id(),
            "unk": self.sp_model.unk_id(),
        }
        for name, index in special_ids.items():
            if index >= 0:
                kwargs.setdefault(f"{name}_token", self.sp_model.id_to_piece(index))
        kwargs["chat_template"] = CHAT_PROTOCOL
        super().__init__(add_bos_token=add_bos_token, add_eos_token=add_eos_token, **kwargs)
        self.additional_stop_token_ids = {self.control_ids["<ctrl100>"]}

    @property
    def vocab_size(self) -> int:
        """Return the unmodified SentencePiece vocabulary size."""
        return self.sp_model.vocab_size()

    def get_vocab(self) -> dict[str, int]:
        """Return SentencePiece's vocabulary plus any explicitly added tokens."""
        return {self.sp_model.id_to_piece(i): i for i in range(self.vocab_size)} | self.added_tokens_encoder

    def tokenize(self, text: str, **_kwargs: Any) -> list[str]:
        """Encode ordinary text without HF's special-token string matching."""
        return self.sp_model.encode(text, out_type=str)

    def _tokenize(self, text: str, **kwargs: Any) -> list[str]:
        return self.tokenize(text, **kwargs)

    def _convert_token_to_id(self, token: str) -> int:
        return self.sp_model.piece_to_id(token)

    def _convert_id_to_token(self, index: int) -> str:
        return self.sp_model.id_to_piece(index)

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        """Decode ordinary SentencePiece pieces."""
        return self.sp_model.decode(tokens)

    def _decode(self, token_ids: list[int], skip_special_tokens: bool = False, **_kwargs: Any) -> str:
        # SentencePiece hides CONTROL IDs even when skip_special_tokens=False.
        if skip_special_tokens:
            token_ids = [i for i in token_ids if i not in self.all_special_ids]
        return self.sp_model.decode(token_ids)

    def build_inputs_with_special_tokens(
        self, token_ids_0: list[int], token_ids_1: list[int] | None = None
    ) -> list[int]:
        """Add the begin and end tokens to plain text only as the tokenizer settings say.

        Args:
            token_ids_0: Token IDs of the text, of any length.
            token_ids_1: Optional token IDs of a second text, appended to the first.

        Returns:
            The IDs of both texts, with ``bos_token_id`` in front when ``add_bos_token`` is set and
            ``eos_token_id`` at the end when ``add_eos_token`` is set. The published settings set neither.
            Chats never pass through here.
        """
        prefix = [self.bos_token_id] if self.add_bos_token else []
        suffix = [self.eos_token_id] if self.add_eos_token else []
        return prefix + token_ids_0 + (token_ids_1 or []) + suffix

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None) -> tuple[str]:
        """Save the exact SentencePiece binary for lossless tokenizer reload."""
        destination = Path(save_directory) / f"{filename_prefix + '-' if filename_prefix else ''}tokenizer.model"
        destination.write_bytes(self.sp_model.serialized_model_proto())
        return (str(destination),)

    def _encode_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None,
        add_generation_prompt: bool,
        thinking: bool,
        continue_final_message: bool,
    ) -> tuple[list[int], list[int]]:
        ordered = _ordered_messages(messages)
        ids, mask = [], []
        pending_tools = list(tools or [])

        def append(value: str | int, assistant: bool = False) -> None:
            pieces = [value] if isinstance(value, int) else self.sp_model.encode(value, out_type=int)
            ids.extend(pieces)
            mask.extend([int(assistant)] * len(pieces))

        for index, message in enumerate(ordered):
            role = message["role"]
            if role not in SPEAKERS:
                raise ValueError(f"Unsupported Ergo role: {role}")
            if ids:
                append("\n")
            append(SPEAKERS[role])
            append(self.control_ids["<ctrl0>"])
            assistant = role == "assistant"
            if assistant:
                append(self.control_ids["<ctrl1>"], True)
                append(_text(message.get("reasoning_content")), True)
                append(self.control_ids["<ctrl2>"], True)
                append(_text(message.get("content")), True)
                for call in message.get("tool_calls") or []:
                    function = call["function"]
                    arguments = function.get("arguments") or {}
                    name = json.dumps(function["name"], ensure_ascii=False)
                    if isinstance(arguments, str):
                        # A JSON string is inserted as given, as the published chat template does.
                        call_text = f'{{"name":{name},"arguments":{arguments}}}'
                    else:
                        call_text = json.dumps(
                            {"name": function["name"], "arguments": arguments},
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                    append(self.control_ids["<ctrl3>"], True)
                    append(call_text, True)
                    append(self.control_ids["<ctrl4>"], True)
            else:
                content = _text(message.get("content"))
                if role in ("system", "developer") and pending_tools:
                    content += _tool_definitions(pending_tools)
                    pending_tools = []
                append(content)
            if not (continue_final_message and index == len(ordered) - 1):
                append(self.control_ids["<ctrl100>"], assistant)
        if add_generation_prompt:
            append("\nAssistant")
            append(self.control_ids["<ctrl0>"])
            append(self.control_ids["<ctrl1>"])
            if not thinking:
                append(self.control_ids["<ctrl2>"])
        return ids, mask

    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]] | list[list[dict[str, Any]]],
        tools: list[dict[str, Any]] | None = None,
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        continue_final_message: bool = False,
        thinking: bool = True,
        padding: bool | str = False,
        truncation: bool = False,
        max_length: int | None = None,
        return_tensors: str | None = None,
        return_dict: bool = False,
        return_assistant_tokens_mask: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Serialize chats by ID, preserving assistant masks through padding.

        Text rendering cannot represent this CONTROL protocol: tokenize=False
        is rejected so callers cannot accidentally train on literal delimiters.
        The shared SFT formatter consumes the IDs and owns the next-token shift.
        """
        if not tokenize:
            raise ValueError("Ergo chat requires tokenize=True: CONTROL boundaries exist only as token IDs")
        if kwargs:
            raise TypeError(f"Unsupported Ergo chat options: {sorted(kwargs)}")
        if add_generation_prompt and continue_final_message:
            raise ValueError("A continued assistant turn cannot also open a generation prompt")
        if return_assistant_tokens_mask and not return_dict:
            raise ValueError("Assistant token masks require return_dict=True")
        batched = bool(conversation) and isinstance(conversation[0], (list, tuple))
        conversations = conversation if batched else [conversation]
        features, masks = [], []
        for messages in conversations:
            if continue_final_message and (not messages or messages[-1]["role"] != "assistant"):
                raise ValueError("Ergo continuation requires a final assistant message")
            ids, mask = self._encode_chat(messages, tools, add_generation_prompt, thinking, continue_final_message)
            if truncation and truncation != "do_not_truncate":
                length = self.model_max_length if max_length is None else max_length
                start = max(0, len(ids) - length) if self.truncation_side == "left" else 0
                ids, mask = ids[start : start + length], mask[start : start + length]
            features.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
            masks.append(mask)
        batch = self.pad(features, padding=padding, max_length=max_length, return_attention_mask=True)
        if return_assistant_tokens_mask:
            padded_masks = []
            for ids, mask in zip(batch["input_ids"], masks, strict=True):
                zeros = [0] * (len(ids) - len(mask))
                padded_masks.append(zeros + mask if self.padding_side == "left" else mask + zeros)
            batch["assistant_masks"] = padded_masks
        if return_tensors is not None:
            batch = BatchEncoding(batch, tensor_type=return_tensors)
        if return_dict:
            return (
                batch if batched or return_tensors is not None else BatchEncoding({k: v[0] for k, v in batch.items()})
            )
        return batch["input_ids"] if batched or return_tensors is not None else batch["input_ids"][0]
