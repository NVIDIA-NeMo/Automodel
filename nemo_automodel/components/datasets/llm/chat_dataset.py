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

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Dict, Iterator, List, Sequence, TypeAlias, Union

from datasets import Dataset as HFDataset
from datasets import DatasetDict, ReadInstruction, VerificationMode, load_dataset

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from nemo_automodel.components.datasets.llm.packed_cache import TokenizedSample
from torch.utils.data import Dataset

from nemo_automodel.components.datasets.llm.formatting_utils import (
    _add_pad_token,
    _has_chat_template,
    _resolve_chat_template,
    _validate_chat_template_kwargs,
    format_chat_template,
)

JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


def normalize_channel_name(value: Any, default_channel: str = "default") -> str:
    """Normalize a raw dataset channel value to a non-empty string."""
    if value is None:
        return default_channel
    text = str(value).strip()
    return text if text else default_channel


def extract_channel_vocabulary(
    raw_dataset: HFDataset | DatasetDict | Sequence[JsonValue],
    *,
    channel_key: str = "channel",
    default_channel: str = "default",
) -> tuple[tuple[str, ...], dict[str, int]]:
    """Collect sorted unique channel names from a dataset and assign 1-based IDs.

    ID ``0`` is reserved for padding/unassigned tokens so packed and CP-sharded
    tensors can pad safely with zeros.

    Args:
        raw_dataset: Hugging Face dataset or split mapping, or a sequence of local JSON values.
        channel_key: Column/field name holding per-sample string channel labels.
        default_channel: Channel name used when the field is absent, ``None``, or blank.

    Returns:
        ``(channel_names, channel_to_id)`` where ``channel_names`` is sorted
        deterministically across ranks and ``channel_to_id[name]`` is in ``1..len(names)``.
    """
    names_set: set[str] = set()
    if isinstance(raw_dataset, HFDataset):
        if channel_key in raw_dataset.column_names:
            for value in raw_dataset[channel_key]:
                names_set.add(normalize_channel_name(value, default_channel))
        elif len(raw_dataset) > 0:
            names_set.add(default_channel)
    else:
        for row in raw_dataset:
            if isinstance(row, Mapping):
                names_set.add(normalize_channel_name(row.get(channel_key), default_channel))
            else:
                names_set.add(default_channel)

    if not names_set:
        names_set.add(default_channel)
    names = tuple(sorted(names_set))
    return names, {name: idx + 1 for idx, name in enumerate(names)}


def _is_hf_repo_id(val: str) -> bool:
    # Basic check: org/name without local path existing
    if "/" not in val:
        return False
    p = Path(val)
    return not p.exists() and all(part for part in val.split("/"))


def _as_iter(val: Union[str, Sequence[str]]) -> Iterator[str]:
    if isinstance(val, str):
        yield val
    else:
        for x in val:
            if not isinstance(x, str):
                raise ValueError("data_files entries must be strings")
            yield x


# Hugging Face slice syntax: absolute or percent bounds, either may be negative,
# e.g. ``train[1024:]``, ``train[-500:]``, ``train[:95%]`` or ``train[-5%:]``.
_SPLIT_SLICE_RE = re.compile(r"^(\w+)\[(-?\d+%?)?:(-?\d+%?)?\]$")


def _parse_split_slice(split: str | None) -> tuple[None, None] | tuple[str, tuple[str | None, str | None] | None]:
    """Parse a split string like ``"train[1024:]"`` into ``(base_split, bounds | None)``.

    ``bounds`` is a ``(start, stop)`` pair of the raw bound strings (``None`` when a
    bound is omitted). Resolve the split against a row count with ``_split_slice_indices``.
    """
    if split is None:
        return split, None
    match = _SPLIT_SLICE_RE.match(split)
    if not match:
        return split, None
    return match.group(1), (match.group(2), match.group(3))


def _split_slice_indices(split: str, base_split: str, num_rows: int) -> range:
    """Row indices selected by the slice in ``split`` out of ``num_rows`` rows.

    Bounds are resolved by ``datasets.ReadInstruction`` so units, rounding and
    range checks match ``load_dataset(..., split=split)``.
    """
    (instruction,) = ReadInstruction.from_spec(split).to_absolute({base_split: num_rows})
    return range(instruction.from_, instruction.to)


def _load_openai_messages(
    path_or_dataset_id: Union[str, Sequence[str]],
    split: str | None = None,
    name: str | None = None,
    shuffle_seed: int | None = None,
    skip_invalid_samples: bool = False,
):
    """Load OpenAI chat messages datasets from HF or local JSON/JSONL files.

    For HF repo IDs, we delegate to datasets.load_dataset.  When *split*
    is provided, the full base split is loaded and shuffled *before* any
    slice (e.g. ``[1024:]``) is applied so that train/val splits sample
    from a consistent random order.  When *split* is ``None`` it is passed
    through to ``load_dataset`` as-is (no default override).

    For local files, we manually parse JSONL/JSON to avoid pyarrow type
    inference issues (e.g., heterogeneous field types under `tools`).  A
    slice in *split* is applied to the parsed rows in file order.

    Args:
        path_or_dataset_id: HF dataset ID or local file path(s).
        split: Dataset split to load (e.g., "train", "train[1024:]").
        name: Dataset configuration/subset name
        shuffle_seed: Random seed for shuffling HF datasets before slicing.
            Set to ``None`` to disable shuffling.
        skip_invalid_samples: If ``True``, skip malformed JSONL lines for local
            files instead of failing fast.
    """
    if isinstance(path_or_dataset_id, str) and _is_hf_repo_id(path_or_dataset_id):
        base_split, sl = _parse_split_slice(split)

        dataset = load_dataset(
            path_or_dataset_id,
            name=name,
            split=base_split,
            streaming=False,
            verification_mode=VerificationMode.NO_CHECKS,
        )
        if shuffle_seed is not None:
            dataset = dataset.shuffle(seed=shuffle_seed)

        if sl is not None:
            assert split is not None and base_split is not None
            # A named split returns a single dataset, never a mapping of splits.
            assert not isinstance(dataset, DatasetDict)
            dataset = dataset.select(_split_slice_indices(split, base_split, len(dataset)))

        return dataset

    # Handle local directories and Parquet files via load_dataset.
    # This covers pre-filtered cached datasets saved as Parquet.
    if isinstance(path_or_dataset_id, str):
        p = Path(path_or_dataset_id)
        is_parquet_file = p.is_file() and p.suffix.lower() == ".parquet"
        is_dataset_dir = p.is_dir() and any(p.glob("*.parquet"))

        if is_parquet_file or is_dataset_dir:
            logging.getLogger(__name__).info("Loading local dataset from %s via load_dataset", path_or_dataset_id)
            base_split, sl = _parse_split_slice(split)

            load_path = str(p.parent) if is_parquet_file else str(p)
            # Cached Parquet datasets (from prefilter_dataset.py) are saved as a single
            # split. Default to "train" when split is unspecified or was stripped to
            # extract a slice (e.g. "train[:128]" → base_split="train", sl=(None, "128")).
            dataset = load_dataset(
                load_path,
                name=name,
                split=base_split or "train",
                data_files=p.name if is_parquet_file else None,
                verification_mode=VerificationMode.NO_CHECKS,
            )

            if shuffle_seed is not None:
                dataset = dataset.shuffle(seed=shuffle_seed)
            if sl is not None:
                assert split is not None and base_split is not None
                dataset = dataset.select(_split_slice_indices(split, base_split, len(dataset)))
            return dataset

    # Fall back to manual JSON/JSONL parsing for local files.
    files = list(_as_iter(path_or_dataset_id))
    if not files:
        raise RuntimeError("No data files provided")

    rows: List[Dict[str, Any]] = []

    def _read_file(fp: str) -> None:
        p = Path(fp)
        if not p.exists():
            raise FileNotFoundError(f"File not found: {fp}")
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in {".jsonl", ".ndjson"}:
            skipped_lines = 0
            for line in text.split("\n"):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    if not skip_invalid_samples:
                        raise
                    skipped_lines += 1
            if skipped_lines:
                logging.getLogger(__name__).warning(
                    "Skipped %d malformed JSONL line(s) from %s (skip_invalid_samples=True)",
                    skipped_lines,
                    fp,
                )
        else:
            obj = json.loads(text)
            if isinstance(obj, list):
                rows.extend(obj)
            else:
                rows.append(obj)

    for f in files:
        _read_file(f)

    # Honor a split slice such as ``train[:1024]`` like the HF and Parquet
    # branches do. Local rows are not shuffled, so the slice is in file order.
    base_split, sl = _parse_split_slice(split)
    if sl is not None:
        assert split is not None and base_split is not None
        rows = [rows[i] for i in _split_slice_indices(split, base_split, len(rows))]
    elif split is not None and "[" in split:
        # Returning every row here would silently turn a validation slice into
        # the whole file, so reject slice syntax that cannot be applied.
        raise ValueError(
            f"Unsupported split slice {split!r} for local JSON/JSONL files; use e.g. "
            "'train[:1024]', 'train[-500:]' or 'train[:95%]'"
        )

    return rows


def _normalize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Ensure messages list is valid and content fields are strings for system/user/assistant.

    - Keeps tool_calling fields if present (e.g., tool calls in assistant messages, tool role messages).
    - If content is a list of parts, only keep text parts.
    - Drops null and empty ``tool_calls``: Arrow-backed rows (HF, Parquet) carry the key on every message, and some
      inference servers return an empty list on every reply.
    """

    def _normalize_content(value: Any) -> str:
        if isinstance(value, list):
            return " ".join(part["text"] for part in value if isinstance(part, dict) and "text" in part)
        if value is None:
            return ""
        return str(value)

    def _normalize_tool_calls(tool_calls: Any) -> List[Dict[str, Any]]:
        if not isinstance(tool_calls, list):
            raise ValueError("assistant message `tool_calls` must be a list")

        normalized_tool_calls: List[Dict[str, Any]] = []
        for idx, tool_call in enumerate(tool_calls):
            if not isinstance(tool_call, dict):
                raise ValueError(f"assistant message `tool_calls[{idx}]` must be a dict")

            tool_call_id = tool_call.get("id")
            if tool_call_id is None or tool_call_id == "":
                tool_call_id = f"call_{idx}"
            elif not isinstance(tool_call_id, str):
                raise ValueError(f"assistant message `tool_calls[{idx}].id` must be a string when provided")

            tool_call_type = tool_call.get("type")
            if tool_call_type is None or tool_call_type == "":
                tool_call_type = "function"
            elif not isinstance(tool_call_type, str):
                raise ValueError(f"assistant message `tool_calls[{idx}].type` must be a string when provided")

            function = tool_call.get("function")
            if not isinstance(function, dict):
                raise ValueError(f"assistant message `tool_calls[{idx}].function` must be a dict")

            function_name = function.get("name")
            if not isinstance(function_name, str) or not function_name:
                raise ValueError(f"assistant message `tool_calls[{idx}].function.name` must be a non-empty string")

            function_arguments = function.get("arguments")
            if function_arguments is None:
                raise ValueError(f"assistant message `tool_calls[{idx}].function.arguments` is required")

            normalized_function = dict(function)
            if not isinstance(function_arguments, str):
                arguments_json = json.dumps(function_arguments, ensure_ascii=False)
                # The tokenizer rejects lone surrogates, so keep those as JSON escapes.
                normalized_function["arguments"] = arguments_json.encode("utf-8", "backslashreplace").decode("utf-8")

            normalized_tool_call = dict(tool_call)
            normalized_tool_call["id"] = tool_call_id
            normalized_tool_call["type"] = tool_call_type
            normalized_tool_call["function"] = normalized_function
            normalized_tool_calls.append(normalized_tool_call)

        return normalized_tool_calls

    norm: List[Dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        out = dict(m)
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"Unsupported role in messages: {role}")

        out["content"] = _normalize_content(m.get("content"))
        if out.get("tool_calls") in (None, []):
            # Chat templates may test `'tool_calls' in message`, so remove the key for every role.
            out.pop("tool_calls", None)

        if role == "assistant":
            if "reasoning_content" in m:
                reasoning_content = m.get("reasoning_content")
                if reasoning_content is None:
                    out["reasoning_content"] = ""
                else:
                    if not isinstance(reasoning_content, str):
                        raise ValueError("assistant message `reasoning_content` must be a string when provided")
                    out["reasoning_content"] = reasoning_content
            if "tool_calls" in out:
                out["tool_calls"] = _normalize_tool_calls(m.get("tool_calls"))

        if role == "tool":
            tool_call_id = m.get("tool_call_id")
            if not isinstance(tool_call_id, str) or not tool_call_id:
                raise ValueError("tool message `tool_call_id` must be a non-empty string")

        norm.append(out)
    return norm


# ShareGPT ``from`` role -> OpenAI ``role``. Covers the plain-chat roles that
# datasets such as PerfectBlend ship under a ``conversations`` column. Tool-call
# agent traces (``function_call`` / ``observation`` / ``tool_call``) are out of
# scope here -- use the agent SFT dataset (``make_agent_chat_dataset``) for those.
_SHAREGPT_ROLE_MAP = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "chatgpt": "assistant",
    "model": "assistant",
    "bot": "assistant",
}


def _conversations_to_messages(conversations: Any) -> List[Dict[str, Any]]:
    """Convert a ShareGPT ``conversations`` list to OpenAI ``messages``.

    ShareGPT-style rows store turns as ``{"from": <role>, "value": <text>}`` under
    a ``conversations`` column instead of OpenAI ``{"role", "content"}`` under
    ``messages``. Map the common plain-chat roles so such datasets load without a
    manual rename. Raises on an unsupported role rather than guessing.
    """
    if not isinstance(conversations, list):
        raise ValueError(f"`conversations` must be a list of turns, got {type(conversations).__name__}")
    messages: List[Dict[str, Any]] = []
    for turn in conversations:
        if not isinstance(turn, dict):
            raise ValueError(f"Each `conversations` turn must be a dict, got {type(turn).__name__}")
        src_role = turn.get("from", turn.get("role"))
        role = _SHAREGPT_ROLE_MAP.get(src_role)
        if role is None:
            raise ValueError(
                f"Unsupported ShareGPT role {src_role!r} in `conversations`. Supported plain-chat "
                f"roles: {sorted(_SHAREGPT_ROLE_MAP)}. For tool-calling traces use the agent SFT "
                "dataset (make_agent_chat_dataset)."
            )
        messages.append({"role": role, "content": turn.get("value", turn.get("content", ""))})
    return messages


@dataclass
class ChatDatasetConfig:
    """Construction-time configuration for :class:`ChatDataset` (tokenizer is a build arg)."""

    accepts_tokenizer: ClassVar[bool] = True

    path_or_dataset_id: str | Sequence[str]
    """HF dataset id, local JSON/JSONL path(s), Parquet file, or Parquet directory."""
    split: str | None = None
    """Dataset split or slice (e.g. ``train``, ``train[1024:]``)."""
    name: str | None = None
    """Optional Hub subset / config name."""
    seq_length: int | None = None
    """Maximum sequence length for padding and truncation in formatting."""
    padding: str | bool = "do_not_pad"
    """Padding mode for ``format_chat_template``."""
    truncation: str | bool = "do_not_truncate"
    """Truncation mode for ``format_chat_template``."""
    start_of_turn_token: str | None = None
    """Optional token marking assistant turns for answer-only loss."""
    chat_template: str | None = None
    """Optional Jinja template string overriding ``tokenizer.chat_template``."""
    shuffle_seed: int | None = None
    """If set, shuffles Hub/Parquet data before applying a split slice."""
    mask_reasoning_content: bool = False
    """If ``True``, exclude rendered reasoning traces from the loss mask."""
    mask_history: bool = False
    """If ``True``, supervise only the final assistant turn."""
    unshifted: bool = False
    """Passed through to ``format_chat_template``."""
    skip_invalid_samples: bool = False
    """If ``True``, skip malformed JSONL lines when reading local files."""
    mask_generation_prompt: bool = False
    """If ``True``, exclude the template-supplied prefix of each assistant turn (role header and any
    empty reasoning block such as ``<think></think>``) from the loss mask."""
    chat_template_kwargs: dict[str, Any] | None = None
    """Extra chat template variables (e.g. ``{enable_thinking: false}``) for every render."""
    channel_key: str | None = None
    """Optional column name holding per-sample string channel labels for channel loss tracking."""
    default_channel: str = "default"
    """Fallback channel name when ``channel_key`` is enabled and a row omits or leaves it blank."""

    def build(self, *, tokenizer: "PreTrainedTokenizerBase | None") -> "ChatDataset":
        """Build a :class:`ChatDataset` from this :class:`ChatDatasetConfig` and a runtime tokenizer."""
        return ChatDataset(
            path_or_dataset_id=self.path_or_dataset_id,
            tokenizer=tokenizer,
            split=self.split,
            name=self.name,
            seq_length=self.seq_length,
            padding=self.padding,
            truncation=self.truncation,
            start_of_turn_token=self.start_of_turn_token,
            chat_template=self.chat_template,
            chat_template_kwargs=self.chat_template_kwargs,
            shuffle_seed=self.shuffle_seed,
            mask_reasoning_content=self.mask_reasoning_content,
            mask_generation_prompt=self.mask_generation_prompt,
            mask_history=self.mask_history,
            unshifted=self.unshifted,
            skip_invalid_samples=self.skip_invalid_samples,
            channel_key=self.channel_key,
            default_channel=self.default_channel,
        )


class ChatDataset(Dataset):
    """Dataset for OpenAI-format tool-calling chat transcripts.

    Each row should contain a `messages` list in OpenAI chat format (`role` /
    `content`), potentially including tool calls and tool responses. Rows that
    instead carry a ShareGPT `conversations` list (`from` / `value`, as used by
    PerfectBlend and similar) are auto-converted, so no manual column rename is
    needed. The conversation is formatted via the tokenizer's chat template to
    produce `input_ids`, `labels`, and `attention_mask` suitable for SFT.
    """

    channel_key: str | None = None
    default_channel: str = "default"
    channel_names: tuple[str, ...] | None = None
    channel_to_id: dict[str, int] | None = None

    def __init__(
        self,
        path_or_dataset_id: Union[str, Sequence[str]],
        tokenizer,
        *,
        split: str | None = None,
        name: str | None = None,
        seq_length: int | None = None,
        padding: Union[str, bool] = "do_not_pad",
        truncation: Union[str, bool] = "do_not_truncate",
        start_of_turn_token: str | None = None,
        chat_template: str | None = None,
        shuffle_seed: int | None = None,
        mask_reasoning_content: bool = False,
        mask_history: bool = False,
        unshifted: bool = False,
        skip_invalid_samples: bool = False,
        mask_generation_prompt: bool = False,
        chat_template_kwargs: dict[str, Any] | None = None,
        channel_key: str | None = None,
        default_channel: str = "default",
    ) -> None:
        """Load OpenAI-format chat rows and tokenize via the chat template.

        Args:
            path_or_dataset_id: Hugging Face dataset id, local JSON/JSONL path(s), Parquet file, or Parquet directory.
            tokenizer: Tokenizer with chat template support (required).
            split: Dataset split or slice (e.g. ``train``, ``train[1024:]``).
            name: Optional Hub subset / config name.
            seq_length: Maximum sequence length for padding and truncation in formatting.
            padding: Padding mode for ``format_chat_template``.
            truncation: Truncation mode for ``format_chat_template``.
            start_of_turn_token: Optional token marking assistant turns for answer-only loss.
            chat_template: Optional Jinja template string overriding ``tokenizer.chat_template``.
            shuffle_seed: If set, shuffles Hub/Parquet data before applying a split slice.
            mask_reasoning_content: If ``True``, exclude rendered reasoning traces from the loss mask.
            mask_history: If ``True``, supervise only the FINAL assistant turn and treat all
                earlier turns as (clean) prompt context. Multi-turn conversations otherwise
                supervise every assistant turn, yielding a gappy loss_mask; downstream
                consumers that require a single contiguous supervised suffix (e.g. the
                block-diffusion response window, matching Google's prompt+single-response
                data model) need this. No-op for single-turn data.
            unshifted: Passed through to ``format_chat_template``.
            skip_invalid_samples: If ``True``, skip malformed JSONL lines when reading local files (warning logs
                include skip counts). If ``False``, a bad line raises. Does not skip invalid structured rows after
                load; those still raise when a sample is accessed.
            mask_generation_prompt: If ``True``, exclude from the loss the tokens of each assistant turn that
                the chat template's generation prompt supplies at inference: the role header and any
                template-inserted empty reasoning block (for example the ``<think></think>`` Nemotron
                templates emit for non-thinking turns). The model never generates those tokens, so
                supervising them only reinforces template boilerplate. Detected per template by rendering
                the generation prompt, so no tag strings are hardcoded. Only a generation prompt the
                template appends to the unchanged conversation prefix, and that the rendered turn
                reproduces in full, is removed; anything else leaves the turn supervised.
            chat_template_kwargs: Extra chat template variables (for example ``{"enable_thinking": False}``
                or DeepSeek-V4.1's ``{"thinking_mode": "thinking"}``), passed to every render, including the
                ones that build the loss masks. Names the formatting code sets itself, such as ``tools`` or
                ``add_generation_prompt``, are rejected.

        Raises:
            TypeError: If ``chat_template_kwargs`` is not a mapping.
            ValueError: If ``tokenizer`` is missing or has no chat template, or if ``chat_template_kwargs``
                names an argument the formatting code sets itself.
        """
        if tokenizer is None:
            raise ValueError("Tokenizer is required")
        chat_template_kwargs = _validate_chat_template_kwargs(chat_template_kwargs)

        # Enforce chat-template availability for tool-calling data
        if chat_template is not None:
            tokenizer.chat_template = _resolve_chat_template(chat_template)

        if not _has_chat_template(tokenizer):
            raise ValueError("ChatDataset requires a tokenizer with chat template support.")

        self.tokenizer = tokenizer
        self.seq_length = seq_length
        self.padding = padding
        self.truncation = truncation
        self.start_of_turn_token = start_of_turn_token
        self.mask_reasoning_content = mask_reasoning_content
        self.mask_generation_prompt = mask_generation_prompt
        self.chat_template_kwargs = chat_template_kwargs
        self.mask_history = mask_history
        self.unshifted = unshifted
        self.skip_invalid_samples = skip_invalid_samples
        self.channel_key = channel_key
        self.default_channel = default_channel

        self.dataset = _load_openai_messages(
            path_or_dataset_id,
            split=split,
            name=name,
            shuffle_seed=shuffle_seed,
            skip_invalid_samples=skip_invalid_samples,
        )

        self.channel_names: tuple[str, ...] | None = None
        self.channel_to_id: dict[str, int] | None = None
        if self.channel_key is not None:
            self.channel_names, self.channel_to_id = extract_channel_vocabulary(
                self.dataset,
                channel_key=self.channel_key,
                default_channel=self.default_channel,
            )

        # Ensure pad token presence for downstream padding
        eos_token_id = getattr(self.tokenizer, "eos_token_id", 0)
        self.pad_token_id = _add_pad_token(self.tokenizer)
        if self.pad_token_id is None:
            self.pad_token_id = eos_token_id

    def _row_channel_id(self, row: Mapping[str, Any]) -> int | None:
        """Resolve a row's integer channel ID when ``channel_key`` is configured."""
        if self.channel_key is None or self.channel_to_id is None:
            return None
        name = normalize_channel_name(row.get(self.channel_key), self.default_channel)
        return self.channel_to_id[name]

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> TokenizedSample:
        row = self.dataset[idx]
        messages = row.get("messages")
        if messages is None and row.get("conversations") is not None:
            # ShareGPT layout (PerfectBlend etc.): convert {from, value} turns to
            # OpenAI {role, content} so no manual column rename is needed.
            messages = _conversations_to_messages(row["conversations"])
        if not isinstance(messages, list):
            raise ValueError(
                "Each sample must contain a `messages` list (OpenAI format) or a `conversations` list (ShareGPT format)"
            )

        normalized = _normalize_messages(messages)
        tools = row.get("tools")
        if isinstance(tools, str):
            # JSONL-stored datasets often serialize the `tools` field as a JSON
            # string. Parse it so the chat template receives the tool defs;
            # silently dropping them would leave the assistant tool_calls
            # without a matching schema and corrupt the training signal.
            try:
                tools = json.loads(tools)
            except json.JSONDecodeError as e:
                raise ValueError(f"`tools` is a string but not valid JSON: {e}") from e
        if tools is not None and not isinstance(tools, list):
            raise ValueError(f"`tools` must be a list or JSON-encoded list, got {type(tools).__name__}")
        if isinstance(tools, list) and len(tools) == 0:
            tools = None

        eos_token_id = getattr(self.tokenizer, "eos_token_id", 0)
        sample = format_chat_template(
            self.tokenizer,
            normalized,
            eos_token_id,
            self.pad_token_id,
            seq_length=self.seq_length,
            padding=self.padding,
            truncation=self.truncation,
            tools=tools,
            mask_reasoning_content=self.mask_reasoning_content,
            # Restrict to the final turn inside format_chat_template, before the reasoning
            # hole is cut: a post-hoc last-run collapse would mistake that hole for a turn
            # boundary and drop the start of the final turn.
            train_on_last_turn_only=self.mask_history,
            unshifted=self.unshifted,
            mask_generation_prompt=self.mask_generation_prompt,
            chat_template_kwargs=self.chat_template_kwargs,
        )
        result: TokenizedSample = {**sample}
        channel_id = self._row_channel_id(row)
        if channel_id is not None:
            result["channel_id"] = channel_id
        return result
