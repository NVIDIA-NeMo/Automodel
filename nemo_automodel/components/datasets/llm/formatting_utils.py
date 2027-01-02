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

import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Union

import torch

logger = logging.getLogger(__name__)


def resolve_chat_template_string(
    chat_template: str | dict[str, str] | None, *, tools: list[dict] | None = None
) -> str | None:
    """Select one template for both rendering and supervision inspection.

    Named templates use HF's tool-use preference when tools are supplied,
    otherwise ``default`` or the first named template. An empty mapping has no
    template. This does not interpret template strings as filesystem paths.
    """
    if isinstance(chat_template, dict):
        if tools is not None and "tool_use" in chat_template:
            return chat_template["tool_use"]
        return chat_template.get("default", next(iter(chat_template.values()), None))
    return chat_template


def _resolve_chat_template(chat_template: str | None) -> str | None:
    """Resolve a chat template string that may be a file path.

    A string containing Jinja markers (``{%`` or ``{{``) is returned as a literal
    template. Otherwise it must name an existing file that holds one: a template
    file, or a tokenizer JSON whose ``chat_template`` field is a template string.

    Args:
        chat_template: A Jinja template string or path to a template file.

    Returns:
        The resolved template string, or ``None`` when the input is ``None``.

    Raises:
        ValueError: If *chat_template* is neither a Jinja template nor a file
            holding one. Using text without Jinja markers as the template would
            render every sample as that text, leaving nothing supervised.
    """
    if chat_template is None:
        return None

    if "{%" in chat_template or "{{" in chat_template:
        return chat_template

    p = Path(chat_template)
    if not p.exists():
        raise ValueError(
            f"chat_template {chat_template!r} is neither an existing file nor a Jinja template; "
            "relative paths resolve against the working directory."
        )
    content = p.read_text(encoding="utf-8")
    try:
        content = json.loads(content)["chat_template"]
    except (json.JSONDecodeError, KeyError, TypeError):
        pass
    if not isinstance(content, str) or ("{%" not in content and "{{" not in content):
        raise ValueError(
            f"chat_template file {chat_template!r} holds no Jinja template; a tokenizer JSON needs a "
            "chat_template string field."
        )
    return content


if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase

GENERATION_REGEX = re.compile(r"\{%-?\s+generation\s+-?%\}")

# apply_chat_template's own parameters, the names its Jinja render binds itself (messages), and
# _tokenize_chat's seq_length: a chat template kwarg with one of these names would collide with
# the formatting code's own argument or silently change the render (continue_final_message).
_RESERVED_CHAT_TEMPLATE_KWARGS = frozenset(
    {
        "add_generation_prompt",
        "chat_template",
        "continue_final_message",
        "conversation",
        "documents",
        "max_length",
        "messages",
        "padding",
        "return_assistant_tokens_mask",
        "return_dict",
        "return_tensors",
        "seq_length",
        "tokenize",
        "tokenizer_kwargs",
        "tools",
        "truncation",
    }
)


def _validate_chat_template_kwargs(chat_template_kwargs: dict[str, Any] | None) -> dict[str, Any]:
    """Return a copy of ``chat_template_kwargs`` (``{}`` for ``None``) after checking it can be forwarded.

    Raises:
        TypeError: If ``chat_template_kwargs`` is not a mapping.
        ValueError: If it names an argument the formatting code or ``apply_chat_template`` sets itself.
    """
    if chat_template_kwargs is None:
        return {}
    if not isinstance(chat_template_kwargs, dict):
        raise TypeError(f"chat_template_kwargs must be a mapping, got {type(chat_template_kwargs).__name__}")
    reserved = sorted(_RESERVED_CHAT_TEMPLATE_KWARGS.intersection(chat_template_kwargs))
    if reserved:
        raise ValueError(
            f"chat_template_kwargs may not set {', '.join(reserved)}: the formatting code or "
            "apply_chat_template sets these itself."
        )
    return dict(chat_template_kwargs)


def _tokenize_chat(
    tokenizer: "PreTrainedTokenizer",
    messages: List[Dict[str, Any]],
    *,
    tools: List[Dict] | None = None,
    truncation: Union[str, bool] = "do_not_truncate",
    seq_length: int | None = None,
    **template_kwargs: Any,
) -> List[int]:
    """Tokenize chat messages without padding and return input ids.

    ``template_kwargs`` (for example ``add_generation_prompt`` or
    ``enable_thinking``) are forwarded to ``apply_chat_template`` as given, so the
    default path calls the tokenizer exactly as before.
    """
    tokenized_chat = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=False,
        padding=False,
        truncation=truncation,
        max_length=seq_length,
        **template_kwargs,
    )
    return tokenized_chat.get("input_ids", [])


def _tokenized_chat_length(
    tokenizer: "PreTrainedTokenizer",
    messages: List[Dict[str, str]],
    *,
    tools: List[Dict] | None = None,
    truncation: Union[str, bool] = "do_not_truncate",
    seq_length: int | None = None,
) -> int:
    """Return the tokenized chat length for a message prefix without padding."""
    return len(_tokenize_chat(tokenizer, messages, tools=tools, truncation=truncation, seq_length=seq_length))


def _maybe_shift_mask_for_left_padding(
    mask: List[int],
    tokenizer: "PreTrainedTokenizer",
    attention_mask: List[int] | None,
) -> List[int]:
    """Shift a token-level mask right when the tokenizer uses left padding.

    ``_build_multiturn_assistant_mask`` and ``_build_reasoning_mask`` compute
    span indices from **unpadded** (left-aligned) tokenizations.  When the
    tokenizer pads on the left, actual content is right-aligned in
    ``input_ids``, so the mask must be shifted right by the padding offset to
    keep positions aligned.

    For right-padding tokenizers (the majority) this is a no-op.
    """
    if getattr(tokenizer, "padding_side", "right") != "left":
        return mask
    if attention_mask is None:
        return mask
    pad_len = len(mask) - sum(attention_mask)
    if pad_len <= 0:
        return mask
    return [0] * pad_len + mask[: len(mask) - pad_len]


def _is_consistent_render_prefix(
    prefix_ids: "list[int]", reference_ids: "list[int]", *, trailing_token_id: "int | None" = None
) -> bool:
    """Check that a prefix render matches the start of the full-conversation render.

    Locating spans by prefix lengths is only correct when
    ``render(messages[:k])`` reproduces the first tokens of ``render(messages)``.
    The comparison is exact unless a multi-token prefix ends with a known
    standalone terminator that is replaced when the next message is appended.
    """
    if len(prefix_ids) > len(reference_ids):
        return False
    if prefix_ids == reference_ids[: len(prefix_ids)]:
        return True
    return (
        len(prefix_ids) > 1
        and trailing_token_id is not None
        and prefix_ids[-1] == trailing_token_id
        and prefix_ids[:-1] == reference_ids[: len(prefix_ids) - 1]
    )


def _build_multiturn_assistant_mask(
    tokenizer: "PreTrainedTokenizer",
    formatted_text: List[Dict[str, Any]],
    input_ids: List[int],
    *,
    tools: List[Dict] | None = None,
    truncation: Union[str, bool] = "do_not_truncate",
    seq_length: int | None = None,
    unpadded_full_ids: "list[int] | None" = None,
    prefix_cache: "dict[int, list[int]] | None" = None,
    template_kwargs: dict[str, Any] | None = None,
) -> List[int]:
    """Build a fallback loss mask that supervises every assistant turn.

    Each assistant span is located by tokenizing the conversation prefixes
    before and after the turn, which is O(turns) ``apply_chat_template`` calls.
    Two reductions keep that from re-doing work:

    - ``unpadded_full_ids`` is the caller's already-known unpadded tokenization
      of the whole conversation. When the dialogue ends on an assistant turn
      its closing boundary is the full conversation, so passing it skips
      re-tokenizing the entire prefix (the single most expensive call in the
      loop). When omitted, the full conversation is tokenized once here.
    - Each prefix length is memoized so a boundary shared by adjacent turns (a
      turn's end and the next turn's start) is tokenized at most once. When the
      caller passes a ``prefix_cache`` dict (``k`` -> ids of
      ``formatted_text[:k]``) the rendered ids are kept in it as well, so
      :func:`_build_generation_prompt_mask` can reuse these renders instead of
      repeating them; without one only the lengths are retained, since holding
      every prefix render would cost O(turns x sequence length) per sample.

    Every tokenized prefix is validated against ``unpadded_full_ids`` (see
    :func:`_is_consistent_render_prefix`). A known trailing EOS may differ when
    the prefix is rendered alone; a replaced EOS does not count toward the
    boundary. Any other mismatch raises :class:`ValueError` because prefix
    arithmetic cannot place the spans safely.

    ``template_kwargs`` (chat template arguments) apply to every render.
    """
    assistant_mask = [0] * len(input_ids)
    found_assistant = False
    render_kwargs = dict(tools=tools, truncation=truncation, seq_length=seq_length, **(template_kwargs or {}))

    if unpadded_full_ids is None:
        unpadded_full_ids = _tokenize_chat(tokenizer, formatted_text, **render_kwargs)
    length_cache: Dict[int, int] = {len(formatted_text): len(unpadded_full_ids)}

    def prefix_length(k: int) -> int:
        if k not in length_cache:
            prefix_ids = _tokenize_chat(tokenizer, formatted_text[:k], **render_kwargs)
            if not _is_consistent_render_prefix(
                prefix_ids, unpadded_full_ids, trailing_token_id=getattr(tokenizer, "eos_token_id", None)
            ):
                raise ValueError(
                    f"Cannot build an answer-only loss mask from conversation prefixes: rendering "
                    f"the first {k} message(s) alone does not reproduce a prefix of the fully "
                    f"rendered conversation. The chat template rewrites earlier turns based on "
                    f"later ones (for example, Qwen3's template drops <think> blocks from "
                    f"assistant turns that precede the last user turn), so prefix-length "
                    f"arithmetic would mislabel supervised tokens. Provide a chat template that "
                    f"wraps assistant turns in {{% generation %}}...{{% endgeneration %}} so the "
                    f"tokenizer returns the assistant mask directly."
                )
            prefix_len = len(prefix_ids)
            if prefix_ids != unpadded_full_ids[:prefix_len]:
                prefix_len -= 1  # The only accepted mismatch is a replaced standalone EOS.
            length_cache[k] = prefix_len
            if prefix_cache is not None:
                prefix_cache[k] = prefix_ids
        return length_cache[k]

    for idx, message in enumerate(formatted_text):
        if message["role"] != "assistant":
            continue

        found_assistant = True
        start = prefix_length(idx)
        end = prefix_length(idx + 1)
        for pos in range(min(start, len(assistant_mask)), min(end, len(assistant_mask))):
            assistant_mask[pos] = 1

    if not found_assistant:
        raise AssertionError("At least one assistant message is required when answer_only_loss_mask=True")

    return assistant_mask


def _masked_reasoning_message(message: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of a message with reasoning_content removed."""
    masked = dict(message)
    masked["reasoning_content"] = ""
    return masked


def _truncation_window_offset(
    tokenizer: "PreTrainedTokenizer", unpadded_full_ids: list[int], reference_full_ids: list[int], what: str
) -> int:
    """Return where the retained (truncated) tokens start inside the untruncated render.

    The retained window must be a contiguous prefix (right truncation) or suffix
    (left truncation) of ``reference_full_ids``. A short window can match both
    ends of a render that starts and ends with the same tokens, so the side the
    tokenizer actually truncates on (``tokenizer.truncation_side``) is tried first.
    """
    prefix_offset, suffix_offset = 0, len(reference_full_ids) - len(unpadded_full_ids)
    candidates = [prefix_offset, suffix_offset]
    if getattr(tokenizer, "truncation_side", "right") == "left":
        candidates.reverse()
    for offset in candidates:
        if unpadded_full_ids == reference_full_ids[offset : offset + len(unpadded_full_ids)]:
            return offset
    raise ValueError(
        f"Cannot mask {what} after truncation because the retained tokens are not a contiguous "
        "prefix or suffix of the untruncated conversation render."
    )


def _common_prefix_length(left: list[int], right: list[int]) -> int:
    """Return the number of leading elements ``left`` and ``right`` share."""
    n = 0
    for a, b in zip(left, right):
        if a != b:
            break
        n += 1
    return n


def _find_reasoning_span(full_segment: List[int], masked_segment: List[int]) -> tuple[int, int] | None:
    """Locate the contiguous token span attributable to reasoning content."""
    prefix_len = _common_prefix_length(full_segment, masked_segment)

    suffix_len = 0
    max_suffix = min(len(full_segment) - prefix_len, len(masked_segment) - prefix_len)
    while suffix_len < max_suffix and full_segment[-(suffix_len + 1)] == masked_segment[-(suffix_len + 1)]:
        suffix_len += 1

    reasoning_start = prefix_len
    reasoning_end = len(full_segment) - suffix_len
    if reasoning_end <= reasoning_start:
        return None

    return reasoning_start, reasoning_end


def _build_reasoning_mask(
    tokenizer: "PreTrainedTokenizer",
    formatted_text: List[Dict[str, Any]],
    input_ids: List[int],
    *,
    tools: List[Dict] | None = None,
    truncation: Union[str, bool] = "do_not_truncate",
    seq_length: int | None = None,
    unpadded_full_ids: "list[int] | None" = None,
    template_kwargs: dict[str, Any] | None = None,
) -> List[int]:
    """Build a token mask for reasoning_content spans inside assistant turns.

    Each span is isolated by comparing the full conversation render with a
    second full render where only that message's ``reasoning_content`` is
    cleared. This remains correct when the template rewrites earlier turns
    based on later messages. If clearing the field does not change the render,
    that turn's reasoning is not present and no tokens need to be masked.
    ``template_kwargs`` (chat template arguments) apply to every render.
    """
    reasoning_mask = [0] * len(input_ids)
    render_kwargs = dict(tools=tools, truncation=truncation, seq_length=seq_length, **(template_kwargs or {}))
    untruncated_kwargs = {**render_kwargs, "truncation": False, "seq_length": None}

    if unpadded_full_ids is None:
        unpadded_full_ids = _tokenize_chat(tokenizer, formatted_text, **render_kwargs)

    # Truncation only changes the render when it actually cut something; a sample
    # that fits keeps identical truncated and untruncated renders.
    truncation_enabled = truncation not in (False, None, "do_not_truncate") and (
        seq_length is None or len(unpadded_full_ids) >= seq_length
    )
    reference_full_ids = unpadded_full_ids
    reference_offset = 0
    if truncation_enabled:
        reference_full_ids = _tokenize_chat(tokenizer, formatted_text, **untruncated_kwargs)
        reference_offset = _truncation_window_offset(
            tokenizer, unpadded_full_ids, reference_full_ids, "reasoning_content"
        )

    for idx, message in enumerate(formatted_text):
        if message.get("role") != "assistant" or not message.get("reasoning_content"):
            continue

        masked_messages = formatted_text[:idx] + [_masked_reasoning_message(message)] + formatted_text[idx + 1 :]
        masked_ids = _tokenize_chat(
            tokenizer, masked_messages, **(untruncated_kwargs if truncation_enabled else render_kwargs)
        )

        span = _find_reasoning_span(reference_full_ids, masked_ids)
        if span is None:
            logger.warning(
                "Could not isolate reasoning_content tokens for assistant message %s. The chat template may not "
                "render that field, or it may not render it in a distinct block.",
                idx,
            )
            continue

        reasoning_start, reasoning_end = span
        reasoning_start = max(0, reasoning_start - reference_offset)
        reasoning_end = min(len(unpadded_full_ids), reasoning_end - reference_offset)
        for pos in range(reasoning_start, reasoning_end):
            reasoning_mask[pos] = 1

    return reasoning_mask


_warned_generation_prompt: set[str] = set()


def _appended_generation_prompt_length(base_ids: list[int], generation_ids: list[int], turn: list[int]) -> int:
    """Return how many leading tokens of ``turn`` a generation prompt render supplies, or ``0``.

    ``base_ids`` is the conversation prefix rendered plain, ``generation_ids``
    the same prefix rendered with ``add_generation_prompt=True`` and ``turn``
    the tokens the full render has after ``base_ids``. The prompt counts only
    when the prompt render is the plain render plus an appended block and the
    turn opens with that whole block: the block is then exactly what the
    template emits at inference with no assistant message present, so it holds
    no token of the message. A prompt render that rewrites the prefix, or a
    turn that reproduces the block only partly, proves nothing and gives ``0``
    (see :func:`_build_generation_prompt_mask` for why).
    """
    if not _is_consistent_render_prefix(base_ids, generation_ids):
        return 0
    block = generation_ids[len(base_ids) :]
    return len(block) if block and turn[: len(block)] == block else 0


def _build_generation_prompt_mask(
    tokenizer: "PreTrainedTokenizer",
    formatted_text: list[dict[str, Any]],
    input_ids: list[int],
    *,
    tools: list[dict] | None = None,
    truncation: str | bool = "do_not_truncate",
    seq_length: int | None = None,
    unpadded_full_ids: list[int] | None = None,
    prefix_cache: dict[int, list[int]] | None = None,
    template_kwargs: dict[str, Any] | None = None,
) -> list[int]:
    """Mark the tokens of each assistant turn that the generation prompt supplies.

    At inference the chat template, not the model, emits the assistant role
    header plus whatever it inserts ahead of the first generated token. For a
    turn without reasoning that is typically an empty reasoning block such as
    ``<think></think>`` (Nemotron), ``<think>\\n\\n</think>\\n\\n`` (Qwen3) or
    ``</think>`` (DeepSeek V3.1); for a thinking turn it may be an opening
    ``<think>\\n``. The model never produces these tokens, so supervising them
    only teaches template boilerplate, and an empty reasoning block also
    teaches an immediate ``<think>`` -> ``</think>`` transition.

    The span is located without knowing any tag string, from what a generation
    prompt is by definition: the tokens ``add_generation_prompt=True`` appends
    to the rendered conversation prefix. For every assistant turn,
    ``messages[:idx]`` is rendered plain and with the generation prompt; when
    the template reads ``enable_thinking``, the prompt is rendered in both
    modes (True and False), because the data alone cannot tell them apart: a
    thinking turn may carry its reasoning in ``reasoning_content`` or inline
    in ``content``. A template that never reads the variable renders one
    prompt, without the keyword (a backend without Jinja templates may reject
    it). A mode counts only when its prompt render appends a block to the
    unchanged plain render and the turn in the full render opens with that
    whole block (see :func:`_appended_generation_prompt_length`); the longest
    such block is marked. No token of the message is compared or inferred, so
    assistant content is never reached, and everything else fails closed:

    - a plain prefix render that is not an exact prefix of the full render
      (the template rewrites history as the conversation grows, or replaces
      its terminator) leaves the turn supervised, warned once per process;
    - a prompt render that rewrites the prefix instead of appending to it
      (Gemma 4 prepends a thinking system block, GLM 4.5 appends ``/nothink``
      to the user turn) is ignored, since its added tokens cannot be told
      from rendered history;
    - a turn that reproduces the appended block only partly (SmolLM3, or
      Qwen3-Thinking without reasoning text, render fewer tokens than the
      prompt emits) is left supervised. A partial match says nothing about
      where the template stops and the message starts, because a message
      token can equal the prompt token at the same position: Gemma 4's
      ``<|channel>thought\\n`` is generated in thinking mode but appended by
      the non-thinking prompt.

    Truncation is handled like :func:`_build_reasoning_mask`: spans are located
    in the untruncated render and mapped back through the retained window,
    which must be a contiguous prefix or suffix of it. A leading assistant turn
    whose template cannot render an empty conversation is left untouched
    (warned once per process); any other render error propagates. Positions
    are computed from unpadded (left-aligned) ids, like
    :func:`_build_multiturn_assistant_mask`, whose prefix renders are read
    from ``prefix_cache`` (nothing is written back). One or two extra
    ``apply_chat_template`` renders per assistant turn are the price, which is
    why this is opt-in.

    ``template_kwargs`` (chat template arguments) apply to every render. When they
    set ``enable_thinking``, the prompt is rendered only in that mode, since the
    data is then known to follow it.
    """
    generation_prompt_mask = [0] * len(input_ids)
    template_kwargs = template_kwargs or {}
    render_kwargs: dict[str, Any] = dict(tools=tools, truncation=truncation, seq_length=seq_length, **template_kwargs)

    if unpadded_full_ids is None:
        unpadded_full_ids = _tokenize_chat(tokenizer, formatted_text, **render_kwargs)
    if prefix_cache is None:
        prefix_cache = {}

    # Truncation only changes the render when it actually cut something; a sample
    # that fits keeps identical truncated and untruncated renders.
    truncation_enabled = truncation not in (False, None, "do_not_truncate") and (
        seq_length is None or len(unpadded_full_ids) >= seq_length
    )
    reference_full_ids = unpadded_full_ids
    reference_offset = 0
    if truncation_enabled:
        render_kwargs = {**render_kwargs, "truncation": False, "seq_length": None}
        reference_full_ids = _tokenize_chat(tokenizer, formatted_text, **render_kwargs)
        reference_offset = _truncation_window_offset(
            tokenizer, unpadded_full_ids, reference_full_ids, "the generation prompt"
        )
        # The shared cache holds truncated prefix renders; this builder needs untruncated ones.
        prefix_cache = {}

    # enable_thinking is a template variable: a template that never reads it renders the same
    # prompt in both modes, and a backend without Jinja templates may reject the keyword.
    template = getattr(tokenizer, "chat_template", None)
    template_text = " ".join(template.values()) if isinstance(template, dict) else str(template or "")
    probe_thinking_modes = "enable_thinking" in template_text and "enable_thinking" not in template_kwargs
    prompt_modes = [{"enable_thinking": mode} for mode in (True, False)] if probe_thinking_modes else [{}]

    def skip(reason: str, idx: int) -> None:
        if reason not in _warned_generation_prompt:
            _warned_generation_prompt.add(reason)
            logger.warning(
                "Could not %s for assistant message %s; its template-supplied tokens stay in the loss. "
                "This warning is shown once.",
                reason,
                idx,
            )

    for idx, message in enumerate(formatted_text):
        if message.get("role") != "assistant":
            continue

        prefix = formatted_text[:idx]
        try:
            base_ids = prefix_cache.get(idx)
            if base_ids is None:
                base_ids = _tokenize_chat(tokenizer, prefix, **render_kwargs)
            if not _is_consistent_render_prefix(base_ids, reference_full_ids):
                skip("align the generation prompt", idx)
                continue
            prompt_renders = [
                _tokenize_chat(tokenizer, prefix, add_generation_prompt=True, **mode, **render_kwargs)
                for mode in prompt_modes
            ]
        except Exception:
            if idx:
                raise
            # A leading assistant turn has an empty prefix, which templates that read
            # messages[0] cannot render (with or without the generation prompt).
            skip("render the generation prompt of a leading assistant turn", idx)
            continue
        turn = reference_full_ids[len(base_ids) :]
        matched = max(_appended_generation_prompt_length(base_ids, ids, turn) for ids in prompt_renders)

        first = len(base_ids) - reference_offset
        for pos in range(max(first, 0), min(first + matched, len(generation_prompt_mask))):
            generation_prompt_mask[pos] = 1

    return generation_prompt_mask


def _subtract_mask(mask: list[int], removed: list[int]) -> list[int]:
    """Zero every position of ``mask`` that ``removed`` marks."""
    return [keep if not drop else 0 for keep, drop in zip(mask, removed)]


def _mask_labels_to_last_turn(mask: List[int], ignore_index: int = -100) -> List[int]:
    """Restrict supervision to the final assistant turn (``mask_history``).

    Operates on any per-token sequence where ``ignore_index`` marks
    unsupervised positions: a label list (``ignore_index=-100``) or a 0/1
    assistant mask (``ignore_index=0``). Each assistant turn renders as a
    single contiguous supervised span, so this keeps only the last such run
    and rewrites every earlier supervised position to ``ignore_index``.

    Apply this to the assistant mask **before** any reasoning_content holes are
    punched into it; running it on already-holed labels would treat the
    reasoning gap as a turn boundary and drop in-turn content before the hole.

    Args:
        mask: per-token labels or 0/1 mask (``ignore_index`` marks unsupervised).
        ignore_index: the value marking unsupervised positions.

    Returns:
        The same list, mutated so only the final supervised run is kept.
    """
    last = -1
    for i in range(len(mask) - 1, -1, -1):
        if mask[i] != ignore_index:
            last = i
            break
    if last < 0:
        return mask
    start = last
    while start - 1 >= 0 and mask[start - 1] != ignore_index:
        start -= 1
    for i in range(start):
        mask[i] = ignore_index
    return mask


@torch.no_grad()
def _get_right_trailing_pad_mask(
    sequence: torch.Tensor,
    pad_token_id: int,
    eos_token_id: int,
) -> torch.Tensor:
    """Boolean mask identifying right-trailing padding positions.

    When *pad_token_id != eos_token_id*, it is simply ``sequence == pad_token_id``.

    When the two IDs collide, a plain equality check would also match real EOS
    tokens inside the content.  In that case the function locates the trailing
    contiguous run of the shared token and treats all positions **after the
    first one** in that run as padding.  The first token in the trailing run is
    the real EOS and is kept unmasked so the model still learns to predict
    end-of-sequence.

    Args:
        sequence: 1-D token id tensor.
        pad_token_id: The token id used for padding.
        eos_token_id: The token id used for end-of-sequence.  When equal to
            *pad_token_id* the positional trailing-run logic is used.

    Returns:
        Boolean tensor (same shape as *sequence*) where ``True`` = padding.
    """
    if pad_token_id != eos_token_id:
        return sequence == pad_token_id

    mask = torch.zeros(sequence.shape, dtype=torch.bool, device=sequence.device)
    non_pad_positions = (sequence != pad_token_id).nonzero(as_tuple=True)[0]
    if non_pad_positions.numel() > 0:
        last_content_idx = non_pad_positions[-1].item()
        # last_content_idx + 1 → real EOS (keep), last_content_idx + 2 → padding
        mask[last_content_idx + 2 :] = True
    else:
        # Entire sequence is the pad/eos token; keep the first as real EOS.
        mask[1:] = True
    return mask


def _pad_to_seq_length(sample: list[int], pad_token_id: int, seq_length: int) -> list[int]:
    """Pad a sample to a specific sequence length."""
    n = seq_length - len(sample)
    if n == 0:
        return sample
    return sample + [pad_token_id] * n


_warned_add_pad_token: set[str] = set()


def _add_pad_token(tokenizer: "PreTrainedTokenizerBase") -> int | None:
    """Set missing padding attributes from EOS and return the original pad ID, including zero."""
    pad_token_id = None
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        if not "no_pad_id" in _warned_add_pad_token:
            _warned_add_pad_token.add("no_pad_id")
            logger.warning(
                "Tokenizer has no pad_token_id; falling back to eos_token_id (%s). "
                "This may cause issues if downstream code masks padding by token ID.",
                tokenizer.eos_token_id,
            )
    else:
        pad_token_id = tokenizer.pad_token_id
    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    if (
        pad_token_id
        and pad_token_id == getattr(tokenizer, "eos_token_id", None)
        and not "pad_eq_eos" in _warned_add_pad_token
    ):
        _warned_add_pad_token.add("pad_eq_eos")
        logger.warning(
            "pad_token_id (%s) == eos_token_id (%s) for tokenizer '%s'. "
            "Ensure loss masking uses positional logic rather than token-ID comparison.",
            tokenizer.pad_token_id,
            tokenizer.eos_token_id,
            getattr(tokenizer, "name_or_path", "unknown"),
        )
    return pad_token_id


def _has_chat_template(tokenizer: "PreTrainedTokenizer") -> bool:
    """
    Check if the tokenizer supports a chat template.

    Args:
        tokenizer: The tokenizer to check.

    Returns:
        True if the tokenizer supports a chat template, False otherwise.
    """
    return getattr(tokenizer, "chat_template", None) is not None and callable(
        getattr(tokenizer, "apply_chat_template", None)
    )


def _package_tokenized_example(
    tokenizer,
    input_ids,
    assistant_masks,
    eos_token_id,
    pad_token_id,
    seq_length,
    truncation="do_not_truncate",
    padding="do_not_pad",
    unshifted=False,
    tokenizer_attention_mask=None,
):
    """
    Package a tokenized example with proper masking and padding.

    Args:
        tokenizer: The tokenizer to use.
        input_ids: The tokenized input ids.
        assistant_masks: Boolean mask indicating which tokens are assistant/answer tokens (1) vs prompt tokens (0).
        eos_token_id: The end-of-sequence token id.
        pad_token_id: The padding token id.
        seq_length: Optional sequence length for padding.
        truncation: Optional truncation strategy.
        padding: Optional padding strategy.
        unshifted: If True, return unshifted format for dLLM training
            (``input_ids`` at full length with ``loss_mask`` instead of
            shifted ``input_ids``/``labels``).
        tokenizer_attention_mask: Optional positional validity mask returned
            with ``input_ids``. Preserve it instead of inferring padding from
            token values, which can also represent valid EOS/content tokens.
    Returns:
        A dictionary with input_ids, labels, and attention_mask.
        When *unshifted* is True, ``labels`` is replaced by ``loss_mask``.
    """
    if tokenizer_attention_mask is not None:
        if len(tokenizer_attention_mask) != len(input_ids):
            raise ValueError("Tokenizer attention_mask must match input_ids length")
        tokenizer_attention_mask = [int(bool(value)) for value in tokenizer_attention_mask]

    if unshifted:
        # --- Unshifted dLLM format ---
        # No shift: input_ids stays at full length, loss_mask = assistant_masks.
        loss_mask = [int(bool(m)) for m in assistant_masks]

        # Compute content length (skip trailing pad tokens).
        content_length = len(input_ids)
        if pad_token_id is not None and content_length > 0:
            end = content_length
            while end > 0 and input_ids[end - 1] == pad_token_id:
                end -= 1
            if pad_token_id == eos_token_id:
                content_length = min(end + 1, content_length)
            else:
                content_length = end
        attention_mask = (
            list(tokenizer_attention_mask)
            if tokenizer_attention_mask is not None
            else [1] * content_length + [0] * (len(input_ids) - content_length)
        )
        loss_mask = [value if valid else 0 for value, valid in zip(loss_mask, attention_mask, strict=True)]

        if isinstance(seq_length, int) and padding in ("max_length",):
            input_ids = _pad_to_seq_length(input_ids, pad_token_id, seq_length)
            loss_mask = _pad_to_seq_length(loss_mask, 0, seq_length)

        attention_mask += [0] * (len(input_ids) - len(attention_mask))
        return {
            "input_ids": input_ids,
            "loss_mask": loss_mask,
            "attention_mask": attention_mask,
            "___PAD_TOKEN_IDS___": {
                "input_ids": pad_token_id,
                "loss_mask": 0,
                "attention_mask": 0,
            },
        }

    # --- Standard shifted NTP format ---
    labels = input_ids.copy()
    # Compute content length on the original input_ids (before the next-token
    # shift) so that pre-padded and non-padded inputs produce identical
    # attention masks.  The shift removes one token; when the input is padded
    # that token is a pad, but when unpadded it is the last real token.
    # Computing on the original and subtracting 1 gives the same result in
    # both cases.
    content_length = len(input_ids)
    if pad_token_id is not None and content_length > 0:
        end = content_length
        while end > 0 and input_ids[end - 1] == pad_token_id:
            end -= 1
        if pad_token_id == eos_token_id:
            content_length = min(end + 1, content_length)
        else:
            content_length = end
    input_ids = input_ids[:-1]
    content_length = max(0, min(content_length - 1, len(input_ids)))
    attention_mask = (
        tokenizer_attention_mask[:-1]
        if tokenizer_attention_mask is not None
        else [1] * content_length + [0] * (len(input_ids) - content_length)
    )
    # Labels: mask out prompt tokens
    labels[:] = [label if bool(m) else -100 for label, m in zip(labels, assistant_masks)]
    if tokenizer_attention_mask is not None:
        labels[:] = [label if valid else -100 for label, valid in zip(labels, tokenizer_attention_mask, strict=True)]
    # remove BOS
    labels = labels[1:]
    # Left padding can place a real target after an invalid input query.
    labels[:] = [label if valid else -100 for label, valid in zip(labels, attention_mask, strict=True)]
    if not _has_chat_template(tokenizer) and truncation is None:
        assert labels[-1] == eos_token_id, f"labels[-1]={labels[-1]} != eos_token_id={eos_token_id}"
        assert input_ids[-1] != eos_token_id, f"input_ids[-1]={input_ids[-1]} == eos_token_id={eos_token_id}"
    assert len(input_ids) == len(labels), f"len(input_ids)={len(input_ids)} != len(labels)={len(labels)}"

    # Only pad to a fixed length for "max_length".  For "longest" / True the
    # collator pads to the longest sample in the batch, so the dataset must
    # return variable-length sequences (same as "do_not_pad").
    if isinstance(seq_length, int) and padding in ("max_length",):
        input_ids = _pad_to_seq_length(input_ids, pad_token_id, seq_length)
        labels = _pad_to_seq_length(labels, -100, seq_length)

    # the attention mask can also be extended in the collator with zeros.
    attention_mask += [0] * (len(labels) - len(attention_mask))
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "___PAD_TOKEN_IDS___": {
            "input_ids": pad_token_id,
            "labels": -100,
            "attention_mask": 0,
        },
    }


def _append_eos_token(
    input_ids: list[int],
    attention_mask: list[int] | None,
    eos_token_id: int | None,
    truncation: str | bool | None,
    max_length: int | None,
) -> tuple[list[int], list[int] | None]:
    """End a right-padded prompt-completion example with EOS so the model learns to stop.

    Most tokenizers (Llama 3, Qwen, GPT-NeoX, GPT-2, ...) do not append EOS when encoding plain
    text, so without this the completion's last supervised token is the last answer token.
    Nothing is added when the content already ends with EOS (the tokenizer added it), or when
    truncation is enabled and the content fills ``max_length``: a cut-off answer must not be
    taught to stop there.

    Args:
        input_ids: Token ids of prompt + answer, optionally right-padded.
        attention_mask: Tokenizer attention mask matching ``input_ids`` (1 = content), or None.
        eos_token_id: End-of-sequence token id; nothing is added when None.
        truncation: The truncation strategy passed to the tokenizer.
        max_length: Length the tokenizer truncates to, when truncation is enabled.

    Returns:
        ``(input_ids, attention_mask)`` with EOS written into the first padding slot, or appended
        when there is no padding. The input lists are not mutated.
    """
    if eos_token_id is None:
        return input_ids, attention_mask
    content_length = sum(1 for m in attention_mask if m) if attention_mask is not None else len(input_ids)
    if content_length > 0 and input_ids[content_length - 1] == eos_token_id:
        return input_ids, attention_mask
    truncating = truncation not in (None, False, "do_not_truncate")
    if truncating and max_length is not None and content_length >= max_length:
        return input_ids, attention_mask
    input_ids = list(input_ids)
    attention_mask = list(attention_mask) if attention_mask is not None else None
    if content_length < len(input_ids):
        input_ids[content_length] = eos_token_id
        attention_mask[content_length] = 1
    else:
        input_ids.append(eos_token_id)
        if attention_mask is not None:
            attention_mask.append(1)
    return input_ids, attention_mask


def format_prompt_completion(
    tokenizer: "PreTrainedTokenizer",
    prompt: str,
    answer: str,
    eos_token_id: int,
    pad_token_id: int,
    seq_length: int | None = None,
    padding: Union[str, bool] = "do_not_pad",
    truncation: Union[str, bool] = "do_not_truncate",
    answer_only_loss_mask: bool = True,
    unshifted: bool = False,
) -> Dict[str, List[int]]:
    """
    Format a prompt-completion style example (without chat template).

    Args:
        tokenizer: The tokenizer to use.
        prompt: The prompt string (e.g. context + question).
        answer: The answer string.
        eos_token_id: The end-of-sequence token id.
        pad_token_id: The padding token id.
        seq_length: Optional sequence length for padding.

    Returns:
        A dictionary with the formatted example.
    """
    full_text = prompt + answer

    # Tokenize separately to locate answer start. NOTE: this is only for calculating
    # the length of the prompt; we are not modifying the prompt to be returned here.
    if answer_only_loss_mask:
        # Byte-level BPE tokenizers (GPT-2, Qwen) merge the prompt's trailing space
        # into the first answer token ("Answer: " + "Paris" -> "Answer:", " Paris"),
        # so len(prompt_ids) can overshoot the boundary. The prefix the prompt shares
        # with the untruncated, unpadded full text is the real prompt length.
        prompt_ids = tokenizer(prompt)["input_ids"]
        # Drop a trailing EOS so it is not mistaken for prompt when the answer is empty.
        if prompt_ids and prompt_ids[-1] == eos_token_id:
            prompt_ids = prompt_ids[:-1]
        len_prompt_ids = _common_prefix_length(prompt_ids, tokenizer(full_text)["input_ids"])
    else:
        len_prompt_ids = 0
    # transformers 5.5.0 still honored `padding_side: "right"` baked into the
    # tokenizer's saved tokenizer_config.json, but 5.8.1 ignores that field and
    # uses the LlamaTokenizer class default ("left"). Hardcode "right" here so
    # pad positions land at the end (the label-masking / attention-mask logic
    # below assumes right padding).
    _saved_padding_side = getattr(tokenizer, "padding_side", None)
    if _saved_padding_side is not None:
        tokenizer.padding_side = "right"
    try:
        tokenized = tokenizer(
            full_text,
            padding=padding,
            truncation=truncation,
            max_length=seq_length,
        )
    finally:
        if _saved_padding_side is not None:
            tokenizer.padding_side = _saved_padding_side
    input_ids, tokenizer_attn_mask = _append_eos_token(
        list(tokenized["input_ids"]),
        tokenized.get("attention_mask"),
        eos_token_id,
        truncation=truncation,
        max_length=seq_length or getattr(tokenizer, "model_max_length", None),
    )

    # Create assistant_masks: 0 for prompt tokens, 1 for answer tokens
    assistant_masks = [0] * len_prompt_ids + [1] * (len(input_ids) - len_prompt_ids)

    # Zero out the loss mask at padding positions using the tokenizer's
    # own attention_mask so pad tokens are never treated as supervised.
    if tokenizer_attn_mask is not None:
        for i in range(min(len(assistant_masks), len(tokenizer_attn_mask))):
            if not tokenizer_attn_mask[i]:
                assistant_masks[i] = 0

    return _package_tokenized_example(
        tokenizer=tokenizer,
        input_ids=input_ids,
        assistant_masks=assistant_masks,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        seq_length=seq_length,
        truncation=truncation,
        padding=padding,
        unshifted=unshifted,
        tokenizer_attention_mask=tokenizer_attn_mask,
    )


def format_chat_template(
    tokenizer: "PreTrainedTokenizer",
    formatted_text: List[Dict[str, Any]],
    eos_token_id: int,
    pad_token_id: int,
    seq_length: int | None = None,
    padding: Union[str, bool] = "do_not_pad",
    truncation: Union[str, bool] = "do_not_truncate",
    tools: List[Dict] | None = None,
    answer_only_loss_mask: bool = True,
    mask_reasoning_content: bool = False,
    train_on_last_turn_only: bool = False,
    unshifted: bool = False,
    mask_generation_prompt: bool = False,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> Dict[str, List[int]]:
    """
    Format a chat template style example.

    Args:
        tokenizer: The tokenizer to use.
        formatted_text: The formatted text, with role tags embedded in the content.
        eos_token_id: The end-of-sequence token id.
        pad_token_id: The padding token id.
        seq_length: Optional sequence length for padding.
        tools: Optional list of tool definitions for function calling.
        answer_only_loss_mask: Whether to compute the loss mask only on the answer tokens.
        mask_reasoning_content: Whether to exclude rendered reasoning_content tokens from loss.
        train_on_last_turn_only: Whether to supervise only the final assistant turn,
            masking every earlier assistant turn (``mask_history``). Applied to the
            assistant mask before reasoning_content is masked out.
        mask_generation_prompt: Whether to exclude from the loss the tokens of each
            assistant turn that the chat template's generation prompt supplies at
            inference: the role header and any template-inserted empty reasoning
            block (for example ``<think></think>``). See
            :func:`_build_generation_prompt_mask`.
        chat_template_kwargs: Extra variables for the chat template (for example
            ``{"enable_thinking": False}``), passed to every ``apply_chat_template``
            render, including the ones that build the loss masks. Names the formatting
            code sets itself, such as ``tools``, are rejected.

    Returns:
        A dictionary with the formatted example.
    """
    template_kwargs = _validate_chat_template_kwargs(chat_template_kwargs)
    # Ensure we have a usable chat template
    if not _has_chat_template(tokenizer):
        raise ValueError("Tokenizer lacks a usable chat template (chat_template/apply_chat_template)")

    chat_template_str = resolve_chat_template_string(tokenizer.chat_template, tools=tools)
    if not chat_template_str:
        raise ValueError("Tokenizer lacks a usable chat template")
    if isinstance(tokenizer.chat_template, dict):
        # Every auxiliary render must use the same template as the mask checks.
        template_kwargs["chat_template"] = chat_template_str

    template_has_generation_kwd = GENERATION_REGEX.search(chat_template_str) is not None
    template_mentions_reasoning_content = "reasoning_content" in chat_template_str
    has_reasoning_content = any(
        message.get("role") == "assistant" and bool(message.get("reasoning_content")) for message in formatted_text
    )

    if has_reasoning_content and not template_mentions_reasoning_content:
        logger.warning(
            "Assistant messages include `reasoning_content`, but the active chat template does not reference "
            "`reasoning_content`. Those reasoning traces may be dropped from training data."
        )

    tokenized_chat = tokenizer.apply_chat_template(
        formatted_text,
        tools=tools,
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=template_has_generation_kwd,
        padding=padding,
        truncation=truncation,
        max_length=seq_length,
        **template_kwargs,
    )

    input_ids = tokenized_chat.get("input_ids")

    # Unpadded full-conversation ids from this tokenization, already known
    # without another tokenizer call; the mask builders use them to skip
    # re-tokenizing the full prefix and to validate prefix renders. Computed
    # lazily (the common generation-kwd path never needs it) but memoized so
    # the multiturn and reasoning-mask builders share one computation instead
    # of each rebuilding it. None (recompute in the builder) when no
    # attention_mask is available.
    _unpadded_full_ids_memo: "dict[str, list[int] | None]" = {}
    # Prefix renders (k -> ids of formatted_text[:k]) shared by the mask builders. Only
    # the generation-prompt builder reuses the ids; without it the multiturn builder
    # keeps prefix lengths alone rather than every render.
    prefix_cache: dict[int, list[int]] | None = {} if mask_generation_prompt else None

    def unpadded_full_ids() -> "list[int] | None":
        if "value" not in _unpadded_full_ids_memo:
            attn = tokenized_chat.get("attention_mask")
            _unpadded_full_ids_memo["value"] = (
                [token for token, keep in zip(input_ids, attn) if keep] if attn is not None else None
            )
        return _unpadded_full_ids_memo["value"]

    if template_has_generation_kwd and answer_only_loss_mask:
        mask = tokenized_chat["assistant_masks"]
    elif answer_only_loss_mask:
        mask = _build_multiturn_assistant_mask(
            tokenizer,
            formatted_text,
            input_ids,
            tools=tools,
            truncation=truncation,
            seq_length=seq_length,
            unpadded_full_ids=unpadded_full_ids(),
            prefix_cache=prefix_cache,
            template_kwargs=template_kwargs,
        )
        # _build_multiturn_assistant_mask computes indices from unpadded
        # lengths — shift for left-padding tokenizers.
        mask = _maybe_shift_mask_for_left_padding(mask, tokenizer, tokenized_chat.get("attention_mask"))
    else:
        mask = [1] * len(input_ids)

    # Zero out the loss mask at padding positions using the tokenizer's
    # own attention_mask so pad tokens are never treated as supervised.
    tokenizer_attn_mask = tokenized_chat.get("attention_mask")
    if tokenizer_attn_mask is not None:
        for i in range(min(len(mask), len(tokenizer_attn_mask))):
            if not tokenizer_attn_mask[i]:
                mask[i] = 0

    # Restrict to the last assistant turn before reasoning is masked, so the
    # contiguous-run heuristic sees a hole-free mask (one run per turn).
    if train_on_last_turn_only:
        _mask_labels_to_last_turn(mask, ignore_index=0)

    # Drop the template-supplied prefix of every assistant turn (role header and
    # any empty reasoning block). Independent of the reasoning mask below: that one
    # removes rendered reasoning text, this one removes what the generation prompt
    # would emit around it.
    if mask_generation_prompt:
        generation_prompt_mask = _build_generation_prompt_mask(
            tokenizer,
            formatted_text,
            input_ids,
            tools=tools,
            truncation=truncation,
            seq_length=seq_length,
            unpadded_full_ids=unpadded_full_ids(),
            prefix_cache=prefix_cache,
            template_kwargs=template_kwargs,
        )
        # Computed from unpadded lengths, like the builders above.
        generation_prompt_mask = _maybe_shift_mask_for_left_padding(
            generation_prompt_mask, tokenizer, tokenized_chat.get("attention_mask")
        )
        mask = _subtract_mask(mask, generation_prompt_mask)

    if mask_reasoning_content and has_reasoning_content:
        reasoning_mask = _build_reasoning_mask(
            tokenizer,
            formatted_text,
            input_ids,
            tools=tools,
            truncation=truncation,
            seq_length=seq_length,
            unpadded_full_ids=unpadded_full_ids(),
            template_kwargs=template_kwargs,
        )
        # _build_reasoning_mask also computes from unpadded lengths.
        reasoning_mask = _maybe_shift_mask_for_left_padding(
            reasoning_mask, tokenizer, tokenized_chat.get("attention_mask")
        )
        mask = _subtract_mask(mask, reasoning_mask)

    return _package_tokenized_example(
        tokenizer=tokenizer,
        input_ids=input_ids,
        assistant_masks=mask,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        seq_length=seq_length,
        truncation=truncation,
        padding=padding,
        unshifted=unshifted,
        tokenizer_attention_mask=tokenizer_attn_mask,
    )
