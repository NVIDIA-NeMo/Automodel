# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
#
# Source of _PUBLISHED_CHAT_TEMPLATE: https://huggingface.co/thinkingmachines/Inkling-2-Mini
# File: chat_template.jinja at revision 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c (Apache-2.0).  # pragma: allowlist secret
# The published text is unchanged. _CHAT_TEMPLATE expands the image expression for training.

"""Released Inkling2 image/chat preprocessing for the shared VLM collator."""

import hashlib
import io
import json
import math
import os
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import IO, Any, TypeAlias, TypedDict, cast

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer, PreTrainedTokenizerBase, ProcessorMixin
from transformers.feature_extraction_utils import BatchFeature

_IMAGE_BODY = "<|unused_200054|>"

# Inkling-2's published chat template, verbatim: chat_template.jinja from
# thinkingmachines/Inkling-2-Mini (revision 5703cc2, Apache-2.0); the Base checkpoint
# ships none. Conversations render as served: a thinking-effort system line, assistant
# reasoning_content blocks, tool declarations and tool turns, and generation spans
# around whole assistant messages, headers included.
_PUBLISHED_CHAT_TEMPLATE = """{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}
{%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>", "tool": "<|message_tool|>"} -%}

{%- macro emit_thinking_effort() -%}
    {%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
    {%- if eff is string -%}
        {%- set key = eff | trim -%}
        {%- if key not in effort_map -%}
            {{- raise_exception("Unknown reasoning_effort: " ~ eff) -}}
        {%- endif -%}
        {%- set num = effort_map[key] -%}
    {%- else -%}
        {%- set num = eff | float -%}
    {%- endif -%}
    {%- if num < 0.0 or num > 0.99 -%}
        {{- raise_exception("reasoning_effort must be in [0.0, 0.99]") -}}
    {%- endif -%}
    {{- "<|message_system|><|content_text|>Thinking effort level: " -}}
    {%- if num == 0.0 -%}0{%- else -%}{{ num }}{%- endif -%}
    {{- "<|end_message|>" -}}
{%- endmacro -%}

{%- if tools -%}
    {%- set tool_state = namespace(specs=[]) -%}
    {%- for tool in tools -%}
        {%- set fn = tool.function if tool.function is defined else tool -%}
        {%- set spec = {
            "description": (fn.description if fn.description is defined and fn.description else ""),
            "name": fn.name,
            "parameters": (fn.parameters if fn.parameters is defined and fn.parameters else {}),
            "type": (tool.type if tool.type is defined and tool.type else "function"),
        } -%}
        {%- set tool_state.specs = tool_state.specs + [spec] -%}
    {%- endfor -%}
    {{- "<|message_system|>tool_declare<|content_xml|>" -}}
    {{- tool_state.specs | tojson(sort_keys=true, separators=(",", ":")) -}}
    {{- "<|end_message|>" -}}
{%- endif -%}

{%- set state = namespace(effort_emitted=false) -%}
{%- for message in messages -%}
    {%- if message.role not in role_token -%}
        {{- raise_exception("Unknown message role: " ~ message.role) -}}
    {%- endif -%}
    {%- if not state.effort_emitted and message.role != "system" -%}
        {{- emit_thinking_effort() -}}
        {%- set state.effort_emitted = true -%}
    {%- endif -%}

    {%- set header = namespace(text=role_token[message.role]) -%}
    {%- if message.role == "tool" -%}
        {%- if message.name is defined and message.name -%}
            {%- set header.text = header.text ~ message.name -%}
        {%- elif message.tool_call_id is defined and message.tool_call_id -%}
            {%- for prev in messages -%}
                {%- if prev.role == "assistant" and prev.tool_calls -%}
                    {%- for tc in prev.tool_calls -%}
                        {%- if tc.id is defined and tc.id == message.tool_call_id and tc.function.name is defined -%}
                            {%- set header.text = header.text ~ tc.function.name -%}
                        {%- endif -%}
                    {%- endfor -%}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
    {%- elif message.role == "assistant" and message.name is defined and message.name -%}
        {%- set header.text = header.text ~ message.name -%}
    {%- endif -%}
    {%- set rtok = header.text -%}
    {%- set rendered -%}

    {%- if message.role == "assistant" and message.reasoning_content is defined and message.reasoning_content -%}
        {{- rtok ~ "<|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" -}}
    {%- endif -%}

    {%- if message.content is string and (message.content or not (message.role == "assistant" and (message.tool_calls or message.reasoning_content))) -%}
        {{- rtok ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}
    {%- elif message.content -%}
        {%- for part in message.content -%}
            {%- if part is string -%}
                {{- rtok ~ "<|content_text|>" ~ part ~ "<|end_message|>" -}}
            {%- elif part.type is not defined or part.type in ("text", "input_text") -%}
                {%- set text_part = (part.text if part.text is defined and part.text is string else "") -%}
                {{- rtok ~ "<|content_text|>" ~ text_part ~ "<|end_message|>" -}}
            {%- elif part.type in ("image", "input_image", "image_url") -%}
                {%- if message.role not in ("user", "tool") -%}
                    {{- raise_exception("Image content is only supported for user and tool messages") -}}
                {%- endif -%}
                {{- rtok ~ "<|content_image|><|unused_200054|><|end_message|>" -}}
            {%- elif part.type in ("audio", "input_audio", "audio_url") -%}
                {{- raise_exception("Inkling 2 does not accept audio input") -}}
            {%- else -%}
                {{- raise_exception("Unsupported content part type: " ~ part.type) -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}

    {%- if message.role == "assistant" and message.tool_calls -%}
        {%- for tc in message.tool_calls -%}
            {%- set fn = tc.function -%}
            {%- if fn.name is not defined or fn.name is not string -%}
                {{- raise_exception("tool call function name must be a string") -}}
            {%- endif -%}
            {%- if message.name is defined and message.name and message.name != fn.name -%}
                {{- raise_exception("assistant name " ~ message.name ~ " does not match its tool call " ~ fn.name) -}}
            {%- endif -%}
            {%- set args = fn.arguments if fn.arguments is defined and fn.arguments else {} -%}
            {%- if args is string -%}
                {{- raise_exception("tool call arguments must be a parsed object, not a JSON string; canonicalize upstream") -}}
            {%- endif -%}
            {%- if args is not mapping -%}
                {{- raise_exception("tool call arguments must be an object") -}}
            {%- endif -%}
            {{- "<|message_model|>" ~ fn.name ~ "<|content_invoke_tool_json|>" -}}
            {{- '{"name":' ~ (fn.name | tojson(sort_keys=true, separators=(",", ":"))) ~ ',"args":' -}}
            {{- "{" -}}
            {%- for key, value in args | dictsort(case_sensitive=true) -%}
                {{- (key | tojson) ~ ":" ~ (value | tojson(separators=(",", ":"))) -}}
                {%- if not loop.last -%},{%- endif -%}
            {%- endfor -%}
            {{- "}}<|end_message|>" -}}
        {%- endfor -%}
    {%- endif -%}

    {%- if message.role == "assistant" -%}
        {{- "<|content_model_end_sampling|>" -}}
    {%- endif -%}
    {%- endset -%}
    {%- if message.role == "assistant" -%}
        {%- generation -%}{{- rendered -}}{%- endgeneration -%}
    {%- else -%}
        {{- rendered -}}
    {%- endif -%}
{%- endfor -%}

{%- if not state.effort_emitted -%}
    {{- emit_thinking_effort() -}}
{%- endif -%}
"""

# The published template renders one image-body placeholder per image, and serving
# expands it to one token per 40-pixel patch after rendering. Training needs the
# expanded sequence, so that one expression repeats the placeholder num_tokens times.
# A part without num_tokens still renders one placeholder, so this template, which
# checkpoints save with the tokenizer, renders served conversations as published.
_PUBLISHED_IMAGE_PART = '"<|content_image|><|unused_200054|><|end_message|>"'
_EXPANDED_IMAGE_PART = (
    '"<|content_image|>" ~ ("<|unused_200054|>" * (part.num_tokens if part.num_tokens is defined else 1))'
    ' ~ "<|end_message|>"'
)
# An assistant message with train_on_message false renders the same text outside a
# generation span, so it stays in the input and gets no loss.
_PUBLISHED_SPAN_CONDITION = """{%- if message.role == "assistant" -%}
        {%- generation -%}"""
_FLAGGED_SPAN_CONDITION = """{%- if message.role == "assistant" and message.train_on_message is not false -%}
        {%- generation -%}"""
_CHAT_TEMPLATE = _PUBLISHED_CHAT_TEMPLATE.replace(_PUBLISHED_IMAGE_PART, _EXPANDED_IMAGE_PART).replace(
    _PUBLISHED_SPAN_CONDITION, _FLAGGED_SPAN_CONDITION
)
# Message fields the template reads besides role and content.
_MESSAGE_KEYS = ("reasoning_content", "tool_calls", "name", "tool_call_id", "train_on_message")


def image_grid(height: int, width: int) -> tuple[int, int]:
    """Return the (rows, columns) of 40-pixel patches covering an unresized image.

    Each patch is one image-body token, so an image takes rows * columns body tokens.
    """
    return (height + 39) // 40, (width + 39) // 40


# The forms an image takes in a raw conversation: decoded or lazily opened PIL image, local path,
# raw bytes, open binary file, or an undecoded {"bytes", "path"} record.
_ImageSource: TypeAlias = (
    Image.Image | str | os.PathLike[str] | bytes | IO[bytes] | Mapping[str, bytes | str | None] | None
)


class _ImageItem(TypedDict, total=False):
    """An image content item: the image, its recorded size in pixels, and its data_augment seed."""

    image: _ImageSource
    height: int
    width: int
    augment_seed: int


def _image_size(image: _ImageSource) -> tuple[int, int]:
    """Return an image's (height, width), reading only the header of a file or byte string.

    Accepts PIL images (lazily opened handles included), local paths, raw bytes and
    {"bytes", "path"} records. Raises OSError or ValueError when the size cannot be read.
    """
    if isinstance(image, Mapping):
        image = image.get("bytes") or image.get("path")
    if isinstance(image, Image.Image):
        width, height = image.size
        return height, width
    if isinstance(image, bytes):
        image = io.BytesIO(image)
    if not isinstance(image, (str, os.PathLike, io.IOBase)):
        raise ValueError(f"Cannot read the size of a {type(image).__name__} image")
    with Image.open(image) as opened:
        width, height = opened.size
    return height, width


def _recorded_image_size(item: _ImageItem) -> tuple[int, int] | None:
    """Return the (height, width) an image item records, or None unless both are positive integers."""
    height, width = item.get("height"), item.get("width")
    if type(height) is int and type(width) is int and height > 0 and width > 0:
        return height, width
    return None


def _check_text(text: str) -> None:
    if _IMAGE_BODY in text:
        raise ValueError("Text cannot contain the reserved Inkling2 image-body placeholder")


def _has_reasoning(conversation: Sequence[Mapping[str, object]]) -> bool:
    """Return whether any assistant message carries reasoning_content beyond whitespace."""
    for message in conversation:
        reasoning = message.get("reasoning_content")
        if message.get("role") == "assistant" and isinstance(reasoning, str) and reasoning.strip():
            return True
    return False


def _render_messages(
    messages: Sequence[dict[str, Any]],
    add_image: Callable[[_ImageItem], int],
) -> list[dict[str, Any]]:
    """Convert HF role/content records to the template's records, one per message.

    ``add_image`` receives each input image's content item, which may carry an
    ``augment_seed``, and returns its number of image-body tokens. As in the published
    template, images are accepted only in user and tool messages. String or missing
    content is passed as is, and each message keeps its reasoning_content, tool_calls,
    name, tool_call_id and train_on_message.
    """
    output = []
    for message in messages:
        role = message["role"]
        if role not in ("user", "assistant", "system", "tool"):
            raise ValueError("Inkling2 supports user, assistant, system and tool roles")
        content = message.get("content")
        if content is None or isinstance(content, str):
            _check_text(content or "")
            record = {"role": role, "content": content}
        else:
            parts = []
            for item in content:
                if item["type"] == "text":
                    _check_text(item["text"])
                    parts.append({"type": "text", "text": item["text"]})
                elif item["type"] == "image" and role in ("user", "tool"):
                    parts.append({"type": "image", "num_tokens": add_image(cast(_ImageItem, item))})
                elif item["type"] == "image":
                    raise ValueError("Inkling2's chat template accepts images only in user and tool messages")
                else:
                    raise ValueError("Inkling2 SFT supports input images and text only")
            record = {"role": role, "content": parts}
        for key in _MESSAGE_KEYS:
            if key in message:
                record[key] = message[key]
        if isinstance(message.get("reasoning_content"), str):
            _check_text(message["reasoning_content"])
        output.append(record)
    return output


def image_patches(image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare one unresized image using the released 40-pixel patch policy.

    RGBA is composited onto an 8-pixel 204/153 checkerboard. Padding is -1 in
    pixel space. Normalization uses the release's FP32 CLIP constants, then
    casts to BF16 and duplicates each spatial patch along the temporal axis.

    Returns:
        BF16 patches [rows*columns, 2, 40, 40, 3] and int64 grid [1, 3].
        Patches own storage; the source image is unchanged.
    """
    if image.mode == "RGBA":
        rgba = np.asarray(image, dtype=np.uint8).astype(np.int32)
        yy, xx = np.indices(rgba.shape[:2])
        background = np.where((yy // 8 + xx // 8) % 2 == 0, 204, 153)[..., None]
        alpha = rgba[..., 3:4]
        rgb = ((rgba[..., :3] * alpha + background * (255 - alpha) + 127) // 255).astype(np.uint8)
    else:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    height, width = rgb.shape[:2]
    rows, columns = image_grid(height, width)
    padded = np.full((rows * 40, columns * 40, 3), -1, dtype=np.float32)
    padded[:height, :width] = rgb
    normalized = (
        padded / np.float32(255) - np.array((0.48145466, 0.4578275, 0.40821073), dtype=np.float32)
    ) / np.array((0.26862954, 0.2613026, 0.2757771), dtype=np.float32)
    patches = (
        torch.from_numpy(normalized.reshape(rows, 40, columns, 40, 3).transpose(0, 2, 1, 3, 4).copy())
        .reshape(rows * columns, 40, 40, 3)
        .to(torch.bfloat16)
    )
    return patches[:, None].expand(-1, 2, -1, -1, -1).contiguous(), torch.tensor([[1, rows, columns]])


class Inkling2Processor(ProcessorMixin):
    """Image/text processor with explicit image-body ownership and assistant masks.

    Conversations render through Inkling-2's published chat template, as served: a
    thinking-effort system line, assistant reasoning_content blocks, tool turns, and
    supervision of whole assistant messages, headers included. Two parts change: images
    write their patch tokens, and an assistant message with ``train_on_message`` false is
    not supervised. Neither changes a served conversation. The effort level can differ between
    conversations with and without reasoning; see ``__init__``.
    """

    attributes = ["tokenizer"]
    tokenizer_class = "PreTrainedTokenizerBase"
    # data_augment: probability of resizing an image, and the pixels one side changes by.
    # 640 px is 32 native 20-pixel ViT patches (16 image tokens), so the step is the
    # same 32-patch change that 14-pixel-patch VLM pipelines use, in this grid.
    image_augment_probability = 0.4
    image_augment_step = 640

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        chat_template: str | None = None,
        *,
        reasoning_effort: float | str | None = None,
        effort_without_reasoning: float | str | None = None,
        max_image_pixels: int | None = None,
    ) -> None:
        """Wrap a released Inkling2 tokenizer.

        Args:
            tokenizer: The released tokenizer. Its own chat template, if any, is replaced.
            chat_template: A template to use instead of the published one. It must write
                each image part's ``num_tokens`` body placeholders, and read
                ``train_on_message`` if the data has it.
            reasoning_effort: The thinking-effort level for every conversation, a name such
                as "high" or a number in [0, 0.99]; None keeps the template's default, 0.9.
                Recipe YAML reads ``none`` as null, so the "none" level is written as 0 there.
            effort_without_reasoning: The level instead for a conversation in which no
                assistant message has reasoning_content beyond whitespace. Set to 0 so the
                effort line tells thinking turns from direct answers, as a thinking switch
                would; None renders such conversations at ``reasoning_effort`` too.
            max_image_pixels: Shrink an image with more pixels than this, keeping its shape;
                None keeps every image at its own size, as the released preprocessing does.
        """
        if max_image_pixels is not None and max_image_pixels < 1:
            raise ValueError(f"max_image_pixels must be positive, got {max_image_pixels}")
        super().__init__(tokenizer=tokenizer, chat_template=chat_template or _CHAT_TEMPLATE)
        self.reasoning_effort = reasoning_effort
        self.effort_without_reasoning = effort_without_reasoning
        self.max_image_pixels = max_image_pixels
        self.tokenizer.chat_template = self.chat_template
        self.tokenizer.padding_side = "right"
        self.tokenizer.pad_token = "<|content_model_end_sampling|>"
        self.tokenizer.eos_token = "<|content_model_end_sampling|>"
        self.image_token_id = 200005
        self.image_body_id = self.tokenizer.convert_tokens_to_ids(_IMAGE_BODY)
        if self.image_body_id != 200054 or self.tokenizer.convert_tokens_to_ids("<|content_image|>") != 200005:
            raise ValueError("Inkling2 requires the released tokenizer's reserved image IDs")
        # Render one small image at each effort level now, so an unknown level or a
        # template that does not expand image bodies fails here rather than during packing.
        probe = [{"role": "user", "content": [{"type": "image", "num_tokens": 2}]}]
        reasoned = [*probe, {"role": "assistant", "content": "", "reasoning_content": "probe"}]
        for conversation in (probe, reasoned):
            options = self._template_kwargs(conversation)
            rendered = self.tokenizer.apply_chat_template(conversation, tokenize=False, **options)
            if rendered.count(_IMAGE_BODY) != 2:
                raise ValueError("The chat template must write num_tokens image-body placeholders per image")

    def _template_kwargs(self, conversation: Sequence[Mapping[str, object]]) -> dict[str, float | str]:
        """Return the effort setting a conversation renders at, when one is configured."""
        effort = self.reasoning_effort
        if self.effort_without_reasoning is not None and not _has_reasoning(conversation):
            effort = self.effort_without_reasoning
        return {} if effort is None else {"reasoning_effort": effort}

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike,
        cache_dir: str | os.PathLike | None = None,
        force_download: bool = False,
        local_files_only: bool = False,
        token: str | bool | None = None,
        revision: str = "main",
        *,
        reasoning_effort: float | str | None = None,
        effort_without_reasoning: float | str | None = None,
        max_image_pixels: int | None = None,
        **kwargs: Any,
    ) -> "Inkling2Processor":
        """Load the released tokenizer and verify its image preprocessing contract.

        Conversations render through the published template whether or not the checkpoint
        has a chat_template.jinja; Inkling-2-Mini-Base has none. ``reasoning_effort``,
        ``effort_without_reasoning`` and ``max_image_pixels`` are passed to the processor;
        see ``__init__``.
        """
        path = Path(pretrained_model_name_or_path) / "image_preprocessing.json"
        if path.is_file():
            config = json.loads(path.read_text())
            expected = {
                "patch_size": 40,
                "temporal_patch_size": 2,
                "include_extra_column": False,
                "stretch_to_padded_grid": False,
                "overlay_rgba_images_on_checkerboard": True,
                "rescale_image_frac": None,
                "rescale_image_max_upscaled_long_edge": None,
            }
            if any(config.get(key) != value for key, value in expected.items()):
                raise ValueError("Unsupported Inkling2 image preprocessing settings")
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
            revision=revision,
            **kwargs,
        )
        if not isinstance(tokenizer, PreTrainedTokenizerBase):
            raise TypeError("Inkling2 requires a Hugging Face tokenizer")
        return cls(
            tokenizer,
            reasoning_effort=reasoning_effort,
            effort_without_reasoning=effort_without_reasoning,
            max_image_pixels=max_image_pixels,
        )

    # HF annotates this method as returning str even when return_dict=True.
    # Our SFT contract also keeps template controls keyword-only.
    def apply_chat_template(  # ty: ignore[invalid-method-override]
        self,
        conversation: list[dict[str, Any]] | list[list[dict[str, Any]]],
        *,
        tokenize: bool = False,
        return_dict: bool = False,
        return_tensors: str | None = None,
        return_assistant_tokens_mask: bool = False,
        processor_kwargs: dict[str, Any] | None = None,
        add_generation_prompt: bool = False,
        **kwargs: Any,
    ) -> BatchFeature | torch.Tensor | str | list[str]:
        """Render image/text conversations through the released control-token grammar.

        Args:
            conversation: One conversation or a batch of HF-style role/content records.
                Images must be PIL objects; text content is a string or text record.
            tokenize: Produce token IDs and patches when true, rendered strings otherwise.
            return_dict: Return token fields plus media tensors when true.
            return_tensors: Tensor framework; training supports only 'pt'.
            return_assistant_tokens_mask: Include the template's assistant supervision mask.
            processor_kwargs: HF tokenizer padding, truncation and maximum-length options.
            add_generation_prompt: Accepted for the HF interface; this renderer adds no prefix.
            kwargs: Additional HuggingFace tokenizer template options, such as
                ``reasoning_effort``, which overrides the processor's levels for every
                conversation in the call.

        Returns:
            HF-compatible token output. Token fields are [batch, sequence]; image patches
            are BF16 [patches, 2, 40, 40, 3], grids int64 [images, 3]. The binary
            mm_token_type_ids marks image bodies only, excluding image headers.
            Images cut by truncation are rejected instead of silently misaligning
            features, including an image whose last body token is the final token: the
            training collator drops that position when it shifts inputs against labels.
            A batch whose conversations render at different effort levels is rendered one
            conversation at a time and right-padded as the tokenizer pads a batch.
        """
        del add_generation_prompt
        batched = bool(conversation) and isinstance(conversation[0], list)
        conversations = cast(list[list[dict[str, Any]]], conversation if batched else [conversation])
        options = [self._template_kwargs(messages) for messages in conversations]
        if "reasoning_effort" not in kwargs and any(option != options[0] for option in options):
            return self._apply_each(
                conversations,
                tokenize=tokenize,
                return_dict=return_dict,
                return_tensors=return_tensors,
                return_assistant_tokens_mask=return_assistant_tokens_mask,
                processor_kwargs=processor_kwargs,
                **kwargs,
            )
        prepared, all_patches, all_grids, counts = [], [], [], []

        def add_image(item: _ImageItem) -> int:
            image = item.get("image")
            if not isinstance(image, Image.Image):
                raise TypeError("Inkling2 images must be decoded PIL images")
            height, width = self._used_image_size(image.height, image.width, item.get("augment_seed"))
            if (height, width) != (image.height, image.width):
                image = image.resize((width, height), Image.Resampling.BICUBIC)
            patches, grid = image_patches(image)
            all_patches.append(patches)
            all_grids.append(grid)
            counts[-1] += patches.shape[0]
            return patches.shape[0]

        for messages in conversations:
            counts.append(0)
            prepared.append(_render_messages(messages, add_image))
        if tokenize and return_tensors != "pt":
            raise ValueError("Inkling2 tokenized image/text batches require return_tensors='pt'")
        result = self.tokenizer.apply_chat_template(
            prepared if batched else prepared[0],
            tokenize=tokenize,
            return_dict=tokenize,
            return_tensors=return_tensors,
            return_assistant_tokens_mask=return_assistant_tokens_mask,
            **(processor_kwargs or {}),
            **(options[0] | kwargs),
        )
        if not tokenize:
            return result
        ids = result["input_ids"]
        image_mask = ids == self.image_body_id
        # The shared collator drops the final position when it shifts inputs against
        # labels, so every image body has to end before it.
        if image_mask[..., :-1].sum(-1).tolist() != counts:
            raise ValueError("Inkling2 truncation removed image tokens; filter overlong images or increase max_length")
        result["input_ids"] = ids.masked_fill(image_mask, self.image_token_id)
        result["mm_token_type_ids"] = image_mask.long()
        if all_patches:
            result["pixel_values"] = torch.cat(all_patches)
            result["image_grid_thw"] = torch.cat(all_grids)
        if return_assistant_tokens_mask:
            result["assistant_masks"] = torch.as_tensor(result["assistant_masks"], dtype=torch.long)
        return BatchFeature(dict(result)) if return_dict else result["input_ids"]

    def _apply_each(
        self,
        conversations: list[list[dict[str, Any]]],
        *,
        tokenize: bool,
        return_dict: bool,
        return_tensors: str | None,
        return_assistant_tokens_mask: bool,
        processor_kwargs: dict[str, Any] | None,
        **kwargs: Any,
    ) -> BatchFeature | torch.Tensor | list[str]:
        """Render a batch one conversation at a time, for conversations at different effort levels.

        The template takes one reasoning_effort per call. Tokenized rows are right-padded
        to the longest row, or to ``max_length`` with ``padding="max_length"``; images
        keep the batch's order.

        Raises:
            ValueError: Rows differ in length without padding, or a row is longer than
                ``max_length`` with ``padding="max_length"``.
        """
        options = dict(processor_kwargs or {})
        padding = options.pop("padding", False)
        parts = [
            self.apply_chat_template(
                messages,
                tokenize=tokenize,
                return_dict=True,
                return_tensors=return_tensors,
                return_assistant_tokens_mask=return_assistant_tokens_mask,
                processor_kwargs=options,
                **kwargs,
            )
            for messages in conversations
        ]
        if not tokenize:
            return cast(list[str], parts)
        rows = cast(list[BatchFeature], parts)
        lengths = [row["input_ids"].shape[1] for row in rows]
        length = max(lengths)
        if padding == "max_length" and options.get("max_length") is not None:
            if length > options["max_length"]:
                raise ValueError("An Inkling2 row is longer than max_length; enable truncation or filter it")
            length = options["max_length"]
        elif not padding and len(set(lengths)) > 1:
            raise ValueError("Inkling2 rows of different lengths need padding to form a batch")
        result: dict[str, torch.Tensor] = {}
        for key in rows[0]:
            if key not in ("pixel_values", "image_grid_thw"):
                fill = self.tokenizer.pad_token_id if key == "input_ids" else 0
                padded = [
                    torch.nn.functional.pad(row[key], (0, length - row[key].shape[1]), value=fill) for row in rows
                ]
                result[key] = torch.cat(padded)
        media = [row for row in rows if "pixel_values" in row]
        if media:
            result["pixel_values"] = torch.cat([row["pixel_values"] for row in media])
            result["image_grid_thw"] = torch.cat([row["image_grid_thw"] for row in media])
        return BatchFeature(result) if return_dict else result["input_ids"]

    def estimate_packed_tokens(self, conversation: Sequence[dict[str, Any]], **template_kwargs: Any) -> tuple[int, int]:
        """Count a conversation's tokens exactly without decoding image pixels.

        Sequence packing calls this for every sample before training to fill packs.
        Each image costs ceil(height / 40) * ceil(width / 40) body tokens plus its header,
        at its own size unless its item's ``augment_seed`` resizes it as
        augmented_image_size decides, or it exceeds ``max_image_pixels``. An image item's own ``height`` and ``width``, when
        both are positive integers, give its size, so the image is not opened; otherwise
        only the image's header is read. The count includes the template's thinking-effort
        line and reasoning blocks, at the level the conversation renders at unless
        ``template_kwargs`` sets one, and any tool declarations it passes.

        Args:
            conversation: Chat messages as consumed by apply_chat_template. Images may be
                PIL images (lazily opened handles included), local paths, raw bytes or
                {"bytes", "path"} records.
            template_kwargs: The sample's chat template options, as apply_chat_template
                receives them (for example ``tools`` and ``reasoning_effort``).

        Returns:
            The unshifted sequence length and the image-body tokens within it. An image
            whose size cannot be read counts as no body tokens; tokenizing the sample
            fails on it again, and PreTokenizedDatasetWrapper then replaces the sample.
        """
        media_tokens = 0

        def add_image(item: _ImageItem) -> int:
            nonlocal media_tokens
            size = _recorded_image_size(item)
            if size is None:
                try:
                    size = _image_size(item.get("image"))
                except (OSError, ValueError, Image.DecompressionBombError):
                    return 0
            rows, columns = image_grid(*self._used_image_size(*size, item.get("augment_seed")))
            media_tokens += rows * columns
            return rows * columns

        messages = _render_messages(conversation, add_image)
        options = self._template_kwargs(conversation) | template_kwargs
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, **options)
        return len(ids), media_tokens

    def packing_fingerprint(self) -> str:
        """Identify everything besides a conversation that estimate_packed_tokens depends on.

        Token counts saved in a sample index are only used by a processor with the same value.
        """
        vocabulary = json.loads(self.tokenizer.backend_tokenizer.to_str())
        for key in ("padding", "truncation"):  # Set by each call, and not by counting.
            vocabulary.pop(key, None)
        settings = {
            "tokenizer": hashlib.sha256(json.dumps(vocabulary, sort_keys=True).encode()).hexdigest(),
            "chat_template": self.chat_template,
            "reasoning_effort": self.reasoning_effort,
            "effort_without_reasoning": self.effort_without_reasoning,
            "max_image_pixels": self.max_image_pixels,
            "image_augment": [self.image_augment_probability, self.image_augment_step],
        }
        return json.dumps(settings, sort_keys=True)

    def _used_image_size(self, height: int, width: int, augment_seed: int | None) -> tuple[int, int]:
        """Return the (height, width) an image is patched at: augmented, then at most max_image_pixels."""
        if augment_seed is not None:
            height, width = self.augmented_image_size(height, width, augment_seed)
        if self.max_image_pixels is not None and height * width > self.max_image_pixels:
            scale = math.sqrt(self.max_image_pixels / (height * width))
            height, width = max(1, math.floor(height * scale)), max(1, math.floor(width * scale))
        return height, width

    def augmented_image_size(self, height: int, width: int, seed: int) -> tuple[int, int]:
        """Return the size an image is resized to under data_augment, as (height, width).

        A dynamic-resolution augmentation in Inkling2's grid. With probability
        ``image_augment_probability`` one side changes by ``image_augment_step`` pixels,
        stretching the image: half of the time a side that keeps at least one step
        shrinks, either one at random when both do; otherwise a random side grows. A
        side shorter than twice the step never shrinks, so no image is cut to a strip.
        Growth always applies; ``max_image_pixels`` may shrink the result again.

        Args:
            height: Image height in pixels.
            width: Image width in pixels.
            seed: The image's ``augment_seed``; the same seed always gives the same size.

        Returns:
            The augmented (height, width), or the input size when this image is not augmented.
        """
        rng = random.Random(seed)
        if rng.random() >= self.image_augment_probability:
            return height, width
        step = self.image_augment_step
        if rng.random() < 0.5:
            if height - step >= step and width - step >= step:
                shrink_width = rng.random() < 0.5
            elif width - step >= step or height - step >= step:
                shrink_width = width - step >= step
            else:
                return height, width
            return (height, width - step) if shrink_width else (height - step, width)
        return (height, width + step) if rng.random() < 0.5 else (height + step, width)

    def inject_fake_image(self, conversation: Sequence[dict[str, Any]], image: Image.Image) -> list[dict[str, Any]]:
        """Append a fake image after a media-free conversation's last turn.

        Sharded training gives text-only samples a fake image so that every rank runs the
        vision encoder. Other models hide it with an attention mask, but Inkling2 cannot
        skip a masked span inside a sequence: positions must continue across it. Its
        attention and convolution taps only look backward and its experts route each token
        on its own, though, so an image after the last token changes no earlier logit, and
        its labels are ignored.
        Its tokens therefore need no masking, in unpacked or packed batches.

        Args:
            conversation: Chat messages without images; not mutated.
            image: The fake image.

        Returns:
            A new message list ending in a user message that holds only the image.
        """
        return [*conversation, {"role": "user", "content": [{"type": "image", "image": image}]}]

    def media_token_mismatch(self, input_ids: torch.Tensor, result: Mapping[str, Any]) -> str | None:
        """Describe image-body tokens that the image grids expect but a truncated sample lacks.

        PreTokenizedDatasetWrapper calls this after it truncates a sample. Image headers
        share token ID 200005 with the bodies, so bodies are counted from mm_token_type_ids.
        As in apply_chat_template, a body in the final position counts as missing: the
        training collators drop that position when they shift inputs against labels.

        Args:
            input_ids: Tensor of shape [sequence] holding one sample's token IDs after
                truncation. Unused: mm_token_type_ids marks the image bodies.
            result: This processor's output for the sample, truncated alongside input_ids:
                mm_token_type_ids of shape [1, sequence] and, for a sample with images,
                image_grid_thw of shape [images, 3].

        Returns:
            None when every image body comes before the final position, otherwise a short
            description of the mismatch.
        """
        del input_ids
        grid = result.get("image_grid_thw")
        expected = 0 if grid is None else int(torch.as_tensor(grid).prod(dim=-1).sum())
        body = result.get("mm_token_type_ids")
        actual = 0 if body is None else int(torch.as_tensor(body)[..., :-1].sum())
        if actual != expected:
            return f"image body tokens={actual}, expected={expected}"
        return None
