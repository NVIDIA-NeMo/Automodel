# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Provenance: ``_AreaImageEncoder.__call__`` is adapted from ``ImageEncoder.__call__`` and ``transform_image`` in
# ``src/mistral_common/tokens/tokenizers/image.py`` of mistral-common 2.0.0rc1
# (https://github.com/mistralai/mistral-common, release 2.0.0rc1 on PyPI; Apache License 2.0, Mistral AI).
# That release is the one the checkpoint's reference implementation requires: Mistral's vLLM fork at commit
# 16916ca8d880553d3fa46e40715654c1b6d2f2c3 pins ``mistral_common[image] >= 2.0.0rc1``
# (https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/requirements/common.txt).
# It resizes with ``cv2.INTER_AREA``; the releases before it resize with ``cv2.INTER_CUBIC``.

"""Training-time processor of the NemoChonk checkpoints: the Mistral tokenizer with the checkpoint's image rule."""

from __future__ import annotations

import os
from typing import Literal, Required, TypeAlias, TypedDict

import numpy as np
from mistral_common.protocol.instruct.chunk import ImageChunk, ImageURLChunk
from mistral_common.tokens.tokenizers.image import (
    DATASET_MEAN,
    DATASET_STD,
    ImageEncoder,
    ImageEncoding,
    _convert_to_rgb,
    image_from_chunk,
    normalize,
)
from PIL import Image
from transformers.tokenization_utils_base import BatchEncoding

from nemo_automodel._transformers.tokenization.tokenization_mistral_common import MistralCommonBackend
from nemo_automodel.shared.import_utils import safe_import

_, cv2 = safe_import("cv2")

ReasoningEffort: TypeAlias = Literal["low", "high", "max"]


class NemoChonkContentChunk(TypedDict, total=False):
    """One chunk of a chat message: text, a thinking block, or an image."""

    type: Required[str]
    text: str
    thinking: str
    image: Image.Image | str


class NemoChonkChatMessage(TypedDict):
    """One chat message as the VLM datasets write it."""

    role: str
    content: str | list[NemoChonkContentChunk]


NemoChonkConversation: TypeAlias = list[NemoChonkChatMessage]


class _AreaImageEncoder(ImageEncoder):
    """The tokenizer library's image encoder with the resize rule of the checkpoint, ``cv2.INTER_AREA``.

    The token grid, the RGB conversion and the normalization are the library's. Only the interpolation is fixed
    here, so the pixels do not depend on which mistral-common release is installed.
    """

    def __call__(self, content: ImageChunk | ImageURLChunk) -> ImageEncoding:
        """Encode one image as its grid of image tokens and its resized, normalized pixels."""
        image = image_from_chunk(content)
        width, height = self._image_to_num_tokens(image)
        tokens = ([self.special_ids.img] * width + [self.special_ids.img_break]) * height
        tokens[-1] = self.special_ids.img_end
        cell = self.image_config.image_patch_size * self.image_config.spatial_merge_size
        resized = cv2.resize(
            np.array(_convert_to_rgb(image), dtype=np.float32),
            (width * cell, height * cell),
            interpolation=cv2.INTER_AREA,
        )
        return ImageEncoding(tokens=tokens, image=normalize(resized, DATASET_MEAN, DATASET_STD))


class NemoChonkProcessor(MistralCommonBackend):
    """``MistralCommonBackend`` for the NemoChonk checkpoints.

    Images are resized with the checkpoint's rule. ``reasoning_effort`` and ``empty_thinking_block`` choose how
    fine-tuning data is rendered; neither is defined by the checkpoint's reference code, and both default to the
    tokenizer's own behaviour.

    Attributes:
        reasoning_effort: Effort written into the model settings of every chat, or ``None`` for the default in
            ``tekken.json``.
        empty_thinking_block: Whether every assistant turn opens with an empty thinking block, so a reply is
            rendered ``[/INST][THINK][/THINK]answer</s>`` instead of ``[/INST]answer</s>``.
    """

    reasoning_effort: ReasoningEffort | None = None
    empty_thinking_block: bool = False

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike[str],
        mode: Literal["test", "finetuning"] = "test",
        reasoning_effort: ReasoningEffort | None = None,
        empty_thinking_block: bool = False,
    ) -> NemoChonkProcessor:
        """Load the tokenizer of a NemoChonk checkpoint, install its image rule and set how chats are rendered.

        Args:
            pretrained_model_name_or_path: Checkpoint directory or Hugging Face repository with ``tekken.json``.
            mode: Validation mode of the tokenizer library; ``finetuning`` accepts chats that end with a reply.
            reasoning_effort: Effort written into the model settings of every chat. ``None`` leaves the default
                of ``tekken.json``.
            empty_thinking_block: Whether every assistant turn opens with an empty thinking block.

        Returns:
            The processor.
        """
        processor = super().from_pretrained(pretrained_model_name_or_path, mode=mode)
        processor.reasoning_effort = reasoning_effort
        processor.empty_thinking_block = empty_thinking_block
        instruct_tokenizer = processor.tokenizer.instruct_tokenizer
        library_encoder = instruct_tokenizer.image_encoder
        if library_encoder is not None:
            instruct_tokenizer.image_encoder = _AreaImageEncoder(
                library_encoder.image_config, library_encoder.special_ids
            )
        return processor

    def apply_chat_template(
        self,
        conversation: NemoChonkConversation | list[NemoChonkConversation],
        *,
        tokenize: bool = True,
        return_dict: bool = True,
        return_tensors: str | None = None,
    ) -> str | list[int] | list[str] | list[list[int]] | BatchEncoding:
        """Render chats as ``MistralCommonBackend`` does, with this processor's effort and thinking block.

        Args:
            conversation: One chat or a batch of chats.
            tokenize: Whether to return token IDs instead of text.
            return_dict: Whether to return the encoding with its pixels instead of the token IDs alone.
            return_tensors: ``"pt"`` for tensors, ``None`` for lists.

        Returns:
            What ``MistralCommonBackend.apply_chat_template`` returns for these options.
        """
        batched = isinstance(conversation[0], list)
        chats = conversation if batched else [conversation]
        if self.empty_thinking_block:
            chats = [[self._with_empty_thinking_block(message) for message in chat] for chat in chats]
        effort = {} if self.reasoning_effort is None else {"reasoning_effort": self.reasoning_effort}
        return super().apply_chat_template(
            chats if batched else chats[0],
            tokenize=tokenize,
            return_dict=return_dict,
            return_tensors=return_tensors,
            **effort,
        )

    @staticmethod
    def _with_empty_thinking_block(message: NemoChonkChatMessage) -> NemoChonkChatMessage:
        """Return a text-only assistant message with an empty thinking block before its text; others unchanged."""
        content = message["content"]
        if message["role"] != "assistant":
            return message
        if not isinstance(content, str) and any(chunk["type"] != "text" for chunk in content):
            return message
        text = content if isinstance(content, str) else "".join(chunk["text"] for chunk in content)
        return {"role": "assistant", "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": text}]}

    def assistant_turn_markers(self) -> tuple[list[int], int]:
        """Return the tokens around each assistant reply: ``[/INST]`` opens it and the end-of-sentence token closes it.

        The VLM label builder supervises what lies between them, the thinking block included.
        """
        return [self.convert_tokens_to_ids("[/INST]")], self.eos_token_id
