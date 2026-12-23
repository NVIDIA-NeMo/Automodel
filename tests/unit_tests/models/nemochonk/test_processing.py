# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NemoChonk processor: chat rendering, labels through the VLM dataset wrapper, and the image resize rule."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk, ThinkChunk
from mistral_common.protocol.instruct.messages import AssistantMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.image import DATASET_MEAN, DATASET_STD
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from PIL import Image

from nemo_automodel.components.datasets.vlm.datasets import PreTokenizedDatasetWrapper
from nemo_automodel.components.models.nemochonk.processing import NemoChonkConversation, NemoChonkProcessor

_TINY_TEKKEN = Path(__file__).parents[1] / "mistral_large4" / "tiny_tekken.json"
_QUESTION = "What is shown?"
_ANSWER = "A chest radiograph."


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    """A directory with a small ``tekken.json`` that carries the released reasoning-effort settings."""
    tekken = json.loads(_TINY_TEKKEN.read_text())
    tekken["model_settings_builder"]["reasoning_effort"] = {
        "type": "enum",
        "accepts_none": True,
        "default": "high",
        "values": ["low", "high", "max"],
    }
    (tmp_path / "tekken.json").write_text(json.dumps(tekken))
    return tmp_path


@pytest.fixture
def image() -> Image.Image:
    """A 100 x 60 image with a different value in every pixel, so the interpolation rule changes the result."""
    pixels = np.random.default_rng(0).integers(0, 256, size=(60, 100, 3), dtype=np.uint8)
    return Image.fromarray(pixels, mode="RGB")


def _conversation(image: Image.Image) -> NemoChonkConversation:
    return [
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": _QUESTION}]},
        {"role": "assistant", "content": [{"type": "text", "text": _ANSWER}]},
    ]


def test_recipe_rendering_equals_the_tokenizer_library(checkpoint: Path, image: Image.Image) -> None:
    processor = NemoChonkProcessor.from_pretrained(
        checkpoint, mode="finetuning", reasoning_effort="low", empty_thinking_block=True
    )
    reference = MistralTokenizer.from_file(str(checkpoint / "tekken.json"), mode=ValidationMode.finetuning)
    expected = reference.encode_chat_completion(
        ChatCompletionRequest(
            messages=[
                UserMessage(content=[ImageChunk(image=image), TextChunk(text=_QUESTION)]),
                AssistantMessage(content=[ThinkChunk(thinking=""), TextChunk(text=_ANSWER)]),
            ],
            reasoning_effort="low",
        )
    )

    sample = PreTokenizedDatasetWrapper([{"conversation": _conversation(image)}], processor, inject_fake_images=False)[
        0
    ]

    assert sample["input_ids"].tolist() == expected.tokens
    assert processor.estimate_packed_tokens(_conversation(image))[0] == len(expected.tokens)
    text = processor.decode(sample["input_ids"].tolist())
    assert '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]' in text
    assert text.endswith(f"[/INST][THINK][/THINK]{_ANSWER}</s>")
    # The thinking block, the answer and the end-of-sentence token are supervised; nothing before them is.
    reply_start = sample["input_ids"].tolist().index(processor.convert_tokens_to_ids("[/INST]")) + 1
    assert (sample["labels"][:reply_start] == -100).all()
    assert sample["labels"][reply_start:].tolist() == expected.tokens[reply_start:]


def test_default_rendering_is_the_tokenizers_own(checkpoint: Path, image: Image.Image) -> None:
    processor = NemoChonkProcessor.from_pretrained(checkpoint, mode="finetuning")
    reference = MistralTokenizer.from_file(str(checkpoint / "tekken.json"), mode=ValidationMode.finetuning)
    expected = reference.encode_chat_completion(
        ChatCompletionRequest(
            messages=[
                UserMessage(content=[ImageChunk(image=image), TextChunk(text=_QUESTION)]),
                AssistantMessage(content=_ANSWER),
            ]
        )
    )

    actual = processor.apply_chat_template(_conversation(image))

    assert actual["input_ids"] == expected.tokens
    text = processor.decode(actual["input_ids"])
    assert '{"reasoning_effort": "high"}' in text
    assert "[THINK]" not in text


def test_images_are_resized_with_inter_area(checkpoint: Path, image: Image.Image) -> None:
    processor = NemoChonkProcessor.from_pretrained(checkpoint, mode="finetuning")
    actual = processor.apply_chat_template(_conversation(image), return_tensors="pt")

    # 100 x 60 pixels cover 4 x 3 cells of 28 pixels (patch 14, merge 2), so the image is resized to 112 x 84.
    def expected(interpolation: int) -> torch.Tensor:
        resized = cv2.resize(np.array(image, dtype=np.float32), (112, 84), interpolation=interpolation)
        mean, std = np.array(DATASET_MEAN, dtype=np.float32), np.array(DATASET_STD, dtype=np.float32)
        return torch.from_numpy(((resized / 255.0 - mean) / std).transpose(2, 0, 1))

    assert actual["image_sizes"].tolist() == [[84, 112]]
    torch.testing.assert_close(actual["pixel_values"][0], expected(cv2.INTER_AREA), rtol=0, atol=1e-6)
    assert (actual["pixel_values"][0] - expected(cv2.INTER_CUBIC)).abs().max() > 0.1
