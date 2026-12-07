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

"""Image-text processor of Qwen3.8-Flash-Next models, assembled from Transformers classes."""

from __future__ import annotations

from typing import TypedDict

from transformers import AutoImageProcessor, AutoTokenizer, AutoVideoProcessor, Qwen3VLProcessor

_COMPAT_TOKENIZER_SUBFOLDER = "tokenizer-compat"


class Qwen3_8_FlashNextImageSize(TypedDict):
    """Bounds on the resized area of one image, in pixels (height times width, not edge lengths).

    With 16-pixel patches merged 2x2, one image yields its resized area divided by 1024 placeholder tokens.
    """

    shortest_edge: int
    longest_edge: int


def load_qwen3_8_flash_next_processor(
    pretrained_model_name_or_path: str,
    *,
    size: Qwen3_8_FlashNextImageSize | None = None,
) -> Qwen3VLProcessor:
    """Assemble the image-text processor of a checkpoint from Transformers classes.

    The tokenizer and its chat template are read from the ``tokenizer-compat``
    subfolder; the image and video processors are read from the checkpoint root.

    Args:
        pretrained_model_name_or_path: Local directory or hub id of the checkpoint.
        size: Per-image area bounds replacing the ones in the checkpoint's
            ``preprocessor_config.json``; ``None`` keeps the checkpoint's bounds.

    Returns:
        Processor whose tokenizer and chat template come from ``tokenizer-compat/``.

    Raises:
        ValueError: If the ``tokenizer-compat/`` tokenizer carries no chat template.
    """
    tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path, subfolder=_COMPAT_TOKENIZER_SUBFOLDER)
    if tokenizer.chat_template is None:
        raise ValueError(
            f"{pretrained_model_name_or_path}/{_COMPAT_TOKENIZER_SUBFOLDER} has no chat template; "
            "the image-text processor cannot render conversations without one"
        )
    if size is None:
        image_processor = AutoImageProcessor.from_pretrained(pretrained_model_name_or_path)
    else:
        image_processor = AutoImageProcessor.from_pretrained(
            pretrained_model_name_or_path,
            size={"shortest_edge": int(size["shortest_edge"]), "longest_edge": int(size["longest_edge"])},
        )
    return Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=AutoVideoProcessor.from_pretrained(pretrained_model_name_or_path),
        chat_template=tokenizer.chat_template,
    )
