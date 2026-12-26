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

"""Per-image seeds for processor-owned image augmentation (meta-dataset ``data_augment``).

``make_meta_dataset`` flags every sample of a source configured with
``"data_augment": true``. Before such a sample is tokenized, each of its images gets an
``augment_seed``; a processor that implements ``augmented_image_size(height, width, seed)``
then resizes the image to that size. Only the processor knows its patch geometry, so it
owns the augmentation rule.

A seed depends only on the sample's ``augment_key``, or its dataset index if it has none,
and the image's position in the sample. Packing estimates and tokenization therefore agree on every image's size, a
sample keeps its geometry across epochs, and repeated copies of a sample draw
independently.
"""

import hashlib
import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import ProcessorMixin

logger = logging.getLogger(__name__)

_warned_processors: set[str] = set()


def image_augment_seed(sample_index: int, image_index: int) -> int:
    """Return a stable 64-bit seed for one image of one sample, the same in every process."""
    digest = hashlib.sha256(f"data_augment:{sample_index}:{image_index}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def attach_image_augment_seeds(
    conversation: Sequence[dict[str, Any]], sample_index: int, processor: "ProcessorMixin | None"
) -> list[dict[str, Any]]:
    """Return a copy of ``conversation`` in which every image item carries an ``augment_seed``.

    Args:
        conversation: Chat messages of a sample flagged with ``data_augment``; not mutated.
        sample_index: The sample's ``augment_key``, or its index in the dataset that the
            packer and the tokenizing wrapper share.
        processor: The model's processor. Without ``augmented_image_size`` it cannot
            augment, so the conversation is returned unchanged and a warning is logged once.

    Returns:
        New message and image-item dicts; text items and media values are shared.
    """
    if getattr(processor, "augmented_image_size", None) is None:
        name = type(processor).__name__
        if name not in _warned_processors:
            _warned_processors.add(name)
            logger.warning("data_augment is set, but %s does not implement image augmentation; ignoring it.", name)
        return list(conversation)
    image_index = 0
    output = []
    for message in conversation:
        content = message.get("content")
        if isinstance(content, list):
            items = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "image":
                    item = {**item, "augment_seed": image_augment_seed(sample_index, image_index)}
                    image_index += 1
                items.append(item)
            message = {**message, "content": items}
        output.append(message)
    return output
