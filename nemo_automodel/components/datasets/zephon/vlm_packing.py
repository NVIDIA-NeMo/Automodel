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

"""Tensor-only pack callback deserialized by Zephon's image pack workers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from nemo_automodel.components.datasets.vlm.preprocessing import merge_vlm_documents

if TYPE_CHECKING:
    from nemo_automodel.components.datasets.vlm.datasets import EncodedVlmDocument


def merge_image_documents(
    documents: list[EncodedVlmDocument], *, fake_document: EncodedVlmDocument | None = None
) -> dict[str, torch.Tensor | int | None]:
    """Assemble complete documents chosen by ``pack_sequences`` without shifting.

    Args:
        documents: Encoded documents: IDs, labels and eligibility [sequence],
            scalar/multi-axis positions [sequence] or [position_axes, sequence],
            pixels [patches, features], [images, patches, features], or
            [images, channels, height, width]; grids [images, 3]; optional image
            positions [images, patches, 2], sizes [images, 2], and token types
            [sequence]. No document is mutated.
        fake_document: Optional pre-encoded, entirely excluded document with the
            same layouts. Prepend it only when the pack has no real image.
            Packing capacity must already reserve its complete token length.

    Returns:
        Unshifted flat token/mask/scalar-boundary tensors [tokens], model positions
        [tokens] or [position_axes, tokens], pixels/grids/image positions concatenated
        in document order, and independent processor eligibility [tokens].
        The synthetic-to-first-real transition is never supervised. Other real
        document starts retain their existing loss policy. This is a payload, not a batch.
    """
    has_image = any(
        document.get("pixel_values") is not None and document["pixel_values"].shape[0] for document in documents
    )
    fake_length = 0
    if fake_document is not None and not has_image:
        fake_length = len(fake_document["input_ids"])
        documents = [fake_document, *documents]
    # Zephon constructs shifted targets and document IDs from loss masks and positions.
    merged = merge_vlm_documents(
        documents,
        padding_idx=0,
        has_mrope=documents[0]["position_ids"].ndim == 2,
        return_labels=False,
        return_attention_mask=False,
    )
    loss_mask = torch.cat([document["labels"].ne(-100) for document in documents])
    if fake_length:
        # Prepending synthetic context must not add a target that the normal shift discards.
        loss_mask[fake_length] = False
    # Scalar resets are packing boundaries; mRoPE coordinates are never boundaries.
    return {
        "input_ids": merged["input_ids"],
        "loss_mask": loss_mask,
        "positions": torch.cat([torch.arange(length) for length in merged["seq_lens"]]),
        "model_position_ids": merged["position_ids"],
        "mm_token_type_ids": merged["mm_token_type_ids"],
        "pixel_values": merged["pixel_values"],
        "image_grid_thw": merged["image_grid_thw"],
        "image_position_ids": merged["image_position_ids"],
        "image_sizes": merged.get("image_sizes"),
        "n_images_per_sample": merged["n_images"],
        "processor_attention_mask": torch.cat([d["attention_mask"] for d in documents]).bool(),
    }
