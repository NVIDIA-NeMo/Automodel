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

"""mRoPE position ids built on the host from the model's ``get_rope_index``."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any

import torch


def compute_mrope_position_ids(
    batch: Mapping[str, Any],
    get_rope_index: Callable[..., tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor | None:
    """Build the mRoPE position ids of a batch with the model's ``get_rope_index``.

    The builder's signature differs between model families, so it gets only the
    arguments it accepts. A builder that requires ``mm_token_type_ids`` gets the
    batch's tensor, or one rebuilt from the bound model config's image and video
    token ids (0 = text, 1 = image, 2 = video) when the batch lacks it.

    Args:
        batch: ``input_ids`` of shape [batch, seq], and optionally
            ``attention_mask`` and ``mm_token_type_ids`` of the same shape,
            ``image_grid_thw`` of shape [images, 3], ``video_grid_thw`` of shape
            [videos, 3] and ``second_per_grid_ts`` of shape [videos]. The grids
            list the media of every row, in row order.
        get_rope_index: Bound ``model.get_rope_index`` callable.

    Returns:
        Position ids of shape [axes, batch, seq], or ``None`` when the builder
        takes no ``input_ids``.
    """
    try:
        sig = inspect.signature(get_rope_index)
    except (ValueError, TypeError):
        return None

    if "input_ids" not in sig.parameters:
        return None

    input_ids = batch["input_ids"]
    all_kwargs = {
        "input_ids": input_ids,
        "image_grid_thw": batch.get("image_grid_thw"),
        "video_grid_thw": batch.get("video_grid_thw"),
        "second_per_grid_ts": batch.get("second_per_grid_ts"),
        "attention_mask": batch.get("attention_mask"),
    }

    if "mm_token_type_ids" in sig.parameters:
        # Newer signatures (e.g. Qwen3-VL) take mm_token_type_ids as a required
        # positional. Pass the processor-produced tensor when present; otherwise
        # build it from the bound model's config token ids, mirroring the
        # pre-embed path in qwen3_5_moe.
        mm_token_type_ids = batch.get("mm_token_type_ids")
        if mm_token_type_ids is None:
            config = getattr(getattr(get_rope_index, "__self__", None), "config", None)
            mm_token_type_ids = torch.zeros_like(input_ids)
            image_token_id = getattr(config, "image_token_id", None)
            video_token_id = getattr(config, "video_token_id", None)
            if image_token_id is not None:
                mm_token_type_ids = mm_token_type_ids.masked_fill(input_ids == image_token_id, 1)
            if video_token_id is not None:
                mm_token_type_ids = mm_token_type_ids.masked_fill(input_ids == video_token_id, 2)
        all_kwargs["mm_token_type_ids"] = mm_token_type_ids

    kwargs = {k: v for k, v in all_kwargs.items() if k in sig.parameters}

    with torch.no_grad():
        position_ids, _ = get_rope_index(**kwargs)
    return position_ids


__all__ = ["compute_mrope_position_ids"]
