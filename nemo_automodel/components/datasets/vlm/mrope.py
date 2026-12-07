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

import torch


def compute_mrope_position_ids(
    batch: Mapping[str, torch.Tensor],
    get_rope_index: Callable[..., tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor | None:
    """Build the mRoPE position ids of a batch with the model's ``get_rope_index``, one row at a time.

    The builder's signature differs between model families, so it gets only the
    arguments it accepts. A builder that requires ``mm_token_type_ids`` gets the
    batch's tensor, or one rebuilt from the bound model config's image and video
    token ids (0 = text, 1 = image, 2 = video) when the batch lacks it.

    Each row gets only the grids of its own media. The builder skips the tokens
    whose attention mask is 0, but it takes the grids in order across rows, so
    in one call for the whole batch a row's masked fake image (``fake_image.py``)
    would pass its grid on to the next row's image.

    Args:
        batch: ``input_ids`` of shape [batch, seq], and optionally
            ``attention_mask`` and ``mm_token_type_ids`` of the same shape,
            ``image_grid_thw`` of shape [images, 3], ``video_grid_thw`` of shape
            [videos, 3] and ``second_per_grid_ts`` of shape [videos]. The grids
            list the media of every row, in row order; with more than one row,
            ``n_images_per_sample`` and ``n_videos_per_sample`` of shape [batch]
            give each row's share, and without them each row owns one.
        get_rope_index: Bound ``model.get_rope_index`` callable.

    Returns:
        Position ids of shape [axes, batch, seq], or ``None`` when the builder
        takes no ``input_ids``.

    Raises:
        ValueError: If the media counts do not share the grids out among the rows.
    """
    try:
        sig = inspect.signature(get_rope_index)
    except (ValueError, TypeError):
        return None

    if "input_ids" not in sig.parameters:
        return None

    input_ids = batch["input_ids"]
    rows = input_ids.shape[0]
    mm_token_type_ids = None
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

    attention_mask = batch.get("attention_mask")
    image_grids = _media_of_rows(batch.get("image_grid_thw"), batch.get("n_images_per_sample"), rows)
    video_counts = batch.get("n_videos_per_sample")
    video_grids = _media_of_rows(batch.get("video_grid_thw"), video_counts, rows)
    video_seconds = _media_of_rows(batch.get("second_per_grid_ts"), video_counts, rows)

    positions = []
    for row in range(rows):
        all_kwargs = {
            "input_ids": input_ids[row : row + 1],
            "image_grid_thw": image_grids[row],
            "video_grid_thw": video_grids[row],
            "second_per_grid_ts": video_seconds[row],
            "attention_mask": None if attention_mask is None else attention_mask[row : row + 1],
            "mm_token_type_ids": None if mm_token_type_ids is None else mm_token_type_ids[row : row + 1],
        }
        kwargs = {k: v for k, v in all_kwargs.items() if k in sig.parameters}
        with torch.no_grad():
            row_positions, _ = get_rope_index(**kwargs)
        positions.append(row_positions)
    return torch.cat(positions, dim=1)


def _media_of_rows(media: torch.Tensor | None, counts: torch.Tensor | None, rows: int) -> list[torch.Tensor | None]:
    """Share per-media entries, such as grids, out among the rows that own them.

    Args:
        media: Entries of shape [media, ...], in row order, or ``None``.
        counts: Entries per row, of shape [rows], or ``None`` for one per row.
            A single row owns every entry.
        rows: Rows in the batch.

    Returns:
        Each row's entries, or ``None`` for a row without any.

    Raises:
        ValueError: If the counts do not share out the entries exactly.
    """
    if media is None:
        return [None] * rows
    if rows == 1:
        return [media]
    shares = [1] * rows if counts is None else counts.reshape(-1).tolist()
    if len(shares) != rows or sum(shares) != len(media):
        raise ValueError(
            f"Cannot share {len(media)} media entries out among {rows} rows with counts {shares}; "
            "a batch with more than one row needs n_images_per_sample / n_videos_per_sample."
        )
    per_row: list[torch.Tensor | None] = []
    start = 0
    for share in shares:
        per_row.append(media[start : start + share] if share else None)
        start += share
    return per_row


__all__ = ["compute_mrope_position_ids"]
