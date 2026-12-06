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

"""Native PP media ownership follows document image counts."""

import pytest
import torch

from nemo_automodel.components.datasets.vlm.pp_media import (
    VLM_PP_MEDIA_KEY,
    chunk_vlm_media,
    wrap_vlm_collate_for_pp,
)


@pytest.mark.parametrize("pixel_shape", [(2, 4, 6), (2, 3, 4, 4)])
def test_explicit_counts_override_accidental_batch_size_match(pixel_shape):
    pixels = torch.arange(torch.tensor(pixel_shape).prod()).reshape(pixel_shape)
    grids = torch.tensor([[1, 2, 2], [1, 2, 2]])
    pixel_chunks, grid_chunks = chunk_vlm_media(
        pixels, grids, batch_size=2, n_microbatches=2, n_images_per_sample=torch.tensor([2, 0])
    )
    torch.testing.assert_close(pixel_chunks[0], pixels)
    torch.testing.assert_close(grid_chunks[0], grids)
    assert pixel_chunks[1].shape[0] == grid_chunks[1].shape[0] == 0


def test_four_dimensional_images_follow_unequal_counts():
    pixels = torch.arange(3 * 3 * 4 * 4).reshape(3, 3, 4, 4)
    sizes = torch.tensor([[4, 4], [4, 4], [4, 4]])
    chunks, size_chunks = chunk_vlm_media(
        pixels, sizes, batch_size=2, n_microbatches=2, n_images_per_sample=torch.tensor([1, 2])
    )
    torch.testing.assert_close(chunks[0], pixels[:1])
    torch.testing.assert_close(chunks[1], pixels[1:])
    torch.testing.assert_close(size_chunks[0], sizes[:1])
    torch.testing.assert_close(size_chunks[1], sizes[1:])


@pytest.mark.parametrize("counts,patch_cut,image_cut", [([1, 1], 4, 1), ([2, 0], 12, 2), ([0, 2], 0, 0)])
def test_four_dimensional_flat_patches_follow_image_grids(counts: list[int], patch_cut: int, image_cut: int) -> None:
    """Kimi image patches retain their channel/spatial axes when split for PP."""
    pixels = torch.arange(12 * 3 * 14 * 14).reshape(12, 3, 14, 14)
    grids = torch.tensor([[1, 2, 2], [1, 2, 4]])
    chunks, grid_chunks = chunk_vlm_media(
        pixels, grids, batch_size=2, n_microbatches=2, n_images_per_sample=torch.tensor(counts)
    )
    torch.testing.assert_close(chunks[0], pixels[:patch_cut])
    torch.testing.assert_close(chunks[1], pixels[patch_cut:])
    torch.testing.assert_close(grid_chunks[0], grids[:image_cut])
    torch.testing.assert_close(grid_chunks[1], grids[image_cut:])


@pytest.mark.parametrize("counts", [[1, 1], [0, 2], [0, 1, 1, 0]])
def test_four_dimensional_patches_follow_grid_products(counts):
    pixels = torch.arange(12 * 3 * 14 * 14).reshape(12, 3, 14, 14)
    grids = torch.tensor([[2, 4], [2, 2]])
    first_patches = 0 if counts == [0, 2] else 8
    first_images = 0 if counts == [0, 2] else 1

    chunks, grid_chunks = chunk_vlm_media(
        pixels, grids, batch_size=len(counts), n_microbatches=2, n_images_per_sample=torch.tensor(counts)
    )

    torch.testing.assert_close(chunks[0], pixels[:first_patches])
    torch.testing.assert_close(chunks[1], pixels[first_patches:])
    torch.testing.assert_close(grid_chunks[0], grids[:first_images])
    torch.testing.assert_close(grid_chunks[1], grids[first_images:])


class _RopeIndexSpy:
    """Record the inputs of an mRoPE builder with the Qwen3.5 signature; return positions [3, batch, seq]."""

    def __init__(self):
        self.calls = []

    def __call__(self, input_ids, mm_token_type_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None):
        self.calls.append(
            {
                "input_ids": input_ids,
                "mm_token_type_ids": mm_token_type_ids,
                "image_grid_thw": image_grid_thw,
                "video_grid_thw": video_grid_thw,
                "attention_mask": attention_mask,
            }
        )
        return torch.arange(3 * input_ids.numel()).reshape(3, *input_ids.shape), torch.zeros(input_ids.shape[0], 1)


def test_pp_collate_builds_mrope_positions_from_the_whole_batch():
    """Only the first stage gets the media, so the collate builds every row's positions before splitting it."""
    image_grids = torch.tensor([[1, 2, 2], [1, 2, 4], [1, 4, 2]])  # two images in row 0, one in row 1
    video_grids = torch.tensor([[2, 1, 3]])  # one video in row 1
    batch = {
        "input_ids": torch.arange(12).reshape(2, 6),
        "attention_mask": torch.ones(2, 6, dtype=torch.long),
        "mm_token_type_ids": torch.zeros(2, 6, dtype=torch.long),
        "pixel_values": torch.randn(int(image_grids.prod(dim=1).sum()), 5),
        "image_grid_thw": image_grids,
        "n_images_per_sample": torch.tensor([2, 1]),
        "pixel_values_videos": torch.randn(int(video_grids.prod()), 5),
        "video_grid_thw": video_grids,
        "n_videos_per_sample": torch.tensor([0, 1]),
    }
    get_rope_index = _RopeIndexSpy()

    prepared = wrap_vlm_collate_for_pp(lambda _: batch, n_microbatches=2, get_rope_index=get_rope_index)(None)

    (call,) = get_rope_index.calls
    torch.testing.assert_close(call["input_ids"], torch.arange(12).reshape(2, 6))
    torch.testing.assert_close(call["image_grid_thw"], image_grids)
    torch.testing.assert_close(call["video_grid_thw"], video_grids)
    assert call["mm_token_type_ids"] is prepared["mm_token_type_ids"]
    assert call["attention_mask"] is prepared["attention_mask"]
    torch.testing.assert_close(prepared["position_ids"], torch.arange(36).reshape(3, 2, 6))
    # The media still moves to the first stage's per-microbatch chunks.
    assert "image_grid_thw" not in prepared and VLM_PP_MEDIA_KEY in prepared


def test_pp_collate_builds_mrope_positions_for_a_text_batch():
    """A text batch has no media to split, but the later stages still need its positions."""
    batch = {"input_ids": torch.ones(2, 4, dtype=torch.long), "mm_token_type_ids": torch.zeros(2, 4, dtype=torch.long)}
    get_rope_index = _RopeIndexSpy()

    prepared = wrap_vlm_collate_for_pp(lambda _: batch, n_microbatches=2, get_rope_index=get_rope_index)(None)

    (call,) = get_rope_index.calls
    assert call["image_grid_thw"] is None and call["video_grid_thw"] is None
    assert prepared["position_ids"].shape == (3, 2, 4)


def test_pp_collate_keeps_the_positions_of_a_packed_batch():
    positions = torch.zeros(3, 1, 4, dtype=torch.long)
    batch = {"input_ids": torch.ones(1, 4, dtype=torch.long), "position_ids": positions}
    get_rope_index = _RopeIndexSpy()

    prepared = wrap_vlm_collate_for_pp(lambda _: batch, n_microbatches=1, get_rope_index=get_rope_index)(None)

    assert prepared["position_ids"] is positions
    assert get_rope_index.calls == []


def test_pp_collate_of_a_model_without_mrope_builds_no_positions():
    batch = {"input_ids": torch.ones(1, 4, dtype=torch.long)}

    prepared = wrap_vlm_collate_for_pp(lambda _: batch, n_microbatches=1)(None)

    assert "position_ids" not in prepared
