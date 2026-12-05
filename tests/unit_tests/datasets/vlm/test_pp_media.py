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
    chunk_vlm_media,
    prepare_vlm_media_for_pp,
    prepare_vlm_mrope_positions_for_pp,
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
    """Record the keyword inputs of a model's mRoPE builder and return positions [3, batch, sequence]."""

    def __init__(self):
        self.calls = []

    def __call__(self, input_ids, **kwargs):
        self.calls.append(kwargs)
        return torch.arange(3 * input_ids.numel()).reshape(3, *input_ids.shape), torch.zeros(input_ids.shape[0], 1)


@pytest.mark.parametrize("grid_key", ["image_grid_thw", "image_grid_hws"])
def test_mrope_positions_for_pp_come_from_the_whole_batch(grid_key):
    """The positions are built once for the whole batch, from the grids that PP split into microbatches."""
    image_grids = torch.tensor([[1, 2, 2], [1, 2, 4], [1, 4, 2]])  # two images in row 0, one in row 1
    video_grids = torch.tensor([[2, 1, 3]])  # one video in row 1
    batch = {
        "input_ids": torch.arange(12).reshape(2, 6),
        "attention_mask": torch.ones(2, 6, dtype=torch.long),
        "mm_token_type_ids": torch.zeros(2, 6, dtype=torch.long),
        "pixel_values": torch.randn(int(image_grids.prod(dim=1).sum()), 5),
        # Some processors give (height, width) grids for single-frame images.
        grid_key: image_grids if grid_key == "image_grid_thw" else image_grids[:, 1:],
        "n_images_per_sample": torch.tensor([2, 1]),
        "pixel_values_videos": torch.randn(int(video_grids.prod()), 5),
        "video_grid_thw": video_grids,
        "n_videos_per_sample": torch.tensor([0, 1]),
    }
    batch = prepare_vlm_media_for_pp(batch, batch_size=2, n_microbatches=2)
    get_rope_index = _RopeIndexSpy()

    prepared = prepare_vlm_mrope_positions_for_pp(batch, get_rope_index=get_rope_index)

    (call,) = get_rope_index.calls
    torch.testing.assert_close(call["image_grid_thw"], image_grids)
    torch.testing.assert_close(call["video_grid_thw"], video_grids)
    assert call["mm_token_type_ids"] is batch["mm_token_type_ids"]
    assert call["attention_mask"] is batch["attention_mask"]
    torch.testing.assert_close(prepared["position_ids"], torch.arange(36).reshape(3, 2, 6))
    assert "position_ids" not in batch


def test_mrope_positions_for_pp_of_a_text_batch_need_no_grids():
    """A text batch has no media chunks; its positions are built without grids."""
    batch = {"input_ids": torch.ones(2, 4, dtype=torch.long), "mm_token_type_ids": torch.zeros(2, 4, dtype=torch.long)}
    get_rope_index = _RopeIndexSpy()

    prepared = prepare_vlm_mrope_positions_for_pp(batch, get_rope_index=get_rope_index)

    (call,) = get_rope_index.calls
    assert call["image_grid_thw"] is None
    assert call["video_grid_thw"] is None
    assert prepared["position_ids"].shape == (3, 2, 4)


@pytest.mark.parametrize(
    "batch",
    [
        # Packed batches carry the positions the dataset built.
        {
            "input_ids": torch.ones(1, 4, dtype=torch.long),
            "mm_token_type_ids": torch.zeros(1, 4, dtype=torch.long),
            "position_ids": torch.zeros(3, 1, 4, dtype=torch.long),
        },
        # Without token types the model does not build mRoPE positions either.
        {"input_ids": torch.ones(1, 4, dtype=torch.long)},
    ],
)
def test_mrope_positions_for_pp_leave_the_batch_unchanged(batch):
    get_rope_index = _RopeIndexSpy()

    assert prepare_vlm_mrope_positions_for_pp(batch, get_rope_index=get_rope_index) is batch
    assert get_rope_index.calls == []
