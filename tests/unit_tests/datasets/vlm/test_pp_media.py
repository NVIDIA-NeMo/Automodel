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
    prepare_vlm_media_for_pp,
    pp_vision_slot_counts,
    vlm_microbatch_kwargs,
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
        # Each row's ids on all three axes, so the positions show which row they came from.
        return input_ids.expand(3, *input_ids.shape).clone(), torch.zeros(input_ids.shape[0], 1)


def test_pp_collate_builds_each_rows_mrope_positions_from_its_own_media():
    """Only the first stage gets the media, so the collate builds every row's positions before splitting it."""
    image_grids = torch.tensor([[1, 2, 2], [1, 2, 4], [1, 4, 2]])  # two images in row 0, one in row 1
    video_grids = torch.tensor([[2, 1, 3]])  # one video in row 1
    attention_mask = torch.ones(2, 6, dtype=torch.long)
    mm_token_type_ids = torch.zeros(2, 6, dtype=torch.long)
    batch = {
        "input_ids": torch.arange(12).reshape(2, 6),
        "attention_mask": attention_mask,
        "mm_token_type_ids": mm_token_type_ids,
        "pixel_values": torch.randn(int(image_grids.prod(dim=1).sum()), 5),
        "image_grid_thw": image_grids,
        "n_images_per_sample": torch.tensor([2, 1]),
        "pixel_values_videos": torch.randn(int(video_grids.prod()), 5),
        "video_grid_thw": video_grids,
        "n_videos_per_sample": torch.tensor([0, 1]),
    }
    get_rope_index = _RopeIndexSpy()

    prepared = wrap_vlm_collate_for_pp(lambda _: batch, n_microbatches=2, get_rope_index=get_rope_index)(None)

    first, second = get_rope_index.calls
    torch.testing.assert_close(first["image_grid_thw"], image_grids[:2])
    assert first["video_grid_thw"] is None
    torch.testing.assert_close(second["image_grid_thw"], image_grids[2:])
    torch.testing.assert_close(second["video_grid_thw"], video_grids)
    for row, call in enumerate((first, second)):
        torch.testing.assert_close(call["input_ids"], torch.arange(12).reshape(2, 6)[row : row + 1])
        torch.testing.assert_close(call["attention_mask"], attention_mask[row : row + 1])
        torch.testing.assert_close(call["mm_token_type_ids"], mm_token_type_ids[row : row + 1])
    torch.testing.assert_close(prepared["position_ids"], torch.arange(12).reshape(2, 6).expand(3, 2, 6))
    # The media still moves to the first stage's per-microbatch chunks.
    assert "image_grid_thw" not in prepared and VLM_PP_MEDIA_KEY in prepared


def test_pp_collate_builds_mrope_positions_for_a_text_batch():
    """A text batch has no media to split, but the later stages still need its positions."""
    batch = {"input_ids": torch.ones(2, 4, dtype=torch.long), "mm_token_type_ids": torch.zeros(2, 4, dtype=torch.long)}
    get_rope_index = _RopeIndexSpy()

    prepared = wrap_vlm_collate_for_pp(lambda _: batch, n_microbatches=2, get_rope_index=get_rope_index)(None)

    assert len(get_rope_index.calls) == 2
    assert all(call["image_grid_thw"] is None and call["video_grid_thw"] is None for call in get_rope_index.calls)
    assert prepared["position_ids"].shape == (3, 2, 4)


def test_pp_collate_keeps_a_masked_fake_image_grid_in_its_row():
    """A text row's fake image must not lend its grid to the next row's image.

    The default collate gives a text row a fake image and masks its vision tokens
    (``mask_fake_vision_tokens_batch``). Qwen3.5's builder skips masked tokens but
    takes the grids in order across rows, so in one call for the batch the next
    row's image would get the fake image's grid: here a 2 x 2 grid for a 3 x 4
    image, which fails, and with equal sizes it silently moves positions.
    """
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    image, vision_start, vision_end = 120, 122, 123
    text = {
        "vocab_size": 128,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "layer_types": ["full_attention"],
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "intermediate_size": 32,
    }
    vision = {
        "depth": 1,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_heads": 2,
        "patch_size": 2,
        "spatial_merge_size": 1,
        "temporal_patch_size": 1,
        "out_hidden_size": 16,
        "num_position_embeddings": 16,
    }
    config = Qwen3_5Config(
        text_config=text,
        vision_config=vision,
        image_token_id=image,
        video_token_id=121,
        vision_start_token_id=vision_start,
        vision_end_token_id=vision_end,
    )
    get_rope_index = Qwen3_5Model(config).get_rope_index
    fake, real = (1, 2, 2), (1, 3, 4)
    input_ids = torch.randint(1, 100, (2, 32), generator=torch.Generator().manual_seed(0))
    for row, (grid, start) in enumerate(((fake, 3), (real, 5))):
        tokens = grid[0] * grid[1] * grid[2]  # spatial_merge_size 1: one token per patch
        input_ids[row, start] = vision_start
        input_ids[row, start + 1 : start + 1 + tokens] = image
        input_ids[row, start + 1 + tokens] = vision_end
    attention_mask = torch.ones_like(input_ids)
    attention_mask[0, torch.isin(input_ids[0], torch.tensor([image, vision_start, vision_end]))] = 0
    mm_token_type_ids = (input_ids == image).long()
    grids = torch.tensor([fake, real])
    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "mm_token_type_ids": mm_token_type_ids,
        "pixel_values": torch.randn(4 + 12, 12),
        "image_grid_thw": grids,
        "n_images_per_sample": torch.tensor([1, 1]),
    }

    prepared = wrap_vlm_collate_for_pp(lambda _: batch, n_microbatches=2, get_rope_index=get_rope_index)(None)

    each_row_alone = [
        get_rope_index(
            input_ids[row : row + 1],
            mm_token_type_ids=mm_token_type_ids[row : row + 1],
            image_grid_thw=grids[row : row + 1],
            attention_mask=attention_mask[row : row + 1],
        )[0]
        for row in range(2)
    ]
    torch.testing.assert_close(prepared["position_ids"], torch.cat(each_row_alone, dim=1))
    image_positions = prepared["position_ids"][:, 1, input_ids[1] == image]
    assert (image_positions[1].unique().numel(), image_positions[2].unique().numel()) == (3, 4)


def test_pp_collate_rejects_media_it_cannot_share_out_among_the_rows():
    """Without per-row counts, each of several rows owns one image."""
    batch = {
        "input_ids": torch.ones(2, 4, dtype=torch.long),
        "mm_token_type_ids": torch.zeros(2, 4, dtype=torch.long),
        "pixel_values": torch.randn(12, 5),
        "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 2], [1, 2, 2]]),
    }

    with pytest.raises(ValueError, match="Cannot share 3 media entries out among 2 rows"):
        wrap_vlm_collate_for_pp(lambda _: batch, n_microbatches=2, get_rope_index=_RopeIndexSpy())(None)


def test_pp_collate_leaves_an_audio_batchs_positions_to_the_model():
    """The batch does not say which row owns each audio clip, so the Omni builder cannot take one row."""
    batch = {
        "input_ids": torch.ones(2, 4, dtype=torch.long),
        "mm_token_type_ids": torch.zeros(2, 4, dtype=torch.long),
        "input_features": torch.randn(3, 8, 10),
        "feature_attention_mask": torch.ones(3, 10, dtype=torch.long),
    }
    get_rope_index = _RopeIndexSpy()

    prepared = wrap_vlm_collate_for_pp(lambda _: batch, n_microbatches=2, get_rope_index=get_rope_index)(None)

    assert "position_ids" not in prepared
    assert get_rope_index.calls == []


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

def test_mixed_media_rows_preserve_empty_slots_and_original_grid_names():
    images = torch.arange(16).view(8, 2)
    videos = torch.arange(24).view(12, 2)
    batch = {
        "pixel_values": images,
        "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 2]]),
        "n_images_per_sample": torch.tensor([0, 2, 0]),
        "pixel_values_videos": videos,
        "video_grid_thw": torch.tensor([[3, 2, 2]]),
        "n_videos_per_sample": torch.tensor([0, 0, 1]),
    }
    prepare_vlm_media_for_pp(batch, batch_size=3, n_microbatches=3)
    rows = vlm_microbatch_kwargs(batch[VLM_PP_MEDIA_KEY])
    assert rows[0] == {}
    assert set(rows[1]) == {"pixel_values", "image_grid_thw"}
    assert set(rows[2]) == {"pixel_values_videos", "video_grid_thw"}
    assert rows[1]["pixel_values"].data_ptr() == images.data_ptr()
    assert rows[2]["pixel_values_videos"].data_ptr() == videos.data_ptr()
    assert rows[1]["image_grid_thw"].shape == (2, 3)
    assert rows[2]["video_grid_thw"].tolist() == [[3, 2, 2]]


def test_only_vision_batch_carries_plans_even_when_all_slots_are_empty():
    from nemo_automodel.components.distributed.multimodal_fsdp import vision_batches

    plans = vision_batches([0, 0, 0, 0, 0, 0], pipeline=True)
    rows = vlm_microbatch_kwargs({"vision_batch": plans, "pixel_values": [None, [], torch.empty(0, 4)]})
    for row, plan in zip(rows, plans, strict=True):
        assert set(row) == {"vision_batch"}
        assert row["vision_batch"] is plan

    with pytest.raises(TypeError):
        vlm_microbatch_kwargs({"pixel_values": plans})


def test_no_columns_and_misaligned_columns():
    assert vlm_microbatch_kwargs({}) is None
    with pytest.raises(ValueError):
        vlm_microbatch_kwargs({"pixel_values": [torch.ones(2, 3)], "image_sizes": []})



def test_pp_vision_slot_counts_keep_unoccupied_microbatches():
    pixels = torch.ones(3, 4)
    empty = pixels[:0]
    chunks = {"pixel_values": [empty, pixels, empty], "pixel_values_videos": [pixels, empty, None]}
    assert pp_vision_slot_counts(chunks, 3) == [0, 1, 1, 0, 0, 0]
    assert pp_vision_slot_counts({}, 3) == [0] * 6
    assert pp_vision_slot_counts({"pixel_values": [[], [pixels]]}, 2) == [0, 0, 1, 0]
    with pytest.raises(ValueError, match="scheduled microbatches"):
        pp_vision_slot_counts(chunks, 2)
