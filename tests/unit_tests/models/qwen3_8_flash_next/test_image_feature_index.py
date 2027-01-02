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
"""CPU tests for the image-feature numbering that context parallelism shards.

The numbering is made on whole rows and sliced with the sequence, so the property these
tests pin down is that a slice of it addresses the same features as the whole-row
numbering: a rank reads ``features[index[slice]]`` and gets the features of its own
placeholder tokens, in order, including when an image's run straddles the shard boundary.
"""

import pytest
import torch

from nemo_automodel.components.models.qwen3_8_flash_next.vision import (
    qwen3_8_flash_next_image_feature_index,
)

IMAGE_TOKEN_ID = 7
MERGE = 2


def _row(*pieces: int, text: int = 1, image: int = IMAGE_TOKEN_ID) -> torch.Tensor:
    """Build one row that alternates runs: text, image, text, image, ...

    ``_row(3, 4, 2)`` is three text tokens, four image placeholders and two text tokens.
    """
    tokens: list[int] = []
    for position, size in enumerate(pieces):
        tokens.extend([text if position % 2 == 0 else image] * size)
    return torch.tensor(tokens)


def _grid(frames: int, height: int, width: int) -> list[int]:
    return [frames, height, width]


def _index(input_ids: torch.Tensor, image_grid_thw: torch.Tensor, **kwargs) -> torch.Tensor:
    return qwen3_8_flash_next_image_feature_index(
        input_ids,
        image_grid_thw,
        image_token_id=IMAGE_TOKEN_ID,
        spatial_merge_size=MERGE,
        **kwargs,
    )


def test_numbers_every_placeholder_in_feature_order():
    # 4 x 4 patches with a merge of two give 2 x 2 = 4 features; two images give eight.
    input_ids = torch.stack([_row(3, 4, 2, 4)])
    image_grid_thw = torch.tensor([_grid(1, 4, 4), _grid(1, 4, 4)])

    index = _index(input_ids, image_grid_thw)

    assert index.shape == input_ids.shape
    assert index[0, :3].tolist() == [-1, -1, -1]
    assert index[0, 3:7].tolist() == [0, 1, 2, 3]
    assert index[0, 7:9].tolist() == [-1, -1]
    assert index[0, 9:13].tolist() == [4, 5, 6, 7]


def test_a_slice_reads_the_features_of_its_own_tokens():
    # The shard boundary falls inside the image's run: rank 0 keeps tokens 0..4 and rank 1
    # keeps 5..8, so the two ranks share the four features of that one image.
    input_ids = torch.stack([_row(2, 4, 3)])
    image_grid_thw = torch.tensor([_grid(1, 4, 4)])
    features = torch.arange(4).float().unsqueeze(-1)  # one feature per placeholder, hidden of one

    index = _index(input_ids, image_grid_thw)
    rank0, rank1 = index[:, :5], index[:, 5:]

    assert rank0[0, 2:5].tolist() == [0, 1, 2]
    assert rank1[0, :2].tolist() == [3, -1]
    # A rank reads the features its own numbering points at, out of the global tensor.
    assert features[rank1[rank1 >= 0]].squeeze(-1).tolist() == [3.0]


def test_rows_are_numbered_over_the_whole_batch():
    # Two rows of one image each: the second row continues the numbering of the first.
    # The trailing text token pads the second row to the length of the first.
    input_ids = torch.stack([_row(2, 4), _row(1, 4, 1)])
    image_grid_thw = torch.tensor([_grid(1, 4, 4), _grid(1, 4, 4)])

    index = _index(input_ids, image_grid_thw)

    assert index[0, 2:].tolist() == [0, 1, 2, 3]
    assert index[1].tolist() == [-1, 4, 5, 6, 7, -1]


def test_a_run_that_does_not_match_its_grid_is_rejected():
    input_ids = torch.stack([_row(0, 3)])  # three placeholders for a grid of four features
    image_grid_thw = torch.tensor([_grid(1, 4, 4)])

    with pytest.raises(ValueError, match="does not match its grid"):
        _index(input_ids, image_grid_thw)


def test_more_runs_than_grids_is_rejected():
    input_ids = torch.stack([_row(4, 4, 4, 4)])  # two image runs, one grid
    image_grid_thw = torch.tensor([_grid(1, 4, 4)])

    with pytest.raises(ValueError, match="more image runs"):
        _index(input_ids, image_grid_thw)


def test_fewer_runs_than_grids_is_rejected():
    input_ids = torch.stack([_row(5)])  # no image run, two grids
    image_grid_thw = torch.tensor([_grid(1, 4, 4), _grid(1, 4, 4)])

    with pytest.raises(ValueError, match="image runs"):
        _index(input_ids, image_grid_thw)


def test_a_run_crossing_a_document_boundary_is_rejected():
    # Packed rows number their documents; an image must not straddle two of them.
    input_ids = torch.stack([_row(2, 2)])
    image_grid_thw = torch.tensor([_grid(1, 2, 4)])  # 1 x 2 = 2 features
    document = torch.tensor([[0, 0, 0, 1]])

    with pytest.raises(ValueError, match="inside one document"):
        _index(input_ids, image_grid_thw, document=document)


def test_a_run_inside_one_document_is_accepted():
    input_ids = torch.stack([_row(1, 4, 1)])
    image_grid_thw = torch.tensor([_grid(1, 4, 4)])
    document = torch.tensor([[0, 0, 0, 0, 0, 1]])

    index = _index(input_ids, image_grid_thw, document=document)

    assert index[0, 1:5].tolist() == [0, 1, 2, 3]


def test_no_placeholders_and_no_grids():
    input_ids = torch.stack([_row(5)])
    image_grid_thw = torch.zeros((0, 3), dtype=torch.long)

    index = _index(input_ids, image_grid_thw)

    assert bool((index == -1).all())
