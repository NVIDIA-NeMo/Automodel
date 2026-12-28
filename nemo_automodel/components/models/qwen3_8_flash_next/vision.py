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

"""Image inputs of Qwen3.8-Flash-Next: the vision tower and multimodal rotary positions.

The reference vision stack of this family (``Qwen4ExpVisionModel`` in Transformers)
is the Qwen3.5-MoE tower with different sizes only, so the released
``Qwen3_5MoeVisionModel`` is used as is. Video inputs are not implemented.
"""

from __future__ import annotations

import torch
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeVisionConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeVisionModel

from nemo_automodel.components.models.qwen3_5_moe.model import Fp32SafeQwen3_5MoeVisionRotaryEmbedding

from .config import Qwen3_8_FlashNextVisionConfig

_TEXT_TOKEN_TYPE = 0
_IMAGE_TOKEN_TYPE = 1


class Qwen3_8_FlashNextVisionModel(Qwen3_5MoeVisionModel):
    """Qwen3-VL-style vision tower: 3D patch embedding, 2D rotary blocks and a 2x2 patch merger.

    Args:
        config: Vision architecture configuration. ``deepstack_visual_indexes``
            must be empty: the tower returns only its final merged features.

    Tensor layout:
        ``forward(hidden_states, grid_thw)`` takes flattened patches
        ``[patches, in_channels * temporal_patch_size * patch_size * patch_size]``
        of every image in order and the per-image unmerged patch grid
        ``[images, 3]`` as (frames, height, width). ``pooler_output`` holds the
        merged features ``[patches / spatial_merge_size ** 2, out_hidden_size]``
        in the same order; ``last_hidden_state`` is ``[patches, hidden_size]``.
    """

    def __init__(self, config: Qwen3_8_FlashNextVisionConfig) -> None:
        if config.deepstack_visual_indexes:
            raise NotImplementedError(
                "Qwen3.8-Flash-Next vision deepstack features are not implemented; "
                f"got deepstack_visual_indexes={config.deepstack_visual_indexes}"
            )
        hf_config = Qwen3_5MoeVisionConfig(
            depth=config.depth,
            hidden_size=config.hidden_size,
            hidden_act=config.hidden_act,
            intermediate_size=config.intermediate_size,
            num_heads=config.num_heads,
            in_channels=config.in_channels,
            patch_size=config.patch_size,
            spatial_merge_size=config.spatial_merge_size,
            temporal_patch_size=config.temporal_patch_size,
            out_hidden_size=config.out_hidden_size,
            num_position_embeddings=config.num_position_embeddings,
            initializer_range=config.initializer_range,
        )
        super().__init__(hf_config)
        # The rotary frequencies must survive a BF16 cast of the tower in FP32.
        self.rotary_pos_emb = Fp32SafeQwen3_5MoeVisionRotaryEmbedding(hf_config)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Initialize every weight and the rotary frequencies with the reference initializer."""
        self.apply(self._init_weights)


def qwen3_8_flash_next_image_position_ids(
    mm_token_type_ids: torch.Tensor,
    image_grid_thw: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    spatial_merge_size: int,
) -> torch.Tensor:
    """Build the three-axis rotary positions of rows that mix text and images.

    Each row is read left to right over its valid tokens with a running start
    position. A text run of ``n`` tokens takes the next ``n`` positions on all
    three axes. An image whose merged grid is ``(frames, rows, cols)`` and that
    starts at position ``p`` gets ``p + frame`` on the temporal axis,
    ``p + row`` on the height axis and ``p + col`` on the width axis, in
    frame, row, column raster order; the token after it continues at
    ``p + max(rows, cols)``. Padding keeps position zero on every axis.

    Args:
        mm_token_type_ids: Integer tensor ``[batch, sequence]``; 0 marks a text
            token and 1 an image placeholder.
        image_grid_thw: Integer tensor ``[images, 3]`` with the unmerged
            (frames, height, width) patch counts of every image, in order of
            appearance over the rows of the batch.
        attention_mask: Optional tensor ``[batch, sequence]``; nonzero marks a
            real token. ``None`` treats every token as real.
        spatial_merge_size: Side of the square of patches merged into one
            language token.

    Returns:
        Long tensor ``[3, batch, sequence]`` on the device of
        ``mm_token_type_ids``, with axis 0 ordered (temporal, height, width).

    Raises:
        ValueError: If an image placeholder run does not have the token count of
            its grid, or the number of runs differs from the number of grids.
        NotImplementedError: If a token type other than text or image appears, or
            a grid has more than one frame.
    """
    token_types = mm_token_type_ids.detach().cpu()
    valid = None if attention_mask is None else attention_mask.detach().bool().cpu()
    grids = image_grid_thw.tolist()
    positions = torch.zeros(3, *token_types.shape, dtype=torch.long)
    next_grid = 0
    for row in range(token_types.shape[0]):
        row_types = token_types[row] if valid is None else token_types[row][valid[row]]
        kinds, counts = torch.unique_consecutive(row_types, return_counts=True)
        start = 0
        pieces: list[torch.Tensor] = []
        for kind, count in zip(kinds.tolist(), counts.tolist()):
            if kind == _TEXT_TOKEN_TYPE:
                pieces.append((start + torch.arange(count)).expand(3, -1))
                start += count
            elif kind == _IMAGE_TOKEN_TYPE:
                if next_grid == len(grids):
                    raise ValueError(f"image_grid_thw has {len(grids)} grids but the batch has more image runs")
                frames, height, width = grids[next_grid]
                next_grid += 1
                if frames != 1:
                    # A multi-frame grid is a video: its text continues after the last temporal position.
                    raise NotImplementedError(f"Qwen3.8-Flash-Next image grids have one frame; got frames={frames}")
                rows, cols = height // spatial_merge_size, width // spatial_merge_size
                if frames * rows * cols != count:
                    raise ValueError(
                        f"an image run of {count} placeholder tokens does not match its grid "
                        f"(frames={frames}, height={height}, width={width}, spatial_merge_size={spatial_merge_size})"
                    )
                frame_index = torch.arange(frames).repeat_interleave(rows * cols)
                row_index = torch.arange(rows).repeat_interleave(cols).repeat(frames)
                col_index = torch.arange(cols).repeat(frames * rows)
                pieces.append(start + torch.stack((frame_index, row_index, col_index)))
                start += max(rows, cols)
            else:
                raise NotImplementedError(
                    f"Qwen3.8-Flash-Next supports text (0) and image (1) token types only; got {kind}"
                )
        if not pieces:
            continue
        row_positions = torch.cat(pieces, dim=1)
        if valid is None:
            positions[:, row] = row_positions
        else:
            positions[:, row, valid[row]] = row_positions
    if next_grid != len(grids):
        raise ValueError(f"image_grid_thw has {len(grids)} grids but the batch has {next_grid} image runs")
    return positions.to(mm_token_type_ids.device)


def qwen3_8_flash_next_image_feature_index(
    input_ids: torch.Tensor,
    image_grid_thw: torch.Tensor,
    *,
    image_token_id: int,
    spatial_merge_size: int,
    document: torch.Tensor | None = None,
) -> torch.Tensor:
    """Number the image placeholder tokens of whole rows in the order of the image features.

    Context parallelism slices the sequence, so a rank can hold only part of an image's
    placeholder run and cannot count the features of the whole batch on its own. Numbering the
    tokens here, on the whole rows, gives every token the index of its feature; the
    context-parallel sharder then slices that tensor with the sequence and each rank reads the
    features of its own tokens.

    Args:
        input_ids: Token IDs of shape ``[batch, sequence]``: whole rows, before any
            context-parallel slicing.
        image_grid_thw: Integer tensor ``[images, 3]`` with the unmerged
            (frames, height, width) patch counts of every image, in order of appearance.
        image_token_id: ID of the image placeholder token.
        spatial_merge_size: Side of the square of patches merged into one language token.
        document: Optional integer tensor ``[batch, sequence]`` with a number shared by the
            tokens of one document and negative at padding. An image's placeholders must then
            lie inside one document.

    Returns:
        Long tensor ``[batch, sequence]``: at an image placeholder the index of its feature
        among the features of all images, and -1 elsewhere.

    Raises:
        ValueError: If an image's placeholder run does not have the token count of its grid,
            crosses a document boundary, or the number of runs differs from the number of grids.
    """
    device = input_ids.device
    is_image = (input_ids == image_token_id).to(torch.long)
    grids = image_grid_thw.tolist()
    index = torch.full(input_ids.shape, -1, dtype=torch.long, device=device)
    next_grid = 0
    feature = 0
    for row in range(input_ids.shape[0]):
        kinds, counts = torch.unique_consecutive(is_image[row], return_counts=True)
        start = 0
        for kind, count in zip(kinds.tolist(), counts.tolist()):
            if kind == 0:
                start += count
                continue
            if next_grid == len(grids):
                raise ValueError(f"image_grid_thw has {len(grids)} grids but the batch has more image runs")
            frames, height, width = grids[next_grid]
            next_grid += 1
            rows, cols = height // spatial_merge_size, width // spatial_merge_size
            if frames * rows * cols != count:
                raise ValueError(
                    f"an image run of {count} placeholder tokens does not match its grid "
                    f"(frames={frames}, height={height}, width={width}, spatial_merge_size={spatial_merge_size})"
                )
            if document is not None:
                segment = document[row, start : start + count]
                if bool((segment != segment[0]).any()) or int(segment[0]) < 0:
                    raise ValueError(
                        "an image's placeholder tokens must lie inside one document; "
                        "its run crosses a document boundary or padding"
                    )
            index[row, start : start + count] = torch.arange(feature, feature + count, device=device)
            feature += count
            start += count
    if next_grid != len(grids):
        raise ValueError(f"image_grid_thw has {len(grids)} grids but the batch has {next_grid} image runs")
    return index
