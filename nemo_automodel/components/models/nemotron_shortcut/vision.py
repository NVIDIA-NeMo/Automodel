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
#
# Provenance: the vision tower and the multimodal projector follow the Pixtral encoder and the Mistral3 projector of
# Hugging Face Transformers at tag v5.22.2, commit 6d195c6262a0ac2ef44f7b9a308617562286ff45:
# https://github.com/huggingface/transformers/blob/6d195c6262a0ac2ef44f7b9a308617562286ff45/src/transformers/models/pixtral/modeling_pixtral.py
# (``PixtralVisionModel``, its layers and its rotary embedding), Copyright 2024 Mistral and the HuggingFace Inc. team;
# https://github.com/huggingface/transformers/blob/6d195c6262a0ac2ef44f7b9a308617562286ff45/src/transformers/models/mistral3/modeling_mistral3.py
# (``Mistral3PatchMerger``, ``Mistral3MultiModalProjector``), Copyright 2025 HuggingFace Inc. team.
# Both files are under the Apache License 2.0.

"""Vision tower and multimodal projector of Nemotron Shortcut, and the placement of image features in the token rows.

The tower is a Pixtral encoder: a patch convolution, a norm, and pre-norm blocks of full self-attention with an
axial rotary embedding and a gated MLP. Every image is encoded on its own, so its features do not depend on the
other images of the batch. The projector norms the patch features, merges every ``spatial_merge_size`` squared
patches into one, and maps the result to the text width. Module names follow the checkpoint.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN

from nemo_automodel.components.models.common import BackendConfig, initialize_rms_norm_module
from nemo_automodel.components.models.nemotron_shortcut.config import Nemotron4Config, Nemotron4VisionConfigDict

_NORM_EPS = 1e-5


def _rotate(tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the pairs (i, i + width / 2) of the last axis by the angles whose cosine and sine are given."""
    first, second = tensor.chunk(2, dim=-1)
    return tensor * cos + torch.cat((-second, first), dim=-1) * sin


class Nemotron4VisionAttention(nn.Module):
    """Full self-attention over the patches of one image, with rotated queries and keys."""

    def __init__(self, hidden_size: int, num_heads: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)

    def forward(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Attend among the patches of one image.

        Args:
            hidden: Tensor of shape [patches, hidden].
            cos: Tensor of shape [patches, head_dim], the cosines of the rotary angles.
            sin: Tensor of shape [patches, head_dim], the sines of the rotary angles.

        Returns:
            Tensor of shape [patches, hidden].
        """
        patches = hidden.shape[0]
        # [heads, patches, head_dim]
        query = _rotate(self.q_proj(hidden).view(patches, self.num_heads, -1).transpose(0, 1), cos, sin)
        key = _rotate(self.k_proj(hidden).view(patches, self.num_heads, -1).transpose(0, 1), cos, sin)
        value = self.v_proj(hidden).view(patches, self.num_heads, -1).transpose(0, 1)
        # With a batch axis: the fused kernels that context parallelism restricts attention to take no 3-D input.
        attended = F.scaled_dot_product_attention(query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0))[0]
        return self.o_proj(attended.transpose(0, 1).reshape(patches, -1))


class Nemotron4VisionMLP(nn.Module):
    """Gated MLP: ``down_proj(act(gate_proj(x)) * up_proj(x))``."""

    def __init__(self, hidden_size: int, intermediate_size: int, activation: str, dtype: torch.dtype) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)
        self.act_fn = ACT2FN[activation]

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Map a tensor of shape [..., hidden] to the same shape."""
        return self.down_proj(self.act_fn(self.gate_proj(hidden)) * self.up_proj(hidden))


class Nemotron4VisionLayer(nn.Module):
    """Pre-norm attention and MLP, each added to its input."""

    def __init__(self, config: Nemotron4VisionConfigDict, backend: BackendConfig, dtype: torch.dtype) -> None:
        super().__init__()
        hidden_size = config["hidden_size"]
        self.attention_norm = initialize_rms_norm_module(backend.rms_norm, hidden_size, eps=_NORM_EPS, dtype=dtype)
        self.feed_forward = Nemotron4VisionMLP(hidden_size, config["intermediate_size"], config["hidden_act"], dtype)
        self.attention = Nemotron4VisionAttention(hidden_size, config["num_attention_heads"], dtype)
        self.ffn_norm = initialize_rms_norm_module(backend.rms_norm, hidden_size, eps=_NORM_EPS, dtype=dtype)

    def forward(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Map the patches of one image, a tensor of shape [patches, hidden], to the same shape."""
        hidden = hidden + self.attention(self.attention_norm(hidden), cos, sin)
        return hidden + self.feed_forward(self.ffn_norm(hidden))


class Nemotron4VisionTransformer(nn.Module):
    """The tower's blocks, under the checkpoint's ``transformer.layers`` prefix."""

    def __init__(self, config: Nemotron4VisionConfigDict, backend: BackendConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            Nemotron4VisionLayer(config, backend, dtype) for _ in range(config["num_hidden_layers"])
        )


class Nemotron4VisionTower(nn.Module):
    """Pixtral image encoder: one feature of width ``hidden_size`` per ``patch_size`` squared pixels."""

    def __init__(self, config: Nemotron4VisionConfigDict, backend: BackendConfig, dtype: torch.dtype) -> None:
        super().__init__()
        rope = config["rope_parameters"]
        hidden_size, heads = config["hidden_size"], config["num_attention_heads"]
        head_dim = config.get("head_dim", hidden_size // heads)
        if rope["rope_type"] != "axial":
            raise ValueError(
                f"Nemotron Shortcut vision tower implements the axial rotary embedding, not {rope['rope_type']!r}"
            )
        if config.get("model_type", "pixtral") != "pixtral" or config.get("attention_dropout", 0.0):
            raise ValueError(
                "Nemotron Shortcut vision tower implements the Pixtral encoder without attention dropout, not "
                f"model_type {config.get('model_type')!r} with attention_dropout {config.get('attention_dropout')}"
            )
        if head_dim * heads != hidden_size or head_dim % 4:
            raise ValueError(
                f"Nemotron Shortcut vision tower needs hidden_size = heads * head_dim with head_dim a multiple of 4, got "
                f"{hidden_size}, {heads} and {head_dim}"
            )
        self.patch_size = config["patch_size"]
        self.patch_conv = nn.Conv2d(
            config["num_channels"], hidden_size, self.patch_size, stride=self.patch_size, bias=False, dtype=dtype
        )
        self.ln_pre = initialize_rms_norm_module(backend.rms_norm, hidden_size, eps=_NORM_EPS, dtype=dtype)
        self.transformer = Nemotron4VisionTransformer(config, backend, dtype)
        self.head_dim, self.rope_theta = head_dim, rope["rope_theta"]

    def rotary(self, rows: int, columns: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the cosines and sines of the rotary angles of a patch grid.

        Args:
            rows: Patch rows of the image.
            columns: Patch columns of the image.
            dtype: Dtype of the result; the angles are computed in FP32.

        Returns:
            Two tensors of shape [rows * columns, head_dim], patches in row-major order. Along the last axis the
            first quarter holds the row angles, the second the column angles, and the second half repeats the
            first, so that channel ``i`` and channel ``i + head_dim / 2`` turn together.
        """
        device = self.patch_conv.weight.device
        # Frequencies of a head, made here because a buffer made at construction is lost by a meta-device build:
        # the even ones turn with the patch row, the odd ones with the column.
        exponent = torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim
        frequency = 1.0 / (self.rope_theta**exponent)
        row = torch.arange(rows, device=device, dtype=torch.float32).repeat_interleave(columns)
        column = torch.arange(columns, device=device, dtype=torch.float32).repeat(rows)
        angle = torch.cat((torch.outer(row, frequency[0::2]), torch.outer(column, frequency[1::2])), dim=-1)
        angle = torch.cat((angle, angle), dim=-1)
        return angle.cos().to(dtype), angle.sin().to(dtype)

    def forward(self, pixel_values: torch.Tensor, grids: list[tuple[int, int]]) -> torch.Tensor:
        """Encode every image on its own.

        Args:
            pixel_values: Tensor of shape [images, channels, max_height, max_width]; image ``i`` fills the top
                left ``grids[i]`` patches and the rest is padding, which is not read.
            grids: Patch rows and columns of every image.

        Returns:
            Tensor of shape [total_patches, hidden]: the output of the last block for the patches of all images,
            image after image, each in row-major order.
        """
        features = []
        for image, (rows, columns) in zip(pixel_values, grids):
            pixels = image[:, : rows * self.patch_size, : columns * self.patch_size]
            hidden = self.patch_conv(pixels.to(self.patch_conv.weight.dtype).unsqueeze(0))[0].flatten(1).T
            hidden = self.ln_pre(hidden)
            cos, sin = self.rotary(rows, columns, hidden.dtype)
            for layer in self.transformer.layers:
                hidden = layer(hidden, cos, sin)
            features.append(hidden)
        return torch.cat(features)


class Nemotron4PatchMerger(nn.Module):
    """Concatenate every ``spatial_merge_size`` squared neighbouring patches and project them to one feature."""

    def __init__(self, hidden_size: int, spatial_merge_size: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.spatial_merge_size = spatial_merge_size
        self.merging_layer = nn.Linear(hidden_size * spatial_merge_size**2, hidden_size, bias=False, dtype=dtype)

    def forward(self, features: torch.Tensor, rows: int, columns: int) -> torch.Tensor:
        """Merge the patches of one image.

        Args:
            features: Tensor of shape [rows * columns, hidden], the patches in row-major order.
            rows: Patch rows of the image, a multiple of ``spatial_merge_size``.
            columns: Patch columns of the image, a multiple of ``spatial_merge_size``.

        Returns:
            Tensor of shape [rows * columns / spatial_merge_size ** 2, hidden], the merged patches in row-major
            order.
        """
        merge = self.spatial_merge_size
        grid = features.view(rows, columns, features.shape[-1]).permute(2, 0, 1).unsqueeze(0)
        # [1, hidden * merge ** 2, merged_patches]: channel-major, the window positions inside a channel.
        return self.merging_layer(F.unfold(grid, kernel_size=merge, stride=merge)[0].T)


class Nemotron4MultiModalProjector(nn.Module):
    """Norm, patch merger and a two-layer MLP from the vision width to the text width."""

    def __init__(self, config: Nemotron4Config, backend: BackendConfig, dtype: torch.dtype) -> None:
        super().__init__()
        if config.vision_feature_layer != -1:
            raise ValueError(
                f"Nemotron Shortcut projects the last layer of the vision tower, not layer {config.vision_feature_layer}"
            )
        vision_width, text_width = config.vision_config["hidden_size"], config.text_config.hidden_size
        bias = config.multimodal_projector_bias
        self.norm = initialize_rms_norm_module(
            backend.rms_norm, vision_width, eps=config.projector_norm_eps, dtype=dtype
        )
        self.patch_merger = Nemotron4PatchMerger(vision_width, config.spatial_merge_size, dtype)
        self.linear_1 = nn.Linear(vision_width, text_width, bias=bias, dtype=dtype)
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(text_width, text_width, bias=bias, dtype=dtype)

    def forward(self, features: torch.Tensor, grids: list[tuple[int, int]]) -> torch.Tensor:
        """Map patch features to the features that stand in for the image tokens, every image on its own.

        The shapes of an image's operations depend on that image alone, so its features are the same whichever
        other images the call holds.

        Args:
            features: Tensor of shape [total_patches, vision_hidden] from the tower, image after image.
            grids: Patch rows and columns of every image.

        Returns:
            Tensor of shape [total_patches / spatial_merge_size ** 2, text_hidden], image after image.
        """
        projected = []
        for image, (rows, columns) in zip(features.split([rows * columns for rows, columns in grids]), grids):
            merged = self.patch_merger(self.norm(image), rows, columns)
            projected.append(self.linear_2(self.act(self.linear_1(merged))))
        return torch.cat(projected)


def image_feature_index(
    input_ids: torch.Tensor, document: torch.Tensor, merged_grids: list[tuple[int, int]], image_token_id: int
) -> torch.Tensor:
    """Number the image tokens of whole rows in the order of the image features, and check every image's grid.

    The tokens of an image are its merged patches row after row, with one other token after every row. Image
    ``i`` therefore owns the next ``rows * columns`` image tokens of the batch, read row after row. An image whose
    tokens were cut, or that crosses the end of its document, is rejected.

    Args:
        input_ids: Token IDs of shape [batch, sequence]: whole rows, before any context-parallel slicing.
        document: Integer tensor of shape [batch, sequence]: a number that the tokens of one document share and
            no other document of the batch has; negative at padding.
        merged_grids: Rows and columns of image tokens of every image, in the order of the images.
        image_token_id: ID of the image token.

    Returns:
        Int64 tensor of shape [batch, sequence]: at an image token the index of its feature among the features
        of all images, and -1 elsewhere.

    Raises:
        ValueError: If an image's tokens are not its complete grid inside one document, or the numbers of image
            tokens and features differ.
    """
    device, total = input_ids.device, input_ids.numel()
    position = (input_ids == image_token_id).flatten().nonzero().squeeze(-1)
    counts = torch.tensor([rows * columns for rows, columns in merged_grids], dtype=torch.long, device=device)
    columns = torch.tensor([columns for _, columns in merged_grids], dtype=torch.long, device=device)
    features = int(counts.sum())
    # Checked on what both sides have, so that a cut image is named before the totals are compared.
    common = min(features, position.numel())
    image = torch.repeat_interleave(torch.arange(len(merged_grids), device=device), counts)[:common]
    first = (counts.cumsum(0) - counts)[image]
    within = torch.arange(common, device=device) - first
    start = position[first]
    # One other token closes every row of image tokens.
    expected = start + within + within // columns[image]
    # The token after an image token is the next one of its row or the token that closes the row.
    after = (expected + 1).clamp_max(total - 1)
    document = document.flatten()
    broken = (
        (position[:common] != expected)
        | (expected + 1 >= total)
        | (document[start] < 0)
        | (document[after] != document[start])
    )
    if bool(broken.any()):
        index = int(image[broken.nonzero()[0, 0]])
        rows, width = merged_grids[index]
        raise ValueError(
            f"Nemotron Shortcut image {index} of the batch needs its complete grid of {rows} x {width} image tokens, each "
            "row followed by one token, inside one document; its tokens are cut or misplaced"
        )
    if position.numel() != features:
        raise ValueError(
            f"Nemotron Shortcut got {position.numel()} image tokens for {features} features of {len(merged_grids)} images"
        )
    index = torch.full((total,), -1, dtype=torch.long, device=device)
    index[position] = torch.arange(features, device=device)
    return index.view_as(input_ids)
