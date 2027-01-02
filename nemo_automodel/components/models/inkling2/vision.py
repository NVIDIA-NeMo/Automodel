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

"""Native Inkling2 image encoder with independent per-image SDPA attention.

All images of a pack go through each layer together; only the attention inside each image is separate.

The tensor contracts follow the released Inkling-2-Small checkpoint configuration.
This implementation uses ordinary Torch modules and SDPA, preserving the released
weight names for bounded checkpoint loading.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from transformers.modeling_outputs import BaseModelOutputWithPooling

from .config import Inkling2VisionConfig

# Images per attention call. Fused attention kernels index batch * heads with 16 bits.
MAX_IMAGES_PER_ATTENTION = 2048


class ImageBatch(NamedTuple):
    """Consecutive images with the same number of rows in a concatenated tensor."""

    images: int
    length: int


class Inkling2VisionEmbeddings(nn.Module):
    """Native patch projection, interpolated positions and a learned class token."""

    def __init__(self, config: Inkling2VisionConfig, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.grid_size = config.posemb_grid_size
        width = config.hidden_size
        self.patch_embedding = nn.Linear(3 * config.native_patch_size**2, width, bias=False, dtype=dtype)
        self.position_embedding = nn.Parameter(torch.empty(config.posemb_grid_size**2, width, dtype=dtype))
        self.class_embedding = nn.Parameter(torch.empty(width, dtype=dtype))
        self.cls_position_embedding = nn.Parameter(torch.empty(width, dtype=dtype))

    def _interpolate(self, height: int, width: int) -> torch.Tensor:
        """Return the learned positions of one image size.

        Args:
            height: Native patch rows of the image.
            width: Native patch columns of the image.

        Returns:
            New [height, width, hidden] tensor in the position table's dtype.
        """
        grid = self.position_embedding.reshape(self.grid_size, self.grid_size, -1)
        axes = []
        for size in (height, width):
            centers = (torch.arange(size, device=grid.device, dtype=torch.float32) + 0.5) * self.grid_size / size
            samples = torch.arange(self.grid_size, device=grid.device, dtype=torch.float32) + 0.5
            weights = (1 - (centers[:, None] - samples).abs()).clamp_min(0)
            axes.append(weights / weights.sum(-1, keepdim=True))
        return torch.einsum("hi,wj,ijd->hwd", axes[0], axes[1], grid.float()).to(grid.dtype)

    def forward(
        self,
        pixels: torch.Tensor,
        grids: Sequence[tuple[int, int]],
        coordinates: Mapping[tuple[int, int], torch.Tensor],
        batches: Sequence[ImageBatch],
    ) -> torch.Tensor:
        """Embed native patches, add their positions and put a class token before every image.

        Args:
            pixels: Tensor of shape [patches, native_patch_size ** 2 * 3], image after image.
                Each row flattens patch height, patch width and RGB channels, in that order.
                Its device and dtype must match the patch projection.
            grids: Native (height, width) of every image, in order.
            coordinates: For every grid, the integer [height * width, 2] (y, x) places of its patches.
            batches: The images in order, grouped by equal patch count.

        Returns:
            New [images + patches, hidden] tokens in the projection dtype, each image's class
            token first; the inputs are unchanged.
        """
        tables = {}
        for height, width in dict.fromkeys(grids):
            y, x = coordinates[height, width].unbind(-1)
            tables[height, width] = self._interpolate(height, width)[y, x]
        hidden = self.patch_embedding(pixels) + torch.cat([tables[grid] for grid in grids])
        cls = self.class_embedding + self.cls_position_embedding
        tokens = []
        for (images, length), patches in zip(batches, hidden.split([images * length for images, length in batches])):
            tokens.append(torch.cat((cls.expand(images, 1, -1), patches.reshape(images, length, -1)), 1).flatten(0, 1))
        return torch.cat(tokens)


def rotary_tables(positions: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the cosine and sine tables of 2D rotary positions, horizontal frequencies first.

    Args:
        positions: Integer [tokens, 2] (y, x) coordinates; class tokens use zero.
        head_dim: Attention head width, a multiple of four.

    Returns:
        FP32 cosines and sines, each [tokens, 1, head_dim / 2].
    """
    frequency = 10000 ** (-torch.arange(0, head_dim, 4, device=positions.device, dtype=torch.float32) / head_dim)
    angles = torch.cat((positions[:, 1, None] * frequency, positions[:, 0, None] * frequency), -1)
    return angles.cos()[:, None], angles.sin()[:, None]


class Inkling2VisionAttention(nn.Module):
    """Full attention with separate horizontal and vertical rotary coordinates."""

    def __init__(self, config: Inkling2VisionConfig, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // self.num_heads
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, dtype=dtype)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, dtype=dtype)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, dtype=dtype)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, dtype=dtype)

    def forward(
        self, hidden: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor], batches: Sequence[ImageBatch]
    ) -> torch.Tensor:
        """Attend within each image, class token included; never mix different images.

        The projections run once for all images. Images of equal length share an attention call.

        Args:
            hidden: Compute-dtype [tokens, hidden] features, image after image.
            rotary: FP32 cosine and sine tables, each [tokens, 1, head_dim / 2].
            batches: Images in order, grouped by equal token count.

        Returns:
            Projected features with the same shape and dtype as hidden.
        """
        shape = (hidden.shape[0], self.num_heads, self.head_dim)
        q, k, v = (projection(hidden).reshape(shape) for projection in (self.q_proj, self.k_proj, self.v_proj))
        cos, sin = rotary
        rotated = []
        for value in (q, k):
            even, odd = value.float().reshape(*shape[:-1], -1, 2).unbind(-1)
            rotated.append(
                torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2).to(value.dtype)
            )
        sizes = [images * length for images, length in batches]
        attended = []
        for (images, length), *parts in zip(batches, rotated[0].split(sizes), rotated[1].split(sizes), v.split(sizes)):
            query, key, value = (
                part.reshape(images, length, self.num_heads, self.head_dim).transpose(1, 2) for part in parts
            )
            output = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
            attended.append(output.transpose(1, 2).reshape(images * length, -1))
        return self.out_proj(torch.cat(attended))


class Inkling2VisionMLP(nn.Module):
    """The image encoder's ordinary GELU feed-forward block."""

    def __init__(self, config: Inkling2VisionConfig, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.hidden_size, int(config.hidden_size * config.mlp_ratio), dtype=dtype)
        self.c_proj = nn.Linear(int(config.hidden_size * config.mlp_ratio), config.hidden_size, dtype=dtype)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Apply the GELU feed-forward block.

        Args:
            hidden: [tokens, hidden] features in the block's dtype.

        Returns:
            New [tokens, hidden] features; the input is unchanged.
        """
        return self.c_proj(F.gelu(self.c_fc(hidden)))


class Inkling2VisionLayerScale(nn.Module):
    """Learned channel scale on a vision residual branch."""

    def __init__(self, width: int, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(width, dtype=dtype))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Scale a residual branch per channel.

        Args:
            hidden: [tokens, hidden] branch output.

        Returns:
            New [tokens, hidden] features, each channel multiplied by the learned [hidden]
            vector; the input is unchanged.
        """
        return hidden * self.gamma


class Inkling2VisionLayer(nn.Module):
    """Pre-LayerNorm attention and GELU branches with learned LayerScale."""

    def __init__(self, config: Inkling2VisionConfig, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, dtype=dtype)
        self.ln_2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, dtype=dtype)
        self.self_attn = Inkling2VisionAttention(config, dtype=dtype)
        self.mlp = Inkling2VisionMLP(config, dtype=dtype)
        self.ls_1 = Inkling2VisionLayerScale(config.hidden_size, dtype=dtype)
        self.ls_2 = Inkling2VisionLayerScale(config.hidden_size, dtype=dtype)

    def forward(
        self, hidden: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor], batches: Sequence[ImageBatch]
    ) -> torch.Tensor:
        """Apply one pre-LayerNorm attention and feed-forward block to all images at once.

        Args:
            hidden: [tokens, hidden] features, image after image, each class token first.
            rotary: FP32 cosine and sine tables, each [tokens, 1, head_dim / 2].
            batches: Images in order, grouped by equal token count.

        Returns:
            New [tokens, hidden] features; the inputs are unchanged.
        """
        hidden = hidden + self.ls_1(self.self_attn(self.ln_1(hidden), rotary, batches))
        return hidden + self.ls_2(self.mlp(self.ln_2(hidden)))


class Inkling2VisionBackbone(nn.Module):
    """Image transformer before spatial merging and text projection."""

    def __init__(self, config: Inkling2VisionConfig, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.merge_size = config.adapter_merge_size
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.embeddings = Inkling2VisionEmbeddings(config, dtype=dtype)
        self.ln_pre = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, dtype=dtype)
        self.layers = nn.ModuleList([Inkling2VisionLayer(config, dtype=dtype) for _ in range(config.num_hidden_layers)])

    def forward(self, pixels: torch.Tensor, grids: Sequence[tuple[int, int]]) -> torch.Tensor:
        """Encode independent images, running every layer once for all of them.

        Args:
            pixels: [merged patches * merge ** 2, native_patch_size ** 2 * 3] native patches,
                image after image. An image's merged patches are in row-major order, and so are
                the native patches inside each merged patch.
            grids: Merged (rows, columns) of every image; at least one image.

        Returns:
            New [merged patches * merge ** 2, hidden] features in the same order, without the
            class tokens; the inputs are unchanged.
        """
        merge = self.merge_size
        grids = [(rows * merge, columns * merge) for rows, columns in grids]
        lengths = [height * width for height, width in grids]
        # Attention can batch images of equal length, so bring them together.
        order = sorted(range(len(grids)), key=lambda index: lengths[index])
        in_order = order == list(range(len(grids)))
        if not in_order:
            pieces = pixels.split(lengths)
            pixels = torch.cat([pieces[index] for index in order])
        batches = [
            ImageBatch(min(images - start, MAX_IMAGES_PER_ATTENTION), length)
            for length, images in sorted(Counter(lengths).items())
            for start in range(0, images, MAX_IMAGES_PER_ATTENTION)
        ]
        coordinates = {}
        for height, width in dict.fromkeys(grids):
            places = torch.cartesian_prod(*(torch.arange(size, device=pixels.device) for size in (height, width)))
            places = places.reshape(height // merge, merge, width // merge, merge, 2)
            coordinates[height, width] = places.transpose(1, 2).reshape(-1, 2)
        ordered = [grids[index] for index in order]
        hidden = self.embeddings(pixels, ordered, coordinates, batches)
        # Rotary coordinates start at 1; class tokens use 0.
        rotary = rotary_tables(
            torch.cat([F.pad(coordinates[grid] + 1, (0, 0, 1, 0)) for grid in ordered]), self.head_dim
        )
        batches = [ImageBatch(images, length + 1) for images, length in batches]
        hidden = self.ln_pre(hidden)
        for layer in self.layers:
            hidden = layer(hidden, rotary, batches)
        parts = hidden.split([images * length for images, length in batches])
        hidden = torch.cat(
            [part.reshape(images, length, -1)[:, 1:].flatten(0, 1) for part, (images, length) in zip(parts, batches)]
        )
        if in_order:
            return hidden
        restored: list[torch.Tensor | None] = [None] * len(order)
        for index, piece in zip(order, hidden.split([lengths[index] for index in order])):
            restored[index] = piece
        return torch.cat(restored)


class Inkling2VisionEncoder(nn.Module):
    """Encode merged image patches into one text feature per image-body token."""

    _clip_mean: torch.Tensor
    _clip_std: torch.Tensor

    # The shared frame sharder counts input rows per output token. Each row here is
    # already one merged patch, and the projector returns one feature for it.
    spatial_merge_size: int = 1

    def __init__(self, config: Inkling2VisionConfig, text_hidden_size: int, *, dtype: torch.dtype) -> None:
        super().__init__()
        self.image_cp_mesh: DeviceMesh | None = None
        self.config = config
        self.text_hidden_size = text_hidden_size
        self.backbone = Inkling2VisionBackbone(config, dtype=dtype)
        self.proj_in = nn.Linear(
            config.adapter_merge_size**2 * config.hidden_size,
            config.projection_hidden_dim,
            bias=config.projector_bias,
            dtype=dtype,
        )
        self.proj_out = nn.Linear(
            config.projection_hidden_dim, text_hidden_size, bias=config.projector_bias, dtype=dtype
        )
        self.register_buffer("_clip_mean", torch.empty(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_clip_std", torch.empty(3, dtype=torch.float32), persistent=False)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Initialize all parameters and regenerate nonpersistent normalization buffers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    module.bias.zero_()
            elif isinstance(module, nn.LayerNorm):
                module.reset_parameters()
            elif isinstance(module, Inkling2VisionLayerScale):
                module.gamma.fill_(1)
        embeddings = self.backbone.embeddings
        for parameter in (embeddings.position_embedding, embeddings.class_embedding, embeddings.cls_position_embedding):
            nn.init.normal_(parameter, std=0.02)
        self._clip_mean.copy_(self._clip_mean.new_tensor((0.48145466, 0.4578275, 0.40821073)))
        self._clip_std.copy_(self._clip_std.new_tensor((0.26862954, 0.26130258, 0.27577711)))

    def forward(
        self, vision_patches_bthwc: torch.Tensor, grid_thw: torch.Tensor, *, return_dict: bool = False
    ) -> torch.Tensor | BaseModelOutputWithPooling:
        """Project independent images into text embeddings.

        Args:
            vision_patches_bthwc: BF16 normalized patches [patches, temporal, side, side, 3],
                where side = native_patch_size * adapter_merge_size. Input is unchanged.
            grid_thw: Integer [images, 3] grid metadata (count, rows, columns), where count is
                the number of consecutive images of that size: 1 for data, more only for the frame
                sharder's padding. Grids and patches follow the same image order; metadata may be
                on CPU or GPU.
            return_dict: Return the pooler-output contract used by frame sharding.

        Returns:
            Compute-dtype [patches, text_hidden] features, in row-major merged-patch order, or a
            ModelOutput containing that tensor as pooler_output.
        """
        cfg = self.config
        m, p = cfg.adapter_merge_size, cfg.native_patch_size
        if (
            vision_patches_bthwc.dtype != torch.bfloat16
            or vision_patches_bthwc.ndim != 5
            or tuple(vision_patches_bthwc.shape[1:]) != (cfg.temporal_patch_size, m * p, m * p, 3)
        ):
            raise ValueError("Inkling2 patches must be BF16 [patches, temporal, side, side, 3]")
        if grid_thw.ndim != 2 or grid_thw.shape[1] != 3 or grid_thw.dtype not in (torch.int32, torch.int64):
            raise ValueError("Inkling2 image grids must be integer [images, 3]")
        rows = grid_thw.tolist()
        if (
            any(t <= 0 or h <= 0 or w <= 0 for t, h, w in rows)
            or sum(t * h * w for t, h, w in rows) != vision_patches_bthwc.shape[0]
        ):
            raise ValueError("Inkling2 image grids and patch counts disagree")
        grids = [(h, w) for t, h, w in rows for _ in range(t)]
        blank = not grids and self.image_cp_mesh is not None
        if blank:
            # Trainable layers are FSDP units shared by all DP and CP peers, and each peer must
            # call them once. A peer without images encodes a blank one; its features are dropped
            # below and give every vision parameter a zero gradient.
            vision_patches_bthwc = vision_patches_bthwc.new_zeros((1, *vision_patches_bthwc.shape[1:]))
            grids = [(1, 1)]
        elif not grids:
            features = self.proj_out.weight.new_empty((0, self.text_hidden_size))
            return BaseModelOutputWithPooling(pooler_output=features) if return_dict else features
        # Preserve the release's BF16 input renormalization before projection.
        pixels = (
            2
            * (
                vision_patches_bthwc * self._clip_std.to(vision_patches_bthwc.dtype)
                + self._clip_mean.to(vision_patches_bthwc.dtype)
            )
            - 1
        )
        pixels = pixels.mean(1).permute(0, 3, 1, 2).contiguous().to(self.proj_out.weight.dtype)
        # One row per native patch, the m * m patches of a merged patch next to each other.
        native = pixels.reshape(-1, 3, m, p, m, p).permute(0, 2, 4, 3, 5, 1).reshape(-1, p * p * 3)
        merged = self.backbone(native, grids).reshape(-1, m * m * cfg.hidden_size)
        if blank:
            merged = merged[:0]
        features = self.proj_out(F.gelu(self.proj_in(merged)))
        return BaseModelOutputWithPooling(pooler_output=features) if return_dict else features
