# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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
# Includes Apache-2.0 code adapted from ByteDance-Seed/Bagel. Upstream references:
#   https://github.com/bytedance-seed/BAGEL
#   data/data_utils.py
# Upstream copyright: Copyright 2025 Bytedance Ltd. and/or its affiliates.
# Includes the VLM-SFT subset and supporting math used by the packed data path.

"""Data utilities: tokenization, patchify, position IDs, attention masks."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, TypeVar

import torch
from PIL import Image
from typing_extensions import TypedDict

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

_TokenizerT = TypeVar("_TokenizerT", bound="PreTrainedTokenizerBase")


class _BagelTokenIds(TypedDict, closed=True):
    """Text and image delimiters consumed by ``PackedDataset``."""

    bos_token_id: int
    eos_token_id: int
    start_of_image: int
    end_of_image: int


def patchify(image: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Flatten non-overlapping square patches in row-major order.

    Args:
        image: Tensor of shape [channels, height, width].
        patch_size: Patch side in pixels. Must divide both height and width.

    Returns:
        Tensor of shape [num_patches, patch_size * patch_size * channels] on the
        input device with the input dtype. Channels vary fastest within a patch.
    """
    p = patch_size
    c, h, w = image.shape
    assert h % p == 0 and w % p == 0
    image = image.reshape(c, h // p, p, w // p, p)
    image = torch.einsum("chpwq->hwpqc", image)
    image = image.reshape(-1, p**2 * c)
    return image


def get_flattened_position_ids_extrapolate(
    img_h: int, img_w: int, patch_size: int, max_num_patches_per_side: int
) -> torch.Tensor:
    """Return row-major int64 IDs of shape [num_patches] using the maximum grid width as the row stride."""
    num_patches_h, num_patches_w = img_h // patch_size, img_w // patch_size
    coords_h = torch.arange(0, num_patches_h)
    coords_w = torch.arange(0, num_patches_w)
    pos_ids = (coords_h[:, None] * max_num_patches_per_side + coords_w).flatten()
    return pos_ids


def get_flattened_position_ids_interpolate(
    img_h: int, img_w: int, patch_size: int, max_num_patches_per_side: int
) -> torch.Tensor:
    """Return row-major int64 IDs of shape [num_patches] by interpolating onto the maximum grid."""
    num_patches_h, num_patches_w = img_h // patch_size, img_w // patch_size
    boundaries = torch.arange(1 / max_num_patches_per_side, 1.0, 1 / max_num_patches_per_side)
    fractional_coords_h = torch.arange(0, 1 - 1e-6, 1 / num_patches_h)
    fractional_coords_w = torch.arange(0, 1 - 1e-6, 1 / num_patches_w)
    bucket_coords_h = torch.bucketize(fractional_coords_h, boundaries, right=True)
    bucket_coords_w = torch.bucketize(fractional_coords_w, boundaries, right=True)
    pos_ids = (bucket_coords_h[:, None] * max_num_patches_per_side + bucket_coords_w).flatten()
    return pos_ids


def prepare_attention_mask_per_sample(
    split_lens: Sequence[int],
    attn_modes: Sequence[Literal["causal", "full", "noise"]],
    device: torch.types.Device = "cpu",
) -> torch.Tensor:
    """Build the additive attention mask for one packed sample.

    Args:
        split_lens: Number of tokens in each consecutive split.
        attn_modes: One mode per split. Noise keys are visible only within their own split.
        device: Destination device for the mask.

    Returns:
        Float32 tensor of shape [query, key], both axes of length ``sum(split_lens)``.
        Allowed entries are zero and blocked entries are negative infinity.
    """
    sample_len = sum(split_lens)
    attention_mask = torch.zeros((sample_len, sample_len), dtype=torch.bool, device=device)

    csum = 0
    for s, attn_mode in zip(split_lens, attn_modes):
        assert attn_mode in ["causal", "full", "noise"]
        if attn_mode == "causal":
            attention_mask[csum : csum + s, csum : csum + s] = torch.ones((s, s), device=device).tril()
            attention_mask[csum : csum + s, :csum] = 1
        else:
            attention_mask[csum : csum + s, csum : csum + s] = torch.ones((s, s))
            attention_mask[csum : csum + s, :csum] = 1
        csum += s

    csum = 0
    for s, attn_mode in zip(split_lens, attn_modes):
        if attn_mode == "noise":
            attention_mask[:, csum : csum + s] = torch.zeros((sample_len, s))
            attention_mask[csum : csum + s, csum : csum + s] = torch.ones((s, s))
        csum += s

    attention_mask = torch.zeros_like(attention_mask, dtype=torch.float).masked_fill_(~attention_mask, float("-inf"))

    return attention_mask


def split_integer_exp_decay(S: int, ng_sample_decay: float = 1.0) -> tuple[list[int], list[int]]:
    """Return random positive chunk sizes and their cumulative boundaries from zero through S."""
    if ng_sample_decay == 1.0:
        N = random.randint(1, S)
    else:
        base = (1 - ng_sample_decay) / (1 - math.pow(ng_sample_decay, S))
        p = [base * math.pow(ng_sample_decay, i) for i in range(S)]
        N = random.choices(list(range(1, S + 1)), p, k=1)[0]
    cumsum = [0] + sorted(random.sample(range(1, S), N - 1)) + [S]
    result = [cumsum[i + 1] - cumsum[i] for i in range(len(cumsum) - 1)]
    return result, cumsum


def pil_img2rgb(image: Image.Image) -> Image.Image:
    """Convert a PIL image to RGB, compositing transparent pixels on white."""
    if image.mode == "RGBA" or image.info.get("transparency", None) is not None:
        image = image.convert("RGBA")
        white = Image.new(mode="RGB", size=image.size, color=(255, 255, 255))
        white.paste(image, mask=image.split()[3])
        image = white
    else:
        image = image.convert("RGB")

    return image


def add_special_tokens(tokenizer: _TokenizerT) -> tuple[_TokenizerT, _BagelTokenIds, int]:
    """Add BAGEL's four special tokens to a Qwen2 tokenizer.

    Args:
        tokenizer: Tokenizer to update in place.

    Returns:
        The same tokenizer, the four delimiter IDs for ``PackedDataset``, and
        the number of newly added tokens.

    Raises:
        TypeError: A registered delimiter did not resolve to a single integer ID.
    """
    all_special_tokens: list[str] = []
    for v in tokenizer.special_tokens_map.values():
        if isinstance(v, str):
            all_special_tokens.append(v)
        elif isinstance(v, list):
            all_special_tokens += v

    new_tokens: list[str] = []

    if "<|im_start|>" not in all_special_tokens:
        new_tokens.append("<|im_start|>")

    if "<|im_end|>" not in all_special_tokens:
        new_tokens.append("<|im_end|>")

    if "<|vision_start|>" not in all_special_tokens:
        new_tokens.append("<|vision_start|>")

    if "<|vision_end|>" not in all_special_tokens:
        new_tokens.append("<|vision_end|>")

    num_new_tokens = tokenizer.add_tokens(new_tokens)

    def token_id(token: str) -> int:
        # Transformers uses one return type for both scalar and batch lookups.
        value = tokenizer.convert_tokens_to_ids(token)
        if not isinstance(value, int):
            raise TypeError(f"Expected a single integer ID for BAGEL token {token!r}")
        return value

    new_token_ids: _BagelTokenIds = {
        "bos_token_id": token_id("<|im_start|>"),
        "eos_token_id": token_id("<|im_end|>"),
        "start_of_image": token_id("<|vision_start|>"),
        "end_of_image": token_id("<|vision_end|>"),
    }

    return tokenizer, new_token_ids, num_new_tokens


def len2weight(x: int, loss_reduction: Literal["token", "sample", "square"] = "square") -> float:
    """Convert a sequence length into BAGEL's per-sample loss weight."""
    if x == 0:
        return x
    if loss_reduction == "token":
        return 1
    if loss_reduction == "sample":
        return 1 / x
    if loss_reduction == "square":
        return 1 / (x**0.5)
    raise NotImplementedError(loss_reduction)
