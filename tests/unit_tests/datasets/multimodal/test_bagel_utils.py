# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""CPU tests for the BAGEL packed dataset helpers."""

from unittest.mock import patch

import pytest
import torch
from PIL import Image
from transformers import Qwen2Tokenizer

from nemo_automodel.components.datasets.multimodal.utils import (
    add_special_tokens,
    get_flattened_position_ids_extrapolate,
    get_flattened_position_ids_interpolate,
    len2weight,
    patchify,
    pil_img2rgb,
    prepare_attention_mask_per_sample,
)

pytestmark = pytest.mark.cpu_only


def test_patchify_interleaves_channels_within_each_patch() -> None:
    image = torch.arange(16, dtype=torch.float64).reshape(2, 2, 4)
    expected = image.new_tensor([[0, 8, 1, 9, 4, 12, 5, 13], [2, 10, 3, 11, 6, 14, 7, 15]])
    torch.testing.assert_close(patchify(image, patch_size=2), expected)


def test_position_ids_follow_patch_order_on_a_rectangular_grid() -> None:
    extrapolated = get_flattened_position_ids_extrapolate(4, 6, 2, 8)
    interpolated = get_flattened_position_ids_interpolate(4, 6, 2, 8)
    torch.testing.assert_close(extrapolated, torch.tensor([0, 1, 2, 8, 9, 10]))
    torch.testing.assert_close(interpolated, torch.tensor([0, 2, 5, 32, 34, 37]))


def test_noise_keys_are_hidden_from_later_splits() -> None:
    mask = prepare_attention_mask_per_sample((2, 1, 2), ["causal", "noise", "full"], device=torch.device("cpu"))
    blocked = float("-inf")
    expected = torch.tensor(
        [
            [0, blocked, blocked, blocked, blocked],
            [0, 0, blocked, blocked, blocked],
            [0, 0, 0, blocked, blocked],
            [0, 0, blocked, 0, 0],
            [0, 0, blocked, 0, 0],
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(mask, expected)


def test_qwen2_delimiter_ids_are_stable_on_repeated_registration() -> None:
    tokenizer = Qwen2Tokenizer()
    updated, ids, count = add_special_tokens(tokenizer)
    assert updated is tokenizer
    assert count == 4
    vocab = tokenizer.get_vocab()
    assert ids == {
        "bos_token_id": vocab["<|im_start|>"],
        "eos_token_id": vocab["<|im_end|>"],
        "start_of_image": vocab["<|vision_start|>"],
        "end_of_image": vocab["<|vision_end|>"],
    }
    assert add_special_tokens(tokenizer) == (tokenizer, ids, 0)


def test_batched_id_for_a_single_delimiter_is_rejected() -> None:
    tokenizer = Qwen2Tokenizer()
    with patch.object(tokenizer, "convert_tokens_to_ids", return_value=[1]):
        with pytest.raises(TypeError, match="im_start"):
            add_special_tokens(tokenizer)


def test_transparent_pixels_are_composited_on_white() -> None:
    image = Image.new("RGBA", (2, 1), (12, 34, 56, 0))
    image.putpixel((1, 0), (12, 34, 56, 255))
    rgb = pil_img2rgb(image)
    assert rgb.mode == "RGB"
    assert rgb.getpixel((0, 0)) == (255, 255, 255)
    assert rgb.getpixel((1, 0)) == (12, 34, 56)


def test_loss_weight_reductions_and_empty_sample() -> None:
    assert len2weight(4) == 0.5
    assert len2weight(4, "sample") == 0.25
    assert len2weight(4, "token") == 1
    assert len2weight(0, "sample") == 0
