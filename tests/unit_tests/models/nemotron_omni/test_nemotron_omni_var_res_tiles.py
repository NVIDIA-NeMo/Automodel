# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Tests for the tile-based vision path on mixed-resolution batches.

`nemotron_omni_collate_fn` cannot stack images of differing resolutions, so it
hands `forward()` a *list* of per-image tensors instead of a dense
[num_tiles, C, H, W] tensor. That happens for any variable-resolution dataset
(e.g. CORD-V2) as soon as `local_batch_size > 1`. The vision tower and LM are
mocked so these tests stay CPU-only and don't need RADIO weights.
"""

import re
from types import SimpleNamespace
from typing import cast

import pytest
import torch
import torch.nn as nn
from PIL import Image

from nemo_automodel.components.datasets.vlm import collate_fns
from nemo_automodel.components.datasets.vlm.conversation import MediaValue
from nemo_automodel.components.models.nemotron_omni.model import (
    NemotronOmniForConditionalGeneration,
    VisionProjector,
)


class _StubVisionModel(nn.Module):
    """Dense-only vision tower, matching HF RADIO: it accepts a single
    [B, C, H, W] tensor and returns (H//p)*(W//p) patch features per image."""

    def __init__(self, patch_size: int, c_feat: int):
        super().__init__()
        self.patch_size = patch_size
        self.c_feat = c_feat
        self.dummy = nn.Parameter(torch.zeros(1))
        self.received_shapes: list[tuple[int, int, int]] = []
        # extract_feature reads the patch size off this attribute chain.
        self.radio_model = SimpleNamespace(
            model=SimpleNamespace(patch_generator=SimpleNamespace(patch_size=patch_size))
        )

    def forward(self, x: torch.Tensor):
        assert isinstance(x, torch.Tensor), "RADIO only accepts a dense tensor"
        b, _, h, w = x.shape
        self.received_shapes.append((b, h, w))
        length = (h // self.patch_size) * (w // self.patch_size)
        # Fill with a per-resolution marker so callers can verify which image's
        # features landed in which slot. Values stay exact in bfloat16.
        return SimpleNamespace(features=torch.full((b, length, self.c_feat), _marker(h, w), dtype=torch.float32))


def _marker(h: int, w: int) -> float:
    """Small, bfloat16-exact value identifying an (h, w) image."""
    return float((h // 8) * 10 + (w // 8))


class _IdentityProjector(VisionProjector):
    def __init__(self):
        nn.Module.__init__(self)
        self.vision_final_layernorm = None
        self.downsample_ratio = 0.5
        self.norm = nn.Identity()
        self.linear1 = nn.Identity()
        self.activation = nn.Identity()
        self.linear2 = nn.Identity()


class _StubLM(nn.Module):
    """Mocks just enough of NemotronV3ForCausalLM for forward() to run."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.captured_inputs_embeds: torch.Tensor | None = None
        self.embed = nn.Embedding(32, hidden_size)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, *, inputs_embeds=None, **kwargs):
        self.captured_inputs_embeds = inputs_embeds.detach().clone()
        from transformers.modeling_outputs import CausalLMOutputWithPast

        return CausalLMOutputWithPast(loss=None, logits=inputs_embeds)


def _make_model_stub(*, patch_size=2, downsample_ratio=0.5, c_feat=16, img_token_id=18, hidden=64):
    """Bare NemotronOmniForConditionalGeneration with only the attributes the
    tile-based path touches. Skips the heavy __init__ (RADIO + LM)."""
    self = object.__new__(NemotronOmniForConditionalGeneration)
    nn.Module.__init__(self)
    self.patch_size = patch_size
    self.downsample_ratio = downsample_ratio
    self.img_context_token_id = img_token_id
    self.ps_version = "v2"
    self.vision_model = _StubVisionModel(patch_size, c_feat)
    self.vision_projector = _IdentityProjector()
    self.language_model = _StubLM(hidden_size=hidden)
    return self


def _num_tokens(h: int, w: int, patch_size: int = 2, downsample_ratio: float = 0.5) -> int:
    """Image-slot embeddings produced for an (h, w) image by the tile path."""
    return int((h // patch_size) * downsample_ratio) * int((w // patch_size) * downsample_ratio)


# ---------------------------------------------------------------------------
# extract_feature
# ---------------------------------------------------------------------------


def test_extract_feature_accepts_list_of_variable_shaped_tensors():
    """The collate fn emits a list when resolutions differ; extract_feature must
    run the (dense-only) vision tower once per image and keep the per-image
    token counts, which depend on resolution."""
    model = _make_model_stub()

    pixel_values = [torch.zeros(3, 8, 8), torch.zeros(3, 8, 16), torch.zeros(3, 16, 8)]
    out = model.extract_feature(pixel_values)

    assert isinstance(out, list) and len(out) == 3
    assert model.vision_model.received_shapes == [(1, 8, 8), (1, 8, 16), (1, 16, 8)]
    assert [tuple(o.shape) for o in out] == [
        (1, _num_tokens(8, 8), 64),
        (1, _num_tokens(8, 16), 64),
        (1, _num_tokens(16, 8), 64),
    ]
    assert all(o.dtype == torch.bfloat16 for o in out)


def test_extract_feature_dense_input_is_unchanged():
    """Uniform-resolution batches still take the stacked-tensor path."""
    model = _make_model_stub()

    out = model.extract_feature(torch.zeros(2, 3, 8, 8))

    assert isinstance(out, torch.Tensor)
    assert tuple(out.shape) == (2, _num_tokens(8, 8), 64)
    # A single dense call, not one per image.
    assert model.vision_model.received_shapes == [(2, 8, 8)]


def test_extract_feature_list_restores_train_mode():
    """The vision tower is force-evaled for deterministic spectral reparam; the
    original mode must be restored, on the list path too."""
    model = _make_model_stub()
    model.vision_model.train()

    model.extract_feature([torch.zeros(3, 8, 8), torch.zeros(3, 8, 16)])

    assert model.vision_model.training, "train mode should be restored"


# ---------------------------------------------------------------------------
# forward() tile-based branch
# ---------------------------------------------------------------------------


def test_forward_tile_branch_handles_mixed_resolution_list():
    """Regression: `vit_batch_size = pixel_values.shape[0]` raised
    AttributeError ('list' object has no attribute 'shape') for any
    variable-resolution batch with local_batch_size > 1."""
    img, txt = 18, 5
    model = _make_model_stub(img_token_id=img, hidden=64)

    sizes = [(8, 8), (8, 16), (16, 8)]
    n_img_tokens = sum(_num_tokens(h, w) for h, w in sizes)
    assert n_img_tokens == 20

    # 2 samples; image slots split 12 / 8 across the batch, padded with text.
    seq = 14
    input_ids = torch.full((2, seq), txt, dtype=torch.long)
    input_ids[0, 1:13] = img
    input_ids[1, 2:10] = img
    assert int((input_ids == img).sum()) == n_img_tokens

    pixel_values = [torch.zeros(3, h, w) for h, w in sizes]
    image_flags = torch.ones(len(sizes), 1, dtype=torch.long)

    text_mask = input_ids != img
    pre_scatter = model.language_model.get_input_embeddings()(input_ids)
    expected_text = pre_scatter[text_mask].clone()

    model(input_ids=input_ids, pixel_values=pixel_values, image_flags=image_flags)

    final = model.language_model.captured_inputs_embeds
    assert final is not None
    assert final.shape == (2, seq, 64)
    # Each image was run separately at its own resolution.
    assert model.vision_model.received_shapes == [(1, 8, 8), (1, 8, 16), (1, 16, 8)]
    # Text positions untouched.
    torch.testing.assert_close(final[text_mask], expected_text.to(final.dtype))
    # Image slots hold each image's features, in order and un-truncated. A
    # partial scatter is silently caught-and-warned in forward(), so assert on
    # the values rather than just "something changed".
    expected_img = torch.cat([torch.full((_num_tokens(h, w) * 64,), _marker(h, w)) for h, w in sizes])
    torch.testing.assert_close(final[~text_mask].flatten().float(), expected_img)


def test_forward_tile_branch_list_respects_image_flags():
    """image_flags=0 marks padding images; on the list path those must be
    dropped per image rather than by indexing a stacked tensor."""
    img, txt = 18, 5
    model = _make_model_stub(img_token_id=img, hidden=64)

    # Only the first two images are real: 4 + 8 = 12 image slots.
    sizes = [(8, 8), (8, 16), (16, 8)]
    image_flags = torch.tensor([[1], [1], [0]], dtype=torch.long)
    n_img_tokens = _num_tokens(8, 8) + _num_tokens(8, 16)

    seq = 14
    input_ids = torch.full((1, seq), txt, dtype=torch.long)
    input_ids[0, 1 : 1 + n_img_tokens] = img
    assert int((input_ids == img).sum()) == 12

    pixel_values = [torch.zeros(3, h, w) for h, w in sizes]

    text_mask = input_ids != img
    pre_scatter = model.language_model.get_input_embeddings()(input_ids)
    expected_text = pre_scatter[text_mask].clone()

    model(input_ids=input_ids, pixel_values=pixel_values, image_flags=image_flags)

    final = model.language_model.captured_inputs_embeds
    assert final.shape == (1, seq, 64)
    torch.testing.assert_close(final[text_mask], expected_text.to(final.dtype))
    # Only the two flagged images contribute; the (16, 8) marker must not appear.
    expected_img = torch.cat([torch.full((_num_tokens(h, w) * 64,), _marker(h, w)) for h, w in sizes[:2]])
    torch.testing.assert_close(final[~text_mask].flatten().float(), expected_img)


def test_forward_tile_branch_single_image_list_synthesizes_one_flag():
    """A one-image variable-resolution pack works when image_flags is absent."""
    img, txt = 18, 5
    model = _make_model_stub(img_token_id=img, hidden=64)

    input_ids = torch.tensor([[txt, img, img, img, img, txt]])
    pixel_values = [torch.zeros(3, 8, 8)]

    model(input_ids=input_ids, pixel_values=pixel_values)

    final = model.language_model.captured_inputs_embeds
    assert final is not None
    assert final.shape == (1, 6, 64)
    torch.testing.assert_close(final[0, 1:5].float(), torch.full((4, 64), _marker(8, 8)))


class _FloatVisionProjector(VisionProjector):
    def forward(
        self,
        x: torch.Tensor,
        *,
        patch_grid_shapes: list[tuple[int, int]] | None = None,
        ps_version: str = "v2",
    ) -> torch.Tensor:
        """Use FP32 projection to test batching independently of BF16 reductions.

        Args:
            x: Raw vision features [batch, patches, vision_hidden].
            patch_grid_shapes: Per-image patch grids.
            ps_version: Pixel shuffle convention.

        Returns:
            Projected features [batch, image_tokens, hidden].
        """
        return super().forward(x.float(), patch_grid_shapes=patch_grid_shapes, ps_version=ps_version)


class _DifferentiableVisionModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_size = 2
        self.conv = nn.Conv2d(3, 4, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> SimpleNamespace:
        """Encode images shaped [tiles, channels, height, width].

        Args:
            x: Images [tiles, channels, height, width].

        Returns:
            A namespace containing features [tiles, patches, vision_hidden].
        """
        return SimpleNamespace(features=self.conv(x).flatten(2).transpose(1, 2))


@pytest.mark.cpu_only
def test_extract_feature_list_projects_once_with_output_and_gradient_parity() -> None:
    """Different image counts must not change the number of projector collectives."""
    from copy import deepcopy
    from unittest.mock import patch

    torch.manual_seed(19)
    model = _make_model_stub(c_feat=4, hidden=8)
    model.vision_model = _DifferentiableVisionModel()
    model.vision_projector = _FloatVisionProjector(
        vit_hidden_size=4,
        projector_hidden_size=8,
        llm_hidden_size=8,
        vision_final_layernorm_eps=1e-5,
    )
    reference = deepcopy(model)
    pixels = [torch.randn(3, 8, 8), torch.randn(2, 3, 8, 12), torch.randn(3, 12, 8)]
    actual_inputs = [image.clone().requires_grad_() for image in pixels]
    expected_inputs = [image.clone().requires_grad_() for image in pixels]
    expected = [
        reference.extract_feature(image.unsqueeze(0) if image.dim() == 3 else image) for image in expected_inputs
    ]
    with patch.object(model.vision_projector, "forward", wraps=model.vision_projector.forward) as projector:
        actual = model.extract_feature(actual_inputs)
    for actual_image, expected_image in zip(actual, expected):
        torch.testing.assert_close(actual_image, expected_image)
    coefficients = [torch.randn_like(image) for image in actual]
    sum((image * weight).sum() for image, weight in zip(actual, coefficients)).backward()
    sum((image * weight).sum() for image, weight in zip(expected, coefficients)).backward()
    for (name, parameter), (reference_name, reference_parameter) in zip(
        model.named_parameters(), reference.named_parameters()
    ):
        assert name == reference_name
        if parameter.grad is not None or reference_parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, reference_parameter.grad, atol=2e-6, rtol=2e-5)
    for actual_input, expected_input in zip(actual_inputs, expected_inputs):
        torch.testing.assert_close(actual_input.grad, expected_input.grad, atol=2e-6, rtol=2e-5)
    assert projector.call_count == 1, "Per-image projector calls desynchronize FSDP when DP image counts differ"


# ---------------------------------------------------------------------------
# Mixed image + video in one sample
# ---------------------------------------------------------------------------


def test_extract_feature_routes_packed_video_entry_in_order():
    """A 5-D entry among the images is a packed video: its frame groups come from
    the video patch embedder and join the images in the one projector call, so
    the per-entry order is kept and ranks with different media stay in step."""
    model = _make_model_stub()

    # The weight-heavy temporal encoder is covered on its own; stub its raw
    # features here and record what it receives so we can assert routing.
    video_calls: list[tuple[int, ...]] = []

    def fake_raw_video(frames: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """Stand-in for the video patch embedder; `frames` is [frames, C, H, W]."""
        video_calls.append(tuple(frames.shape))
        # (groups, patches, c_feat) on a (4, 8) patch grid, BF16 like the real encoder.
        return torch.full((2, 4 * 8, 16), 99.0, dtype=torch.bfloat16), (4, 8)

    model._extract_raw_video_features = fake_raw_video
    projector_calls: list[int] = []

    def count_projector_call(module: nn.Module, args: tuple) -> None:
        """Count projector forwards; `args[0]` is the packed features [1, patches, c_feat]."""
        projector_calls.append(1)

    model.vision_projector.register_forward_pre_hook(count_projector_call)

    img_a = torch.zeros(3, 8, 8)
    video = torch.zeros(1, 4, 3, 8, 16)  # (1, frames, C, H, W)
    img_b = torch.zeros(3, 16, 8)
    out = model.extract_feature([img_a, video, img_b])

    assert isinstance(out, list) and len(out) == 3
    # The video entry was unwrapped to (frames, C, H, W) and sent to the video embedder.
    assert video_calls == [(4, 3, 8, 16)]
    assert tuple(out[1].shape) == (2, _num_tokens(8, 16), 64)
    # The images went through the real (stub) vision tower, in order; the video did not.
    assert model.vision_model.received_shapes == [(1, 8, 8), (1, 16, 8)]
    assert tuple(out[0].shape) == (1, _num_tokens(8, 8), 64)
    assert tuple(out[2].shape) == (1, _num_tokens(16, 8), 64)
    assert projector_calls == [1], "Per-entry projector calls desynchronize FSDP when DP media counts differ"


def test_extract_feature_rejects_a_video_entry_holding_several_videos():
    """A 5-D entry is ONE video: a leading dimension above 1 would drop the other videos' frames."""
    model = _make_model_stub()
    with pytest.raises(ValueError, match=r"\[1, frames, C, H, W\]; got \(2, 4, 3, 8, 16\)"):
        model.extract_feature([torch.zeros(3, 8, 8), torch.zeros(2, 4, 3, 8, 16)])


def test_forward_mixed_image_video_scatters_in_placeholder_order():
    """forward() handles a pixel_values list that mixes images and a packed video:
    image and video features fill the img_context slots in placeholder order."""
    img, txt = 18, 5
    model = _make_model_stub(img_token_id=img, hidden=64)

    vid_marker = 99.0
    n_video_tokens = 2 * _num_tokens(8, 8)  # two frame groups on a (4, 4) patch grid

    def fake_raw_video(frames: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """Stand-in for the video patch embedder; `frames` is [frames, C, H, W]."""
        return torch.full((2, 4 * 4, 16), vid_marker, dtype=torch.bfloat16), (4, 4)

    model._extract_raw_video_features = fake_raw_video

    img_a, img_b = (8, 8), (16, 8)
    na, nb = _num_tokens(*img_a), _num_tokens(*img_b)
    n_img_tokens = na + n_video_tokens + nb  # placeholder order: img_a, video, img_b

    seq = n_img_tokens + 4
    input_ids = torch.full((1, seq), txt, dtype=torch.long)
    input_ids[0, 1 : 1 + n_img_tokens] = img
    assert int((input_ids == img).sum()) == n_img_tokens

    pixel_values = [torch.zeros(3, *img_a), torch.zeros(1, 4, 3, 8, 8), torch.zeros(3, *img_b)]
    image_flags = torch.ones(3, 1, dtype=torch.long)

    text_mask = input_ids != img
    pre_scatter = model.language_model.get_input_embeddings()(input_ids)
    expected_text = pre_scatter[text_mask].clone()

    model(input_ids=input_ids, pixel_values=pixel_values, image_flags=image_flags)

    final = model.language_model.captured_inputs_embeds
    assert final is not None and final.shape == (1, seq, 64)
    torch.testing.assert_close(final[text_mask], expected_text.to(final.dtype))
    # img_context slots, in order: img_a features, then the video's, then img_b's.
    expected_img = torch.cat(
        [
            torch.full((na * 64,), _marker(*img_a)),
            torch.full((n_video_tokens * 64,), vid_marker),
            torch.full((nb * 64,), _marker(*img_b)),
        ]
    )
    torch.testing.assert_close(final[~text_mask].flatten().float(), expected_img)


def test_collate_batch_of_mixed_image_video_sample_feeds_forward() -> None:
    """nemotron_omni_collate_fn's batch for an [image, video, image] sample goes straight into
    forward(): image and video features fill the img_context slots in placeholder order."""
    img, txt = 18, 5
    model = _make_model_stub(img_token_id=img, hidden=64, patch_size=128)

    vid_marker = 99.0
    n_video_tokens = 2 * _num_tokens(8, 8)  # two frame groups on a (4, 4) patch grid
    model._extract_raw_video_features = lambda frames: (
        torch.full((2, 4 * 4, 16), vid_marker, dtype=torch.bfloat16),
        (4, 4),
    )

    class Processor:
        """Expands each placeholder to as many img_context tokens as the model stub makes for it."""

        image_token, video_token, pad_token_id = "<image>", "<video>", 0

        image_start_token, image_end_token = "<img>", "</img>"
        video_temporal_patch_dim = 2
        image_processor = SimpleNamespace(
            patch_size=128, downsample_ratio=0.5, norm_mean=[0.5] * 3, norm_std=[0.25] * 3
        )

        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            return {"<|im_start|>assistant\n": [10, 3, 4], "<|im_end|>\n": [11, 4]}[text]

        def __init__(self) -> None:
            self.tokenizer = self

        def convert_tokens_to_ids(self, token: str) -> int:
            return img

        def apply_chat_template(self, conversation: list[dict[str, str]], tokenize: bool = False) -> str:
            return "".join(message["content"] for message in conversation)

        def __call__(
            self, *, text: str, return_tensors: None, videos: list[Image.Image], **kwargs
        ) -> dict[str, torch.Tensor]:
            ids = [txt]
            for part in re.findall(r"<image>|<video>", text):
                ids.extend([img] * (n_video_tokens if part == self.video_token else 1))
            ids += [txt, txt]
            return {
                "input_ids": torch.tensor([ids]),
                "attention_mask": torch.ones(1, len(ids)),
                "pixel_values_videos": torch.zeros(len(videos), 3, 8, 8),
            }

    content: list[dict[str, MediaValue]] = [
        {"type": "image", "image": Image.new("RGB", (8, 8))},
        {"type": "video", "video": [Image.new("RGB", (8, 8))] * 4},
        {"type": "image", "image": Image.new("RGB", (8, 16))},  # 8 wide, 16 tall
        {"type": "text", "text": "what changed?"},
    ]
    example: collate_fns._OmniSample = {
        "conversation": [{"role": "user", "content": content}, {"role": "assistant", "content": "ok"}]
    }
    batch = collate_fns.nemotron_omni_collate_fn([example], cast(collate_fns._OmniProcessor, Processor()))

    model(input_ids=batch["input_ids"], pixel_values=batch["pixel_values"], image_flags=batch["image_flags"])

    final = model.language_model.captured_inputs_embeds
    expected_img = torch.cat(
        [
            torch.full((4 * 64,), _marker(512, 512)),
            torch.full((n_video_tokens * 64,), vid_marker),
            torch.full((4 * 64,), _marker(512, 512)),
        ]
    )
    torch.testing.assert_close(final[batch["input_ids"] == img].flatten().float(), expected_img)
