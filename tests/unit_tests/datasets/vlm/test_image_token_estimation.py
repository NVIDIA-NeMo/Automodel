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

"""Image token estimates of packing, ``drop_overlong`` and the length-grouped sampler against real processors.

Each expected count is the number of image tokens the processor itself writes into ``input_ids``.
The processors are built from their classes with a tiny local tokenizer, so nothing is downloaded.
"""

import json
import logging
from types import SimpleNamespace

import pytest
from PIL import Image
from transformers import Qwen2Tokenizer

from nemo_automodel.components.datasets.vlm import neat_packing_vlm
from nemo_automodel.components.datasets.vlm.collate_fns import _estimate_media_tokens
from nemo_automodel.components.datasets.vlm.neat_packing_vlm import NeatPackConfig
from nemo_automodel.components.datasets.vlm.samplers import LengthGroupedSampler, _image_token_counter

_SPECIAL_TOKENS = {
    "pixtral": ["[IMG]", "[IMG_BREAK]", "[IMG_END]"],
    "gemma4": ["<|image|>", "<|image>", "<image|>", "<|audio|>", "<|audio>", "<audio|>"],
    "qwen3_5": ["<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"],
}


def _tokenizer(tmp_path_factory, special_tokens, **kwargs):
    """Tiny byte-level BPE tokenizer with the processor's media tokens."""
    tokenizer_dir = tmp_path_factory.mktemp("tokenizer")
    (tokenizer_dir / "vocab.json").write_text(json.dumps({"a": 0, "<|endoftext|>": 1}))
    (tokenizer_dir / "merges.txt").write_text("#version: 0.2\n")
    tokenizer = Qwen2Tokenizer(
        vocab_file=str(tokenizer_dir / "vocab.json"), merges_file=str(tokenizer_dir / "merges.txt"), **kwargs
    )
    tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
    return tokenizer


@pytest.fixture(scope="module")
def pixtral(tmp_path_factory):
    """Mistral-Small-3.1 / Mistral-Medium-3.5 geometry: integer 14px patches merged 2x2, longest edge 1540."""
    from transformers.models.pixtral.image_processing_pixtral import PixtralImageProcessor
    from transformers.models.pixtral.processing_pixtral import PixtralProcessor

    image_processor = PixtralImageProcessor(patch_size=14, size={"longest_edge": 1540})
    assert image_processor.patch_size == 14
    tokenizer = _tokenizer(tmp_path_factory, _SPECIAL_TOKENS["pixtral"])
    processor = PixtralProcessor(image_processor, tokenizer, patch_size=14, spatial_merge_size=2)
    return processor, _SPECIAL_TOKENS["pixtral"]


@pytest.fixture(scope="module")
def gemma4(tmp_path_factory):
    gemma4 = pytest.importorskip("transformers.models.gemma4")
    tokenizer = _tokenizer(
        tmp_path_factory,
        _SPECIAL_TOKENS["gemma4"],
        extra_special_tokens={
            "image_token": "<|image|>",
            "boi_token": "<|image>",
            "eoi_token": "<image|>",
            "audio_token": "<|audio|>",
            "boa_token": "<|audio>",
            "eoa_token": "<audio|>",
        },
    )
    processor = gemma4.Gemma4Processor(
        feature_extractor=gemma4.Gemma4AudioFeatureExtractor(),
        image_processor=gemma4.Gemma4ImageProcessor(),
        tokenizer=tokenizer,
        video_processor=gemma4.Gemma4VideoProcessor(),
    )
    # The soft tokens only: Gemma 4 also wraps each image in a begin and an end token.
    return processor, ["<|image|>"]


@pytest.fixture(scope="module")
def qwen3_5(tmp_path_factory):
    from transformers import Qwen2VLImageProcessor, Qwen3VLProcessor, Qwen3VLVideoProcessor

    # Qwen3.5 geometry: 16px patches merged 2x2, resized to 64Ki-16Mi pixels.
    image_processor = Qwen2VLImageProcessor(
        patch_size=16, merge_size=2, temporal_patch_size=2, size={"shortest_edge": 65536, "longest_edge": 16777216}
    )
    tokenizer = _tokenizer(tmp_path_factory, _SPECIAL_TOKENS["qwen3_5"])
    processor = Qwen3VLProcessor(image_processor, tokenizer, video_processor=Qwen3VLVideoProcessor())
    return processor, ["<|image_pad|>"]


def _image_tokens_in_input_ids(processor, image_tokens, height, width):
    """Number of image tokens the processor writes into ``input_ids`` for one ``height`` x ``width`` image."""
    image_token_ids = set(processor.tokenizer.convert_tokens_to_ids(image_tokens))
    encoded = processor(text=processor.image_token, images=[Image.new("RGB", (width, height))], return_tensors="pt")
    # input_ids has shape [1, sequence].
    return sum(token_id in image_token_ids for token_id in encoded["input_ids"][0].tolist())


def _conversation(height, width):
    content = [{"type": "image", "image": Image.new("RGB", (width, height))}, {"type": "text", "text": "abcdef"}]
    return [{"role": "user", "content": content}]


def _packing_media_tokens(example, processor, monkeypatch):
    """Media tokens ``NeatPackConfig.build`` plans with for ``example``."""
    planned = []
    knapsack = neat_packing_vlm.greedy_knapsack_vt_balanced

    def recording_knapsack(lengths, capacity, media_tokens):
        planned.extend(media_tokens)
        return knapsack(lengths, capacity, media_tokens)

    monkeypatch.setattr(neat_packing_vlm, "greedy_knapsack_vt_balanced", recording_knapsack)
    NeatPackConfig(pack_size=8192).build(dataset=[{}], padding_idx=0, ds_raw=[example], processor=processor)
    return planned[0]


@pytest.mark.parametrize(
    "processor_name, height, width, expected",
    [
        ("pixtral", 512, 512, 380),
        ("pixtral", 2048, 2048, 3080),
        ("gemma4", 512, 512, 256),
        ("gemma4", 2048, 2048, 256),
        ("qwen3_5", 512, 512, 256),
        ("qwen3_5", 2048, 2048, 4096),
    ],
)
class TestEstimatesMatchProcessor:
    @pytest.fixture
    def processor(self, request, processor_name, height, width, expected):
        processor, image_tokens = request.getfixturevalue(processor_name)
        assert _image_tokens_in_input_ids(processor, image_tokens, height, width) == expected
        return processor

    @pytest.mark.parametrize("with_metadata", [False, True])
    def test_packing(self, processor, height, width, expected, with_metadata, monkeypatch):
        example = {"conversation": _conversation(height, width)}
        if with_metadata:
            example["mm_inputs_meta"] = {"images_meta": [[height, width]]}

        assert _packing_media_tokens(example, processor, monkeypatch) == expected

    def test_drop_overlong(self, processor, height, width, expected):
        # The estimate excludes the placeholder that the tokenized chat template already holds.
        assert _estimate_media_tokens(_conversation(height, width), _image_token_counter(processor)) == expected - 1

    def test_length_grouped_sampler(self, processor, height, width, expected):
        example = {"conversation": _conversation(height, width), "mm_inputs_meta": {"images_meta": [[height, width]]}}

        assert LengthGroupedSampler([example], processor=processor).media_lengths == [expected]


class _Qwen2_5OmniStyleProcessor:
    """Qwen image geometry without ``_get_num_multimodal_tokens``, as ``Qwen2_5OmniProcessor`` has."""

    def __init__(self):
        from transformers import Qwen2VLImageProcessor

        self.image_processor = Qwen2VLImageProcessor(
            patch_size=14, merge_size=2, size={"shortest_edge": 3136, "longest_edge": 12845056}
        )


class _BrokenCountProcessor(_Qwen2_5OmniStyleProcessor):
    """``_get_num_multimodal_tokens`` that fails as Nemotron Nano Omni's does."""

    def _get_num_multimodal_tokens(self, image_sizes):
        return self.image_processor.missing_attribute


class TestImageTokenCounterFallback:
    @pytest.mark.parametrize("processor_cls", [_Qwen2_5OmniStyleProcessor, _BrokenCountProcessor])
    @pytest.mark.parametrize("height, width", [(64, 64), (100, 300), (512, 512), (5000, 4000)])
    def test_qwen_geometry_matches_image_processor(self, processor_cls, height, width, caplog):
        processor = processor_cls()
        grid_thw = processor.image_processor(images=Image.new("RGB", (width, height)), return_tensors="pt")[
            "image_grid_thw"
        ]
        count_image_tokens = _image_token_counter(processor)

        with caplog.at_level(logging.WARNING):
            counts = [count_image_tokens(height, width) for _ in range(2)]

        # image_grid_thw has shape [1, 3] and counts patches; 2x2 patches merge into one token.
        assert counts == [int(grid_thw.prod()) // 2**2] * 2
        assert caplog.text.count("_get_num_multimodal_tokens failed") == (processor_cls is _BrokenCountProcessor)

    def test_max_pixels_alone_bounds_the_area(self):
        # MiniMax-M3 image processor settings: 2048x2048 is resized to 672x672, (672 / 14) ** 2 / 2**2 = 576 tokens.
        processor = SimpleNamespace(image_processor=SimpleNamespace(patch_size=14, merge_size=2, max_pixels=451584))

        assert _image_token_counter(processor)(2048, 2048) == 576

    def test_lone_longest_edge_is_not_an_area(self, monkeypatch):
        # Pixtral's ``size`` without Pixtral's count: 1540 is an edge length. Read as an area it would shrink
        # 512x512 to one 28x28 merge block, 1 token, so there is no estimate and each site uses its fallback.
        processor = SimpleNamespace(image_processor=SimpleNamespace(patch_size=14, size={"longest_edge": 1540}))
        example = {"conversation": _conversation(512, 512), "mm_inputs_meta": {"images_meta": [[512, 512]]}}

        assert _image_token_counter(processor) is None
        assert _packing_media_tokens(example, processor, monkeypatch) == 500
        assert LengthGroupedSampler([example], processor=processor).media_lengths == [500]
        assert _estimate_media_tokens(_conversation(512, 512), _image_token_counter(processor)) == 0

    def test_merge_size_comes_from_image_processor(self):
        # Without merging, 512x512 is resized to 518x518 (37 patches of 14 per side): 37 * 37 = 1369 tokens.
        processor = SimpleNamespace(image_processor=SimpleNamespace(patch_size=14, merge_size=1))

        assert _image_token_counter(processor)(512, 512) == 1369

    @pytest.mark.parametrize(
        "processor",
        [SimpleNamespace(), SimpleNamespace(image_processor=SimpleNamespace(patch_size={"height": 16, "width": 16}))],
    )
    def test_no_counter_without_count_and_integer_patch_size(self, processor):
        assert _image_token_counter(processor) is None


class _NemotronOmniStyleProcessor:
    """A failing ``_get_num_multimodal_tokens`` over an image processor with only a patch size."""

    image_processor = SimpleNamespace(patch_size=16)

    def _get_num_multimodal_tokens(self, image_sizes):
        return self.image_processor.merge_size


# Qwen2-VL arithmetic with its default merge size 2 and area bounds 3136 and 1003520, by hand:
# patch 16: 512x512 stays 512x512, (512 / 16) ** 2 / 4 = 256; 2048x2048 shrinks to 992x992, (992 / 16) ** 2 / 4 = 961.
# patch 14: 512x512 becomes 504x504, (504 / 14) ** 2 / 4 = 324; 2048x2048 shrinks to 980x980, (980 / 14) ** 2 / 4 = 1225.
@pytest.mark.parametrize(
    "processor, height, width, expected",
    [
        (_NemotronOmniStyleProcessor(), 512, 512, 256),
        (_NemotronOmniStyleProcessor(), 2048, 2048, 961),
        (SimpleNamespace(image_processor=SimpleNamespace(patch_size=14)), 512, 512, 324),
        (SimpleNamespace(image_processor=SimpleNamespace(patch_size=14)), 2048, 2048, 1225),
    ],
    ids=["nemotron-omni-512", "nemotron-omni-2048", "kimi-vl-512", "kimi-vl-2048"],
)
class TestProcessorWithoutCountKeepsPreviousEstimate:
    """Processors that cannot count their image tokens keep the estimate each call site gave them before."""

    def test_packing_with_metadata(self, processor, height, width, expected, monkeypatch):
        example = {"conversation": _conversation(height, width), "mm_inputs_meta": {"images_meta": [[height, width]]}}

        assert _packing_media_tokens(example, processor, monkeypatch) == expected

    def test_packing_without_metadata_plans_the_flat_fallback(self, processor, height, width, expected, monkeypatch):
        example = {"conversation": _conversation(height, width)}

        assert _packing_media_tokens(example, processor, monkeypatch) == 500

    def test_drop_overlong(self, processor, height, width, expected):
        assert _estimate_media_tokens(_conversation(height, width), _image_token_counter(processor)) == expected - 1

    def test_length_grouped_sampler(self, processor, height, width, expected):
        example = {"conversation": _conversation(height, width), "mm_inputs_meta": {"images_meta": [[height, width]]}}

        assert LengthGroupedSampler([example], processor=processor).media_lengths == [expected]


def test_drop_overlong_warns_once_per_batch(caplog):
    from nemo_automodel.components.datasets.vlm.collate_fns import _drop_overlong_samples

    processor = _NemotronOmniStyleProcessor()
    processor.apply_chat_template = lambda conversations, tokenize: "abcdef"
    processor.tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: [0] * 6)
    conversations = [_conversation(512, 512) for _ in range(4)]

    with caplog.at_level(logging.WARNING):
        # Each conversation is 6 text tokens plus 255 extra image tokens.
        _, kept = _drop_overlong_samples(conversations, processor, max_length=261)

    assert kept == [0, 1, 2, 3]
    assert caplog.text.count("_get_num_multimodal_tokens failed") == 1
