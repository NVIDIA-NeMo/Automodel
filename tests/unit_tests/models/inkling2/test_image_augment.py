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

"""data_augment for Inkling2: a random one-side resize in 40-pixel tokens, known before packing."""

from collections import Counter
from pathlib import Path

import pytest
import torch
from PIL import Image

from nemo_automodel.components.datasets.vlm.datasets import PreTokenizedDatasetWrapper
from nemo_automodel.components.datasets.vlm.image_augment import image_augment_seed
from nemo_automodel.components.datasets.vlm.neat_packing_vlm import neat_pack_dataset_vlm
from nemo_automodel.components.models.inkling2.processing import Inkling2Processor, image_grid

from .test_multimodal import released_tokenizer

pytestmark = pytest.mark.cpu_only

HEIGHT, WIDTH = 1321, 1340  # Both sides keep at least one 640-pixel step, so either may shrink.


def _changes(processor: Inkling2Processor, height: int, width: int) -> Counter:
    """Fraction of 4,000 seeds giving each (height change, width change)."""
    counts = Counter()
    for seed in range(4000):
        new_height, new_width = processor.augmented_image_size(height, width, seed)
        counts[(new_height - height, new_width - width)] += 1
    return Counter({change: count / 4000 for change, count in counts.items()})


def test_augmented_size_follows_the_resize_rule() -> None:
    processor = Inkling2Processor(released_tokenizer())
    assert processor.augmented_image_size(1000, 800, 5) == processor.augmented_image_size(1000, 800, 5)
    # 60% unchanged; shrink and grow 20% each, split evenly between the two sides.
    both = _changes(processor, 2000, 1600)
    assert set(both) == {(0, 0), (-640, 0), (0, -640), (640, 0), (0, 640)}
    assert both[(0, 0)] == pytest.approx(0.6, abs=0.03)
    for change in ((-640, 0), (0, -640), (640, 0), (0, 640)):
        assert both[change] == pytest.approx(0.1, abs=0.02)
    # Only a side that keeps at least one step shrinks, and it takes the whole shrink share.
    tall = _changes(processor, 2000, 500)
    assert set(tall) == {(0, 0), (-640, 0), (640, 0), (0, 640)}
    assert tall[(-640, 0)] == pytest.approx(0.2, abs=0.03)
    # Sides shorter than twice the step never shrink, so no image is cut to a strip.
    small = _changes(processor, 1000, 800)
    assert set(small) == {(0, 0), (640, 0), (0, 640)}
    assert small[(0, 0)] == pytest.approx(0.8, abs=0.03)


def _conversation(image, seed: int | None = None) -> list[dict]:
    item = {"type": "image", "image": image}
    if seed is not None:
        item["augment_seed"] = seed
    return [
        {"role": "user", "content": [item, {"type": "text", "text": "describe this image"}]},
        {"role": "assistant", "content": "a red square"},
    ]


def test_processor_resizes_augmented_images_and_estimates_them_exactly(tmp_path: Path) -> None:
    processor = Inkling2Processor(released_tokenizer())
    path = tmp_path / "shot.png"
    Image.new("RGB", (WIDTH, HEIGHT), (30, 30, 200)).save(path)
    step = processor.image_augment_step
    sizes = (
        (HEIGHT, WIDTH),
        (HEIGHT, WIDTH + step),
        (HEIGHT + step, WIDTH),
        (HEIGHT, WIDTH - step),
        (HEIGHT - step, WIDTH),
    )
    for size in sizes:
        seed = next(seed for seed in range(1000) if processor.augmented_image_size(HEIGHT, WIDTH, seed) == size)
        rendered = processor.apply_chat_template(
            _conversation(Image.open(path).convert("RGB"), seed), tokenize=True, return_dict=True, return_tensors="pt"
        )
        rows, columns = image_grid(*size)
        assert rendered["image_grid_thw"].tolist() == [[1, rows, columns]]
        assert int(rendered["mm_token_type_ids"].sum()) == rows * columns
        assert processor.estimate_packed_tokens(_conversation(str(path), seed)) == (
            rendered["input_ids"].shape[1],
            rows * columns,
        )
        # A recorded size is resized the same way without opening the image.
        recorded = _conversation(str(tmp_path / "missing.png"), seed)
        recorded[0]["content"][0].update(height=HEIGHT, width=WIDTH)
        assert processor.estimate_packed_tokens(recorded) == (rendered["input_ids"].shape[1], rows * columns)


def test_flagged_samples_keep_their_geometry_and_pack_exactly(tmp_path: Path) -> None:
    processor = Inkling2Processor(released_tokenizer())
    path = tmp_path / "shot.png"
    Image.new("RGB", (WIDTH, HEIGHT), (30, 30, 200)).save(path)
    raw = [{"conversation": _conversation(str(path)), "data_augment": True} for _ in range(8)]
    inner = PreTokenizedDatasetWrapper(raw, processor, max_retries=1)
    samples = [inner[index] for index in range(8)]
    expected = [
        [[1, *image_grid(*processor.augmented_image_size(HEIGHT, WIDTH, image_augment_seed(index, 0)))]]
        for index in range(8)
    ]
    grids = [sample["image_grid_thw"].tolist() for sample in samples]
    assert grids == expected
    assert [[1, *image_grid(HEIGHT, WIDTH)]] in grids and any(grid != [[1, 34, 34]] for grid in grids)
    # A sample's geometry is the same on every access, e.g. in every epoch.
    assert torch.equal(inner[3]["input_ids"], samples[3]["input_ids"])

    lengths = [sample["input_ids"].shape[0] for sample in samples]
    packed = neat_pack_dataset_vlm(
        inner,
        pack_size=sum(lengths) - len(lengths),
        padding_idx=processor.tokenizer.pad_token_id,
        drop_long_samples=True,
        ds_raw=raw,
        processor=processor,
        balance_media_tokens=False,
    )
    # The packer predicts every augmented size, so all eight fill the pack exactly.
    assert sorted(sorted(bin_) for bin_ in packed.bins) == [list(range(8))]
    assert packed[0]["input_ids"].shape[0] == sum(lengths) - len(lengths)

    # A pack one token too short for the longest sample, which the augmentation grew: knowing its augmented
    # size, the packer leaves it out when it plans. Counted at the file's size it would be planned and then
    # lost when its pack is built.
    longest = max(lengths) - 1
    assert longest > processor.estimate_packed_tokens(_conversation(str(path)))[0] - 1
    tight = neat_pack_dataset_vlm(
        inner,
        pack_size=longest - 1,
        padding_idx=processor.tokenizer.pad_token_id,
        drop_long_samples=True,
        ds_raw=raw,
        processor=processor,
        balance_media_tokens=False,
    )
    planned = sorted(index for bin_ in tight.bins for index in bin_)
    assert planned == [index for index in range(8) if lengths[index] - 1 < longest]
