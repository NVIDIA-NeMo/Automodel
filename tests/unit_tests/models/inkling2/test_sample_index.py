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

"""Inkling2 with a sample index and an image size cap: planned token counts match tokenized samples."""

import json
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image

from nemo_automodel.components.models.inkling2.processing import Inkling2Processor, image_grid
from nemo_automodel.recipes._typed_config import RecipeConfig
from nemo_automodel.recipes.vlm import sample_index

from .test_multimodal import released_tokenizer

pytestmark = [pytest.mark.cpu_only, pytest.mark.timeout(300)]

CAP = 400 * 300


@pytest.mark.parametrize("size", [(300, 400), (900, 1200), (2000, 90), (40, 40), (1, 200000)])
@pytest.mark.parametrize("seed", [None, *range(8)])
def test_capped_images_keep_their_shape_and_planned_tokens(size: tuple[int, int], seed: int | None) -> None:
    processor = Inkling2Processor(released_tokenizer(), max_image_pixels=CAP)
    height, width = processor._used_image_size(*size, seed)
    wanted = size if seed is None else processor.augmented_image_size(*size, seed)
    if wanted[0] * wanted[1] <= CAP:
        assert (height, width) == wanted
    else:
        assert 0.95 * CAP < height * width <= CAP or min(height, width) == 1
        assert height / width == pytest.approx(wanted[0] / wanted[1], rel=0.05) or min(height, width) < 20
    item = {"type": "image", "image": Image.new("RGB", (size[1], size[0]))}
    if seed is not None:
        item["augment_seed"] = seed
    conversation = [{"role": "user", "content": [item]}, {"role": "assistant", "content": "ok"}]
    result = processor.apply_chat_template([conversation], tokenize=True, return_dict=True, return_tensors="pt")
    rows, columns = image_grid(height, width)
    assert result["image_grid_thw"].tolist() == [[1, rows, columns]]
    assert processor.estimate_packed_tokens(conversation) == (result["input_ids"].shape[1], rows * columns)


def test_the_cap_is_off_by_default_and_must_be_positive() -> None:
    assert Inkling2Processor(released_tokenizer())._used_image_size(5000, 7000, None) == (5000, 7000)
    with pytest.raises(ValueError, match="max_image_pixels must be positive"):
        Inkling2Processor(released_tokenizer(), max_image_pixels=0)


def test_the_fingerprint_follows_every_setting_but_not_use() -> None:
    options = [{}, {"reasoning_effort": "low"}, {"effort_without_reasoning": 0}, {"max_image_pixels": CAP}]
    prints = [Inkling2Processor(released_tokenizer(), **option).packing_fingerprint() for option in options]
    assert len(set(prints)) == len(options)
    processor = Inkling2Processor(released_tokenizer())
    chat = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yes"}]
    processor.apply_chat_template(
        [chat, [*chat, *chat]],
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"padding": True, "truncation": True, "max_length": 500},
    )
    assert processor.packing_fingerprint() == prints[0]


def _write_recipe(folder: Path) -> Path:
    """A recipe over two sources: agent chats with tools and loss flags, and augmented images."""
    released_tokenizer().save_pretrained(folder / "model")
    Image.new("RGB", (900, 700), "red").save(folder / "a.png")
    chats = [
        {
            "messages": [
                {"role": "user", "content": f"question {i} " + "word " * (i % 7)},
                {"role": "assistant", "content": "", "reasoning_content": "hm", "train_on_message": False},
                {"role": "user", "content": "go on"},
                {"role": "assistant", "content": "done", "train_on_message": True},
            ],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
            "chat_template_kwargs": {"reasoning_effort": "low"},
        }
        for i in range(12)
    ]
    images = [
        {
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "a.png", "height": 700, "width": 900},
                        {"type": "text", "text": f"what is {i}"},
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": "red"}]},
            ]
        }
        for i in range(12)
    ]
    for name, rows in (("chats", chats), ("images", images)):
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    meta = {
        "chats": {"file_name": "chats.jsonl", "format": "openai"},
        "images": {
            "file_name": "images.jsonl",
            "media_dir": str(folder),
            "sample_ratio": 2.5,
            "data_augment": True,
        },
    }
    (folder / "meta.json").write_text(json.dumps(meta))
    recipe = {
        "model": {"pretrained_model_name_or_path": str(folder / "model")},
        "processor": {
            "_target_": "nemo_automodel.components.models.inkling2.processing.Inkling2Processor.from_pretrained",
            "pretrained_model_name_or_path": str(folder / "model"),
            "max_image_pixels": 1000 * 800,
        },
        "dataset": {
            "_target_": "nemo_automodel.components.datasets.vlm.datasets.make_meta_dataset",
            "path_or_dataset": str(folder / "meta.json"),
            "shard_data": True,
            "index_dir": str(folder / "index"),
        },
        "packed_sequence": {
            "packing_format": "thd",
            "pack_size": 2048,
            "collate_max_length": 2048,
            "max_length": 2049,
            "drop_long_samples": True,
        },
        "dataloader": {"num_workers": 1},
    }
    (folder / "recipe.yaml").write_text(yaml.safe_dump(recipe))
    return folder / "recipe.yaml"


def test_a_recipe_trains_from_the_index_its_command_builds(tmp_path: Path) -> None:
    recipe = _write_recipe(tmp_path)
    sample_index.main([str(recipe), "--workers", "2", "--part", "0", "--parts", "2"])
    sample_index.main([str(recipe), "--workers", "2", "--part", "1", "--parts", "2"])
    sample_index.main([str(recipe), "--merge", "--parts", "2"])
    with pytest.raises(SystemExit):  # Already built.
        sample_index.main([str(recipe)])
    for wrong in (["--parts", "0"], ["--part", "2", "--parts", "2"], ["--workers", "-1"], ["--part", "0", "--merge"]):
        with pytest.raises(SystemExit):
            sample_index.main([str(recipe), "--overwrite", *wrong])
    with pytest.raises(ValueError, match="holds more than a sample index"):  # The data directory.
        sample_index.main([str(recipe), "--overwrite", "--dataset.index_dir", str(tmp_path)])

    config = RecipeConfig(sample_index.load_recipe(str(recipe)))
    build = config.vlm_dataloader.build(
        pretrained_model_name_or_path=str(tmp_path / "model"), dp_rank=0, dp_world_size=1, batch_size=1, cp_size=4
    )
    packs = build.dataloader.dataset
    totals = packs.inner.dataset.counts.total_tokens.tolist()
    assert len(totals) == len(packs.inner) > 36
    for i, total in enumerate(totals):
        assert packs.inner[i]["input_ids"].shape[0] == total
    used = 0
    for batch in build.dataloader:
        assert torch.is_tensor(batch["input_ids"])
        used += 1
    assert used == len(packs) > 1

    # Another effort level changes the counts, so the index no longer fits.
    changed = RecipeConfig(sample_index.load_recipe(str(recipe), ["--processor.reasoning_effort", "low"]))
    with pytest.raises(ValueError, match="built with another processor"):
        changed.vlm_dataloader.build(
            pretrained_model_name_or_path=str(tmp_path / "model"), dp_rank=0, dp_world_size=1, batch_size=1
        )
    sample_index.main([str(recipe), "--overwrite", "--processor.reasoning_effort", "low"])
    changed.vlm_dataloader.build(
        pretrained_model_name_or_path=str(tmp_path / "model"), dp_rank=0, dp_world_size=1, batch_size=1
    )
