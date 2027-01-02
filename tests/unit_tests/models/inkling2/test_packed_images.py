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

"""Image samples go through the shared pretokenize -> pack -> THD collate path unchanged."""

import json
import logging
from pathlib import Path

import pytest
import torch
from PIL import Image

from nemo_automodel.components.datasets.vlm import datasets as vlm_datasets
from nemo_automodel.components.datasets.vlm.collate_fns import packed_sequence_thd_vlm_collater, pad_collate_fn
from nemo_automodel.components.datasets.vlm.datasets import PreTokenizedDatasetWrapper, make_meta_dataset
from nemo_automodel.components.datasets.vlm.neat_packing_vlm import PackedDatasetWrapper, neat_pack_dataset_vlm
from nemo_automodel.components.distributed.context_parallel import ContextParallelSharder
from nemo_automodel.components.distributed.multimodal_fsdp import VisionBatch, supports_empty_forward
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.packing import validate_thd_packing_support
from nemo_automodel.components.models.inkling2 import processing as inkling2_processing
from nemo_automodel.components.models.inkling2.config import Inkling2Config
from nemo_automodel.components.models.inkling2.multimodal import Inkling2ForConditionalGeneration
from nemo_automodel.components.models.inkling2.processing import Inkling2Processor
from nemo_automodel.components.utils.model_utils import filter_forward_kwargs

from .test_multimodal import released_tokenizer, vision_config
from .test_reference import tiny_config

pytestmark = pytest.mark.cpu_only


def _conversation(image, prompt: str = "describe this image", answer: str = "a red square") -> list[dict]:
    return [
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]},
        {"role": "assistant", "content": [{"type": "text", "text": answer}]},
    ]


def _render(processor: Inkling2Processor, conversation: list[dict]):
    return processor.apply_chat_template(conversation, tokenize=True, return_dict=True, return_tensors="pt")


def _save(tmp_path: Path, name: str, size: tuple[int, int], color: tuple[int, int, int]) -> str:
    path = tmp_path / name
    Image.new("RGB", size, color).save(path)
    return str(path)


def test_estimate_packed_tokens_is_exact_for_every_image_form(tmp_path: Path) -> None:
    processor = Inkling2Processor(released_tokenizer())
    path = _save(tmp_path, "wide.png", (81, 41), (200, 30, 30))  # 3 columns x 2 rows of 40-pixel patches
    rendered = _render(processor, _conversation(Image.open(path).convert("RGB")))
    expected = (rendered["input_ids"].shape[1], int(rendered["mm_token_type_ids"].sum()))
    assert expected[1] == 6
    with Image.open(path) as lazy:
        sources = (lazy, path, Path(path), Path(path).read_bytes(), {"bytes": None, "path": path})
        for source in sources:
            assert processor.estimate_packed_tokens(_conversation(source)) == expected
    text_only = [{"role": "user", "content": "hello there"}, {"role": "assistant", "content": "hello"}]
    assert processor.estimate_packed_tokens(text_only) == (_render(processor, text_only)["input_ids"].shape[1], 0)
    # An unreadable image costs only its header; tokenizing the sample fails on it later.
    assert processor.estimate_packed_tokens(_conversation(str(tmp_path / "missing.png"))) == (expected[0] - 6, 0)
    # A recorded size stands in for the image, which is then not opened.
    recorded = _conversation(str(tmp_path / "missing.png"))
    recorded[0]["content"][0].update(height=41, width=81)
    assert processor.estimate_packed_tokens(recorded) == expected


def test_pretokenized_wrapper_accepts_images_and_rejects_bodies_lost_to_truncation() -> None:
    processor = Inkling2Processor(released_tokenizer())
    conversation = _conversation(Image.new("RGB", (81, 41), (200, 30, 30)))
    sample = PreTokenizedDatasetWrapper(
        [{"conversation": conversation}], processor, inject_fake_images=False, max_retries=1
    )[0]
    assert int(sample["mm_token_type_ids"].sum()) == 6 and sample["pixel_values"].shape[0] == 6
    assert bool((sample["input_ids"][sample["mm_token_type_ids"][0].bool()] == 200005).all())

    rendered = _render(processor, conversation)
    ids, body = rendered["input_ids"][0], rendered["mm_token_type_ids"]
    last_body = int(body[0].nonzero().max())
    assert processor.media_token_mismatch(ids, rendered) is None
    # Cutting a body, or ending on one that the training shift then drops, loses features' positions.
    for keep, kept_bodies in ((last_body, 4), (last_body + 1, 5)):
        cut = {**rendered, "mm_token_type_ids": body[:, :keep]}
        assert processor.media_token_mismatch(ids[:keep], cut) == f"image body tokens={kept_bodies}, expected=6"
        wrapper = PreTokenizedDatasetWrapper(
            [{"conversation": conversation}],
            processor,
            max_length=keep,
            truncate=True,
            inject_fake_images=False,
            max_retries=1,
        )
        with pytest.raises(RuntimeError, match="Failed to load a valid sample"):
            wrapper[0]
    keep = last_body + 2
    assert processor.media_token_mismatch(ids[:keep], {**rendered, "mm_token_type_ids": body[:, :keep]}) is None


def test_packer_fills_a_pack_from_exact_image_counts(tmp_path: Path) -> None:
    processor = Inkling2Processor(released_tokenizer())
    paths = [_save(tmp_path, "0.png", (81, 41), (200, 30, 30)), _save(tmp_path, "1.png", (41, 121), (30, 30, 200))]
    raw = [{"conversation": _conversation(path)} for path in paths]
    lengths = [
        _render(processor, _conversation(Image.open(path).convert("RGB")))["input_ids"].shape[1] for path in paths
    ]
    inner = PreTokenizedDatasetWrapper(raw, processor, inject_fake_images=False, max_retries=1)
    # The pack holds exactly both shifted samples. The old 500-token guess per image dropped both.
    packed = neat_pack_dataset_vlm(
        inner,
        pack_size=sum(lengths) - 2,
        padding_idx=processor.tokenizer.pad_token_id,
        drop_long_samples=True,
        ds_raw=raw,
        processor=processor,
        balance_media_tokens=False,
    )
    assert sorted(sorted(bin_) for bin_ in packed.bins) == [[0, 1]]
    assert packed[0]["input_ids"].shape[0] == sum(lengths) - 2


def test_recorded_image_sizes_plan_packs_without_opening_images(tmp_path: Path, monkeypatch) -> None:
    processor = Inkling2Processor(released_tokenizer())
    sizes = [(81, 41), (41, 121)]
    records = []
    for index, size in enumerate(sizes):
        _save(tmp_path, f"{index}.png", size, (200, 30, 30))
        records.append(
            {
                "messages": [
                    {"role": "user", "content": "<image>describe this image"},
                    {"role": "assistant", "content": "a red square"},
                ],
                "images": [{"path": f"{index}.png", "width": size[0], "height": size[1]}],
            }
        )
    (tmp_path / "data.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
    (tmp_path / "meta.json").write_text(json.dumps({"src": {"file_name": "data.jsonl", "media_dir": str(tmp_path)}}))
    raw = make_meta_dataset(str(tmp_path / "meta.json"))
    image_item = raw[0]["conversation"][0]["content"][0]
    assert image_item == {"type": "image", "image": str(tmp_path / "0.png"), "width": 81, "height": 41}
    inner = PreTokenizedDatasetWrapper(raw, processor, inject_fake_images=False, max_retries=1)
    lengths = [inner[index]["input_ids"].shape[0] for index in range(len(raw))]

    def refuse(image: object) -> None:
        raise AssertionError(f"packing opened {image!r}")

    monkeypatch.setattr(inkling2_processing, "_image_size", refuse)
    packed = neat_pack_dataset_vlm(
        inner,
        pack_size=sum(lengths) - 2,
        padding_idx=processor.tokenizer.pad_token_id,
        drop_long_samples=True,
        ds_raw=raw,
        processor=processor,
        balance_media_tokens=False,
    )
    assert sorted(sorted(bin_) for bin_ in packed.bins) == [[0, 1]]
    assert packed[0]["input_ids"].shape[0] == sum(lengths) - 2


def test_wrapper_reports_a_recorded_size_that_differs_from_the_image(tmp_path: Path, monkeypatch, caplog) -> None:
    processor = Inkling2Processor(released_tokenizer())
    path = _save(tmp_path, "0.png", (81, 41), (200, 30, 30))
    monkeypatch.setattr(vlm_datasets, "_recorded_size_mismatch_reported", False)
    for height, reported in ((41, False), (40, True)):
        conversation = _conversation(path)
        conversation[0]["content"][0].update(height=height, width=81)
        with caplog.at_level(logging.WARNING):
            PreTokenizedDatasetWrapper([{"conversation": conversation}], processor, max_retries=1)[0]
        assert ("an image is 81x41 (width x height) but its record states 81x40" in caplog.text) is reported


def _tiny_multimodal_model() -> Inkling2ForConditionalGeneration:
    text = tiny_config()
    text.num_hidden_layers = 2
    text.local_layer_ids = [0, 1]
    text.n_layers_per_attnres_block = 2
    text.vocab_size = 200058
    text.unpadded_vocab_size = 200058
    cfg = Inkling2Config(
        text_config=text, vision_config=vision_config(), architectures=["Inkling2ForConditionalGeneration"]
    )
    backend = BackendConfig(
        attn="eager",
        linear="torch",
        rms_norm="torch",
        experts="torch",
        dispatcher="torch",
        enable_hf_state_dict_adapter=True,
    )
    return Inkling2ForConditionalGeneration(cfg, backend=backend).eval()


def _logits(output) -> torch.Tensor:
    return output.logits if hasattr(output, "logits") else output


def test_packed_image_batch_matches_separate_forwards(tmp_path: Path) -> None:
    torch.manual_seed(7)
    processor = Inkling2Processor(released_tokenizer())
    paths = [_save(tmp_path, "0.png", (81, 41), (200, 30, 30)), _save(tmp_path, "1.png", (41, 121), (30, 30, 200))]
    raw = [
        {"conversation": _conversation(paths[0])},
        {"conversation": _conversation(paths[1], "describe this", "a square")},
        {"conversation": [{"role": "user", "content": "hello there"}, {"role": "assistant", "content": "hello"}]},
    ]
    inner = PreTokenizedDatasetWrapper(raw, processor, inject_fake_images=False, max_retries=1)
    samples = [inner[index] for index in range(3)]
    pad_id = processor.tokenizer.pad_token_id
    packs = PackedDatasetWrapper(inner, bins=[[0, 1], [2]], pack_size=4096, padding_idx=pad_id)
    batch = packed_sequence_thd_vlm_collater([packs[0], packs[1]], padding_idx=pad_id)
    # Each sample loses its final token to the label shift; the text-only pack is padded to the image pack.
    lengths = [sample["input_ids"].shape[0] - 1 for sample in samples]
    assert batch["input_ids"].shape == (2, lengths[0] + lengths[1])
    assert batch["mm_token_type_ids"].sum(dim=1).tolist() == [6 + 8, 0]
    assert batch["pixel_values"].shape[0] == 14 and batch["image_grid_thw"].tolist() == [[1, 2, 3], [1, 4, 2]]
    assert "mm_token_type_ids" not in packed_sequence_thd_vlm_collater([packs[1]], padding_idx=pad_id)

    model = _tiny_multimodal_model()
    # The recipe checks before building the loader that the model takes THD lengths.
    validate_thd_packing_support([model])
    # The THD batch as collated, its document lengths given to the model directly.
    thd = {key: value for key, value in batch.items() if key != "labels"}
    assert {"seq_lens", "seq_lens_padded"} <= filter_forward_kwargs(model, thd).keys()
    with torch.no_grad():
        _, sharded = ContextParallelSharder(model, None, batch).shard(batch)
        sharded.pop("labels")
        packed = _logits(model(**filter_forward_kwargs(model, sharded)))
        direct = _logits(model(**filter_forward_kwargs(model, thd)))
        alone = [
            _logits(
                model(
                    sample["input_ids"][None, :-1],
                    pixel_values=sample.get("pixel_values"),
                    image_grid_thw=sample.get("image_grid_thw"),
                    mm_token_type_ids=sample["mm_token_type_ids"][:, :-1],
                )
            )[0]
            for sample in samples
        ]
    starts = [(0, 0), (0, lengths[0]), (1, 0)]
    for (row, start), length, expected in zip(starts, lengths, alone):
        torch.testing.assert_close(packed[row, start : start + length], expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(direct[row, start : start + length], expected, rtol=1e-5, atol=1e-5)
    assert bool(sharded["padding_mask"][1, lengths[2] :].all())


def _train_logits(model: Inkling2ForConditionalGeneration, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Return logits [batch, sequence, vocab] and labels [batch, sequence] as the recipe's step computes them."""
    with torch.no_grad():
        _, sharded = ContextParallelSharder(model, None, batch).shard(dict(batch))
        labels = sharded.pop("labels")
        return _logits(model(**filter_forward_kwargs(model, sharded))), labels


def test_text_only_samples_need_no_image_in_mixed_batches() -> None:
    torch.manual_seed(11)
    processor = Inkling2Processor(released_tokenizer())
    text_only = [{"role": "user", "content": "hello there"}, {"role": "assistant", "content": "hello"}]
    raw = [{"conversation": text_only}, {"conversation": _conversation(Image.new("RGB", (81, 41), (200, 30, 30)))}]
    model = _tiny_multimodal_model()
    # This is the capability checked by FinetuneRecipeForVLM for both training and validation.
    assert supports_empty_forward(model.visual)
    wrapper = PreTokenizedDatasetWrapper(
        raw, processor, inject_fake_images=not supports_empty_forward(model.visual), max_retries=1
    )
    sample = wrapper[0]
    assert "pixel_values" not in sample and not sample["mm_token_type_ids"].any()
    plain_ids = _render(processor, text_only)["input_ids"]
    assert torch.equal(sample["input_ids"], plain_ids[0])
    supervised = sample["labels"][1:] != -100
    with torch.no_grad():
        expected = _logits(model(plain_ids[:, :-1], vision_batch=VisionBatch(False, False, False)))[0][supervised]

    unpacked = pad_collate_fn([wrapper[0], wrapper[1]], processor=processor)
    logits, labels = _train_logits(model, unpacked)
    torch.testing.assert_close(logits[0][labels[0] != -100], expected, rtol=1e-5, atol=1e-5)

    pad_id = processor.tokenizer.pad_token_id
    pack = PackedDatasetWrapper(wrapper, bins=[[0, 1]], pack_size=4096, padding_idx=pad_id)[0]
    batch = packed_sequence_thd_vlm_collater([pack], padding_idx=pad_id)
    assert batch["image_grid_thw"].tolist() == [[1, 2, 3]]
    logits, labels = _train_logits(model, batch)
    length = plain_ids.shape[1] - 1
    torch.testing.assert_close(logits[0, :length][labels[0, :length] != -100], expected, rtol=1e-5, atol=1e-5)


def test_standalone_wrappers_keep_text_only_packs_free_of_images() -> None:
    processor = Inkling2Processor(released_tokenizer())
    text = [{"role": "user", "content": "hello there"}, {"role": "assistant", "content": "hello"}]
    raw = [{"conversation": text} for _ in range(3)]
    wrapper = PreTokenizedDatasetWrapper(raw, processor, max_retries=1)
    assert "pixel_values" not in wrapper[0]
    length = _render(processor, text)["input_ids"].shape[1] - 1
    packed = neat_pack_dataset_vlm(
        wrapper,
        pack_size=3 * length,
        padding_idx=processor.tokenizer.pad_token_id,
        drop_long_samples=True,
        ds_raw=raw,
        processor=processor,
        balance_media_tokens=False,
    )
    assert len(packed.bins) == 1
    assert packed[0]["input_ids"].numel() == 3 * length
    preloaded = vlm_datasets.RobustDatasetWrapper(raw)
    preloaded.preload_media = True
    preloaded.processor = processor
    assert preloaded[0]["conversation"] == text
    assert "_injected_fake" not in preloaded[0]


def test_thd_text_after_image_has_no_image_dependency() -> None:
    torch.manual_seed(17)
    processor = Inkling2Processor(released_tokenizer())
    raw = [
        {"conversation": _conversation(Image.new("RGB", (81, 41), (200, 30, 30)))},
        {"conversation": [{"role": "user", "content": "hello there"}, {"role": "assistant", "content": "hello"}]},
    ]
    wrapper = PreTokenizedDatasetWrapper(raw, processor, inject_fake_images=False, max_retries=1)
    pad_id = processor.tokenizer.pad_token_id
    start = wrapper[0]["input_ids"].numel() - 1
    pack = PackedDatasetWrapper(wrapper, bins=[[0, 1]], pack_size=4096, padding_idx=pad_id)[0]
    batch = packed_sequence_thd_vlm_collater([pack], padding_idx=pad_id)
    model = _tiny_multimodal_model().train()
    _, batch = ContextParallelSharder(model, None, batch).shard(batch)
    labels = batch.pop("labels")[:, start:]
    pixels = batch["pixel_values"].requires_grad_()
    embeddings = []
    handle = model.embed_tokens.register_forward_hook(lambda _module, _args, output: embeddings.append(output))
    try:
        logits = _logits(model(**filter_forward_kwargs(model, batch)))[:, start:]
    finally:
        handle.remove()
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten())
    text_grad, image_grad = torch.autograd.grad(loss, (embeddings[0], pixels))
    assert torch.isfinite(loss) and text_grad[:, start:].count_nonzero() > 0
    assert text_grad[:, :start].count_nonzero() == 0
    assert image_grad.count_nonzero() == 0
    with torch.no_grad():
        batch["pixel_values"] = -pixels
        batch["input_ids"][:, 0] += 1
        changed = _logits(model(**filter_forward_kwargs(model, batch)))[:, start:]
    torch.testing.assert_close(changed, logits, rtol=0, atol=0)
