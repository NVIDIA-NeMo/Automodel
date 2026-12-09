# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise HellaSwag labels and the real 64-layer PP split without a GPU allocation."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from transformers import PreTrainedTokenizerBase

from nemo_automodel.components._peft.lora import apply_lora_to_linear_modules
from nemo_automodel.components.config.loader import load_yaml_config
from nemo_automodel.components.datasets.llm import hellaswag
from nemo_automodel.components.distributed.pipelining.functional import split_model_into_stages
from nemo_automodel.components.loss.linear_ce import FusedLinearCrossEntropy
from nemo_automodel.components.loss.masked_ce import MaskedCrossEntropy
from nemo_automodel.components.models.common.packing import configure_packing_for_models
from nemo_automodel.recipes._typed_config import RecipeConfig
from tests.unit_tests.models.ergo.test_model import make_model, native_state, raw_state, tiny_config
from tests.unit_tests.models.ergo.test_tokenization import tokenizer  # noqa: F401


@pytest.mark.cpu_only
def test_pp2_packed_hellaswag_preserves_document_loss_and_gradients(
    monkeypatch: pytest.MonkeyPatch, tokenizer: PreTrainedTokenizerBase
) -> None:
    """Exercise the recipe's real packing/loader path against independent documents."""
    repo = Path(__file__).resolve().parents[4]
    config = load_yaml_config(repo / "examples/llm_finetune/ergo/ergo_hellaswag_sft_pp2_ep64.yaml")
    typed = RecipeConfig(config)
    rows = Dataset.from_list(
        [
            {"ctx": "Hello world", "endings": ["one", "two", "three", "four"], "label": "1"},
            {"ctx": "The assistant", "endings": ["a", "b", "hello world", "test"], "label": "2"},
        ]
    )
    monkeypatch.setattr(hellaswag, "load_dataset", lambda path, *, split: rows)
    model = make_model(tiny_config(vocab_size=len(tokenizer), max_position_embeddings=2048))
    model.load_state_dict(native_state(raw_state(model.config)), strict=True)
    contract = configure_packing_for_models([model])
    loader = replace(typed.dataloader, batch_size=1, shuffle=False, drop_last=False).build(
        tokenizer=tokenizer, dp_rank=0, dp_world_size=1, packing_contract=contract
    )
    batch = next(iter(loader))
    assert batch["input_ids"].shape == (1, 2048)
    docs = batch["attention_mask"]
    assert docs.max() == 2
    assert torch.all(batch["labels"][docs == 0] == -100)
    # Padding is loss-masked; trim it for the CPU backward comparison.
    real_tokens = int((docs > 0).sum())
    inputs = batch["input_ids"][:, :real_tokens]
    labels = batch["labels"][:, :real_tokens]
    positions = batch["position_ids"][:, :real_tokens]
    docs = docs[:, :real_tokens]
    assert isinstance(typed.loss_fn.build(), FusedLinearCrossEntropy)
    # CPU document-boundary oracle; the fused CUDA path is qualified separately.
    loss_fn = MaskedCrossEntropy()
    packed_logits = model(inputs, attention_mask=docs, position_ids=positions).logits
    packed_loss = loss_fn(packed_logits, labels)
    packed_loss.backward()
    gradients = {name: p.grad.clone() for name, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    separate_losses = []
    for document in (1, 2):
        selected = docs[0] == document
        assert positions[0, selected].tolist() == list(range(int(selected.sum())))
        separate = model(inputs[:, selected]).logits
        torch.testing.assert_close(packed_logits[:, selected], separate, rtol=1e-5, atol=1e-5)
        separate_losses.append(loss_fn(separate, labels[:, selected]))
    separate_loss = sum(separate_losses)
    torch.testing.assert_close(packed_loss, separate_loss, rtol=1e-5, atol=1e-5)
    separate_loss.backward()
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(gradients[name], parameter.grad, rtol=1e-4, atol=1e-5, msg=name)


@pytest.mark.parametrize("mode", ["sft", "lora"])
@pytest.mark.parametrize("schedule", ["1f1b", "interleaved1f1b"])
def test_hellaswag_64layer_pp_loss_and_gradients(
    monkeypatch: pytest.MonkeyPatch, tokenizer: PreTrainedTokenizerBase, mode: str, schedule: str
) -> None:
    """Check actual dataset masking, stage ownership, FP32 transport and backward.

    Only network dataset loading and the P2P transport object are replaced.
    Tokenization, preprocessing, collation, splitting, model forward, LoRA and
    gradients use production implementations. This is not a multi-process test.
    """
    repo = Path(__file__).resolve().parents[4]
    # The LoRA recipe supplies the data, loader, loss and adapter settings; it runs without pipeline stages,
    # so the stage-patching flags come from the PP2 full-parameter recipe. The full-parameter case leaves the
    # adapter out.
    recipe = load_yaml_config(repo / "examples/llm_finetune/ergo/ergo_hellaswag_lora_ep32.yaml")
    pipeline = load_yaml_config(
        repo / "examples/llm_finetune/ergo/ergo_hellaswag_sft_pp2_ep64.yaml"
    ).distributed.pipeline
    rows = Dataset.from_list(
        [
            {"ctx": "Hello world", "endings": ["one", "two", "three", "four"], "label": "1"},
            {"ctx": "The assistant", "endings": ["a", "b", "hello world", "test"], "label": "2"},
        ]
    )
    calls = []

    def load_dataset(path: str, *, split: str) -> Dataset:
        calls.append((path, split))
        return rows

    monkeypatch.setattr(hellaswag, "load_dataset", load_dataset)
    typed = RecipeConfig(recipe)
    train = typed.dataloader.dataset_config.build(tokenizer=tokenizer)
    validation_loader = next(iter(typed.validation_dataloaders.values()))
    validation = validation_loader.dataset_config.build(tokenizer=tokenizer)
    assert calls == [("rowan/hellaswag", "train"), ("rowan/hellaswag", "validation[:1024]")]
    assert len(train) == len(validation) == 2
    for i, gold in enumerate(["two", "hello world"]):
        sample = train[i]
        labels = [label for label in sample["labels"] if label != -100]
        assert tokenizer.decode(labels, skip_special_tokens=True).strip() == gold
        assert sample["labels"][0] == sample["labels"][-1] == -100
        assert sample["loss_mask"] == [int(label != -100) for label in sample["labels"]]

    batch = typed.dataloader.collate_fn([train[0], train[1]])
    assert batch["input_ids"].shape == batch["labels"].shape
    assert batch["input_ids"].shape[1] % 32 == 0
    assert torch.all(batch["labels"][batch["attention_mask"] == 0] == -100)
    config = tiny_config(num_hidden_layers=64, vocab_size=len(tokenizer), max_position_embeddings=1024)
    model = make_model(config)
    if mode == "lora":
        apply_lora_to_linear_modules(model, recipe.peft.instantiate())
        # Nonzero adapter values exercise both LoRA leaves in the comparison.
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    parameter.normal_(std=0.01)
        assert any("lora" in name for name, p in model.named_parameters() if p.requires_grad)

    monkeypatch.setattr(
        "nemo_automodel.components.distributed.pipelining.functional.PipelineStage",
        lambda submod, *args, **kwargs: SimpleNamespace(submod=submod),
    )
    parts = []
    for rank in range(8):
        mesh = SimpleNamespace(size=lambda: 8, get_local_rank=lambda: rank, get_group=lambda _: None)
        _, local = split_model_into_stages(
            model,
            mesh,
            "pp",
            schedule,
            torch.device("cpu"),
            layers_per_stage=4 if schedule == "interleaved1f1b" else 8,
            patch_inner_model=pipeline.patch_inner_model,
            patch_causal_lm_model=pipeline.patch_causal_lm_model,
        )
        parts.extend(local)
    parts.sort(key=lambda part: int(next(iter(part.model.layers))))
    assert [int(key) for part in parts for key in part.model.layers] == list(range(64))
    assert sum(part.model.embed_tokens is not None for part in parts) == 1
    assert sum(part.lm_head is not None for part in parts) == 1
    expected = model(batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    actual = batch["input_ids"]
    for i, part in enumerate(parts):
        inputs, outputs = part.get_pipeline_stage_metas(
            is_first=i == 0, microbatch_size=2, seq_len=actual.shape[1], dtype=torch.bfloat16
        )
        assert actual.shape == inputs[0].shape and actual.dtype == inputs[0].dtype
        actual = part(actual, attention_mask=batch["attention_mask"])
        assert actual.shape == outputs[0].shape and actual.dtype == outputs[0].dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    loss = typed.loss_fn.build()
    actual_loss, expected_loss = loss(actual, batch["labels"]), loss(expected, batch["labels"])
    assert torch.isfinite(actual_loss)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    actual_loss.backward()
    expected_loss.backward()
    for part in parts:
        for name, parameter in part.named_parameters():
            if parameter.requires_grad:
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
                torch.testing.assert_close(parameter.grad, model.get_parameter(name).grad, rtol=0, atol=0, msg=name)
