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

"""CPU tests of the multi-LoRA recipe: batch assembly, the per-adapter step and the exported adapters."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules
from nemo_automodel.components._peft.multi_lora import AdapterSlots, MultiLoRAConfig
from nemo_automodel.components.checkpoint.addons import load_automodel_peft_config_dict
from nemo_automodel.components.checkpoint.checkpointing import Checkpointer, CheckpointingConfig
from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.loss.masked_ce import MaskedCrossEntropy
from nemo_automodel.components.optim.optimizer import build_optimizer_config
from nemo_automodel.components.training.step_scheduler import StepScheduler
from nemo_automodel.recipes.llm._multi_lora_config import (
    ADAPTER_ROWS_KEY,
    AdapterBatchLoader,
    AdapterConfig,
    MultiLoRAConfigView,
    merge_adapter_batches,
)
from nemo_automodel.recipes.llm.multi_lora import MultiLoRARecipeForNextTokenPrediction

VOCAB, DIM, MAX_RANK = 11, 8, 4
PAD, IGNORE = 0, -100
# Two adapters that differ in everything the recipe keeps per adapter.
ADAPTERS = [
    SimpleNamespace(name="first", rank=4, alpha=8, lr=0.5, weight_decay=None, seed=11),
    SimpleNamespace(name="second", rank=2, alpha=6, lr=0.1, weight_decay=None, seed=12),
]
MAX_GRAD_NORM = 0.05


class TinyLM(nn.Module):
    """Embedding, one residual projection that is adapted, and an LM head."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, DIM)
        self.q_proj = nn.Linear(DIM, DIM, bias=False)
        self.lm_head = nn.Linear(DIM, VOCAB, bias=False)
        self.config = SimpleNamespace(name_or_path="", architectures=["TinyForCausalLM"])

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        hidden = self.embed(input_ids)
        return SimpleNamespace(logits=self.lm_head(hidden + self.q_proj(hidden)))


def _batch(rows_per_adapter: list[int], seed: int) -> dict[str, torch.Tensor]:
    """A merged batch whose adapters differ in sequence length and in supervised tokens."""
    generator = torch.Generator().manual_seed(seed)
    parts = {}
    for slot, rows in enumerate(rows_per_adapter):
        length = 5 + 2 * slot
        input_ids = torch.randint(1, VOCAB, (rows, length), generator=generator)
        labels = torch.randint(1, VOCAB, (rows, length), generator=generator)
        labels[:, : 1 + slot] = IGNORE
        parts[slot] = {"input_ids": input_ids, "labels": labels}
    return merge_adapter_batches(parts, len(rows_per_adapter), pad_token_id=PAD, ignore_index=IGNORE)


def _recipe(
    model: TinyLM, tmp_path: Path, adapters: Sequence[SimpleNamespace | AdapterConfig] = ADAPTERS
) -> MultiLoRARecipeForNextTokenPrediction:
    """A recipe around ``model`` with the attributes ``setup()`` would have built, and SGD as the optimizer."""
    peft_config = MultiLoRAConfig(target_modules=["q_proj"], num_slots=len(adapters), max_rank=MAX_RANK)
    slots = peft_config.build(model)
    for slot, adapter in enumerate(adapters):
        slots.init_slot(slot, rank=adapter.rank, alpha=adapter.alpha, seed=adapter.seed)
        # B starts at zero, which would hide A's gradient.
        state = slots.slot_state_dict(slot)
        state["q_proj.lora_B.weight"] = torch.randn(state["q_proj.lora_B.weight"].shape) * 0.3
        slots.load_slot_state_dict(slot, state)

    recipe = object.__new__(MultiLoRARecipeForNextTokenPrediction)
    recipe.cfg = SimpleNamespace(
        adapters=adapters,
        optimizer=build_optimizer_config(torch.optim.SGD, {"lr": 123.0}),
        get=lambda key, default=None: default,
        to_yaml_dict=lambda **kwargs: {},
    )
    recipe.peft_config = peft_config
    recipe.model_parts = [model]
    recipe.adapter_slots = AdapterSlots(model)
    recipe._slot_parameters = [nn.ParameterList(slots.slot_parameters(slot)) for slot in range(len(adapters))]
    recipe.device_mesh = None
    recipe.optimizer = recipe._build_adapter_optimizers()
    recipe.lr_scheduler = None
    recipe.loss_fn = MaskedCrossEntropy()
    recipe.dist_env = SimpleNamespace(device=torch.device("cpu"), world_size=1, is_main=True)
    recipe.moe_mesh = None
    recipe.distributed_config = None
    recipe.step_scheduler = SimpleNamespace(step=0, epoch=0)
    recipe.timestamp = time.perf_counter()
    recipe.mfu_calculator = SimpleNamespace(get_flops=lambda input_ids: None)
    recipe.tokenizer = None
    recipe.checkpointer = Checkpointer(
        CheckpointingConfig(
            enabled=True,
            checkpoint_dir=str(tmp_path / "checkpoints"),
            model_save_format="safetensors",
            save_consolidated=False,
            is_peft=True,
        ),
        dp_rank=0,
        tp_rank=0,
        pp_rank=0,
        moe_mesh=None,
    )
    return recipe


def _single_adapter_step(
    model: TinyLM, adapter: SimpleNamespace, lora_a: torch.Tensor, lora_b: torch.Tensor, batch: dict, rows: slice
) -> tuple[float, float, torch.Tensor, torch.Tensor]:
    """One clipped SGD step of one adapter alone on its own rows, written out in float64.

    Returns:
        The adapter's loss, its gradient norm before clipping, and the updated A and B.
    """
    lora_a = lora_a.double().requires_grad_()
    lora_b = lora_b.double().requires_grad_()
    hidden = model.embed.weight.double()[batch["input_ids"][rows]]
    delta = hidden @ lora_a.T @ lora_b.T * (adapter.alpha / adapter.rank)
    logits = (hidden + hidden @ model.q_proj.weight.double().T + delta) @ model.lm_head.weight.double().T
    labels = batch["labels"][rows]
    supervised = labels != IGNORE
    loss = nn.functional.cross_entropy(logits[supervised], labels[supervised], reduction="sum") / supervised.sum()
    grad_a, grad_b = torch.autograd.grad(loss, (lora_a, lora_b))
    norm = torch.sqrt(grad_a.square().sum() + grad_b.square().sum())
    scale = adapter.lr * min(1.0, MAX_GRAD_NORM / (norm.item() + 1e-6))
    return loss.item(), norm.item(), lora_a.detach() - scale * grad_a, lora_b.detach() - scale * grad_b


def test_merged_batch_orders_rows_by_adapter_and_pads_to_the_longest_sequence():
    first = {
        "input_ids": torch.tensor([[5, 6, 7]]),
        "labels": torch.tensor([[IGNORE, 6, 7]]),
        "loss_mask": torch.tensor([[0, 1, 1]]),  # only this adapter's dataset emits it
    }
    second = {"input_ids": torch.tensor([[1, 2, 3, 4, 5], [9, 8, 7, 6, 5]]), "labels": torch.tensor([[2] * 5, [3] * 5])}

    merged = merge_adapter_batches({2: second, 0: first}, 3, pad_token_id=PAD, ignore_index=IGNORE)

    assert merged["input_ids"].tolist() == [[5, 6, 7, PAD, PAD], [1, 2, 3, 4, 5], [9, 8, 7, 6, 5]]
    assert merged["labels"].tolist() == [[IGNORE, 6, 7, IGNORE, IGNORE], [2] * 5, [3] * 5]
    assert merged[ADAPTER_ROWS_KEY].tolist() == [1, 0, 2]
    assert set(merged) == {"input_ids", "labels", ADAPTER_ROWS_KEY}

    loader = AdapterBatchLoader(
        {0: [first], 1: [second]}, num_adapters=2, rows_per_adapter=2, pad_token_id=PAD, ignore_index=IGNORE
    )
    with pytest.raises(ValueError, match="slot 0 produced 1 rows; every adapter must contribute 2 rows"):
        next(iter(loader))


def test_config_splits_the_local_batch_equally_between_adapters():
    dataset = {"_target_": "nemo_automodel.components.datasets.llm.squad.make_squad_dataset", "split": "train"}
    adapters = [
        {"name": name, "rank": rank, "alpha": 8, "lr": 1e-4, "dataset": dataset} for name, rank in (("a", 4), ("b", 2))
    ]

    def view(local_batch_size: int) -> MultiLoRAConfigView:
        return MultiLoRAConfigView(
            ConfigNode({"step_scheduler": {"local_batch_size": local_batch_size}, "adapters": adapters})
        )

    config = view(6).dataloader
    assert config.rows_per_adapter == 3
    assert [(loader.batch_size, loader.drop_last) for loader in config.dataloaders.values()] == [(3, True), (3, True)]
    assert [adapter.rank for adapter in view(6).adapters] == [4, 2]

    with pytest.raises(ValueError, match="local_batch_size=5 cannot be split equally between 2 adapters"):
        view(5).adapters


def test_joint_step_gives_every_adapter_the_step_it_takes_alone(tmp_path: Path):
    """Loss normalization, clipping and the update of an adapter must not depend on the other adapter."""
    torch.manual_seed(0)
    model = TinyLM()
    recipe = _recipe(model, tmp_path)
    # The step itself takes any number of rows per adapter; unequal ones tell the spans apart.
    adapter_rows = [2, 4]
    batch = _batch(adapter_rows, seed=1)
    before = [recipe.adapter_slots.slot_state_dict(slot) for slot in range(len(ADAPTERS))]

    metrics = recipe._run_train_optim_step([batch], MAX_GRAD_NORM).metrics

    start = 0
    for slot, adapter in enumerate(ADAPTERS):
        rows = slice(start, start + adapter_rows[slot])
        start += adapter_rows[slot]
        loss, norm, lora_a, lora_b = _single_adapter_step(
            model, adapter, before[slot]["q_proj.lora_A.weight"], before[slot]["q_proj.lora_B.weight"], batch, rows
        )
        # The norms are above the threshold, so the clip is what the update shows.
        assert norm > 2 * MAX_GRAD_NORM
        assert metrics[f"loss/{adapter.name}"] == pytest.approx(loss, rel=1e-5)
        assert metrics[f"grad_norm/{adapter.name}"] == pytest.approx(norm, rel=1e-4)
        after = recipe.adapter_slots.slot_state_dict(slot)
        torch.testing.assert_close(after["q_proj.lora_A.weight"].double(), lora_a, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(after["q_proj.lora_B.weight"].double(), lora_b, rtol=1e-4, atol=1e-6)
    assert metrics["loss"] == pytest.approx(sum(metrics[f"loss/{adapter.name}"] for adapter in ADAPTERS))


@pytest.fixture
def process_group(tmp_path: Path):
    """The checkpoint save path synchronizes ranks, so it needs an initialized group."""
    torch.distributed.init_process_group("gloo", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1)
    try:
        yield
    finally:
        torch.distributed.destroy_process_group()


def test_saved_adapters_load_through_the_single_lora_path(tmp_path: Path, process_group):
    torch.manual_seed(0)
    model = TinyLM()
    recipe = _recipe(model, tmp_path)

    recipe.save_checkpoint(epoch=0, step=3, train_loss=1.0, val_loss={"first": 0.5})

    for slot, adapter in enumerate(ADAPTERS):
        adapter_dir = tmp_path / "checkpoints" / "epoch_0_step_3" / adapter.name / "model"
        hf_config = json.loads((adapter_dir / "adapter_config.json").read_text())
        assert (hf_config["r"], hf_config["lora_alpha"], hf_config["target_modules"]) == (
            adapter.rank,
            adapter.alpha,
            ["q_proj"],
        )
        # Only single-LoRA code from here on: the config stored next to the adapter rebuilds the layers.
        restored = TinyLM()
        apply_lora_to_linear_modules(restored, PeftConfig(**load_automodel_peft_config_dict(str(adapter_dir))))
        recipe.checkpointer.load_model(restored, str(adapter_dir))

        expected = recipe.adapter_slots.slot_state_dict(slot)
        torch.testing.assert_close(restored.q_proj.lora_A.weight, expected["q_proj.lora_A.weight"], rtol=0, atol=0)
        torch.testing.assert_close(restored.q_proj.lora_B.weight, expected["q_proj.lora_B.weight"], rtol=0, atol=0)


def numbered_rows(num_rows: int, first: int) -> list[dict[str, torch.Tensor]]:
    """A dataset of one-token rows whose token is the row's number, counted from ``first``."""
    return [
        {"input_ids": torch.tensor([first + row]), "labels": torch.tensor([first + row])} for row in range(num_rows)
    ]


def test_every_epoch_draws_a_new_order_of_every_adapter_dataset():
    """The scheduler's epoch must reach every adapter's sampler, or every epoch replays the first one."""
    sizes = {"long": (12, 100), "short": (8, 200)}
    adapters = [
        {
            "name": name,
            "rank": 4,
            "alpha": 8,
            "lr": 1e-4,
            "dataset": {"_target_": f"{__name__}.numbered_rows", "num_rows": num_rows, "first": first},
        }
        for name, (num_rows, first) in sizes.items()
    ]
    config = MultiLoRAConfigView(
        ConfigNode({"step_scheduler": {"local_batch_size": 4}, "adapters": adapters})
    ).dataloader
    loader = config.build(dp_rank=0, dp_world_size=1, tokenizer=SimpleNamespace(pad_token_id=PAD))
    num_epochs = 4
    scheduler = StepScheduler(
        global_batch_size=4, local_batch_size=4, dp_size=1, dataloader=loader, num_epochs=num_epochs
    )

    # Rows each adapter contributes in each epoch, in order; the short dataset sets the epoch length.
    orders: dict[str, list[list[int]]] = {name: [] for name in sizes}
    for epoch in scheduler.epochs:
        scheduler.set_epoch(epoch)
        epoch_rows = {name: [] for name in sizes}
        for batches in scheduler:
            for batch in batches:
                tokens = batch["input_ids"][:, 0].tolist()
                epoch_rows["long"] += tokens[:2]
                epoch_rows["short"] += tokens[2:]
        for name, rows in epoch_rows.items():
            orders[name].append(rows)

    for name, (num_rows, first) in sizes.items():
        assert len(orders[name]) == num_epochs
        assert all(len(rows) == 8 for rows in orders[name])
        assert all(rows != orders[name][0] for rows in orders[name][1:]), name
        assert set().union(*orders[name]) == set(range(first, first + num_rows)), name


def test_fractional_alpha_is_kept_and_exported(tmp_path: Path, process_group):
    dataset = {"_target_": "nemo_automodel.components.datasets.llm.squad.make_squad_dataset", "split": "train"}
    nodes = [
        {"name": name, "rank": 4, "alpha": alpha, "lr": 1e-4, "dataset": dataset}
        for name, alpha in (("fractional", 0.5), ("whole", 8))
    ]
    adapters = MultiLoRAConfigView(ConfigNode({"step_scheduler": {"local_batch_size": 2}, "adapters": nodes})).adapters
    assert [adapter.alpha for adapter in adapters] == [0.5, 8]

    torch.manual_seed(0)
    recipe = _recipe(TinyLM(), tmp_path, adapters)
    assert recipe.adapter_slots.slot_spec(0).alpha / recipe.adapter_slots.slot_spec(0).rank == 0.125

    recipe.save_checkpoint(epoch=0, step=1, train_loss=1.0, val_loss=None)
    exported = [
        json.loads((tmp_path / "checkpoints" / "epoch_0_step_1" / name / "model" / "adapter_config.json").read_text())
        for name in ("fractional", "whole")
    ]
    assert [config["lora_alpha"] for config in exported] == [0.5, 8]
