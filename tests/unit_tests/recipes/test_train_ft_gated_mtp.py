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

"""Gated-LoRA MTP through the real non-PP ``_forward_backward_step`` of the fine-tuning recipe.

The LoRA gradients of a training step are compared with references built without the dense layout: one causal
forward per (anchor, depth), so that the layout, the mask, the loss alignment, and the soft-MTP gradient routing
are all checked against first principles.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import Qwen3Config, Qwen3ForCausalLM

from nemo_automodel.components._peft.lora import LinearLoRA, PeftConfig, apply_lora_to_linear_modules, lora_token_gate
from nemo_automodel.components.checkpoint.stateful_wrappers import ModelState
from nemo_automodel.components.config.loader import load_yaml_config
from nemo_automodel.components.datasets.llm.neat_packing import neat_pack_dataset
from nemo_automodel.components.datasets.utils import neat_packed_collater
from nemo_automodel.components.loss.masked_ce import MaskedCrossEntropy
from nemo_automodel.components.models.common.packing import configure_packing
from nemo_automodel.components.speculative.gated_mtp import GatedMTPConfig, GatedMTPSampler
from nemo_automodel.recipes._typed_config import RecipeConfig
from nemo_automodel.recipes.llm.train_ft import TrainFinetuneRecipeForNextTokenPrediction
from tests.unit_tests.recipes.test_train_ft import (
    TestRunTrainOptimStepSetsMoEScale as _OptimizerStepFixture,
)

_VOCAB = 64
_MASK_IDS = [62, 63]
_SCALING = 0.5


@pytest.mark.cpu_only
def test_paper_recipe_reaches_max_steps_beyond_ten_epochs() -> None:
    """A short dataset must repeat until the paper recipe's update budget is reached."""
    path = Path(__file__).resolve().parents[3] / "examples/llm_finetune/mtp_finetune/qwen3_4b_gated_lora_mtp_paper.yaml"
    config = RecipeConfig(load_yaml_config(path))
    loader = DataLoader(list(range(16)), batch_size=1)
    scheduler = replace(config.step_scheduler, max_steps=23, preemption_signal=None).build(
        loader, dp_group_size=1, local_batch_size=1
    )
    completed = []
    for epoch in scheduler.epochs:
        scheduler.set_epoch(epoch)
        for _ in scheduler:
            completed.append(scheduler.step)
    assert completed == list(range(23))
    assert scheduler.step == 23


def _build_lora_model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=_VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        attn_implementation="eager",
    )
    model = Qwen3ForCausalLM(config)
    apply_lora_to_linear_modules(model, PeftConfig(target_modules=["*_proj"], dim=4, alpha=8, use_triton=False))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.1)
    return model


def _make_recipe(model, monkeypatch, *, distillation_mode: str, objective: Literal["mtp", "ce_lcm"] = "mtp"):
    """Build a minimal harness around the real non-PP ``_forward_backward_step`` with gated MTP enabled."""
    recipe = TrainFinetuneRecipeForNextTokenPrediction.__new__(TrainFinetuneRecipeForNextTokenPrediction)
    object.__setattr__(
        recipe, "cfg", SimpleNamespace(mtp=SimpleNamespace(distillation_mode=distillation_mode, scaling_factor=None))
    )
    object.__setattr__(recipe, "dist_env", SimpleNamespace(device=torch.device("cpu")))
    object.__setattr__(recipe, "device_mesh", object())
    object.__setattr__(recipe, "pp_enabled", False)
    object.__setattr__(recipe, "tokenizer", SimpleNamespace(pad_token_id=0))
    object.__setattr__(recipe, "te_quantization", None)
    object.__setattr__(recipe, "model_parts", [model])
    object.__setattr__(recipe, "distributed_config", SimpleNamespace(defer_fsdp_grad_sync=True))
    object.__setattr__(recipe, "loss_fn", MaskedCrossEntropy())
    object.__setattr__(recipe, "domain_mixture", None)
    object.__setattr__(recipe, "_get_cp_group_size", lambda: 1)
    object.__setattr__(recipe, "_get_dp_group_size", lambda include_cp=False: 1)
    object.__setattr__(
        recipe,
        "gated_mtp",
        GatedMTPConfig(mask_token_ids=_MASK_IDS, scaling_factor=_SCALING, objective=objective).build(),
    )
    recipe._mtp_accept_metrics = []

    class _IdentitySharder:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def shard(self, batch):
            return nullcontext, batch

    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.ContextParallelSharder", _IdentitySharder)
    return recipe


def _batch():
    """Two rows of 6 tokens; ``labels[t]`` is token ``t + 1``, unsupervised at the end of each row."""
    torch.manual_seed(1)
    input_ids = torch.randint(0, 60, (2, 6))
    labels = torch.cat([input_ids[:, 1:], torch.full((2, 1), -100)], dim=1)
    labels[1, 3:] = -100
    return input_ids, labels


def _lora_grads(model):
    return {name: param.grad.clone() for name, param in model.named_parameters() if "lora_" in name}


def _sequential_mtp_logits(model, input_ids, anchor: int, depth: int) -> torch.Tensor:
    """Logits of the depth-``depth`` mask token appended after ``anchor``, from a plain causal forward.

    Args:
        input_ids: Tensor of shape [1, sequence], one row.

    Returns:
        Tensor of shape [1, vocab].
    """
    ids = torch.cat([input_ids[:, : anchor + 1], torch.tensor([_MASK_IDS[:depth]])], dim=1)
    position_ids = torch.cat([torch.arange(anchor + 1), anchor + torch.arange(1, depth + 1)]).unsqueeze(0)
    gate = torch.tensor([[False] * (anchor + 1) + [True] * depth])
    with lora_token_gate(model, gate):
        return model(input_ids=ids, position_ids=position_ids).logits[:, -1]


def _sequential_mtp_hidden(model, input_ids, anchor: int, depth: int) -> torch.Tensor:
    """Hidden state of the depth-``depth`` mask token appended after ``anchor``, from a plain causal forward.

    Same construction as ``_sequential_mtp_logits``, but returns the pre-``lm_head`` hidden state so the
    sampler can be applied to it, exactly as the dense recipe path does.
    """
    ids = torch.cat([input_ids[:, : anchor + 1], torch.tensor([_MASK_IDS[:depth]])], dim=1)
    position_ids = torch.cat([torch.arange(anchor + 1), anchor + torch.arange(1, depth + 1)]).unsqueeze(0)
    gate = torch.tensor([[False] * (anchor + 1) + [True] * depth])
    with lora_token_gate(model, gate):
        return model(input_ids=ids, position_ids=position_ids, output_hidden_states=True).hidden_states[-1][:, -1]


def _build_lora_model_with_sampler() -> Qwen3ForCausalLM:
    """A tiny LoRA model with the normally initialized paper sampler attached."""
    model = _build_lora_model()
    sampler = GatedMTPSampler(hidden_size=model.config.hidden_size, num_depths=len(_MASK_IDS))
    model.gated_mtp_sampler = sampler
    return model


def _reference_lora_and_sampler_grads(input_ids, labels):
    """Soft-MTP loss gradients (LoRA + sampler) from one causal forward per (anchor, depth), with the
    sampler's "previous token" sequentially chained off the PRECEDING depth's own just-sampled token
    (arXiv:2507.11851 Sec. 2.3 / Fig. 3, box-2) -- matching the real dense training path exactly. Depth
    1 has no preceding sampler step, so it starts from the ordinary NTP prediction instead."""
    model = _build_lora_model_with_sampler()
    model.train()
    sampler = model.gated_mtp_sampler
    num_label_tokens = int((labels != -100).sum())
    num_depths = len(_MASK_IDS)
    with torch.no_grad(), lora_token_gate(model, torch.zeros_like(input_ids, dtype=torch.bool)):
        base_probs = model(input_ids=input_ids).logits.softmax(-1)
    loss = 0.0
    for b in range(input_ids.shape[0]):
        for t in range(input_ids.shape[1]):
            prev_id = base_probs[b, t].argmax(-1, keepdim=True).detach()
            for d in range(1, num_depths + 1):
                hidden = _sequential_mtp_hidden(model, input_ids[b : b + 1], t, d)
                prev_emb = model.get_input_embeddings()(prev_id.unsqueeze(0))[:, 0]
                logits = model.lm_head(sampler(hidden, prev_emb))
                prev_id = logits.argmax(-1).detach()
                if t + d >= labels.shape[1] or labels[b, t + d] == -100:
                    continue
                term = -(base_probs[b : b + 1, t + d] * logits.float().log_softmax(-1)).sum()
                loss = loss + _SCALING / num_depths * term / num_label_tokens
    loss.backward()
    grads = _lora_grads(model)
    grads.update({name: p.grad.clone() for name, p in sampler.named_parameters()})
    return grads


def test_training_step_routes_soft_mtp_through_the_sampler(monkeypatch):
    """The real dense training step, with a sampler attached, must match an independent reference built
    from one causal forward per (anchor, depth) -- exercising the exact sequential "previous token"
    chaining added for the sampler, not just that the code runs."""
    model = _build_lora_model_with_sampler()
    model.train()
    recipe = _make_recipe(model, monkeypatch, distillation_mode="soft")
    input_ids, labels = _batch()
    loss_buffer = []

    recipe._forward_backward_step(
        0,
        {"input_ids": input_ids, "labels": labels},
        loss_buffer=loss_buffer,
        num_label_tokens=int((labels != -100).sum()),
        num_batches=1,
        is_train=True,
    )

    expected = _reference_lora_and_sampler_grads(input_ids, labels)
    grads = _lora_grads(model)
    grads.update({name: p.grad.clone() for name, p in model.gated_mtp_sampler.named_parameters()})
    assert grads.keys() == expected.keys()
    for name, grad in grads.items():
        assert torch.count_nonzero(grad) > 0, name
        torch.testing.assert_close(grad, expected[name], rtol=1e-4, atol=1e-6, msg=lambda msg: f"{name}: {msg}")
    assert len(loss_buffer) == 1 and torch.isfinite(loss_buffer[0])


def _reference_lora_grads(input_ids, labels, *, soft: bool):
    """LoRA gradients of the MTP objective, built from one causal forward per (anchor, depth).

    Depth ``d`` at anchor ``t`` predicts ``labels[t + d]``. Hard: cross-entropy to that token. Soft: on top of the
    hard term, the soft-MTP KL-recovery turns the gradient into that of a cross-entropy to the base model's own
    next-token distribution at position ``t + d``.
    """
    model = _build_lora_model()
    model.train()
    num_label_tokens = int((labels != -100).sum())
    num_depths = len(_MASK_IDS)
    with torch.no_grad(), lora_token_gate(model, torch.zeros_like(input_ids, dtype=torch.bool)):
        base_probs = model(input_ids=input_ids).logits.softmax(-1)
    loss = 0.0
    for b in range(input_ids.shape[0]):
        for t in range(input_ids.shape[1]):
            for d in range(1, num_depths + 1):
                if t + d >= labels.shape[1] or labels[b, t + d] == -100:
                    continue
                logits = _sequential_mtp_logits(model, input_ids[b : b + 1], t, d)
                if soft:
                    term = -(base_probs[b : b + 1, t + d] * logits.float().log_softmax(-1)).sum()
                else:
                    term = F.cross_entropy(logits.float(), labels[b : b + 1, t + d], reduction="sum")
                loss = loss + _SCALING / num_depths * term / num_label_tokens
    loss.backward()
    return _lora_grads(model)


def _reference_paper_loss(model: Qwen3ForCausalLM, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Evaluate the paper using independent causal forwards for each anchor and depth.

    Args:
        model: Tiny frozen base model with trainable LoRA and sampler modules.
        input_ids: Tensor of shape [batch, sequence].
        labels: Tensor of shape [batch, sequence], with -100 at ignored positions.

    Returns:
        Scalar batch mean of base CE, sampler CE, and target-grouped LCM.
    """
    with lora_token_gate(model, torch.zeros_like(input_ids, dtype=torch.bool)):
        clean = model(input_ids=input_ids, output_hidden_states=True)
    sampler = model.gated_mtp_sampler
    clean_sampler = model.lm_head(sampler(clean.hidden_states[-1], model.get_input_embeddings()(input_ids)))
    losses = []
    for row in range(input_ids.shape[0]):
        ce_terms, matches = [], {}
        for anchor in range(input_ids.shape[1]):
            if labels[row, anchor] == -100:
                continue
            target = labels[row, anchor].view(1)
            ce_terms.append(
                F.cross_entropy(clean.logits[row, anchor].view(1, -1), target)
                + F.cross_entropy(clean_sampler[row, anchor].view(1, -1), target)
            )
            prev_id = clean.logits[row, anchor].argmax(-1).view(1, 1)
            for depth in range(1, len(_MASK_IDS) + 1):
                hidden = _sequential_mtp_hidden(model, input_ids[row : row + 1], anchor, depth)
                sampled = model.lm_head(sampler(hidden, model.get_input_embeddings()(prev_id)[:, 0]))
                prev_id = sampled.argmax(-1).view(1, 1)
                position = anchor + depth
                if position >= input_ids.shape[1] or labels[row, position] == -100:
                    continue
                target = labels[row, position].view(1)
                ce_terms.append(F.cross_entropy(model.lm_head(hidden), target) + F.cross_entropy(sampled, target))
                matches.setdefault(position, []).append(
                    F.mse_loss(hidden[0], clean.hidden_states[-1][row, position].detach())
                )
        consistency = sum(torch.stack(terms).mean() for terms in matches.values())
        consistency = consistency / (labels[row] != -100).sum()
        losses.append(torch.stack(ce_terms).mean() + consistency)
    return _SCALING * torch.stack(losses).mean()


@pytest.mark.parametrize("microbatch_sizes", [(3,), (2, 1), (1, 1, 1)])
@pytest.mark.parametrize("activation_checkpointing", [False, True])
def test_paper_step_matches_causal_reference_after_clipping_and_update(
    monkeypatch: pytest.MonkeyPatch, microbatch_sizes: tuple[int, ...], activation_checkpointing: bool
) -> None:
    """Check full gradients, norm, and update with partial accumulation and AC replay."""
    model = _build_lora_model_with_sampler().train()
    reference = _build_lora_model_with_sampler().train()
    if activation_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    recipe = _make_recipe(model, monkeypatch, distillation_mode="hard", objective="ce_lcm")
    ids, labels = _batch()
    ids, labels = torch.cat([ids, ids[:1].flip(-1)]), torch.cat([labels, labels[:1]])
    labels[0, 0] = -100  # A future supervised target cannot activate this ignored anchor.
    loss_buffer = []
    start = 0
    for idx, size in enumerate(microbatch_sizes):
        end = start + size
        recipe._forward_backward_step(
            idx,
            {"input_ids": ids[start:end], "labels": labels[start:end]},
            loss_buffer=loss_buffer,
            num_label_tokens=int((labels != -100).sum()),
            num_batches=len(microbatch_sizes),
            num_samples=ids.shape[0],
        )
        start = end
    reference_loss = _reference_paper_loss(reference, ids, labels)
    reference_loss.backward()
    torch.testing.assert_close(torch.stack(loss_buffer).sum(), reference_loss.detach(), atol=1e-6, rtol=1e-5)
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    reference_params = dict(reference.named_parameters())
    for name, param in trainable.items():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert torch.count_nonzero(param.grad) > 0, name
        torch.testing.assert_close(param.grad, reference_params[name].grad, atol=1e-6, rtol=1e-4)
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.05)
    reference_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.05)
    assert norm > 0.05  # Clipping must actually execute.
    torch.testing.assert_close(norm, reference_norm, atol=1e-6, rtol=1e-5)
    torch.optim.AdamW(model.parameters(), lr=1e-4).step()
    torch.optim.AdamW(reference.parameters(), lr=1e-4).step()
    for name, param in model.named_parameters():
        torch.testing.assert_close(param, reference_params[name], atol=1e-7, rtol=1e-5)
    assert all(getattr(module, "_lora_token_gate", None) is None for module in model.modules())


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
@pytest.mark.parametrize(("objective", "distillation_mode"), [("mtp", "hard"), ("mtp", "soft"), ("ce_lcm", "hard")])
def test_neat_packed_optimizer_step_matches_unpacked_documents(
    monkeypatch: pytest.MonkeyPatch, objective: str, distillation_mode: str, attn_implementation: str
) -> None:
    """Real NEAT packs must log the loss and produce the gradients of their separate documents.

    The recipe's own optimizer step counts the samples, so uneven packs, a single-document pack, and a
    document without supervision all have to keep the unpacked per-sample weights.
    """
    torch.manual_seed(5)
    documents = []
    for length in (12, 5, 4, 3):
        ids = torch.randint(0, 60, (length,)).tolist()
        documents.append({"input_ids": ids, "labels": [-100, *ids[2:], -100]})
    documents[2]["labels"] = [-100] * 4

    def build() -> Qwen3ForCausalLM:
        needs_sampler = objective == "ce_lcm" or distillation_mode == "soft"
        model = (_build_lora_model_with_sampler() if needs_sampler else _build_lora_model()).train()
        model.config._attn_implementation = attn_implementation
        return model

    def optimizer_step(
        model: Qwen3ForCausalLM, batches: list[dict[str, torch.Tensor]]
    ) -> tuple[float, dict[str, torch.Tensor]]:
        """Run the recipe's whole optimizer step.

        Args:
            model: The gated-LoRA model to train.
            batches: Accumulation microbatches of Tensors of shape [batch, sequence].

        Returns:
            The logged loss, and each trainable parameter's gradient by name, in the parameter's shape.
        """
        forward_recipe = _make_recipe(model, monkeypatch, distillation_mode=distillation_mode, objective=objective)
        fixture = _OptimizerStepFixture()
        fixture.setup_method()
        recipe = fixture._make_recipe(monkeypatch, pp_enabled=False, dp_group_size=1)
        recipe.cfg.mtp = forward_recipe.cfg.mtp
        for name in ("model_parts", "loss_fn", "gated_mtp", "distributed_config"):
            object.__setattr__(recipe, name, getattr(forward_recipe, name))
        monkeypatch.setattr(
            recipe,
            "_forward_backward_step",
            TrainFinetuneRecipeForNextTokenPrediction._forward_backward_step.__get__(recipe),
        )
        trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
        optimizer = torch.optim.SGD(trainable.values(), lr=0.01)
        recipe.optimizer = [optimizer]
        grads = {}
        optimizer.register_step_pre_hook(
            lambda *_: grads.update({name: param.grad.clone() for name, param in trainable.items()})
        )
        try:
            sample = recipe._run_train_optim_step(batches)
        finally:
            fixture.teardown_method()
        return sample.metrics["loss"], grads

    packed_model = build()
    packing = configure_packing(attn_implementation, model=packed_model)
    packs = neat_pack_dataset(Dataset.from_list(documents), split="train", pack_size=14)
    packed = [neat_packed_collater([pack], packing=packing) for pack in packs]
    assert sorted(int(batch["_packed_seq_ids"].max()) for batch in packed) == [1, 3]
    unpacked = [{key: torch.tensor([value]) for key, value in document.items()} for document in documents]

    loss, grads = optimizer_step(packed_model, packed)
    expected_loss, expected_grads = optimizer_step(build(), unpacked)
    assert loss == pytest.approx(expected_loss, rel=1e-5)
    assert grads.keys() == expected_grads.keys()
    for name, expected in expected_grads.items():
        assert torch.count_nonzero(expected) > 0, name
        torch.testing.assert_close(grads[name], expected, atol=1e-6, rtol=1e-4, msg=lambda msg: f"{name}: {msg}")


def test_paper_checkpoint_resume_matches_uninterrupted_update(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Production PEFT serialization must preserve sampler weights and Adam moments."""
    model = _build_lora_model_with_sampler().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    recipe = _make_recipe(model, monkeypatch, distillation_mode="hard", objective="ce_lcm")
    ids, labels = _batch()

    def step(trainer: TrainFinetuneRecipeForNextTokenPrediction, opt: torch.optim.Optimizer) -> None:
        trainer._forward_backward_step(
            0,
            {"input_ids": ids, "labels": labels},
            loss_buffer=[],
            num_label_tokens=int((labels != -100).sum()),
            num_batches=1,
        )
        torch.nn.utils.clip_grad_norm_(trainer.model_parts[0].parameters(), 0.1)
        opt.step()
        opt.zero_grad(set_to_none=True)

    step(recipe, optimizer)
    adapter = ModelState(model, is_peft=True).state_dict()
    assert sum("gated_mtp_sampler" in name for name in adapter) == 8
    assert all("embed_tokens" not in name for name in adapter)
    path = tmp_path / "paper_checkpoint.pt"
    torch.save({"adapter": adapter, "optimizer": optimizer.state_dict()}, path)
    step(recipe, optimizer)

    resumed = _build_lora_model_with_sampler().train()
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=1e-4)
    state = torch.load(path, weights_only=True)
    ModelState(resumed, is_peft=True).load_state_dict(state["adapter"], broadcast_from_rank0=False)
    resumed_optimizer.load_state_dict(state["optimizer"])
    resumed_recipe = _make_recipe(resumed, monkeypatch, distillation_mode="hard", objective="ce_lcm")
    step(resumed_recipe, resumed_optimizer)
    for actual, expected in zip(resumed.parameters(), model.parameters()):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for actual, expected in zip(resumed_optimizer.state.values(), optimizer.state.values()):
        for name in actual:
            torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)


@pytest.mark.parametrize("unsupported", ["soft", "linear_loss", "domain_mixture"])
def test_paper_setup_rejects_incompatible_objectives(monkeypatch: pytest.MonkeyPatch, unsupported: str) -> None:
    """Reject settings the paper path cannot honor instead of silently ignoring them."""
    from nemo_automodel.components.loss.chunked_ce import ChunkedCrossEntropy

    model = _build_lora_model_with_sampler()
    recipe = _make_recipe(
        model, monkeypatch, distillation_mode="soft" if unsupported == "soft" else "hard", objective="ce_lcm"
    )
    object.__setattr__(recipe, "peft_config", PeftConfig(target_modules=["*_proj"]))
    object.__setattr__(recipe, "mesh_context", SimpleNamespace(cp_size=1, tp_size=1))
    model.supports = SimpleNamespace(mtp_enabled=False)
    if unsupported == "linear_loss":
        object.__setattr__(recipe, "loss_fn", ChunkedCrossEntropy(chunk_len=2, compile=False))
    elif unsupported == "domain_mixture":
        object.__setattr__(recipe, "domain_mixture", SimpleNamespace())
    expected = NotImplementedError if unsupported == "domain_mixture" else ValueError
    with pytest.raises(expected, match="ce_lcm"):
        recipe._validate_gated_mtp(is_packed=False)


@pytest.mark.parametrize("distillation_mode", ["hard", "soft"])
def test_training_step_lora_gradients_match_sequential_reference(monkeypatch, distillation_mode):
    model = _build_lora_model()
    model.train()
    recipe = _make_recipe(model, monkeypatch, distillation_mode=distillation_mode)
    input_ids, labels = _batch()
    loss_buffer = []

    recipe._forward_backward_step(
        0,
        {"input_ids": input_ids, "labels": labels},
        loss_buffer=loss_buffer,
        num_label_tokens=int((labels != -100).sum()),
        num_batches=1,
        is_train=True,
    )

    expected = _reference_lora_grads(input_ids, labels, soft=distillation_mode == "soft")
    grads = _lora_grads(model)
    assert grads.keys() == expected.keys()
    for name, grad in grads.items():
        assert torch.count_nonzero(grad) > 0, name
        torch.testing.assert_close(grad, expected[name], rtol=1e-4, atol=1e-6, msg=lambda msg: f"{name}: {msg}")
    assert len(loss_buffer) == 1 and torch.isfinite(loss_buffer[0])
    # the gate is removed once the step, including backward, is done
    assert all(getattr(m, "_lora_token_gate", None) is None for m in model.modules())


def test_eval_step_scores_drafts_against_the_base_model(monkeypatch):
    model = _build_lora_model()
    model.eval()
    recipe = _make_recipe(model, monkeypatch, distillation_mode="hard")
    input_ids, labels = _batch()

    with torch.no_grad():
        recipe._forward_backward_step(
            0,
            {"input_ids": input_ids, "labels": labels},
            loss_buffer=[],
            num_label_tokens=int((labels != -100).sum()),
            num_batches=1,
            is_train=False,
        )
        with lora_token_gate(model, torch.zeros_like(input_ids, dtype=torch.bool)):
            verifier = model(input_ids=input_ids).logits.argmax(-1)
        drafts = {
            (b, t, d): _sequential_mtp_logits(model, input_ids[b : b + 1], t, d).argmax(-1).item()
            for b in range(2)
            for t in range(6)
            for d in (1, 2)
        }

    (metrics,) = recipe._mtp_accept_metrics
    # depth d at anchor t is supervised while labels[t + d] is; the draft is accepted when it equals the base
    # model's own greedy token at t + d, and a depth only counts while every shallower depth was accepted too.
    supervised = {(b, t, d) for (b, t, d) in drafts if t + d < 6 and labels[b, t + d] != -100}
    valid = [sum(1 for b, t, d in supervised if d == depth) for depth in (1, 2)]
    hits_1 = {(b, t) for b, t, d in supervised if d == 1 and drafts[b, t, 1] == verifier[b, t + 1]}
    hits_2 = {(b, t) for b, t in hits_1 if (b, t, 2) in supervised and drafts[b, t, 2] == verifier[b, t + 2]}
    assert valid == [6, 4]
    torch.testing.assert_close(metrics.valid, torch.tensor(valid))
    torch.testing.assert_close(metrics.prefix_hits, torch.tensor([len(hits_1), len(hits_2)]))


def test_eval_step_scores_sampler_refined_drafts_against_the_base_model(monkeypatch):
    """With a sampler attached, the eval acceptance metric must score the SAME sampler-refined
    drafts the model actually produces -- not the raw, un-refined ``lm_head(h)`` projection the
    LoRA was never trained against. Reference built from one causal forward per (anchor, depth),
    with the sampler's "previous token" sequentially chained off the preceding depth's own
    just-sampled token (arXiv:2507.11851 Sec. 2.3 / Fig. 3, box-2), exactly as
    ``_gated_mtp_sampler_logits`` does."""
    model = _build_lora_model_with_sampler()
    model.eval()
    sampler = model.gated_mtp_sampler
    recipe = _make_recipe(model, monkeypatch, distillation_mode="hard")
    input_ids, labels = _batch()

    with torch.no_grad():
        recipe._forward_backward_step(
            0,
            {"input_ids": input_ids, "labels": labels},
            loss_buffer=[],
            num_label_tokens=int((labels != -100).sum()),
            num_batches=1,
            is_train=False,
        )
        with lora_token_gate(model, torch.zeros_like(input_ids, dtype=torch.bool)):
            verifier = model(input_ids=input_ids).logits.argmax(-1)
        drafts = {}
        for b in range(2):
            for t in range(6):
                prev_id = verifier[b, t].view(1, 1)
                for d in (1, 2):
                    hidden = _sequential_mtp_hidden(model, input_ids[b : b + 1], t, d)
                    prev_emb = model.get_input_embeddings()(prev_id)[:, 0]
                    logits = model.lm_head(sampler(hidden, prev_emb))
                    drafts[b, t, d] = logits.argmax(-1).item()
                    prev_id = logits.argmax(-1, keepdim=True)

    (metrics,) = recipe._mtp_accept_metrics
    supervised = {(b, t, d) for (b, t, d) in drafts if t + d < 6 and labels[b, t + d] != -100}
    valid = [sum(1 for b, t, d in supervised if d == depth) for depth in (1, 2)]
    hits_1 = {(b, t) for b, t, d in supervised if d == 1 and drafts[b, t, 1] == verifier[b, t + 1]}
    hits_2 = {(b, t) for b, t in hits_1 if (b, t, 2) in supervised and drafts[b, t, 2] == verifier[b, t + 2]}
    torch.testing.assert_close(metrics.valid, torch.tensor(valid))
    torch.testing.assert_close(metrics.prefix_hits, torch.tensor([len(hits_1), len(hits_2)]))
    # The normally initialized sampler must actually change a raw draft somewhere;
    # otherwise this test could pass even if evaluation bypassed it.
    raw_drafts = {
        (b, t, d): _sequential_mtp_logits(model, input_ids[b : b + 1], t, d).argmax(-1).item() for b, t, d in drafts
    }
    assert raw_drafts != drafts


def test_validate_rejects_setups_that_break_losslessness(monkeypatch):
    model = _build_lora_model()
    recipe = _make_recipe(model, monkeypatch, distillation_mode="hard")
    object.__setattr__(recipe, "peft_config", None)
    object.__setattr__(recipe, "mesh_context", SimpleNamespace(cp_size=1, tp_size=1))
    model.supports = SimpleNamespace(mtp_enabled=False)
    with pytest.raises(ValueError, match="token-gated LoRA adapter"):
        recipe._validate_gated_mtp(is_packed=False)

    object.__setattr__(recipe, "peft_config", PeftConfig(target_modules=["*_proj"], dim=4))
    recipe._validate_gated_mtp(is_packed=False)
    recipe._validate_gated_mtp(is_packed=True, is_neat_packed=True)
    with pytest.raises(NotImplementedError, match="NEAT packing"):
        recipe._validate_gated_mtp(is_packed=True, is_neat_packed=False)
    object.__setattr__(recipe, "mesh_context", SimpleNamespace(cp_size=2, tp_size=1))
    with pytest.raises(NotImplementedError, match="context, or tensor parallelism"):
        recipe._validate_gated_mtp(is_packed=False)

    object.__setattr__(recipe, "mesh_context", SimpleNamespace(cp_size=1, tp_size=1))
    model.model.layers[0].self_attn.sliding_window = 4
    try:
        with pytest.raises(NotImplementedError, match="sliding-window"):
            recipe._validate_gated_mtp(is_packed=False)
    finally:
        model.model.layers[0].self_attn.sliding_window = None

    model.config.sliding_window = 4
    try:
        with pytest.raises(NotImplementedError, match="sliding-window"):
            recipe._validate_gated_mtp(is_packed=False)
    finally:
        model.config.sliding_window = None

    original_lm_head = model.lm_head
    model.lm_head = LinearLoRA(original_lm_head, dim=4, alpha=8)
    try:
        with pytest.raises(NotImplementedError, match="LoRA-adapted lm_head"):
            recipe._validate_gated_mtp(is_packed=False)
    finally:
        model.lm_head = original_lm_head
