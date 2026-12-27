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

"""CPU smoke test for the Uno-Plus dLLM training path.

Drives the per-step sequence of ``DiffusionLMSFTRecipe`` (``setup_extra``, then ``pre_step`` and
``forward_backward``) against a tiny Qwen3 with Automodel LoRA.
"""

import json
import types

import pytest
import torch
from safetensors.torch import load_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules
from nemo_automodel.components.loss.dllm_loss import UnoPlusHeads
from nemo_automodel.recipes.dllm.strategy import get_dllm_strategy
from nemo_automodel.recipes.dllm.train_ft import DiffusionLMSFTRecipe
from nemo_automodel.recipes.dllm.uno_plus_export import UnoPlusHeadsAddon

VOCAB = 128
SEQ_LEN = 24
BATCH = 2
CURRICULUM = {
    "tokens_per_step": BATCH * SEQ_LEN,
    "stages": [
        {"block_size": 2, "tokens": 3 * BATCH * SEQ_LEN},
        {"block_size": 4, "tokens": 3 * BATCH * SEQ_LEN},
    ],
}
STAGED_CURRICULUM = {"schedule": "staged", "choices": [2, 4]}
CFG = {
    "seed": 7,
    "step_scheduler.global_batch_size": BATCH,
    "dataset.seq_length": SEQ_LEN,
}


class _Scheduler:
    def __init__(self):
        self.num_steps = 5

    def step(self, increment: int) -> None:
        self.num_steps += increment


def _tiny_lora_model() -> Qwen3ForCausalLM:
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=2 * SEQ_LEN,
        attn_implementation="sdpa",
    )
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(config)
    for param in model.parameters():
        param.requires_grad_(False)
    apply_lora_to_linear_modules(model, PeftConfig(target_modules=["*_proj"], dim=4, alpha=64, use_triton=False))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.05)
    return model


def _setup(dllm_cfg: dict | None = None, *, max_steps: int = 6):
    """Return ``(strategy, recipe)`` after ``create_loss_fn`` and ``setup_extra``, as the recipe runs them."""
    strategy = get_dllm_strategy("uno_plus")
    loss_fn = strategy.create_loss_fn(dllm_cfg or {"block_curriculum": CURRICULUM, "rectifier_rank": 8})
    model = _tiny_lora_model()

    def apply_corruption(input_ids, loss_mask, microbatch_idx=0):
        return strategy.apply_corruption(
            input_ids, loss_mask, 0, eps=1.0, block_size=None, half_life_ratio=None, generator=torch.Generator()
        )

    recipe = types.SimpleNamespace(
        cfg=types.SimpleNamespace(get=lambda key, default=None: CFG.get(key, default)),
        dist_env=types.SimpleNamespace(device=torch.device("cpu")),
        model_parts=[model],
        distributed_config=types.SimpleNamespace(
            defer_fsdp_grad_sync=True, autocast_dtype=None, cp_size=1, tp_size=1, mp_policy=None
        ),
        peft_config=types.SimpleNamespace(use_dora=False),
        mask_token_id=None,
        te_quantization=None,
        device_mesh=None,
        dllm_loss_fn=loss_fn,
        dllm_strategy=strategy,
        optimizer=[torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)],
        lr_scheduler=[_Scheduler()],
        step_scheduler=types.SimpleNamespace(step=0, max_steps=max_steps),
        _dllm_loss_buffer=[],
        _position_decay_tv_buffer=[],
        _dflash_correct_per_pos_buffer=[],
        _dflash_count_per_pos_buffer=[],
        _get_dp_group_size=lambda include_cp=True: 1,
        _apply_corruption=apply_corruption,
    )
    strategy.setup_extra(recipe)
    return strategy, recipe


def _batch() -> dict:
    """``input_ids`` and ``loss_mask`` of shape ``[batch, sequence]``; the first third is prompt."""
    torch.manual_seed(1)
    loss_mask = torch.zeros(BATCH, SEQ_LEN, dtype=torch.long)
    loss_mask[:, SEQ_LEN // 3 :] = 1
    return {"input_ids": torch.randint(0, 16, (BATCH, SEQ_LEN)), "loss_mask": loss_mask}


def _train_step(strategy, recipe, step: int) -> dict:
    recipe.step_scheduler.step = step
    batch = _batch()
    num_noise, _ = strategy.pre_step(recipe, [batch])
    noisy = batch["_noisy_input_ids"]
    loss_buffer = []
    strategy.forward_backward(recipe, 0, batch, loss_buffer=loss_buffer, num_diffusion_tokens=num_noise, num_batches=1)
    return {"loss": loss_buffer[0].item(), "noisy": noisy}


def test_uno_plus_position_decay_step():
    strategy, recipe = _setup({"block_length": 8, "tv_loss_type": "position_decay", "rectifier_rank": 8})
    _train_step(strategy, recipe, step=0)
    assert len(recipe._position_decay_tv_buffer) == 1
    assert torch.isfinite(recipe._position_decay_tv_buffer[0])


@pytest.mark.parametrize(
    "cfg",
    [
        {"block_length": 1},
        {"block_curriculum": {"schedule": "balanced", "choices": [4, 1]}},
        {"block_curriculum": {"tokens_per_step": 8, "stages": [{"block_size": 1, "tokens": 8}]}},
    ],
)
def test_uno_plus_position_decay_requires_valid_block_sizes(cfg):
    with pytest.raises(ValueError, match="block sizes >= 2"):
        get_dllm_strategy("uno_plus").create_loss_fn({**cfg, "tv_loss_type": "position_decay"})


def test_uno_plus_rejects_unknown_tv_loss_type():
    with pytest.raises(ValueError, match="tv_loss_type"):
        get_dllm_strategy("uno_plus").create_loss_fn({"block_length": 8, "tv_loss_type": "unknown"})


def test_uno_plus_attaches_heads_to_model_and_optimizer():
    strategy, recipe = _setup()
    model = recipe.model_parts[0]
    assert isinstance(strategy.heads, UnoPlusHeads)
    assert model.uno_plus_heads is strategy.heads
    assert recipe.optimizer[0].param_groups[-1]["params"] == list(strategy.heads.parameters())


def test_uno_plus_step_trains_adapter_and_heads_with_full_vocab_noise():
    strategy, recipe = _setup()
    result = _train_step(strategy, recipe, step=0)
    model = recipe.model_parts[0]

    assert torch.isfinite(torch.tensor(result["loss"])) and result["loss"] > 0
    with_grad = {name for name, p in model.named_parameters() if p.grad is not None}
    assert {f"uno_plus_heads.{name}" for name, _ in strategy.heads.named_parameters()} <= with_grad
    assert all("lora_" in name or name.startswith("uno_plus_heads.") for name in with_grad)
    assert result["noisy"].max() >= 16  # drawn from the full vocabulary, not [0, max(input_ids) + 1)
    assert len(recipe._dflash_correct_per_pos_buffer[0]) == strategy.block_size


def test_uno_plus_gates_adapter_on_noisy_response_tokens_only():
    strategy, recipe = _setup()
    model = recipe.model_parts[0]
    noise_mask = _batch()["loss_mask"].bool()
    lora = next(m for m in model.modules() if hasattr(m, "_lora_token_gate"))
    with strategy._forward_context(model, torch.zeros_like(noise_mask, dtype=torch.long), noise_mask):
        assert torch.equal(lora._lora_token_gate, torch.cat([noise_mask, torch.zeros_like(noise_mask)], dim=1))
    assert lora._lora_token_gate is None


@pytest.mark.parametrize("curriculum", [CURRICULUM, STAGED_CURRICULUM], ids=["token_budget", "staged"])
def test_uno_plus_restarts_optimizer_once_per_curriculum_stage(curriculum):
    strategy, recipe = _setup({"block_curriculum": curriculum, "rectifier_rank": 8})
    _train_step(strategy, recipe, step=2)
    recipe.optimizer[0].step()
    assert recipe.optimizer[0].state
    recipe.lr_scheduler[0].num_steps = 3

    _train_step(strategy, recipe, step=3)
    assert strategy.block_size == 4
    assert not recipe.optimizer[0].state and recipe.lr_scheduler[0].num_steps == 0

    recipe.optimizer[0].step()
    _train_step(strategy, recipe, step=3)  # the same step again (e.g. validation) does not restart twice
    assert recipe.optimizer[0].state


def test_dllm_recipe_defers_resume_until_the_strategy_exists():
    recipe = DiffusionLMSFTRecipe.__new__(DiffusionLMSFTRecipe)
    recipe.load_checkpoint("epoch_0_step_10")
    assert recipe._deferred_restore_from == "epoch_0_step_10"


def test_uno_plus_draft_window_and_standalone_export(tmp_path):
    """A ``draft_window`` run trains, and the standalone files hold the trained heads in the serving layout."""
    strategy, recipe = _setup({"block_length": 4, "draft_window": 8, "rectifier_rank": 8})
    assert strategy.draft_window == 8
    result = _train_step(strategy, recipe, step=0)
    assert torch.isfinite(torch.tensor(result["loss"])) and result["loss"] > 0
    recipe.optimizer[0].step()

    addons = strategy.checkpoint_addons()
    assert len(addons) == 1 and isinstance(addons[0], UnoPlusHeadsAddon)
    export_dir = tmp_path / "model"
    addons[0].pre_save(
        model_state=None,
        model_path=str(export_dir),
        consolidated_path=None,
        hf_metadata_dir=None,
        tokenizer=None,
        peft_config=None,
        exported_tensor_names=(),
        fqn_to_file_index_mapping=None,
        fqn_to_dtype_mapping=None,
        original_model_path=None,
        v4_compatible=False,
        legacy_paramwrapper_layout=False,
        process_group=None,
    )
    rect_cfg = json.loads((export_dir / "rectifier_config.json").read_text())
    assert rect_cfg == {"type": "vanilla", "rank": 8, "vocab_size": VOCAB, "hidden_size": 32}
    rect_weights = load_file(str(export_dir / "rectifier_model.safetensors"))
    assert set(rect_weights) == {"markov_w1.weight", "markov_w2.weight"}
    assert torch.equal(rect_weights["markov_w1.weight"], strategy.heads.markov_w1.weight)
    assert torch.equal(rect_weights["markov_w2.weight"], strategy.heads.markov_w2.weight)

    conf_cfg = json.loads((export_dir / "confidence_config.json").read_text())
    assert conf_cfg == {
        "input_dim": 40,
        "hidden_size": 32,
        "with_rectifier": True,
        "rectifier_rank": 8,
        "detach_features": True,
    }
    conf_weights = load_file(str(export_dir / "confidence_model.safetensors"))
    assert set(conf_weights) == {"weight", "bias"}
    assert torch.equal(conf_weights["weight"], strategy.heads.confidence.weight)
    assert torch.equal(conf_weights["bias"], strategy.heads.confidence.bias)


def test_uno_plus_staged_and_balanced_schedules():
    """Staged grows the block size by phase; balanced covers every size once per cycle."""
    staged_strategy, staged_recipe = _setup(
        {
            "rectifier_rank": 8,
            "block_curriculum": {"schedule": "staged", "choices": [2, 4, 8, 16], "reset_optimizer_each_stage": True},
        },
        max_steps=8,
    )
    seen_staged = []
    for step in range(8):
        staged_recipe.step_scheduler.step = step
        staged_strategy.pre_step(staged_recipe, [])
        seen_staged.append(staged_strategy.block_size)
    assert seen_staged == [2, 2, 4, 4, 8, 8, 16, 16]

    # Disabling reset_optimizer_each_stage preserves optimizer state across stage boundaries.
    no_reset_strategy, no_reset_recipe = _setup(
        {
            "rectifier_rank": 8,
            "block_curriculum": {"schedule": "staged", "choices": [2, 4], "reset_optimizer_each_stage": False},
        },
        max_steps=6,
    )
    _train_step(no_reset_strategy, no_reset_recipe, step=2)
    no_reset_recipe.optimizer[0].step()
    assert no_reset_recipe.optimizer[0].state
    _train_step(no_reset_strategy, no_reset_recipe, step=3)
    assert no_reset_strategy.block_size == 4
    assert no_reset_recipe.optimizer[0].state

    balanced_strategy, balanced_recipe = _setup(
        {"rectifier_rank": 8, "block_curriculum": {"schedule": "balanced", "choices": "2,4,8", "choice_seed": 123}},
        max_steps=12,
    )
    cycle_0, cycle_1 = [], []
    for step in range(6):
        balanced_recipe.step_scheduler.step = step
        balanced_strategy.pre_step(balanced_recipe, [])
        (cycle_0 if step < 3 else cycle_1).append(balanced_strategy.block_size)
    assert sorted(cycle_0) == [2, 4, 8]
    assert sorted(cycle_1) == [2, 4, 8]


@pytest.mark.parametrize(
    ("mode", "curriculum", "message"),
    [
        ("uno_plus", {**CURRICULUM, **STAGED_CURRICULUM}, "not both"),
        ("uno_plus", {"schedule": "balanced", "choices": [2, 2, 4]}, "unique"),
        ("uno_plus", {"schedule": "balanced", "choices": [2, 4], "reset_optimizer_each_stage": True}, "balanced"),
        ("uno", {**STAGED_CURRICULUM, "reset_optimizer_each_stage": True}, "uno_plus"),
    ],
)
def test_block_curriculum_rejects_options_it_would_ignore(mode, curriculum, message):
    with pytest.raises(ValueError, match=message):
        get_dllm_strategy(mode).create_loss_fn({"block_curriculum": curriculum})
