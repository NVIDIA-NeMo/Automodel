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

"""Uno and Uno-Plus training smoke test."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import datasets
import pytest
import torch

from safetensors.torch import load_file

from nemo_automodel.components._peft.lora import LinearLoRA
from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
from nemo_automodel.components.loss.dllm_loss import UnoDistillLoss
from nemo_automodel.recipes.dllm.strategy import UnoStrategy
from nemo_automodel.recipes.dllm.train_ft import DiffusionLMSFTRecipe

datasets.disable_caching()


def _get_cfg_path() -> str:
    argv = sys.argv[1:]
    for i, tok in enumerate(argv):
        if tok in ("--config", "-c"):
            if i + 1 >= len(argv):
                raise ValueError("Expected a path after --config")
            return argv[i + 1]
    raise ValueError("Expected --config/-c to be provided by the functional-test launcher")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Uno functional test requires CUDA")
def test_uno_smoke():
    """End-to-end smoke test of ``dllm.mode: uno``:

    - build the dLLM recipe from a config that selects the Uno strategy on a LoRA model
    - assert: the Uno strategy and loss are the ones wired up, the model carries the LoRA adapter the
      gate needs, and the block-size curriculum is parsed from the config
    - run the training loop and assert every step's loss is finite and the curriculum reached its last stage
    """
    cfg = parse_args_and_load_config(_get_cfg_path())
    recipe = DiffusionLMSFTRecipe(cfg)
    recipe.setup()

    assert isinstance(recipe.dllm_strategy, UnoStrategy)
    assert isinstance(recipe.dllm_loss_fn, UnoDistillLoss)
    assert any(isinstance(m, LinearLoRA) for m in recipe.model_parts[0].modules()), "Uno trains a LoRA adapter"
    assert recipe.dllm_strategy.block_size == 2, "the curriculum starts at its first stage"

    # Per-step loss/gradient correctness is asserted by the CPU unit tests in
    # tests/unit_tests/recipes/dllm/test_uno_recipe_smoke.py; here the loop must run and stay finite.
    losses = []
    original_train_step = recipe._run_train_optim_step

    def train_step(batches, *args, **kwargs):
        log_data = original_train_step(batches, *args, **kwargs)
        losses.append(float(log_data.metrics["loss"]))
        return log_data

    recipe._run_train_optim_step = train_step
    recipe.run_train_validation_loop()
    assert len(losses) == 6, losses
    assert all(math.isfinite(loss) for loss in losses), losses
    assert recipe.dllm_strategy.block_size == 8, "the curriculum did not reach its last stage"

@pytest.mark.skipif("UNO_SMOKE_DIR" not in os.environ, reason="Requires the two-rank Uno-Plus launcher")
def test_uno_plus_resume():
    """Train through a stage reset, restore in a fresh job, then cross the next boundary."""
    cfg = parse_args_and_load_config(_get_cfg_path())
    root = Path(os.environ["UNO_SMOKE_DIR"])
    cfg.checkpoint.enabled = True
    run = os.environ["UNO_SMOKE_RUN"]
    cfg.step_scheduler.ckpt_every_steps = 3
    cfg.checkpoint.checkpoint_dir = str(root / run)
    cfg.checkpoint.model_save_format = "safetensors"
    cfg.model.attn_implementation = "flex_attention"
    cfg.dllm.block_curriculum.reset_optimizer_each_stage = True
    cfg.dllm.rectifier = {"head_type": "vanilla", "rank": 8}
    cfg.dllm.confidence = {"enabled": True, "alpha": 0.1, "with_rectifier": True}
    cfg.lr_scheduler = {"lr_decay_style": "constant", "lr_warmup_steps": 1}
    resume = run == "resume"
    if resume:
        checkpoint = next((root / "baseline").rglob("epoch_*_step_2"))
        cfg.checkpoint.restore_from = str(checkpoint)

    recipe = DiffusionLMSFTRecipe(cfg)
    recipe.setup()
    assert recipe.dist_env.world_size == 2
    state = recipe.uno_aux_state
    if resume:
        assert recipe.step_scheduler.step == 3
        expected = torch.load(checkpoint / "uno_aux_state.pt", weights_only=True, map_location="cpu")
        assert state.last_reset_step == 2
        torch.testing.assert_close(state.state_dict()["aux_heads"], expected["aux_heads"], rtol=0, atol=0)
        assert state.optimizers[0].state
        assert state.state_dict()["lr_schedulers"] == expected["lr_schedulers"]

    recipe.run_train_validation_loop()
    assert state.last_reset_step == 4
    assert recipe.dllm_strategy.block_size == 8
    for param in state.aux_heads.parameters():
        assert torch.isfinite(param).all()
        replica = param.detach().clone()
        torch.distributed.broadcast(replica, src=0)
        torch.testing.assert_close(param, replica, rtol=0, atol=0)

    torch.distributed.barrier()
    export = next((root / run).rglob("epoch_*_step_5")) / "model"
    for name in ("adapter", "rectifier", "confidence"):
        assert (export / f"{name}_model.safetensors").is_file()
        assert (export / f"{name}_config.json").is_file()
    if resume:
        baseline = next((root / "baseline").rglob("epoch_*_step_5"))
        expected = torch.load(baseline / "uno_aux_state.pt", weights_only=True, map_location="cpu")
        torch.testing.assert_close(state.state_dict()["aux_heads"], expected["aux_heads"])
        torch.testing.assert_close(
            load_file(export / "adapter_model.safetensors"),
            load_file(baseline / "model" / "adapter_model.safetensors"),
        )
