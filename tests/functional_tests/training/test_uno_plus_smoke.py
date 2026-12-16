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
"""Two-GPU Uno-Plus (diffusion-adapter + rectifier + confidence head) training smoke test."""

from __future__ import annotations

import copy
import math
import os

import datasets
import pytest
import torch

from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
from nemo_automodel.components.loss.dllm_loss import UnoPlusDistillLoss
from nemo_automodel.recipes.dllm.strategy import UnoPlusStrategy
from nemo_automodel.recipes.dllm.train_ft import DiffusionLMSFTRecipe

datasets.disable_caching()


def _trained_state(recipe: DiffusionLMSFTRecipe) -> dict[str, torch.Tensor]:
    return {
        name: param.full_tensor().detach().clone()
        for name, param in recipe.model_parts[0].named_parameters()
        if param.requires_grad
    }


def _train(recipe: DiffusionLMSFTRecipe) -> list[float]:
    losses = []
    original_train_step = recipe._run_train_optim_step

    def train_step(batches, *args, **kwargs):
        if recipe.step_scheduler.step == 4 and torch.distributed.get_rank() == 1:
            # Rank 1 has no supervised token at step 4; it must still join the heads' reduce-scatter.
            for batch in batches:
                batch["loss_mask"].zero_()
        log_data = original_train_step(batches, *args, **kwargs)
        losses.append(float(log_data.metrics["loss"]))
        return log_data

    recipe._run_train_optim_step = train_step
    recipe.run_train_validation_loop()
    return losses


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Uno-Plus functional test requires 2 GPUs")
def test_uno_plus_smoke():
    """End-to-end smoke test of ``dllm.mode: uno_plus`` on two data-parallel ranks:

    - the Uno-Plus strategy and loss are wired up, and the heads are attached to the model, FSDP-sharded over
      the data-parallel mesh, and trained by the recipe optimizer
    - six steps through the 2 -> 4 -> 8 curriculum stay finite and reach the last stage
    - a step in which one rank has no supervised token finishes
    - resuming from the step-3 checkpoint reproduces the trained adapter and heads of the uninterrupted run
    """
    cfg = parse_args_and_load_config("tests/functional_tests/dllm/uno_smoke.yaml")
    cfg.set_by_dotted("dllm.mode", "uno_plus")
    cfg.set_by_dotted("dllm.rectifier_rank", 16)
    cfg.set_by_dotted("checkpoint.enabled", True)
    cfg.set_by_dotted("step_scheduler.ckpt_every_steps", 3)
    resume_cfg = copy.deepcopy(cfg)
    recipe = DiffusionLMSFTRecipe(cfg)
    recipe.setup()

    assert isinstance(recipe.dllm_strategy, UnoPlusStrategy)
    assert isinstance(recipe.dllm_loss_fn, UnoPlusDistillLoss)
    heads = recipe.model_parts[0].uno_plus_heads
    assert heads.markov_w1.weight.device_mesh.size() == 2
    optimized = {id(p) for group in recipe.optimizer[0].param_groups for p in group["params"]}
    assert {id(p) for p in heads.parameters()} <= optimized

    losses = _train(recipe)
    assert len(losses) == 6 and all(math.isfinite(loss) for loss in losses), losses
    assert recipe.dllm_strategy.block_size == 8, "the curriculum did not reach its last stage"
    expected = _trained_state(recipe)
    assert any(name.startswith("uno_plus_heads.") for name in expected)

    checkpoint_dir = resume_cfg.checkpoint.checkpoint_dir
    ckpt_model_dir = os.path.join(checkpoint_dir, "epoch_0_step_2", "model")
    if torch.distributed.get_rank() == 0:
        for filename in (
            "rectifier_config.json",
            "rectifier_model.safetensors",
            "confidence_config.json",
            "confidence_model.safetensors",
        ):
            assert os.path.isfile(os.path.join(ckpt_model_dir, filename)), f"Missing exported {filename}"
    resume_cfg.checkpoint.restore_from = os.path.join(checkpoint_dir, "epoch_0_step_2")
    resume_cfg.checkpoint.checkpoint_dir = os.path.join(checkpoint_dir, "resumed")
    resumed = DiffusionLMSFTRecipe(resume_cfg)
    resumed.setup()
    assert resumed.step_scheduler.step == 3
    assert len(_train(resumed)) == 3
    for name, value in _trained_state(resumed).items():
        torch.testing.assert_close(value, expected[name], msg=name)
