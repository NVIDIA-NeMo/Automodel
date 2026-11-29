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

"""Small updates must accumulate on BF16 weights trained by a recipe's optimizer block.

A BF16 weight of 0.125 has neighbours 4.9e-4 apart, so an Adam update of 1e-5 rounds back to 0.125 when the
optimizer steps the BF16 weight itself. An optimizer that keeps FP32 master weights lets 50 such updates add
up to one BF16 step. Requires CUDA and the Transformer Engine PyTorch extension.
"""

from pathlib import Path

import pytest
import torch

from nemo_automodel.components.config.loader import load_yaml_config
from nemo_automodel.recipes._typed_config import RecipeConfig
from nemo_automodel.shared.import_utils import safe_import_te

REPO_ROOT = Path(__file__).resolve().parents[3]
RECIPE = REPO_ROOT / "examples" / "vlm_finetune" / "gemma4" / "gemma4_2b.yaml"
START = 0.125
STEPS = 50


class _OneWeight(torch.nn.Module):
    """A module with one BF16 weight vector of shape [elements]."""

    def __init__(self, elements: int = 64) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.full((elements,), START, dtype=torch.bfloat16, device="cuda"))


def _step_with_unit_gradients(optimizer: torch.optim.Optimizer, weight: torch.nn.Parameter) -> None:
    for _ in range(STEPS):
        weight.grad = torch.ones_like(weight)
        optimizer.step()


def _adamw_in_fp32(lr: float, beta1: float, beta2: float, eps: float, weight_decay: float) -> torch.Tensor:
    """AdamW with decoupled weight decay on one FP32 weight under unit gradients, written out by hand.

    Returns:
        Scalar FP32 tensor: the weight after ``STEPS`` updates starting at ``START``.
    """
    weight = torch.tensor(START, dtype=torch.float32)
    grad = torch.tensor(1.0, dtype=torch.float32)
    exp_avg = torch.tensor(0.0, dtype=torch.float32)
    exp_avg_sq = torch.tensor(0.0, dtype=torch.float32)
    for step in range(1, STEPS + 1):
        weight = weight * (1.0 - lr * weight_decay)
        exp_avg = beta1 * exp_avg + (1.0 - beta1) * grad
        exp_avg_sq = beta2 * exp_avg_sq + (1.0 - beta2) * grad * grad
        denom = exp_avg_sq.sqrt() / (1.0 - beta2**step) ** 0.5 + eps
        weight = weight - (lr / (1.0 - beta1**step)) * exp_avg / denom
    return weight


@pytest.fixture(autouse=True)
def _require_cuda_and_transformer_engine() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    has_te, _ = safe_import_te()
    if not has_te:
        pytest.skip("requires the Transformer Engine PyTorch extension")


def test_recipe_optimizer_accumulates_updates_below_bf16_spacing() -> None:
    """The recipe's optimizer block moves a BF16 weight exactly as FP32 AdamW rounded to BF16 does."""
    config = RecipeConfig(load_yaml_config(RECIPE))
    model = _OneWeight()
    (optimizer,) = config.optimizer.build(model)
    group = optimizer.param_groups[0]

    _step_with_unit_gradients(optimizer, model.weight)

    expected = _adamw_in_fp32(
        lr=group["lr"],
        beta1=group["betas"][0],
        beta2=group["betas"][1],
        eps=group["eps"],
        weight_decay=group["weight_decay"],
    ).to(torch.bfloat16)
    assert expected.item() != START, "the reference must move by at least one BF16 step for this test to mean anything"
    assert model.weight.dtype == torch.bfloat16
    assert torch.equal(model.weight.detach().cpu(), expected.expand_as(model.weight))
