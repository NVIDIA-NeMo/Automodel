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

"""Dory's optimizers keep ``DoryForCausalLM.weight_specs`` on the unit hypersphere: the recipes' and under DDP."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from nemo_automodel.components.models.dory.model import DoryForCausalLM
from nemo_automodel.components.optim.optimizer import AdamConfig
from tests.unit_tests.models.dory.test_dory_model import tiny_config

_EXAMPLES = Path(__file__).parents[4] / "examples" / "llm_finetune" / "dory"


@pytest.mark.parametrize("recipe", sorted(path.name for path in _EXAMPLES.glob("*.yaml")))
def test_dory_recipes_optimizer_projects_the_hypersphere_weights_after_its_step(recipe):
    from nemo_automodel.components.config.loader import load_yaml_config
    from nemo_automodel.recipes._typed_config import RecipeConfig

    config = RecipeConfig(load_yaml_config(_EXAMPLES / recipe)).optimizer
    torch.manual_seed(0)
    model = DoryForCausalLM(tiny_config())
    embeddings = model.backbone.embeddings.weight
    embeddings.requires_grad_(False)  # a frozen weight stays out of the optimizer and is not projected
    frozen = embeddings.detach().clone()
    (optimizer,) = config.build(model)
    assert type(optimizer) is torch.optim.Adam  # the YAML's plain Adam, without weight decay (the nGPT recipe)
    assert all(group["weight_decay"] == 0 for group in optimizer.param_groups)
    for group in optimizer.param_groups:
        group["lr"] = 0.1  # a step that moves the weights well off the hypersphere
    for param in model.parameters():
        param.grad = torch.randn_like(param) if param.requires_grad else None
    optimizer.step()
    assert torch.equal(embeddings, frozen)
    for name, weight, axis in model.weight_specs():
        norms = weight.detach().float().norm(dim=axis)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=0, msg=name)


def _ddp_worker(rank: int, world_size: int, init_file: str) -> None:
    """One gloo rank: an Adam step on a DDP-wrapped Dory keeps the weights on the hypersphere and in sync.

    Args:
        rank: Global rank.
        world_size: Number of ranks.
        init_file: Path of the file used for the process-group rendezvous.

    Raises:
        AssertionError: If a unit-hypersphere weight is off the hypersphere after the step, or the ranks'
            parameters differ.
    """
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(0)
        model = DoryForCausalLM(tiny_config()).train()
        ddp = nn.parallel.DistributedDataParallel(model)
        (optimizer,) = AdamConfig(lr=1e-2, weight_decay=0.0).build(ddp)  # registers the projection of ddp.module
        ids = torch.randint(0, 128, (2, 9), generator=torch.Generator().manual_seed(rank))  # different data per rank
        ddp(input_ids=ids, labels=ids).loss.backward()
        optimizer.step()
        for name, weight, axis in model.weight_specs():
            norms = weight.detach().float().norm(dim=axis)
            torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=0, msg=name)
        for name, param in model.named_parameters():
            gathered = [torch.empty_like(param) for _ in range(world_size)]
            dist.all_gather(gathered, param.detach())
            torch.testing.assert_close(gathered[1], gathered[0], atol=0, rtol=0, msg=name)
    finally:
        dist.destroy_process_group()


def test_hypersphere_projection_under_ddp(tmp_path):
    mp.spawn(_ddp_worker, args=(2, str(tmp_path / "init")), nprocs=2, join=True)
