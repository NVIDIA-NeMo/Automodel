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

"""AutoModel recipe integration checks for the Track 3 optimizer comparison."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from nemo_automodel.cli.utils import resolve_recipe_name
from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.datasets.llm.track3_config import Track3DataloaderConfig
from nemo_automodel.components.distributed.config import DDPConfig
from nemo_automodel.components.models.track3.gpt import Track3GPT
from nemo_automodel.components.optim.hyperball import AdamH
from nemo_automodel.components.models.track3.optimizer import Track3OptimizerConfig
from nemo_automodel.recipes._dist_utils import shard_optimizers_for_megatron_fsdp
from nemo_automodel.recipes._typed_config import RecipeConfig
from nemo_automodel.recipes.llm.train_track3 import Track3Recipe, _sum_bucket

_YAML_DIR = Path(__file__).resolve().parents[3] / "examples/llm_pretrain/track3"


@pytest.mark.parametrize(
    "arm,steps", [("adam", 5625), ("adamw", 5625), ("adamh", 4875), ("muonh", 3325), ("muonw", 3350)]
)
def test_native_config_resolves_arm_and_binary_stream(arm, steps):
    raw = yaml.safe_load((_YAML_DIR / f"{arm}.yaml").read_text())
    assert resolve_recipe_name(raw["recipe"]).endswith("train_track3.Track3Recipe")
    config = RecipeConfig(ConfigNode(raw))
    assert config.optimizer.arm == arm
    assert config.optimizer.schedule_steps == config.step_scheduler.max_steps == steps
    assert isinstance(config.dataloader, Track3DataloaderConfig)
    assert isinstance(config.validation_dataloaders["default"], Track3DataloaderConfig)
    assert config.dataloader.dataset_config.data_dir == "data/fineweb10B"
    if arm in {"muonh", "muonw"}:
        assert config.optimizer.ns_variant == "hyperball_12"


@pytest.mark.parametrize("arm", ["adamw", "adam", "adamh", "muonh", "muonw"])
def test_every_parameter_has_the_submitted_optimizer(arm):
    model = Track3GPT(variant="hyperball", device="cpu", vocab_size=48, model_dim=16, head_dim=8, num_layers=1)
    is_muon = arm in {"muonh", "muonw"}
    config = Track3OptimizerConfig(arm=arm, ns_variant="hyperball_12" if is_muon else None)
    optimizers = config.build(model)
    aux, mat = shard_optimizers_for_megatron_fsdp(model, optimizers, DDPConfig())
    assert isinstance(aux, torch.optim.AdamW)
    assert [id(p) for p in aux.param_groups[0]["params"]] == [id(model.embed.weight)]
    assert [id(p) for p in aux.param_groups[1]["params"]] == [id(model.proj.weight)]
    assert {id(p) for p in aux.param_groups[2]["params"]} == {id(p) for p in model.parameters() if p.ndim == 1}
    assert {id(p) for group in mat.param_groups for p in group["params"]} == {
        id(p) for p in model.blocks.parameters() if p.ndim == 2
    }
    if arm == "adamh":
        assert isinstance(mat, AdamH)
        config.set_learning_rates(optimizers, 0)
        param = mat.param_groups[0]["params"][0]
        param.grad = torch.ones_like(param)
        before = param.detach().clone()
        mat.step()
        torch.testing.assert_close(param, before)
        assert mat.state[param]["step"].item() == 1
        assert mat.state[param]["exp_avg"].abs().sum() > 0


@pytest.mark.parametrize(
    "arm,step,aux_scale,mat_scale",
    [
        ("adamw", 0, 1 / 250, 1 / 250),
        ("adamw", 249, 1, 1),
        ("adamw", 4500, 2 / 7, 2 / 7),
        ("adamh", 0, 1, 0),
        ("adamh", 249, 1, 249 / 250),
        ("adamh", 250, 1, 4625 / 4875),
        ("muonh", 2660, 0.5, 0.2),
        ("muonw", 2680, 2 / 7, 2 / 7),
    ],
)
def test_update_rates_match_submission(arm, step, aux_scale, mat_scale):
    config = Track3OptimizerConfig(arm=arm, ns_variant="hyperball_12" if arm.startswith("muon") else None)
    optimizers = [torch.optim.SGD([nn.Parameter(torch.ones(1))], lr=rate) for rate in (0.3, 0.018)]
    for opt in optimizers:
        opt.param_groups[0]["initial_lr"] = opt.param_groups[0]["lr"]
    config.set_learning_rates(optimizers, step)
    assert optimizers[0].param_groups[0]["lr"] == pytest.approx(0.3 * aux_scale)
    assert optimizers[1].param_groups[0]["lr"] == pytest.approx(0.018 * mat_scale)


class _ScalarSum(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))

    def forward(self, input_ids, labels):
        return (self.weight * input_ids - labels).square().sum()


def _check_native_sum(rank: int, init_file: str) -> None:
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=f"file://{init_file}")
    try:
        ddp = DistributedDataParallel(_ScalarSum())
        ddp.register_comm_hook(ddp.process_group, _sum_bucket)
        recipe = Track3Recipe.__new__(Track3Recipe)
        recipe.model_parts = [ddp]
        recipe.dist_env = SimpleNamespace(device=torch.device("cpu"))
        losses = []
        for index in range(2):
            value = torch.tensor([[rank * 2 + index + 1.0]])
            batch = {"input_ids": value, "labels": torch.zeros_like(value)}
            recipe._forward_backward_step(index, batch, loss_buffer=losses, num_label_tokens=4, num_batches=2)
        # Unnormalized derivative of sum_i (2*x_i)^2 wrt weight is 4 * (1+4+9+16).
        torch.testing.assert_close(ddp.module.weight.grad, torch.tensor(120.0))
        report = torch.stack(losses).sum()
        dist.all_reduce(report)
        torch.testing.assert_close(report, torch.tensor(30.0))
    finally:
        dist.destroy_process_group()


def test_native_gradient_is_global_sum_and_report_is_global_mean(tmp_path):
    mp.spawn(_check_native_sum, args=(str(tmp_path / "ddp_init"),), nprocs=2)
