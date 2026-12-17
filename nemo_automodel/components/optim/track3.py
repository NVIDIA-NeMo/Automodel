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

# Track 3 protocol, MIT, Copyright (c) 2024 Keller Jordan.
# https://github.com/KellerJordan/modded-nanogpt/tree/5b957bb4bc594be249c50a70e350e659b32075fb
# records/track_3_optimization/results/{20260430_adamh,20260430_muonh}/*.txt and
# {a63a68d1-24aa-4a22-af9a-224e43209ea4,1bd8db7a-f3a3-4195-856d-cab7e0816443}.txt.
# See examples/llm_pretrain/track3 for the source manifest and MIT notice.

"""Optimizer ownership and schedules from the four Track 3 submissions.

The pinned records and original MIT license are documented in examples/llm_pretrain/track3.
"""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.nn.parallel import DistributedDataParallel

from nemo_automodel.components.optim.optimizer import (
    AdamConfig,
    AdamHConfig,
    AdamWConfig,
    MuonConfig,
    MuonHConfig,
    OptimizerConfig,
)

Track3Arm = Literal["adam", "adamw", "adamh", "muonh", "muonw"]


@dataclass
class Track3OptimizerConfig(OptimizerConfig):
    """Compose the submitted hidden-matrix optimizer and three auxiliary AdamW groups."""

    arm: Track3Arm = "adamw"
    ns_variant: Literal["hyperball_12"] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.param_group_overrides:
            raise ValueError("Track 3 uses the submitted optimizer groups")
        if self.arm in {"muonh", "muonw"} and self.ns_variant != "hyperball_12":
            raise ValueError("Track 3 Muon and MuonH require ns_variant=hyperball_12")
        if self.arm not in {"muonh", "muonw"} and self.ns_variant is not None:
            raise ValueError("ns_variant applies only to the Track 3 Muon and MuonH arms")

    def build(
        self, model: nn.Module, *, device_mesh: DeviceMesh | None = None, is_peft: bool = False
    ) -> list[torch.optim.Optimizer]:
        """Construct disjoint matrix, embedding, output head and vector parameter groups."""
        module = model.module if isinstance(model, DistributedDataParallel) else model
        named = dict(module.named_parameters())
        aux = AdamWConfig(betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0, fused=True).build_from_param_groups(
            [
                {"params": [named["embed.weight"]], "lr": 0.3},
                {"params": [named["proj.weight"]], "lr": 1 / 320},
                {"params": [param for param in module.parameters() if param.ndim < 2], "lr": 0.01},
            ],
            device_mesh=device_mesh,
        )
        matrices = nn.ParameterList(
            param for name, param in named.items() if name.startswith("blocks.") and param.ndim >= 2
        )
        if self.arm == "adamw":
            matrix_config = AdamWConfig(lr=0.0015, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.1, fused=True)
        elif self.arm == "adam":
            matrix_config = AdamConfig(lr=0.0015, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0)
        elif self.arm == "adamh":
            matrix_config = AdamHConfig(lr=0.018, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, fused=True)
        elif self.arm == "muonh":
            assert self.ns_variant == "hyperball_12"
            matrix_config = MuonHConfig(lr=0.018, ns_variant=self.ns_variant, nesterov=True, mu=0.95)
        elif self.arm == "muonw":
            assert self.ns_variant == "hyperball_12"
            matrix_config = MuonConfig(
                lr=0.035, weight_decay=0.025, ns_variant=self.ns_variant, adjust_lr="track3", nesterov=True, mu=0.95
            )
        else:
            raise ValueError(f"Unknown Track 3 arm {self.arm!r}")
        (matrix_opt,) = matrix_config.build(matrices, device_mesh=device_mesh)
        optimizers = [aux, matrix_opt]
        owned = []
        for opt in optimizers:
            for group in opt.param_groups:
                group["initial_lr"] = group["lr"]
                owned.extend(id(p) for p in group["params"])
        if len(set(owned)) != len(owned) or set(owned) != {id(p) for p in module.parameters()}:
            raise ValueError("Track 3 requires each model parameter to have exactly one optimizer owner")
        return optimizers

    @property
    def schedule_steps(self) -> int:
        """Published schedule duration, including when an experiment caps the actual run length."""
        return {"adam": 5625, "adamw": 5625, "adamh": 4875, "muonh": 3325, "muonw": 3350}[self.arm]

    def set_learning_rates(self, optimizers: list[torch.optim.Optimizer], step: int) -> None:
        """Apply the submission's zero-based update schedule, including the zero-LR AdamH first update."""
        if not 0 <= step < self.schedule_steps:
            raise ValueError(f"Update {step} is outside the {self.arm} schedule")
        progress = step / self.schedule_steps
        for index, opt in enumerate(optimizers):
            matrix = index == 1
            cooldown = 0.7
            if self.arm in {"adamh", "muonh"}:
                cooldown = 1.0 if matrix else 0.4
            scale = min(1.0, (1.0 - progress) / cooldown)
            if self.arm in {"adamw", "adam"}:
                scale *= min(1.0, (step + 1) / 250)
            elif self.arm == "adamh" and matrix and step < 250:
                scale = step / 250
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * scale
