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
#
# Provenance: the expected behaviour (an fp32 shadow of the trainable parameters) is that of
# FlowModelWrapper.ema_initialize / ema_update, src/lafa/flow_model.py lines 467-490 of large-flow-lms
# (https://github.com/lafa-gh/large-flow-lms) at commit 40885e933dd2798e4589e57a8cf1883839c76f0f,
# Apache License 2.0. The original code is not imported; the expected values are restated as the recurrence.

"""EMAManager's fp32 shadow under FSDP2 on two gloo ranks."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, init_device_mesh

from nemo_automodel.components.training.ema import EMAManager

pytestmark = pytest.mark.cpu_only

DECAY = 0.9
WORLD_SIZE = 2


def _linear(dtype: torch.dtype = torch.float32) -> nn.Linear:
    torch.manual_seed(0)
    return nn.Linear(3, 5, bias=True).to(dtype)


def _fsdp_worker(rank: int, init_file: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD_SIZE)
    torch.set_num_threads(1)
    try:
        mesh = init_device_mesh("cpu", (WORLD_SIZE,), mesh_dim_names=("dp_shard",))
        # 5 rows over 2 ranks: uneven shards.
        model = fully_shard(_linear(torch.bfloat16), mesh=mesh)
        ema = EMAManager(model, DECAY)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        reference = {name: p.full_tensor().float().clone() for name, p in model.named_parameters()}
        generator = torch.Generator().manual_seed(7)
        for step in range(5):
            for parameter in model.parameters():
                gradient = torch.randn(parameter.shape, generator=generator)
                parameter.grad = torch.distributed.tensor.distribute_tensor(
                    gradient.to(parameter.dtype), parameter.device_mesh, parameter.placements
                )
            optimizer.step()
            optimizer.zero_grad()
            ema.update(model)
            for name, parameter in model.named_parameters():
                reference[name] = DECAY * reference[name] + (1 - DECAY) * parameter.full_tensor().float()
        for name, shadow in ema._shadow.items():
            assert isinstance(shadow, DTensor) and shadow.dtype == torch.float32, name
            assert shadow.placements == dict(model.named_parameters())[name].placements, name
            torch.testing.assert_close(shadow.full_tensor(), reference[name], atol=1e-6, rtol=0.0, msg=name)
    finally:
        dist.destroy_process_group()


def test_sharded_shadow_equals_the_ema_of_the_gathered_parameters(tmp_path: Path):
    """On 2 FSDP2 ranks the shadow is a float32 DTensor with the parameter's placement and matches a full EMA."""
    mp.spawn(_fsdp_worker, args=(str(tmp_path / "init"),), nprocs=WORLD_SIZE, join=True)
