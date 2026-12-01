# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real DCP regression for PEFT loading into multiple local pipeline stages."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

from nemo_automodel.components.checkpoint.stateful_wrappers import ModelState

pytestmark = pytest.mark.cpu_only


def test_peft_restore_keeps_full_tensors_for_every_local_pipeline_stage(tmp_path: Path) -> None:
    """Two singleton-FSDP stages must load from the same full adapter snapshot.

    Real Gloo broadcast and DCP installation expose mutation of the input
    mapping, even on one rank. GPU recipe tests cover cross-rank interleaving.
    """
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp_shard",))
        parts, saved = [], {}
        for index in (0, 2):
            part = torch.nn.Module()
            part.layers = torch.nn.ModuleDict({str(index): torch.nn.Linear(4, 4, bias=False)})
            fully_shard(part, mesh=mesh)
            parts.append(part)
            saved[f"base_model.model.layers.{index}.weight"] = torch.full((4, 4), float(index + 1))

        ModelState(parts, is_peft=True).load_state_dict(saved, broadcast_from_rank0=True)

        assert all(not isinstance(value, DTensor) for value in saved.values())
        for index, part in zip((0, 2), parts):
            parameter = part.layers[str(index)].weight
            torch.testing.assert_close(parameter.full_tensor(), torch.full((4, 4), float(index + 1)), rtol=0, atol=0)
    finally:
        dist.destroy_process_group()
