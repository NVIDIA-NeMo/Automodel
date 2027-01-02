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

"""Four-rank (gloo, CPU) tests for the mesh topology queries in ``mesh_utils``.

Each rank builds the mesh the way a recipe does (``_create_device_meshes``) and checks
every query against plain index arithmetic on the rank grid, including the values a real
all-reduce returns. The queries without a mesh are checked on the same ranks (DDP) and
in a process that never initialised ``torch.distributed``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nemo_automodel.components.distributed.config import FSDP2Config, MegatronFSDPConfig
from nemo_automodel.components.distributed.mesh import ParallelismSizes
from nemo_automodel.components.distributed.mesh_utils import (
    _create_device_meshes,
    dp_allreduce,
    get_cp_group_size,
    get_dp_group,
    get_dp_group_size,
    get_dp_process_group,
    get_dp_rank,
    get_pp_group,
    get_pp_rank,
    get_tp_rank,
)

# The spawned ranks re-import torch from scratch; they never use CUDA.
pytestmark = [pytest.mark.timeout(70), pytest.mark.cpu_only]

_WORLD_SIZE = 4


@dataclass(frozen=True)
class _Layout:
    """Requested sizes of one mesh over ``_WORLD_SIZE`` ranks; dp takes what the other axes leave."""

    pp: int = 1
    cp: int = 1
    tp: int = 1

    @property
    def dp(self) -> int:
        return _WORLD_SIZE // (self.pp * self.cp * self.tp)


# Megatron-FSDP has no pipeline axis.
_LAYOUTS = {
    "fsdp2": (_Layout(), _Layout(cp=2), _Layout(cp=4), _Layout(tp=2), _Layout(pp=2)),
    "megatron_fsdp": (_Layout(), _Layout(cp=2), _Layout(cp=4), _Layout(tp=2)),
}


def _ranks(group: dist.ProcessGroup | None) -> list[int] | None:
    return None if group is None else sorted(dist.get_process_group_ranks(group))


def _check_queries_with_mesh(strategy: str, layout: _Layout, rank: int) -> None:
    """Compare every query on this rank with index arithmetic on the rank grid."""
    strategy_config = FSDP2Config() if strategy == "fsdp2" else MegatronFSDPConfig()
    device_mesh, _ = _create_device_meshes(
        strategy_config,
        ParallelismSizes(pp_size=layout.pp, cp_size=layout.cp, tp_size=layout.tp),
        world_size=_WORLD_SIZE,
    )

    # Both strategies lay global ranks out row-major over (pp, dp, cp, tp).
    grid = torch.arange(_WORLD_SIZE).reshape(layout.pp, layout.dp, layout.cp, layout.tp)
    pp, dp, cp, tp = (grid == rank).nonzero()[0].tolist()
    dp_peers = grid[pp, :, cp, tp].tolist()
    dp_cp_peers = grid[pp, :, :, tp].flatten().tolist()
    pp_peers = grid[:, dp, cp, tp].tolist()

    assert get_dp_group_size(device_mesh) == layout.dp
    assert get_dp_group_size(device_mesh, include_cp=True) == layout.dp * layout.cp
    assert get_cp_group_size(device_mesh) == layout.cp

    assert get_dp_rank(device_mesh) == dp
    assert get_dp_rank(device_mesh, include_cp=True) == dp * layout.cp + cp
    assert get_tp_rank(device_mesh) == tp
    assert get_pp_rank(device_mesh) == pp

    # get_dp_group has no group for a single rank; get_dp_process_group always has one.
    assert _ranks(get_dp_group(device_mesh)) == (dp_peers if layout.dp > 1 else None)
    assert _ranks(get_dp_group(device_mesh, include_cp=True)) == (dp_cp_peers if layout.dp * layout.cp > 1 else None)
    assert _ranks(get_dp_process_group(device_mesh, include_cp=False)) == dp_peers
    assert _ranks(get_dp_process_group(device_mesh)) == dp_cp_peers
    assert _ranks(get_pp_group(device_mesh)) == (pp_peers if layout.pp > 1 else None)

    local = torch.tensor([float(rank)])
    assert dp_allreduce(device_mesh, local.clone()).item() == sum(dp_peers)
    assert dp_allreduce(device_mesh, local.clone(), include_cp=True).item() == sum(dp_cp_peers)
    assert dp_allreduce(device_mesh, local.clone(), dist.ReduceOp.MAX).item() == max(dp_peers)
    if layout.dp == 1:
        # Nothing to reduce over: the tensor comes back as passed.
        assert dp_allreduce(device_mesh, local) is local


def _check_queries_without_mesh(rank: int) -> None:
    """DDP builds no mesh: the queries describe the default process group."""
    assert get_dp_group(None) is None
    assert get_dp_process_group(None) is None
    assert get_pp_group(None) is None
    assert get_dp_group_size(None, include_cp=True) == _WORLD_SIZE
    assert get_dp_rank(None, include_cp=True) == rank
    assert (get_cp_group_size(None), get_tp_rank(None), get_pp_rank(None)) == (1, 0, 0)
    assert dp_allreduce(None, torch.tensor([float(rank)])).item() == sum(range(_WORLD_SIZE))


def _worker(rank: int, strategy: str, init_file: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=_WORLD_SIZE)
    try:
        for layout in _LAYOUTS[strategy]:
            _check_queries_with_mesh(strategy, layout, rank)
        _check_queries_without_mesh(rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("strategy", ["fsdp2", "megatron_fsdp"])
def test_mesh_queries_match_rank_layout(strategy: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Keep the gloo ranks on CPU tensors when the host has GPUs.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    mp.spawn(_worker, args=(strategy, str(tmp_path / "process-group")), nprocs=_WORLD_SIZE, join=True)


def test_mesh_queries_without_mesh_or_process_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """A single process that never initialised torch.distributed is one replica at rank 0."""
    monkeypatch.setattr(dist, "is_initialized", lambda: False)

    assert get_dp_group(None) is None
    assert get_dp_process_group(None) is None
    assert get_pp_group(None) is None
    assert get_dp_group_size(None) == 1
    assert get_dp_rank(None) == 0
    assert (get_cp_group_size(None), get_tp_rank(None), get_pp_rank(None)) == (1, 0, 0)
    local = torch.tensor([3.0])
    assert dp_allreduce(None, local) is local
