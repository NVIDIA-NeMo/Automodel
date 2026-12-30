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

"""Check Hyperball projection over a sharded matrix axis, an expert axis and packed expert matrices."""

import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.tensor import DeviceMesh, Shard, distribute_tensor

from nemo_automodel.components.optim.hyperball import AdamH, MuonH
from nemo_automodel.components.optim.optimizer import AdamHConfig, MuonHConfig
from nemo_automodel.shared.matrix_layout import PackedMatrixModule


class _PackedExperts(PackedMatrixModule, nn.Module):
    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.gate_and_up_projs = nn.Parameter(weight)

    def packed_matrix_counts(self) -> dict[str, int]:
        return {"gate_and_up_projs": 2}


def _eager_dion() -> bool:
    """Run dion's compiled kernels as plain Python in this worker; False when dion is not installed."""
    try:
        import dion
    except ImportError:
        return False
    for name, module in list(sys.modules.items()):
        if name == dion.__name__ or name.startswith("dion."):
            for attr, value in list(vars(module).items()):
                original = getattr(value, "_torchdynamo_orig_callable", None)
                if original is not None:
                    setattr(module, attr, original)
    return True


def _worker(rank: int, url: str) -> None:
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=url)
    try:
        mesh = DeviceMesh("cpu", [0, 1])
        with torch.no_grad():
            # A slice along a sharded packing dimension may be a replicated copy, so writing momentum
            # through the slice would discard the update. Reject the placement before training begins.
            model = _PackedExperts(distribute_tensor(torch.ones(4, 8, 10), mesh, [Shard(2)]))
            configs = [AdamHConfig()]
            if _eager_dion():
                configs.append(MuonHConfig())
            for config in configs:
                with pytest.raises(ValueError, match="packed.*last axis"):
                    config.build(model, device_mesh=mesh)
            for axis in (0, 1, 2):
                torch.manual_seed(25)
                orig = torch.randn(4, 8, 10)
                orig[0].mul_(50)
                full = nn.Parameter(orig.clone())
                parts = nn.Parameter(distribute_tensor(orig, mesh, [Shard(axis)]))
                reference = AdamH([{"params": [full], "hyperball": True}], lr=0.02)
                sharded = AdamH([{"params": [parts], "hyperball": True}], lr=0.02)
                for _ in range(3):
                    grad = torch.randn_like(orig)
                    full.grad = grad
                    parts.grad = distribute_tensor(grad, mesh, [Shard(axis)])
                    sharded.step()
                    reference.step()
                    torch.testing.assert_close(parts.full_tensor(), full)
                radius = sharded.state[parts]["initial_radius"].full_tensor()
                torch.testing.assert_close(radius, orig.norm(dim=(-2, -1), keepdim=True))
            # Packed gate and up halves ``[experts, in, 2 * out]`` with the expert axis sharded, against the
            # same halves held as two unpacked local parameters.
            for kind in ("adamh", "muonh"):
                torch.manual_seed(26)
                orig = torch.randn(4, 8, 10)
                orig[..., 5:].mul_(7)
                parts = nn.Parameter(distribute_tensor(orig, mesh, [Shard(0)]))
                halves = [nn.Parameter(orig[..., :5].clone()), nn.Parameter(orig[..., 5:].clone())]
                if kind == "adamh":
                    reference = AdamH([{"params": halves, "hyperball": True}], lr=0.02)
                    sharded = AdamH([{"params": [parts], "hyperball": True, "packed_matrices": 2}], lr=0.02)
                else:
                    if not _eager_dion():
                        continue
                    reference = MuonH(halves, lr=0.02, adjust_lr=None, nesterov=True)
                    packed = [{"params": [parts], "packed_matrices": 2}]
                    sharded = MuonH(packed, distributed_mesh=mesh, lr=0.02, adjust_lr=None, nesterov=True)
                for _ in range(3):
                    grad = torch.randn_like(orig)
                    grad[..., 5:].mul_(0.1)
                    halves[0].grad, halves[1].grad = grad[..., :5].clone(), grad[..., 5:].clone()
                    parts.grad = distribute_tensor(grad, mesh, [Shard(0)])
                    sharded.step()
                    reference.step()
                    torch.testing.assert_close(parts.full_tensor(), torch.cat([h.detach() for h in halves], dim=-1))
                radius = sharded.state[parts]["initial_radius"].full_tensor()
                expected = torch.stack([orig[..., :5].norm(dim=(-2, -1)), orig[..., 5:].norm(dim=(-2, -1))], dim=-1)
                torch.testing.assert_close(radius, expected.unsqueeze(-2))
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
def test_adamh_same_radius_and_weights_with_sharded_experts(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
