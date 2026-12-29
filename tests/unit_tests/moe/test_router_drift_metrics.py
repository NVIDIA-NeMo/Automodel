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

"""Router drift metrics over masked tokens and nonuniform local shards."""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nemo_automodel.components.moe.config import MoEConfig, MoEMetricsConfig
from nemo_automodel.components.moe.layers import Gate
from nemo_automodel.components.moe.router_drift_metrics import RouterUpdate, RoutingReference


def _gate(k=2):
    gate = Gate(
        MoEConfig(
            n_routed_experts=4,
            n_shared_experts=0,
            n_activated_experts=k,
            n_expert_groups=0,
            n_limited_groups=0,
            train_gate=True,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            dim=4,
            inter_dim=8,
            moe_inter_dim=8,
            norm_topk_prob=True,
            dtype=torch.float32,
        )
    )
    with torch.no_grad():
        gate.weight.copy_(torch.eye(4))
    return gate


def test_opt_in():
    cfg = MoEMetricsConfig()
    assert not cfg.router_update_ratio and not cfg.router_topk_overlap
    with pytest.raises(ValueError, match="interval"):
        MoEMetricsConfig(router_topk_overlap=True, router_topk_overlap_interval=0)


def test_update_across_layers():
    first, second = _gate(), _gate()
    second.requires_grad_(False)
    snapshot = RouterUpdate([first, second], None)
    assert snapshot.ratio() == 0.0
    with torch.no_grad():
        first.weight.mul_(1.5)
    assert snapshot.ratio() == pytest.approx(0.5 / 2**0.5)


@pytest.mark.parametrize("k,expected", [(1, 0.0), (2, 0.5), (3, 2 / 3), (4, 1.0)])
def test_overlap(k, expected):
    gate = _gate(k)
    gate._track_load_balance = True
    ref = RoutingReference()
    ids = torch.tensor([[5, 6]])
    mask = torch.tensor([True, False])
    hidden = torch.tensor([[4.0, 3.0, 2.0, 1.0], [1.0, 2.0, 3.0, 4.0]])

    def probe():
        gate(hidden, token_mask=mask, cp_mesh=None)

    assert ref.measure([gate], ids, probe, None) is None
    restored = RoutingReference()
    restored.load_state_dict(ref.state_dict())
    assert restored.measure([gate], ids, probe, None) == 1.0
    hidden[0] = torch.tensor([1.0, 4.0, 3.0, 2.0])
    assert restored.measure([gate], ids, probe, None) == pytest.approx(expected)
    assert gate._track_load_balance
    assert gate._last_expert_load is None
    with pytest.raises(ValueError, match="changed"):
        restored.measure([gate], ids + 1, probe, None)


def test_failed_probe_removes_hooks():
    gate = _gate()
    gate._track_load_balance = True

    def fail():
        raise RuntimeError("forward failed")

    with pytest.raises(RuntimeError, match="forward failed"):
        RoutingReference().measure([gate], torch.tensor([1]), fail, None)
    assert gate._track_load_balance
    assert not gate._forward_hooks


def _worker(rank, path):
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    try:
        gate = _gate()
        group = dist.group.WORLD
        ref = RoutingReference()
        hidden = torch.tensor([[4.0, 3.0, 2.0, 1.0], [4.0, 3.0, 2.0, 1.0]])
        mask = torch.tensor([True, rank == 1])
        ids = torch.tensor([0, 1])

        def probe():
            gate(hidden, mask, None)

        ref.measure([gate], ids, probe, group)
        update = RouterUpdate([gate], group)
        if rank == 0:
            with torch.no_grad():
                gate.weight.mul_(-1)
        assert update.ratio() == pytest.approx(2**0.5)
        assert ref.measure([gate], ids, probe, group) == pytest.approx(2 / 3)

        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Shard

        mesh = init_device_mesh("cpu", (2,))
        shard = DTensor.from_local(torch.ones(2, 4), device_mesh=mesh, placements=[Shard(0)])
        gate.weight = torch.nn.Parameter(shard)
        update = RouterUpdate([gate], group)
        with torch.no_grad():
            gate.weight.to_local().mul_(rank + 1)
        assert update.ratio() == pytest.approx(1 / 2**0.5)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_reduce_counts_before_ratios(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / "init"),), nprocs=2)
