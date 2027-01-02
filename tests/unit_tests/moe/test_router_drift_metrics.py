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
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.moe.config import MoEConfig, MoEMetricsConfig
from nemo_automodel.components.moe.layers import Gate
from nemo_automodel.components.moe.router_drift_metrics import RouterUpdate, RoutingReference


def _gate_config(k: int) -> MoEConfig:
    return MoEConfig(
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


def _gate(k: int = 2) -> Gate:
    gate = Gate(_gate_config(k))
    with torch.no_grad():
        gate.weight.copy_(torch.eye(4))
    return gate


@pytest.mark.parametrize("update_scale", [False, True], ids=["second_matrix", "scale"])
@torch.no_grad()
def test_ernie_gate_update(update_scale: bool) -> None:
    from nemo_automodel.components.models.ernie5_5.moe import Ernie5_5Gate

    config = _gate_config(2)
    config.n_expert_groups = config.n_limited_groups = 1
    config.score_func = "sigmoid"
    config.router_weights_fp32 = True
    config.gate_dtype = torch.float32
    config.force_e_score_correction_bias = True
    gate = Ernie5_5Gate(config)
    gate.weight.fill_(1)
    gate.weight_1.fill_(2)
    gate.routed_scaling_factor_param.fill_(3)
    snapshot = RouterUpdate([gate], None)
    gate.e_score_correction_bias.add_(1)
    assert snapshot.ratio(device=torch.device("cpu")) == 0
    target = gate.routed_scaling_factor_param if update_scale else gate.weight_1
    target.flatten()[0].add_(1)
    # Two 4x4 matrices and one length-4 scale vector contribute to the norm.
    assert snapshot.ratio(device=torch.device("cpu")) == pytest.approx(1 / (16 + 16 * 4 + 4 * 9) ** 0.5)


def test_opt_in():
    cfg = MoEMetricsConfig()
    assert not cfg.router_update_ratio and not cfg.router_topk_overlap
    with pytest.raises(ValueError, match="interval"):
        MoEMetricsConfig(router_topk_overlap=True, router_topk_overlap_interval=0)


def test_update_across_layers():
    first, second = _gate(), _gate()
    second.requires_grad_(False)
    snapshot = RouterUpdate([first, second], None)
    assert snapshot.ratio(device=torch.device("cpu")) == 0.0
    with torch.no_grad():
        first.weight.mul_(1.5)
    assert snapshot.ratio(device=torch.device("cpu")) == pytest.approx(0.5 / 2**0.5)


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

    assert ref.measure([gate], ids, probe, None, device=hidden.device) is None
    restored = RoutingReference()
    restored.load_state_dict(ref.state_dict())
    assert restored.measure([gate], ids, probe, None, device=hidden.device) == 1.0
    hidden[0] = torch.tensor([1.0, 4.0, 3.0, 2.0])
    assert restored.measure([gate], ids, probe, None, device=hidden.device) == pytest.approx(expected)
    assert gate._track_load_balance
    assert gate._last_expert_load is None
    with pytest.raises(ValueError, match="changed"):
        restored.measure([gate], ids + 1, probe, None, device=hidden.device)


def test_overlap_without_token_mask() -> None:
    class OptionalMaskGate(Gate):
        def forward(
            self,
            x: torch.Tensor,
            token_mask: torch.Tensor | None = None,
            cp_mesh: DeviceMesh | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            if token_mask is None:
                token_mask = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
            return super().forward(x, token_mask, cp_mesh)

    gate = OptionalMaskGate(_gate_config(2))
    with torch.no_grad():
        gate.weight.copy_(torch.eye(4))
    ref = RoutingReference()
    ids = torch.tensor([[1, 2]])
    x = torch.tensor([[4.0, 3.0, 2.0, 1.0], [4.0, 3.0, 2.0, 1.0]])

    def positional() -> None:
        gate(x)

    def keyword() -> None:
        gate(x=x)

    assert ref.measure([gate], ids, positional, None, device=x.device) is None
    x[1] = x[1].flip(0)
    assert ref.measure([gate], ids, keyword, None, device=x.device) == 0.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CPU offload requires a CUDA compute device")
def test_offloaded_gate_metrics() -> None:
    """Keep snapshots and references on CPU while both reductions use CUDA."""
    from unittest.mock import patch

    from nemo_automodel.components.moe import router_drift_metrics

    gate = _gate()
    hidden = torch.tensor([[4.0, 3.0, 2.0, 1.0]], device="cuda")
    mask = torch.ones(1, dtype=torch.bool, device=hidden.device)
    ids = torch.tensor([[5]])
    ref = RoutingReference()

    def probe() -> None:
        gate.to(hidden.device)
        try:
            gate(hidden, mask, None)
        finally:
            gate.cpu()

    with patch.object(router_drift_metrics, "_sum", wraps=router_drift_metrics._sum) as reduce:
        assert ref.measure([gate], ids, probe, None, device=hidden.device) is None
        snapshot = RouterUpdate([gate], None)
        assert all(t.device.type == "cpu" for t in snapshot.before)
        with torch.no_grad():
            gate.weight.neg_()
        assert snapshot.ratio(device=hidden.device) == pytest.approx(2.0)
        assert ref.measure([gate], ids, probe, None, device=hidden.device) == 0.0
        assert all(t.device.type == "cpu" for t in ref.routes)
        totals = [call.args[0] for call in reduce.call_args_list]
        assert all(t.device == hidden.device for t in totals)
        assert [(t.numel(), t.dtype) for t in totals] == [(3, torch.int64), (2, torch.float32), (3, torch.int64)]


def test_failed_probe_removes_hooks():
    gate = _gate()
    gate._track_load_balance = True

    def fail():
        raise RuntimeError("forward failed")

    with pytest.raises(RuntimeError, match="forward failed"):
        RoutingReference().measure([gate], torch.tensor([1]), fail, None, device=torch.device("cpu"))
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

        ref.measure([gate], ids, probe, group, device=hidden.device)
        update = RouterUpdate([gate], group)
        if rank == 0:
            with torch.no_grad():
                gate.weight.mul_(-1)
        assert update.ratio(device=torch.device("cpu")) == pytest.approx(2**0.5)
        assert ref.measure([gate], ids, probe, group, device=hidden.device) == pytest.approx(2 / 3)

        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Shard

        mesh = init_device_mesh("cpu", (2,))
        shard = DTensor.from_local(torch.ones(2, 4), device_mesh=mesh, placements=[Shard(0)])
        gate.weight = torch.nn.Parameter(shard)
        update = RouterUpdate([gate], group)
        with torch.no_grad():
            gate.weight.to_local().mul_(rank + 1)
        assert update.ratio(device=torch.device("cpu")) == pytest.approx(1 / 2**0.5)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_reduce_counts_before_ratios(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / "init"),), nprocs=2)
