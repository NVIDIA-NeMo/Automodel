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

"""Exercise registered planners and transports together on CPU."""

from math import prod
from unittest.mock import Mock

import pytest
import torch

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe import eplb
from nemo_automodel.components.moe.eplb_deepep import VisitBalancer, finalize_eplb

pytestmark = pytest.mark.cpu_only


class _Planner:
    """Return a borrowed grid and ID buffer whose contents change at every visit."""

    def __init__(self, group, local, slots):
        assert (group.size(), local, slots) == (2, 2, 1)
        self.grid = torch.full((2, 1), -1, dtype=torch.int32)
        self.physical = torch.empty((3, 1), dtype=torch.int64)
        self.close = Mock()
        self.inputs = []

    def route(self, logical: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.inputs.append(logical.clone())
        expert = logical[0, 0].item()
        assert expert in (2, 3)
        self.grid[0, 0] = expert
        # Rank 0 owns physical slots 0, 1. Its replica is physical slot 2.
        self.physical.copy_(logical.masked_fill(logical == expert, 2))
        return self.physical, self.grid


class _Transport:
    def __init__(self, group, slots, up, down):
        assert group.size() == 2
        self.index_dtype = torch.int64
        self.weights = tuple(torch.empty(slots, *shape, dtype=torch.bfloat16) for shape in (up, down))
        self.grads = tuple(torch.zeros(slots, prod(shape), dtype=torch.float32) for shape in (up, down))
        self.prefetch_weights = Mock(return_value=Mock())
        self.reduce_grads = Mock(return_value=Mock())
        self.close = Mock()


@pytest.fixture
def plugins(monkeypatch):
    monkeypatch.setattr(eplb, "_PLANNERS", eplb._PLANNERS.copy())
    monkeypatch.setattr(eplb, "_TRANSPORTS", eplb._TRANSPORTS.copy())
    planners, transports = [], []

    def make_planner(group, local, slots):
        planners.append(_Planner(group, local, slots))
        return planners[-1]

    def make_transport(group, slots, up, down):
        transports.append(_Transport(group, slots, up, down))
        return transports[-1]

    eplb.register_eplb_planner("dummy", make_planner)
    eplb.register_eplb_transport("dummy", make_transport)
    return make_planner, make_transport, planners, transports


def test_plugin_names_and_shared_replica_setting(plugins):
    planner, transport, _, _ = plugins
    cfg = BackendConfig(
        experts="torch_mm", dispatcher="hybridep", eplb_replicas=1, eplb_planner="dummy", eplb_transport="dummy"
    )
    assert (cfg.eplb_replicas, cfg.eplb_planner, cfg.eplb_transport) == (1, "dummy", "dummy")
    assert BackendConfig().eplb_replicas == 0
    for register, factory in ((eplb.register_eplb_planner, planner), (eplb.register_eplb_transport, transport)):
        for name in ("dummy", "deepep", "ultraep"):
            with pytest.raises(ValueError):
                register(name, factory)


def test_dynamic_routes_owned_snapshots_transport_and_teardown(plugins, monkeypatch):
    _, make_transport, planners, transports = plugins
    eplb.register_eplb_transport("other", make_transport)
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    empty = torch.empty

    def cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_empty)
    group = Mock()
    group.size.return_value, group.rank.return_value = 2, 0

    def layer(transport):
        return VisitBalancer(
            group,
            2,
            1,
            (2, 4),
            (2, 2),
            planner="dummy",
            transport=transport,
            compact_idle=True,
            alignment=1,
            use_history=False,
        )

    try:
        first, second = layer("dummy"), layer("dummy")
        assert first.pool is second.pool
        assert len(planners) == len(transports) == 1
        mask = torch.tensor([True, True, False])
        ids = torch.tensor([[2], [0], [1]])
        physical, saved = first.route(ids, mask)
        assert saved is not None
        assert planners[0].inputs[0].tolist() == [[2], [0], [-1]]
        assert ids.tolist() == [[2], [0], [1]]
        saved.resolve(2, torch.tensor([1, 0, 1]), None)
        owners = tuple(torch.zeros(2, *shape, dtype=torch.bfloat16) for shape in ((2, 4), (2, 2)))
        ticket = saved.prefetch(*owners)
        ticket.wait()
        sent, mapping = transports[0].prefetch_weights.call_args.args
        assert all(src is owner for src, owner in zip(sent, owners, strict=True))
        assert mapping.tolist() == [[2], [-1]]
        transports[0].prefetch_weights.return_value.wait.assert_called_once()
        for projection, weight in enumerate(owners):
            replica_grad = torch.full_like(weight[:1], projection + 1)
            _, done = saved.start_reduction(weight, replica_grad, projection)
            done.wait()
            staging, scratch, reduction = transports[0].reduce_grads.call_args.args
            assert staging is transports[0].grads[projection]
            assert torch.equal(staging, replica_grad.flatten(1).float())
            assert scratch.dtype == torch.float32 and reduction.dtype == torch.int32
        assert transports[0].reduce_grads.return_value.wait.call_count == 2

        other_ids, current = second.route(torch.tensor([[3], [1], [0]]), mask)
        assert current is not None
        assert planners[0].inputs[1].tolist() == [[3], [1], [-1]]
        assert other_ids.tolist() == [[2], [1], [-1]]
        assert current.mapping.tolist() == [[3], [-1]]
        assert physical.tolist() == [[2], [0], [-1]]
        assert saved.mapping.tolist() == [[2], [-1]]

        distinct = layer("other")
        assert distinct.pool is not first.pool and len(transports) == 2
    finally:
        finalize_eplb()
    finalize_eplb()
    for resource in (*planners, *transports):
        resource.close.assert_called_once()


def test_first_input_reused_as_workspace(plugins):
    """The first ID tensor can be a return value and become the plugin's scratch later."""
    from nemo_automodel.components.moe.eplb_deepep import _PluginPlanner

    group = Mock()
    group.size.return_value = 2
    wrapped = _PluginPlanner("dummy", group, 2, 1)
    first = torch.tensor([[2], [0], [-1]])
    wrapped.plugin.physical = first
    ids, grid = wrapped.route(first)
    actual, next_grid = wrapped.route(torch.tensor([[3], [1], [-1]]))
    assert actual.tolist() == [[2], [1], [-1]] and next_grid.tolist() == [[3], [-1]]
    assert grid.tolist() == [[2], [-1]]
    assert ids.tolist() == [[2], [0], [-1]]


def test_cleanup_after_one_planner_error(monkeypatch):
    """No repeat collective teardown or lost later resources after an exception."""
    from nemo_automodel.components.moe import eplb_deepep as lb

    first, second, last = Mock(), Mock(), Mock()
    second.close.side_effect = RuntimeError("close failed")
    transient, later = Mock(), Mock()
    transient.planners = {("a", 2): first, ("b", 2): second}
    later.planners = {("c", 2): last}
    native = Mock()
    monkeypatch.setattr(lb, "_pools", {"one": transient})
    monkeypatch.setattr(lb, "_plugin_pools", {"two": later})
    monkeypatch.setattr(lb, "_ultra_pools", {"native": native})
    with pytest.raises(RuntimeError, match="close failed"):
        finalize_eplb()
    finalize_eplb()
    for planner in first, second, last:
        planner.close.assert_called_once()
    for pool in transient, later:
        pool.buffer.destroy.assert_called_once()
    native.manager.destroy.assert_called_once()
    assert not lb._pools and not lb._plugin_pools and not lb._ultra_pools
