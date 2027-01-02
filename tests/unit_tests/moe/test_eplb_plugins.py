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
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe import eplb
from nemo_automodel.components.moe import eplb_deepep as lb
from nemo_automodel.components.moe.eplb_deepep import VisitBalancer, finalize_eplb
from nemo_automodel.components.moe.eplb_te import prefetch_selected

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


@pytest.fixture
def cpu_group(monkeypatch):
    """Keep CPU planning, placement, weight packing and gradient staging on the real path."""
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    empty = torch.empty

    def cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_empty)
    group = Mock()
    group.size.return_value, group.rank.return_value = 2, 0

    try:
        yield group
    finally:
        finalize_eplb()


def test_dynamic_routes_owned_snapshots_transport_and_teardown(plugins, cpu_group):
    _, make_transport, planners, transports = plugins
    eplb.register_eplb_transport("other", make_transport)
    group = cpu_group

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


@pytest.mark.parametrize("experts", ["te", "torch_mm"])
def test_only_transport_override_uses_default_planner(plugins, cpu_group, monkeypatch, experts):
    """A transport receives owner-bank indices, including compact TE rows, without DeepEP."""
    make_planner, _, _, transports = plugins
    config = BackendConfig(
        experts=experts,
        dispatcher="hybridep",
        eplb_replicas=1,
        eplb_transport="dummy",
        eplb_prewarm_grad_reductions=True,
    )
    assert config.eplb_planner == "ultraep"
    solver = make_planner(cpu_group, 2, 1)
    solver.grid[1, 0] = 1  # peer requests our second expert
    monkeypatch.setattr(lb, "_UltraEPPlanner", Mock(return_value=solver))
    monkeypatch.setattr(lb, "ReplicaPool", Mock(side_effect=AssertionError("unexpected DeepEP allocation")))
    layer = VisitBalancer(
        cpu_group,
        2,
        1,
        (2, 4),
        (2, 2),
        compact_idle=True,
        alignment=1,
        transport=config.eplb_transport,
        prewarm_grad_reductions=config.eplb_prewarm_grad_reductions,
    )
    ids, placement = layer.route(torch.tensor([[3], [0], [1]]), torch.tensor([True, True, False]))
    assert ids.tolist() == [[2], [0], [-1]]
    layer.observe(2, torch.tensor([1, 0, 1]), placement, 3)
    assert placement.touched == (1,) and placement.width == 1
    owners = tuple(torch.arange(2 * prod(shape), dtype=torch.bfloat16).view(2, *shape) for shape in ((2, 4), (2, 2)))
    if experts == "te":
        linears = [SimpleNamespace(weight1=bank[1]) for bank in owners]
        prefetch_selected(placement, *linears).ticket.wait()
    else:
        placement.prefetch(*owners).wait()
    (transport,) = transports
    banks, mapping = transport.prefetch_weights.call_args.args
    assert mapping.tolist() == ([[1], [0]] if experts == "te" else [[3], [1]])
    for bank, original in zip(banks, owners, strict=True):
        torch.testing.assert_close(bank, original[1:] if experts == "te" else original)
    transport.prefetch_weights.return_value.wait.assert_called_once()

    def return_gradient(staging, scratch, mapping):
        assert mapping.tolist() == [[1], [0]]
        assert torch.all(staging == 2)
        scratch[0].add_(3)
        return done

    done = Mock()
    transport.reduce_grads.side_effect = return_gradient
    for projection, bank in enumerate(owners):
        grad, ticket = placement.reduce_selected(
            [torch.ones_like(bank[1])], bank[1].shape, torch.full_like(bank[:1], 2), projection
        )
        ticket.wait()
        assert torch.all(grad == 4)
    assert done.wait.call_count == 2


def test_only_planner_override_with_transport_only_deepep(plugins, cpu_group, monkeypatch):
    """A transport-only DeepEP build works until its own solver is requested."""

    class Buffer:
        num_nvlink_ranks = 2
        lb_prefetch_weights = Mock()
        lb_reduce_grads = Mock()
        destroy = Mock()

        def __init__(self, group, **kwargs):
            assert group is cpu_group

    module = SimpleNamespace(
        EPBuffer=Buffer,
        topk_idx_t=torch.int32,
        BufferAllocator=lambda: SimpleNamespace(allocate=lambda shape, dtype: torch.empty(shape, dtype=dtype)),
        get_num_allocation_alignment=lambda: 128,
    )
    monkeypatch.setattr(lb, "safe_import", lambda name: (True, module))
    monkeypatch.setattr(lb, "safe_import_from", lambda name, attr: (True, vars(module)[attr]))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda: SimpleNamespace(shared_memory_per_block_optin=65536)
    )
    barrier = Mock()
    monkeypatch.setattr(lb.dist, "barrier", barrier)
    cfg = BackendConfig(experts="te", dispatcher="hybridep", eplb_replicas=1, eplb_planner="dummy")
    assert cfg.eplb_transport == "deepep"
    args = (cpu_group, 2, 1, (2, 4), (2, 2))
    options = dict(compact_idle=True, alignment=1)
    layer = VisitBalancer(*args, **options, planner=cfg.eplb_planner)
    ids, placement = layer.route(torch.tensor([[3], [0], [1]]), torch.tensor([True, True, False]))
    assert ids.tolist() == [[2], [0], [-1]] and placement.mapping.tolist() == [[3], [-1]]
    # Selecting a different planner on a cached transport must still validate that planner.
    with pytest.raises(ImportError, match="lb_get_redundancy_mapping"):
        VisitBalancer(*args, **options, planner="deepep")
    barrier.assert_called_once()


def test_transport_staging_on_wrong_device_is_closed(plugins, cpu_group, monkeypatch):
    """A matching pair of staging buffers on another device must fail before the first visit."""
    _, _, _, transports = plugins
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "meta")
    with pytest.raises(ValueError, match="staging"):
        VisitBalancer(
            cpu_group, 2, 1, (2, 4), (2, 2), compact_idle=True, alignment=1, planner="dummy", transport="dummy"
        )
    transports[0].close.assert_called_once()
