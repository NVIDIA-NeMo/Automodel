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


"""Tests for current-visit placement and paired UltraEP projection transfers."""

from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import Mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from nemo_automodel.components.models.common.utils import BackendConfig
from nemo_automodel.components.moe import eplb_deepep as lb
from nemo_automodel.components.moe import eplb_transfer as tr

pytestmark = pytest.mark.cpu_only


def test_explicit_trigger_and_transport():
    cfg = BackendConfig()
    assert (cfg.eplb_replicas, cfg.eplb_trigger, cfg.eplb_transport) == (0, "always", "deepep")
    backend = BackendConfig(
        experts="torch_mm",
        dispatcher="hybridep",
        eplb_replicas=2,
        eplb_trigger="always",
        eplb_planner="ultraep",
        eplb_transport="ultraep",
    )
    assert backend.eplb_trigger == "always"
    with pytest.raises(ValueError, match="eplb_trigger"):
        BackendConfig(eplb_trigger="invalid")
    with pytest.raises(ValueError, match="eplb_transport"):
        BackendConfig(eplb_transport="invalid")
    with pytest.raises(ValueError, match="UltraEP transfer"):
        BackendConfig(eplb_planner="deepep", eplb_transport="ultraep")
    for overrides in ({"eplb_min_routes_per_rank": 65536}, {"eplb_min_excess": 100}):
        with pytest.raises(ValueError, match="threshold"):
            BackendConfig(eplb_trigger="always", **overrides)


def test_plan_current_visit_without_history(monkeypatch):
    group = Mock()
    group.size.return_value = 2
    group.rank.return_value = 0
    pool = object.__new__(lb._UltraPool)
    pool.rank = pool.group_rank = 0
    pool.domain = 2
    pool.index_dtype = torch.int32
    pool.host = torch.empty((2, 3), dtype=torch.int32)
    pool.ready = Mock()
    pool.weights = (torch.empty(0), torch.empty(0))
    seen = []

    def place(logical):
        seen.append(logical.clone())
        grid = torch.tensor([[2], [-1]], dtype=torch.int32)
        logical[0, 0] = 2
        physical = torch.tensor([0, 1, 2, 2, 3, -1], dtype=torch.int32)
        return logical, grid, SimpleNamespace(physical_to_logical_map=physical)

    pool.place = place
    monkeypatch.setattr(lb, "_ultra_pools", {((group, 1, (4, 8), (4, 4)), 2): pool})
    layer = lb.VisitBalancer(
        group,
        2,
        1,
        (4, 8),
        (4, 4),
        compact_idle=True,
        alignment=1,
        equal_token_counts=True,
        planner="ultraep",
        transport="ultraep",
        use_history=False,
    )
    for expert in (1, 0):
        ids = torch.tensor([[2, expert], [0, 1]])
        physical, placement = layer.route(ids, torch.tensor([True, False]))
        assert seen[-1].tolist() == [[2, expert], [-1, -1]]
        assert ids.tolist() == [[2, expert], [0, 1]]
        assert physical.tolist() == [[2, expert], [-1, -1]]
        layer.observe(5, torch.tensor([2, 2, 1]), placement, 4)
        assert (placement.assigned, placement.replicas, placement.rows) == (1, 1, 4)
        assert placement.touched == ()
        assert placement.reduction is None
        assert placement.weight_offsets.tolist() == [2, 4, 5]
        assert placement.offsets[1].tolist() == [1]
        assert layer.history == layer.enabled == []
    assert len(seen) == 2
    with pytest.raises(RuntimeError, match="Missing placement"):
        layer.observe(0, torch.zeros(3, dtype=torch.int32), None, 0)


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_pointer_tables_refresh_for_offsets_and_reordered_experts(dtype):
    base = torch.empty(7, 8, 16, dtype=dtype)
    a, b = base[1:4], base[4:]
    assert tr._expert_addresses(a) == [row.data_ptr() for row in a]
    assert tr._expert_addresses(b) == [row.data_ptr() for row in b]
    fallback = base[0].data_ptr()
    assert tr._touched_addresses(a, (3, 0, 2), 4, fallback) == [
        a[1].data_ptr(),
        fallback,
        a[2].data_ptr(),
        a[0].data_ptr(),
    ]
    assert tr._touched_addresses(a[:0], (), 4, fallback) == [fallback] * 4
    assert tr._touched_addresses(b, (1, 2, 0), 3, 0) == [b[2].data_ptr(), b[0].data_ptr(), b[1].data_ptr()]


def test_pointer_tables_share_one_async_copy(monkeypatch):
    cpu = Mock()
    cuda = Mock()
    cpu.to.return_value = cuda
    cuda.__getitem__ = Mock(side_effect=["up", "down"])
    create = Mock(return_value=cpu)
    monkeypatch.setattr(torch, "tensor", create)
    device = torch.device("cuda", 3)
    values = [[10, 20], [30, 40]]
    assert tr._upload_addresses(values, device) == ("up", "down")
    create.assert_called_once_with(values, dtype=torch.int64, device="cpu", pin_memory=True)
    cpu.to.assert_called_once_with(device, non_blocking=True)


def _grouped(a, b, *, offs):
    boundaries = [0, *offs.tolist()]
    spans = list(zip(boundaries[:-1], boundaries[1:], strict=True))
    if b.ndim == 3:
        out = a.new_full((a.size(0), b.size(2)), float("nan"))
        for i, (lo, hi) in enumerate(spans):
            out[lo:hi] = a[lo:hi] @ b[i]
        return out
    return torch.stack([a[:, lo:hi] @ b[lo:hi] for lo, hi in spans])


@pytest.mark.parametrize("ac", (False, True))
def test_both_projection_gradients_reach_the_same_owner(monkeypatch, ac):
    torch.manual_seed(63)
    args = [torch.randn(*shape, requires_grad=True) for shape in ((12, 8), (2, 8, 16), (2, 16, 8), (12, 1))]
    x, up, down, score = args
    ids = [0] * 3 + [1] * 4 + [0] * 5
    # The last five rows reached a helper on behalf of expert zero.
    ref = torch.stack([(x[i] @ up[j]).tanh() * score[i] @ down[j] for i, j in enumerate(ids)])
    grad = torch.randn_like(ref)
    expected = torch.autograd.grad(ref, args, grad)
    plan = object()
    transfer = Mock()

    def reduce(p, gradients, deltas, touched, assigned):
        assert p is plan and touched == (0,) and assigned == 1
        return tuple(torch.stack((g[0] + d[0], g[1])) for g, d in zip(gradients, deltas, strict=True))

    order = []

    def launch(*args):
        order.append("send")
        reduced = reduce(*args)

        def finish(gradients):
            order.append("join")
            return reduced

        return SimpleNamespace(finish=finish)

    rows = lb._projection_rows

    def project(*args, **kwargs):
        if kwargs.get("transpose") and args[5] == 0:
            order.append("dx")
        return rows(*args, **kwargs)

    monkeypatch.setattr(lb, "_projection_rows", project)
    transfer.begin_reduce.side_effect = launch
    placement = lb.Placement(
        SimpleNamespace(transfer=transfer),
        torch.zeros((1, 1)),
        native_plan=plan,
        rows=7,
        replicas=1,
        assigned=1,
        touched=(0,),
        copies=(up[:1].detach().clone(), down[:1].detach().clone()),
        offsets=(torch.tensor([3, 7]), torch.tensor([5])),
        weight_offsets=torch.tensor([3, 7, 12]),
    )
    monkeypatch.setattr(torch, "_grouped_mm", _grouped)

    def run(x, w1, w2, p):
        return placement.compute(x, p, w1, w2, torch.tensor([3, 4, 5]), lambda z, q: z.tanh() * q, False, None)

    actual = checkpoint(run, *args, use_reentrant=False) if ac else run(*args)
    dx = torch.autograd.grad(actual, x, grad, retain_graph=True)[0]
    torch.testing.assert_close(dx, expected[0], atol=2e-5, rtol=2e-5)
    transfer.begin_reduce.assert_not_called()
    order.clear()
    observed = torch.autograd.grad(actual, args, grad)
    transfer.begin_reduce.assert_called_once()
    assert order == ["send", "dx", "join"]
    torch.testing.assert_close(actual, ref, atol=2e-5, rtol=2e-5)
    for got, want in zip(observed, expected, strict=True):
        torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)


class _VisitPlan(NamedTuple):
    physical_to_logical_map: torch.Tensor
    logical_to_physical_map: torch.Tensor
    logical_replica_counts: torch.Tensor
    quota: torch.Tensor | None = None

    @property
    def maps(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self[:3]


def test_native_solver_owns_each_visits_maps() -> None:
    """Retain map storage directly across hot-expert changes without pinning the quotas."""
    pool = object.__new__(lb._UltraPool)
    pool.domain, pool.local, pool.slots = 2, 2, 1
    pool.manager = Mock()
    first = _VisitPlan(torch.tensor([0, 1, 2, 2, 3, -1]), torch.arange(8), torch.tensor([1, 1, 2, 1]), torch.ones(8))
    second = _VisitPlan(
        torch.tensor([0, 1, -1, 2, 3, 0]), torch.arange(8) + 4, torch.tensor([2, 1, 1, 1]), torch.zeros(8)
    )
    pool.manager.solve_placement_sparse.side_effect = [first, second]
    # A shared out= would let the next solve overwrite the tensors.
    pool.scratch = first
    ids_a = torch.tensor([[2, 3]])
    ids_b = torch.tensor([[0, 1]])
    _, grid_a, saved_a = pool.place(ids_a)
    _, grid_b, saved_b = pool.place(ids_b)
    for call in pool.manager.solve_placement_sparse.call_args_list:
        assert call.kwargs.get("out") is None
    assert saved_a.quota is None and saved_b.quota is None
    for saved, solved, grid in ((saved_a, first, grid_a), (saved_b, second, grid_b)):
        for result, original in zip(saved.maps, solved.maps, strict=True):
            assert result is original
        assert grid.data_ptr() == solved.physical_to_logical_map[2:].data_ptr()
    assert grid_a.tolist() == [[2], [-1]] and grid_b.tolist() == [[-1], [0]]


@pytest.mark.parametrize("rows", (0, 4))
def test_native_no_deepep_remap_sender_only(rows: int) -> None:
    """A sender with no incoming replicas still returns gradients to the right owner."""
    # Active and unused slots interleaved. Expert one is on two different helpers.
    physical = torch.tensor([[0, 1, -1, -1], [2, 3, 1, -1], [4, 5, -1, 1]], dtype=torch.int32)
    pool = SimpleNamespace(rank=0, group_rank=0, host=physical, ready=Mock())
    state = lb.Placement(pool, physical[:, 2:], native_plan=Mock(), rows=rows)
    loads = [rows, 0, 0]
    state.resolve(2, torch.tensor([0, rows, 0, 0], dtype=torch.int32), loads)
    assert loads == [rows, 0, 0] and state.rows == rows
    assert state.assigned == state.replicas == 0
    assert state.width and state.touched == (1,)
    assert state.reduction is None and state.weight_offsets is None
    assert state.offsets[1] is None
    assert state.offsets[0].tolist() == [0, rows]


def test_weight_pointer_reuse_tracks_storage_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    """An in-place update still sends new weights. A moved projection invalidates the pair."""
    bridge = object.__new__(tr.Transfer)
    bridge.local = 2
    bridge.shapes = ((8, 16), (8, 8))
    up = torch.zeros((3, 8, 16), dtype=torch.bfloat16)
    down = torch.zeros((3, 8, 8), dtype=torch.bfloat16)
    bridge.weights = (up[:1], down[:1])
    bridge._pending = None
    bridge._returning = None
    bridge._stream = None
    monkeypatch.setattr(bridge, "_current_stream", lambda: None)
    bridge.manager = Mock()
    plan = SimpleNamespace(maps=(torch.ones(1),))
    first = tr.WeightPointers()
    other = tr.WeightPointers()
    upload = Mock(side_effect=lambda entries, device: tuple(torch.tensor(entries, device=device).unbind()))
    monkeypatch.setattr(tr, "_upload_addresses", upload)

    def visit(table: tr.WeightPointers, left: torch.Tensor, right: torch.Tensor, uploads: int) -> None:
        ready = bridge.prefetch(plan, left, right, table)
        args = bridge.manager.weight_sync.call_args.args
        assert args[0] is plan
        for p, matrix in zip(args[1:], (left, right), strict=True):
            assert p.tolist() == [row.data_ptr() for row in matrix]
        assert upload.call_count == uploads
        ready.wait()

    visit(first, up[:2], down[:2], 1)
    up.add_(1)
    visit(first, up[:2], down[:2], 1)
    visit(first, up[1:], down[:2], 2)
    visit(first, up[1:], down[1:], 3)
    visit(other, up[1:], down[1:], 4)
    visit(first, up[1:], down[1:], 4)
    assert (
        bridge.manager.weight_sync.call_count
        == bridge.manager.weight_sync.return_value.current_stream_wait.call_count
        == 6
    )


@pytest.mark.parametrize("missing", ["weight_sync", "grad_reduce"])
def test_transport_rejects_incomplete_training_manager_before_initialization(monkeypatch, missing):
    class Manager:
        def __init__(self, *args, **kwargs):
            pytest.fail("constructed an incompatible collective Manager")

        def weight_sync(self):
            pass

        def grad_reduce(self):
            pass

    monkeypatch.setattr(Manager, missing, None)
    monkeypatch.setattr(tr, "safe_import_from", lambda module, symbol: (True, Manager))
    with pytest.raises(ImportError, match=missing):
        tr.Transfer(None, 2, 1, (8, 8), (8, 8))
