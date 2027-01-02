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


"""DeepEP replica metadata, masking and gradient packing with an independent CPU transport."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from nemo_automodel.components.moe.eplb_deepep import (
    Placement,
    compact_indices,
    hot_visits,
)


def test_hot_visit_is_not_diluted_by_another_visit_of_the_same_layer():
    counts = np.array(
        [
            [52000, 18000, 35000, 35000],
            [35000] * 4,
            [35000] * 4,
            [0] * 4,
            [12000, 0, 0, 0],
        ],
        dtype=np.int32,
    )
    assert hot_visits(counts, 16384) == [True, False, False, False, False]
    assert not hot_visits(counts[:3].sum(axis=0, keepdims=True), 16384)[0]


def test_moderate_skew_needs_enough_work_in_the_same_domain():
    # Both first rows have mean 20k. Only the second reaches the 1.2x cutoff.
    counts = np.array(
        [[23999, 16001, 20000, 20000], [24000, 16000, 20000, 20000], [40000, 0, 0, 0]],
        dtype=np.int32,
    )
    assert hot_visits(counts, 16384) == [False, True, False]


def test_compact_multiple_senders_and_empty_domain():
    ids = [[5, 2, 3], [2, -1, 0], [4, 5, -1]]
    assert compact_indices(ids, 4, 0) == (
        [[5, 1, 2], [1, -1, 0], [4, 5, -1]],
        [0, 2, 3],
        4,
    )
    assert compact_indices(ids, 4, 1)[1] == [0, 1]
    assert compact_indices([[-1], [-1]], 4, 0) == ([[-1], [-1]], [], 0)


def test_domain_rank_offset_and_owner_accounting_with_unused_slots():
    mapping = torch.tensor([[-1, -1], [2, 1]], dtype=torch.int32)
    pool = SimpleNamespace(rank=1, group_rank=5, ready=Mock(), host=mapping)
    placement = Placement(pool, mapping)
    logical = [0, 0, 0, 0, 0, 90, 0, 0]
    placement.resolve(4, torch.tensor([20, 20, 20, 0, 30, 0, 0, 0]), logical)
    assert logical == [0, 0, 0, 0, 30, 60, 0, 0]
    assert placement.rows == 60 and placement.assigned == 2 and placement.replicas == 1
    assert placement.reduction.tolist() == [[-1, -1], [1, 0]]
    assert placement.touched == ()


class _LocalKernel:
    """Mirror the two DeepEP communication contracts for one synthetic pair of copies."""

    def __init__(self):
        self.prefetches = 0
        self.reductions = 0

    def lb_prefetch_weights(self, copies, weights, mapping):
        self.prefetches += 1
        assert mapping.tolist() == [[1, 1]]
        for dst, src in zip(copies, weights, strict=True):
            dst.copy_(src[1].expand_as(dst))
        self.prefetch_event = Mock()
        return self.prefetch_event

    def lb_reduce_grads(self, copies, rows, remap):
        self.reductions += 1
        assert remap.tolist() == [[0, 0]]
        assert torch.count_nonzero(copies[1]) == 0
        rows[0].add_(copies.sum(0))
        return Mock()


def _grouped_reference(left: torch.Tensor, right: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Model both grouped GEMM layouts. Poison unused physical rows."""
    ranges = list(zip([0, *offs.tolist()[:-1]], offs.tolist(), strict=True))
    if right.ndim == 3:
        out = left.new_full((left.shape[0], right.shape[-1]), float("nan"))
        for (start, end), weight in zip(ranges, right, strict=True):
            out[start:end] = left[start:end] @ weight
        return out
    return torch.stack([left[:, start:end] @ right[start:end] for start, end in ranges])


def test_gradient_return_and_replay_reuse(monkeypatch):
    kernel = _LocalKernel()
    up = torch.arange(16, dtype=torch.bfloat16).reshape(2, 2, 4).requires_grad_()
    down = torch.arange(8, dtype=torch.bfloat16).reshape(2, 2, 2).requires_grad_()
    pool = SimpleNamespace(
        buffer=kernel,
        weights=(torch.empty_like(up), torch.empty_like(down)),
        grads=(torch.full((2, 8), float("nan")), torch.full((2, 4), float("nan"))),
    )
    state = Placement(
        pool,
        torch.tensor([[1, 1]], dtype=torch.int32),
        reduction=torch.tensor([[0, 0]], dtype=torch.int32),
        touched=(1,),
        width=1,
        assigned=2,
        replicas=1,
    )
    state.rows = 3

    monkeypatch.setattr(torch, "_grouped_mm", _grouped_reference)
    x = torch.tensor(
        [[1, 1], [2, 1], [1, 2], [3, 1], [1, 3]],
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    scores = torch.ones(5, 1, requires_grad=True)
    counts = torch.tensor([1, 2, 2, 0])
    for visit in range(2):
        pending = state.prefetch(up, down)
        assert (pending is None) == bool(visit)
        assert kernel.prefetches == 1
        y = state.compute(
            x,
            scores,
            up,
            down,
            counts,
            lambda z, p: (z[:, :2] * p).bfloat16(),
            False,
            pending,
        )
        if pending is not None:
            kernel.prefetch_event.wait.assert_called_once_with()
    y.sum().backward()
    assert kernel.prefetches == 1 and kernel.reductions == 2
    ref_x, ref_s, ref_up, ref_down = [v.detach().clone().requires_grad_() for v in (x, scores, up, down)]
    out = []
    for row, idx in enumerate([0, 1, 1, 1, 1]):
        hidden = (ref_x[row] @ ref_up[idx])[:2]
        out.append((hidden * ref_s[row]).bfloat16() @ ref_down[idx])
    expected = torch.stack(out)
    expected.sum().backward()
    torch.testing.assert_close(y, expected)
    for actual, ref in zip((x, scores, up, down), (ref_x, ref_s, ref_up, ref_down), strict=True):
        torch.testing.assert_close(actual.grad, ref.grad)


def test_raw_route_capacity_keeps_all_tokens_and_masked_ids():
    from nemo_automodel.components.moe.eplb_deepep import plan_routes

    for n in (262144, 262145, 524288):
        routes = (torch.arange(n) % 8).view(-1, 1)
        routes[::9] = -1
        buffer = Mock()

        # One copy of logical expert 2 lives in rank 1 slot 4.
        def planner(
            sample: torch.Tensor, num_experts: int, slots: int, *, token_alignment: int = 128
        ) -> tuple[torch.Tensor, torch.Tensor]:
            assert token_alignment == 1
            assert sample.numel() == 262144
            assert num_experts == 8 and slots == 1
            table = torch.tensor([0, 1, 9, 3, 5, 6, 7, 8, -1])
            return table[sample], torch.tensor([[-1], [2]], dtype=torch.int32)

        buffer.lb_get_redundancy_mapping.side_effect = planner
        physical, _ = plan_routes(buffer, routes, 4, 2, 1)
        assert buffer.lb_get_redundancy_mapping.call_count == 1
        inverse = torch.tensor([0, 1, 2, 3, -1, 4, 5, 6, 7, 2, -1])
        torch.testing.assert_close(inverse[physical], routes)
        assert physical[routes < 0].eq(-1).all()


def test_cross_domain_skew_only_matters_when_a_domain_can_rebalance():
    loads = np.array([[80, 80, 10, 10], [120, 40, 10, 10], [0, 0, 40, 40]], dtype=np.int32)
    assert hot_visits(loads, 1, domain=2) == [False, True, False]
    assert hot_visits(loads, 1, domain=1) == [False, False, False]


@pytest.mark.parametrize("create_graph", [False, True])
def test_single_branch_vjp_still_returns_replica_gradients(monkeypatch: pytest.MonkeyPatch, create_graph: bool) -> None:
    from nemo_automodel.components.moe.eplb_deepep import _Projection

    monkeypatch.setattr(torch, "_grouped_mm", _grouped_reference)
    w = torch.eye(2).unsqueeze(0).requires_grad_()
    state = Mock(rows=1, replicas=1, copies=(w.detach(),), touched=(0,), weight_offsets=torch.tensor([1, 2]))
    state.start_reduction.side_effect = lambda grad, delta, projection: (grad + delta, Mock())
    x = torch.tensor([[1.0, 3.0], [4.0, 5.0]], requires_grad=True)
    offsets = torch.tensor([1])
    for branch in [0, 1]:
        y = _Projection.apply(x, w, offsets, offsets, state, 0, None, False, None)
        dx, dw = torch.autograd.grad(y[branch].sum(), (x, w), create_graph=create_graph)
        torch.testing.assert_close(dx[branch], torch.ones_like(x[branch]))
        torch.testing.assert_close(dx[1 - branch], torch.zeros_like(x[branch]))
        torch.testing.assert_close(dw[0], x[branch].detach()[:, None].expand(2, 2))
    assert state.start_reduction.call_count == 2
    y = _Projection.apply(x, w.detach(), offsets, offsets, state, 0, None, False, None)
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    assert state.start_reduction.call_count == 2


def test_checkpoint_replay_skips_prefetch_for_empty_domain():
    mapping = torch.full((2, 2), -1, dtype=torch.int32)
    pool = SimpleNamespace(rank=1, group_rank=1, ready=Mock(), host=mapping, buffer=Mock(), weights=())
    placement = Placement(pool, mapping)
    up = torch.zeros(4, 2, 4, dtype=torch.bfloat16)
    down = torch.zeros(4, 2, 2, dtype=torch.bfloat16)
    pending = placement.prefetch(up, down)
    loads = [0, 80]
    placement.resolve(4, torch.tensor([20, 20, 20, 20, 0, 0]), loads)
    pending.wait()
    assert placement.width == 0 and loads == [0, 80]
    assert placement.prefetch(up, down) is None
    pool.buffer.lb_prefetch_weights.assert_called_once()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("rows", "grad_part", "train_weights", "recompute"),
    [
        ((0, 0, 1), "replica", True, False),
        ((3, 0, 1), "owner", True, True),
        ((0, 1, 7), "replica", True, True),
        ((1, 2, 3), "both", False, True),
        ((5, 2, 1), "both", True, False),
    ],
)
def test_single_replica_projection(
    rows: tuple[int, int, int],
    grad_part: str,
    train_weights: bool,
    recompute: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "_grouped_mm", _grouped_reference)
    _check_single_replica(rows, grad_part, train_weights, recompute, torch.device("cpu"))


def _check_single_replica(
    rows: tuple[int, int, int],
    grad_part: str,
    train_weights: bool,
    recompute: bool,
    device: torch.device,
) -> None:
    """Compare both projections and their VJP to ordinary per-expert dense operations."""
    from functools import partial

    from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

    from nemo_automodel.components.moe.parallelizer import router_save_checkpoint_policy

    h = 16
    dtype = torch.bfloat16
    owner_rows = sum(rows[:2])
    n = sum(rows)
    generator = torch.Generator(device=device).manual_seed(819 + n)

    def values(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.randint(-2, 3, shape, generator=generator, device=device).to(dtype).div_(4)

    x = values((n, h), dtype).requires_grad_()
    probs = values((n, 1), torch.float32).requires_grad_()
    up = values((2, h, 2 * h), dtype).requires_grad_(train_weights)
    down = values((2, h, h), dtype).requires_grad_(train_weights)
    inputs = (x, probs, up, down)
    rx, rp, ru, rd = [t.detach().clone().requires_grad_(t.requires_grad) for t in inputs]
    eu, ed = [t[1].detach().clone().requires_grad_(train_weights) for t in (ru, rd)]
    grad = values((h, n), dtype).T
    if grad_part == "owner":
        grad[owner_rows:] = 0
    elif grad_part == "replica":
        grad[:owner_rows] = 0

    kernel = _LocalKernel()
    pool = SimpleNamespace(
        buffer=kernel,
        weights=(torch.empty_like(up), torch.empty_like(down)),
        grads=(
            up.new_zeros((2, h * h * 2), dtype=torch.float32),
            down.new_zeros((2, h * h), dtype=torch.float32),
        ),
    )
    place = Placement(
        pool,
        torch.tensor([[1, 1]], dtype=torch.int32, device=device),
        reduction=torch.tensor([[0, 0]], dtype=torch.int32, device=device),
        touched=(1,),
        width=1,
        assigned=2,
        replicas=1,
        rows=owner_rows,
    )
    counts = torch.tensor([*rows, 0], dtype=torch.int32)

    def activate(z: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        a, b = z.chunk(2, dim=-1)
        return ((a.float() + 2 * b.float()) * p).to(dtype)

    observed_rows = []

    def measured_activation(z: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        observed_rows.append(z.shape[0])
        return activate(z, p)

    def compute(x: torch.Tensor, p: torch.Tensor, u: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        return place.compute(
            x,
            p,
            u,
            d,
            counts,
            measured_activation,
            False,
            place.prefetch(u, d),
        )

    if recompute:
        context_fn = partial(create_selective_checkpoint_contexts, router_save_checkpoint_policy(h, 128))
        result = checkpoint(compute, *inputs, use_reentrant=False, context_fn=context_fn)
    else:
        result = compute(*inputs)
    assert observed_rows == [n]
    pieces = []
    offset = 0
    for length, u, d in zip(rows, (ru[0], ru[1], eu), (rd[0], rd[1], ed), strict=True):
        seg = slice(offset, offset + length)
        pieces.append(activate(rx[seg] @ u, rp[seg]) @ d)
        offset += length
    ref = torch.cat(pieces)
    torch.testing.assert_close(result, ref, rtol=0, atol=0)
    result.backward(grad)
    ref.backward(grad)
    torch.testing.assert_close(x.grad, rx.grad, rtol=0, atol=0)
    torch.testing.assert_close(probs.grad, rp.grad, rtol=0, atol=0)
    assert kernel.prefetches == 1
    assert kernel.reductions == (2 if train_weights else 0)
    if train_weights:
        for actual, original, replica in ((up, ru, eu), (down, rd, ed)):
            expected = original.grad.clone()
            expected[1] = (expected[1].float() + replica.grad.float()).to(dtype)
            torch.testing.assert_close(actual.grad, expected, rtol=0, atol=0)
    else:
        assert up.grad is None and down.grad is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("tokens", [24868, 24869, 40000])
def test_block_histogram_capacity_keeps_complete_topk_rows(tokens: int) -> None:
    from nemo_automodel.components.moe.eplb_deepep import plan_routes

    # At 1536 experts the histogram holds 170 whole 1024-route blocks.
    # 24,868 complete top-7 rows fit. The next complete row needs block 171.
    routes = torch.arange(tokens * 7).reshape(tokens, 7) % 1536
    routes[::19] = -1
    buffer = Mock()
    logical_experts = torch.arange(1536)
    owner = logical_experts + logical_experts // 192
    replica_id = 193 + 192

    def planner(
        sample: torch.Tensor, experts: int, slots: int, *, token_alignment: int = 128
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert token_alignment == 1
        assert (experts, slots) == (1536, 1)
        assert ((sample.numel() + 1023) // 1024) * experts <= 262144
        assert sample.shape == (24868, 7)
        table = torch.cat((owner, torch.tensor([-1])))
        table[0] = replica_id
        mapping = torch.full((8, 1), -1, dtype=torch.int32)
        mapping[1] = 0
        return table[sample], mapping

    buffer.lb_get_redundancy_mapping.side_effect = planner
    physical, _ = plan_routes(buffer, routes, 192, 8, 1)
    buffer.lb_get_redundancy_mapping.assert_called_once()
    torch.testing.assert_close(physical.eq(-1), routes.eq(-1))
    assert physical.eq(replica_id).any()
    decoded = torch.where(physical == replica_id, 0, physical - physical.clamp_min(0) // 193)
    torch.testing.assert_close(decoded, routes)


def _short_visits_worker(rank, rendezvous):
    from unittest.mock import patch

    import torch.distributed as dist

    from nemo_automodel.components.moe import eplb_deepep as lb

    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank)
    group = dist.group.WORLD
    pool = SimpleNamespace(domain=2, weights=(torch.empty(0),))
    try:
        with (
            patch.object(lb, "ReplicaPool", return_value=pool),
            patch.object(
                torch.cuda, "get_device_properties", return_value=SimpleNamespace(shared_memory_per_block_optin=232448)
            ),
        ):
            fixed, ragged = [
                lb.VisitBalancer(
                    group,
                    1,
                    1,
                    (1, 1),
                    (1, 1),
                    compact_idle=True,
                    alignment=1,
                    equal_token_counts=equal,
                    planner="deepep",
                    use_history=True,
                )
                for equal in (True, False)
            ]

        def visit(layer, tokens, received):
            ids = torch.zeros(tokens, 8, dtype=torch.long)
            mask = torch.ones(tokens, dtype=torch.bool)
            routed, placement = layer.route(ids, mask)
            assert routed is ids and placement is None
            layer.observe(received, torch.tensor([received]), placement, ids.numel())

        with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
            # Distinct visit ordinals of a shared loop layer, plus another layer
            # whose unequal sender lengths must never skip a collective locally.
            visit(fixed, 1024, [16384, 0][rank])
            visit(fixed, 2049, [32784, 0][rank])
            visit(fixed, 2048, [32768, 0][rank])
            visit(ragged, [1, 4999][rank], [35000, 5000][rank])
            lb.VisitBalancer.advance([fixed, ragged])
            assert fixed.enabled == [False, True, False] and ragged.enabled == [True]
            assert reduce.call_count == 1 and reduce.call_args.args[0].shape == (2, 2)

            # Last step's hot visit is short this time. The stub pool has no
            # planner, so accidentally planning on stale flags fails here.
            visit(fixed, 1024, [16384, 0][rank])
            visit(fixed, 2048, [32768, 0][rank])
            lb.VisitBalancer.advance([fixed, ragged])
            assert reduce.call_count == 1
            assert fixed.enabled == [False, False] and ragged.enabled == []

            visit(fixed, 2049, [32784, 0][rank])
            lb.VisitBalancer.advance([fixed, ragged])
            assert reduce.call_count == 2 and fixed.enabled == [True]

            # Ordinals with no history must not consume another layer's limit.
            fixed.min_excess = 20000
            ragged.min_excess = 30000
            fixed.history = (
                [None, [60000, 0], [40000, 0], [30000, 0]] if rank == 0 else [None, [0, 20000], [0, 1], [0, 10000]]
            )
            ragged.history = [[60000, 0], [80000, 0]] if rank == 0 else [[0, 20000], [0, 20000]]
            lb.VisitBalancer.advance([fixed, ragged])
            assert fixed.enabled == [False, True, False, False]
            assert ragged.enabled == [False, True]
            assert reduce.call_count == 3 and reduce.call_args.args[0].shape == (5, 2)

            # Equal and ragged layers share a single reduction, even with different cutoffs.
            fixed.min_routes_per_rank = 0
            ragged.min_routes_per_rank = 8_192
            fixed.min_excess = ragged.min_excess = 0
            fixed.history = [None, [16, 0], [0, 0]] if rank == 0 else [None, [0, 0], [0, 0]]
            ragged.history = [[16_384, 0], None, [16_384, 0]] if rank == 0 else [[0, 0], None, [0, 1]]
            lb.VisitBalancer.advance([fixed, ragged])
            assert fixed.enabled == [False, True, False]
            assert ragged.enabled == [False, False, True]
            assert reduce.call_count == 4 and reduce.call_args.args[0].shape == (4, 2)
            assert not fixed._short_visit(8)
            assert not ragged._short_visit(1)

    finally:
        lb._pools.clear()
        dist.destroy_process_group()


def test_short_visits_preserve_ordinals_without_reducing_idle_steps(tmp_path):
    torch.multiprocessing.spawn(_short_visits_worker, args=((tmp_path / "rdzv").as_uri(),), nprocs=2)


@pytest.mark.cpu_only
def test_planner_rejects_histogram_larger_than_device_shared_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    from nemo_automodel.components.moe.eplb_deepep import VisitBalancer

    group = Mock()
    group.size.return_value = 8
    gpu = SimpleNamespace(shared_memory_per_block_optin=232448)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda: gpu)
    with pytest.raises(ValueError, match="262144 bytes of shared memory"):
        VisitBalancer(group, 256, 4, (2, 4), (2, 2), compact_idle=True, alignment=4, planner="deepep")


@pytest.mark.cpu_only
def test_ultraep_planner_shared_scratch_private_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A second solve may overwrite scratch but must not mutate a saved forward or router input."""
    from nemo_automodel.components.moe import eplb_deepep as lb

    group = Mock()
    group.size.return_value = 2
    group.rank.return_value = 0
    buffer = Mock()
    pool = SimpleNamespace(
        domain=2,
        weights=(torch.empty(0),),
        planners={},
        buffer=buffer,
        index_dtype=torch.int32,
        host=torch.empty(2, 1, dtype=torch.int32),
        ready=Mock(),
    )
    monkeypatch.setattr(lb, "_pools", {(group, 1, (2, 4), (2, 2)): pool})
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda: SimpleNamespace(shared_memory_per_block_optin=65536)
    )
    manager = Mock(rank=0, nvl_domain_size=2)
    scratch = SimpleNamespace(physical_to_logical_map=torch.empty(6, dtype=torch.int32))
    manager.empty_placement.return_value = scratch
    calls = []

    def solve(ids, *, out):
        assert out is scratch
        assert ids.dtype == torch.int64 and ids.is_contiguous()
        assert ids.tolist() == [[0, 3], [-1, -1]]
        grid = [0, 1, -1, 2, 3, 0] if not calls else [0, 1, 3, 2, 3, -1]
        out.physical_to_logical_map.copy_(torch.tensor(grid))
        calls.append(True)
        return out

    def reroute(plan, ids):
        assert plan is scratch
        ids[0] = torch.tensor([5, 4] if len(calls) == 1 else [0, 2])

    manager.solve_placement_sparse.side_effect = solve
    manager.reroute_sparse.side_effect = reroute
    factory = Mock(return_value=manager)
    factory.solve_placement_sparse = solve
    factory.reroute_sparse = reroute
    factory.empty_placement = manager.empty_placement
    optional = Mock(return_value=(True, factory))
    monkeypatch.setattr(lb, "safe_import_from", optional)

    def layer(planner):
        return lb.VisitBalancer(
            group, 2, 1, (2, 4), (2, 2), planner=planner, compact_idle=True, alignment=4, use_history=True
        )

    monkeypatch.setattr(lb.ReplicaPool, "require_planner", Mock())
    layer("deepep")
    optional.assert_not_called()
    first, second = layer("ultraep"), layer("ultraep")
    optional.assert_called_once_with("ultra_ep", "Manager")
    factory.assert_called_once_with(
        group, 2, 1, 0, 0, is_train=False, explicitly_destroy=True, weight_data_dtype=torch.uint8
    )
    manager.empty_placement.assert_called_once()
    ids = torch.tensor([[0, 3], [2, 1]])
    mask = torch.tensor([True, False])
    assert first.route(ids, mask)[1] is None
    assert not calls
    first.enabled = second.enabled = [True]
    x, left = first.route(ids, mask)
    y, right = second.route(ids, mask)
    assert left is not None and right is not None
    assert x.tolist() == [[6, 5], [-1, -1]] and y.tolist() == [[0, 2], [-1, -1]]
    assert ids.tolist() == [[0, 3], [2, 1]]
    assert left.mapping.tolist() == [[-1], [0]] and right.mapping.tolist() == [[3], [-1]]
    assert left.mapping.is_contiguous() and right.mapping.is_contiguous()
    assert left.mapping.data_ptr() != right.mapping.data_ptr()
    buffer.lb_get_redundancy_mapping.assert_not_called()
    lb.finalize_eplb()
    lb.finalize_eplb()
    manager.destroy.assert_called_once()
    buffer.destroy.assert_called_once()


@pytest.mark.cpu_only
def test_ultraep_dependency_and_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    from nemo_automodel.components.moe import eplb_deepep as lb

    group = Mock()
    group.size.return_value = 8
    monkeypatch.setattr(lb, "safe_import_from", lambda *args: (False, None))
    with pytest.raises(ImportError, match="sparse quota"):
        lb._UltraEPPlanner(group, 2, 1)
    with pytest.raises(ValueError, match="512 experts"):
        lb._UltraEPPlanner(group, 65, 1)


@pytest.mark.cpu_only
def test_eplb_config_is_opt_in() -> None:
    from nemo_automodel.components.models.common import BackendConfig

    assert BackendConfig().eplb_replicas == 0
    assert BackendConfig().eplb_planner == "ultraep"
    assert BackendConfig(eplb_planner="deepep").eplb_replicas == 0
    with pytest.raises(ValueError, match="eplb_planner"):
        BackendConfig(eplb_planner="unknown")
    assert BackendConfig(experts="torch_mm", dispatcher="hybridep", eplb_replicas=2).eplb_replicas == 2
    with pytest.raises(ValueError, match="eplb_replicas"):
        BackendConfig(experts="torch_mm", dispatcher="hybridep", eplb_replicas=-1)
    with pytest.raises(ValueError, match="eplb_replicas"):
        BackendConfig(experts="torch_mm", dispatcher="torch", eplb_replicas=1)


@pytest.mark.cpu_only
def test_two_inflight_placements_reuse_one_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """The second visit overwrites staging before the first visit needs its replica weights for backward."""

    class AlternatingKernel(_LocalKernel):
        def lb_prefetch_weights(
            self, copies: tuple[torch.Tensor, ...], weights: tuple[torch.Tensor, ...], mapping: torch.Tensor
        ) -> Mock:
            """Fill [slots, in, out] staging from [experts, in, out] weights using [ranks, slots] expert IDs."""
            self.prefetches += 1
            source = mapping[0, 0].item()
            assert mapping.tolist() == [[source, source]]
            for dst, src in zip(copies, weights, strict=True):
                dst.copy_(src[source].expand_as(dst))
            return Mock()

    monkeypatch.setattr(torch, "_grouped_mm", _grouped_reference)
    kernel = AlternatingKernel()
    dtype = torch.bfloat16
    pool = SimpleNamespace(
        buffer=kernel,
        weights=tuple(torch.empty((2, 2, 2), dtype=dtype) for _ in range(2)),
        grads=tuple(torch.full((2, 4), float("nan")) for _ in range(2)),
    )
    counts = torch.tensor([1, 1, 2, 0], dtype=torch.int32)
    visits = []
    for owner in (0, 1):
        mapping = torch.full((1, 2), owner, dtype=torch.int32)
        state = Placement(
            pool,
            mapping,
            reduction=torch.zeros_like(mapping),
            touched=(owner,),
            width=1,
            rows=2,
            assigned=2,
            replicas=1,
        )
        x = torch.tensor([[1, 2], [-1, 1], [2, 0], [1, -1]], dtype=dtype).requires_grad_()
        probs = torch.tensor([[1.0], [0.5], [0.25], [0.5]], requires_grad=True)
        up = (torch.tensor([[[1, 0], [0, 2]], [[0, -1], [1, 0]]], dtype=dtype) + owner).requires_grad_()
        down = (torch.tensor([[[1, 1], [0, 1]], [[1, 0], [-1, 2]]], dtype=dtype) - owner).requires_grad_()
        inputs = (x, probs, up, down)
        actual = state.compute(
            x, probs, up, down, counts, lambda z, p: (z * p).to(dtype), False, state.prefetch(up, down)
        )
        ref_inputs = tuple(value.detach().clone().requires_grad_() for value in inputs)
        ref_x, ref_probs, ref_up, ref_down = ref_inputs
        # Materialize the four logical expert evaluations without placement, staging, or grouped GEMMs.
        expected = torch.stack(
            [
                ((ref_x[row] @ ref_up[expert]) * ref_probs[row]).to(dtype) @ ref_down[expert]
                for row, expert in enumerate((0, 1, owner, owner))
            ]
        )
        dy = torch.tensor([[1, -1], [2, 1], [1, 2], [-1, 1]], dtype=dtype) * (1 - 2 * owner)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        visits.append((actual, expected, dy, inputs, ref_inputs))

    assert kernel.prefetches == 2 and kernel.reductions == 0
    for actual, expected, dy, inputs, ref_inputs in reversed(visits):
        actual.backward(dy)
        expected.backward(dy)
        for value, reference in zip(inputs, ref_inputs, strict=True):
            torch.testing.assert_close(value.grad, reference.grad, rtol=0, atol=0)
    assert kernel.reductions == 4


@pytest.mark.cpu_only
@pytest.mark.parametrize("rows", [(0, 0, 3, 0, 7), (1, 2, 1, 0, 5), (0, 3, 2, 1, 3)])
@pytest.mark.parametrize("recompute", [False, True])
def test_multiple_replica_projection(rows: tuple[int, ...], recompute: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "_grouped_mm", _grouped_reference)
    _check_multiple_replicas(rows, recompute, torch.device("cpu"))


def _check_multiple_replicas(rows: tuple[int, ...], recompute: bool, device: torch.device) -> None:
    """Verify both projections, empty slots and each returned weight gradient separately."""
    from torch.utils.checkpoint import checkpoint

    width = 16
    dtype = torch.bfloat16
    rng = torch.Generator(device=device).manual_seed(1927)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randint(-2, 3, shape, device=device, generator=rng).to(dtype).div_(4).requires_grad_()

    n = sum(rows)
    x = sample(n, width)
    p = sample(n, 1).detach().float().requires_grad_()
    up = sample(2, width, 2 * width)
    down = sample(2, width, width)
    params = (x, p, up, down)
    xx, pp, uu, dd = [t.detach().clone().requires_grad_() for t in params]
    ids = (1, 1, 0)
    ru = [uu[i].detach().clone().requires_grad_() for i in ids]
    rd = [dd[i].detach().clone().requires_grad_() for i in ids]
    grid = torch.tensor([ids], device=device, dtype=torch.int32)
    pool = SimpleNamespace(
        buffer=Mock(),
        weights=tuple(w.new_empty((len(ids), *w.shape[1:])) for w in (up, down)),
        grads=tuple(w.new_full((len(ids), w[0].numel()), float("nan"), dtype=torch.float32) for w in (up, down)),
    )

    def prefetch(copies, weights, mapping):
        assert torch.equal(mapping, grid)
        for dst, src in zip(copies, weights, strict=True):
            dst.copy_(torch.stack([src[i] for i in ids]))
        return Mock()

    returned = []

    def reduce(copies, owners, mapping):
        assert torch.equal(mapping, grid)
        returned.append(copies.detach().clone())
        for i, expert in enumerate(ids):
            owners[expert].add_(copies[i])
        return Mock()

    pool.buffer.lb_prefetch_weights.side_effect = prefetch
    pool.buffer.lb_reduce_grads.side_effect = reduce
    state = Placement(pool, grid, reduction=grid, touched=(0, 1), width=2, assigned=3, replicas=3, rows=sum(rows[:2]))
    counts = torch.tensor(rows, dtype=torch.int32)
    calls = []

    def activation(z, prob):
        calls.append(z.size(0))
        return ((z[:, :width].float() + z[:, width:].float()) * prob).to(dtype)

    def run(x, p, u, d):
        return state.compute(x, p, u, d, counts, activation, False, state.prefetch(u, d))

    actual = checkpoint(run, *params, use_reentrant=False) if recompute else run(*params)
    assert calls == [n]
    pieces = []
    for a, b, w, v in zip(xx.split(rows), pp.split(rows), [*uu, *ru], [*dd, *rd], strict=True):
        g, h = (a @ w).chunk(2, dim=-1)
        pieces.append(((g.float() + h.float()) * b).to(dtype) @ v)
    ref = torch.cat(pieces)
    grad = sample(width, n).detach().t()
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    if recompute:
        actual.backward(grad)
    else:
        first = torch.autograd.grad(actual, params, grad, create_graph=True)
        for parameter, value in zip(params, first, strict=True):
            parameter.grad = value.detach()
    ref.backward(grad)
    assert pool.buffer.lb_prefetch_weights.call_count == 1
    assert len(returned) == 2
    assert not any(t.requires_grad for t in pool.grads)
    assert all(v == n for v in calls)
    for a, b in ((x, xx), (p, pp)):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    for a, b, r, buf in ((up, uu, ru, returned[1]), (down, dd, rd, returned[0])):
        want = b.grad.float().clone()
        for slot, owner in enumerate(ids):
            torch.testing.assert_close(buf[slot], r[slot].grad.float().flatten(), rtol=0, atol=0)
            want[owner].add_(r[slot].grad.float())
        torch.testing.assert_close(a.grad, want.to(dtype), rtol=0, atol=0)


def test_eplb_peak_excess_bounds_and_local_domain() -> None:
    # First domain in the split example passes only the ratio. The second passes
    # only the excess. Neither can justify planning on its own.
    loads = np.array(
        [
            [70000, 30000, 30000, 30000],
            [69999, 30001, 30000, 30000],
            [70000, 30001, 30000, 30000],
            [90000, 30000, 30000, 30000],
            [22000, 18000, 245000, 155000],
        ],
        dtype=np.int32,
    )
    limits = np.array([20000, 20000, 20000, 30000, 40000], dtype=np.int64)
    assert hot_visits(loads, 16384, 2, limits) == [True, False, False, True, True]
    assert hot_visits(loads, 16384, 2, np.zeros_like(limits)) == hot_visits(loads, 16384, 2)
    split = np.array([[36000, 4000, 350000, 250000]], dtype=np.int32)
    assert hot_visits(split, 16384, 2) == [True]
    assert hot_visits(split, 16384, 2, np.array([40000], dtype=np.int64)) == [False]


def test_eplb_min_routes_per_rank() -> None:
    """Disabling the traffic floor leaves explicit replication and skew gates intact."""
    from nemo_automodel.components.models.common import BackendConfig

    assert BackendConfig().eplb_min_routes_per_rank == 16_384
    assert BackendConfig(eplb_min_routes_per_rank=0).eplb_replicas == 0
    for invalid in (-1, True, False, 8.5, "8192", None, 2**31):
        with pytest.raises(ValueError, match="eplb_min_routes_per_rank"):
            BackendConfig(eplb_trigger="history", eplb_min_routes_per_rank=invalid)
    counts = np.array([[16, 0], [8, 8], [0, 0], [15, 1], [16, 1]], dtype=np.int32)
    assert hot_visits(counts, 0) == [True, False, False, True, True]
    assert hot_visits(counts, 8) == [False, False, False, False, True]
    assert hot_visits(counts, 2**31 - 1) == [False] * 5


def test_eplb_minimum_excess_is_opt_in() -> None:
    from nemo_automodel.components.models.common import BackendConfig

    assert BackendConfig().eplb_min_excess == 0
    for invalid in (-1, True, 2.5, 2**31):
        with pytest.raises(ValueError, match="eplb_min_excess"):
            BackendConfig(eplb_trigger="history", eplb_min_excess=invalid)
    with pytest.raises(ValueError, match="eplb_replicas"):
        BackendConfig(eplb_trigger="history", eplb_min_excess=1)
    backend = BackendConfig(
        experts="torch_mm", dispatcher="hybridep", eplb_replicas=2, eplb_trigger="history", eplb_min_excess=49152
    )
    assert backend.eplb_min_excess == 49152


@pytest.mark.cpu_only
@pytest.mark.parametrize("rows", ([0, 0, 0], [1, 0, 3], [0, 5, 0], [8, 0, 1]))
def test_host_offsets_share_reduction_storage_and_are_visit_local(rows: list[int]) -> None:
    grid = torch.tensor([[2, 3, 2], [-1, -1, -1]], dtype=torch.int32)
    pool = SimpleNamespace(rank=0, group_rank=0, ready=Mock(), host=grid)
    current = Placement(pool, grid)
    counts = torch.tensor([0, 4, *rows, 0, 0], dtype=torch.int32)
    current.resolve(2, counts, [4 + sum(rows), 0])
    other = Placement(pool, grid)
    counts[0] = 2
    other.resolve(2, counts, [6 + sum(rows), 0])
    assert current.reduction.tolist() == [[2, 3, 2], [-1, -1, -1]]
    assert current.offsets is not None and other.offsets is not None
    owner, tail = current.offsets
    assert owner.tolist() == [0, 4] and other.offsets[0].tolist() == [2, 6]
    assert owner.untyped_storage().data_ptr() == current.reduction.untyped_storage().data_ptr()
    if any(rows):
        used = max(i + 1 for i, n in enumerate(rows) if n)
        assert tail.tolist() == [sum(rows[: i + 1]) for i in range(used)]
        assert tail.untyped_storage().data_ptr() == owner.untyped_storage().data_ptr()
    else:
        assert tail is None


@pytest.mark.cpu_only
def test_joint_weight_offsets_preserve_global_and_relative_ends() -> None:
    grid = torch.tensor([[2, 3, 2], [-1, -1, -1]], dtype=torch.int32)
    state = Placement(SimpleNamespace(rank=0, group_rank=0, ready=Mock(), host=grid), grid)
    counts = torch.tensor([2, 0, 1, 0, 3, 0, 0], dtype=torch.int64)
    state.resolve(2, counts, [6, 0])

    ends = state.weight_offsets
    owner, replica = state.offsets
    assert ends.shape == (5,) and ends.dtype == torch.int32
    assert ends.tolist() == [2, 2, 3, 3, 6]
    assert owner.tolist() == [2, 2] and owner.data_ptr() == ends.data_ptr()
    assert replica.tolist() == [1, 1, 4]
    assert ends.untyped_storage().data_ptr() == state.reduction.untyped_storage().data_ptr()
    assert state.reduction.tolist() == [[2, 3, 2], [-1, -1, -1]]


@pytest.mark.cpu_only
@pytest.mark.parametrize("joint", [False, True])
def test_joint_weight_gemm_returns_original_and_replica_partials(joint: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from nemo_automodel.components.moe.eplb_deepep import _Projection

    owner = torch.tensor([2, 2], dtype=torch.int32)
    replica = torch.tensor([1, 1, 4], dtype=torch.int32)
    counts = [2, 0, 1, 0, 3]
    x = (torch.arange(48).reshape(6, 8) % 5 - 2).to(torch.bfloat16)
    dy = (torch.arange(48).reshape(8, 6).t() % 7 - 3).to(torch.bfloat16)
    weights = torch.ones(2, 8, 8, dtype=x.dtype, requires_grad=True)
    copies = torch.ones(3, 8, 8, dtype=x.dtype)
    state = Placement(SimpleNamespace(), torch.empty(0), rows=2, replicas=3, copies=(copies,))
    if joint:
        state.weight_offsets = torch.tensor([2, 2, 3, 3, 6], dtype=torch.int32)
    gemms = []
    returned = Mock(return_value=(None, Mock()))

    def grouped(left, right, offs):
        if right.ndim == 2:
            gemms.append(offs.tolist())
        return _grouped_reference(left, right, offs)

    monkeypatch.setattr(torch, "_grouped_mm", grouped)
    monkeypatch.setattr(state, "start_reduction", returned)
    y = _Projection.apply(x, weights, owner, replica, state, 0, None, False, None)
    y.backward(dy)
    returned.assert_called_once()
    base, delta, projection = returned.call_args.args
    assert projection == 0
    # Independent per-expert FP32 products include empty owner and replica groups.
    expected = torch.stack([a.float().T @ b.float() for a, b in zip(x.split(counts), dy.split(counts), strict=True)])
    torch.testing.assert_close(base, expected[:2].to(x.dtype), rtol=0, atol=0)
    torch.testing.assert_close(delta, expected[2:].to(x.dtype), rtol=0, atol=0)
    torch.testing.assert_close(weights.grad, base, rtol=0, atol=0)
    assert gemms == ([[2, 2, 3, 3, 6]] if joint else [[2, 2], [1, 1, 4]])


@pytest.mark.parametrize(("full_hidden", "expected_hidden"), [(8192, 256), (31, 24), (8, 8)])
def test_warmup_grad_reductions_compact_widths_and_storage(full_hidden, expected_hidden):
    from nemo_automodel.components.moe.eplb_deepep import ReplicaPool

    pool = object.__new__(ReplicaPool)
    pool.grads = (torch.full((2, full_hidden), 7.0),)
    pool.domain = 4
    pool._warmed_grad_width = 0
    widths = []
    waits = []

    def reduce(source, scratch, mapping):
        width = scratch.size(0)
        assert source.shape == (2, expected_hidden) and source.is_contiguous()
        assert source.data_ptr() == pool.grads[0].data_ptr()
        assert scratch.shape == (width, expected_hidden)
        assert source.dtype == scratch.dtype == torch.float32
        assert scratch.count_nonzero() == 0
        assert mapping.shape == (4, 2) and mapping.dtype == torch.int32 and mapping.eq(-1).all()
        assert mapping.is_contiguous() and source.device == scratch.device == mapping.device
        widths.append(width)
        return SimpleNamespace(wait=lambda: waits.append(width))

    pool.buffer = SimpleNamespace(lb_reduce_grads=reduce)
    pool.warmup_grad_reductions(3)
    assert widths == waits == [1, 2, 4]
    pool.warmup_grad_reductions(3)
    pool.warmup_grad_reductions(64)
    pool.warmup_grad_reductions(5)
    assert widths == waits == [1, 2, 4, 8]
    assert pool.grads[0].eq(7).all()


def test_grad_prewarm_only_on_opted_in_deepep_pool(monkeypatch):
    from nemo_automodel.components.models.common.utils import BackendConfig
    from nemo_automodel.components.moe import eplb_deepep as lb

    assert BackendConfig().eplb_prewarm_grad_reductions is False
    group = Mock()
    group.size.return_value = 4
    group.rank.return_value = 0
    pool = Mock(domain=4)
    make_pool = Mock(return_value=pool)
    monkeypatch.setattr(lb, "_pools", {})
    monkeypatch.setattr(lb, "_ultra_pools", {})
    monkeypatch.setattr(lb, "ReplicaPool", make_pool)
    monkeypatch.setattr(lb, "_UltraPool", Mock(return_value=pool))
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda: SimpleNamespace(shared_memory_per_block_optin=100000)
    )
    args = (group, 4, 2, (8, 16), (8, 8))
    options = dict(compact_idle=True, alignment=1)
    lb.VisitBalancer(*args, **options, planner="deepep")
    pool.warmup_grad_reductions.assert_not_called()
    lb.VisitBalancer(*args, **options, planner="deepep", prewarm_grad_reductions=True, compact_weights=True)
    make_pool.assert_called_once()
    pool.warmup_compact_prefetch.assert_called_once_with(4)
    pool.warmup_grad_reductions.assert_called_once_with(4)
    lb.VisitBalancer(*args, **options, transport="ultraep", planner="ultraep", prewarm_grad_reductions=True)
    pool.warmup_grad_reductions.assert_called_once_with(4)


@pytest.mark.parametrize(
    ("planner", "transport", "domain", "message"),
    [
        ("ultraep", "deepep", 2, "single NVLink domain"),
        ("deepep", "ultraep", 4, "unmodified placement"),
    ],
)
def test_grad_prewarm_rejects_invalid_planner_before_collective(monkeypatch, planner, transport, domain, message):
    from nemo_automodel.components.moe import eplb_deepep as lb

    group = Mock()
    group.size.return_value = 4
    pool = Mock(domain=domain)
    monkeypatch.setattr(lb, "_pools", {})
    monkeypatch.setattr(lb, "_ultra_pools", {})
    monkeypatch.setattr(lb, "ReplicaPool", Mock(return_value=pool))
    monkeypatch.setattr(lb, "_UltraPool", Mock(return_value=pool))
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda: SimpleNamespace(shared_memory_per_block_optin=100000)
    )

    with pytest.raises(ValueError, match=message):
        lb.VisitBalancer(
            group,
            4,
            2,
            (8, 16),
            (8, 8),
            compact_idle=True,
            alignment=1,
            planner=planner,
            transport=transport,
            prewarm_grad_reductions=True,
        )
    pool.warmup_grad_reductions.assert_not_called()


def test_grad_prewarm_after_valid_hybrid_planner_reuses_pool(monkeypatch):
    from nemo_automodel.components.moe import eplb_deepep as lb

    group = Mock()
    group.size.return_value = 4
    group.rank.return_value = 0
    pool = object.__new__(lb.ReplicaPool)
    pool.domain = 4
    pool.planners = {}
    pool._warmed_grad_width = 0
    pool.grads = (torch.zeros(2, 8),)
    pool.buffer = Mock()
    monkeypatch.setattr(lb, "_pools", {})
    make_pool = Mock(return_value=pool)
    make_planner = Mock()
    monkeypatch.setattr(lb, "ReplicaPool", make_pool)
    monkeypatch.setattr(lb, "_UltraEPPlanner", make_planner)
    for _ in range(2):
        lb.VisitBalancer(
            group,
            4,
            2,
            (8, 16),
            (8, 8),
            compact_idle=True,
            alignment=1,
            planner="ultraep",
            transport="deepep",
            prewarm_grad_reductions=True,
        )
    make_pool.assert_called_once()
    make_planner.assert_called_once_with(group, 4, 2)
    assert [call.args[1].size(0) for call in pool.buffer.lb_reduce_grads.call_args_list] == [1, 2, 4]
    assert pool.buffer.lb_reduce_grads.return_value.wait.call_count == 3


@pytest.mark.parametrize("where", ["dispatch", "observe", "offsets", "owner", "after_wait"])
def test_prefetch_orders_failed_expert_visit(where, monkeypatch):
    from nemo_automodel.components.moe import experts

    pool = SimpleNamespace(buffer=Mock(), weights=())
    state = Placement(pool, torch.empty(0), rows=1, width=1)
    x = torch.ones(1, 2, dtype=torch.bfloat16)
    up = torch.ones(1, 2, 2, dtype=x.dtype)
    ids = torch.zeros(1, 1, dtype=torch.long)
    scores = torch.ones(1, 1)
    counts = torch.ones(1, dtype=torch.int32)
    monkeypatch.setattr(experts, "_route_with_eplb", lambda balancer, indices, mask: (indices, state))
    dispatch = Mock(return_value=(x, counts, scores))
    observe = Mock()
    if where == "dispatch":
        dispatch.side_effect = RuntimeError(where)
    if where == "observe":
        observe.side_effect = RuntimeError(where)
    if where == "offsets":
        dispatch.return_value = x, Mock(__getitem__=Mock(side_effect=RuntimeError(where))), scores
    owner = Mock(return_value=x)
    if where == "owner":
        owner.side_effect = RuntimeError(where)
    monkeypatch.setattr(torch, "_grouped_mm", owner)
    activate = Mock(side_effect=RuntimeError(where))
    module = SimpleNamespace(
        token_dispatcher=SimpleNamespace(token_unpermutation=lambda z: z),
        n_routed_experts=1,
        ep_size=1,
        training=True,
        gate_and_up_projs=up,
        down_projs=up,
        balancer=SimpleNamespace(observe=observe),
        owner_dispatcher=None,
        _local_projections=lambda dtype: (up, up),
        _dispatch_tokens=dispatch,
        config=SimpleNamespace(apply_router_weight_after_down=False),
        dispatcher_recompute_cache=None,
        expert_activation=activate,
    )
    with pytest.raises(RuntimeError, match=where):
        experts.GroupedExpertsDeepEP.forward(module, x, None, scores, ids)
    pool.buffer.lb_prefetch_weights.assert_called_once()
    pool.buffer.lb_prefetch_weights.return_value.wait.assert_called_once_with()


def test_reduction_orders_dx_failure(monkeypatch):
    from nemo_automodel.components.moe import eplb_deepep as eplb

    pool = SimpleNamespace(buffer=Mock(), grads=(torch.empty(1, 4),))
    state = Placement(pool, torch.empty(0), rows=1, width=1, reduction=torch.empty(0, dtype=torch.int32))
    x = torch.ones(1, 2, dtype=torch.bfloat16, requires_grad=True)
    w = torch.ones(1, 2, 2, dtype=x.dtype, requires_grad=True)
    owner = torch.ones(1, dtype=torch.int32)
    monkeypatch.setattr(torch, "_grouped_mm", _grouped_reference)
    y = eplb._Projection.apply(x, w, owner, None, state, 0, None, False, None)
    monkeypatch.setattr(eplb, "_projection_rows", Mock(side_effect=RuntimeError("injected dx")))
    with pytest.raises(RuntimeError, match="injected dx"):
        y.sum().backward()
    pool.buffer.lb_reduce_grads.assert_called_once()
    pool.buffer.lb_reduce_grads.return_value.wait.assert_called_once_with()


def test_error_wait_restores_launch_stream(monkeypatch):
    from contextlib import contextmanager

    from nemo_automodel.components.moe.eplb_deepep import EPLBEventGuard

    streams = [17]
    waits = []

    @contextmanager
    def use(stream):
        streams.append(stream)
        try:
            yield
        finally:
            streams.pop()

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: streams[-1])
    monkeypatch.setattr(torch.cuda, "stream", use)
    ticket = EPLBEventGuard(SimpleNamespace(is_cuda=True, device="cuda:0"))
    ticket.event = SimpleNamespace(wait=lambda: waits.append(streams[-1]))
    with use(23):
        ticket.wait_on_error()
        ticket.wait_on_error()
        assert streams[-1] == 23
    assert waits == [17]


@pytest.mark.parametrize("missing", ["BufferAllocator", "get_num_allocation_alignment", "topk_idx_t"])
def test_incomplete_deepep_fails_before_allocation_or_barrier(missing: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject partial builds before allocating symmetric memory or entering a collective."""
    import sys
    from types import ModuleType

    from nemo_automodel.components.moe import eplb_deepep as lb

    class Buffer:
        lb_get_redundancy_mapping = Mock()
        lb_prefetch_weights = Mock()
        lb_reduce_grads = Mock()

    package = ModuleType("deep_ep")
    allocate = Mock()
    barrier = Mock()
    symbols = {
        "EPBuffer": Buffer,
        "BufferAllocator": allocate,
        "get_num_allocation_alignment": Mock(return_value=128),
        "topk_idx_t": torch.int32,
    }
    del symbols[missing]
    vars(package).update(symbols)
    monkeypatch.setitem(sys.modules, "deep_ep", package)
    monkeypatch.setattr(lb.dist, "barrier", barrier)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with pytest.raises(ImportError, match=missing):
        lb.ReplicaPool(Mock(), 1, (64, 128), (64, 64))
    allocate.assert_not_called()
    barrier.assert_not_called()
