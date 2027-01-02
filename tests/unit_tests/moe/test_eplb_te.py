# Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU oracle for per-expert TE parameter binding and compact DeepEP weight/gradient exchange."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from nemo_automodel.components.moe import eplb_te
from nemo_automodel.components.moe.eplb_deepep import Placement, compact_indices
from nemo_automodel.components.moe.eplb_te import prefetch_selected, project

pytestmark = pytest.mark.cpu_only


class FakeGroupedLinear(nn.Module):
    """Mirror TE local weight lookup and AutoModel global parameter registration."""

    def __init__(self, *, first_expert, num_gemms, in_features, out_features, bias, params_dtype, device):
        super().__init__()
        assert not bias
        self.first_expert = first_expert
        self.num_gemms = num_gemms
        self.in_features = in_features
        self.out_features = out_features
        for i in range(num_gemms):
            value = torch.full((out_features, in_features), i + 1, dtype=params_dtype, device=device)
            self.register_parameter(f"weight{first_expert + i}", nn.Parameter(value))

    def __getattr__(self, name):
        if name.startswith("weight") and name[6:].isdigit() and int(name[6:]) < self.first_expert:
            name = f"weight{self.first_expert + int(name[6:])}"
        return super().__getattr__(name)

    def forward(self, x, sizes):
        return torch.cat([rows @ getattr(self, f"weight{i}").T for i, rows in enumerate(x.split(sizes))])


class Exchange:
    """Rank 0 exchange with explicit contributions from two simulated peer ranks."""

    def __init__(self, layers, active):
        self.layers = layers
        self.active = active
        self.sent = []
        self.received_grad = []

    def lb_prefetch_weights(self, recv, packed, mapping):
        self.sent.append(tuple(v.clone() for v in packed))
        for j, (bank, src) in enumerate(zip(recv, packed, strict=True)):
            if self.active:
                assert torch.equal(src, torch.stack([getattr(self.layers[j], f"weight{i}") for i in (1, 4)]))
                # Stand in for the two incoming remote expert weights.
                bank[0].fill_(7)
                bank[1].fill_(9)
        return SimpleNamespace(wait=lambda: None)

    def lb_reduce_grads(self, send, owner, mapping):
        self.received_grad.append(send.clone())
        if self.active:
            # Two peers return +2 and +3 to the same compact owner and +7 to the other.
            for peer, slot, contribution in ((1, 0, 2), (2, 0, 3), (2, 1, 7)):
                owner[int(mapping[peer, slot])].add_(contribution)
        return SimpleNamespace(wait=lambda: None)


@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("active", [False, True], ids=["uninvolved-rank-in-active-domain", "sparse-duplicate-owners"])
def test_selected_exchange_preserves_parameters_and_returns_grads(active, frozen, monkeypatch):
    def fake_gemm(a, b, out, quantizers, dtype, *, layout, single_output, m_splits, accumulate, grad=False):
        assert not accumulate and dtype == torch.bfloat16
        assert len(a) == len(b) == len(m_splits) == len(quantizers)
        if layout == "NT":
            assert grad and not single_output
            for x, dy, block in zip(a, b, out, strict=True):
                block.copy_(dy.T @ x)
        else:
            assert single_output and layout == ("NN" if grad else "TN")
            out[0].copy_(torch.cat([v @ (w if grad else w.T) for w, v in zip(a, b, strict=True)]))

    monkeypatch.setattr(eplb_te, "_has_grouped_gemm", True)
    monkeypatch.setattr(eplb_te, "_gemm", fake_gemm)
    shapes = [(3, 4), (4, 2)]
    layers = [
        FakeGroupedLinear(
            first_expert=10,
            num_gemms=5,
            in_features=i,
            out_features=o,
            bias=False,
            params_dtype=torch.bfloat16,
            device="cpu",
        )
        for i, o in shapes
    ]
    originals = [tuple(layer.parameters()) for layer in layers]
    if frozen:
        # Simulate a rank whose selected owner leaves are frozen, even though
        # the remote experts it borrowed still need their weight gradients.
        for params in originals:
            for i in (1, 4) if active else (0,):
                params[i].requires_grad_(False)
    exchange = Exchange(layers, active)
    # Rank 0 sends owner 1 to two peers and owner 4 to one. Rank 0 receives
    # two live remote helper weights plus an assigned slot without tokens.
    grid = [[5, 8, 10], [1, -1, -1], [1, 4, -1]] if active else [[-1], [10], [-1]]
    remap, touched, width = compact_indices(grid, local=5, rank=0)
    mapping = torch.tensor(remap, dtype=torch.int32)
    pool = SimpleNamespace(
        buffer=exchange,
        weights=tuple(torch.empty(3, o, i, dtype=torch.bfloat16) for i, o in shapes),
        grads=tuple(torch.full((3, o * i), float("nan"), dtype=torch.float32) for i, o in shapes),
    )
    owner_counts = [0, 1, 0, 2, 1]
    tail = [1, 2] if active else []
    p = Placement(
        pool=pool,
        mapping=torch.tensor(grid, dtype=torch.int32),
        reduction=mapping,
        touched=tuple(touched),
        width=width,
        assigned=3 if active else 0,
        copies=None,
        replicas=len(tail),
        rows=sum(owner_counts),
    )
    pending = prefetch_selected(p, *layers)
    for j, (layer, (i, o)) in enumerate(zip(layers, shapes, strict=True)):
        sizes = owner_counts + tail
        x = torch.arange(sum(sizes) * i, dtype=torch.bfloat16).view(-1, i).requires_grad_()
        inp = x.detach().clone().requires_grad_()
        refs = [w.detach().clone().requires_grad_() for w in originals[j]]
        if active:
            refs.extend(torch.full((o, i), v, dtype=x.dtype, requires_grad=True) for v in (7, 9))
        ref = torch.cat([part @ w.T for part, w in zip(inp.split(sizes), refs, strict=True)])
        y = project(layer, j, x, sizes, p, pending if not j else None)
        # A later layer can reuse both staging slots before this layer runs
        # backward. A checkpoint replay must still read this visit's weights.
        if not j:
            for bank in pool.weights:
                bank.fill_(-10)
        assert prefetch_selected(p, *layers) is None
        replay = project(layer, j, x, sizes, p)
        torch.testing.assert_close(replay, ref)
        dy = torch.ones_like(y)
        expected = torch.autograd.grad(ref, [inp, *refs], dy)
        y.backward(dy)
        torch.testing.assert_close(y, ref)
        torch.testing.assert_close(x.grad, expected[0])
        assert len(exchange.received_grad) == j + 1
        for idx, (param, dw) in enumerate(zip(layer.parameters(), expected[1:6], strict=True)):
            assert param is originals[j][idx]
            increment = {1: 5, 4: 7}.get(idx, 0) if active else 0
            if param.requires_grad:
                torch.testing.assert_close(param.grad, dw + increment)
            else:
                assert param.grad is None
        if active:
            sent = exchange.received_grad[j].view(3, o, i)
            torch.testing.assert_close(sent[:2], torch.stack(expected[6:]).float())
            assert torch.count_nonzero(sent[2]) == 0
    assert len(exchange.sent) == 1 and len(exchange.received_grad) == 2


def test_eplb_te_uses_existing_expert_switch():
    from nemo_automodel.components.models.common import BackendConfig

    for planner in ("ultraep", "deepep"):
        config = BackendConfig(experts="te", dispatcher="hybridep", eplb_replicas=4, eplb_planner=planner)
        assert config.experts == "te"
        assert config.eplb_transport == "deepep"
        assert config.eplb_replicas == 4
    assert BackendConfig(experts="te", dispatcher="hybridep").eplb_replicas == 0


@pytest.mark.parametrize(
    "kwargs",
    [{"te_fp8": {}}, {"te_nvfp4": {}}, {"te_grouped_tensor": True}, {"eplb_transport": "ultraep"}],
)
def test_eplb_te_rejects_unsupported_modes(kwargs):
    from nemo_automodel.components.models.common import BackendConfig

    with pytest.raises(ValueError, match="TE EPLB"):
        BackendConfig(experts="te", dispatcher="hybridep", eplb_replicas=4, **kwargs)


def test_eplb_te_prefetch_warmup_reuses_pool_and_never_requests_a_weight():
    from nemo_automodel.components.moe.eplb_deepep import ReplicaPool

    pool = ReplicaPool.__new__(ReplicaPool)
    pool.domain = 4
    pool.weights = tuple(torch.full((3, h, 8), 7, dtype=torch.bfloat16) for h in (5, 7))
    pool._warmed_prefetch_width = 0
    waits = []

    def prefetch(targets, sources, mapping):
        assert len(sources) == len(targets) == 2
        assert mapping.shape == (4, 3) and mapping.eq(-1).all() and mapping.dtype == torch.int32
        width = sources[0].shape[0]
        for dst, src, bank in zip(targets, sources, pool.weights, strict=True):
            assert bank.data_ptr() == dst.data_ptr()
            assert src.shape == (width, 16) and dst.shape == (3, 16)
            assert src.dtype == dst.dtype == torch.bfloat16
            assert src.is_contiguous() and dst.is_contiguous()
        return SimpleNamespace(wait=lambda: waits.append(width))

    pool.buffer = SimpleNamespace(lb_prefetch_weights=prefetch)
    pool.warmup_compact_prefetch(3)
    pool.warmup_compact_prefetch(3)
    assert waits == [1, 2, 4]
    pool.warmup_compact_prefetch(56)
    pool.warmup_compact_prefetch(8)
    assert waits == [1, 2, 4, 8, 16]
    assert all(t.eq(7).all() for t in pool.weights)
