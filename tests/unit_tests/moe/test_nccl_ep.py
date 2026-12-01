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

"""CPU contract tests; the emulated transport does not validate NCCL kernels."""

import os
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils.checkpoint import checkpoint

import nemo_automodel.components.moe.nccl_ep as nccl_ep
from nemo_automodel.components.models.common.utils import BackendConfig
from nemo_automodel.components.moe.config import MoEConfig, NcclEpConfig
from nemo_automodel.components.moe.experts import GroupedExpertsDeepEP, swiglu_routed_rows
from nemo_automodel.components.moe.layers import MoE

_ORDERED_LAYOUT_ENV = "NCCL_EP_HT_EM_AG_SCAN_MODE"


def _packed(buffer, rows, values):
    """Lay routed values out in the buffer's expert-packed rows.

    Args:
        buffer: Routing state with ``positions`` of shape [routed_rows] and the padded and
            received row counts.
        rows: Number of rows of the result, ``buffer.received_rows``.
        values: Tensor of shape [routed_rows, *features].

    Returns:
        Tensor of shape [rows, *features]: alignment padding rows are zero, as NCCL-EP
        writes them, and NaN rows stand in for an unused fixed-capacity tail.
    """
    packed = values.new_full((rows, *values.shape[1:]), float("nan"))
    packed[: buffer.padded_rows] = 0
    packed[buffer.positions] = values
    return packed


class _Dispatch(torch.autograd.Function):
    """Emulated TE dispatch whose routing handle rides on ctx, outside saved tensors."""

    @staticmethod
    def forward(ctx, tokens, weights, buffer):
        """Scatter routed rows into the buffer's expert-packed layout.

        Args:
            tokens: Tensor of shape [tokens, hidden].
            weights: Tensor of shape [tokens, top_k].
            buffer: Routing state whose ``rows``, ``slots``, and ``positions`` have shape
                [routed_rows].

        Returns:
            Received rows [received_rows, hidden] and weights [received_rows], laid out by
            :func:`_packed`.
        """
        ctx.buffer = buffer
        ctx.shapes = tokens.shape, weights.shape
        received = _packed(buffer, buffer.received_rows, tokens[buffer.rows])
        return received, _packed(buffer, buffer.received_rows, weights[buffer.rows, buffer.slots])

    @staticmethod
    def backward(ctx, grad_received, grad_weights):
        """Scatter received-row gradients back through the handle held on ctx.

        Args:
            grad_received: Tensor of shape [received_rows, hidden].
            grad_weights: Tensor of shape [received_rows].

        Returns:
            Gradients for tokens [tokens, hidden] and weights [tokens, top_k].
        """
        rows, slots, positions = ctx.buffer.rows, ctx.buffer.slots, ctx.buffer.positions
        token_shape, weight_shape = ctx.shapes
        grad_tokens = grad_received.new_zeros(token_shape).index_add(0, rows, grad_received[positions])
        grad_topk = grad_weights.new_zeros(weight_shape).index_put(
            (rows, slots), grad_weights[positions], accumulate=True
        )
        return grad_tokens, grad_topk, None


class _Combine(torch.autograd.Function):
    """Emulated TE combine with the same ctx-held routing handle."""

    @staticmethod
    def forward(ctx, expert_out, buffer, num_local_tokens, grad_out):
        """Sum received rows back into source tokens.

        Args:
            expert_out: Tensor of shape [received_rows, hidden]; padding rows and rows past
                the padded count are ignored.
            buffer: Routing state from the matching dispatch.
            num_local_tokens: Rows of the result.
            grad_out: Optional caller-owned storage of shape [received_rows, hidden] that
                backward writes the expert-output gradient into.

        Returns:
            Tensor of shape [num_local_tokens, hidden].
        """
        ctx.buffer, ctx.received_rows, ctx.grad_out = buffer, expert_out.shape[0], grad_out
        routed = expert_out[buffer.positions]
        return expert_out.new_zeros(num_local_tokens, expert_out.shape[1]).index_add(0, buffer.rows, routed)

    @staticmethod
    def backward(ctx, grad):
        """Gather source-token gradients into the layout of the handle held on ctx.

        Args:
            grad: Tensor of shape [num_local_tokens, hidden].

        Returns:
            Gradient for the received rows, [received_rows, hidden], laid out by
            :func:`_packed`; written into ``grad_out`` when the caller supplied it.
        """
        grad_expert_out = _packed(ctx.buffer, ctx.received_rows, grad[ctx.buffer.rows])
        if ctx.grad_out is None:
            return grad_expert_out, None, None, None
        ctx.grad_out.copy_(grad_expert_out)
        return ctx.grad_out, None, None, None


class _Transport:
    def __init__(self):
        self.bootstraps = []
        self.buffers = []
        self.symmetric = []
        self.symmetric_groups = []
        self.finalized = 0
        self.ordered = False
        self.dispatches = 0
        self.domain_queries = []

    def is_ep_bootstrapped(self):
        return False

    def ep_bootstrap(self, group, **kwargs):
        # NCCL-EP reads its layout option from the environment when the group is created.
        self.ordered = os.environ.get(_ORDERED_LAYOUT_ENV) == "1"
        self.bootstraps.append((group, kwargs))

    def ep_finalize(self):
        self.finalized += 1

    def symm_mem_alloc(self, shape, dtype, group):
        """Return uninitialized storage of ``shape``; NaN stands in for its contents."""
        tensor = torch.full(shape, float("nan"), dtype=dtype)
        self.symmetric.append(tensor)
        self.symmetric_groups.append(group)
        return tensor

    def EpBuffer(self, **kwargs):
        buffer = SimpleNamespace(**kwargs)
        self.buffers.append(buffer)
        return buffer

    def ep_dispatch(self, buffer, tokens, indices, weights):
        """Route CPU tensors to emulate the public TE contract.

        Without the ordered layout, rows within an expert change order between
        dispatches of identical routing, as with NCCL-EP's atomic slot assignment.

        Args:
            buffer: Per-call routing state.
            tokens: Tensor of shape [tokens, hidden], with at most capacity rows.
            indices: Tensor of shape [tokens, top_k], with -1 for masked routes.
            weights: Tensor of shape [tokens, top_k].

        Returns:
            Expert-packed activations [received_tokens, hidden], probabilities
            [received_tokens], and counts [local_experts] padded to the buffer alignment.
        """
        assert tokens.shape[0] == indices.shape[0] == weights.shape[0] <= buffer.max_tokens_per_rank
        assert indices.dtype == torch.int64 and weights.dtype == torch.float32
        assert tokens.is_contiguous() and indices.is_contiguous() and weights.is_contiguous()
        rows, slots = (indices >= 0).nonzero(as_tuple=True)
        experts = indices[rows, slots]
        position = torch.arange(rows.numel())
        if not self.ordered and self.dispatches % 2:
            position = position.flip(0)
        self.dispatches += 1
        order = (experts * (rows.numel() + 1) + position).argsort()
        rows, slots, experts = rows[order], slots[order], experts[order]
        alignment = max(buffer.alignment, 1)
        counts = torch.bincount(experts, minlength=buffer.num_local_experts)
        padded = (counts + alignment - 1) // alignment * alignment
        rank_in_expert = torch.arange(rows.numel()) - (counts.cumsum(0) - counts)[experts]
        buffer.positions = (padded.cumsum(0) - padded)[experts] + rank_in_expert
        buffer.padded_rows = int(padded.sum())
        if buffer.recv_capacity_per_rank is not None and buffer.padded_rows > buffer.recv_capacity_per_rank:
            raise RuntimeError("receive capacity overflow traps")
        buffer.received_rows = buffer.recv_capacity_per_rank or buffer.padded_rows
        buffer.rows, buffer.slots = rows, slots
        received, probs = _Dispatch.apply(tokens, weights, buffer)
        return received, probs, padded

    def ep_combine(self, buffer, expert_out, *, num_local_tokens, grad_out=None):
        """Sum packed expert outputs back into source rows.

        Args:
            buffer: Per-call routing state.
            expert_out: Tensor of shape [received_tokens, hidden].
            num_local_tokens: Rows of the dispatched input.
            grad_out: Optional storage that backward writes the expert-output gradient into.

        Returns:
            Tensor of shape [num_local_tokens, hidden].
        """
        if self.bootstraps[-1][1].get("zero_copy"):
            # Zero-copy combine reads its input from, and writes its gradient into, registered windows.
            assert expert_out.data_ptr() == self.symmetric[0].data_ptr()
            assert grad_out.data_ptr() == self.symmetric[1].data_ptr()
        return _Combine.apply(expert_out, buffer, num_local_tokens, grad_out)


@pytest.fixture
def transport(monkeypatch):
    api = _Transport()
    monkeypatch.setattr(nccl_ep, "_runtime", nccl_ep._Runtime())
    monkeypatch.setattr(nccl_ep, "safe_import", lambda name: (True, api))
    monkeypatch.setattr(nccl_ep, "safe_import_from", lambda module, name: (True, api.ep_bootstrap))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(nccl_ep.dist, "get_backend", lambda group: "nccl")
    # NCCL reports each group as one NVLink domain unless a test says otherwise.
    monkeypatch.setattr(nccl_ep, "_nvlink_domain_size", lambda group: api.domain_queries.append(group) or group.size())
    yield api
    nccl_ep.finalize_nccl_ep()


def _lending_group():
    """EP group whose CUDA backend exposes the raw communicator, as classic ProcessGroupNCCL does."""
    return SimpleNamespace(size=lambda: 2, _get_backend=lambda device: SimpleNamespace(_comm_ptr=lambda: 1))


@pytest.fixture
def group():
    return _lending_group()


def _moe_config(**overrides) -> MoEConfig:
    """Return a four-expert top-2 MoE config with hidden size 4."""
    values = dict(
        n_routed_experts=4,
        n_shared_experts=0,
        n_activated_experts=2,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="softmax",
        route_scale=1.0,
        dim=4,
        inter_dim=8,
        moe_inter_dim=8,
        norm_topk_prob=False,
    )
    values.update(overrides)
    return MoEConfig(**values)


def _manager(group, *, max_tokens=5, hidden_dim=4, expert_alignment=1):
    return nccl_ep.NcclEpManager(
        NcclEpConfig(max_tokens_per_rank=max_tokens),
        group=group,
        hidden_dim=hidden_dim,
        num_experts=4,
        top_k=2,
        expert_alignment=expert_alignment,
    )


def _roundtrip(manager, hidden, weights, indices, scales):
    """Apply scalar experts through the manager.

    Args:
        manager: Initialized communication manager.
        hidden: BF16 tensor of shape [tokens, hidden].
        weights: Floating tensor of shape [tokens, top_k].
        indices: Integer tensor of shape [tokens, top_k].
        scales: Trainable tensor of shape [local_experts].

    Returns:
        Combined tensor of shape [tokens, hidden].
    """
    manager.token_indices, manager.token_probs = indices, weights
    received = manager.dispatch(hidden)
    received, probs = manager.get_permuted_hidden_states_by_experts(received)
    counts = manager.get_number_of_tokens_per_expert()
    chunks = received.split(counts.tolist())
    expert_out = torch.cat([x * scale for x, scale in zip(chunks, scales)])
    expert_out = (expert_out.float() * probs[:, None]).to(hidden.dtype)
    return manager.combine(manager.get_restored_hidden_states_by_experts(expert_out))


def _reference(hidden, weights, indices, scales):
    """Evaluate the weighted experts directly, without routing buffers.

    Args:
        hidden: BF16 tensor of shape [tokens, hidden].
        weights: Tensor of shape [tokens, top_k].
        indices: Tensor of shape [tokens, top_k], with -1 for masked routes.
        scales: Tensor of shape [local_experts].

    Returns:
        Tensor of shape [tokens, hidden].
    """
    output = hidden * 0 + (weights.sum() + scales.sum()).to(hidden.dtype) * 0
    for expert in range(scales.numel()):
        contribution = hidden * scales[expert]
        prob = (weights * (indices == expert)).sum(-1)
        output = output + (contribution.float() * prob[:, None]).to(hidden.dtype)
    return output


@pytest.mark.parametrize("expert_alignment", [1, 4])
@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("tokens", [0, 3, 5])
@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
def test_roundtrip_gradients_and_inflight_buffers(
    transport, group, checkpointed, tokens, weights_dtype, expert_alignment
):
    manager = _manager(group, expert_alignment=expert_alignment)
    torch.manual_seed(7)
    hidden = torch.randn(tokens, 4, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.tensor([[0.25, 0.75]] * tokens, dtype=weights_dtype).reshape(tokens, 2).requires_grad_()
    indices = torch.tensor([[1, 0]] * tokens, dtype=torch.int32).reshape(tokens, 2)
    if tokens:
        indices[0] = -1
    scales = torch.tensor([2.0, 4.0], dtype=torch.bfloat16, requires_grad=True)
    reference_inputs = [x.detach().clone().requires_grad_() for x in (hidden, weights, scales)]
    actual = []
    expected = []
    for _ in range(2):
        actual.append(
            checkpoint(_roundtrip, manager, hidden, weights, indices, scales, use_reentrant=False)
            if checkpointed
            else _roundtrip(manager, hidden, weights, indices, scales)
        )
        expected.append(_reference(reference_inputs[0], reference_inputs[1], indices, reference_inputs[2]))
    upstream = torch.randn_like(hidden)
    sum((x.float() * upstream).sum() for x in actual).backward()
    sum((x.float() * upstream).sum() for x in expected).backward()
    for out, ref in zip(actual, expected):
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
    for value, ref in zip((hidden, weights, scales), reference_inputs):
        torch.testing.assert_close(value.grad, ref.grad, rtol=0.02, atol=0.0625)
    assert len({id(x) for x in transport.buffers}) == len(transport.buffers)
    assert {x.alignment for x in transport.buffers} == {expert_alignment if expert_alignment > 1 else 0}
    assert len(transport.bootstraps) == 1
    # Checkpoint replay can stop before combine. A subsequent full forward must
    # replace that abandoned handle and release its own handle after combine.
    followup = _roundtrip(manager, hidden, weights, indices, scales)
    torch.testing.assert_close(followup, expected[0], rtol=0, atol=0)
    assert manager._buffer is None


def test_abandoned_recompute_releases_its_activations_and_handle(transport, group, monkeypatch):
    # Checkpoint recompute stops inside the experts, so replayed dispatches are never combined.
    # Their routing tensors would keep the recomputed activations alive through backward, and each
    # layer would hold its replayed handle buffer until its next forward.
    handles, activations = [], []

    class Handle(SimpleNamespace):
        pass

    def buffer(**kwargs):
        handle = Handle(**kwargs)
        handles.append(weakref.ref(handle))
        return handle

    def layer(manager, hidden):
        """Route with router-like weights computed from the layer input.

        Args:
            manager: NCCL-EP manager of this layer.
            hidden: BF16 tensor of shape [tokens, hidden].

        Returns:
            BF16 tensor of shape [tokens, hidden].
        """
        activation = hidden.float()
        # Recompute saves detached aliases, so track the storage rather than this tensor object.
        activations.append(StorageWeakRef(activation.untyped_storage()))
        return _roundtrip(manager, hidden, torch.sigmoid(activation @ gate), indices, scales)

    monkeypatch.setattr(transport, "EpBuffer", buffer)
    first, second = _manager(group), _manager(group)
    gate = torch.randn(4, 2, requires_grad=True)
    indices = torch.tensor([[1, 0]] * 3)
    scales = torch.tensor([2.0, 4.0], dtype=torch.bfloat16, requires_grad=True)
    hidden = torch.randn(3, 4, dtype=torch.bfloat16, requires_grad=True)
    out = checkpoint(layer, first, hidden, use_reentrant=False)
    checkpoint(layer, second, out, use_reentrant=False).float().sum().backward()
    # Forward dispatched first and second; backward replayed second, then first.
    assert len(handles) == len(activations) == 4
    assert all(ref.expired() for ref in activations)
    assert handles[2]() is None and handles[3]() is not None
    # The next dispatch, from any layer, releases the last replay's handle.
    _roundtrip(second, hidden.detach(), torch.full((3, 2), 0.5), indices, scales.detach())
    assert handles[3]() is None


def test_context_reuse_rejection_and_cleanup(transport, group):
    first = _manager(group)
    second = _manager(group)
    assert first is not second
    assert len(transport.bootstraps) == 1
    assert transport.bootstraps[0][1]["max_tokens_per_rank"] == 64
    assert transport.bootstraps[0][1]["recv_capacity_per_rank"] is None
    with pytest.raises(ValueError, match="one EP group"):
        _manager(_lending_group())
    with pytest.raises(ValueError, match="one EP group"):
        _manager(group, hidden_dim=8)
    nccl_ep.finalize_nccl_ep()
    nccl_ep.finalize_nccl_ep()
    assert transport.finalized == 1
    _manager(group, hidden_dim=8)
    assert len(transport.bootstraps) == 2


def test_zero_copy_buffers_register_on_the_legacy_group(transport, monkeypatch):
    group = SimpleNamespace(size=lambda: 2, _get_backend=lambda device: SimpleNamespace())
    legacy = SimpleNamespace(size=lambda: 2)
    fake_dist = SimpleNamespace(
        group=SimpleNamespace(WORLD=SimpleNamespace(bound_device_id=None)),
        get_backend=lambda pg: "nccl",
        get_process_group_ranks=lambda pg: [0, 1],
        new_group=lambda *args, **kwargs: legacy,
        barrier=lambda **kwargs: None,
    )
    monkeypatch.setattr(nccl_ep, "dist", fake_dist)
    nccl_ep.NcclEpManager(
        NcclEpConfig(max_tokens_per_rank=5, recv_capacity_factor=1.0, zero_copy=True),
        group=group,
        hidden_dim=4,
        num_experts=4,
        top_k=2,
    )
    # The windows must be registered on the communicator that NCCL-EP borrowed.
    assert transport.bootstraps[0][0] is legacy
    assert transport.symmetric_groups == [legacy, legacy]


def test_groups_without_a_lendable_communicator_use_a_legacy_group(transport, monkeypatch):
    # PyTorch 2.15's default ProcessGroupNCCL2 backend has no _comm_ptr for Transformer Engine to borrow.
    group = SimpleNamespace(size=lambda: 2, _get_backend=lambda device: SimpleNamespace())
    legacy = SimpleNamespace(size=lambda: 2)
    # ProcessGroupNCCL2 binds the default group to a device, which would make new_group split from it.
    world = SimpleNamespace(bound_device_id="cuda:0")
    calls = []
    # Route the runtime's torch.distributed calls to fakes so that torch's default group stays untouched.
    fake_dist = SimpleNamespace(
        group=SimpleNamespace(WORLD=world),
        get_backend=lambda pg: "nccl",
        get_process_group_ranks=lambda pg: [3, 7] if pg is group else None,
        new_group=lambda *args, **kwargs: calls.append(("new", args, kwargs, world.bound_device_id)) or legacy,
        barrier=lambda **kwargs: calls.append(("barrier", kwargs)),
    )
    monkeypatch.setattr(nccl_ep, "dist", fake_dist)
    _manager(group)
    _manager(group)
    # NCCL-EP runs on the legacy group, while layers keep matching the caller's group.
    assert [bootstrap[0] for bootstrap in transport.bootstraps] == [legacy]
    # The NVLink domain check queries the communicator that NCCL-EP borrows.
    assert transport.domain_queries == [legacy]
    nccl_ep.finalize_nccl_ep()
    # The legacy group outlives finalize, like the EP group it mirrors, and a new bootstrap reuses it.
    _manager(group)
    assert [bootstrap[0] for bootstrap in transport.bootstraps] == [legacy, legacy]
    # The legacy group is created unbound, so it builds its own communicator, and the binding comes back.
    assert calls == [
        ("new", ([3, 7],), {"backend": "nccl-legacy", "use_local_synchronization": True}, None),
        ("barrier", {"group": legacy, "device_ids": [0]}),
    ]
    assert world.bound_device_id == "cuda:0"


@pytest.mark.parametrize("previous", [None, "0"])
def test_group_uses_ordered_layout_and_automatic_sms(transport, group, monkeypatch, previous):
    if previous is None:
        monkeypatch.delenv(_ORDERED_LAYOUT_ENV, raising=False)
    else:
        monkeypatch.setenv(_ORDERED_LAYOUT_ENV, previous)
    _manager(group)
    assert transport.ordered
    assert transport.bootstraps[0][1]["max_num_sms"] == 0
    assert os.environ.get(_ORDERED_LAYOUT_ENV) == previous


@pytest.mark.parametrize("domain", [1, 2])
def test_groups_spanning_nvlink_domains_are_rejected_before_bootstrap(transport, group, monkeypatch, domain):
    # A rank that receives no tokens crashes NCCL-EP's cross-domain combine, so such groups never bootstrap.
    monkeypatch.setattr(nccl_ep, "_nvlink_domain_size", lambda pg: transport.domain_queries.append(pg) or domain)
    if domain == group.size():
        _manager(group)
        assert len(transport.bootstraps) == 1
    else:
        with pytest.raises(RuntimeError, match=r"spans 2 NVLink domains of 1 rank"):
            _manager(group)
        assert not transport.bootstraps
    assert transport.domain_queries == [group]


def test_fixed_receive_capacity_ignores_unused_rows(transport, group):
    manager = nccl_ep.NcclEpManager(
        NcclEpConfig(max_tokens_per_rank=5, recv_capacity_factor=1.5),
        group=group,
        hidden_dim=4,
        num_experts=4,
        top_k=2,
    )
    assert transport.bootstraps[0][1]["recv_capacity_per_rank"] == 192
    torch.manual_seed(11)
    hidden = torch.randn(5, 4, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.tensor([[0.25, 0.75]] * 5, requires_grad=True)
    indices = torch.tensor([[1, 0]] * 5)
    manager.token_indices, manager.token_probs = indices, weights
    received, probs = manager.get_permuted_hidden_states_by_experts(manager.dispatch(hidden))
    assert received.shape == (192, 4) and transport.buffers[-1].recv_capacity_per_rank == 192
    # Expert math runs over every row, as the grouped GEMM epilogues do; NaN rows stand in for the unused tail.
    out = manager.combine((received.float() * probs[:, None]).bfloat16())
    upstream = torch.randn_like(hidden)
    (out.float() * upstream).sum().backward()
    reference = [x.detach().clone().requires_grad_() for x in (hidden, weights)]
    expected = (reference[0].float() * reference[1].sum(-1, keepdim=True)).bfloat16()
    (expected.float() * upstream).sum().backward()
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(hidden.grad, reference[0].grad)
    torch.testing.assert_close(weights.grad, reference[1].grad)


def test_expert_alignment_pads_segments_and_capacity(transport, group):
    manager = nccl_ep.NcclEpManager(
        NcclEpConfig(max_tokens_per_rank=5, recv_capacity_factor=1.5),
        group=group,
        hidden_dim=4,
        num_experts=4,
        top_k=2,
        expert_alignment=16,
    )
    # 192 routed rows plus up to 15 padding rows for each of the two local experts, rounded to 16.
    assert manager.recv_capacity == 224
    assert transport.bootstraps[0][1]["recv_capacity_per_rank"] == 224
    hidden = torch.randn(5, 4, dtype=torch.bfloat16)
    manager.token_indices, manager.token_probs = torch.tensor([[1, 0]] * 5), torch.full((5, 2), 0.5)
    received = manager.dispatch(hidden)
    assert transport.buffers[-1].alignment == 16
    assert manager.get_number_of_tokens_per_expert().tolist() == [16, 16]
    assert received.shape == (224, 4)
    assert torch.equal(received[5:16], torch.zeros(11, 4, dtype=torch.bfloat16))
    assert torch.equal(received[:5], hidden) and torch.equal(received[16:21], hidden)
    with pytest.raises(ValueError, match="power of two"):
        _manager(group, expert_alignment=3)


def test_zero_copy_buffers_carry_expert_output_and_gradient(transport, group):
    manager = nccl_ep.NcclEpManager(
        NcclEpConfig(max_tokens_per_rank=5, recv_capacity_factor=1.0, zero_copy=True),
        group=group,
        hidden_dim=4,
        num_experts=4,
        top_k=2,
    )
    assert transport.bootstraps[0][1]["zero_copy"]
    assert [tuple(x.shape) for x in transport.symmetric] == [(128, 4), (128, 4)]
    assert transport.symmetric_groups == [group, group]
    output_buffer, grad_buffer = manager.expert_buffers()
    assert output_buffer.data_ptr() == transport.symmetric[0].data_ptr() and not output_buffer.requires_grad
    assert grad_buffer.data_ptr() == transport.symmetric[1].data_ptr()

    class WriteInto(torch.autograd.Function):
        """Stand-in for a GEMM with ``out=``: write [rows, hidden] values into ``out`` and return it."""

        @staticmethod
        def forward(ctx, values, out):
            out.copy_(values)
            return out

        @staticmethod
        def backward(ctx, grad):
            return grad, None

    hidden = torch.randn(5, 4, dtype=torch.bfloat16, requires_grad=True)
    manager.token_indices, manager.token_probs = torch.tensor([[1, 0]] * 5), torch.full((5, 2), 0.5)
    received, probs = manager.get_permuted_hidden_states_by_experts(manager.dispatch(hidden))
    with pytest.raises(RuntimeError, match="symmetric buffer"):
        manager.combine(received)
    expert_out = WriteInto.apply((received.float() * probs[:, None]).bfloat16(), output_buffer)
    out = manager.combine(expert_out)
    torch.testing.assert_close(out, hidden)
    upstream = torch.randn_like(hidden)
    (out.float() * upstream).sum().backward()
    torch.testing.assert_close(hidden.grad, (upstream * 0.5 * 2).bfloat16())
    # Combine backward wrote the routed rows' gradient into the shared buffer.
    torch.testing.assert_close(grad_buffer[:5], upstream.bfloat16())
    nccl_ep.finalize_nccl_ep()
    assert nccl_ep._runtime.expert_output is None and nccl_ep._runtime.expert_input_grad is None


def test_fixed_receive_capacity_overflow_is_not_dropped(transport, group):
    manager = nccl_ep.NcclEpManager(
        NcclEpConfig(max_tokens_per_rank=5, recv_capacity_factor=1.0),
        group=group,
        hidden_dim=4,
        num_experts=4,
        top_k=2,
    )
    manager.token_indices = torch.tensor([[1, 0]] * 5)
    manager.token_probs = torch.full((5, 2), 0.5)
    transport.buffers.clear()
    manager.dispatch(torch.zeros(5, 4, dtype=torch.bfloat16))
    assert transport.buffers[-1].recv_capacity_per_rank == 128
    manager.recv_capacity = 4
    manager.token_indices = torch.tensor([[1, 0]] * 5)
    manager.token_probs = torch.full((5, 2), 0.5)
    with pytest.raises(RuntimeError, match="overflow"):
        manager.dispatch(torch.zeros(5, 4, dtype=torch.bfloat16))


@pytest.mark.parametrize("rows", [0, 3])
def test_nccl_ep_row_check_reads_the_host_extent(rows):
    # A meta tensor cannot be read on the host: the NCCL-EP check must not touch the counts.
    counts = torch.empty(2, dtype=torch.int64, device="meta")
    received = torch.empty(rows, 4)
    backend = BackendConfig(dispatcher="nccl_ep", experts="torch_mm", nccl_ep={"max_tokens_per_rank": 5})
    nccl_experts = GroupedExpertsDeepEP(_moe_config(), backend=backend, dispatcher_backend="nccl_ep")
    assert nccl_experts._has_dispatched_rows(received, counts) == (rows > 0)
    # Static routing always dispatches rows, so it must not read the counts either.
    static = BackendConfig(
        dispatcher="deepep",
        experts="torch_mm",
        benchmark_static_routing=True,
        fake_balanced_gate=True,
        fake_gate_noise=0.0,
    )
    assert GroupedExpertsDeepEP(_moe_config(), backend=static)._has_dispatched_rows(received, counts)
    # DeepEP's receive extent need not equal the routed rows, so it must read the counts.
    with pytest.raises(RuntimeError):
        GroupedExpertsDeepEP(_moe_config())._has_dispatched_rows(received, counts)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({}, "max_tokens_per_rank"),
        ({"nccl_ep": {"max_tokens_per_rank": 0}}, "positive"),
        ({"nccl_ep": {"max_tokens_per_rank": 5}, "dispatcher_async_dispatch": True}, "async_dispatch"),
        ({"nccl_ep": {"max_tokens_per_rank": 5, "recv_capacity_factor": 0.5}}, "recv_capacity_factor"),
        (
            {"nccl_ep": {"max_tokens_per_rank": 5}, "experts": "te", "te_grouped_tensor": False},
            "te_grouped_tensor=False",
        ),
        ({"nccl_ep": {"max_tokens_per_rank": 5, "zero_copy": True}}, "recv_capacity_factor"),
        (
            {"nccl_ep": {"max_tokens_per_rank": 5, "recv_capacity_factor": 1.5}, "experts": "torch"},
            "recv_capacity_factor requires experts='te' or 'torch_mm'",
        ),
        (
            {
                "nccl_ep": {"max_tokens_per_rank": 5, "recv_capacity_factor": 1.5, "zero_copy": True},
                "experts": "torch_mm",
            },
            "zero_copy requires experts='te'",
        ),
    ],
)
def test_invalid_backend_config(kwargs, match):
    with pytest.raises(ValueError, match=match):
        BackendConfig(dispatcher="nccl_ep", **kwargs)


def test_unavailable_dependency_is_actionable(monkeypatch, group):
    monkeypatch.setattr(nccl_ep, "safe_import", lambda name: (False, None))
    with pytest.raises(ImportError, match="default public-wheel"):
        _manager(group)


def test_disabled_native_binding_is_actionable(transport, group, monkeypatch):
    monkeypatch.setattr(nccl_ep, "safe_import_from", lambda module, name: (False, None))
    with pytest.raises(ImportError, match="default public-wheel"):
        _manager(group)
    assert not transport.bootstraps


def test_capture_overflow_and_dtype_fail_before_dispatch(transport, group, monkeypatch):
    manager = _manager(group)
    with pytest.raises(ValueError, match="max_tokens_per_rank"):
        manager.dispatch(torch.zeros(6, 4, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="BF16"):
        manager.dispatch(torch.zeros(3, 4))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA Graph"):
        manager.dispatch(torch.zeros(3, 4, dtype=torch.bfloat16))
    assert not transport.buffers


def test_production_expert_selection_and_dispatch(transport, group, monkeypatch):
    backend = BackendConfig(
        dispatcher="nccl_ep", experts="torch_mm", nccl_ep={"max_tokens_per_rank": 5}, attn="sdpa", linear="torch"
    )
    config = _moe_config()
    monkeypatch.setenv("WORLD_SIZE", "2")
    moe = MoE(config, backend)
    assert isinstance(moe.experts, GroupedExpertsDeepEP)
    mesh = SimpleNamespace(size=lambda: 2, get_local_rank=lambda: 0, get_group=lambda: group)
    moe.experts.init_token_dispatcher(mesh)
    dispatcher = moe.experts.token_dispatcher
    hidden = torch.ones(3, 4, dtype=torch.bfloat16, requires_grad=True)
    probs = torch.tensor([[0.25, 0.75]] * 3, requires_grad=True)
    indices = torch.tensor([[0, 1]] * 3)
    received, counts, weights = dispatcher.token_permutation2(hidden, 3, probs, indices)
    assert counts.tolist() == [3, 3]
    out = dispatcher.token_unpermutation((received.float() * weights[:, None]).bfloat16())
    torch.testing.assert_close(out, hidden)
    out.sum().backward()
    torch.testing.assert_close(hidden.grad, torch.ones_like(hidden))
    torch.testing.assert_close(probs.grad, torch.full_like(probs, 4))
    assert dispatcher.get_pipeline_runtime_initializers(hidden_dim=4, dtype=torch.bfloat16) == ()


@pytest.mark.parametrize("tokens", [0, 3])
@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("expert_bias", [False, True])
def test_empty_experts_keep_dispatch_backward_edge(tokens, lora, packed, expert_bias):
    config = _moe_config(dim=64, inter_dim=64, moe_inter_dim=64, expert_bias=expert_bias)
    experts = GroupedExpertsDeepEP(config)
    with torch.no_grad():
        for parameter in experts.parameters():
            parameter.fill_(0.125)
    if packed and lora:
        from nemo_automodel.components._peft.lora_experts_mxfp4 import GroupedExpertsDeepEPLoRAMXFP4

        experts = GroupedExpertsDeepEPLoRAMXFP4(experts, lora_dim=2)
    elif packed:
        from nemo_automodel.components.moe.quantized_experts import GroupedExpertsDeepEPMXFP4

        experts = GroupedExpertsDeepEPMXFP4(experts)
    elif lora:
        from nemo_automodel.components._peft.lora_experts import GroupedExpertsDeepEPLoRA

        experts = GroupedExpertsDeepEPLoRA(experts, lora_dim=2)
    experts.ep_size = 2
    experts.n_routed_experts = 4
    # The production sharder supplies DTensors. These local weight wrappers let
    # the CPU test isolate empty-expert autograd without initializing a process group.
    num_local_experts = config.n_routed_experts // experts.ep_size
    for parameter in experts.parameters():
        parameter.to_local = lambda parameter=parameter: parameter[:num_local_experts]
        if parameter.requires_grad:
            with torch.no_grad():
                parameter.fill_(0.125)
    received = torch.empty(0, config.dim, dtype=torch.float32, requires_grad=True)
    probs = torch.empty(0, dtype=torch.float32, requires_grad=True)

    def permutation(
        *,
        hidden_states: torch.Tensor,
        num_local_tokens: int,
        token_probs: torch.Tensor,
        token_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Emulate a rank that receives no routed rows.

        Args:
            hidden_states: Local source activations of shape [tokens, hidden].
            num_local_tokens: Number of local source tokens.
            token_probs: Routing probabilities of shape [tokens, top_k].
            token_indices: Global expert IDs of shape [tokens, top_k], with -1 marking masked routes.

        Returns:
            Received activations of shape [0, hidden], integer counts of shape [local_experts],
            and received probabilities of shape [0].
        """
        return received, torch.zeros(2, dtype=torch.int64), probs

    def combine(output):
        """Produce local output while preserving the zero-row expert graph.

        Args:
            output: Tensor of shape [0, hidden].

        Returns:
            Tensor of shape [tokens, hidden].
        """
        return output.new_zeros(tokens, config.dim) + output.sum() * 0

    experts.token_dispatcher = SimpleNamespace(token_permutation2=permutation, token_unpermutation=combine)
    out = experts(
        torch.ones(tokens, config.dim),
        torch.zeros(tokens, dtype=torch.bool),
        torch.ones(tokens, 2, requires_grad=True),
        torch.zeros(tokens, 2, dtype=torch.int64),
    )
    out.sum().backward()
    assert received.grad is not None
    assert probs.grad is not None
    for parameter in experts.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None
            assert torch.count_nonzero(parameter.grad) == 0
    trainable = [parameter for parameter in experts.parameters() if parameter.requires_grad]
    if trainable:
        expected = [parameter.detach().clone() * 0.99 for parameter in trainable]
        torch.optim.SGD(trainable, lr=0.1, weight_decay=0.1).step()
        for parameter, reference in zip(trainable, expected):
            torch.testing.assert_close(parameter, reference)


@pytest.mark.parametrize("experts", ["torch_mm", "te"])
def test_backend_preserves_explicit_selection(experts):
    config = BackendConfig(dispatcher="nccl_ep", experts=experts, nccl_ep={"max_tokens_per_rank": 17})
    assert config.dispatcher == "nccl_ep"
    assert config.experts == experts
    assert isinstance(config.nccl_ep, NcclEpConfig)
    assert config.nccl_ep.max_tokens_per_rank == 17
    # TE experts always run the grouped-tensor GEMMs under NCCL-EP.
    assert config.te_grouped_tensor is (experts == "te")


def test_backend_accepts_te_capacity_and_zero_copy():
    config = BackendConfig(
        dispatcher="nccl_ep",
        experts="te",
        nccl_ep={"max_tokens_per_rank": 17, "recv_capacity_factor": 1.25, "zero_copy": True},
    )
    assert config.te_grouped_tensor and config.nccl_ep.zero_copy


def test_fixed_receive_capacity_rejects_expert_bias():
    config = MoEConfig(
        n_routed_experts=4,
        n_shared_experts=0,
        n_activated_experts=2,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="softmax",
        route_scale=1.0,
        dim=4,
        inter_dim=8,
        moe_inter_dim=8,
        norm_topk_prob=False,
        expert_bias=True,
    )
    backend = BackendConfig(
        dispatcher="nccl_ep",
        experts="torch_mm",
        nccl_ep={"max_tokens_per_rank": 17, "recv_capacity_factor": 1.25},
    )
    with pytest.raises(ValueError, match="expert_bias"):
        GroupedExpertsDeepEP(config, backend=backend, dispatcher_backend=backend.dispatcher)


def test_lora_preserves_nccl_ep_capacity():
    from nemo_automodel.components._peft.lora_experts import GroupedExpertsDeepEPLoRA

    config = _moe_config(dim=64, inter_dim=64, moe_inter_dim=64)
    backend = BackendConfig(
        dispatcher="nccl_ep", experts="torch_mm", nccl_ep={"max_tokens_per_rank": 17, "recv_capacity_factor": 1.25}
    )
    original = GroupedExpertsDeepEP(config, backend=backend, dispatcher_backend=backend.dispatcher)
    wrapped = GroupedExpertsDeepEPLoRA(original, lora_dim=2)
    assert wrapped.nccl_ep is original.nccl_ep
    assert wrapped.dispatcher_backend == "nccl_ep"
    # A fixed receive buffer keeps the SwiGLU bounded to the routed rows through the wrappers.
    assert original.routed_rows_swiglu is original.expert_activation
    assert wrapped.routed_rows_swiglu is wrapped.expert_activation
    from nemo_automodel.components.moe.quantized_experts import GroupedExpertsDeepEPMXFP4

    packed = GroupedExpertsDeepEPMXFP4(original)
    assert packed.routed_rows_swiglu is packed.expert_activation


def test_installed_activation_replaces_the_routed_row_bound():
    config = MoEConfig(
        n_routed_experts=4,
        n_shared_experts=0,
        n_activated_experts=2,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="softmax",
        route_scale=1.0,
        dim=4,
        inter_dim=8,
        moe_inter_dim=8,
        norm_topk_prob=False,
    )
    backend = BackendConfig(
        dispatcher="nccl_ep", experts="torch_mm", nccl_ep={"max_tokens_per_rank": 17, "recv_capacity_factor": 1.25}
    )
    experts = GroupedExpertsDeepEP(config, backend=backend, dispatcher_backend=backend.dispatcher)
    counts = torch.tensor([3, 5])
    bounded = experts._routed_rows_activation(counts)
    assert bounded.func is swiglu_routed_rows and bounded.keywords["routed_rows"].tolist() == [8]

    def installed(values, probabilities):
        return values.chunk(2, -1)[0] * probabilities

    # A model-specific activation runs on every row instead of being replaced by the default SwiGLU.
    experts.expert_activation = installed
    assert experts._routed_rows_activation(counts) is installed
