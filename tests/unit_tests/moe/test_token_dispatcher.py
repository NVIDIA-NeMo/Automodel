# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

import logging
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

import nemo_automodel.components.moe.megatron.fused_a2a as fused_a2a
from nemo_automodel.components.moe.megatron.token_dispatcher import (
    HybridEPPipelineRuntimeInitializer,
    MoEFlexTokenDispatcher,
    TokenDispatcherConfig,
    _DeepepManager,
    _HybridEPManager,
    _HybridEPMetadataProcessor,
)


@pytest.fixture
def hybrid_ep_manager():
    """Create a _HybridEPManager with mocked hybrid_ep_dispatch import."""
    with patch(
        "nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch",
        new=lambda *a, **kw: None,
    ):
        manager = _HybridEPManager(
            group=None,
            num_local_experts=2,
            num_experts=8,
            router_topk=2,
        )
    return manager


class TestHybridEPRuntimeInitialization:
    @pytest.fixture(autouse=True)
    def _reset_runtime_state(self):
        fused_a2a.reset_hybrid_ep_buffer()
        yield
        fused_a2a.reset_hybrid_ep_buffer()

    @pytest.mark.parametrize("compact", [False, True])
    def test_direct_initialization_is_validation_safe_and_restores_state(self, hybrid_ep_manager, monkeypatch, compact):
        import nemo_automodel.components.moe.megatron.token_dispatcher as td

        monkeypatch.setattr(hybrid_ep_manager, "moe_hybridep_compact_routing", compact)
        calls = []

        def fake_dispatch(x, routing_map, probs, **kwargs):
            """Route identity expert rows for the runtime warmup.

            Args:
                x: Hidden states with shape [tokens, hidden].
                routing_map: Optional Boolean routing with shape [tokens, experts].
                probs: Dense probabilities with shape [tokens, experts].
                **kwargs: Dispatch settings, including compact indices with shape [tokens, top_k].

            Returns:
                Hidden states with shape [dispatched_tokens, hidden], probabilities with shape
                [dispatched_tokens], no scaling metadata, counts with shape [experts], and a handle.
            """
            assert torch.is_grad_enabled()
            assert not torch.is_inference(x)
            if compact:
                assert routing_map is None
                assert kwargs["topk_idx"].shape == (5, hybrid_ep_manager.router_topk)
                routing_map = torch.zeros_like(probs, dtype=torch.bool).scatter_(1, kwargs["topk_idx"], True)
            else:
                assert kwargs["topk_idx"] is None
            calls.append(("dispatch", x.shape, routing_map.clone(), probs.clone()))
            token_rows = routing_map.nonzero(as_tuple=False)[:, 0]
            dispatched_hidden = x[token_rows] * 2
            dispatched_probs = probs[routing_map]
            dispatched_hidden.register_hook(lambda grad: calls.append(("dispatch_backward_hidden", grad.clone())))
            dispatched_probs.register_hook(lambda grad: calls.append(("dispatch_backward_probs", grad.clone())))
            tokens_per_expert = routing_map.sum(dim=0)
            return dispatched_hidden, dispatched_probs, None, tokens_per_expert, "runtime-handle"

        def fake_combine(x, **kwargs):
            calls.append(("combine", x.shape))
            x.register_hook(lambda grad: calls.append(("combine_backward", grad.clone())))
            return x.reshape(5, hybrid_ep_manager.router_topk, 4).sum(dim=1) * 3

        monkeypatch.setattr(td, "hybrid_ep_dispatch", fake_dispatch)
        monkeypatch.setattr(td, "hybrid_ep_combine", fake_combine)

        old_routing = torch.ones(1, 8, dtype=torch.bool)
        old_indices = torch.tensor([[0, 1]])
        old_probs = torch.full((1, 8), 0.125)
        old_handle = object()
        hybrid_ep_manager.routing_map = old_routing
        hybrid_ep_manager.token_indices = old_indices
        hybrid_ep_manager.token_probs = old_probs
        hybrid_ep_manager.handle = old_handle
        parameter = torch.nn.Parameter(torch.ones(1))
        parameter.grad = torch.tensor([7.0])

        torch.manual_seed(1234)
        expected_rng = torch.rand(3)
        torch.manual_seed(1234)
        with torch.inference_mode():
            hybrid_ep_manager.initialize_runtime(
                num_tokens=5,
                hidden_dim=4,
                dtype=torch.float32,
                device=torch.device("cpu"),
            )
        actual_rng = torch.rand(3)

        assert [call[0] for call in calls[:2]] == ["dispatch", "combine"]
        assert {call[0] for call in calls[2:]} == {
            "combine_backward",
            "dispatch_backward_hidden",
            "dispatch_backward_probs",
        }
        assert calls[0][1] == torch.Size([5, 4])
        assert calls[1][1] == torch.Size([10, 4])
        assert torch.all(calls[0][2].sum(dim=1) == hybrid_ep_manager.router_topk)
        prob_grad = next(call[1] for call in calls if call[0] == "dispatch_backward_probs")
        assert prob_grad.shape == torch.Size([10]) and torch.count_nonzero(prob_grad) == 10
        assert hybrid_ep_manager.routing_map is old_routing
        assert hybrid_ep_manager.token_indices is old_indices
        assert hybrid_ep_manager.token_probs is old_probs
        assert hybrid_ep_manager.handle is old_handle
        assert torch.equal(parameter.grad, torch.tensor([7.0]))
        assert torch.equal(actual_rng, expected_rng)

    @pytest.mark.parametrize("calibrated", [None, 8])
    def test_runtime_warmup_leaves_capacity_mode_uncalibrated(self, monkeypatch, caplog, calibrated):
        """The synthetic warmup dispatch must neither become nor use capacity mode's calibration.

        ``calibrated=8`` is the growth path: a re-warmup after real batches already calibrated the
        capacity must not run the synthetic dispatch non-blocking at that capacity, nor recalibrate it.
        """
        import nemo_automodel.components.moe.megatron.token_dispatcher as td

        with patch(
            "nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", new=lambda *a, **kw: None
        ):
            manager = _HybridEPManager(
                group=None, num_local_experts=2, num_experts=8, router_topk=2, moe_hybridep_capacity_factor=1.5
            )
        manager._hybridep_capacity = calibrated
        passed = []

        def fake_dispatch(x, routing_map, probs, num_permuted_tokens=None, **kwargs):
            passed.append(num_permuted_tokens)
            token_rows = routing_map.nonzero(as_tuple=False)[:, 0]
            return x[token_rows], probs[routing_map], None, routing_map.sum(dim=0), "runtime-handle"

        monkeypatch.setattr(td, "hybrid_ep_dispatch", fake_dispatch)
        monkeypatch.setattr(
            td, "hybrid_ep_combine", lambda x, **kwargs: x.reshape(5, manager.router_topk, 4).sum(dim=1)
        )
        with caplog.at_level(logging.INFO, logger=td.__name__):
            manager.initialize_runtime(num_tokens=5, hidden_dim=4, dtype=torch.float32, device=torch.device("cpu"))

        assert passed == [None], "warmup dispatch ran on the blocking path (no capacity passed)"
        assert manager._hybridep_capacity == calibrated, "calibration neither taken from nor changed by the warmup"
        assert manager.hybridep_capacity_factor == 1.5, "knob restored after the warmup"
        assert "HybridEP capacity mode: calibrated" not in caplog.text

    def test_runtime_capacity_matches_hybridep_floor_rounding_and_group_max(self, hybrid_ep_manager, monkeypatch):
        initializer = HybridEPPipelineRuntimeInitializer(hybrid_ep_manager, 16, torch.bfloat16)
        assert initializer.required_capacity(1) == 512
        assert initializer.required_capacity(512) == 512
        assert initializer.required_capacity(513) == 576

        monkeypatch.setenv("NUM_OF_TOKENS_PER_CHUNK_COMBINE_API", "128")
        assert initializer.required_capacity(513) == 640

        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
        initialize_calls = []
        monkeypatch.setattr(
            hybrid_ep_manager,
            "initialize_runtime",
            lambda **kwargs: initialize_calls.append(kwargs),
        )
        fused_a2a.reset_hybrid_ep_buffer()
        reduce_calls = []

        def fake_all_reduce(tensor, op=None, group=None):
            assert op == torch.distributed.ReduceOp.MAX
            assert group is hybrid_ep_manager.group
            reduce_calls.append(int(tensor.item()))
            tensor.fill_(1024)

        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
        initializer.prepare(num_tokens=513, device=torch.device("cpu"))
        initializer.prepare(num_tokens=513, device=torch.device("cpu"))

        assert reduce_calls == [640, 640]
        assert len(initialize_calls) == 1
        assert initialize_calls[0]["num_tokens"] == 1024
        assert fused_a2a._hybrid_ep_initialized_capacity == 1024

    def test_runtime_capacity_skips_group_max_with_equal_token_counts(self, hybrid_ep_manager, monkeypatch):
        """Equal EP row counts make the local capacity the group maximum, so prepare() runs no collective.

        prepare() runs before every pipeline step. The functional test
        tests/functional_tests/distributed/pipelining/test_pp_step_host_syncs.py counts its host syncs on GPUs.
        """
        initializer = HybridEPPipelineRuntimeInitializer(hybrid_ep_manager, 16, torch.bfloat16)
        monkeypatch.setattr(hybrid_ep_manager, "equal_token_counts", True)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
        reduce_calls = []
        monkeypatch.setattr(
            torch.distributed, "all_reduce", lambda tensor, op=None, group=None: reduce_calls.append("all_reduce")
        )
        initialize_calls = []
        monkeypatch.setattr(
            hybrid_ep_manager,
            "initialize_runtime",
            lambda **kwargs: initialize_calls.append(kwargs["num_tokens"]),
        )
        fused_a2a.reset_hybrid_ep_buffer()

        for num_tokens in (513, 513, 1100):
            initializer.prepare(num_tokens=num_tokens, device=torch.device("cpu"))

        assert reduce_calls == []
        # The local capacity (513 -> 576, 1100 -> 1152); the runtime is rebuilt only when it grows.
        assert initialize_calls == [576, 1152]
        assert fused_a2a._hybrid_ep_initialized_capacity == 1152

    def test_runtime_state_is_process_global_and_reinitializes_only_on_growth(self, hybrid_ep_manager, monkeypatch):
        with patch(
            "nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch",
            new=lambda *a, **kw: None,
        ):
            unshared_manager = _HybridEPManager(
                group=None,
                num_local_experts=2,
                num_experts=8,
                router_topk=2,
            )
        fused_a2a.reset_hybrid_ep_buffer()
        calls = []
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
        monkeypatch.setattr(
            hybrid_ep_manager,
            "initialize_runtime",
            lambda **kwargs: calls.append(("first", kwargs["num_tokens"])),
        )
        monkeypatch.setattr(
            unshared_manager,
            "initialize_runtime",
            lambda **kwargs: calls.append(("second", kwargs["num_tokens"])),
        )

        first = HybridEPPipelineRuntimeInitializer(hybrid_ep_manager, 16, torch.bfloat16)
        second = HybridEPPipelineRuntimeInitializer(unshared_manager, 16, torch.bfloat16)
        assert first.signature == second.signature
        first.prepare(num_tokens=160, device=torch.device("cpu"))
        second.prepare(num_tokens=320, device=torch.device("cpu"))
        second.prepare(num_tokens=513, device=torch.device("cpu"))
        first.prepare(num_tokens=32, device=torch.device("cpu"))

        assert calls == [("first", 512), ("second", 576)]
        assert fused_a2a._hybrid_ep_initialized_capacity == 576
        assert fused_a2a._hybrid_ep_runtime_signature[-1] == torch.device("cpu")

        fused_a2a.reset_hybrid_ep_buffer()
        assert fused_a2a._hybrid_ep_runtime_signature is None
        assert fused_a2a._hybrid_ep_initialized_capacity == 0

    def test_runtime_failure_does_not_publish_signature_or_capacity(self, hybrid_ep_manager, monkeypatch, caplog):
        fused_a2a.reset_hybrid_ep_buffer()
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
        monkeypatch.setattr(
            hybrid_ep_manager,
            "initialize_runtime",
            Mock(side_effect=RuntimeError("jit failed")),
        )
        initializer = HybridEPPipelineRuntimeInitializer(hybrid_ep_manager, 16, torch.bfloat16)

        with caplog.at_level("ERROR"), pytest.raises(RuntimeError, match="jit failed"):
            initializer.prepare(num_tokens=160, device=torch.device("cpu"))

        assert fused_a2a._hybrid_ep_runtime_signature is None
        assert fused_a2a._hybrid_ep_initialized_capacity == 0
        assert "requested capacity was initialized" in caplog.text

    def test_runtime_rejects_incompatible_process_global_signature(self, hybrid_ep_manager, monkeypatch):
        with patch(
            "nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch",
            new=lambda *a, **kw: None,
        ):
            incompatible_manager = _HybridEPManager(
                group=None,
                num_local_experts=2,
                num_experts=16,
                router_topk=2,
            )
        fused_a2a.reset_hybrid_ep_buffer()
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
        monkeypatch.setattr(hybrid_ep_manager, "initialize_runtime", lambda **kwargs: None)
        incompatible_init = Mock()
        monkeypatch.setattr(incompatible_manager, "initialize_runtime", incompatible_init)
        first = HybridEPPipelineRuntimeInitializer(hybrid_ep_manager, 16, torch.bfloat16)
        second = HybridEPPipelineRuntimeInitializer(incompatible_manager, 16, torch.bfloat16)

        assert first.resource_key == second.resource_key
        assert first.signature != second.signature
        first.prepare(num_tokens=160, device=torch.device("cpu"))

        with pytest.raises(RuntimeError, match="process-global buffer"):
            second.prepare(num_tokens=160, device=torch.device("cpu"))
        incompatible_init.assert_not_called()

    @pytest.mark.parametrize(
        "setting,value",
        [
            ("moe_hybridep_permute_fusion", True),
            ("moe_hybridep_compact_routing", True),
            ("moe_hybridep_num_sms_preprocessing", 12),
            ("moe_hybridep_num_blocks_permute", 16),
            ("moe_hybridep_num_blocks_unpermute", 16),
        ],
    )
    def test_runtime_rejects_incompatible_kernel_settings(self, hybrid_ep_manager, monkeypatch, setting, value):
        initializer = HybridEPPipelineRuntimeInitializer(hybrid_ep_manager, 16, torch.bfloat16)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
        initialize = Mock()
        monkeypatch.setattr(hybrid_ep_manager, "initialize_runtime", initialize)
        initializer.prepare(num_tokens=160, device=torch.device("cpu"))

        monkeypatch.setattr(hybrid_ep_manager, setting, value)
        with pytest.raises(RuntimeError, match="process-global buffer"):
            initializer.prepare(num_tokens=160, device=torch.device("cpu"))
        assert initialize.call_count == 1


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("num_tokens,group_max", [(5, 5), (3, 5), (4, 4)])
def test_hybridep_padding_preserves_routing_and_gradients(
    hybrid_ep_manager, monkeypatch, compact, num_tokens, group_max
):
    """Padding must preserve real tokens and leave padded rows routed nowhere."""
    import nemo_automodel.components.moe.megatron.token_dispatcher as td

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)

    def group_max_reduce(tensor, op=None, group=None):
        """Set the scalar [ ] token count to the simulated group's maximum."""
        tensor.fill_(group_max)

    monkeypatch.setattr(torch.distributed, "all_reduce", group_max_reduce)
    hidden = torch.randn(num_tokens, 4, requires_grad=True)
    indices = torch.tensor([[0, 3]]).expand(num_tokens, 2)
    probs = torch.full((num_tokens, 2), 0.5, requires_grad=True)
    dispatcher = object.__new__(MoEFlexTokenDispatcher)
    dispatcher.tp_size = 1
    dispatcher._comm_manager = hybrid_ep_manager
    dispatcher.config = SimpleNamespace(moe_hybridep_compact_routing=compact)
    dispatcher.hybridep_metadata_processor = _HybridEPMetadataProcessor(
        num_experts=8, permute_fusion=False, compact_routing=compact
    )
    target_tokens = -(-group_max // 4) * 4

    def dispatch(x, routing_map, probs, *, topk_idx, **kwargs):
        """Apply identity experts weighted by dense probabilities.

        Args:
            x: Hidden states with shape [padded_tokens, hidden].
            routing_map: Optional routing map with shape [padded_tokens, experts].
            probs: Dense probabilities with shape [padded_tokens, experts].
            topk_idx: Optional compact indices with shape [padded_tokens, top_k].
            **kwargs: Unused communication settings.

        Returns:
            Weighted hidden states with shape [padded_tokens, hidden], dense probabilities,
            no scaling metadata, expert counts with shape [experts], and a combine handle.
        """
        assert x.shape[0] == probs.shape[0] == target_tokens
        if compact:
            assert routing_map is None
            torch.testing.assert_close(topk_idx[:num_tokens], indices)
            assert topk_idx.shape[0] == target_tokens
            assert torch.all(topk_idx[num_tokens:] == -1)
        else:
            assert topk_idx is None
            assert routing_map.shape[0] == target_tokens
            assert not torch.any(routing_map[num_tokens:])
        assert not torch.any(probs[num_tokens:])
        return x * probs.sum(dim=1, keepdim=True), probs, None, torch.ones(8, dtype=torch.int64), object()

    monkeypatch.setattr(td, "hybrid_ep_dispatch", dispatch)
    monkeypatch.setattr(td, "hybrid_ep_combine", lambda x, **kwargs: x)
    prepared, _ = dispatcher.dispatch_preprocess2(hidden, num_tokens, probs, indices)
    output = hybrid_ep_manager.combine(hybrid_ep_manager.dispatch(prepared))
    weights = torch.arange(output.numel(), dtype=output.dtype).reshape_as(output)
    (output * weights).sum().backward()

    torch.testing.assert_close(output, hidden)
    torch.testing.assert_close(hidden.grad, weights)
    torch.testing.assert_close(probs.grad, (hidden.detach() * weights).sum(dim=1, keepdim=True).expand_as(probs))


@pytest.mark.parametrize("compact", [False, True])
def test_hybridep_preprocess_records_cuda_graph_sample(hybrid_ep_manager, monkeypatch, compact):
    """Both routing representations must call the graph-owned preprocessing module."""
    from nemo_automodel.components.cuda_graphs.partial import _PartialGraphEntry

    monkeypatch.setattr(hybrid_ep_manager, "permute_fusion", True)
    monkeypatch.setattr(
        "nemo_automodel.components.moe.megatron.token_dispatcher.fused_indices_to_multihot",
        lambda indices, probabilities, num_experts: hybrid_ep_manager._indices_to_multihot(indices, probabilities),
    )
    processor = _HybridEPMetadataProcessor(num_experts=8, permute_fusion=True, compact_routing=compact)
    dispatcher = object.__new__(MoEFlexTokenDispatcher)
    dispatcher.tp_size = 1
    dispatcher._comm_manager = hybrid_ep_manager
    dispatcher.config = SimpleNamespace(moe_hybridep_compact_routing=compact)
    dispatcher.hybridep_metadata_processor = processor
    entry = _PartialGraphEntry(name="test.moe_preprocess", target=processor)
    entry.start_recording()
    try:
        dispatcher.dispatch_preprocess2(torch.randn(2, 4), 2, torch.ones(2, 2), torch.tensor([[0, 1], [2, 3]]))
        entry.build_adapter()
        assert len(entry.captured_calls()) == 1
    finally:
        entry.close()


@pytest.mark.parametrize(
    "setting,value",
    [
        ("moe_hybridep_compact_routing", True),
        ("moe_hybridep_permute_fusion", True),
        ("moe_hybridep_num_sms_preprocessing", 12),
        ("moe_hybridep_num_blocks_permute", 16),
        ("moe_hybridep_num_blocks_unpermute", 16),
        ("moe_hybridep_capacity_factor", 1.5),
        ("moe_hybridep_equal_token_counts", True),
        ("moe_hybridep_recompute_cache", "combine"),
    ],
)
def test_shared_hybridep_manager_rejects_incompatible_settings(monkeypatch, setting, value):
    """A shared manager must not silently discard another dispatcher's settings."""
    monkeypatch.setattr(MoEFlexTokenDispatcher, "shared_hybridep_manager", None)
    monkeypatch.setattr("nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", Mock())
    config = TokenDispatcherConfig(moe_flex_dispatcher_backend="hybridep", num_moe_experts=8)
    group = Mock()
    group.size.return_value = 4
    first = MoEFlexTokenDispatcher(2, [0, 1], config, group)
    second = MoEFlexTokenDispatcher(2, [0, 1], config, group)
    assert first._comm_manager is second._comm_manager

    monkeypatch.setattr(config, setting, value)
    with pytest.raises(ValueError, match="identical routing, fusion, kernel tuning, and sync-free"):
        MoEFlexTokenDispatcher(2, [0, 1], config, group)


def test_shared_hybridep_manager_rejects_a_layer_with_a_different_expert_count(monkeypatch):
    """A shared manager is sized for one expert count; a differently sized layer must not reuse it."""
    monkeypatch.setattr(MoEFlexTokenDispatcher, "shared_hybridep_manager", None)
    monkeypatch.setattr("nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", Mock())
    group = Mock()
    group.size.return_value = 4
    small = TokenDispatcherConfig(moe_flex_dispatcher_backend="hybridep", num_moe_experts=8)
    large = TokenDispatcherConfig(moe_flex_dispatcher_backend="hybridep", num_moe_experts=16)
    MoEFlexTokenDispatcher(2, [0, 1], small, group)

    with pytest.raises(ValueError, match="dispatcher_share_token_dispatcher=False"):
        MoEFlexTokenDispatcher(4, [0, 1, 2, 3], large, group)


def test_unshared_hybridep_managers_accept_layers_with_different_expert_counts(monkeypatch):
    """Without sharing, each layer gets a manager built for its own expert count."""
    monkeypatch.setattr(MoEFlexTokenDispatcher, "shared_hybridep_manager", None)
    monkeypatch.setattr("nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", Mock())
    group = Mock()
    group.size.return_value = 4
    kwargs = dict(moe_flex_dispatcher_backend="hybridep", moe_share_token_dispatcher=False)
    small = MoEFlexTokenDispatcher(2, [0, 1], TokenDispatcherConfig(num_moe_experts=8, **kwargs), group)
    large = MoEFlexTokenDispatcher(4, [0, 1, 2, 3], TokenDispatcherConfig(num_moe_experts=16, **kwargs), group)

    assert (small._comm_manager.num_experts, large._comm_manager.num_experts) == (8, 16)
    assert (small._comm_manager.num_local_experts, large._comm_manager.num_local_experts) == (2, 4)


@pytest.mark.parametrize("share_token_dispatcher", [True, False])
def test_flex_dispatcher_forwards_max_tokens_per_rank_for_both_sharing_modes(monkeypatch, share_token_dispatcher):
    """The capacity hint must reach the HybridEP manager whether or not dispatchers are shared."""
    monkeypatch.setattr(MoEFlexTokenDispatcher, "shared_hybridep_manager", None)
    monkeypatch.setattr("nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", Mock())
    config = TokenDispatcherConfig(
        moe_flex_dispatcher_backend="hybridep",
        num_moe_experts=8,
        moe_share_token_dispatcher=share_token_dispatcher,
        moe_hybridep_max_tokens_per_rank=3072,
    )
    group = Mock()
    group.size.return_value = 4

    dispatcher = MoEFlexTokenDispatcher(2, [0, 1], config, group)

    assert dispatcher._comm_manager.moe_hybridep_max_tokens_per_rank == 3072
    if share_token_dispatcher:
        assert dispatcher._comm_manager is MoEFlexTokenDispatcher.shared_hybridep_manager
    else:
        assert MoEFlexTokenDispatcher.shared_hybridep_manager is None


@pytest.mark.parametrize("share_token_dispatcher", [True, False])
def test_flex_dispatcher_forwards_max_num_local_experts_for_both_sharing_modes(monkeypatch, share_token_dispatcher):
    """The model-wide maximum must reach the HybridEP manager whether or not dispatchers are shared."""
    monkeypatch.setattr(MoEFlexTokenDispatcher, "shared_hybridep_manager", None)
    monkeypatch.setattr("nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", Mock())
    config = TokenDispatcherConfig(
        moe_flex_dispatcher_backend="hybridep", num_moe_experts=8, moe_share_token_dispatcher=share_token_dispatcher
    )
    group = Mock()
    group.size.return_value = 4

    dispatcher = MoEFlexTokenDispatcher(2, [0, 1], config, group, max_num_local_experts=62)

    assert dispatcher._comm_manager.num_local_experts == 2
    assert dispatcher._comm_manager.max_num_local_experts == 62


@pytest.mark.parametrize("max_num_local_experts,expected", [(None, 30), (62, 62), (16, 30)])
def test_hybridep_manager_buffer_expert_count_is_never_below_its_own(max_num_local_experts, expected):
    """Without a model-wide maximum (or with a smaller one) the manager asks for its own expert count."""
    with patch("nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", new=lambda *a, **kw: None):
        manager = _HybridEPManager(
            group=None,
            num_local_experts=30,
            num_experts=240,
            router_topk=2,
            max_num_local_experts=max_num_local_experts,
        )

    assert manager.max_num_local_experts == expected


def test_hybridep_manager_forwards_max_num_local_experts_to_dispatch(monkeypatch):
    """The dispatch call carries the maximum, as it does ``max_tokens_per_rank``."""
    import nemo_automodel.components.moe.megatron.token_dispatcher as td

    with patch("nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", new=lambda *a, **kw: None):
        manager = _HybridEPManager(
            group=None, num_local_experts=2, num_experts=8, router_topk=2, max_num_local_experts=62
        )
    seen = []

    def fake_dispatch(x, routing_map, probs, num_permuted_tokens=None, **kwargs):
        seen.append((kwargs["num_local_experts"], kwargs["max_local_experts"]))
        token_rows = routing_map.nonzero(as_tuple=False)[:, 0]
        return x[token_rows], probs[routing_map], None, routing_map.sum(dim=0), "runtime-handle"

    monkeypatch.setattr(td, "hybrid_ep_dispatch", fake_dispatch)
    monkeypatch.setattr(td, "hybrid_ep_combine", lambda x, **kwargs: x.reshape(5, manager.router_topk, 4).sum(dim=1))
    manager.initialize_runtime(num_tokens=5, hidden_dim=4, dtype=torch.float32, device=torch.device("cpu"))

    assert seen == [(2, 62)]


class TestIndicesToMultihot:
    """Tests for _HybridEPManager._indices_to_multihot."""

    def test_basic(self, hybrid_ep_manager):
        """Basic topk=2 case with valid indices."""
        indices = torch.tensor([[0, 3], [1, 5]])
        probs = torch.tensor([[0.6, 0.4], [0.7, 0.3]])

        routing_map, multihot_probs = hybrid_ep_manager._indices_to_multihot(indices, probs)

        assert routing_map.shape == (2, 8)
        assert routing_map[0, 0] and routing_map[0, 3]
        assert routing_map[1, 1] and routing_map[1, 5]
        assert routing_map.sum() == 4

        assert multihot_probs[0, 0] == pytest.approx(0.6)
        assert multihot_probs[0, 3] == pytest.approx(0.4)
        assert multihot_probs[1, 1] == pytest.approx(0.7)
        assert multihot_probs[1, 5] == pytest.approx(0.3)

    def test_scoped_processor_matches_existing_probabilities(self, hybrid_ep_manager):
        indices = torch.tensor([[0, 3], [1, -1]])
        probs = torch.tensor([[0.6, 0.4], [0.7, 0.0]])
        processor = _HybridEPMetadataProcessor(num_experts=8, permute_fusion=False, compact_routing=True)

        _, expected = hybrid_ep_manager._indices_to_multihot(indices, probs)
        actual_indices, actual = processor(indices, probs)

        assert actual_indices is indices
        torch.testing.assert_close(actual, expected)

    def test_scoped_processor_preserves_dense_probability_gradients(self):
        indices = torch.tensor([[0, 3], [1, 5]])
        probs = torch.tensor([[0.6, 0.4], [0.7, 0.3]], requires_grad=True)
        processor = _HybridEPMetadataProcessor(num_experts=8, permute_fusion=False, compact_routing=True)

        _, dense_probs = processor(indices, probs)
        dense_weights = torch.arange(16, dtype=dense_probs.dtype).reshape(2, 8)
        (dense_probs * dense_weights).sum().backward()

        expected_grad = dense_weights.gather(1, indices)
        torch.testing.assert_close(probs.grad, expected_grad)

    def test_fused_configuration_preserves_dense_probability_gradients(self):
        indices = torch.tensor([[0, 3], [1, -1]])
        probs = torch.tensor([[0.6, 0.4], [0.7, 0.3]], requires_grad=True)
        processor = _HybridEPMetadataProcessor(num_experts=8, permute_fusion=True, compact_routing=True)

        _, dense_probs = processor(indices, probs)
        dense_weights = torch.arange(16, dtype=dense_probs.dtype).reshape(2, 8)
        (dense_probs * dense_weights).sum().backward()

        assert dense_probs.shape == (2, 8)
        torch.testing.assert_close(probs.grad, torch.tensor([[0.0, 3.0], [9.0, 0.0]]))

    def test_dispatch_passes_compact_indices_and_dense_probs(self, hybrid_ep_manager):
        token_indices = torch.tensor([[0, 3], [1, 5]])
        dense_probs = torch.zeros(2, 8)
        hidden = torch.randn(2, 4)
        hybrid_ep_manager.token_indices = token_indices
        hybrid_ep_manager.routing_map = None
        hybrid_ep_manager.token_probs = dense_probs
        dispatch = Mock(return_value=(hidden, dense_probs, None, torch.tensor([1, 1]), object()))

        with patch("nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", dispatch):
            actual = hybrid_ep_manager.dispatch(hidden)

        assert actual is hidden
        dispatch.assert_called_once()
        kwargs = dispatch.call_args.kwargs
        assert kwargs["topk_idx"] is token_indices
        assert kwargs["routing_map"] is None
        assert kwargs["probs"] is dense_probs
        assert kwargs["num_experts"] == 8

    def test_permute_fusion_is_forwarded_to_dispatch_and_combine(self, hybrid_ep_manager):
        manager = hybrid_ep_manager
        manager.moe_hybridep_permute_fusion = True
        hidden = torch.randn(2, 4)
        dense_probs = torch.zeros(2, 8)
        manager.token_indices = torch.tensor([[0, 3], [1, 5]])
        manager.routing_map = None
        manager.token_probs = dense_probs
        handle = object()
        dispatch = Mock(return_value=(hidden, dense_probs, None, torch.tensor([1, 1]), handle))
        combine = Mock(return_value=hidden)

        with (
            patch("nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", dispatch),
            patch("nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_combine", combine),
        ):
            manager.dispatch(hidden)
            manager.combine(hidden)

        assert dispatch.call_args.kwargs["fuse_permute"] is True
        assert combine.call_args.kwargs["fuse_permute"] is True

    def test_hybridep_constructor_tuning_is_forwarded(self, hybrid_ep_manager):
        manager = hybrid_ep_manager
        manager.moe_hybridep_num_sms_preprocessing = 132
        manager.moe_hybridep_num_blocks_permute = 112
        manager.moe_hybridep_num_blocks_unpermute = 111
        manager.token_indices = torch.tensor([[0, 3], [1, 5]])
        manager.routing_map = None
        manager.token_probs = torch.zeros(2, 8)
        dispatch = Mock(return_value=(torch.randn(2, 4), None, None, torch.tensor([1, 1]), object()))

        with patch("nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", dispatch):
            manager.dispatch(torch.randn(2, 4))

        kwargs = dispatch.call_args.kwargs
        assert kwargs["num_sms_preprocessing_api"] == 132
        assert kwargs["num_blocks_permute"] == 112
        assert kwargs["num_blocks_unpermute"] == 111

    @pytest.mark.parametrize("compact", [False, True])
    @pytest.mark.parametrize("etp", [2, 4])
    def test_etp_preserves_local_expert_ids_and_sums_probability_gradients(self, monkeypatch, compact, etp):
        monkeypatch.setattr("nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", Mock())
        group = Mock()
        group.size.return_value = 2 * etp
        config = TokenDispatcherConfig(
            moe_flex_dispatcher_backend="hybridep",
            moe_share_token_dispatcher=False,
            moe_permute_fusion=True,
            moe_hybridep_compact_routing=compact,
            num_moe_experts=4,
            moe_router_topk=2,
        )
        dispatcher = MoEFlexTokenDispatcher(2, [0, 1], config, group, etp_size=etp)
        probs = torch.tensor([[0.6, 0.4], [0.0, 1.0], [0.1, 0.9], [0.375, 0.125]], requires_grad=True)
        ids = torch.tensor([[0, 3], [0, -1], [-1, -1], [3, 3]], dtype=torch.int32)

        def check_saved(tensor: torch.Tensor) -> torch.Tensor:
            # Backward state must scale with selected slots, even when the dispatch map is dense.
            assert tensor.numel() <= ids.numel() * etp
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(check_saved, lambda tensor: tensor):
            _, dense = dispatcher.dispatch_preprocess2(torch.randn(4, 4), 4, probs, ids)

        # Each EP rank owns two experts, repeated in adjacent ETP ranks.
        left = torch.arange(0, 2 * etp, 2)
        right = left + 2 * etp + 1
        expected = torch.zeros(4, 4 * etp)
        expected[0, left] = 0.6
        expected[0, right] = 0.4
        expected[3, right] = 0.5
        torch.testing.assert_close(dense, expected)
        manager = dispatcher._comm_manager
        if compact:
            slots = torch.full((4, 2 * etp), -1, dtype=ids.dtype)
            slots[0] = torch.cat((left, right))
            slots[1, :etp] = left
            slots[3, :etp] = right
            torch.testing.assert_close(manager.token_indices, slots)
        else:
            routing_map = expected.bool()
            routing_map[1, left] = True
            torch.testing.assert_close(manager.routing_map, routing_map)
        dense.backward(torch.arange(1, 4 * etp + 1, dtype=dense.dtype).expand_as(dense))
        grad_left = (left + 1).sum()
        grad_right = (right + 1).sum()
        expected_grad = torch.tensor([[grad_left, grad_right], [grad_left, 0], [0, 0], [grad_right, grad_right]])
        torch.testing.assert_close(probs.grad, expected_grad.float())

    @pytest.mark.parametrize("compact", [False, True])
    def test_etp_widens_narrow_ids_before_shard_arithmetic(self, monkeypatch, compact):
        monkeypatch.setattr("nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", Mock())
        group = Mock()
        group.size.return_value = 16
        config = TokenDispatcherConfig(
            moe_flex_dispatcher_backend="hybridep",
            moe_share_token_dispatcher=False,
            moe_hybridep_compact_routing=compact,
            num_moe_experts=896,
            moe_router_topk=16,
        )
        dispatcher = MoEFlexTokenDispatcher(224, list(range(224)), config, group, etp_size=4)
        ids = torch.full((1, 16), -1, dtype=torch.int8)
        ids[0, :3] = torch.tensor([7, 7, 0])
        probs = torch.zeros(1, 16)
        probs[0, :2] = torch.tensor([0.75, 0.25])
        probs.requires_grad_()
        _, dense = dispatcher.dispatch_preprocess2(torch.zeros(1, 4), 1, probs, ids)
        shards = torch.tensor([7, 231, 455, 679])
        zero_weight_shards = shards - 7
        expected = torch.zeros_like(dense)
        expected[0, shards] = 1
        torch.testing.assert_close(dense, expected)
        if compact:
            wire = torch.full((1, 64), -1)
            wire[0, :4] = shards
            wire[0, 8:12] = zero_weight_shards
            torch.testing.assert_close(dispatcher._comm_manager.token_indices, wire)
        else:
            route = expected.bool()
            route[0, zero_weight_shards] = True
            torch.testing.assert_close(dispatcher._comm_manager.routing_map, route)
        dense.sum().backward()
        torch.testing.assert_close(probs.grad, (ids >= 0).float() * 4)

    def test_dispatch_preprocess_retains_compact_indices(self, hybrid_ep_manager):
        dispatcher = object.__new__(MoEFlexTokenDispatcher)
        dispatcher.tp_size = 1
        dispatcher._comm_manager = hybrid_ep_manager
        dispatcher.config = SimpleNamespace(moe_hybridep_compact_routing=True)
        dispatcher.hybridep_metadata_processor = _HybridEPMetadataProcessor(
            num_experts=8, permute_fusion=False, compact_routing=True
        )
        hidden = torch.randn(2, 4)
        token_indices = torch.tensor([[0, 3], [1, 5]])
        token_probs = torch.tensor([[0.6, 0.4], [0.7, 0.3]])

        actual_hidden, actual_probs = dispatcher.dispatch_preprocess2(hidden, 2, token_probs, token_indices)

        assert actual_hidden.data_ptr() == hidden.data_ptr()
        assert hybrid_ep_manager.token_indices is token_indices
        assert hybrid_ep_manager.routing_map is None
        assert actual_probs.shape == (2, 8)

    def test_dispatch_preprocess_uses_dense_routing_by_default(self, hybrid_ep_manager):
        dispatcher = object.__new__(MoEFlexTokenDispatcher)
        dispatcher.tp_size = 1
        dispatcher._comm_manager = hybrid_ep_manager
        dispatcher.config = SimpleNamespace(moe_hybridep_compact_routing=False)
        dispatcher.hybridep_metadata_processor = _HybridEPMetadataProcessor(num_experts=8, permute_fusion=False)
        hidden = torch.randn(2, 4)
        token_indices = torch.tensor([[0, 3], [1, 5]])
        token_probs = torch.tensor([[0.6, 0.4], [0.7, 0.3]])

        actual_hidden, actual_probs = dispatcher.dispatch_preprocess2(hidden, 2, token_probs, token_indices)

        assert actual_hidden.data_ptr() == hidden.data_ptr()
        assert hybrid_ep_manager.token_indices is None
        assert hybrid_ep_manager.routing_map.shape == (2, 8)
        assert actual_probs.shape == (2, 8)

    def test_topk_1(self, hybrid_ep_manager):
        """Each token routed to exactly one expert."""
        indices = torch.tensor([[2], [7]])
        probs = torch.tensor([[1.0], [1.0]])

        routing_map, multihot_probs = hybrid_ep_manager._indices_to_multihot(indices, probs)

        assert routing_map.sum() == 2
        assert routing_map[0, 2] and routing_map[1, 7]

    def test_all_minus_one(self, hybrid_ep_manager):
        """All indices are -1 (no valid routing)."""
        indices = torch.tensor([[-1, -1], [-1, -1]])
        probs = torch.tensor([[0.0, 0.0], [0.0, 0.0]])

        routing_map, multihot_probs = hybrid_ep_manager._indices_to_multihot(indices, probs)

        assert routing_map.sum() == 0
        assert multihot_probs.sum() == 0

    def test_partial_minus_one(self, hybrid_ep_manager):
        """Some indices are -1 (partial routing)."""
        indices = torch.tensor([[3, -1], [-1, 6]])
        probs = torch.tensor([[0.8, 0.0], [0.0, 0.5]])

        routing_map, multihot_probs = hybrid_ep_manager._indices_to_multihot(indices, probs)

        assert routing_map.sum() == 2
        assert routing_map[0, 3] and routing_map[1, 6]
        assert multihot_probs[0, 3] == pytest.approx(0.8)
        assert multihot_probs[1, 6] == pytest.approx(0.5)

    def test_single_token(self, hybrid_ep_manager):
        """Single token with multiple expert assignments."""
        indices = torch.tensor([[0, 7]])
        probs = torch.tensor([[0.5, 0.5]])

        routing_map, multihot_probs = hybrid_ep_manager._indices_to_multihot(indices, probs)

        assert routing_map.shape == (1, 8)
        assert routing_map.sum() == 2
        assert routing_map[0, 0] and routing_map[0, 7]


@pytest.mark.parametrize("enabled", [False, True])
def test_token_unpermutation_applies_async_setting_to_deepep_combine(enabled):
    dispatcher = object.__new__(MoEFlexTokenDispatcher)
    manager = object.__new__(_DeepepManager)
    manager.get_restored_hidden_states_by_experts = Mock(side_effect=lambda tensor: tensor)
    manager.combine = Mock(side_effect=lambda tensor, async_finish, allocate_on_comm_stream: tensor)
    dispatcher._comm_manager = manager
    dispatcher.config = SimpleNamespace(moe_deepep_async_dispatch=enabled)
    dispatcher.hidden_shape = (2, 4)
    hidden_states = torch.randn(2, 4)

    actual = dispatcher.token_unpermutation(hidden_states)

    torch.testing.assert_close(actual, hidden_states)
    manager.combine.assert_called_once_with(hidden_states, enabled, enabled)


class TestHybridEPTokenCountEqualization:
    """dispatch() must pad unequal per-rank token counts up to the EP-group max."""

    def _run(self, hybrid_ep_manager, monkeypatch, num_tokens, group_max):
        import nemo_automodel.components.moe.megatron.token_dispatcher as td

        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)

        def fake_all_reduce(tensor, op=None, group=None):
            tensor.fill_(group_max)

        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

        dispatched = {}

        def fake_dispatch(x, routing_map, probs, **kwargs):
            dispatched.update(x=x, routing_map=routing_map, probs=probs)
            return x, probs, None, routing_map.sum(dim=0), "handle"

        monkeypatch.setattr(td, "hybrid_ep_dispatch", fake_dispatch)
        monkeypatch.setattr(td, "hybrid_ep_combine", lambda x, **kwargs: dispatched["x"])

        hidden = torch.randn(num_tokens, 4)
        hybrid_ep_manager.routing_map = torch.ones(num_tokens, 8, dtype=torch.bool)
        hybrid_ep_manager.token_probs = torch.full((num_tokens, 8), 0.125)
        out = hybrid_ep_manager.dispatch(hidden)
        combined = hybrid_ep_manager.combine(out)
        return hidden, dispatched, combined

    def test_shorter_rank_pads_to_aligned_group_max_and_slices_back(self, hybrid_ep_manager, monkeypatch):
        # group max 5 rounds up to the 4-token kernel alignment -> 8.
        hidden, dispatched, combined = self._run(hybrid_ep_manager, monkeypatch, num_tokens=3, group_max=5)

        assert dispatched["x"].shape[0] == 8
        assert dispatched["routing_map"].shape[0] == 8
        assert dispatched["probs"].shape[0] == 8
        # Padded rows carry zero hidden state and route to no expert.
        assert torch.equal(dispatched["x"][3:], torch.zeros(5, 4))
        assert not dispatched["routing_map"][3:].any()
        assert not dispatched["probs"][3:].any()
        # combine() returns only this rank's real tokens.
        assert combined.shape[0] == 3
        assert torch.equal(combined, hidden)
        assert hybrid_ep_manager.num_unpadded_tokens is None

    def test_equal_unaligned_counts_pad_to_alignment(self, hybrid_ep_manager, monkeypatch):
        hidden, dispatched, combined = self._run(hybrid_ep_manager, monkeypatch, num_tokens=6, group_max=6)

        assert dispatched["x"].shape[0] == 8
        assert combined.shape[0] == 6
        assert torch.equal(combined, hidden)

    def test_equal_aligned_counts_do_not_pad(self, hybrid_ep_manager, monkeypatch):
        hidden, dispatched, combined = self._run(hybrid_ep_manager, monkeypatch, num_tokens=4, group_max=4)

        assert dispatched["x"].shape[0] == 4
        assert combined.shape[0] == 4
        assert torch.equal(combined, hidden)


class TestHybridEPStaticRoutingPadPin:
    """Under benchmark_static_routing the padded EP-group token count is computed once (one MAX all-reduce +
    host sync) and reused by every later dispatch; NEMO_STATIC_ROUTING_PAD_PIN=0 keeps the per-dispatch path."""

    def _manager(self, static_routing):
        with patch(
            "nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch",
            new=lambda *a, **kw: None,
        ):
            return _HybridEPManager(
                group=None, num_local_experts=2, num_experts=8, router_topk=2, benchmark_static_routing=static_routing
            )

    def _dispatch_n(self, manager, monkeypatch, num_tokens_seq, group_max, pin):
        import nemo_automodel.components.moe.megatron.token_dispatcher as td

        monkeypatch.setattr(td, "_STATIC_ROUTING_PAD_PIN", pin)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
        monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
        calls = []

        def fake_all_reduce(tensor, op=None, group=None):
            calls.append(int(tensor))
            tensor.fill_(group_max)

        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
        sizes = []

        def fake_dispatch(x, routing_map, probs, **kwargs):
            sizes.append(x.shape[0])
            return x, probs, None, routing_map.sum(dim=0), "handle"

        monkeypatch.setattr(td, "hybrid_ep_dispatch", fake_dispatch)
        for n in num_tokens_seq:
            manager.routing_map = torch.ones(n, 8, dtype=torch.bool)
            manager.token_probs = torch.full((n, 8), 0.125)
            manager.dispatch(torch.randn(n, 4))
        return calls, sizes

    def test_static_routing_all_reduces_once_and_reuses_the_padded_size(self, monkeypatch):
        m = self._manager(static_routing=True)
        calls, sizes = self._dispatch_n(m, monkeypatch, [6, 6, 6], group_max=6, pin=True)
        assert calls == [6], "only the first dispatch pays the EP-group max all-reduce"
        assert sizes == [8, 8, 8] and m._static_target_tokens == 8

    def test_pin_env_off_keeps_the_per_dispatch_all_reduce(self, monkeypatch):
        m = self._manager(static_routing=True)
        calls, sizes = self._dispatch_n(m, monkeypatch, [6, 6, 6], group_max=6, pin=False)
        assert calls == [6, 6, 6] and sizes == [8, 8, 8] and m._static_target_tokens is None

    def test_dynamic_routing_never_pins(self, monkeypatch):
        m = self._manager(static_routing=False)
        calls, _ = self._dispatch_n(m, monkeypatch, [6, 6], group_max=6, pin=True)
        assert calls == [6, 6] and m._static_target_tokens is None

    def test_pinned_size_smaller_than_a_later_batch_falls_back_to_the_all_reduce(self, monkeypatch):
        m = self._manager(static_routing=True)
        calls, sizes = self._dispatch_n(m, monkeypatch, [4, 12], group_max=12, pin=True)
        # first call: group max 12 -> pin 12; second call fits -> no all-reduce. Then a larger batch re-derives.
        assert calls == [4] and sizes == [12, 12]
        calls2, sizes2 = self._dispatch_n(m, monkeypatch, [16], group_max=16, pin=True)
        assert calls2 == [16] and sizes2 == [16] and m._static_target_tokens == 16


class TestHybridEPCapacityMode:
    """BackendConfig.dispatcher_capacity_factor: one blocking calibration dispatch, then every dispatch passes
    the calibrated capacity as num_permuted_tokens (non-blocking) and guards HybridEP's overflow flag."""

    def _run(self, monkeypatch, factor, num_tokens_seq, tpe_rows, overflow=0, static=False):
        import nemo_automodel.components.moe.megatron.token_dispatcher as td

        with patch(
            "nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", new=lambda *a, **kw: None
        ):
            m = _HybridEPManager(
                group=None,
                num_local_experts=2,
                num_experts=8,
                router_topk=2,
                benchmark_static_routing=static,
                moe_hybridep_capacity_factor=factor,
            )
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
        passed, asserts = [], []

        def fake_dispatch(x, routing_map, probs, num_permuted_tokens=None, **kwargs):
            passed.append(num_permuted_tokens)
            # blocking mode returns host-side counts; non-blocking returns device-side (cpu stands in) counts
            tpe = torch.tensor(tpe_rows, dtype=torch.int64)
            # DeepEP 10d4dd7 layout: slot 10 is num_of_valid_tokens (a Python int), the overflow flag is last
            handle = tuple([None] * 10 + [int(tpe.sum()), torch.tensor(overflow)])
            rows = int(tpe.sum()) if num_permuted_tokens is None else int(num_permuted_tokens)
            return x.new_zeros(rows, x.shape[1]), probs, None, tpe, handle

        monkeypatch.setattr(td, "hybrid_ep_dispatch", fake_dispatch)
        monkeypatch.setattr(torch, "_assert_async", lambda cond, msg="": asserts.append((bool(cond), msg)))
        for n in num_tokens_seq:
            m.routing_map = torch.ones(n, 8, dtype=torch.bool)
            m.token_probs = torch.full((n, 8), 0.125)
            m.dispatch(torch.randn(n, 4))
        return m, passed, asserts

    def test_first_dispatch_calibrates_then_passes_the_capacity(self, monkeypatch):
        m, passed, asserts = self._run(monkeypatch, 1.5, [8, 8, 8], tpe_rows=[5, 5])  # 10 rows x 1.5 = 15 -> aligned 16
        assert passed == [None, 16, 16]
        assert m._hybridep_capacity == 16 and m.num_permuted_tokens == 16
        assert asserts and all(ok for ok, _ in asserts), "overflow guard checked on every capacity dispatch"

    def test_calibration_dispatch_keeps_the_exact_count_for_its_combine(self, monkeypatch):
        m, passed, _ = self._run(monkeypatch, 2.0, [8], tpe_rows=[5, 5])
        assert passed == [None] and m.num_permuted_tokens == 10 and m._hybridep_capacity == 20

    def test_overflow_flag_trips_the_guard(self, monkeypatch):
        _, _, asserts = self._run(monkeypatch, 1.5, [8, 8], tpe_rows=[5, 5], overflow=1)
        assert asserts and asserts[-1][0] is False and "capacity" in asserts[-1][1]

    def test_static_routing_with_the_factor_is_rejected(self, monkeypatch):
        """BackendConfig refuses the pairing; the manager refuses it too when built directly."""
        with pytest.raises(ValueError, match="cannot be combined with benchmark_static_routing"):
            self._run(monkeypatch, 1.5, [8, 8], tpe_rows=[5, 5], static=True)

    def test_capacity_rounds_up_not_down(self, monkeypatch):
        """10 rows x 1.25 = 12.5 -> ceil 13 -> aligned 16; floor would give 12 and no alignment step."""
        m, passed, _ = self._run(monkeypatch, 1.25, [8, 8], tpe_rows=[5, 5])
        assert m._hybridep_capacity == 16 and passed == [None, 16]

    def test_capacity_is_the_ep_group_maximum(self, monkeypatch):
        """Every rank must allocate the same buffers: the local capacity goes through an EP-group MAX."""
        with patch(
            "nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", new=lambda *a, **kw: None
        ):
            m = _HybridEPManager(
                group=None, num_local_experts=2, num_experts=8, router_topk=2, moe_hybridep_capacity_factor=1.5
            )
        reduced = []

        def fake_all_reduce(tensor, op=None, group=None):
            reduced.append((int(tensor), op))
            tensor.fill_(40)  # another rank calibrated a larger capacity

        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
        monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
        m._calibrate_hybridep_capacity(torch.tensor([5, 5]), torch.device("cpu"))
        assert reduced == [(16, torch.distributed.ReduceOp.MAX)]
        assert m._hybridep_capacity == 40 and m.num_permuted_tokens == 10

    def test_overflow_guard_refuses_an_unexpected_handle_layout(self):
        """A handle that does not end with the overflow_flag tensor is an error, never a silent no-op."""
        from nemo_automodel.components.moe.megatron.token_dispatcher import _assert_no_hybridep_overflow

        with pytest.raises(RuntimeError, match="does not end with the overflow_flag tensor"):
            _assert_no_hybridep_overflow(("layout", 12), capacity=16)
        with pytest.raises(RuntimeError, match="does not end with the overflow_flag tensor"):
            _assert_no_hybridep_overflow(None, capacity=16)

    def test_no_factor_keeps_the_blocking_path(self, monkeypatch):
        m, passed, asserts = self._run(monkeypatch, None, [8, 8], tpe_rows=[5, 5])
        assert passed == [None, None] and asserts == []


class TestHybridEPEqualTokenCounts:
    """BackendConfig.dispatcher_equal_token_counts: the pad size is the aligned local row count, with no
    EP-group all-reduce and no host sync; unset keeps the per-dispatch MAX all-reduce."""

    def _run(self, monkeypatch, equal, num_tokens_seq, group_max):
        import nemo_automodel.components.moe.megatron.token_dispatcher as td

        with patch(
            "nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", new=lambda *a, **kw: None
        ):
            m = _HybridEPManager(
                group=None,
                num_local_experts=2,
                num_experts=8,
                router_topk=2,
                benchmark_static_routing=False,
                moe_hybridep_equal_token_counts=equal,
            )
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
        monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
        calls, sizes = [], []

        def fake_all_reduce(tensor, op=None, group=None):
            calls.append(int(tensor))
            tensor.fill_(group_max)

        def fake_dispatch(x, routing_map, probs, **kwargs):
            sizes.append(x.shape[0])
            return x, probs, None, routing_map.sum(dim=0), "handle"

        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
        monkeypatch.setattr(td, "hybrid_ep_dispatch", fake_dispatch)
        for n in num_tokens_seq:
            m.routing_map = torch.ones(n, 8, dtype=torch.bool)
            m.token_probs = torch.full((n, 8), 0.125)
            m.dispatch(torch.randn(n, 4))
        return calls, sizes

    def test_equal_counts_skip_the_collective_and_only_align(self, monkeypatch):
        calls, sizes = self._run(monkeypatch, True, [6, 8, 9], group_max=99)
        assert calls == [] and sizes == [8, 8, 12]

    def test_default_keeps_the_per_dispatch_all_reduce(self, monkeypatch):
        calls, sizes = self._run(monkeypatch, False, [6, 6], group_max=6)
        assert calls == [6, 6] and sizes == [8, 8]


class TestDispatchStateRelease:
    """combine() must drop the dispatch's tensors so nothing outlives the step (issue #4401)."""

    HIDDEN = 4
    TOKENS = 6

    @staticmethod
    def _fake_hybridep_kernels(monkeypatch):
        """Install autograd-connected stand-ins for the HybridEP dispatch/combine kernels.

        The fake dispatch keeps every row in place and returns probabilities with shape
        [tokens * router_topk] derived from the dense [tokens, experts] probabilities, so the
        returned ``dispatched_probs`` carries a ``grad_fn`` exactly like the real kernel's.
        """
        import nemo_automodel.components.moe.megatron.token_dispatcher as td

        def fake_dispatch(x, topk_idx, routing_map, probs, **kwargs):
            topk = int(routing_map[0].sum())
            dispatched_probs = probs[routing_map]
            return x.repeat_interleave(topk, dim=0), dispatched_probs, None, routing_map.sum(dim=0), "handle"

        def fake_combine(x, **kwargs):
            return x.reshape(-1, 2, x.shape[-1]).sum(dim=1)

        monkeypatch.setattr(td, "hybrid_ep_dispatch", fake_dispatch)
        monkeypatch.setattr(td, "hybrid_ep_combine", fake_combine)

    @staticmethod
    def _deepep_manager():
        """Build a _DeepepManager whose fused kernels keep tokens in place and track gradients."""

        def fake_dispatch(x, token_indices, token_probs, num_experts, group, **kwargs):
            tokens_per_expert = torch.bincount(token_indices.reshape(-1), minlength=num_experts)
            return x * 2, token_indices, token_probs, tokens_per_expert, "handle"

        return _DeepepManager(
            group=None,
            router_topk=2,
            num_experts=4,
            num_local_experts=4,
            _dispatch_fn=fake_dispatch,
            _combine_fn=lambda x, group, handle, **kwargs: (x * 3, None),
        )

    def _probs(self, num_experts, requires_grad=True):
        """Return dense routing probabilities [TOKENS, num_experts] with two experts per token."""
        probs = torch.zeros(self.TOKENS, num_experts)
        probs[:, 0] = 0.75
        probs[:, 1] = 0.25
        return probs.requires_grad_(requires_grad)

    def test_hybridep_combine_releases_dispatch_state_and_keeps_persistent_tuning(self, hybrid_ep_manager, monkeypatch):
        self._fake_hybridep_kernels(monkeypatch)
        hybrid_ep_manager.pad_multiple = 16
        hybrid_ep_manager._hybridep_capacity = 32
        hybrid_ep_manager._static_target_tokens = 64
        hidden = torch.randn(self.TOKENS, self.HIDDEN, requires_grad=True)

        hybrid_ep_manager.setup_metadata(self._probs(8) > 0, self._probs(8))
        dispatched = hybrid_ep_manager.dispatch(hidden)
        assert hybrid_ep_manager.token_probs is None, "dispatch() consumed the routing probabilities"
        assert hybrid_ep_manager.routing_map is None
        _, dispatched_probs = hybrid_ep_manager.get_permuted_hidden_states_by_experts(dispatched)
        assert dispatched_probs.grad_fn is not None
        assert hybrid_ep_manager.dispatched_probs is None, "the probabilities were handed to the experts"
        combined = hybrid_ep_manager.combine(dispatched * dispatched_probs[:, None])

        torch.testing.assert_close(combined, hidden)
        for name in ("handle", "num_permuted_tokens", "num_unpadded_tokens", "token_probs", "token_indices"):
            assert getattr(hybrid_ep_manager, name) is None, name
        for name in ("routing_map", "tokens_per_expert", "dispatched_probs"):
            assert getattr(hybrid_ep_manager, name) is None, name
        assert hybrid_ep_manager.pad_multiple == 16
        assert hybrid_ep_manager._hybridep_capacity == 32
        assert hybrid_ep_manager._static_target_tokens == 64

    def test_deepep_combine_releases_dispatch_state(self):
        manager = self._deepep_manager()
        hidden = torch.randn(self.TOKENS, self.HIDDEN, requires_grad=True)

        manager.setup_metadata(self.TOKENS, self._probs(4))
        dispatched = manager.dispatch(hidden)
        assert manager.token_probs is None and manager.token_indices is None
        assert manager.dispatched_probs.grad_fn is not None
        permuted, permuted_probs = manager.get_permuted_hidden_states_by_experts(dispatched)
        assert permuted_probs.grad_fn is not None
        assert manager.dispatched_probs is None and manager.dispatched_indices is None
        assert manager.reversed_mapping_for_combine is not None
        restored = manager.get_restored_hidden_states_by_experts(permuted)
        combined = manager.combine(restored)

        assert combined.shape == hidden.shape
        for name in (
            "handle",
            "token_indices",
            "token_probs",
            "tokens_per_expert",
            "dispatched_indices",
            "dispatched_probs",
            "dispatched_routing_map",
            "reversed_mapping_for_combine",
            "hidden_shape_before_permute",
        ):
            assert getattr(manager, name) is None, name
        # Released state does not break the next dispatch.
        manager.setup_metadata(self.TOKENS, self._probs(4))
        permuted, permuted_probs = manager.get_permuted_hidden_states_by_experts(manager.dispatch(hidden))
        assert permuted.shape == (self.TOKENS * manager.router_topk, self.HIDDEN)
        assert permuted_probs.grad_fn is not None

    @staticmethod
    def _saved_data_ptrs(tensors) -> set[int]:
        """Return the data pointers of every tensor saved by the autograd graphs behind ``tensors``.

        Args:
            tensors: Iterable of tensors (``None`` entries are skipped) whose ``grad_fn`` graphs are walked.

        Returns:
            Set of ``data_ptr()`` values of the saved tensors reachable from those graphs.
        """
        pointers: set[int] = set()
        seen: set[int] = set()
        stack = [tensor.grad_fn for tensor in tensors if torch.is_tensor(tensor) and tensor.grad_fn is not None]
        while stack:
            node = stack.pop()
            if node is None or id(node) in seen:
                continue
            seen.add(id(node))
            for name in dir(node):
                if name.startswith("_saved_"):
                    value = getattr(node, name)
                    if torch.is_tensor(value):
                        pointers.add(value.data_ptr())
            stack.extend(next_node for next_node, _ in node.next_functions)
        return pointers

    @pytest.mark.parametrize("backend", ["hybridep", "deepep"])
    def test_combine_leaves_no_reference_into_the_checkpoint_recompute(self, hybrid_ep_manager, monkeypatch, backend):
        """After backward under non-reentrant checkpointing the manager must not reach recomputed activations."""
        from torch.utils.checkpoint import checkpoint

        if backend == "hybridep":
            self._fake_hybridep_kernels(monkeypatch)
            manager = hybrid_ep_manager
            num_experts = 8
        else:
            manager = self._deepep_manager()
            num_experts = 4
        router = torch.nn.Linear(self.HIDDEN, num_experts)
        weight = torch.nn.Parameter(torch.randn(self.HIDDEN, self.HIDDEN))
        activation_ptrs: list[int] = []

        def moe_block(x: torch.Tensor) -> torch.Tensor:
            """Route ``x`` [TOKENS, HIDDEN] through the fake kernels and return [TOKENS, HIDDEN]."""
            pre = torch.relu(x @ weight)  # saved for backward, so recomputed under checkpointing
            activation_ptrs.append(pre.data_ptr())
            probs = torch.softmax(router(pre), dim=-1)
            if backend == "hybridep":
                routing_map = torch.zeros_like(probs, dtype=torch.bool)
                routing_map[:, :2] = True
                manager.setup_metadata(routing_map, probs * routing_map)
                dispatched, dispatched_probs = manager.get_permuted_hidden_states_by_experts(manager.dispatch(pre))
                return manager.combine(dispatched * dispatched_probs[:, None])
            manager.setup_metadata(self.TOKENS, probs)
            permuted, permuted_probs = manager.get_permuted_hidden_states_by_experts(manager.dispatch(pre))
            return manager.combine(manager.get_restored_hidden_states_by_experts(permuted * permuted_probs[:, None]))

        x = torch.randn(self.TOKENS, self.HIDDEN, requires_grad=True)
        out = checkpoint(moe_block, x, use_reentrant=False)
        out.sum().backward()
        del out

        assert len(activation_ptrs) == 2, "forward and recompute should each run the block once"
        assert router.weight.grad is not None and x.grad is not None
        # Early-stopped recompute may legitimately leave non-autograd bookkeeping (counts, handle)
        # behind, but nothing may still point into the recompute graph.
        leftovers = {name: value for name, value in vars(manager).items() if torch.is_tensor(value)}
        graph_connected = [name for name, value in leftovers.items() if value.grad_fn is not None]
        assert graph_connected == [], graph_connected
        assert activation_ptrs[1] not in self._saved_data_ptrs(leftovers.values())


class TestHybridEPMaxTokensPerRank:
    def test_manager_forwards_max_tokens_per_rank_to_dispatch(self, monkeypatch):
        import nemo_automodel.components.moe.megatron.token_dispatcher as td

        with patch(
            "nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", new=lambda *a, **kw: None
        ):
            manager = _HybridEPManager(
                group=None, num_local_experts=2, num_experts=8, router_topk=2, moe_hybridep_max_tokens_per_rank=3072
            )
        seen = []

        def fake_dispatch(x, routing_map, probs, num_permuted_tokens=None, **kwargs):
            seen.append(kwargs.get("max_tokens_per_rank"))
            token_rows = routing_map.nonzero(as_tuple=False)[:, 0]
            return x[token_rows], probs[routing_map], None, routing_map.sum(dim=0), "runtime-handle"

        monkeypatch.setattr(td, "hybrid_ep_dispatch", fake_dispatch)
        monkeypatch.setattr(
            td, "hybrid_ep_combine", lambda x, **kwargs: x.reshape(5, manager.router_topk, 4).sum(dim=1)
        )
        manager.initialize_runtime(num_tokens=5, hidden_dim=4, dtype=torch.float32, device=torch.device("cpu"))

        assert seen == [3072]

    def test_default_is_none_and_non_positive_is_rejected(self):
        with patch(
            "nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", new=lambda *a, **kw: None
        ):
            manager = _HybridEPManager(group=None, num_local_experts=2, num_experts=8, router_topk=2)
            assert manager.moe_hybridep_max_tokens_per_rank is None
            with pytest.raises(ValueError, match="must be positive"):
                _HybridEPManager(
                    group=None, num_local_experts=2, num_experts=8, router_topk=2, moe_hybridep_max_tokens_per_rank=0
                )


@pytest.mark.cpu_only
@pytest.mark.parametrize("checkpointed", [False, True])
def test_hybridep_first_capacity_dispatch_backward(
    hybrid_ep_manager: _HybridEPManager, monkeypatch: pytest.MonkeyPatch, checkpointed: bool
) -> None:
    """First capacity dispatch must support selective recompute as well as eager backward."""
    manager = hybrid_ep_manager
    manager.hybridep_capacity_factor = 1.0
    values = torch.linspace(-1.0, 1.0, 32, dtype=torch.float64).reshape(8, 4).requires_grad_()
    probabilities = torch.full((8, 8), 0.125)
    handle = tuple([None] * 10 + [8, torch.tensor(0)])
    transport = Mock(return_value=(values, probabilities, None, torch.tensor([4, 4]), handle))
    monkeypatch.setattr("nemo_automodel.components.moe.megatron.token_dispatcher.hybrid_ep_dispatch", transport)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    def dispatch_and_activate(hidden_states: torch.Tensor) -> torch.Tensor:
        """Dispatch identity transport rows and apply an activation that needs recompute.

        Args:
            hidden_states: Tensor of shape [tokens, hidden].

        Returns:
            Activated dispatched rows of shape [tokens, hidden].
        """
        manager.routing_map = torch.ones(8, 8, dtype=torch.bool)
        manager.token_probs = probabilities
        return manager.dispatch(hidden_states).sin()

    if checkpointed:
        context_fn = partial(create_selective_checkpoint_contexts, [torch.ops.aten.eq.Scalar])
        result = checkpoint(dispatch_and_activate, values, use_reentrant=False, context_fn=context_fn)
    else:
        result = dispatch_and_activate(values)
    result.sum().backward()

    torch.testing.assert_close(result, values.detach().sin(), rtol=0, atol=0)
    torch.testing.assert_close(values.grad, values.detach().cos(), rtol=0, atol=0)
    assert manager._hybridep_capacity == 8
    assert transport.call_count == (2 if checkpointed else 1)
