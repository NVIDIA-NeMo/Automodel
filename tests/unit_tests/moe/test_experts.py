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

import gc
import importlib.util
import sys
import weakref
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from nemo_automodel.components.distributed.activation_checkpointing import make_selective_checkpoint_context_fn

HAVE_TE = importlib.util.find_spec("transformer_engine") is not None
HAVE_CUDA = torch.cuda.is_available()
SKIP_TE_TESTS = not (HAVE_TE and HAVE_CUDA)


def _grouped_mm_available() -> bool:
    """``torch._grouped_mm`` runs on CUDA, and on CPU only where torch ships the CPU kernel."""
    if torch.cuda.is_available():
        return True
    try:
        torch._grouped_mm(
            torch.ones(16, 16, dtype=torch.bfloat16),
            torch.ones(1, 16, 16, dtype=torch.bfloat16),
            torch.tensor([16], dtype=torch.int32),
        )
    except (RuntimeError, NotImplementedError):
        return False
    return True


requires_grouped_mm = pytest.mark.skipif(
    not _grouped_mm_available(), reason="torch._grouped_mm needs CUDA or a torch with its CPU kernel"
)

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe import eplb_deepep as lb
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.experts import (
    GroupedExperts,
    GroupedExpertsDeepEP,
    _apply_bias,
    _checkpointed_chunked_expert_mlp,
    _DeterministicBiasRepeatInterleave,
    _permute_tokens_for_grouped_mm,
    _stabilize_empty_routing_probs_dtype,
    _torch_mm_experts_fwd,
    get_expert_activation_for_deepep,
    is_gated_activation,
    swiglu_clamped_deepep,
)

# Over the default 5s budget on purpose: this module launches a fresh interpreter, which re-imports torch from scratch.
# Shrink the work or the process count before raising this further.
pytestmark = pytest.mark.timeout(70)


@pytest.fixture
def device():
    if torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return torch.device("cpu")


@pytest.fixture
def moe_config():
    return MoEConfig(
        n_routed_experts=8,
        n_shared_experts=2,
        n_activated_experts=2,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.1,
        aux_loss_coeff=0.01,
        score_func="softmax",
        route_scale=1.0,
        dim=128,
        inter_dim=256,
        moe_inter_dim=256,
        norm_topk_prob=False,
        router_bias=False,
        expert_bias=False,
        expert_activation="swiglu",
        activation_alpha=1.702,
        activation_limit=7.0,
        dtype=torch.bfloat16,
    )


@pytest.mark.parametrize(
    "expert_type, capable, installed, expected",
    [
        (GroupedExperts, True, True, 5000.0),
        (GroupedExpertsDeepEP, True, True, 5000.0),
        (GroupedExperts, False, True, 2500.0),
        (GroupedExperts, True, False, 2500.0),
        (None, True, True, 2500.0),
        ("deepep_lora", True, True, 2500.0),
    ],
)
def test_mfu_tracks_native_mxfp8_expert_dispatch(moe_config, monkeypatch, expert_type, capable, installed, expected):
    from nemo_automodel.components.moe import mxfp8
    from nemo_automodel.recipes.base_recipe import BaseRecipe

    backend = BackendConfig(experts="torch_mm_mxfp8", dispatcher="torch")
    model = torch.nn.Sequential(torch.nn.Linear(8, 8, dtype=torch.bfloat16))
    model.config = SimpleNamespace(model_type="llama")
    model.backend = backend
    if expert_type == "deepep_lora":
        from nemo_automodel.components._peft.lora_experts import GroupedExpertsDeepEPLoRA

        experts = GroupedExpertsDeepEP(moe_config, backend=backend)
        model.add_module("experts", GroupedExpertsDeepEPLoRA(experts))
    elif expert_type is not None:
        model.add_module("experts", expert_type(moe_config, backend=backend))

    # Isolate the hardware and torchao availability probes used by expert dispatch.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10 if capable else 9, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "NVIDIA GB200")
    monkeypatch.setattr(mxfp8, "_resolve_mxfp8_grouped_mm", lambda: torch._grouped_mm if installed else None)
    recipe = SimpleNamespace(
        cfg={},
        distributed_config=None,
        moe_parallel_config=None,
        mesh_context=SimpleNamespace(device_mesh=None, ep_size=1),
    )
    assert BaseRecipe._setup_mfu(recipe, model).reference_mfu == expected


class TestActivationFunctions:
    """Test activation functions used in MoE layers."""

    def test_get_expert_activation_for_deepep_swiglu(self, moe_config):
        """Test getting swiglu activation for DeepEP."""
        moe_config.expert_activation = "swiglu"

        with patch("nemo_automodel.components.moe.experts.weighted_bias_swiglu_impl") as mock_swiglu:
            activation_fn = get_expert_activation_for_deepep(moe_config)
            assert activation_fn == mock_swiglu

    def test_get_expert_activation_for_deepep_swiglu_default_uses_fused(self, moe_config):
        """``swiglu_limit == 0`` (default) keeps the fast fused ``weighted_bias_swiglu_impl`` path."""
        moe_config.expert_activation = "swiglu"
        moe_config.swiglu_limit = 0.0

        with patch("nemo_automodel.components.moe.experts.weighted_bias_swiglu_impl") as mock_swiglu:
            assert get_expert_activation_for_deepep(moe_config) is mock_swiglu

    def test_get_expert_activation_for_deepep_swiglu_with_limit_uses_clamped(self, moe_config):
        """``swiglu_limit > 0`` dispatches to the clamped FP32 variant for DSV4."""
        from functools import partial

        moe_config.expert_activation = "swiglu"
        moe_config.swiglu_limit = 7.0

        activation_fn = get_expert_activation_for_deepep(moe_config)

        # Should be a functools.partial wrapping swiglu_clamped_deepep with limit=7.0
        assert isinstance(activation_fn, partial)
        assert activation_fn.func is swiglu_clamped_deepep
        assert activation_fn.keywords == {"limit": 7.0, "clamp_after_activation": False}

    def test_get_expert_activation_for_deepep_swiglu_negative_limit_uses_fused(self, moe_config):
        """A non-positive ``swiglu_limit`` (e.g. 0.0 or negative) falls back to the fused path."""
        moe_config.expert_activation = "swiglu"
        moe_config.swiglu_limit = -1.0

        with patch("nemo_automodel.components.moe.experts.weighted_bias_swiglu_impl") as mock_swiglu:
            assert get_expert_activation_for_deepep(moe_config) is mock_swiglu


class TestSwigluClampedDeepEP:
    """Tests for the DSV4-style clamped FP32 SwiGLU activation."""

    def _eager_reference(self, x, permuted_probs, limit):
        """Reference implementation matching the DSV4 official Expert.forward."""
        gate, up = torch.chunk(x, 2, dim=-1)
        gate = gate.float().clamp(max=limit)
        up = up.float().clamp(min=-limit, max=limit)
        inter = torch.nn.functional.silu(gate) * up
        return (inter * permuted_probs).to(x.dtype)

    def test_output_shape_and_dtype(self):
        """Output should have shape ``[..., inter_dim]`` and the input's dtype."""
        torch.manual_seed(0)
        n_tokens = 4
        inter_dim = 8
        # x: [n_tokens, 2*inter_dim]
        x = torch.randn(n_tokens, 2 * inter_dim, dtype=torch.float32)
        probs = torch.rand(n_tokens, 1, dtype=torch.float32)

        out = swiglu_clamped_deepep(x, probs, limit=2.0)

        assert out.shape == (n_tokens, inter_dim)
        assert out.dtype == x.dtype

    @pytest.mark.parametrize("limit", [0.5, 2.0, 7.0])
    def test_matches_eager_reference_fp32(self, limit):
        """Compiled output must match an eager FP32 reference within tight tolerance."""
        torch.manual_seed(42)
        n_tokens = 8
        inter_dim = 16
        x = torch.randn(n_tokens, 2 * inter_dim, dtype=torch.float32) * 5.0  # exercise clamping
        probs = torch.rand(n_tokens, 1, dtype=torch.float32)

        try:
            out = swiglu_clamped_deepep(x, probs, limit=limit)
        except Exception as exc:  # pragma: no cover
            pytest.skip(f"torch.compile path unavailable on this host: {exc}")

        ref = self._eager_reference(x, probs, limit)
        torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)

    def test_clamping_caps_gate_above_limit(self):
        """When gate >> limit, silu(gate) saturates near gate≈limit (gate.clamp(max=limit))."""
        n_tokens = 2
        inter_dim = 4
        limit = 1.0
        # gate: very large positive => clamped at limit; up: modest (within range).
        gate = torch.full((n_tokens, inter_dim), 50.0, dtype=torch.float32)
        up = torch.full((n_tokens, inter_dim), 0.5, dtype=torch.float32)
        x = torch.cat([gate, up], dim=-1)
        probs = torch.ones(n_tokens, 1, dtype=torch.float32)

        try:
            out = swiglu_clamped_deepep(x, probs, limit=limit)
        except Exception as exc:  # pragma: no cover
            pytest.skip(f"torch.compile path unavailable on this host: {exc}")

        ref = self._eager_reference(x, probs, limit)
        # silu(1.0) * 0.5 ≈ 0.7311 * 0.5 ≈ 0.3655
        expected = torch.full_like(out, torch.nn.functional.silu(torch.tensor(limit)).item() * 0.5)
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)

    def test_clamping_caps_up_outside_range(self):
        """``up`` is clamped symmetrically to [-limit, limit]."""
        n_tokens = 2
        inter_dim = 4
        limit = 1.0
        gate = torch.zeros((n_tokens, inter_dim), dtype=torch.float32)  # silu(0) = 0
        up = torch.full((n_tokens, inter_dim), -100.0, dtype=torch.float32)  # clamps to -1.0
        x = torch.cat([gate, up], dim=-1)
        probs = torch.ones(n_tokens, 1, dtype=torch.float32)

        try:
            out = swiglu_clamped_deepep(x, probs, limit=limit)
        except Exception as exc:  # pragma: no cover
            pytest.skip(f"torch.compile path unavailable on this host: {exc}")

        # silu(0) * (-1.0) = 0
        torch.testing.assert_close(out, torch.zeros_like(out), atol=0, rtol=0)

    def test_dtype_roundtrip_bf16(self):
        """Output dtype must equal input dtype (bf16 in, bf16 out)."""
        torch.manual_seed(0)
        x = torch.randn(2, 8, dtype=torch.bfloat16)
        probs = torch.rand(2, 1, dtype=torch.bfloat16)

        try:
            out = swiglu_clamped_deepep(x, probs, limit=4.0)
        except Exception as exc:  # pragma: no cover
            pytest.skip(f"torch.compile path unavailable on this host: {exc}")

        assert out.dtype == torch.bfloat16
        assert out.shape == (2, 4)


class TestGroupedExpertsRouteWeightAfterDown:
    """Tests for Kimi-style expert output weighting."""

    def _tiny_config(self, *, apply_router_weight_after_down: bool = True, expert_activation: str = "swiglu"):
        return MoEConfig(
            n_routed_experts=2,
            n_shared_experts=0,
            n_activated_experts=2,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=True,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="sigmoid",
            route_scale=1.0,
            dim=2,
            inter_dim=4,
            moe_inter_dim=2,
            norm_topk_prob=False,
            router_bias=False,
            expert_bias=True,
            expert_activation=expert_activation,
            apply_router_weight_after_down=apply_router_weight_after_down,
            dtype=torch.float32,
        )

    def test_loop_matches_reference_weight_after_down_projection(self):
        config = self._tiny_config()
        experts = GroupedExperts(config)
        with torch.no_grad():
            experts.gate_and_up_projs.copy_(
                torch.tensor(
                    [
                        [[1.0, 0.0, 0.5, 0.0], [0.0, 1.0, 0.0, 0.5]],
                        [[0.25, -0.5, 1.0, 0.25], [0.75, 0.5, -0.25, 1.0]],
                    ]
                )
            )
            experts.down_projs.copy_(
                torch.tensor(
                    [
                        [[1.0, 0.5], [-0.25, 0.75]],
                        [[0.5, -1.0], [1.25, 0.25]],
                    ]
                )
            )
            experts.gate_up_proj_bias.copy_(torch.tensor([[0.1, -0.2, 0.3, -0.4], [0.2, 0.1, -0.1, 0.4]]))
            experts.down_proj_bias.copy_(torch.tensor([[0.05, -0.1], [-0.2, 0.15]]))

        x = torch.tensor([[1.0, -2.0], [0.5, 1.5], [-1.0, 0.25]])
        weights = torch.tensor([[0.2, 0.7], [0.4, 0.3], [0.9, 0.1]])
        indices = torch.tensor([[0, 1], [1, 0], [0, 1]])
        token_mask = torch.ones(x.shape[0], dtype=torch.bool)

        output = experts(x, token_mask, weights, indices)

        expected = torch.zeros_like(x)
        for token_idx in range(x.shape[0]):
            for top_idx in range(indices.shape[1]):
                expert_idx = indices[token_idx, top_idx]
                gate_up = x[token_idx : token_idx + 1] @ experts.gate_and_up_projs[expert_idx]
                gate_up = gate_up + experts.gate_up_proj_bias[expert_idx]
                gate, up = torch.chunk(gate_up, 2, dim=-1)
                expert_out = torch.nn.functional.silu(gate) * up
                expert_out = expert_out @ experts.down_projs[expert_idx]
                expert_out = expert_out + experts.down_proj_bias[expert_idx]
                expected[token_idx] += expert_out.squeeze(0) * weights[token_idx, top_idx]

        torch.testing.assert_close(output, expected)

    def test_default_down_bias_stays_weighted_by_route(self):
        config = self._tiny_config(apply_router_weight_after_down=False)
        experts = GroupedExperts(config)
        with torch.no_grad():
            experts.gate_and_up_projs.zero_()
            experts.down_projs.zero_()
            experts.gate_up_proj_bias.zero_()
            experts.down_proj_bias.copy_(torch.tensor([[1.0, -2.0], [3.0, 4.0]]))

        x = torch.tensor([[0.5, -1.0], [1.5, 2.0]])
        weights = torch.tensor([[0.2, 0.7], [0.4, 0.3]])
        indices = torch.tensor([[0, 1], [1, 0]])
        token_mask = torch.ones(x.shape[0], dtype=torch.bool)

        output = experts(x, token_mask, weights, indices)

        expected = torch.stack(
            [
                experts.down_proj_bias[0] * weights[0, 0] + experts.down_proj_bias[1] * weights[0, 1],
                experts.down_proj_bias[1] * weights[1, 0] + experts.down_proj_bias[0] * weights[1, 1],
            ]
        )
        torch.testing.assert_close(output, expected)

    def test_post_expert_output_runs_before_route_reduction(self):
        """A per-expert transform is applied before top-k weighting/combine."""
        config = self._tiny_config()
        experts = GroupedExperts(config)
        with torch.no_grad():
            experts.gate_and_up_projs.fill_(0.25)
            experts.down_projs.fill_(0.5)
            experts.gate_up_proj_bias.zero_()
            experts.down_proj_bias.zero_()

        x = torch.tensor([[1.0, -2.0], [0.5, 1.5]])
        weights = torch.tensor([[0.2, 0.7], [0.4, 0.3]])
        indices = torch.tensor([[0, 1], [1, 0]])
        token_mask = torch.ones(x.shape[0], dtype=torch.bool)

        baseline = experts(x, token_mask, weights, indices)
        transformed = experts(
            x,
            token_mask,
            weights,
            indices,
            post_expert_output=lambda expert_output: expert_output * 2,
        )

        torch.testing.assert_close(transformed, baseline * 2)


class TestGroupedExpertsZeroActiveExperts:
    """Test GroupedExperts handling of zero active local experts.

    When using expert parallelism, it's possible for no tokens to be routed
    to the local experts on a particular rank. This test class verifies that
    the GroupedExperts module correctly handles this edge case by:
    1. Returning correct output shape (all zeros for the local contribution)
    2. Maintaining gradient flow through expert parameters
    """

    @pytest.fixture
    def initialized_experts(self, moe_config, device):
        """Create GroupedExperts with properly initialized weights."""
        experts = GroupedExperts(moe_config)
        experts = experts.to(device)
        # Initialize weights to avoid NaN issues
        with torch.no_grad():
            experts.gate_and_up_projs.normal_(0, 0.02)
            experts.down_projs.normal_(0, 0.02)
        return experts

    @pytest.fixture
    def initialized_experts_with_bias(self, moe_config, device):
        """Create GroupedExperts with bias and properly initialized weights."""
        moe_config.expert_bias = True
        experts = GroupedExperts(moe_config)
        experts = experts.to(device)
        # Initialize weights to avoid NaN issues
        with torch.no_grad():
            experts.gate_and_up_projs.normal_(0, 0.02)
            experts.down_projs.normal_(0, 0.02)
            experts.gate_up_proj_bias.zero_()
            experts.down_proj_bias.zero_()
        return experts

    def test_zero_active_experts_forward_shape(self, initialized_experts, moe_config, device):
        """Test forward pass returns correct shape when no tokens select any expert."""
        experts = initialized_experts

        num_tokens = 16
        x = torch.randn(num_tokens, moe_config.dim, dtype=torch.bfloat16, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, moe_config.n_activated_experts, dtype=torch.bfloat16, device=device)

        # Set indices to an expert ID that doesn't exist (out of range)
        # This simulates the case where all tokens select experts on other ranks
        # In EP scenario, experts_start_idx to experts_end_idx defines local experts
        # Setting indices outside this range means no local experts are selected
        indices = torch.full(
            (num_tokens, moe_config.n_activated_experts),
            fill_value=moe_config.n_routed_experts + 100,  # Non-existent expert
            dtype=torch.long,
            device=device,
        )

        output = experts(x, token_mask, weights, indices)

        assert output.shape == x.shape
        assert output.device == device
        # Check that output doesn't contain NaN
        assert not torch.isnan(output).any(), "Output should not contain NaN values"

    def test_zero_active_experts_backward_no_error(self, moe_config, device):
        """Test backward pass completes without error when no tokens select any expert.

        When combined with other model outputs (like residual connections), the backward
        pass should complete without errors even when no local experts are active.
        """
        # Use float32 dtype for gradient computation
        moe_config.dtype = torch.float32
        experts = GroupedExperts(moe_config)
        experts = experts.to(device)
        # Initialize weights
        with torch.no_grad():
            experts.gate_and_up_projs.normal_(0, 0.02)
            experts.down_projs.normal_(0, 0.02)

        num_tokens = 8
        x = torch.randn(num_tokens, moe_config.dim, dtype=torch.float32, device=device, requires_grad=True)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, moe_config.n_activated_experts, dtype=torch.float32, device=device)

        # Set indices to non-existent expert (simulates all tokens routed elsewhere)
        indices = torch.full(
            (num_tokens, moe_config.n_activated_experts),
            fill_value=moe_config.n_routed_experts + 100,
            dtype=torch.long,
            device=device,
        )

        output = experts(x, token_mask, weights, indices)

        # Verify forward pass produces correct output
        assert output.shape == x.shape
        assert not torch.isnan(output).any(), "Output should not contain NaN values"

        # Simulate real training: MoE output combined with other model components
        # (e.g., residual connection). This ensures backward can run without error.
        residual = x.mean(dim=-1, keepdim=True).expand_as(x)
        combined = output + residual
        loss = combined.sum()
        loss.backward()

        # Input should have gradients from the residual path
        assert x.grad is not None, "Input should have gradients from residual path"

    def test_zero_active_experts_with_bias_backward_no_error(self, moe_config, device):
        """Test backward pass completes without error with bias when no tokens select any expert.

        When combined with other model outputs (like residual connections), the backward
        pass should complete without errors even when no local experts are active.
        """
        # Use float32 dtype for gradient computation
        moe_config.dtype = torch.float32
        moe_config.expert_bias = True
        experts = GroupedExperts(moe_config)
        experts = experts.to(device)
        # Initialize weights and biases
        with torch.no_grad():
            experts.gate_and_up_projs.normal_(0, 0.02)
            experts.down_projs.normal_(0, 0.02)
            experts.gate_up_proj_bias.zero_()
            experts.down_proj_bias.zero_()

        num_tokens = 8
        x = torch.randn(num_tokens, moe_config.dim, dtype=torch.float32, device=device, requires_grad=True)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, moe_config.n_activated_experts, dtype=torch.float32, device=device)

        # Set indices to non-existent expert
        indices = torch.full(
            (num_tokens, moe_config.n_activated_experts),
            fill_value=moe_config.n_routed_experts + 100,
            dtype=torch.long,
            device=device,
        )

        output = experts(x, token_mask, weights, indices)

        # Verify forward pass produces correct output
        assert output.shape == x.shape
        assert not torch.isnan(output).any(), "Output should not contain NaN values"

        # Simulate real training: MoE output combined with other model components
        residual = x.mean(dim=-1, keepdim=True).expand_as(x)
        combined = output + residual
        loss = combined.sum()
        loss.backward()

        # Input should have gradients from the residual path
        assert x.grad is not None, "Input should have gradients from residual path"

    def test_zero_active_experts_partial_token_mask(self, initialized_experts, moe_config, device):
        """Test zero active experts case with partial token mask (some masked tokens)."""
        experts = initialized_experts

        num_tokens = 16
        x = torch.randn(num_tokens, moe_config.dim, dtype=torch.bfloat16, device=device)
        # Mask half the tokens
        token_mask = torch.zeros(num_tokens, dtype=torch.bool, device=device)
        token_mask[: num_tokens // 2] = True
        weights = torch.rand(num_tokens, moe_config.n_activated_experts, dtype=torch.bfloat16, device=device)

        # Non-existent expert indices
        indices = torch.full(
            (num_tokens, moe_config.n_activated_experts),
            fill_value=moe_config.n_routed_experts + 100,
            dtype=torch.long,
            device=device,
        )

        output = experts(x, token_mask, weights, indices)

        assert output.shape == x.shape
        # Check that output doesn't contain NaN
        assert not torch.isnan(output).any(), "Output should not contain NaN values"

    def test_zero_active_experts_quick_geglu_activation(self, moe_config, device):
        """Test zero active experts case with quick_geglu activation function."""
        # Use float32 dtype for gradient computation
        moe_config.dtype = torch.float32
        moe_config.expert_activation = "quick_geglu"
        experts = GroupedExperts(moe_config)
        experts = experts.to(device)
        # Initialize weights
        with torch.no_grad():
            experts.gate_and_up_projs.normal_(0, 0.02)
            experts.down_projs.normal_(0, 0.02)

        num_tokens = 8
        x = torch.randn(num_tokens, moe_config.dim, dtype=torch.float32, device=device, requires_grad=True)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, moe_config.n_activated_experts, dtype=torch.float32, device=device)

        indices = torch.full(
            (num_tokens, moe_config.n_activated_experts),
            fill_value=moe_config.n_routed_experts + 100,
            dtype=torch.long,
            device=device,
        )

        output = experts(x, token_mask, weights, indices)

        # Verify forward pass produces correct output
        assert output.shape == x.shape
        assert not torch.isnan(output).any(), "Output should not contain NaN values"

        # Simulate real training: MoE output combined with other model components
        residual = x.mean(dim=-1, keepdim=True).expand_as(x)
        combined = output + residual
        loss = combined.sum()
        loss.backward()

        # Input should have gradients from the residual path
        assert x.grad is not None, "Input should have gradients from residual path"

    def test_mixed_active_and_inactive_experts(self, initialized_experts, moe_config, device):
        """Test when some tokens select local experts and others don't."""
        experts = initialized_experts

        num_tokens = 16
        x = torch.randn(num_tokens, moe_config.dim, dtype=torch.bfloat16, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, moe_config.n_activated_experts, dtype=torch.bfloat16, device=device)

        # Half tokens go to valid experts, half to non-existent
        indices = torch.zeros((num_tokens, moe_config.n_activated_experts), dtype=torch.long, device=device)
        indices[: num_tokens // 2] = torch.randint(
            0, moe_config.n_routed_experts, (num_tokens // 2, moe_config.n_activated_experts), device=device
        )
        indices[num_tokens // 2 :] = moe_config.n_routed_experts + 100  # Non-existent

        output = experts(x, token_mask, weights, indices)

        assert output.shape == x.shape
        # Check that output doesn't contain NaN
        assert not torch.isnan(output).any(), "Output should not contain NaN values"

    def test_zero_active_experts_output_is_minimal(self, initialized_experts, moe_config, device):
        """Test that output contribution from zero-active-experts path is minimal.

        When no tokens select any expert, the dummy computation should contribute
        minimally to the output (the contribution is multiplied by weights which
        could be small, and uses zeros as input).
        """
        experts = initialized_experts

        num_tokens = 8
        # Use bfloat16 to match the initialized_experts dtype
        x = torch.randn(num_tokens, moe_config.dim, dtype=torch.bfloat16, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        # Use small weights to ensure minimal contribution
        weights = torch.full((num_tokens, moe_config.n_activated_experts), 0.01, dtype=torch.bfloat16, device=device)

        # Non-existent expert indices
        indices = torch.full(
            (num_tokens, moe_config.n_activated_experts),
            fill_value=moe_config.n_routed_experts + 100,
            dtype=torch.long,
            device=device,
        )

        output = experts(x, token_mask, weights, indices)

        # The output should be very small since we're using zeros as input
        # and multiplying by small weights
        assert output.abs().max() < 1.0, "Output magnitude should be small for zero active experts"

    def test_zero_active_experts_grad_norm_no_hang(self, moe_config, device):
        """Test that computing gradient norm doesn't hang when no tokens select any expert.

        This test verifies that torch.nn.utils.clip_grad_norm_ completes without hanging,
        which is important for distributed training where all ranks must participate in
        gradient synchronization.
        """
        # Use float32 dtype for gradient computation
        moe_config.dtype = torch.float32
        experts = GroupedExperts(moe_config)
        experts = experts.to(device)
        # Initialize weights
        with torch.no_grad():
            experts.gate_and_up_projs.normal_(0, 0.02)
            experts.down_projs.normal_(0, 0.02)

        num_tokens = 8
        x = torch.randn(num_tokens, moe_config.dim, dtype=torch.float32, device=device, requires_grad=True)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, moe_config.n_activated_experts, dtype=torch.float32, device=device)

        # Set indices to non-existent expert (simulates all tokens routed elsewhere)
        indices = torch.full(
            (num_tokens, moe_config.n_activated_experts),
            fill_value=moe_config.n_routed_experts + 100,
            dtype=torch.long,
            device=device,
        )

        output = experts(x, token_mask, weights, indices)

        # Simulate real training: MoE output combined with residual connection
        residual = x.mean(dim=-1, keepdim=True).expand_as(x)
        combined = output + residual
        loss = combined.sum()
        loss.backward()

        # This is the critical test: clip_grad_norm_ should complete without hanging
        # In distributed training, if gradients don't exist, this could cause a hang
        grad_norm = torch.nn.utils.clip_grad_norm_(experts.parameters(), max_norm=1.0)

        # Verify grad_norm is a valid finite number (not NaN or Inf)
        assert torch.isfinite(grad_norm), f"Gradient norm should be finite, got {grad_norm}"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.runtime_budget(
        60, hard_timeout=70, reason="a fresh Python process imports torch and runs expert gradients"
    )
    def test_zero_active_experts_has_expert_gradients(self, moe_config, device):
        """Test that expert parameters have gradients when no tokens select any expert.

        Note: This test runs in a subprocess to avoid caching issues
        when run alongside other tests. The test code is in run_zero_active_experts_gradient_test.py.
        """
        import subprocess
        import sys

        # Run test as a module to avoid path resolution issues with torch.compile caching
        result = subprocess.run(
            [sys.executable, "-m", "tests.unit_tests.moe.run_zero_active_experts_gradient_test", str(device)],
            capture_output=True,
            text=True,
            timeout=70,
        )
        assert result.returncode == 0, f"Subprocess test failed:\nstdout: {result.stdout}\nstderr: {result.stderr}"
        assert "SUCCESS" in result.stdout, (
            f"Test did not complete successfully:\nstdout: {result.stdout}\nstderr: {result.stderr}"
        )


class TestGroupedExperts:
    """Test GroupedExperts module."""

    def test_grouped_experts_init(self, moe_config):
        """Test GroupedExperts initialization."""
        experts = GroupedExperts(moe_config)

        assert experts.n_routed_experts == moe_config.n_routed_experts
        assert experts.expert_bias == moe_config.expert_bias
        expected_shape = (moe_config.n_routed_experts, moe_config.dim, moe_config.moe_inter_dim * 2)
        assert experts.gate_and_up_projs.shape == expected_shape

        down_shape = (moe_config.n_routed_experts, moe_config.moe_inter_dim, moe_config.dim)
        assert experts.down_projs.shape == down_shape

    def test_grouped_experts_init_with_bias(self, moe_config):
        """Test GroupedExperts initialization with bias."""
        moe_config.expert_bias = True
        experts = GroupedExperts(moe_config)

        assert experts.gate_up_proj_bias is not None
        assert experts.down_proj_bias is not None
        assert experts.gate_up_proj_bias.shape == (moe_config.n_routed_experts, moe_config.moe_inter_dim * 2)
        assert experts.down_proj_bias.shape == (moe_config.n_routed_experts, moe_config.dim)

    def test_grouped_experts_forward_shape(self, moe_config, device):
        """Test GroupedExperts forward pass shape preservation."""
        experts = GroupedExperts(moe_config)
        experts = experts.to(device)

        num_tokens = 16
        x = torch.randn(num_tokens, moe_config.dim, dtype=torch.bfloat16, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, moe_config.n_activated_experts, dtype=torch.bfloat16, device=device)
        indices = torch.randint(
            0, moe_config.n_routed_experts, (num_tokens, moe_config.n_activated_experts), device=device
        )

        output = experts(x, token_mask, weights, indices)

        assert output.shape == x.shape
        assert output.device == device

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_grouped_experts_gpu_execution(self, moe_config):
        """Test GroupedExperts execution on GPU."""
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        experts = GroupedExperts(moe_config)
        experts = experts.to(device)

        num_tokens = 8
        x = torch.randn(num_tokens, moe_config.dim, dtype=torch.bfloat16, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, moe_config.n_activated_experts, dtype=torch.bfloat16, device=device)
        indices = torch.randint(
            0, moe_config.n_routed_experts, (num_tokens, moe_config.n_activated_experts), device=device
        )

        try:
            output = experts(x, token_mask, weights, indices)
            assert output.shape == x.shape
            assert output.device == device
            # Test passes if no exception is raised
        except Exception as e:
            pytest.fail(f"GPU execution failed: {e}")


class TestGroupedExpertsForwardLoopDTensorBias:
    """Test that _forward_loop correctly handles DTensor biases.

    When expert parallelism shards bias parameters as DTensors, the
    _forward_loop path must convert them to local tensors before arithmetic
    with the plain-tensor matmul outputs.  A missing conversion causes:
        RuntimeError: aten.add.Tensor got mixed torch.Tensor and DTensor
    """

    @staticmethod
    def _init_experts(moe_config, device):
        moe_config.expert_bias = True
        experts = GroupedExperts(moe_config)
        experts = experts.to(device)
        with torch.no_grad():
            for p in experts.parameters():
                p.normal_(0, 0.02)
        return experts

    def test_forward_loop_with_bias_produces_correct_shape(self, moe_config, device):
        """Forward pass with expert_bias=True through _forward_loop should work."""
        experts = self._init_experts(moe_config, device)

        num_tokens = 16
        x = torch.randn(num_tokens, moe_config.dim, dtype=torch.bfloat16, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, moe_config.n_activated_experts, dtype=torch.bfloat16, device=device)
        indices = torch.randint(
            0, moe_config.n_routed_experts, (num_tokens, moe_config.n_activated_experts), device=device
        )

        output = experts(x, token_mask, weights, indices)
        assert output.shape == x.shape

    def test_forward_loop_bias_affects_output(self, moe_config, device):
        """Verify that biases actually influence the output (not silently ignored)."""
        experts = self._init_experts(moe_config, device)

        num_tokens = 16
        x = torch.randn(num_tokens, moe_config.dim, dtype=torch.bfloat16, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, moe_config.n_activated_experts, dtype=torch.bfloat16, device=device)
        indices = torch.randint(
            0, moe_config.n_routed_experts, (num_tokens, moe_config.n_activated_experts), device=device
        )

        # Output with zero biases
        with torch.no_grad():
            experts.gate_up_proj_bias.zero_()
            experts.down_proj_bias.zero_()
        output_zero_bias = experts(x, token_mask, weights, indices)

        # Output with non-zero biases
        with torch.no_grad():
            experts.gate_up_proj_bias.fill_(1.0)
            experts.down_proj_bias.fill_(1.0)
        output_nonzero_bias = experts(x, token_mask, weights, indices)

        assert not torch.allclose(output_zero_bias, output_nonzero_bias), "Bias should change the output"

    def test_forward_loop_dtensor_bias_converted_to_local(self, moe_config, device, monkeypatch):
        """Verify that isinstance(bias, DTensor) triggers .to_local() in forward.

        We monkeypatch the isinstance check in experts.py so that the plain
        bias tensors are treated as DTensors.  A .to_local() method is attached
        to confirm the conversion path is exercised.
        """
        import builtins

        from torch.distributed.tensor import DTensor

        experts = self._init_experts(moe_config, device)

        to_local_calls = []
        original_isinstance = builtins.isinstance

        def patched_isinstance(obj, classinfo):
            """Make bias parameters appear as DTensor instances."""
            if original_isinstance(classinfo, type) and classinfo is DTensor:
                if hasattr(obj, "_fake_dtensor"):
                    return True
            if original_isinstance(classinfo, tuple) and DTensor in classinfo:
                if hasattr(obj, "_fake_dtensor"):
                    return True
            return original_isinstance(obj, classinfo)

        def fake_to_local(self_tensor):
            to_local_calls.append(self_tensor)
            return self_tensor.data

        # Mark biases as fake DTensors and add .to_local()
        experts.gate_up_proj_bias._fake_dtensor = True
        experts.gate_up_proj_bias.to_local = lambda: fake_to_local(experts.gate_up_proj_bias)
        experts.down_proj_bias._fake_dtensor = True
        experts.down_proj_bias.to_local = lambda: fake_to_local(experts.down_proj_bias)

        num_tokens = 16
        x = torch.randn(num_tokens, moe_config.dim, dtype=torch.bfloat16, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, moe_config.n_activated_experts, dtype=torch.bfloat16, device=device)
        indices = torch.randint(
            0, moe_config.n_routed_experts, (num_tokens, moe_config.n_activated_experts), device=device
        )

        monkeypatch.setattr(builtins, "isinstance", patched_isinstance)
        try:
            output = experts(x, token_mask, weights, indices)
        finally:
            monkeypatch.undo()

        assert output.shape == x.shape
        assert len(to_local_calls) >= 2, f"Expected .to_local() called for both biases, got {len(to_local_calls)} calls"


class TestGroupedExpertsDeepEPCapacityMode:
    """BackendConfig.dispatcher_capacity_factor / dispatcher_equal_token_counts reach GroupedExpertsDeepEP."""

    def test_capacity_knobs_are_read_from_backend(self, moe_config):
        backend = BackendConfig(
            dispatcher="hybridep",
            experts="torch_mm",
            dispatcher_capacity_factor=1.5,
            dispatcher_equal_token_counts=True,
        )
        experts = GroupedExpertsDeepEP(moe_config, backend=backend)
        assert experts.dispatcher_capacity_factor == 1.5
        assert experts.dispatcher_equal_token_counts is True

    def test_capacity_knobs_default_off_without_backend(self, moe_config):
        experts = GroupedExpertsDeepEP(moe_config)
        assert experts.dispatcher_capacity_factor is None
        assert experts.dispatcher_equal_token_counts is False

    def test_capacity_factor_rejects_expert_bias(self, moe_config):
        """Capacity mode pads the dispatched buffer past the routed rows; the bias add cannot size itself to that."""
        moe_config.expert_bias = True
        backend = BackendConfig(dispatcher="hybridep", experts="torch_mm", dispatcher_capacity_factor=1.5)
        with pytest.raises(
            ValueError, match="dispatcher_capacity_factor is not supported for experts with expert_bias"
        ):
            GroupedExpertsDeepEP(moe_config, backend=backend)


class TestGroupedExpertsDeepEP:
    """Test GroupedExpertsDeepEP module."""

    @staticmethod
    def _prepare_forward_path(experts, num_tokens):
        """Install a local dispatcher and materialized weights for forward-path tests."""
        hidden_states = torch.arange(
            num_tokens * experts.config.dim,
            dtype=torch.float32,
        ).view(num_tokens, experts.config.dim)
        tokens_per_expert = torch.zeros(experts.config.n_routed_experts, dtype=torch.long)
        tokens_per_expert[0] = num_tokens
        permuted_probs = torch.linspace(0.25, 0.75, num_tokens, dtype=torch.float32)

        dispatcher = Mock()
        dispatcher.token_permutation2.return_value = (
            hidden_states,
            tokens_per_expert,
            permuted_probs,
        )
        dispatcher.token_unpermutation.side_effect = lambda output: output
        experts.token_dispatcher = dispatcher
        experts.n_routed_experts = experts.config.n_routed_experts
        experts.ep_size = 1

        # Production installs DTensor parameters before this forward. These tests
        # keep the tensors local while preserving the same ``to_local`` contract.
        experts.gate_and_up_projs.to_local = lambda: experts.gate_and_up_projs
        experts.down_projs.to_local = lambda: experts.down_projs
        if experts.expert_bias:
            experts.gate_up_proj_bias.to_local = lambda: experts.gate_up_proj_bias
            experts.down_proj_bias.to_local = lambda: experts.down_proj_bias

        x = torch.zeros(num_tokens, experts.config.dim, dtype=torch.float32)
        token_mask = torch.ones(num_tokens, dtype=torch.bool)
        weights = torch.zeros(num_tokens, experts.config.n_activated_experts, dtype=torch.float32)
        indices = torch.zeros(num_tokens, experts.config.n_activated_experts, dtype=torch.long)
        return x, token_mask, weights, indices, hidden_states, permuted_probs

    def test_grouped_experts_deepep_init(self, moe_config):
        """Test GroupedExpertsDeepEP initialization."""
        experts = GroupedExpertsDeepEP(moe_config)

        assert experts.config == moe_config
        assert experts.expert_bias == moe_config.expert_bias
        expected_shape = (moe_config.n_routed_experts, moe_config.dim, moe_config.moe_inter_dim * 2)
        assert experts.gate_and_up_projs.shape == expected_shape

    def test_empty_routing_probs_match_activation_dtype(self):
        """Empty DeepEP metadata is stable across checkpoint recomputation."""
        empty_probs = torch.empty(0, dtype=torch.float32)
        nonempty_probs = torch.ones(1, dtype=torch.float32)

        stabilized = _stabilize_empty_routing_probs_dtype(empty_probs, torch.bfloat16)

        assert stabilized.shape == empty_probs.shape
        assert stabilized.dtype == torch.bfloat16
        assert _stabilize_empty_routing_probs_dtype(nonempty_probs, torch.bfloat16) is nonempty_probs

    @pytest.mark.parametrize("minimum", [8_192, 16_384, 32_768])
    @pytest.mark.parametrize("extra_tokens", [0, 1])
    def test_eplb_bypasses_unreachable_threshold(self, moe_config, extra_tokens, local_eplb_pool, minimum):
        """The NCCL-EP bound is shared by all ranks, including when actual row counts differ."""
        moe_config.n_activated_experts = 4
        backend = BackendConfig(
            dispatcher="nccl_ep",
            experts="torch_mm",
            nccl_ep={"max_tokens_per_rank": minimum // 4 + extra_tokens},
            eplb_trigger="history",
            eplb_planner="deepep",
            eplb_min_routes_per_rank=minimum,
            eplb_replicas=2,
        )
        experts = GroupedExpertsDeepEP(moe_config, backend=backend, dispatcher_backend="nccl_ep")
        mesh = _mock_eplb_mesh(2)
        with patch("nemo_automodel.components.moe.experts.MoEFlexTokenDispatcher") as dispatcher:
            experts.init_token_dispatcher(mesh)
        assert (experts.balancer is not None) == bool(extra_tokens)
        if experts.balancer is not None:
            assert experts.balancer.min_routes_per_rank == minimum
        assert dispatcher.call_args.kwargs["num_local_experts"] == moe_config.n_routed_experts // 2 + 2 * extra_tokens

    def test_eplb_rejects_partially_frozen_experts_before_dispatch(self, moe_config):
        backend = BackendConfig(dispatcher="hybridep", experts="torch_mm", eplb_replicas=2)
        experts = GroupedExpertsDeepEP(moe_config, backend=backend, dispatcher_backend="hybridep")
        experts.ep_size = 2
        experts.n_routed_experts = moe_config.n_routed_experts
        experts.token_dispatcher = Mock()
        experts.balancer = Mock()
        experts.down_projs.requires_grad_(False)
        with pytest.raises(ValueError, match="Both expert projections"):
            experts(
                torch.empty(1, moe_config.dim),
                torch.ones(1, dtype=torch.bool),
                torch.ones(1, 1),
                torch.zeros(1, 1, dtype=torch.long),
            )
        experts.balancer.route.assert_not_called()

    def test_grouped_experts_deepep_token_dispatcher_init(self, moe_config):
        """Test token dispatcher initialization."""
        experts = GroupedExpertsDeepEP(moe_config)

        # Mock device mesh with proper integer returns
        mock_mesh = Mock()
        mock_mesh.size.return_value = 2
        mock_mesh.get_local_rank.return_value = 0
        mock_mesh.get_group.return_value = Mock()

        # Patch the MoEFlexTokenDispatcher to avoid the TPxEP assertion and the
        # DeepEP buffer allocation, which requires the optional runtime.
        with (
            patch("nemo_automodel.components.moe.experts.MoEFlexTokenDispatcher") as mock_dispatcher,
            patch.object(experts, "_init_deepep_buffer") as mock_init_buffer,
        ):
            mock_dispatcher.return_value = Mock()

            experts.init_token_dispatcher(mock_mesh)

            assert hasattr(experts, "token_dispatcher")
            assert experts.ep_size == 2
            assert experts.ep_rank == 0
            mock_init_buffer.assert_called_once_with(mock_mesh.get_group.return_value)

    @pytest.mark.parametrize(
        ("threshold_delta", "above_chunk_threshold"),
        [pytest.param(0, False, id="at-threshold"), pytest.param(-1, True, id="above-threshold")],
    )
    @pytest.mark.parametrize("expert_bias", [False, True])
    @pytest.mark.parametrize("use_mxfp8", [False, True])
    def test_grouped_experts_deepep_forward_selects_chunked_path_at_byte_threshold(
        self,
        moe_config,
        monkeypatch,
        threshold_delta,
        above_chunk_threshold,
        expert_bias,
        use_mxfp8,
    ):
        """Only biased experts split large GEMMs, preserving outputs and every input/parameter gradient."""
        config = replace(
            moe_config,
            n_routed_experts=1,
            n_activated_experts=1,
            dim=4,
            moe_inter_dim=3,
            expert_bias=expert_bias,
            dtype=torch.float32,
        )
        torch.manual_seed(42)
        backend = BackendConfig(experts="torch_mm_mxfp8" if use_mxfp8 else "torch_mm", dispatcher="deepep")
        experts = GroupedExpertsDeepEP(config, backend=backend)
        for parameter in experts.parameters():
            torch.nn.init.normal_(parameter, std=0.1)
        args = self._prepare_forward_path(experts, num_tokens=5)
        hidden_states, probs = args[4], args[5]
        hidden_states.requires_grad_()
        probs.requires_grad_()
        # Match the mocked dispatched probabilities with a trainable input router.
        args[2].requires_grad_()
        gemm_rows = []

        def dense_mm(value, weights, offs):
            """Multiply the single expert's contiguous rows.

            Args:
                value: Tensor of shape [tokens, input_features].
                weights: Tensor of shape [1, input_features, output_features].
                offs: Tensor of shape [1] containing the token count.

            Returns:
                Tensor of shape [tokens, output_features].
            """
            gemm_rows.append(value.shape[0])
            return value @ weights[0]

        def activation(value, probabilities):
            """Apply a gated activation to concatenated gate/up values.

            Args:
                value: Tensor of shape [tokens, 2 * intermediate].
                probabilities: Tensor of shape [tokens, 1].

            Returns:
                Tensor of shape [tokens, intermediate].
            """
            gate, up = value.chunk(2, dim=-1)
            return torch.nn.functional.silu(gate) * up * probabilities

        experts.expert_activation = activation
        monkeypatch.setattr("nemo_automodel.components.moe.experts.select_grouped_mm", lambda use_mxfp8: dense_mm)
        monkeypatch.setattr("nemo_automodel.components.moe.experts._BIAS_CHUNK_ROWS", 2)
        monkeypatch.setattr("nemo_automodel.components.moe.experts._EXPERT_MLP_CHUNK_BYTES", 2**30)
        targets = (hidden_states, probs, *experts.parameters())
        expected = experts(*args[:4])
        upstream = torch.randn_like(expected)
        expected_grads = torch.autograd.grad(expected, targets, upstream)
        gemm_rows.clear()
        gate_up_bytes = hidden_states.shape[0] * experts.gate_and_up_projs.shape[-1] * hidden_states.element_size()
        monkeypatch.setattr(
            "nemo_automodel.components.moe.experts._EXPERT_MLP_CHUNK_BYTES",
            gate_up_bytes + threshold_delta,
        )
        output = experts(*args[:4])
        assert gemm_rows == ([2, 2, 2, 2, 1, 1] if expert_bias and not use_mxfp8 and above_chunk_threshold else [5, 5])
        actual_grads = torch.autograd.grad(output, targets, upstream)
        torch.testing.assert_close(output, expected)
        for actual, reference in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual, reference)

    @pytest.mark.parametrize(
        ("backend_kwargs", "skips_host_read"),
        [
            ({"dispatcher": "deepep"}, False),
            ({"dispatcher": "hybridep", "dispatcher_capacity_factor": 1.5}, True),
            ({"dispatcher": "hybridep", "fake_balanced_gate": True, "benchmark_static_routing": True}, True),
        ],
        ids=["blocking", "capacity", "static-routing"],
    )
    def test_grouped_experts_deepep_forward_skips_count_nonzero_when_rows_are_never_empty(
        self, moe_config, monkeypatch, backend_kwargs, skips_host_read
    ):
        """Capacity mode and static routing never dispatch an empty buffer: the per-microbatch
        ``count_nonzero`` device-to-host read is skipped; the blocking path still performs it."""
        config = replace(
            moe_config, n_routed_experts=1, n_activated_experts=1, dim=4, moe_inter_dim=3, dtype=torch.float32
        )
        torch.manual_seed(42)
        backend = BackendConfig(experts="torch_mm", **backend_kwargs)
        experts = GroupedExpertsDeepEP(config, backend=backend)
        assert experts.dispatch_rows_never_empty is skips_host_read
        for parameter in experts.parameters():
            torch.nn.init.normal_(parameter, std=0.1)
        args = self._prepare_forward_path(experts, num_tokens=5)
        experts.expert_activation = lambda value, probabilities: value.chunk(2, dim=-1)[0] * probabilities
        monkeypatch.setattr(
            "nemo_automodel.components.moe.experts.select_grouped_mm", lambda use_mxfp8: lambda v, w, offs: v @ w[0]
        )
        host_reads = []
        real_count_nonzero = torch.count_nonzero

        def counting_count_nonzero(*a, **kw):
            host_reads.append(1)
            return real_count_nonzero(*a, **kw)

        monkeypatch.setattr(torch, "count_nonzero", counting_count_nonzero)
        output = experts(*args[:4])
        assert output.shape == (5, config.dim)
        assert (len(host_reads) == 0) is skips_host_read

    def test_grouped_experts_deepep_forward_preserves_bias_free_mxfp8_backend(self, moe_config, monkeypatch):
        """Bias-free whole-dispatch execution forwards the requested MXFP8 backend."""
        backend = BackendConfig(experts="torch_mm_mxfp8", dispatcher="deepep")
        experts = GroupedExpertsDeepEP(moe_config, backend=backend)
        args = self._prepare_forward_path(experts, num_tokens=2)
        hidden_states = args[4]
        monkeypatch.setattr("nemo_automodel.components.moe.experts._EXPERT_MLP_CHUNK_BYTES", 0)

        chunked = Mock()
        whole_dispatch = Mock(side_effect=lambda hidden, *_args, **_kwargs: hidden.new_full(hidden.shape, 5.0))
        monkeypatch.setattr("nemo_automodel.components.moe.experts._checkpointed_chunked_expert_mlp", chunked)
        monkeypatch.setattr("nemo_automodel.components.moe.experts._torch_mm_experts_fwd", whole_dispatch)

        output = experts(*args[:4])

        chunked.assert_not_called()
        whole_dispatch.assert_called_once()
        assert whole_dispatch.call_args.kwargs["use_mxfp8"] is True
        torch.testing.assert_close(output, torch.full_like(hidden_states, 5.0))

    def test_grouped_experts_deepep_forward_does_not_reapply_chunked_router_weights(
        self,
        moe_config,
        monkeypatch,
    ):
        """Chunked apply-after-down output bypasses the outer router-weight multiply."""
        moe_config.apply_router_weight_after_down = True
        moe_config.expert_bias = True
        experts = GroupedExpertsDeepEP(moe_config)
        args = self._prepare_forward_path(experts, num_tokens=3)
        hidden_states, permuted_probs = args[4], args[5]
        monkeypatch.setattr("nemo_automodel.components.moe.experts._EXPERT_MLP_CHUNK_BYTES", 0)

        def chunked_output(hidden, *_args):
            """Stand in for the helper's already-weighted expert output."""
            helper_probs = _args[5]
            apply_after_down = _args[7]
            assert apply_after_down is True
            return torch.ones_like(hidden) * helper_probs

        chunked = Mock(side_effect=chunked_output)
        outer_router_weight = Mock(side_effect=lambda value, probs, dtype: value * probs)
        monkeypatch.setattr("nemo_automodel.components.moe.experts._checkpointed_chunked_expert_mlp", chunked)
        monkeypatch.setattr("nemo_automodel.components.moe.experts._apply_router_weight_fp32", outer_router_weight)

        output = experts(*args[:4])

        chunked.assert_called_once()
        outer_router_weight.assert_not_called()
        expected = permuted_probs.unsqueeze(-1).expand_as(hidden_states)
        torch.testing.assert_close(output, expected)

    def test_chunked_nonlinear_post_expert_precedes_router_weight(self, moe_config, monkeypatch):
        """Chunking preserves nonlinear postprocessing and routing gradients."""
        # Expert parameters follow config.dtype (#4388); the hand-written fp32 reference below compares the
        # chunked path with default tolerances, so build the experts in fp32 like the other reference tests.
        moe_config.dtype = torch.float32
        moe_config.apply_router_weight_after_down = True
        moe_config.expert_bias = True
        experts = GroupedExpertsDeepEP(moe_config)
        args = self._prepare_forward_path(experts, num_tokens=3)
        hidden, probabilities = args[4], args[5]
        hidden.div_(hidden.numel()).requires_grad_()
        probabilities.requires_grad_()
        # Match the mocked dispatched probabilities with a trainable input router.
        args[2].requires_grad_()
        with torch.no_grad():
            experts.gate_and_up_projs.normal_(std=0.01)
            experts.down_projs.normal_(std=0.01)
            experts.gate_up_proj_bias.zero_()
            experts.down_proj_bias.zero_()

        def grouped_mm(value, weights, offs):
            """Multiply [tokens, input] by expert weights [experts, input, output].

            Args:
                value: Tensor of shape [tokens, input] grouped by expert.
                weights: Tensor of shape [experts, input, output].
                offs: Tensor of shape [experts] with cumulative token offsets.

            Returns:
                Tensor of shape [tokens, output].
            """
            starts = [0, *offs.tolist()]
            return torch.cat([value[starts[i] : starts[i + 1]] @ weights[i] for i in range(weights.shape[0])])

        monkeypatch.setattr("nemo_automodel.components.moe.experts.select_grouped_mm", lambda use_mxfp8: grouped_mm)
        monkeypatch.setattr("nemo_automodel.components.moe.experts._EXPERT_MLP_CHUNK_BYTES", 0)
        reference_inputs = [
            tensor.detach().clone().requires_grad_()
            for tensor in (hidden, experts.gate_and_up_projs, experts.down_projs, probabilities)
        ]
        result = experts(*args[:4], post_expert_output=torch.tanh)
        ref_hidden, ref_up, ref_down, ref_probs = reference_inputs
        ref_up = ref_up.to(ref_hidden.dtype)
        ref_down = ref_down.to(ref_hidden.dtype)
        unweighted = experts.expert_activation(ref_hidden @ ref_up[0], torch.ones(3, 1)) @ ref_down[0]
        expected = torch.tanh(unweighted) * ref_probs[:, None]
        gradient = torch.randn_like(result)
        result.backward(gradient)
        expected.backward(gradient)
        torch.testing.assert_close(result, expected)
        for actual, reference in zip(
            (hidden, experts.gate_and_up_projs, experts.down_projs, probabilities), reference_inputs
        ):
            torch.testing.assert_close(actual.grad, reference.grad)

    @pytest.mark.parametrize("compact_idle", [False, True])
    def test_grouped_experts_provides_dispatcher_pipeline_runtime_initializers(self, moe_config, compact_idle):
        moe_config.dtype = torch.float32
        experts = GroupedExpertsDeepEP(moe_config)
        initializer = object()
        experts.owner_dispatcher = Mock() if compact_idle else None
        experts.token_dispatcher = Mock()
        experts.token_dispatcher.get_pipeline_runtime_initializers.return_value = (initializer,)

        assert experts.get_pipeline_runtime_initializers() == (initializer,)
        experts.token_dispatcher.get_pipeline_runtime_initializers.assert_called_once_with(
            hidden_dim=moe_config.expert_dim,
            dtype=torch.bfloat16,
            owner_dispatcher=experts.owner_dispatcher,
        )

    @pytest.mark.parametrize("train_router", [False, True])
    def test_dispatch_preserves_routing_gradient_requirement(self, moe_config, train_router):
        """A dispatcher's coupled outputs must not unfreeze constant routing weights."""

        class CoupledDispatch(torch.autograd.Function):
            @staticmethod
            def forward(ctx: object, hidden: torch.Tensor, probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                """Couple dispatch outputs through one autograd node.

                Args:
                    ctx: Autograd context, unused by this identity dispatch.
                    hidden: Token activations shaped [tokens, hidden].
                    probs: Routing probabilities shaped [tokens, 1].

                Returns:
                    Cloned activations and probabilities shaped [tokens].
                """
                return hidden.clone(), probs[:, 0].clone()

            @staticmethod
            def backward(
                ctx: object, hidden_grad: torch.Tensor, probs_grad: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                """Restore gradients to the input layouts.

                Args:
                    ctx: Autograd context, unused by this identity dispatch.
                    hidden_grad: Activation gradient shaped [tokens, hidden].
                    probs_grad: Routing gradient shaped [tokens].

                Returns:
                    Activation gradient and routing gradient shaped [tokens, 1].
                """
                return hidden_grad, probs_grad.unsqueeze(-1)

        experts = GroupedExpertsDeepEP(moe_config)
        experts.token_dispatcher = Mock()

        def dispatch(
            *,
            hidden_states: torch.Tensor,
            num_local_tokens: int,
            token_probs: torch.Tensor,
            token_indices: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Simulate dispatch where autograd initially couples both outputs.

            Args:
                hidden_states: Activations shaped [tokens, hidden].
                num_local_tokens: Number of tokens assigned to the single expert.
                token_probs: Routing probabilities shaped [tokens, 1].
                token_indices: Expert indices shaped [tokens, 1], unused here.

            Returns:
                Activations [tokens, hidden], counts [1], and probabilities [tokens].
            """
            hidden, probs = CoupledDispatch.apply(hidden_states, token_probs)
            assert probs.requires_grad  # Autograd couples the dispatcher outputs.
            return hidden, torch.tensor([num_local_tokens]), probs

        experts.token_dispatcher.token_permutation2.side_effect = dispatch
        hidden = torch.randn(4, 8, requires_grad=True)
        probs = torch.rand(4, 1, requires_grad=train_router)
        routed, _, routed_probs = experts._dispatch_tokens(
            hidden, torch.ones(4, dtype=torch.bool), probs, torch.zeros(4, 1, dtype=torch.long)
        )
        assert routed_probs.requires_grad == train_router
        (routed * routed_probs).sum().backward()
        torch.testing.assert_close(hidden.grad, probs.detach().expand_as(hidden))
        if train_router:
            torch.testing.assert_close(probs.grad, hidden.detach().sum(-1, keepdim=True))
        else:
            assert probs.grad is None

    def test_grouped_experts_deepep_apply_bias_no_bias(self, moe_config):
        """Test _apply_bias method with no bias."""
        _ = GroupedExpertsDeepEP(moe_config)

        value = torch.randn(4, 8)
        tokens_per_expert = torch.tensor([2, 2])

        result = _apply_bias(value, bias=None, tokens_per_expert=tokens_per_expert)

        torch.testing.assert_close(result, value)

    def test_grouped_experts_deepep_apply_bias_with_bias(self, moe_config):
        """Test _apply_bias method with bias."""
        _ = GroupedExpertsDeepEP(moe_config)

        value = torch.randn(4, 8, requires_grad=True)
        bias = [torch.randn(8, requires_grad=True), torch.randn(8, requires_grad=True)]
        tokens_per_expert = torch.tensor([2, 2])

        result = _apply_bias(value, bias=bias, tokens_per_expert=tokens_per_expert)
        expected = torch.cat([value[:2] + bias[0], value[2:] + bias[1]])

        torch.testing.assert_close(result, expected)

        result.sum().backward()
        torch.testing.assert_close(value.grad, torch.ones_like(value))
        for expert_bias in bias:
            torch.testing.assert_close(expert_bias.grad, torch.full_like(expert_bias, 2))

    def test_grouped_experts_deepep_apply_bias_with_probs(self, moe_config):
        """Test _apply_bias method with permuted probabilities."""
        _ = GroupedExpertsDeepEP(moe_config)

        value = torch.randn(4, 8, requires_grad=True)
        bias = torch.randn(2, 8, requires_grad=True)
        tokens_per_expert = torch.tensor([2, 2])
        permuted_probs = torch.randn(4, 1, requires_grad=True)

        result = _apply_bias(value, bias=bias, tokens_per_expert=tokens_per_expert, permuted_probs=permuted_probs)
        expected_bias = torch.cat([bias[0].expand(2, -1), bias[1].expand(2, -1)])
        expected = value + expected_bias * permuted_probs

        torch.testing.assert_close(result, expected)

        result.sum().backward()
        torch.testing.assert_close(value.grad, torch.ones_like(value))
        expected_bias_grad = torch.stack(
            [
                permuted_probs[:2].detach().sum().expand_as(bias[0]),
                permuted_probs[2:].detach().sum().expand_as(bias[1]),
            ]
        )
        expected_probs_grad = expected_bias.detach().sum(dim=-1, keepdim=True)
        torch.testing.assert_close(bias.grad, expected_bias_grad)
        torch.testing.assert_close(permuted_probs.grad, expected_probs_grad)

    def test_grouped_experts_deepep_apply_bias_large_weighted_path(self, moe_config):
        """Large weighted bias additions preserve values and all gradients."""
        _ = GroupedExpertsDeepEP(moe_config)
        tokens_per_expert = torch.tensor([0, 4097, 8192, 0])
        n_tokens = int(tokens_per_expert.sum())

        torch.manual_seed(123)
        value = torch.randn(n_tokens, 4, dtype=torch.float64, requires_grad=True)
        bias = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
        permuted_probs = torch.rand(n_tokens, 1, dtype=torch.float64, requires_grad=True)
        upstream_grad = torch.randn_like(value)

        expected_value = value.detach().clone().requires_grad_()
        expected_bias = bias.detach().clone().requires_grad_()
        expected_probs = permuted_probs.detach().clone().requires_grad_()
        expected_bias_rows = torch.repeat_interleave(
            expected_bias,
            tokens_per_expert,
            dim=0,
            output_size=n_tokens,
        )
        expected = expected_value + expected_bias_rows * expected_probs
        expected.backward(upstream_grad)

        result = _apply_bias(value, bias, tokens_per_expert, permuted_probs)
        result.backward(upstream_grad)

        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(value.grad, expected_value.grad)
        torch.testing.assert_close(bias.grad, expected_bias.grad)
        torch.testing.assert_close(permuted_probs.grad, expected_probs.grad)

    def test_grouped_experts_deepep_apply_bias_large_unweighted_path(self, moe_config):
        """Large unweighted bias additions avoid expansion and preserve gradients."""
        _ = GroupedExpertsDeepEP(moe_config)
        tokens_per_expert = torch.tensor([0, 4097, 8192, 0])
        n_tokens = int(tokens_per_expert.sum())

        torch.manual_seed(321)
        value = torch.randn(n_tokens, 4, dtype=torch.float64, requires_grad=True)
        bias = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
        upstream_grad = torch.randn_like(value)

        expected_value = value.detach().clone().requires_grad_()
        expected_bias = bias.detach().clone().requires_grad_()
        expected_bias_rows = torch.repeat_interleave(
            expected_bias,
            tokens_per_expert,
            dim=0,
            output_size=n_tokens,
        )
        expected = expected_value + expected_bias_rows
        expected.backward(upstream_grad)

        result = _apply_bias(value, bias, tokens_per_expert)
        result.backward(upstream_grad)

        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(value.grad, expected_value.grad)
        torch.testing.assert_close(bias.grad, expected_bias.grad)

    @pytest.mark.parametrize("weighted", [False, True])
    def test_grouped_experts_deepep_apply_bias_can_reuse_owned_output(self, moe_config, weighted):
        """Owned grouped-GEMM outputs are updated in place without changing gradients."""
        _ = GroupedExpertsDeepEP(moe_config)
        tokens_per_expert = torch.tensor([0, 4097, 8192, 0])
        n_tokens = int(tokens_per_expert.sum())

        torch.manual_seed(654)
        value_source = torch.randn(n_tokens, 4, dtype=torch.float64, requires_grad=True)
        value = value_source * 1.0
        original_value = value.detach().clone()
        bias = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
        permuted_probs = torch.rand(n_tokens, 1, dtype=torch.float64, requires_grad=True) if weighted else None
        upstream_grad = torch.randn_like(value)

        expected_bias = bias.detach().clone().requires_grad_()
        expected_probs = permuted_probs.detach().clone().requires_grad_() if permuted_probs is not None else None
        expected_bias_rows = torch.repeat_interleave(
            expected_bias,
            tokens_per_expert,
            dim=0,
            output_size=n_tokens,
        )
        expected = original_value + expected_bias_rows * (expected_probs if expected_probs is not None else 1)
        expected.backward(upstream_grad)

        value_ptr = value.data_ptr()
        result = _apply_bias(value, bias, tokens_per_expert, permuted_probs, reuse_input=True)
        result.backward(upstream_grad)

        assert result.data_ptr() == value_ptr
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(value_source.grad, upstream_grad)
        torch.testing.assert_close(bias.grad, expected_bias.grad)
        if permuted_probs is not None:
            torch.testing.assert_close(permuted_probs.grad, expected_probs.grad)

    @pytest.mark.parametrize(
        "dispatcher,above_chunk_threshold", [("torch", False), ("deepep", False), ("deepep", True)]
    )
    @pytest.mark.parametrize("checkpoint_mode", ["full", "selective"])
    @pytest.mark.parametrize("apply_router_weight_after_down", [False, True])
    @pytest.mark.parametrize("expert_bias", [False, True])
    def test_forward_checkpoint_preserves_outputs_and_gradients(
        self,
        moe_config,
        monkeypatch,
        dispatcher,
        above_chunk_threshold,
        checkpoint_mode,
        apply_router_weight_after_down,
        expert_bias,
    ):
        """Production dispatch preserves every gradient under full and selective checkpointing."""
        config = replace(
            moe_config,
            n_routed_experts=1,
            n_activated_experts=1,
            dim=8,
            moe_inter_dim=4,
            expert_bias=expert_bias,
            expert_activation="quick_geglu",
            dtype=torch.float32,
            apply_router_weight_after_down=apply_router_weight_after_down,
        )
        torch.manual_seed(42)
        if dispatcher == "torch":
            experts = GroupedExperts(config, backend=BackendConfig(experts="torch_mm", dispatcher="torch"))
        else:
            experts = GroupedExpertsDeepEP(config)
            experts.n_routed_experts = 1
            experts.ep_size = 1
        for parameter in experts.parameters():
            torch.nn.init.normal_(parameter, std=0.1)
            if dispatcher == "deepep":
                parameter.to_local = lambda parameter=parameter: parameter

        def dense_mm(value, weights, offs):
            """Multiply the single expert's inputs.

            Args:
                value: Tensor of shape [tokens, input_features].
                weights: Tensor of shape [1, input_features, output_features].
                offs: Tensor of shape [1] containing the token count.

            Returns:
                Tensor of shape [tokens, output_features], directly from aten.mm so SAC caches it.
            """
            return value @ weights[0]

        def dispatch(*, hidden_states, num_local_tokens, token_probs, token_indices):
            """Route every token to the single local expert.

            Args:
                hidden_states: Tensor of shape [tokens, hidden].
                num_local_tokens: Number of tokens.
                token_probs: Tensor of shape [tokens, 1].
                token_indices: Tensor of shape [tokens, 1].

            Returns:
                Unchanged hidden states, counts of shape [1], and probabilities of shape [tokens].
            """
            return hidden_states, torch.tensor([num_local_tokens]), token_probs[:, 0]

        def activation(value, probs):
            """Apply an eager gated activation without compiler startup in this CPU test.

            Args:
                value: Tensor of shape [tokens, 2 * intermediate] with concatenated gate/up values.
                probs: Tensor of shape [tokens, 1].

            Returns:
                Tensor of shape [tokens, intermediate].
            """
            gate, up = value.chunk(2, dim=-1)
            return torch.nn.functional.silu(gate) * up * probs

        if dispatcher == "torch":
            experts.expert_activation_grouped = activation
        else:
            experts.expert_activation = activation
            experts.token_dispatcher = Mock()
            experts.token_dispatcher.token_permutation2.side_effect = dispatch
            experts.token_dispatcher.token_unpermutation.side_effect = lambda output: output
        monkeypatch.setattr("nemo_automodel.components.moe.experts.select_grouped_mm", lambda use_mxfp8: dense_mm)
        monkeypatch.setattr("nemo_automodel.components.moe.experts._BIAS_CHUNK_ROWS", 3)
        monkeypatch.setattr(
            "nemo_automodel.components.moe.experts._EXPERT_MLP_CHUNK_BYTES", 0 if above_chunk_threshold else 2**30
        )
        hidden = torch.randn(11, 8, requires_grad=True)
        probs = torch.rand(11, 1, requires_grad=True)
        mask = torch.ones(11, dtype=torch.bool)
        indices = torch.zeros(11, 1, dtype=torch.long)
        inputs = (hidden, mask, probs, indices)
        targets = (hidden, probs, *experts.parameters())
        expected = experts(*inputs)
        upstream = torch.randn_like(expected)
        expected_grads = torch.autograd.grad(expected, targets, upstream)
        kwargs = {"context_fn": make_selective_checkpoint_context_fn()} if checkpoint_mode == "selective" else {}
        actual = checkpoint(experts, *inputs, use_reentrant=False, **kwargs)
        actual_grads = torch.autograd.grad(actual, targets, upstream)
        torch.testing.assert_close(actual, expected)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad)

    @pytest.mark.parametrize("bias_target", ["gate_up", "down"])
    @pytest.mark.parametrize("apply_router_weight_after_down", [False, True])
    def test_chunked_bf16_bias_gradient_cancellation(self, monkeypatch, bias_target, apply_router_weight_after_down):
        """Eight chunks retain a unit residual before the final BF16 bias-gradient cast."""

        def dense_mm(value, weights, offs):
            """Multiply a single expert.

            Args:
                value: Tensor of shape [tokens, input_features].
                weights: Tensor of shape [1, input_features, output_features].
                offs: Tensor of shape [1] containing the token count.

            Returns:
                Tensor of shape [tokens, output_features].
            """
            return value @ weights[0]

        def activation(value, probs):
            """Use a linear activation to isolate bias-gradient accumulation.

            Args:
                value: Tensor of shape [tokens, hidden].
                probs: Tensor of shape [tokens, 1].

            Returns:
                Tensor of shape [tokens, hidden].
            """
            return (value * probs).to(value.dtype)

        monkeypatch.setattr("nemo_automodel.components.moe.experts.select_grouped_mm", lambda use_mxfp8: dense_mm)
        n_tokens, hidden = 8 * 4096, 8
        value = torch.zeros(n_tokens, hidden, dtype=torch.bfloat16)
        gate_up = torch.zeros(1, hidden, hidden, dtype=torch.bfloat16)
        down = torch.eye(hidden, dtype=torch.bfloat16).unsqueeze(0)
        bias = torch.zeros(1, hidden, dtype=torch.bfloat16, requires_grad=True)
        gate_bias, down_bias = (bias, None) if bias_target == "gate_up" else (None, bias)
        probs = torch.ones(n_tokens, 1, dtype=torch.float32)
        counts = torch.tensor([n_tokens])
        upstream = torch.zeros_like(value)
        upstream[5 * 4096] = -256
        upstream[6 * 4096] = 1
        upstream[7 * 4096] = 256
        output = _checkpointed_chunked_expert_mlp(
            value, gate_up, down, gate_bias, down_bias, counts, probs, activation, apply_router_weight_after_down
        )
        output.backward(upstream)
        expected = upstream.double().sum(dim=0, keepdim=True).to(bias.dtype)
        torch.testing.assert_close(expected, torch.ones_like(bias), rtol=0, atol=0)
        torch.testing.assert_close(bias.grad, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("apply_router_weight_after_down", [False, True])
    def test_checkpointed_chunked_expert_mlp_releases_routed_input(
        self, monkeypatch, dtype, apply_router_weight_after_down
    ):
        """Nested checkpointing releases routed inputs without changing outputs or gradients."""

        def dense_mm(value, weights, offs):
            """Multiply a single expert's contiguous input rows.

            Args:
                value: Tensor of shape [tokens, input_features].
                weights: Tensor of shape [1, input_features, output_features].
                offs: Tensor of shape [1] containing the token count.

            Returns:
                Tensor of shape [tokens, output_features].
            """
            return value @ weights[0]

        def activation(value, probs):
            """Apply an eager gated activation.

            Args:
                value: Tensor of shape [tokens, 2 * intermediate] in concatenated gate/up layout.
                probs: Tensor of shape [tokens, 1].

            Returns:
                Tensor of shape [tokens, intermediate] in ``value.dtype``.
            """
            gate, up = value.chunk(2, dim=-1)
            return (torch.nn.functional.silu(gate) * up * probs).to(value.dtype)

        monkeypatch.setattr("nemo_automodel.components.moe.experts.select_grouped_mm", lambda use_mxfp8: dense_mm)
        monkeypatch.setattr("nemo_automodel.components.moe.experts._BIAS_CHUNK_ROWS", 3)
        torch.manual_seed(123)
        tensors = [
            torch.randn(4, 4, dtype=dtype, requires_grad=True),
            torch.randn(1, 4, 6, dtype=dtype, requires_grad=True),
            torch.randn(1, 3, 4, dtype=dtype, requires_grad=True),
            torch.rand(8, 1, dtype=torch.float32, requires_grad=True),
        ]
        expected_tensors = [tensor.detach().clone().requires_grad_() for tensor in tensors]
        routing_indices = torch.arange(4).repeat_interleave(2)
        token_counts = torch.tensor([8])
        routed_refs = []

        def block(hidden, gate_up, down, probs):
            """Materialize routed rows inside the outer checkpoint.

            Args:
                hidden: Tensor of shape [input_tokens, hidden].
                gate_up: Tensor of shape [1, hidden, 2 * intermediate] in concatenated gate/up layout.
                down: Tensor of shape [1, intermediate, hidden].
                probs: Tensor of shape [routed_tokens, 1].

            Returns:
                Tensor of shape [routed_tokens, hidden] with independent storage.
            """
            routed = hidden.index_select(0, routing_indices)
            routed_refs.append(weakref.ref(routed))
            return _checkpointed_chunked_expert_mlp(
                routed,
                gate_up,
                down,
                None,
                None,
                token_counts,
                probs,
                activation,
                apply_router_weight_after_down,
            )

        expected = block(*expected_tensors)
        upstream = torch.randn_like(expected)
        expected_grads = torch.autograd.grad(expected, expected_tensors, upstream)
        routed_refs.clear()

        actual = checkpoint(block, *tensors, use_reentrant=False)
        gc.collect()
        assert routed_refs[0]() is None, "The inner checkpoint must not retain the full routed input"
        actual_grads = torch.autograd.grad(actual, tensors, upstream)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)

    @pytest.mark.parametrize("with_bias", [False, True])
    @pytest.mark.parametrize("apply_router_weight_after_down", [False, True])
    def test_checkpointed_chunked_expert_mlp_matches_full_dispatch(
        self,
        monkeypatch,
        with_bias,
        apply_router_weight_after_down,
    ):
        """Chunk boundaries, empty experts, biases, and router weighting preserve full-dispatch gradients."""

        def fake_grouped_mm(value, weights, offs):
            """Apply a CPU grouped matrix multiplication.

            Args:
                value: Tensor of shape [tokens, input_features], grouped contiguously by expert.
                weights: Tensor of shape [experts, input_features, output_features].
                offs: Tensor of shape [experts] containing cumulative group ends.

            Returns:
                Tensor of shape [tokens, output_features].
            """
            starts = [0, *offs.tolist()]
            parts = [value[starts[i] : starts[i + 1]] @ weights[i] for i in range(weights.shape[0])]
            return torch.cat(parts, dim=0)

        def activation(value, probs):
            """Apply the test's gated expert activation.

            Args:
                value: Tensor of shape [tokens, 2 * intermediate] in concatenated gate/up layout.
                probs: Tensor of shape [tokens, 1] containing routing probabilities.

            Returns:
                Tensor of shape [tokens, intermediate].
            """
            gate, up = value.chunk(2, dim=-1)
            return (gate * torch.sigmoid(1.702 * gate) * (up + 1.0) * probs).to(value.dtype)

        monkeypatch.setattr("nemo_automodel.components.moe.experts._BIAS_CHUNK_ROWS", 3)
        monkeypatch.setattr(
            "nemo_automodel.components.moe.experts.select_grouped_mm", lambda use_mxfp8: fake_grouped_mm
        )
        token_counts = torch.tensor([0, 2, 5, 0, 4])
        n_tokens = int(token_counts.sum())
        torch.manual_seed(987)
        tensors = [
            torch.randn(n_tokens, 4, dtype=torch.float64, requires_grad=True),
            torch.randn(5, 4, 6, dtype=torch.float64, requires_grad=True),
            torch.randn(5, 3, 4, dtype=torch.float64, requires_grad=True),
            torch.randn(5, 6, dtype=torch.float64, requires_grad=True) if with_bias else None,
            torch.randn(5, 4, dtype=torch.float64, requires_grad=True) if with_bias else None,
            torch.rand(n_tokens, 1, dtype=torch.float64, requires_grad=True),
        ]
        expected_tensors = [
            tensor.detach().clone().requires_grad_() if tensor is not None else None for tensor in tensors
        ]

        result = _checkpointed_chunked_expert_mlp(
            tensors[0],
            tensors[1],
            tensors[2],
            tensors[3],
            tensors[4],
            token_counts,
            tensors[5],
            activation,
            apply_router_weight_after_down,
        )

        expected_hidden, expected_gate_up, expected_down, expected_gate_bias, expected_down_bias, expected_probs = (
            expected_tensors
        )
        offs = token_counts.cumsum(dim=0).to(torch.int32)
        expected = fake_grouped_mm(expected_hidden, expected_gate_up, offs)
        bias_rows = None
        if expected_gate_bias is not None:
            bias_rows = torch.repeat_interleave(expected_gate_bias, token_counts, dim=0, output_size=n_tokens)
            expected = expected + bias_rows
        activation_probs = torch.ones_like(expected_probs) if apply_router_weight_after_down else expected_probs
        expected = activation(expected, activation_probs)
        expected = fake_grouped_mm(expected, expected_down, offs)
        if expected_down_bias is not None:
            bias_rows = torch.repeat_interleave(expected_down_bias, token_counts, dim=0, output_size=n_tokens)
            expected = expected + (bias_rows if apply_router_weight_after_down else bias_rows * expected_probs)
        if apply_router_weight_after_down:
            expected = (expected.float() * expected_probs.float()).to(expected.dtype)

        upstream_grad = torch.randn_like(result)
        result.backward(upstream_grad)
        expected.backward(upstream_grad)

        torch.testing.assert_close(result, expected)
        for actual, reference in zip(tensors, expected_tensors):
            if actual is not None:
                torch.testing.assert_close(actual.grad, reference.grad)

    @pytest.mark.parametrize(
        ("bias_requires_grad", "use_probs", "expected_bias_grad_dtype", "expected_probs_grad_dtype"),
        [
            pytest.param(True, False, torch.bfloat16, None, id="trainable-unweighted"),
            pytest.param(True, True, torch.bfloat16, torch.float32, id="trainable-fp32-weighted"),
            pytest.param(False, True, None, torch.float32, id="frozen-fp32-weighted"),
        ],
    )
    def test_grouped_experts_deepep_apply_bias_dtypes(
        self,
        moe_config,
        bias_requires_grad,
        use_probs,
        expected_bias_grad_dtype,
        expected_probs_grad_dtype,
    ):
        """Trainable, promoted, and frozen bias paths preserve their public dtypes."""
        _ = GroupedExpertsDeepEP(moe_config)
        value = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)
        bias = torch.randn(2, 8, dtype=torch.bfloat16, requires_grad=bias_requires_grad)
        tokens_per_expert = torch.tensor([1, 3])
        permuted_probs = torch.rand(4, 1, dtype=torch.float32, requires_grad=True) if use_probs else None

        result = _apply_bias(value, bias, tokens_per_expert, permuted_probs)
        result.backward(torch.randn_like(result))

        assert result.dtype == torch.bfloat16
        assert value.grad is not None
        assert value.grad.dtype == torch.bfloat16
        if expected_bias_grad_dtype is None:
            assert bias.grad is None
        else:
            assert bias.grad is not None
            assert bias.grad.dtype == expected_bias_grad_dtype
        if expected_probs_grad_dtype is not None:
            assert permuted_probs is not None
            assert permuted_probs.grad is not None
            assert permuted_probs.grad.dtype == expected_probs_grad_dtype

    def test_grouped_experts_deepep_apply_bias_with_empty_experts(self, moe_config):
        """Zero-token experts and higher-rank outputs preserve grouped order."""
        _ = GroupedExpertsDeepEP(moe_config)

        value = torch.randn(2, 2, 8)
        bias = torch.randn(4, 8)
        tokens_per_expert = torch.tensor([2, 0, 2, 0])

        result = _apply_bias(value, bias=bias, tokens_per_expert=tokens_per_expert)
        flat_value = value.view(-1, value.shape[-1])
        expected = torch.cat([flat_value[:2] + bias[0], flat_value[2:] + bias[2]]).view_as(value)

        torch.testing.assert_close(result, expected)

    def test_grouped_experts_deepep_apply_bias_cpu_fallback_matches_fp64_cancellation(self, moe_config):
        """The CPU fallback retains small residuals after large cancellation."""
        _ = GroupedExpertsDeepEP(moe_config)
        n_tokens = 4096
        hidden = 8
        value = torch.zeros(n_tokens, hidden, dtype=torch.float32)
        bias = torch.zeros(2, hidden, dtype=torch.float32, requires_grad=True)
        tokens_per_expert = torch.tensor([n_tokens, 0])
        permuted_probs = torch.ones(n_tokens, 1, dtype=torch.float32)
        permuted_probs[n_tokens // 2 :] = 0.9999
        upstream_grad = torch.ones(n_tokens, hidden, dtype=torch.float32)
        upstream_grad[n_tokens // 2 :] = -1

        _apply_bias(value, bias, tokens_per_expert, permuted_probs).backward(upstream_grad)

        expected_grad = torch.zeros_like(bias)
        expected_grad[0] = (upstream_grad * permuted_probs).double().sum(dim=0).float()
        assert bias.grad is not None
        torch.testing.assert_close(bias.grad, expected_grad, rtol=0, atol=0)

    def test_grouped_experts_deepep_apply_bias_large_cpu_fallback_multiplies_before_widening(self, moe_config):
        """Large BF16/FP32 bias gradients retain the established FP32 product semantics."""
        _ = GroupedExpertsDeepEP(moe_config)
        n_tokens = 12290
        value = torch.zeros(n_tokens, 1, dtype=torch.bfloat16)
        bias = torch.zeros(1, 1, dtype=torch.bfloat16, requires_grad=True)
        tokens_per_expert = torch.tensor([n_tokens])
        permuted_probs = torch.empty(n_tokens, 1, dtype=torch.float32)
        upstream_grad = torch.empty(n_tokens, 1, dtype=torch.bfloat16)
        upstream_grad[0::2] = 2.921875
        permuted_probs[0::2] = 0.14865228533744812
        upstream_grad[1::2] = -0.64453125
        permuted_probs[1::2] = 0.6738903522491455

        _apply_bias(value, bias, tokens_per_expert, permuted_probs).backward(upstream_grad)

        expected_grad = (upstream_grad.float() * permuted_probs).double().sum(dim=0).to(torch.bfloat16)
        assert bias.grad is not None
        torch.testing.assert_close(bias.grad[0], expected_grad, rtol=0, atol=0)

    def test_grouped_experts_deepep_apply_bias_large_mixed_dtype_bias_gradient(self, moe_config):
        """Large mixed-dtype bias gradients retain the forward's promoted precision."""
        _ = GroupedExpertsDeepEP(moe_config)
        tokens_per_expert = torch.tensor([1, 12288])
        n_tokens = int(tokens_per_expert.sum())
        torch.manual_seed(456)
        value = torch.randn(n_tokens, 2, dtype=torch.float32, requires_grad=True)
        bias = torch.randn(2, 2, dtype=torch.float64, requires_grad=True)
        permuted_probs = torch.rand(n_tokens, 1, dtype=torch.float32, requires_grad=True)
        upstream_grad = torch.randn_like(value)

        expected_value = value.detach().clone().requires_grad_()
        expected_bias = bias.detach().clone().requires_grad_()
        expected_probs = permuted_probs.detach().clone().requires_grad_()
        expected_bias_rows = torch.repeat_interleave(
            expected_bias,
            tokens_per_expert,
            dim=0,
            output_size=n_tokens,
        )
        expected = (expected_value + expected_bias_rows * expected_probs).to(expected_value.dtype)
        expected.backward(upstream_grad)

        result = _apply_bias(value, bias, tokens_per_expert, permuted_probs)
        result.backward(upstream_grad)

        compiled_value = value.detach().clone().requires_grad_()
        compiled_bias = bias.detach().clone().requires_grad_()
        compiled_probs = permuted_probs.detach().clone().requires_grad_()
        compiled_apply_bias = torch.compile(_apply_bias, backend="aot_eager", fullgraph=True)
        compiled_result = compiled_apply_bias(compiled_value, compiled_bias, tokens_per_expert, compiled_probs)
        compiled_result.backward(upstream_grad)

        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(value.grad, expected_value.grad)
        torch.testing.assert_close(bias.grad, expected_bias.grad)
        torch.testing.assert_close(permuted_probs.grad, expected_probs.grad)
        torch.testing.assert_close(compiled_result, expected)
        torch.testing.assert_close(compiled_value.grad, expected_value.grad)
        torch.testing.assert_close(compiled_bias.grad, expected_bias.grad)
        torch.testing.assert_close(compiled_probs.grad, expected_probs.grad)

    def test_deterministic_bias_repeat_interleave_supports_higher_order_gradients(self):
        """The differentiable fallback preserves the custom function's double backward."""
        bias = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
        token_counts = torch.tensor([0, 2, 1], dtype=torch.long)

        def expand(candidate_bias: torch.Tensor) -> torch.Tensor:
            """Expand an expert bias for numerical differentiation.

            Args:
                candidate_bias: Tensor of shape [experts, hidden].

            Returns:
                Tensor of shape [tokens, hidden].
            """
            return _DeterministicBiasRepeatInterleave.apply(candidate_bias, token_counts, 3)

        assert torch.autograd.gradcheck(expand, (bias,))
        assert torch.autograd.gradgradcheck(expand, (bias,))

    @pytest.mark.parametrize("use_probs", [False, True], ids=["unweighted", "fp32-weighted"])
    @pytest.mark.parametrize("counts", [[0, 2, 6, 1], [0, 4096, 8192, 1]], ids=["small", "large"])
    @pytest.mark.parametrize("reuse_input", [False, True])
    def test_grouped_experts_deepep_apply_bias_backward_is_fullgraph_compatible(
        self, moe_config, use_probs, counts, reuse_input
    ):
        """Small, large, and in-place bias backward remain traceable by AOTAutograd."""
        _ = GroupedExpertsDeepEP(moe_config)
        tokens_per_expert = torch.tensor(counts)
        n_tokens = int(tokens_per_expert.sum())
        torch.manual_seed(42)
        value = torch.randn(n_tokens, 8, requires_grad=True)
        bias = torch.randn(4, 8, requires_grad=True)
        permuted_probs = torch.rand(n_tokens, 1, dtype=torch.float32, requires_grad=True) if use_probs else None

        def apply_owned_bias(value, bias, counts, probs):
            """Compile allocation and mutation together, as in a compiled expert MLP.

            Args:
                value: Tensor of shape [tokens, hidden].
                bias: Tensor of shape [experts, hidden].
                counts: Tensor of shape [experts] containing contiguous row counts.
                probs: Optional tensor of shape [tokens, 1].

            Returns:
                Tensor of shape [tokens, hidden] with storage owned by this graph.
            """
            return _apply_bias(value * 1.0, bias, counts, probs, reuse_input=reuse_input)

        # Each parameterized case exercises a separate compile contract.
        torch.compiler.reset()
        compiled_apply_bias = torch.compile(apply_owned_bias, backend="aot_eager", fullgraph=True)

        result = compiled_apply_bias(value, bias, tokens_per_expert, permuted_probs)
        result.square().sum().backward()

        bias_rows = bias.detach().repeat_interleave(tokens_per_expert, dim=0)
        probs = permuted_probs.detach() if permuted_probs is not None else 1
        expected = value.detach() + bias_rows * probs
        upstream = 2 * expected
        expected_bias_grad = torch.stack(
            [segment.double().sum(dim=0) for segment in torch.split(upstream * probs, counts)]
        ).to(bias.dtype)
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(value.grad, upstream)
        torch.testing.assert_close(bias.grad, expected_bias_grad)
        if permuted_probs is not None:
            torch.testing.assert_close(permuted_probs.grad, (upstream * bias_rows).sum(dim=-1, keepdim=True))

    def test_grouped_experts_deepep_init_with_hybridep_backend(self, moe_config):
        """Test GroupedExpertsDeepEP initialization with hybridep backend."""
        experts = GroupedExpertsDeepEP(
            moe_config,
            dispatcher_backend="hybridep",
            dispatcher_num_sms=24,
            dispatcher_share_token_dispatcher=False,
            dispatcher_async_dispatch=True,
        )

        assert experts.dispatcher_backend == "hybridep"
        assert experts.dispatcher_num_sms == 24
        assert experts.dispatcher_share_token_dispatcher is False
        assert experts.dispatcher_async_dispatch is True
        assert experts.config == moe_config

    def test_grouped_experts_deepep_token_dispatcher_init_hybridep(self, moe_config):
        """Test init_token_dispatcher passes hybridep config to TokenDispatcherConfig."""
        backend = BackendConfig(
            dispatcher_hybridep_permute_fusion=True,
            dispatcher_hybridep_compact_routing=True,
            dispatcher_hybridep_num_sms_preprocessing=132,
            dispatcher_hybridep_num_blocks_permute=112,
            dispatcher_hybridep_num_blocks_unpermute=112,
        )
        experts = GroupedExpertsDeepEP(
            moe_config,
            backend=backend,
            dispatcher_backend="hybridep",
            dispatcher_num_sms=24,
            dispatcher_share_token_dispatcher=False,
            dispatcher_async_dispatch=True,
        )

        mock_mesh = Mock()
        mock_mesh.size.return_value = 2
        mock_mesh.get_local_rank.return_value = 0
        mock_mesh.get_group.return_value = Mock()

        with patch("nemo_automodel.components.moe.experts.MoEFlexTokenDispatcher") as mock_dispatcher:
            mock_dispatcher.return_value = Mock()

            experts.init_token_dispatcher(mock_mesh)

            # Verify the TokenDispatcherConfig was created with hybridep settings
            call_kwargs = mock_dispatcher.call_args
            config_arg = call_kwargs.kwargs.get("config") or call_kwargs[1].get("config")
            if config_arg is None:
                config_arg = call_kwargs[0][2]  # positional arg
            assert config_arg.moe_flex_dispatcher_backend == "hybridep"
            assert config_arg.moe_hybridep_num_sms == 24
            assert config_arg.moe_deepep_num_sms == 24
            assert config_arg.moe_share_token_dispatcher is False
            assert config_arg.moe_deepep_async_dispatch is True
            assert config_arg.moe_hybridep_permute_fusion is True
            assert config_arg.moe_hybridep_compact_routing is True
            assert config_arg.moe_hybridep_num_sms_preprocessing == 132
            assert config_arg.moe_hybridep_num_blocks_permute == 112
            assert config_arg.moe_hybridep_num_blocks_unpermute == 112


class TestNonGatedActivations:
    """Test non-gated activation support (ReLU²) for memory-efficient MoE.

    Non-gated activations like ReLU² only need up_projs with shape [n_experts, dim, inter_dim]
    instead of gate_and_up_projs with shape [n_experts, dim, 2*inter_dim], saving 50% memory.
    """

    @pytest.fixture
    def relu2_config(self):
        """Create MoEConfig with ReLU² activation (non-gated)."""
        return MoEConfig(
            n_routed_experts=4,
            n_shared_experts=0,
            n_activated_experts=2,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=False,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            dim=64,
            inter_dim=128,
            moe_inter_dim=128,
            norm_topk_prob=False,
            router_bias=False,
            expert_bias=False,
            expert_activation="relu2",
            dtype=torch.bfloat16,
        )

    @pytest.fixture
    def swiglu_config(self):
        """Create MoEConfig with SwiGLU activation (gated)."""
        return MoEConfig(
            n_routed_experts=4,
            n_shared_experts=0,
            n_activated_experts=2,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=False,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            dim=64,
            inter_dim=128,
            moe_inter_dim=128,
            norm_topk_prob=False,
            router_bias=False,
            expert_bias=False,
            expert_activation="swiglu",
            dtype=torch.bfloat16,
        )

    def test_is_gated_activation_swiglu(self):
        """Test is_gated_activation returns True for swiglu."""
        assert is_gated_activation("swiglu") is True

    def test_is_gated_activation_quick_geglu(self):
        """Test is_gated_activation returns True for quick_geglu."""
        assert is_gated_activation("quick_geglu") is True

    def test_is_gated_activation_relu2(self):
        """Test is_gated_activation returns False for relu2."""
        assert is_gated_activation("relu2") is False

    def test_grouped_experts_relu2_uses_smaller_projections(self, relu2_config):
        """Test that GroupedExperts with ReLU² uses smaller gate_and_up_projs (inter_dim, not 2*inter_dim)."""
        experts = GroupedExperts(relu2_config)

        # Should have gate_and_up_projs with shape [n_experts, dim, inter_dim] (not 2*inter_dim)
        assert experts.gate_and_up_projs is not None
        assert experts.gate_and_up_projs.shape == (
            relu2_config.n_routed_experts,
            relu2_config.dim,
            relu2_config.moe_inter_dim,  # inter_dim, not 2*inter_dim
        )

        # Should have down_projs (same for both gated and non-gated)
        assert experts.down_projs is not None
        assert experts.down_projs.shape == (
            relu2_config.n_routed_experts,
            relu2_config.moe_inter_dim,
            relu2_config.dim,
        )

    def test_grouped_experts_swiglu_uses_gate_and_up_projs(self, swiglu_config):
        """Test that GroupedExperts with SwiGLU creates gate_and_up_projs with 2*inter_dim."""
        experts = GroupedExperts(swiglu_config)

        # Should have gate_and_up_projs with shape [n_experts, dim, 2*inter_dim]
        assert experts.gate_and_up_projs is not None
        assert experts.gate_and_up_projs.shape == (
            swiglu_config.n_routed_experts,
            swiglu_config.dim,
            swiglu_config.moe_inter_dim * 2,
        )

    def test_grouped_experts_relu2_with_bias(self, relu2_config):
        """Test GroupedExperts with ReLU² and bias uses smaller gate_up_proj_bias (inter_dim)."""
        relu2_config.expert_bias = True
        experts = GroupedExperts(relu2_config)

        # Should have gate_up_proj_bias with shape [n_experts, inter_dim] (not 2*inter_dim)
        assert experts.gate_up_proj_bias is not None
        assert experts.gate_up_proj_bias.shape == (
            relu2_config.n_routed_experts,
            relu2_config.moe_inter_dim,  # inter_dim, not 2*inter_dim
        )

        # Should have down_proj_bias
        assert experts.down_proj_bias is not None

    def test_grouped_experts_swiglu_with_bias(self, swiglu_config):
        """Test GroupedExperts with SwiGLU and bias uses gate_up_proj_bias with 2*inter_dim."""
        swiglu_config.expert_bias = True
        experts = GroupedExperts(swiglu_config)

        # Should have gate_up_proj_bias with shape [n_experts, 2*inter_dim]
        assert experts.gate_up_proj_bias is not None
        assert experts.gate_up_proj_bias.shape == (
            swiglu_config.n_routed_experts,
            swiglu_config.moe_inter_dim * 2,
        )

    def test_grouped_experts_relu2_forward(self, relu2_config, device):
        """Test GroupedExperts with ReLU² forward pass works correctly."""
        experts = GroupedExperts(relu2_config)
        experts = experts.to(device)

        # Initialize weights
        with torch.no_grad():
            experts.gate_and_up_projs.normal_(0, 0.02)
            experts.down_projs.normal_(0, 0.02)

        num_tokens = 8
        x = torch.randn(num_tokens, relu2_config.dim, dtype=torch.bfloat16, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, relu2_config.n_activated_experts, dtype=torch.bfloat16, device=device)
        indices = torch.randint(
            0, relu2_config.n_routed_experts, (num_tokens, relu2_config.n_activated_experts), device=device
        )

        output = experts(x, token_mask, weights, indices)

        assert output.shape == x.shape
        assert output.device == device
        assert not torch.isnan(output).any(), "Output should not contain NaN values"

    def test_relu2_memory_efficiency(self, relu2_config, swiglu_config):
        """Test that ReLU² uses ~50% less memory for up projection weights than SwiGLU."""
        relu2_experts = GroupedExperts(relu2_config)
        swiglu_experts = GroupedExperts(swiglu_config)

        # Calculate parameter sizes
        relu2_up_params = relu2_experts.gate_and_up_projs.numel()
        swiglu_up_params = swiglu_experts.gate_and_up_projs.numel()

        # ReLU² should have exactly half the up projection parameters
        assert relu2_up_params * 2 == swiglu_up_params

    def test_grouped_experts_deepep_relu2_uses_smaller_projections(self, relu2_config):
        """Test that GroupedExpertsDeepEP with ReLU² uses smaller gate_and_up_projs."""
        experts = GroupedExpertsDeepEP(relu2_config)

        # Should have gate_and_up_projs with shape [n_experts, dim, inter_dim] (not 2*inter_dim)
        assert experts.gate_and_up_projs is not None
        assert experts.gate_and_up_projs.shape == (
            relu2_config.n_routed_experts,
            relu2_config.dim,
            relu2_config.moe_inter_dim,  # inter_dim, not 2*inter_dim
        )

    def test_grouped_experts_deepep_swiglu_uses_gate_and_up_projs(self, swiglu_config):
        """Test that GroupedExpertsDeepEP with SwiGLU creates gate_and_up_projs with 2*inter_dim."""
        experts = GroupedExpertsDeepEP(swiglu_config)

        # Should have gate_and_up_projs with shape [n_experts, dim, 2*inter_dim]
        assert experts.gate_and_up_projs is not None
        assert experts.gate_and_up_projs.shape == (
            swiglu_config.n_routed_experts,
            swiglu_config.dim,
            swiglu_config.moe_inter_dim * 2,
        )


@pytest.mark.parametrize("native", [False, True])
def test_grouped_experts_te_legacy_constructor_compatibility(moe_config, monkeypatch, native):
    """The default path still constructs with TE releases lacking the new keyword."""
    from nemo_automodel.components.moe.experts import GroupedExpertsTE

    class LegacyGroupedLinear(torch.nn.Module):
        def __init__(self, *, first_expert, num_gemms, in_features, out_features, bias, params_dtype, device):
            super().__init__()
            self.num_gemms = num_gemms

    class LegacyPadding(torch.nn.Module):
        def __init__(self, num_gemms):
            super().__init__()

    te = ModuleType("transformer_engine")
    te.__version__ = "2.14.1"
    te_pytorch = ModuleType("transformer_engine.pytorch")
    te_pytorch.Fp8Padding = LegacyPadding
    te_pytorch.Fp8Unpadding = LegacyPadding
    monkeypatch.setitem(sys.modules, "transformer_engine", te)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch", te_pytorch)
    monkeypatch.setattr("nemo_automodel.components.moe.experts._ExpertGroupedLinear", LegacyGroupedLinear)
    monkeypatch.setattr("nemo_automodel.components.models.common.utils._patch_te_modules", lambda: None)
    backend = BackendConfig(experts="te", dispatcher="deepep", te_grouped_tensor=native)
    if native:
        with pytest.raises(ValueError, match="Transformer Engine 2.19.0 or newer"):
            GroupedExpertsTE(moe_config, backend=backend)
    else:
        experts = GroupedExpertsTE(moe_config, backend=backend)
        assert experts.gate_up_linear.num_gemms == moe_config.n_routed_experts
        assert experts.down_linear.num_gemms == moe_config.n_routed_experts
        mesh = Mock()
        mesh.size.return_value = 2
        mesh.get_local_rank.return_value = 0
        mesh.mesh_dim_names = ("ep",)
        with patch("nemo_automodel.components.moe.experts.MoEFlexTokenDispatcher"):
            experts.init_token_dispatcher(mesh)
        assert experts.gate_up_linear.num_gemms == moe_config.n_routed_experts // 2
        assert experts.down_linear.num_gemms == moe_config.n_routed_experts // 2


@pytest.mark.parametrize(
    ("name", "first_expert", "expected"),
    [
        ("weight0", 4, "weight4"),  # TE's name for local expert 0 on the rank that holds experts 4..7
        ("bias3", 4, "bias7"),
        ("weight4", 4, "weight4"),  # already the registered name
        ("weight7", 4, "weight7"),
        ("weight3", 0, "weight3"),  # the first rank keeps TE's names
        ("weight", 4, "weight"),  # TE's single grouped weight
        ("weight_scale0", 4, "weight_scale0"),
        ("0", 4, "0"),
    ],
)
def test_global_expert_name(name, first_expert, expected):
    from nemo_automodel.components.moe.experts import _global_expert_name

    assert _global_expert_name(name, first_expert) == expected


@pytest.fixture
def fake_native_te(monkeypatch):
    """Exercise Automodel's TE integration on CPU, including coupled autograd outputs."""

    class GroupedLinear(torch.nn.Module):
        def __init__(
            self,
            *,
            first_expert,
            num_gemms,
            in_features,
            out_features,
            bias,
            params_dtype,
            device,
            use_grouped_tensor=False,
        ):
            super().__init__()
            self.num_gemms = num_gemms
            self.use_grouped_tensor = use_grouped_tensor
            self.weight = torch.nn.Parameter(torch.randn(out_features, in_features, dtype=params_dtype) * 0.02)

        def forward(self, values, splits):
            assert isinstance(splits, torch.Tensor) == self.use_grouped_tensor
            return torch.nn.functional.linear(values, self.weight)

    class Padding(torch.nn.Module):
        def __init__(self, num_gemms, align_size=None):
            super().__init__()
            self.num_gemms = num_gemms
            self.align_size = align_size
            self.calls = 0

        def forward(self, values, splits):
            self.calls += 1
            return values, splits

    class Unpadding(Padding):
        def forward(self, values, splits):
            self.calls += 1
            return values

    class CoupledDispatch(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, probabilities):
            ctx.set_materialize_grads(False)
            return hidden.clone(), probabilities[:, 0].clone()

        @staticmethod
        def backward(ctx, hidden_grad, probability_grad):
            return hidden_grad, None if probability_grad is None else probability_grad.unsqueeze(-1)

    class Dispatcher:
        def __init__(self, num_local_experts, **kwargs):
            self.num_local_experts = num_local_experts

        def token_permutation2(self, hidden_states, token_probs, **kwargs):
            hidden, probs = CoupledDispatch.apply(hidden_states, token_probs)
            assert probs.requires_grad  # Even when the input probabilities are frozen.
            return hidden, [hidden.shape[0]] + [0] * (self.num_local_experts - 1), probs

        def token_unpermutation(self, values):
            return values

    state = Mock()
    state.is_fp8_enabled.return_value = False
    supported = Mock(return_value=True)
    te = ModuleType("transformer_engine.pytorch")
    te.Fp8Padding, te.Fp8Unpadding = Padding, Unpadding
    quantization = ModuleType("transformer_engine.pytorch.quantization")
    quantization.FP8GlobalStateManager = state
    grouped_linear = ModuleType("transformer_engine.pytorch.module.grouped_linear")
    grouped_linear.is_module_grouped_tensor_path_supported = supported
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch", te)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.quantization", quantization)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.module.grouped_linear", grouped_linear)
    monkeypatch.setattr("nemo_automodel.components.moe.experts._ExpertGroupedLinear", GroupedLinear)
    monkeypatch.setattr("nemo_automodel.components.moe.experts.is_te_min_version", lambda version: True)
    monkeypatch.setattr("nemo_automodel.components.models.common.utils._patch_te_modules", lambda: None)
    monkeypatch.setattr("nemo_automodel.components.moe.experts.MoEFlexTokenDispatcher", Dispatcher)
    return SimpleNamespace(state=state, supported=supported)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("train_router", [False, True])
def test_te_construction_ep_rebuild_and_routing_gradients(moe_config, fake_native_te, native, train_router):
    from nemo_automodel.components.moe.experts import GroupedExpertsTE

    backend = BackendConfig(experts="te", dispatcher="deepep", te_grouped_tensor=native)
    experts = GroupedExpertsTE(moe_config, backend=backend)
    for ep_size in (1, 2):
        if ep_size == 2:
            mesh = Mock()
            mesh.size.return_value = ep_size
            mesh.get_local_rank.return_value = 0
            mesh.mesh_dim_names = ("ep",)
            experts.init_token_dispatcher(mesh)
        for layer in (experts.gate_up_linear, experts.down_linear):
            assert layer.num_gemms == moe_config.n_routed_experts // ep_size
            assert layer.use_grouped_tensor is native
        assert experts.fp8_padding.num_gemms == moe_config.n_routed_experts // ep_size
        if native:
            for padding in (experts.native_fp8_padding, experts.native_fp8_unpadding):
                assert padding.num_gemms == moe_config.n_routed_experts // ep_size
                assert padding.align_size == 128

    def activation(values, probabilities):
        return values.chunk(2, -1)[0] * probabilities

    experts.expert_activation = activation
    x = torch.randn(3, moe_config.dim, dtype=moe_config.dtype, requires_grad=True)
    weights = torch.rand(3, 1, dtype=moe_config.dtype, requires_grad=train_router)
    experts(x, torch.ones(3, dtype=torch.bool), weights, torch.zeros(3, 1, dtype=torch.long)).sum().backward()
    assert x.grad is not None
    assert (weights.grad is not None) == train_router
    assert fake_native_te.supported.call_count == int(native)


@pytest.mark.parametrize("with_post", [False, True])
@pytest.mark.parametrize("train_router", [False, True])
def test_te_router_weight_after_down_scales_post_expert_output(moe_config, fake_native_te, with_post, train_router):
    """After-down routing runs the expert MLP unweighted and scales its post-processed output in fp32."""
    from nemo_automodel.components.moe.experts import GroupedExpertsTE

    moe_config.apply_router_weight_after_down = True
    experts = GroupedExpertsTE(moe_config, backend=BackendConfig(experts="te", dispatcher="deepep"))
    mesh = Mock()
    mesh.size.return_value = 1
    mesh.get_local_rank.return_value = 0
    mesh.mesh_dim_names = ("ep",)
    experts.init_token_dispatcher(mesh)
    activation_probs = []

    def activation(values: torch.Tensor, probabilities: torch.Tensor) -> torch.Tensor:
        """Gated activation over [rows, 2 * inter] values with [rows, 1] weights, cast back to values' dtype."""
        activation_probs.append(probabilities.detach().clone())
        gate, up = values.chunk(2, -1)
        return (torch.nn.functional.silu(gate) * up * probabilities).to(values.dtype)

    def post(values: torch.Tensor) -> torch.Tensor:
        """Row RMS normalization of [rows, dim] expert outputs; nonlinear, so it fixes the weighting order."""
        scale = torch.rsqrt(values.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        return (values.float() * scale).to(values.dtype)

    experts.expert_activation = activation
    post_expert_output = post if with_post else None
    x = torch.randn(5, moe_config.dim, dtype=moe_config.dtype, requires_grad=True)
    weights = torch.rand(5, 1, dtype=torch.float32, requires_grad=train_router)
    output = experts(
        x,
        torch.ones(5, dtype=torch.bool),
        weights,
        torch.zeros(5, 1, dtype=torch.long),
        post_expert_output=post_expert_output,
    )

    x_ref = x.detach().clone().requires_grad_()
    weights_ref = weights.detach().clone().requires_grad_(train_router)
    hidden = activation(torch.nn.functional.linear(x_ref, experts.gate_up_linear.weight), torch.ones_like(weights_ref))
    expert_out = torch.nn.functional.linear(hidden, experts.down_linear.weight)
    if with_post:
        expert_out = post(expert_out)
    expected = (expert_out.float() * weights_ref.float()).to(moe_config.dtype)
    upstream = torch.randn_like(output)
    output.backward(upstream)
    expected.backward(upstream)

    assert torch.equal(activation_probs[0], torch.ones(5, 1))
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=0, atol=0)
    if train_router:
        torch.testing.assert_close(weights.grad, weights_ref.grad, rtol=0, atol=0)
    else:
        assert weights.grad is None


def test_te_honors_compile_router_weight(moe_config, fake_native_te, monkeypatch):
    """TE experts compile the fp32 router-weight multiply when the backend asks, like the other expert classes."""
    import nemo_automodel.components.moe.experts as experts_module
    from nemo_automodel.components.moe.experts import GroupedExpertsTE

    called = []
    monkeypatch.setattr(experts_module, "_compile_router_weight_cores", lambda: called.append(1))
    GroupedExpertsTE(moe_config, backend=BackendConfig(experts="te", dispatcher="deepep"))
    assert called == []
    GroupedExpertsTE(moe_config, backend=BackendConfig(experts="te", dispatcher="deepep", compile_router_weight=True))
    assert called == [1]


@pytest.mark.parametrize("equal_token_counts", [None, False, True], ids=["omitted", "false", "true"])
def test_te_passes_equal_token_counts_to_the_hybridep_manager(
    moe_config, fake_native_te, monkeypatch, equal_token_counts
):
    """dispatcher_equal_token_counts reaches the HybridEP manager on the TE path as on the native one; dropped, every
    dispatch keeps the EP-group max all-reduce and host sync that the setting exists to skip."""
    import nemo_automodel.components.moe.megatron.token_dispatcher as token_dispatcher
    from nemo_automodel.components.moe.experts import GroupedExpertsTE

    # The real dispatcher builds the manager; only the HybridEP kernel entry point is missing on CPU.
    monkeypatch.setattr(
        "nemo_automodel.components.moe.experts.MoEFlexTokenDispatcher", token_dispatcher.MoEFlexTokenDispatcher
    )
    monkeypatch.setattr(token_dispatcher.MoEFlexTokenDispatcher, "shared_hybridep_manager", None)
    monkeypatch.setattr(token_dispatcher, "hybrid_ep_dispatch", Mock())
    knobs = {} if equal_token_counts is None else {"dispatcher_equal_token_counts": equal_token_counts}
    backend = BackendConfig(experts="te", dispatcher="hybridep", **knobs)
    experts = GroupedExpertsTE(moe_config, backend=backend, dispatcher_backend="hybridep")
    group = Mock()
    group.size.return_value = 2
    mesh = Mock()
    mesh.size.return_value = 2
    mesh.get_local_rank.return_value = 0
    mesh.get_group.return_value = group
    mesh.mesh_dim_names = ("ep",)
    experts.init_token_dispatcher(mesh)

    assert experts.token_dispatcher._comm_manager.equal_token_counts is bool(equal_token_counts)


@pytest.mark.cpu_only
@pytest.mark.parametrize("experts_backend", ["torch_mm", "te"])
def test_hybridep_manager_capacity_and_pipeline_warmup_dtype(moe_config, fake_native_te, monkeypatch, experts_backend):
    """Both expert classes size the shared buffer for the largest layer and warm it up with BF16 tokens."""
    import nemo_automodel.components.moe.experts as experts_module
    import nemo_automodel.components.moe.megatron.token_dispatcher as token_dispatcher

    # The real dispatcher builds the manager; only the HybridEP kernel entry point is missing on CPU.
    monkeypatch.setattr(experts_module, "MoEFlexTokenDispatcher", token_dispatcher.MoEFlexTokenDispatcher)
    monkeypatch.setattr(token_dispatcher.MoEFlexTokenDispatcher, "shared_hybridep_manager", None)
    monkeypatch.setattr(token_dispatcher, "hybrid_ep_dispatch", Mock())
    experts_cls = experts_module.GroupedExpertsTE if experts_backend == "te" else GroupedExpertsDeepEP
    moe_config.dtype = torch.float32
    backend = BackendConfig(experts=experts_backend, dispatcher="hybridep")
    experts = experts_cls(moe_config, backend=backend, dispatcher_backend="hybridep")
    group = Mock()
    group.size.return_value = 2
    mesh = Mock()
    mesh.size.return_value = 2
    mesh.get_local_rank.return_value = 0
    mesh.get_group.return_value = group
    mesh.mesh_dim_names = ("ep",)
    experts.init_token_dispatcher(mesh, max_num_local_experts=62)

    assert experts.token_dispatcher._comm_manager.max_num_local_experts == 62
    (initializer,) = experts.get_pipeline_runtime_initializers()
    assert initializer.dtype == torch.bfloat16


def test_te_rejects_the_hybridep_capacity_factor(moe_config, fake_native_te):
    """Capacity mode pads the dispatched buffer past the routed rows, which TE's per-expert split sizes cannot
    describe, so the TE experts refuse the factor instead of silently keeping the blocking dispatch."""
    from nemo_automodel.components.moe.experts import GroupedExpertsTE

    backend = BackendConfig(experts="te", dispatcher="hybridep", dispatcher_capacity_factor=1.5)
    with pytest.raises(ValueError, match="dispatcher_capacity_factor is not supported by the TE grouped experts"):
        GroupedExpertsTE(moe_config, backend=backend, dispatcher_backend="hybridep")


def test_te_native_recipe_validation_and_padding(moe_config, fake_native_te):
    from nemo_automodel.components.moe.experts import GroupedExpertsTE

    experts = GroupedExpertsTE(
        moe_config, backend=BackendConfig(experts="te", dispatcher="deepep", te_grouped_tensor=True)
    )
    mesh = Mock()
    mesh.size.return_value = 2
    mesh.get_local_rank.return_value = 0
    mesh.mesh_dim_names = ("ep",)
    experts.init_token_dispatcher(mesh)
    experts.expert_activation = lambda values, probabilities: values.chunk(2, -1)[0] * probabilities
    x = torch.randn(3, moe_config.dim, dtype=moe_config.dtype, requires_grad=True)
    args = (x, torch.ones(3, dtype=torch.bool), torch.ones(3, 1, dtype=x.dtype), torch.zeros(3, 1, dtype=torch.long))
    experts(*args)
    experts(*args)
    fake_native_te.supported.assert_called_once_with(None, x.dtype)

    fake_native_te.state.is_fp8_enabled.return_value = True
    for mxfp8, block in ((False, False), (True, False), (False, True)):
        recipe = Mock()
        recipe.mxfp8.return_value = mxfp8
        recipe.float8_block_scaling.return_value = block
        fake_native_te.state.get_fp8_recipe.return_value = recipe
        experts(*args)
        experts(*args)
        fake_native_te.supported.assert_called_with(recipe, x.dtype)
    assert fake_native_te.supported.call_count == 4
    assert experts.fp8_padding.calls == 4
    assert experts.native_fp8_padding.calls == 8
    assert experts.native_fp8_unpadding.calls == 4

    fake_native_te.state.get_fp8_recipe.return_value = Mock(name="DelayedScaling")
    fake_native_te.supported.return_value = False
    with patch("torch.tensor", side_effect=AssertionError("Must reject before creating device splits")):
        with pytest.raises(ValueError, match="Set te_grouped_tensor=False"):
            experts(*args)


@pytest.mark.skipif(SKIP_TE_TESTS, reason="TransformerEngine and CUDA required")
class TestGroupedExpertsTE:
    """Test GroupedExpertsTE module using Transformer Engine's GroupedLinear."""

    @pytest.fixture
    def te_moe_config(self):
        """Create MoE config for TE tests."""
        return MoEConfig(
            n_routed_experts=4,
            n_shared_experts=0,
            n_activated_experts=2,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=False,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            dim=64,
            inter_dim=128,
            moe_inter_dim=128,
            norm_topk_prob=False,
            router_bias=False,
            expert_bias=False,
            expert_activation="swiglu",
            activation_alpha=1.702,
            activation_limit=7.0,
            dtype=torch.bfloat16,
        )

    @pytest.fixture
    def te_moe_config_with_bias(self):
        """Create MoE config with bias for TE tests."""
        return MoEConfig(
            n_routed_experts=4,
            n_shared_experts=0,
            n_activated_experts=2,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=False,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            dim=64,
            inter_dim=128,
            moe_inter_dim=128,
            norm_topk_prob=False,
            router_bias=False,
            expert_bias=True,
            expert_activation="swiglu",
            activation_alpha=1.702,
            activation_limit=7.0,
            dtype=torch.bfloat16,
        )

    def _materialize_weights(self, experts, device):
        """Materialize meta device weights to actual device."""
        from transformer_engine.pytorch import GroupedLinear

        config = experts.config
        gate_up_out_features = config.moe_inter_dim * 2 if experts.is_gated else config.moe_inter_dim
        # Re-create on actual device
        experts.gate_up_linear = GroupedLinear(
            num_gemms=experts.num_local_experts,
            in_features=config.dim,
            out_features=gate_up_out_features,
            bias=experts.expert_bias,
            params_dtype=config.dtype,
            device=device,
        )
        experts.down_linear = GroupedLinear(
            num_gemms=experts.num_local_experts,
            in_features=config.moe_inter_dim,
            out_features=config.dim,
            bias=experts.expert_bias,
            params_dtype=config.dtype,
            device=device,
        )

    def test_grouped_experts_te_init(self, te_moe_config):
        """Test GroupedExpertsTE initialization."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        experts = GroupedExpertsTE(te_moe_config)

        assert experts.config == te_moe_config
        assert experts.expert_bias == te_moe_config.expert_bias
        assert experts.num_local_experts == te_moe_config.n_routed_experts
        assert experts.dim == te_moe_config.dim
        assert experts.moe_inter_dim == te_moe_config.moe_inter_dim
        assert experts.token_dispatcher is None
        assert experts.ep_mesh is None
        assert experts.ep_rank == 0

    def test_grouped_experts_te_init_with_bias(self, te_moe_config_with_bias):
        """Test GroupedExpertsTE initialization with bias."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        experts = GroupedExpertsTE(te_moe_config_with_bias)

        assert experts.expert_bias is True
        assert experts.gate_up_linear.use_bias is True
        assert experts.down_linear.use_bias is True

    def test_grouped_experts_te_weight_properties(self, te_moe_config):
        """Test weight property getters return correct shapes."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        experts = GroupedExpertsTE(te_moe_config)
        self._materialize_weights(experts, device)

        # Test gate_and_up_projs shape: [n_experts, dim, moe_inter_dim * 2]
        gate_up = experts.gate_and_up_projs
        expected_shape = (te_moe_config.n_routed_experts, te_moe_config.dim, te_moe_config.moe_inter_dim * 2)
        assert gate_up.shape == expected_shape

        # Test down_projs shape: [n_experts, moe_inter_dim, dim]
        down = experts.down_projs
        expected_shape = (te_moe_config.n_routed_experts, te_moe_config.moe_inter_dim, te_moe_config.dim)
        assert down.shape == expected_shape

    def test_grouped_experts_te_weight_setters(self, te_moe_config):
        """Test weight property setters."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        experts = GroupedExpertsTE(te_moe_config)
        self._materialize_weights(experts, device)

        # Create new weights
        new_gate_up = torch.randn(
            te_moe_config.n_routed_experts,
            te_moe_config.dim,
            te_moe_config.moe_inter_dim * 2,
            dtype=te_moe_config.dtype,
            device=device,
        )
        new_down = torch.randn(
            te_moe_config.n_routed_experts,
            te_moe_config.moe_inter_dim,
            te_moe_config.dim,
            dtype=te_moe_config.dtype,
            device=device,
        )

        # Set weights
        experts.gate_and_up_projs = new_gate_up
        experts.down_projs = new_down

        # Verify weights were set (check internal flag)
        assert hasattr(experts, "_weights_loaded_from_checkpoint")
        assert experts._weights_loaded_from_checkpoint is True

        # Verify shapes match
        assert experts.gate_and_up_projs.shape == new_gate_up.shape
        assert experts.down_projs.shape == new_down.shape

    def test_grouped_experts_te_bias_properties(self, te_moe_config_with_bias):
        """Test bias property getters and setters."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        experts = GroupedExpertsTE(te_moe_config_with_bias)
        self._materialize_weights(experts, device)

        # Test gate_up_proj_bias shape: [n_experts, moe_inter_dim * 2]
        gate_up_bias = experts.gate_up_proj_bias
        expected_shape = (te_moe_config_with_bias.n_routed_experts, te_moe_config_with_bias.moe_inter_dim * 2)
        assert gate_up_bias.shape == expected_shape

        # Test down_proj_bias shape: [n_experts, dim]
        down_bias = experts.down_proj_bias
        expected_shape = (te_moe_config_with_bias.n_routed_experts, te_moe_config_with_bias.dim)
        assert down_bias.shape == expected_shape

    def test_grouped_experts_te_bias_setter(self, te_moe_config_with_bias):
        """Test bias property setters."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        experts = GroupedExpertsTE(te_moe_config_with_bias)
        self._materialize_weights(experts, device)

        # Create new biases
        new_gate_up_bias = torch.randn(
            te_moe_config_with_bias.n_routed_experts,
            te_moe_config_with_bias.moe_inter_dim * 2,
            dtype=te_moe_config_with_bias.dtype,
            device=device,
        )
        new_down_bias = torch.randn(
            te_moe_config_with_bias.n_routed_experts,
            te_moe_config_with_bias.dim,
            dtype=te_moe_config_with_bias.dtype,
            device=device,
        )

        # Set biases
        experts.gate_up_proj_bias = new_gate_up_bias
        experts.down_proj_bias = new_down_bias

        # Verify shapes match
        assert experts.gate_up_proj_bias.shape == new_gate_up_bias.shape
        assert experts.down_proj_bias.shape == new_down_bias.shape

    def test_grouped_experts_te_no_bias_returns_none(self, te_moe_config):
        """Test bias properties return None when expert_bias is False."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        experts = GroupedExpertsTE(te_moe_config)
        self._materialize_weights(experts, device)

        assert experts.gate_up_proj_bias is None
        assert experts.down_proj_bias is None

    def test_grouped_experts_te_state_dict(self, te_moe_config):
        """Test state_dict returns correct keys and shapes."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        experts = GroupedExpertsTE(te_moe_config)
        self._materialize_weights(experts, device)

        state = experts.state_dict()

        # Check keys
        assert "gate_and_up_projs" in state
        assert "down_projs" in state

        # Check shapes
        expected_gate_up_shape = (te_moe_config.n_routed_experts, te_moe_config.dim, te_moe_config.moe_inter_dim * 2)
        expected_down_shape = (te_moe_config.n_routed_experts, te_moe_config.moe_inter_dim, te_moe_config.dim)

        assert state["gate_and_up_projs"].shape == expected_gate_up_shape
        assert state["down_projs"].shape == expected_down_shape

        # No bias keys since expert_bias is False
        assert "gate_up_proj_bias" not in state
        assert "down_proj_bias" not in state

    def test_grouped_experts_te_state_dict_with_bias(self, te_moe_config_with_bias):
        """Test state_dict includes bias when enabled."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        experts = GroupedExpertsTE(te_moe_config_with_bias)
        self._materialize_weights(experts, device)

        state = experts.state_dict()

        # Check bias keys exist
        assert "gate_up_proj_bias" in state
        assert "down_proj_bias" in state

        # Check bias shapes
        expected_gate_up_bias_shape = (
            te_moe_config_with_bias.n_routed_experts,
            te_moe_config_with_bias.moe_inter_dim * 2,
        )
        expected_down_bias_shape = (te_moe_config_with_bias.n_routed_experts, te_moe_config_with_bias.dim)

        assert state["gate_up_proj_bias"].shape == expected_gate_up_bias_shape
        assert state["down_proj_bias"].shape == expected_down_bias_shape

    def test_grouped_experts_te_state_dict_with_prefix(self, te_moe_config):
        """Test state_dict with prefix."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        experts = GroupedExpertsTE(te_moe_config)
        self._materialize_weights(experts, device)

        prefix = "layer.experts."
        state = experts.state_dict(prefix=prefix)

        assert f"{prefix}gate_and_up_projs" in state
        assert f"{prefix}down_projs" in state

    def test_grouped_experts_te_load_state_dict(self, te_moe_config):
        """Test _load_from_state_dict loads weights correctly."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        experts = GroupedExpertsTE(te_moe_config)
        self._materialize_weights(experts, device)

        # Create a state dict with known values
        gate_up_weights = torch.randn(
            te_moe_config.n_routed_experts,
            te_moe_config.dim,
            te_moe_config.moe_inter_dim * 2,
            dtype=te_moe_config.dtype,
            device=device,
        )
        down_weights = torch.randn(
            te_moe_config.n_routed_experts,
            te_moe_config.moe_inter_dim,
            te_moe_config.dim,
            dtype=te_moe_config.dtype,
            device=device,
        )

        state_dict = {
            "gate_and_up_projs": gate_up_weights.clone(),
            "down_projs": down_weights.clone(),
        }

        missing_keys = []
        unexpected_keys = []
        error_msgs = []

        experts._load_from_state_dict(state_dict, "", None, True, missing_keys, unexpected_keys, error_msgs)

        assert len(missing_keys) == 0
        assert len(error_msgs) == 0

        # Verify weights were loaded
        loaded_gate_up = experts.gate_and_up_projs
        loaded_down = experts.down_projs

        torch.testing.assert_close(loaded_gate_up, gate_up_weights, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(loaded_down, down_weights, rtol=1e-4, atol=1e-4)

    def test_grouped_experts_te_load_state_dict_with_bias(self, te_moe_config_with_bias):
        """Test _load_from_state_dict loads biases correctly."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        experts = GroupedExpertsTE(te_moe_config_with_bias)
        self._materialize_weights(experts, device)

        # Create state dict with known values
        gate_up_weights = torch.randn(
            te_moe_config_with_bias.n_routed_experts,
            te_moe_config_with_bias.dim,
            te_moe_config_with_bias.moe_inter_dim * 2,
            dtype=te_moe_config_with_bias.dtype,
            device=device,
        )
        down_weights = torch.randn(
            te_moe_config_with_bias.n_routed_experts,
            te_moe_config_with_bias.moe_inter_dim,
            te_moe_config_with_bias.dim,
            dtype=te_moe_config_with_bias.dtype,
            device=device,
        )
        gate_up_bias = torch.randn(
            te_moe_config_with_bias.n_routed_experts,
            te_moe_config_with_bias.moe_inter_dim * 2,
            dtype=te_moe_config_with_bias.dtype,
            device=device,
        )
        down_bias = torch.randn(
            te_moe_config_with_bias.n_routed_experts,
            te_moe_config_with_bias.dim,
            dtype=te_moe_config_with_bias.dtype,
            device=device,
        )

        state_dict = {
            "gate_and_up_projs": gate_up_weights.clone(),
            "down_projs": down_weights.clone(),
            "gate_up_proj_bias": gate_up_bias.clone(),
            "down_proj_bias": down_bias.clone(),
        }

        missing_keys = []
        experts._load_from_state_dict(state_dict, "", None, True, missing_keys, [], [])

        assert len(missing_keys) == 0

        # Verify biases were loaded
        torch.testing.assert_close(experts.gate_up_proj_bias, gate_up_bias, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(experts.down_proj_bias, down_bias, rtol=1e-4, atol=1e-4)

    def test_grouped_experts_te_load_state_dict_missing_keys(self, te_moe_config):
        """Test _load_from_state_dict reports missing keys."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        experts = GroupedExpertsTE(te_moe_config)
        self._materialize_weights(experts, device)

        # Empty state dict
        state_dict = {}
        missing_keys = []

        experts._load_from_state_dict(state_dict, "", None, True, missing_keys, [], [])

        assert "gate_and_up_projs" in missing_keys
        assert "down_projs" in missing_keys

    def test_grouped_experts_te_init_token_dispatcher(self, te_moe_config):
        """Test init_token_dispatcher initializes correctly."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        experts = GroupedExpertsTE(te_moe_config)

        # Mock device mesh
        mock_mesh = Mock()
        mock_mesh.size.return_value = 2
        mock_mesh.get_local_rank.return_value = 0
        mock_mesh.get_group.return_value = Mock()
        mock_mesh.mesh_dim_names = ("ep",)

        # Patch MoEFlexTokenDispatcher
        with patch("nemo_automodel.components.moe.experts.MoEFlexTokenDispatcher") as mock_dispatcher:
            mock_dispatcher.return_value = Mock()

            experts.init_token_dispatcher(mock_mesh)

            assert experts.ep_mesh == mock_mesh
            assert experts.ep_size == 2
            assert experts.ep_rank == 0
            assert experts.num_local_experts == te_moe_config.n_routed_experts // 2
            assert experts.token_dispatcher is not None

    @pytest.mark.parametrize("ep_rank", [0, 1])
    def test_init_token_dispatcher_names_parameters_by_global_expert(self, te_moe_config_with_bias, ep_rank):
        """Each EP rank holds its experts under their global index, so per-name state does not collide."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        experts = GroupedExpertsTE(te_moe_config_with_bias)
        mock_mesh = Mock()
        mock_mesh.size.return_value = 2
        mock_mesh.get_local_rank.return_value = ep_rank
        mock_mesh.get_group.return_value = Mock()
        mock_mesh.mesh_dim_names = ("ep",)
        with patch("nemo_automodel.components.moe.experts.MoEFlexTokenDispatcher"):
            experts.init_token_dispatcher(mock_mesh)
        experts.init_weights(torch.device("cuda"))

        num_local = te_moe_config_with_bias.n_routed_experts // 2
        owned = range(ep_rank * num_local, (ep_rank + 1) * num_local)
        assert [name for name, _ in experts.named_parameters()] == [
            f"{linear}.{kind}{expert}"
            for linear in ("gate_up_linear", "down_linear")
            for expert in owned
            for kind in ("weight", "bias")
        ]
        for local, expert in enumerate(owned):
            assert getattr(experts.down_linear, f"weight{local}") is getattr(experts.down_linear, f"weight{expert}")

    def test_grouped_experts_te_forwards_the_combine_cache_to_the_dispatcher(self, te_moe_config):
        """BackendConfig accepts TE + HybridEP + "combine": the setting must reach the dispatcher config, or the
        requested cache silently reverts to "none" on this construction path (review of #4395)."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        backend = BackendConfig(experts="te", dispatcher="hybridep", dispatcher_recompute_cache="combine")
        experts = GroupedExpertsTE(te_moe_config, backend=backend, dispatcher_backend="hybridep")
        assert experts.dispatcher_recompute_cache == "combine"
        mock_mesh = Mock()
        mock_mesh.size.return_value = 2
        mock_mesh.get_local_rank.return_value = 0
        mock_mesh.get_group.return_value = Mock()
        mock_mesh.mesh_dim_names = ("ep",)
        with patch("nemo_automodel.components.moe.experts.MoEFlexTokenDispatcher") as mock_dispatcher:
            mock_dispatcher.return_value = Mock()
            experts.init_token_dispatcher(mock_mesh)
            call_kwargs = mock_dispatcher.call_args
            config_arg = call_kwargs.kwargs.get("config") or call_kwargs[1].get("config")
            if config_arg is None:
                config_arg = call_kwargs[0][2]  # positional arg
            assert config_arg.moe_flex_dispatcher_backend == "hybridep"
            assert config_arg.moe_hybridep_recompute_cache == "combine"

    def test_grouped_experts_te_init_token_dispatcher_updates_linear_layers(self, te_moe_config):
        """Test init_token_dispatcher recreates linear layers with correct num_gemms."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        experts = GroupedExpertsTE(te_moe_config)

        # Initial num_gemms should be full expert count
        initial_gate_up_num_gemms = experts.gate_up_linear.num_gemms
        assert initial_gate_up_num_gemms == te_moe_config.n_routed_experts

        # Mock device mesh with ep_size=2
        mock_mesh = Mock()
        mock_mesh.size.return_value = 2
        mock_mesh.get_local_rank.return_value = 0
        mock_mesh.get_group.return_value = Mock()
        mock_mesh.mesh_dim_names = ("ep",)

        with patch("nemo_automodel.components.moe.experts.MoEFlexTokenDispatcher") as mock_dispatcher:
            mock_dispatcher.return_value = Mock()

            experts.init_token_dispatcher(mock_mesh)

            # After init, num_gemms should be n_routed_experts / ep_size
            expected_local_experts = te_moe_config.n_routed_experts // 2
            assert experts.gate_up_linear.num_gemms == expected_local_experts
            assert experts.down_linear.num_gemms == expected_local_experts

    def test_grouped_experts_te_state_dict_roundtrip(self, te_moe_config):
        """Test state_dict -> load_state_dict roundtrip preserves weights."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")

        # Create first instance and set specific weights
        experts1 = GroupedExpertsTE(te_moe_config)
        self._materialize_weights(experts1, device)

        # Initialize weights with specific values
        with torch.no_grad():
            for i in range(experts1.gate_up_linear.num_gemms):
                getattr(experts1.gate_up_linear, f"weight{i}").normal_(0, 0.02)
                getattr(experts1.down_linear, f"weight{i}").normal_(0, 0.02)

        # Get state dict
        state = experts1.state_dict()

        # Create second instance and load state
        experts2 = GroupedExpertsTE(te_moe_config)
        self._materialize_weights(experts2, device)

        missing_keys = []
        experts2._load_from_state_dict(state, "", None, True, missing_keys, [], [])

        assert len(missing_keys) == 0

        # Compare weights
        torch.testing.assert_close(experts1.gate_and_up_projs, experts2.gate_and_up_projs, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(experts1.down_projs, experts2.down_projs, rtol=1e-4, atol=1e-4)

    def test_grouped_experts_te_weight_setter_with_none(self, te_moe_config):
        """Test weight setters handle None gracefully."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        experts = GroupedExpertsTE(te_moe_config)
        self._materialize_weights(experts, device)

        # Get original weights
        original_gate_up = experts.gate_and_up_projs.clone()

        # Setting None should be a no-op
        experts.gate_and_up_projs = None
        experts.down_projs = None

        # Weights should be unchanged
        torch.testing.assert_close(experts.gate_and_up_projs, original_gate_up, rtol=1e-4, atol=1e-4)

    def test_grouped_experts_te_init_weights(self, te_moe_config):
        """Test init_weights method."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        experts = GroupedExpertsTE(te_moe_config)
        self._materialize_weights(experts, device)

        # Get weights before init
        old_gate_up = experts.gate_and_up_projs.clone()

        # Initialize weights
        experts.init_weights(device, init_std=0.02)

        # Weights should have changed
        new_gate_up = experts.gate_and_up_projs
        assert not torch.equal(old_gate_up, new_gate_up)

    def test_grouped_experts_te_relu2_init(self):
        """Test GroupedExpertsTE initialization with ReLU² (non-gated)."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        config = MoEConfig(
            n_routed_experts=4,
            n_shared_experts=0,
            n_activated_experts=2,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=False,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            dim=64,
            inter_dim=128,
            moe_inter_dim=128,
            norm_topk_prob=False,
            router_bias=False,
            expert_bias=False,
            expert_activation="relu2",
            dtype=torch.bfloat16,
        )
        experts = GroupedExpertsTE(config)

        assert experts.is_gated is False
        # gate_up_linear out_features should be moe_inter_dim (not 2*moe_inter_dim)
        assert experts.gate_up_linear.out_features == config.moe_inter_dim

    def test_grouped_experts_te_relu2_weight_shapes(self):
        """Test GroupedExpertsTE weight shapes with ReLU² (non-gated)."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        config = MoEConfig(
            n_routed_experts=4,
            n_shared_experts=0,
            n_activated_experts=2,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=False,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            dim=64,
            inter_dim=128,
            moe_inter_dim=128,
            norm_topk_prob=False,
            router_bias=False,
            expert_bias=False,
            expert_activation="relu2",
            dtype=torch.bfloat16,
        )
        experts = GroupedExpertsTE(config)
        self._materialize_weights(experts, device)

        # gate_and_up_projs: [n_experts, dim, moe_inter_dim] (not 2*moe_inter_dim)
        gate_up = experts.gate_and_up_projs
        assert gate_up.shape == (config.n_routed_experts, config.dim, config.moe_inter_dim)

        # down_projs: [n_experts, moe_inter_dim, dim] (same for gated and non-gated)
        down = experts.down_projs
        assert down.shape == (config.n_routed_experts, config.moe_inter_dim, config.dim)

    def test_grouped_experts_te_relu2_with_bias(self):
        """Test GroupedExpertsTE with ReLU² and bias uses smaller gate_up_proj_bias."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        config = MoEConfig(
            n_routed_experts=4,
            n_shared_experts=0,
            n_activated_experts=2,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=False,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            dim=64,
            inter_dim=128,
            moe_inter_dim=128,
            norm_topk_prob=False,
            router_bias=False,
            expert_bias=True,
            expert_activation="relu2",
            dtype=torch.bfloat16,
        )
        experts = GroupedExpertsTE(config)
        self._materialize_weights(experts, device)

        # gate_up_proj_bias: [n_experts, moe_inter_dim] (not 2*moe_inter_dim)
        gate_up_bias = experts.gate_up_proj_bias
        assert gate_up_bias.shape == (config.n_routed_experts, config.moe_inter_dim)

        # down_proj_bias: [n_experts, dim]
        down_bias = experts.down_proj_bias
        assert down_bias.shape == (config.n_routed_experts, config.dim)

    def test_grouped_experts_te_relu2_state_dict(self):
        """Test state_dict with ReLU² returns correct shapes."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        config = MoEConfig(
            n_routed_experts=4,
            n_shared_experts=0,
            n_activated_experts=2,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=False,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            dim=64,
            inter_dim=128,
            moe_inter_dim=128,
            norm_topk_prob=False,
            router_bias=False,
            expert_bias=False,
            expert_activation="relu2",
            dtype=torch.bfloat16,
        )
        experts = GroupedExpertsTE(config)
        self._materialize_weights(experts, device)

        state = experts.state_dict()

        assert "gate_and_up_projs" in state
        assert "down_projs" in state

        # ReLU² uses moe_inter_dim, not 2*moe_inter_dim
        assert state["gate_and_up_projs"].shape == (config.n_routed_experts, config.dim, config.moe_inter_dim)
        assert state["down_projs"].shape == (config.n_routed_experts, config.moe_inter_dim, config.dim)

    def test_grouped_experts_te_relu2_load_state_dict_roundtrip(self):
        """Test state_dict -> load_state_dict roundtrip with ReLU²."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        config = MoEConfig(
            n_routed_experts=4,
            n_shared_experts=0,
            n_activated_experts=2,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=False,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            dim=64,
            inter_dim=128,
            moe_inter_dim=128,
            norm_topk_prob=False,
            router_bias=False,
            expert_bias=False,
            expert_activation="relu2",
            dtype=torch.bfloat16,
        )

        # Create first instance with known weights
        experts1 = GroupedExpertsTE(config)
        self._materialize_weights(experts1, device)
        with torch.no_grad():
            for i in range(experts1.gate_up_linear.num_gemms):
                getattr(experts1.gate_up_linear, f"weight{i}").normal_(0, 0.02)
                getattr(experts1.down_linear, f"weight{i}").normal_(0, 0.02)

        state = experts1.state_dict()

        # Load into second instance
        experts2 = GroupedExpertsTE(config)
        self._materialize_weights(experts2, device)
        missing_keys = []
        experts2._load_from_state_dict(state, "", None, True, missing_keys, [], [])

        assert len(missing_keys) == 0
        torch.testing.assert_close(experts1.gate_and_up_projs, experts2.gate_and_up_projs, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(experts1.down_projs, experts2.down_projs, rtol=1e-4, atol=1e-4)

    def test_grouped_experts_te_relu2_memory_efficiency(self):
        """Test that TE ReLU² uses ~50% less memory for up projection than SwiGLU."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        base_kwargs = dict(
            n_routed_experts=4,
            n_shared_experts=0,
            n_activated_experts=2,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=False,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            dim=64,
            inter_dim=128,
            moe_inter_dim=128,
            norm_topk_prob=False,
            router_bias=False,
            expert_bias=False,
            dtype=torch.bfloat16,
        )

        relu2_experts = GroupedExpertsTE(MoEConfig(**base_kwargs, expert_activation="relu2"))
        swiglu_experts = GroupedExpertsTE(MoEConfig(**base_kwargs, expert_activation="swiglu"))

        # ReLU² gate_up_linear out_features should be half of SwiGLU's
        assert relu2_experts.gate_up_linear.out_features * 2 == swiglu_experts.gate_up_linear.out_features

    def test_grouped_experts_te_relu2_init_token_dispatcher(self):
        """Test init_token_dispatcher with ReLU² creates correctly sized linear layers."""
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        config = MoEConfig(
            n_routed_experts=4,
            n_shared_experts=0,
            n_activated_experts=2,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=False,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            dim=64,
            inter_dim=128,
            moe_inter_dim=128,
            norm_topk_prob=False,
            router_bias=False,
            expert_bias=False,
            expert_activation="relu2",
            dtype=torch.bfloat16,
        )
        experts = GroupedExpertsTE(config)

        # Before init_token_dispatcher, out_features should be moe_inter_dim
        assert experts.gate_up_linear.out_features == config.moe_inter_dim

        mock_mesh = Mock()
        mock_mesh.size.return_value = 2
        mock_mesh.get_local_rank.return_value = 0
        mock_mesh.get_group.return_value = Mock()
        mock_mesh.mesh_dim_names = ("ep",)

        with patch("nemo_automodel.components.moe.experts.MoEFlexTokenDispatcher") as mock_dispatcher:
            mock_dispatcher.return_value = Mock()
            experts.init_token_dispatcher(mock_mesh)

            # After init_token_dispatcher, out_features should still be moe_inter_dim (not 2*)
            assert experts.gate_up_linear.out_features == config.moe_inter_dim
            assert experts.gate_up_linear.num_gemms == config.n_routed_experts // 2

    def test_grouped_experts_te_zero_routed_tokens_grads_all_local_experts(self, te_moe_config):
        """All local expert params must get (zero) grads when no tokens are routed locally.

        Grouped GEMM produces explicit zero gradients for every local expert.
        The zero-token fallback must do the same: a parameter left with
        ``grad=None`` skips momentum decay, decoupled weight decay, and its
        optimizer step, so its optimizer state silently diverges from ranks
        that did receive tokens.
        """
        from nemo_automodel.components.moe.experts import GroupedExpertsTE

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        experts = GroupedExpertsTE(te_moe_config)
        self._materialize_weights(experts, device)

        num_tokens = 4
        x = torch.randn(num_tokens, te_moe_config.dim, dtype=te_moe_config.dtype, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, te_moe_config.n_activated_experts, device=device)
        indices = torch.zeros(num_tokens, te_moe_config.n_activated_experts, dtype=torch.long, device=device)

        # Simulate an EP step where the dispatcher hands this rank zero tokens.
        empty_hidden = torch.zeros(0, te_moe_config.dim, dtype=te_moe_config.dtype, device=device)
        empty_probs = torch.zeros(0, dtype=te_moe_config.dtype, device=device)
        zero_splits = [0] * te_moe_config.n_routed_experts
        dispatcher = Mock()
        dispatcher.token_permutation2 = Mock(return_value=(empty_hidden, zero_splits, empty_probs))
        dispatcher.token_unpermutation = Mock(side_effect=lambda output: output)
        experts.token_dispatcher = dispatcher
        experts.ep_size = 1

        y = experts(x, token_mask, weights, indices)
        y.sum().backward()

        params = list(experts.gate_up_linear.parameters()) + list(experts.down_linear.parameters())
        assert len(params) == 2 * te_moe_config.n_routed_experts
        for param in params:
            assert param.grad is not None, "expert parameter received no gradient in the zero-token fallback"
            assert torch.count_nonzero(param.grad) == 0


class TestPermuteTokensForGroupedMM:
    """Test _permute_tokens_for_grouped_mm helper function."""

    def test_basic_permutation(self, device):
        """Test tokens are sorted by expert and outputs have correct shapes."""
        n_local_experts = 4
        num_tokens = 8
        topk = 2
        indices = torch.tensor(
            [[0, 1], [2, 3], [0, 2], [1, 3], [0, 1], [2, 3], [0, 2], [1, 3]],
            device=device,
        )
        weights = torch.rand(num_tokens, topk, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)

        sorted_ids, sorted_weights, tpe, offs = _permute_tokens_for_grouped_mm(
            indices, weights, token_mask, n_local_experts, experts_start_idx=0
        )

        # All 16 slots should be assigned (8 tokens * topk=2, all local)
        assert sorted_ids.shape[0] == num_tokens * topk
        assert sorted_weights.shape == sorted_ids.shape
        assert tpe.shape == (n_local_experts,)
        assert offs.shape == (n_local_experts,)
        assert offs.dtype == torch.int32
        assert tpe.sum().item() == num_tokens * topk
        # offs is cumulative sum
        torch.testing.assert_close(offs, tpe.cumsum(0).to(torch.int32))

    def test_expert_offset(self, device):
        """Test that experts_start_idx correctly filters to local experts."""
        # 8 experts total, local experts are 4..7
        indices = torch.tensor([[0, 5], [3, 7], [4, 6]], device=device)
        weights = torch.ones(3, 2, device=device)
        token_mask = torch.ones(3, dtype=torch.bool, device=device)

        sorted_ids, sorted_weights, tpe, offs = _permute_tokens_for_grouped_mm(
            indices, weights, token_mask, n_local_experts=4, experts_start_idx=4
        )

        # Only experts 4,5,6,7 are local. Assignments: token0->5, token1->7, token2->4, token2->6
        assert tpe.sum().item() == 4
        assert tpe[0].item() == 1  # expert 4: token2
        assert tpe[1].item() == 1  # expert 5: token0
        assert tpe[2].item() == 1  # expert 6: token2
        assert tpe[3].item() == 1  # expert 7: token1

    def test_masked_tokens_excluded(self, device):
        """Test that masked tokens are excluded from permutation."""
        indices = torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1]], device=device)
        weights = torch.ones(4, 2, device=device)
        token_mask = torch.tensor([True, True, False, False], device=device)

        sorted_ids, sorted_weights, tpe, offs = _permute_tokens_for_grouped_mm(
            indices, weights, token_mask, n_local_experts=2, experts_start_idx=0
        )

        # Only first 2 tokens are valid -> 4 assignments (2 tokens * topk=2)
        assert tpe.sum().item() == 4

    def test_no_local_tokens(self, device):
        """Test when no tokens route to local experts."""
        # Local experts 0..1, all indices go to experts 2,3
        indices = torch.tensor([[2, 3], [2, 3]], device=device)
        weights = torch.ones(2, 2, device=device)
        token_mask = torch.ones(2, dtype=torch.bool, device=device)

        sorted_ids, sorted_weights, tpe, offs = _permute_tokens_for_grouped_mm(
            indices, weights, token_mask, n_local_experts=2, experts_start_idx=0
        )

        assert tpe.sum().item() == 0
        assert sorted_ids.shape[0] == 0

    def test_weights_preserved(self, device):
        """Test that sorted weights correspond to the correct tokens."""
        indices = torch.tensor([[1, 0]], device=device)  # token 0 -> expert 1 (slot0), expert 0 (slot1)
        weights = torch.tensor([[0.7, 0.3]], device=device)
        token_mask = torch.ones(1, dtype=torch.bool, device=device)

        sorted_ids, sorted_slots, sorted_weights, tpe, offs = _permute_tokens_for_grouped_mm(
            indices,
            weights,
            token_mask,
            n_local_experts=2,
            experts_start_idx=0,
            return_slot_ids=True,
        )

        # Sorted by expert: expert 0 first (weight 0.3), expert 1 second (weight 0.7)
        assert tpe[0].item() == 1  # expert 0
        assert tpe[1].item() == 1  # expert 1
        torch.testing.assert_close(sorted_slots, torch.tensor([1, 0], device=device))
        torch.testing.assert_close(sorted_weights[0], torch.tensor(0.3, device=device))
        torch.testing.assert_close(sorted_weights[1], torch.tensor(0.7, device=device))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for torch._grouped_mm")
class TestGroupedMM:
    """Test GroupedExperts with torch._grouped_mm backend (use_torch_mm=True)."""

    @pytest.fixture
    def torch_mm_backend(self):
        return BackendConfig(experts="torch_mm", dispatcher="torch")

    @pytest.fixture
    def torch_mm_config(self):
        return MoEConfig(
            n_routed_experts=4,
            n_shared_experts=0,
            n_activated_experts=2,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=False,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            dim=64,
            inter_dim=128,
            moe_inter_dim=128,
            norm_topk_prob=False,
            router_bias=False,
            expert_bias=False,
            expert_activation="swiglu",
            activation_alpha=1.702,
            activation_limit=7.0,
            dtype=torch.bfloat16,
        )

    @pytest.fixture
    def torch_mm_config_with_bias(self, torch_mm_config):
        torch_mm_config.expert_bias = True
        return torch_mm_config

    @staticmethod
    def _unwrap_compiled(fn):
        """Unwrap a torch.compile decorated function to its eager version."""
        from functools import partial

        if isinstance(fn, partial):
            inner = TestGroupedMM._unwrap_compiled(fn.func)
            if inner is not fn.func:
                return partial(inner, *fn.args, **fn.keywords)
            return fn
        if hasattr(fn, "_torchdynamo_orig_callable"):
            return fn._torchdynamo_orig_callable
        return fn

    def _init_experts(self, config, backend, device):
        """Create and initialize GroupedExperts on device."""
        experts = GroupedExperts(config, backend=backend).to(device)
        with torch.no_grad():
            experts.gate_and_up_projs.normal_(0, 0.02)
            experts.down_projs.normal_(0, 0.02)
            if experts.expert_bias:
                experts.gate_up_proj_bias.zero_()
                experts.down_proj_bias.zero_()
        # Use eager (non-compiled) activation functions to avoid recompilation issues in tests
        experts.expert_activation_grouped = self._unwrap_compiled(experts.expert_activation_grouped)
        return experts

    def test_init_sets_use_torch_mm(self, torch_mm_config, torch_mm_backend):
        """Test that torch_mm selects the native grouped operation."""
        experts = GroupedExperts(torch_mm_config, backend=torch_mm_backend)
        assert experts.use_torch_mm is True
        assert hasattr(experts, "expert_activation_grouped")

    def test_gmm_alias_selects_grouped_mm(self, torch_mm_config):
        """Test that the deprecated backend name remains a compatibility alias."""
        with pytest.warns(FutureWarning, match="experts='gmm' is deprecated"):
            backend = BackendConfig(experts="gmm", dispatcher="torch")
        assert GroupedExperts(torch_mm_config, backend=backend).use_torch_mm is True

    def test_init_without_backend_disables_grouped_mm(self, torch_mm_config):
        """Test that grouped MM is disabled without a backend."""
        experts = GroupedExperts(torch_mm_config)
        assert experts.use_torch_mm is False
        # expert_activation_grouped is always initialized (used by both loop and grouped_mm paths)
        assert hasattr(experts, "expert_activation_grouped")

    def test_forward_shape(self, torch_mm_config, torch_mm_backend, device):
        """Test grouped_mm forward produces correct output shape."""
        experts = self._init_experts(torch_mm_config, torch_mm_backend, device)

        num_tokens = 16
        x = torch.randn(num_tokens, torch_mm_config.dim, dtype=torch.bfloat16, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, torch_mm_config.n_activated_experts, dtype=torch.bfloat16, device=device)
        indices = torch.randint(
            0, torch_mm_config.n_routed_experts, (num_tokens, torch_mm_config.n_activated_experts), device=device
        )

        output = experts(x, token_mask, weights, indices)

        assert output.shape == x.shape
        assert output.device == device
        assert not torch.isnan(output).any()

    def test_forward_with_bias(self, torch_mm_config_with_bias, torch_mm_backend, device):
        """Test grouped_mm forward with expert bias."""
        experts = self._init_experts(torch_mm_config_with_bias, torch_mm_backend, device)

        num_tokens = 16
        x = torch.randn(
            num_tokens,
            torch_mm_config_with_bias.dim,
            dtype=torch.bfloat16,
            device=device,
            requires_grad=True,
        )
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(
            num_tokens, torch_mm_config_with_bias.n_activated_experts, dtype=torch.bfloat16, device=device
        )
        indices = torch.randint(
            0,
            torch_mm_config_with_bias.n_routed_experts,
            (num_tokens, torch_mm_config_with_bias.n_activated_experts),
            device=device,
        )

        output = experts(x, token_mask, weights, indices)

        assert output.shape == x.shape
        assert not torch.isnan(output).any()

        output.sum().backward()
        assert x.grad is not None
        assert experts.gate_up_proj_bias.grad is not None
        assert experts.down_proj_bias.grad is not None

    def test_forward_matches_loop_path(self, torch_mm_config, torch_mm_backend, device):
        """Test that torch_mm and loop paths produce similar outputs."""
        torch_mm_config.dtype = torch.float32

        experts_mm = self._init_experts(torch_mm_config, torch_mm_backend, device)
        experts_loop = GroupedExperts(torch_mm_config).to(device)
        experts_loop.expert_activation_grouped = self._unwrap_compiled(experts_loop.expert_activation_grouped)
        # Copy weights
        with torch.no_grad():
            experts_loop.gate_and_up_projs.copy_(experts_mm.gate_and_up_projs)
            experts_loop.down_projs.copy_(experts_mm.down_projs)

        num_tokens = 16
        x = torch.randn(num_tokens, torch_mm_config.dim, dtype=torch.float32, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, torch_mm_config.n_activated_experts, dtype=torch.float32, device=device)
        indices = torch.randint(
            0, torch_mm_config.n_routed_experts, (num_tokens, torch_mm_config.n_activated_experts), device=device
        )

        out_mm = experts_mm(x, token_mask, weights, indices)
        out_loop = experts_loop(x, token_mask, weights, indices)

        torch.testing.assert_close(out_mm, out_loop, rtol=1e-3, atol=1e-3)

    def test_backward(self, torch_mm_config, torch_mm_backend, device):
        """Test backward pass completes and produces gradients."""
        torch_mm_config.dtype = torch.float32
        experts = self._init_experts(torch_mm_config, torch_mm_backend, device)

        num_tokens = 8
        x = torch.randn(num_tokens, torch_mm_config.dim, dtype=torch.float32, device=device, requires_grad=True)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, torch_mm_config.n_activated_experts, dtype=torch.float32, device=device)
        indices = torch.randint(
            0, torch_mm_config.n_routed_experts, (num_tokens, torch_mm_config.n_activated_experts), device=device
        )

        output = experts(x, token_mask, weights, indices)
        loss = output.sum()
        loss.backward()

        assert x.grad is not None
        assert experts.gate_and_up_projs.grad is not None
        assert experts.down_projs.grad is not None

    def test_zero_active_experts(self, torch_mm_config, torch_mm_backend, device):
        """Test grouped_mm path when no tokens route to any expert."""
        torch_mm_config.dtype = torch.float32
        experts = self._init_experts(torch_mm_config, torch_mm_backend, device)

        num_tokens = 8
        x = torch.randn(num_tokens, torch_mm_config.dim, dtype=torch.float32, device=device, requires_grad=True)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, torch_mm_config.n_activated_experts, dtype=torch.float32, device=device)
        # Route all tokens to non-existent experts
        indices = torch.full(
            (num_tokens, torch_mm_config.n_activated_experts),
            fill_value=torch_mm_config.n_routed_experts + 100,
            dtype=torch.long,
            device=device,
        )

        output = experts(x, token_mask, weights, indices)

        assert output.shape == x.shape
        assert not torch.isnan(output).any()

        # Backward should still work (dummy computation for gradient flow)
        residual = x.mean(dim=-1, keepdim=True).expand_as(x)
        (output + residual).sum().backward()
        assert x.grad is not None

    def test_partial_token_mask(self, torch_mm_config, torch_mm_backend, device):
        """Test grouped_mm with partially masked tokens."""
        experts = self._init_experts(torch_mm_config, torch_mm_backend, device)

        num_tokens = 16
        x = torch.randn(num_tokens, torch_mm_config.dim, dtype=torch.bfloat16, device=device)
        token_mask = torch.zeros(num_tokens, dtype=torch.bool, device=device)
        token_mask[: num_tokens // 2] = True
        weights = torch.rand(num_tokens, torch_mm_config.n_activated_experts, dtype=torch.bfloat16, device=device)
        indices = torch.randint(
            0, torch_mm_config.n_routed_experts, (num_tokens, torch_mm_config.n_activated_experts), device=device
        )

        output = experts(x, token_mask, weights, indices)

        assert output.shape == x.shape
        assert not torch.isnan(output).any()

    def test_relu2_activation(self, torch_mm_backend, device):
        """Test grouped_mm with ReLU² (non-gated) activation."""
        config = MoEConfig(
            n_routed_experts=4,
            n_shared_experts=0,
            n_activated_experts=2,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=False,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            dim=64,
            inter_dim=128,
            moe_inter_dim=128,
            norm_topk_prob=False,
            router_bias=False,
            expert_bias=False,
            expert_activation="relu2",
            dtype=torch.bfloat16,
        )
        experts = self._init_experts(config, torch_mm_backend, device)

        num_tokens = 8
        x = torch.randn(num_tokens, config.dim, dtype=torch.bfloat16, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, config.n_activated_experts, dtype=torch.bfloat16, device=device)
        indices = torch.randint(0, config.n_routed_experts, (num_tokens, config.n_activated_experts), device=device)

        output = experts(x, token_mask, weights, indices)

        assert output.shape == x.shape
        assert not torch.isnan(output).any()

    def test_deepep_init_with_torch_mm(self, torch_mm_config, torch_mm_backend):
        """Test GroupedExpertsDeepEP initializes with torch_mm backend."""
        experts = GroupedExpertsDeepEP(torch_mm_config, backend=torch_mm_backend)
        assert experts.use_mxfp8 is False

    def test_deepep_init_without_backend_uses_native_gmm(self, torch_mm_config):
        """Test GroupedExpertsDeepEP defaults to native grouped MM."""
        experts = GroupedExpertsDeepEP(torch_mm_config)
        assert experts.use_mxfp8 is False


class TestTorchMMExpertsFwd:
    """Test _torch_mm_experts_fwd helper function."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for torch._grouped_mm")
    def test_basic_forward(self, device):
        """Test _torch_mm_experts_fwd produces correct shape output."""
        n_experts = 2
        dim = 32
        inter_dim = 64
        total_tokens = 6

        hidden = torch.randn(total_tokens, dim, dtype=torch.bfloat16, device=device)
        gate_up = torch.randn(n_experts, dim, inter_dim * 2, dtype=torch.bfloat16, device=device) * 0.02
        down = torch.randn(n_experts, inter_dim, dim, dtype=torch.bfloat16, device=device) * 0.02
        tpe = torch.tensor([3, 3], device=device)
        probs = torch.rand(total_tokens, 1, dtype=torch.float32, device=device)

        from nemo_automodel.components.moe.megatron.moe_utils import weighted_bias_swiglu_impl

        output = _torch_mm_experts_fwd(hidden, gate_up, down, tpe, probs, weighted_bias_swiglu_impl)

        assert output.shape == (total_tokens, dim)
        assert not torch.isnan(output).any()


class TestGroupedExpertsConvergenceFixes:
    """Test fixes for GroupedExperts convergence with expert parallelism.

    These tests verify:
    1. expert_activation_grouped is always initialized (needed for restructured loop path)
    2. Loop path uses WeightedSwiGLUFunction (matching DeepEP compute pattern)
    3. Float32 scatter_add accumulation with correct output dtype
    4. Backward gradient flow through both loop and grouped_mm paths
    """

    @pytest.fixture
    def config(self):
        return MoEConfig(
            n_routed_experts=4,
            n_shared_experts=0,
            n_activated_experts=2,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=False,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            dim=64,
            inter_dim=128,
            moe_inter_dim=128,
            norm_topk_prob=False,
            router_bias=False,
            expert_bias=False,
            expert_activation="swiglu",
            activation_alpha=1.702,
            activation_limit=7.0,
            dtype=torch.bfloat16,
        )

    @pytest.fixture
    def torch_mm_backend(self):
        return BackendConfig(experts="torch_mm", dispatcher="torch")

    @staticmethod
    def _unwrap_compiled(fn):
        from functools import partial

        if isinstance(fn, partial):
            inner = TestGroupedExpertsConvergenceFixes._unwrap_compiled(fn.func)
            if inner is not fn.func:
                return partial(inner, *fn.args, **fn.keywords)
            return fn
        if hasattr(fn, "_torchdynamo_orig_callable"):
            return fn._torchdynamo_orig_callable
        return fn

    def _init_experts(self, config, backend=None, device=None):
        experts = GroupedExperts(config, backend=backend)
        if device:
            experts = experts.to(device)
        with torch.no_grad():
            experts.gate_and_up_projs.normal_(0, 0.02)
            experts.down_projs.normal_(0, 0.02)
            if experts.expert_bias:
                experts.gate_up_proj_bias.zero_()
                experts.down_proj_bias.zero_()
        experts.expert_activation_grouped = self._unwrap_compiled(experts.expert_activation_grouped)
        return experts

    # --- Test 1: expert_activation_grouped always initialized ---

    def test_expert_activation_grouped_always_present(self, config):
        """expert_activation_grouped must be available for both loop and grouped_mm paths."""
        experts_no_backend = GroupedExperts(config)
        assert hasattr(experts_no_backend, "expert_activation_grouped")
        assert callable(experts_no_backend.expert_activation_grouped)

        experts_with_backend = GroupedExperts(config, backend=BackendConfig(experts="torch_mm", dispatcher="torch"))
        assert hasattr(experts_with_backend, "expert_activation_grouped")
        assert callable(experts_with_backend.expert_activation_grouped)

    # --- Test 2: Output dtype matches input dtype (float32 accumulation cast back) ---

    def test_output_dtype_matches_input_bf16(self, config, device):
        """Output should be bf16 when input is bf16 (float32 accumulation cast back)."""
        experts = self._init_experts(config, device=device)

        num_tokens = 8
        x = torch.randn(num_tokens, config.dim, dtype=torch.bfloat16, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, config.n_activated_experts, dtype=torch.bfloat16, device=device)
        indices = torch.randint(0, config.n_routed_experts, (num_tokens, config.n_activated_experts), device=device)

        output = experts(x, token_mask, weights, indices)
        assert output.dtype == torch.bfloat16

    def test_output_dtype_matches_input_fp32(self, config, device):
        """Output should be float32 when input is float32."""
        config.dtype = torch.float32
        experts = self._init_experts(config, device=device)

        num_tokens = 8
        x = torch.randn(num_tokens, config.dim, dtype=torch.float32, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, config.n_activated_experts, dtype=torch.float32, device=device)
        indices = torch.randint(0, config.n_routed_experts, (num_tokens, config.n_activated_experts), device=device)

        output = experts(x, token_mask, weights, indices)
        assert output.dtype == torch.float32

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for torch._grouped_mm")
    def test_output_dtype_grouped_mm_bf16(self, config, torch_mm_backend, device):
        """grouped_mm path output should be bf16 when input is bf16."""
        experts = self._init_experts(config, backend=torch_mm_backend, device=device)

        num_tokens = 8
        x = torch.randn(num_tokens, config.dim, dtype=torch.bfloat16, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, config.n_activated_experts, dtype=torch.bfloat16, device=device)
        indices = torch.randint(0, config.n_routed_experts, (num_tokens, config.n_activated_experts), device=device)

        output = experts(x, token_mask, weights, indices)
        assert output.dtype == torch.bfloat16

    # --- Test 3: Loop path matches grouped_mm (restructured to use WeightedSwiGLUFunction) ---

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for torch._grouped_mm")
    def test_loop_path_matches_grouped_mm_path(self, config, torch_mm_backend, device):
        """Loop path (restructured) should produce similar output to grouped_mm path."""
        config.dtype = torch.float32

        experts_mm = self._init_experts(config, backend=torch_mm_backend, device=device)
        experts_loop = self._init_experts(config, device=device)
        with torch.no_grad():
            experts_loop.gate_and_up_projs.copy_(experts_mm.gate_and_up_projs)
            experts_loop.down_projs.copy_(experts_mm.down_projs)

        num_tokens = 16
        x = torch.randn(num_tokens, config.dim, dtype=torch.float32, device=device)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, config.n_activated_experts, dtype=torch.float32, device=device)
        indices = torch.randint(0, config.n_routed_experts, (num_tokens, config.n_activated_experts), device=device)

        out_mm = experts_mm(x, token_mask, weights, indices)
        out_loop = experts_loop(x, token_mask, weights, indices)

        torch.testing.assert_close(out_mm, out_loop, rtol=1e-3, atol=1e-3)

    # --- Test 4: Backward produces correct gradients ---

    def test_loop_path_backward_all_params_have_grad(self, config, device):
        """Loop path backward should produce gradients for input and all expert params."""
        config.dtype = torch.float32
        experts = self._init_experts(config, device=device)

        num_tokens = 8
        x = torch.randn(num_tokens, config.dim, dtype=torch.float32, device=device, requires_grad=True)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, config.n_activated_experts, dtype=torch.float32, device=device)
        indices = torch.randint(0, config.n_routed_experts, (num_tokens, config.n_activated_experts), device=device)

        output = experts(x, token_mask, weights, indices)
        output.sum().backward()

        assert x.grad is not None, "Input x should have gradients"
        assert not torch.isnan(x.grad).any(), "Input gradients should not be NaN"
        assert experts.gate_and_up_projs.grad is not None, "gate_and_up_projs should have gradients"
        assert experts.down_projs.grad is not None, "down_projs should have gradients"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for torch._grouped_mm")
    def test_loop_and_grouped_mm_backward_gradients_match(self, config, torch_mm_backend, device):
        """Loop and grouped_mm paths should produce similar gradients."""
        config.dtype = torch.float32

        experts_mm = self._init_experts(config, backend=torch_mm_backend, device=device)
        experts_loop = self._init_experts(config, device=device)
        with torch.no_grad():
            experts_loop.gate_and_up_projs.copy_(experts_mm.gate_and_up_projs)
            experts_loop.down_projs.copy_(experts_mm.down_projs)

        num_tokens = 16
        x_mm = torch.randn(num_tokens, config.dim, dtype=torch.float32, device=device, requires_grad=True)
        x_loop = x_mm.detach().clone().requires_grad_(True)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, config.n_activated_experts, dtype=torch.float32, device=device)
        indices = torch.randint(0, config.n_routed_experts, (num_tokens, config.n_activated_experts), device=device)

        experts_mm(x_mm, token_mask, weights, indices).sum().backward()
        experts_loop(x_loop, token_mask, weights, indices).sum().backward()

        torch.testing.assert_close(x_mm.grad, x_loop.grad, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(
            experts_mm.gate_and_up_projs.grad, experts_loop.gate_and_up_projs.grad, rtol=1e-3, atol=1e-3
        )
        torch.testing.assert_close(experts_mm.down_projs.grad, experts_loop.down_projs.grad, rtol=1e-3, atol=1e-3)

    # --- Test 5: Loop path with bias ---

    def test_loop_path_with_bias_forward_and_backward(self, config, device):
        """Loop path should work correctly with expert bias."""
        config.dtype = torch.float32
        config.expert_bias = True
        experts = self._init_experts(config, device=device)

        num_tokens = 8
        x = torch.randn(num_tokens, config.dim, dtype=torch.float32, device=device, requires_grad=True)
        token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
        weights = torch.rand(num_tokens, config.n_activated_experts, dtype=torch.float32, device=device)
        indices = torch.randint(0, config.n_routed_experts, (num_tokens, config.n_activated_experts), device=device)

        output = experts(x, token_mask, weights, indices)
        assert output.shape == x.shape
        assert not torch.isnan(output).any()

        output.sum().backward()
        assert x.grad is not None
        assert experts.gate_up_proj_bias.grad is not None, "gate_up_proj_bias should have gradients"
        assert experts.down_projs.grad is not None


# ---------------------------------------------------------------------------
# BackendConfig.dispatcher_recompute_cache="moe_tail": the down projection skips
# its GEMM in a recompute whose combine is served from the cache
# ---------------------------------------------------------------------------


def _grouped_shapes():
    torch.manual_seed(0)
    x = torch.randn(48, 16, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(3, 16, 32, dtype=torch.bfloat16, requires_grad=True)
    offs = torch.tensor([16, 40, 48], dtype=torch.int32)
    return x, w, offs


@requires_grouped_mm
def test_down_proj_grouped_mm_matches_native_autograd_bitwise():
    from nemo_automodel.components.moe.experts import _DownProjGroupedMM

    x, w, offs = _grouped_shapes()
    out_ref = torch._grouped_mm(x, w, offs)
    grad = torch.randn_like(out_ref)
    out_ref.backward(grad)
    dx_ref, dw_ref = x.grad.clone(), w.grad.clone()
    x.grad = None
    w.grad = None

    out = _DownProjGroupedMM.apply(x, w, offs)
    assert torch.equal(out, out_ref)
    out.backward(grad)
    assert torch.equal(x.grad, dx_ref)
    assert torch.equal(w.grad, dw_ref)


@requires_grouped_mm
def test_down_proj_grouped_mm_skips_the_gemm_when_the_combine_is_cached(monkeypatch):
    import nemo_automodel.components.moe.experts as experts_module
    from nemo_automodel.components.moe.experts import _DownProjGroupedMM

    x, w, offs = _grouped_shapes()
    calls = []
    real_grouped_mm = torch._grouped_mm

    def counting_grouped_mm(*args, **kwargs):
        calls.append(tuple(t.shape for t in args[:2]))
        return real_grouped_mm(*args, **kwargs)

    monkeypatch.setattr(torch, "_grouped_mm", counting_grouped_mm)
    monkeypatch.setattr(experts_module, "hybridep_combine_output_cached", lambda: True)

    out = _DownProjGroupedMM.apply(x, w, offs)
    assert calls == []  # no forward GEMM
    assert out.shape == (48, 32) and out.dtype == torch.bfloat16
    # the backward still produces the real gradients from the saved inputs
    out.backward(torch.ones_like(out))
    assert len(calls) == 2
    assert x.grad is not None and w.grad is not None and w.grad.shape == w.shape


@requires_grouped_mm
def test_torch_mm_experts_fwd_defers_the_down_projection_only_when_asked(monkeypatch):
    import nemo_automodel.components.moe.experts as experts_module
    from nemo_automodel.components.moe.experts import _torch_mm_experts_fwd

    x, w_down, offs = _grouped_shapes()
    w_gate_up = torch.randn(3, 16, 2 * 16, dtype=torch.bfloat16, requires_grad=True)
    tokens_per_expert = torch.tensor([16, 24, 8])
    probs = torch.ones(48, 1, dtype=torch.bfloat16)

    def activation(h, p):
        a, b = h.chunk(2, dim=-1)
        return torch.nn.functional.silu(a) * b * p

    applied = []
    real_apply = experts_module._DownProjGroupedMM.apply
    monkeypatch.setattr(
        experts_module._DownProjGroupedMM, "apply", staticmethod(lambda *a: (applied.append(1), real_apply(*a))[1])
    )
    plain = _torch_mm_experts_fwd(x, w_gate_up, w_down, tokens_per_expert, probs, activation)
    assert applied == []
    deferred = _torch_mm_experts_fwd(x, w_gate_up, w_down, tokens_per_expert, probs, activation, defer_down_proj=True)
    assert applied == [1]
    assert torch.equal(plain, deferred)  # outside a cached recompute the deferred path computes the same GEMM


def _grouped_mm_outcome(fn, x, w, offs):
    """Forward + backward of ``fn(x, w, offs)``: the dtypes and values it produced, or the ``RuntimeError`` it raised."""
    x = x.detach().clone().requires_grad_(True)
    w = w.detach().clone().requires_grad_(True)
    try:
        out = fn(x, w, offs)
    except RuntimeError as err:
        return ("raises", type(err).__name__)
    grad_x, grad_w = torch.autograd.grad(out.float().square().sum(), (x, w))
    return ("ok", out.dtype, grad_x.dtype, grad_w.dtype, out, grad_x, grad_w)


@pytest.mark.parametrize(
    ("input_dtype", "param_dtype"),
    [(torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32), (torch.float32, torch.float32)],
    ids=["bf16-in_bf16-params", "bf16-in_fp32-params", "fp32-in_fp32-params"],
)
@requires_grouped_mm
def test_down_proj_grouped_mm_under_autocast_behaves_like_the_native_op(input_dtype, param_dtype):
    """``torch._grouped_mm`` has no autocast rule (no Autocast kernel is registered for it), so under BF16 autocast the
    Function must do exactly what the op does: compute in the dtypes it was given, return the gradients in those dtypes
    and reject a dtype mix -- never cast silently, never return another dtype. FP32 parameters under BF16 autocast are
    the AMP case: with BF16 inputs the op rejects the mix; with FP32 inputs the CPU kernel runs in FP32 while CUDA has no
    FP32 grouped GEMM -- the Function's outcome has to be the op's either way."""
    from nemo_automodel.components.moe.experts import _DownProjGroupedMM

    x, w, offs = _grouped_shapes()
    x, w = x.detach().to(input_dtype), w.detach().to(param_dtype)
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        ref = _grouped_mm_outcome(torch._grouped_mm, x, w, offs)
        got = _grouped_mm_outcome(_DownProjGroupedMM.apply, x, w, offs)
    assert got[0] == ref[0]
    if ref[0] == "ok":
        assert got[1:4] == ref[1:4]  # output dtype, input-gradient dtype, weight-gradient dtype
        assert all(torch.equal(a, b) for a, b in zip(got[4:], ref[4:]))
    if input_dtype == param_dtype == torch.bfloat16:
        assert ref[0] == "ok" and ref[1] == torch.bfloat16  # the training path runs and autocast leaves it alone


@pytest.mark.runtime_budget(30, hard_timeout=120, reason="torch.compile tracing of the expert forward, twice")
@requires_grouped_mm
def test_deferred_down_projection_compiles_like_the_plain_expert_forward():
    """``torch._dynamo.explain`` sees one graph and no graph break whether the down projection is the plain grouped GEMM
    (the merge base) or ``_DownProjGroupedMM``; ``fullgraph=True`` forward + backward match eager."""
    from nemo_automodel.components.moe.experts import _torch_mm_experts_fwd

    x, w_down, _ = _grouped_shapes()
    w_gate_up = torch.randn(3, 16, 2 * 16, dtype=torch.bfloat16, requires_grad=True)
    tokens_per_expert = torch.tensor([16, 24, 8])
    probs = torch.rand(48, 1, dtype=torch.bfloat16)

    def activation(h, p):
        a, b = h.chunk(2, dim=-1)
        return torch.nn.functional.silu(a) * b * p

    def experts_fwd(x, w_gate_up, w_down, defer):
        return _torch_mm_experts_fwd(x, w_gate_up, w_down, tokens_per_expert, probs, activation, defer_down_proj=defer)

    counts = {}
    for defer in (False, True):
        torch._dynamo.reset()
        explanation = torch._dynamo.explain(experts_fwd)(x, w_gate_up, w_down, defer)
        counts[defer] = (explanation.graph_count, explanation.graph_break_count)
    assert counts[True] == counts[False] == (1, 0), counts

    torch._dynamo.reset()
    compiled = torch.compile(experts_fwd, backend="eager", fullgraph=True)
    out_c = compiled(x, w_gate_up, w_down, True)
    grads_c = torch.autograd.grad(out_c.float().square().sum(), (x, w_gate_up, w_down))
    out_e = experts_fwd(x, w_gate_up, w_down, True)
    grads_e = torch.autograd.grad(out_e.float().square().sum(), (x, w_gate_up, w_down))
    assert torch.equal(out_c, out_e)
    for grad_c, grad_e in zip(grads_c, grads_e):
        torch.testing.assert_close(grad_c, grad_e)


class TestDispatcherRecomputeCacheKnob:
    def test_knob_is_read_from_backend(self, moe_config):
        backend = BackendConfig(experts="torch_mm", dispatcher="hybridep", dispatcher_recompute_cache="moe_tail")
        experts = GroupedExpertsDeepEP(moe_config, backend=backend)
        assert experts.dispatcher_recompute_cache == "moe_tail"

    def test_knob_defaults_to_none_without_backend(self, moe_config):
        assert GroupedExpertsDeepEP(moe_config).dispatcher_recompute_cache == "none"

    def test_moe_tail_rejects_router_weight_after_down(self, moe_config):
        backend = BackendConfig(experts="torch_mm", dispatcher="hybridep", dispatcher_recompute_cache="moe_tail")
        with pytest.raises(ValueError, match="moe_tail' requires apply_router_weight_after_down=False"):
            GroupedExpertsDeepEP(replace(moe_config, apply_router_weight_after_down=True), backend=backend)
        # the combine cache alone is fine with it
        combine_only = BackendConfig(experts="torch_mm", dispatcher="hybridep", dispatcher_recompute_cache="combine")
        GroupedExpertsDeepEP(replace(moe_config, apply_router_weight_after_down=True), backend=combine_only)

    def test_moe_tail_keeps_the_down_projection_for_a_post_expert_callback(self, moe_config, monkeypatch):
        """A post-expert callback reads the down projection's output: in a cached recompute the deferred (skipped)
        GEMM would hand it an uninitialised tensor and its backward would save garbage (review of #4395)."""
        import nemo_automodel.components.moe.experts as experts_module

        backend = BackendConfig(experts="torch_mm", dispatcher="hybridep", dispatcher_recompute_cache="moe_tail")
        experts = GroupedExpertsDeepEP(moe_config, backend=backend)
        args = TestGroupedExpertsDeepEP._prepare_forward_path(experts, num_tokens=3)
        with torch.no_grad():
            experts.gate_and_up_projs.normal_(std=0.01)
            experts.down_projs.normal_(std=0.01)

        def grouped_mm(value, weights, offs):
            """Multiply [tokens, input] grouped by expert with weights [experts, input, output] -> [tokens, output]."""
            starts = [0, *offs.tolist()]
            return torch.cat([value[starts[i] : starts[i + 1]] @ weights[i] for i in range(weights.shape[0])])

        monkeypatch.setattr(experts_module, "select_grouped_mm", lambda use_mxfp8: grouped_mm)
        monkeypatch.setattr(experts_module, "hybridep_combine_output_cached", lambda: True)  # a cached recompute
        deferred = []
        real_apply = experts_module._DownProjGroupedMM.apply
        monkeypatch.setattr(
            experts_module._DownProjGroupedMM, "apply", staticmethod(lambda *a: (deferred.append(1), real_apply(*a))[1])
        )
        with_callback = experts(*args[:4], post_expert_output=torch.tanh)
        assert deferred == []  # the GEMM ran: the callback saw real values
        experts.dispatcher_recompute_cache = "none"
        reference = experts(*args[:4], post_expert_output=torch.tanh)
        torch.testing.assert_close(with_callback, reference, rtol=0, atol=0)
        experts.dispatcher_recompute_cache = "moe_tail"
        experts(*args[:4])
        assert deferred == [1]  # with no reader of the output the GEMM is skipped as before


def _mock_eplb_mesh(size: int, rank: int = 0) -> Mock:
    """Describe logical ranks and device type while keeping tensors on CPU."""
    mesh = Mock(device_type="cuda")
    mesh.size.return_value = mesh.get_group.return_value.size.return_value = size
    mesh.get_local_rank.return_value = mesh.get_group.return_value.rank.return_value = rank
    return mesh


@pytest.fixture
def local_eplb_pool(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Keep the real planner and placement metadata while replacing device transport."""

    def make_pool(group: Mock, slots: int, up: tuple[int, int], down: tuple[int, int]) -> Mock:
        return Mock(
            weights=(torch.empty(0), torch.empty(0)),
            host=torch.empty((group.size(), slots), dtype=torch.int32),
            rank=group.rank(),
            group_rank=group.rank(),
            domain=group.size(),
            index_dtype=torch.long,
        )

    factory = Mock(side_effect=make_pool)
    monkeypatch.setattr(lb, "_pools", {})
    monkeypatch.setattr(lb, "ReplicaPool", factory)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda: SimpleNamespace(shared_memory_per_block_optin=232448)
    )
    return factory


def _local_visit_balancer(local: int, slots: int = 1, equal_rows: bool = False) -> lb.VisitBalancer:
    """Build the production balancer over the test pool."""
    return lb.VisitBalancer(
        _mock_eplb_mesh(2).get_group(),
        local,
        slots,
        (2, 2),
        (2, 2),
        compact_idle=True,
        alignment=1,
        equal_token_counts=equal_rows,
        planner="deepep",
        use_history=True,
    )


def test_pinned_eplb_placement_replays_each_visit_without_collectives(
    moe_config: MoEConfig,
    local_eplb_pool: Mock,
) -> None:
    """A cold visit and a planned visit replay their own IDs and placement."""
    from contextlib import nullcontext

    from nemo_automodel.components.moe.experts import _route_with_eplb
    from nemo_automodel.components.moe.parallelizer import _replay_eplb_placement_on_recompute

    backend = BackendConfig(
        experts="torch_mm",
        dispatcher="hybridep",
        eplb_replicas=1,
        eplb_trigger="history",
        eplb_planner="deepep",
    )
    experts = GroupedExpertsDeepEP(moe_config, backend=backend)
    balancer = _local_visit_balancer(4)
    experts.balancer = balancer
    ids = torch.tensor([[0, 1], [2, 3]])
    mask = torch.tensor([True, False])
    planned = torch.tensor([[0, 4], [-1, -1]])
    mapping = torch.tensor([[1], [-1]], dtype=torch.int32)
    plan = balancer.pool.buffer.lb_get_redundancy_mapping
    plan.return_value = planned, mapping
    balancer.enabled = [False, True]
    record, replay = _replay_eplb_placement_on_recompute(experts, lambda: (nullcontext(), nullcontext()))()
    with record:
        cold = _route_with_eplb(balancer, ids, mask)
        balancer.observe(0, torch.zeros(4, dtype=torch.int32), None, ids.numel())
        hot = _route_with_eplb(balancer, ids, mask)
    assert cold[0] is ids and cold[1] is None
    assert hot[0] is planned and isinstance(hot[1], lb.Placement)
    torch.testing.assert_close(plan.call_args.args[0], torch.tensor([[0, 1], [-1, -1]]))
    with replay:
        assert _route_with_eplb(balancer, ids, mask) is cold
        assert _route_with_eplb(balancer, ids, mask) is hot
    plan.assert_called_once()


@pytest.mark.parametrize("has_callback", [False, True])
@pytest.mark.parametrize("cache_hit", [False, True])
def test_eplb_moe_tail_defers_both_groups_only_without_callback(
    moe_config: MoEConfig,
    monkeypatch: pytest.MonkeyPatch,
    local_eplb_pool: Mock,
    has_callback: bool,
    cache_hit: bool,
) -> None:
    """The real placement skips the down projection only when nobody consumes its value."""
    from nemo_automodel.components.moe import experts as experts_module

    backend = BackendConfig(
        experts="torch_mm",
        dispatcher="hybridep",
        eplb_replicas=1,
        dispatcher_recompute_cache="moe_tail",
        eplb_trigger="history",
        eplb_planner="deepep",
    )
    experts = GroupedExpertsDeepEP(moe_config, backend=backend)
    x, mask, probs, ids, hidden, permuted_probs = TestGroupedExpertsDeepEP._prepare_forward_path(experts, 3)
    local = moe_config.n_routed_experts
    balancer = _local_visit_balancer(local)
    experts.balancer = balancer
    balancer.enabled = [True]
    mapping = torch.tensor([[local], [-1]], dtype=torch.int32)
    balancer.pool.buffer.lb_get_redundancy_mapping.return_value = ids, mapping
    counts = torch.zeros(local + 1, dtype=torch.int32)
    counts[0], counts[-1] = 1, 2
    experts.token_dispatcher.token_permutation2.return_value = hidden, counts, permuted_probs
    experts.expert_activation = lambda y, p: y
    calls = []

    def projection(rows, weight, owner, replica, placement, index, pending, skip, pair):
        assert pair is None
        calls.append((index, placement.rows, placement.replicas, skip))
        return rows

    monkeypatch.setattr(lb._Projection, "apply", projection)
    monkeypatch.setattr(experts_module, "hybridep_combine_output_cached", lambda: cache_hit)
    out = experts(x.bfloat16(), mask, probs, ids, post_expert_output=torch.tanh if has_callback else None)
    assert calls == [(0, 1, 1, False), (1, 1, 1, cache_hit and not has_callback)]
    torch.testing.assert_close(out, hidden.tanh() if has_callback else hidden)


@pytest.mark.parametrize(("equal_rows", "num_tokens"), [(True, 4), (True, 5), (False, 4)])
def test_hybridep_no_transfer_dispatch(
    moe_config: MoEConfig,
    monkeypatch: pytest.MonkeyPatch,
    local_eplb_pool: Mock,
    equal_rows: bool,
    num_tokens: int,
) -> None:
    """Use the matching owner dispatch and combine, including padding and short visits."""
    from nemo_automodel.components.moe import experts as experts_module

    backend = BackendConfig(
        experts="torch_mm",
        dispatcher="hybridep",
        eplb_replicas=2,
        dispatcher_equal_token_counts=equal_rows,
        eplb_trigger="history",
        eplb_planner="deepep",
    )
    experts = GroupedExpertsDeepEP(moe_config, backend=backend, dispatcher_backend="hybridep")
    args = TestGroupedExpertsDeepEP._prepare_forward_path(experts, num_tokens)
    experts.owner_dispatcher = experts.token_dispatcher
    experts.token_dispatcher = Mock()
    balancer = _local_visit_balancer(moe_config.n_routed_experts, 2, equal_rows)
    experts.balancer = balancer
    # A previously hot visit at the traffic limit must stay on the compact owner layout.
    short = equal_rows and num_tokens <= 4
    balancer.enabled = [short]
    args[1][-1] = False
    balancer.min_routes_per_rank = 4 * moe_config.n_activated_experts
    monkeypatch.setattr(experts_module, "_torch_mm_experts_fwd", lambda x, *a, **k: x)
    experts(*args[:4])
    balancer.pool.buffer.lb_get_redundancy_mapping.assert_not_called()
    assert (balancer.history == [None]) == short
    experts.token_dispatcher.token_permutation2.assert_not_called()
    experts.token_dispatcher.token_unpermutation.assert_not_called()
    experts.owner_dispatcher.token_permutation2.assert_called_once()
    experts.owner_dispatcher.token_unpermutation.assert_called_once()
    assert (experts.owner_dispatcher.token_permutation2.call_args.kwargs["token_indices"][-1] == -1).all()


def test_hybridep_aligned_placement_does_not_add_replicas(
    moe_config: MoEConfig,
    local_eplb_pool: Mock,
) -> None:
    """Keep compact owner IDs cold and pad only the hot dispatcher's physical stride."""
    moe_config.n_routed_experts = 128
    backend = BackendConfig(
        dispatcher="hybridep",
        experts="torch_mm",
        eplb_replicas=2,
        dispatcher_hybridep_permute_fusion=False,
        eplb_planner="deepep",
    )
    experts = GroupedExpertsDeepEP(moe_config, backend=backend, dispatcher_backend="hybridep")
    with patch("nemo_automodel.components.moe.experts.MoEFlexTokenDispatcher") as new:
        experts.init_token_dispatcher(_mock_eplb_mesh(4, 1))
    balancer = experts.balancer
    assert balancer.slots == 2
    ids = torch.tensor([0, 31, 32, 127, -1])
    assert balancer.owner_ids(ids) is ids
    # Vendor IDs use 32 owners + 2 replicas. HybridEP's row stride is 36.
    assert balancer.layout[[0, 31, 32, 33, 34, 133, -1]].tolist() == [0, 31, 32, 33, 36, 139, -1]
    assert [c.kwargs["num_local_experts"] for c in new.call_args_list] == [36, 32]
    assert [c.kwargs["max_num_local_experts"] for c in new.call_args_list] == [36, 36]


@pytest.mark.parametrize(
    ("local", "slots", "max_local", "width", "compact"),
    [(3, 2, 3, 8, False), (3, 1, 3, 4, False), (14, 2, 17, 20, False), (16, 2, 17, 20, True)],
)
@pytest.mark.parametrize("fused", [False, True])
def test_hybridep_global_stride_and_owner_eligibility(
    moe_config: MoEConfig,
    local_eplb_pool: Mock,
    local: int,
    slots: int,
    max_local: int,
    width: int,
    compact: bool,
    fused: bool,
) -> None:
    """Size the global allocation for the widest layer before the first dispatch."""
    moe_config.n_routed_experts = local * 2
    config = BackendConfig(
        dispatcher="hybridep",
        experts="torch_mm",
        eplb_replicas=slots,
        dispatcher_hybridep_permute_fusion=fused,
        eplb_planner="deepep",
    )
    experts = GroupedExpertsDeepEP(moe_config, backend=config, dispatcher_backend="hybridep")
    with patch("nemo_automodel.components.moe.experts.MoEFlexTokenDispatcher") as dispatcher:
        experts.init_token_dispatcher(_mock_eplb_mesh(2, 1), max_num_local_experts=max_local)
    assert all(c.kwargs["max_num_local_experts"] == width for c in dispatcher.call_args_list)
    assert experts.balancer.compact_idle == compact
    assert (experts.owner_dispatcher is not None) == compact


def test_hybridep_loop_replays_active_idle_dispatcher_pairs(
    moe_config: MoEConfig,
    monkeypatch: pytest.MonkeyPatch,
    local_eplb_pool: Mock,
) -> None:
    """Three visits replay their physical IDs and dispatcher choices in reverse call order."""
    from contextlib import nullcontext

    from nemo_automodel.components.moe import experts as experts_module
    from nemo_automodel.components.moe.parallelizer import _replay_eplb_placement_on_recompute

    backend = BackendConfig(
        experts="torch_mm",
        dispatcher="hybridep",
        eplb_replicas=2,
        eplb_trigger="history",
        eplb_planner="deepep",
    )
    experts = GroupedExpertsDeepEP(moe_config, backend=backend)
    x, mask, p, ids, hidden, scores = TestGroupedExpertsDeepEP._prepare_forward_path(experts, 2)
    wide = experts.token_dispatcher
    owner = Mock()
    owner.token_permutation2.return_value = wide.token_permutation2.return_value
    owner.token_unpermutation.side_effect = lambda y: y
    experts.owner_dispatcher = owner
    local = moe_config.n_routed_experts
    balancer = _local_visit_balancer(local, 2)
    experts.balancer = balancer
    balancer.enabled = [True, False, True]
    counts = torch.zeros(local + 2, dtype=torch.int32)
    counts[0], counts[local] = 1, 1
    wide.token_permutation2.return_value = hidden, counts, scores
    mapping = torch.tensor([[local, -1], [-1, -1]], dtype=torch.int32)
    plan = balancer.pool.buffer.lb_get_redundancy_mapping
    plan.side_effect = [(ids + 1, mapping), (ids + 2, mapping)]
    calls = Mock()
    calls.attach_mock(wide.token_unpermutation, "wide")
    calls.attach_mock(owner.token_unpermutation, "owner")
    monkeypatch.setattr(experts_module, "_torch_mm_experts_fwd", lambda value, *a, **kw: value)
    experts.expert_activation = lambda y, p: y
    placements = []

    def projection(rows, weight, owner_offsets, replica_offsets, placement, index, pending, skip, pair):
        assert pair is None
        if index == 0:
            placements.append(placement)
            if pending is not None:
                pending.wait()
                placement.copies = (torch.empty(0), torch.empty(0))
        return rows

    monkeypatch.setattr(lb._Projection, "apply", projection)
    contexts = [
        _replay_eplb_placement_on_recompute(experts, lambda: (nullcontext(), nullcontext()))() for _ in range(3)
    ]
    for record, _ in contexts:
        with record:
            experts(x.bfloat16(), mask, p, ids)
    # Re-enter the recipe's replay contexts with the same graph-task signal as checkpoint backward.
    with patch.object(torch._C, "_current_graph_task_id", return_value=0):
        for _, replay in reversed(contexts):
            with replay:
                experts(x.bfloat16(), mask, p, ids)
    assert plan.call_count == 2
    assert balancer.pool.buffer.lb_prefetch_weights.call_count == 2
    assert len(balancer.history) == 3
    assert placements[0] is placements[3] and placements[1] is placements[2] and placements[0] is not placements[1]
    assert [record[0] for record in calls.mock_calls] == ["wide", "owner", "wide"] * 2
    for actual, offset in zip(wide.token_permutation2.call_args_list, (1, 2, 2, 1), strict=True):
        torch.testing.assert_close(actual.kwargs["token_indices"], ids + offset)


def test_eplb_rejects_cpu_mesh_only_when_replication_requested(
    moe_config: MoEConfig,
) -> None:
    """A plain dispatcher supports CPU construction; GPU EPLB fails before loading DeepEP."""
    mesh = _mock_eplb_mesh(2)
    mesh.device_type = "cpu"
    for slots in (0, 1):
        config = BackendConfig(dispatcher="hybridep", experts="torch_mm", eplb_replicas=slots)
        experts = GroupedExpertsDeepEP(moe_config, backend=config, dispatcher_backend="hybridep")
        with patch("nemo_automodel.components.moe.experts.MoEFlexTokenDispatcher") as dispatcher:
            if slots:
                with pytest.raises(ValueError, match="CUDA expert-parallel mesh"):
                    experts.init_token_dispatcher(mesh)
                dispatcher.assert_not_called()
            else:
                experts.init_token_dispatcher(mesh)
                dispatcher.assert_called_once()
                assert experts.balancer is None


def test_eplb_configured_traffic_cutoff(moe_config: MoEConfig, local_eplb_pool: Mock) -> None:
    """The static shortcut and the next visit use the configured number of routes."""
    dispatcher = "hybridep"
    moe_config.n_routed_experts = 128
    backend = BackendConfig(
        experts="torch_mm",
        dispatcher=dispatcher,
        dispatcher_equal_token_counts=True,
        eplb_replicas=4,
        eplb_trigger="history",
        eplb_planner="deepep",
        eplb_min_routes_per_rank=8_192,
    )
    experts = GroupedExpertsDeepEP(moe_config, backend=backend, dispatcher_backend=dispatcher)
    with (
        patch("nemo_automodel.components.moe.experts.MoEFlexTokenDispatcher"),
    ):
        experts.init_token_dispatcher(_mock_eplb_mesh(4, 1))
    balancer = experts.balancer
    assert balancer.min_routes_per_rank == 8_192
    assert balancer._short_visit(8_192)
    assert not balancer._short_visit(8_193)


@pytest.mark.parametrize("replicas", [0, 2])
def test_te_replica_gemm_capability_at_initialization(moe_config, monkeypatch, replicas):
    from nemo_automodel.components.models.common import BackendConfig
    from nemo_automodel.components.moe import eplb_te
    from nemo_automodel.components.moe.experts import GroupedExpertsTE

    monkeypatch.setattr(eplb_te, "_has_grouped_gemm", True)
    monkeypatch.setattr(eplb_te, "_gemm", None)
    monkeypatch.setattr(GroupedExpertsTE, "_init_grouped_layers", lambda *args, **kwargs: None)
    backend = BackendConfig(experts="te", dispatcher="hybridep", eplb_replicas=replicas)
    if replicas:
        with pytest.raises(ImportError, match="general_grouped_gemm"):
            GroupedExpertsTE(moe_config, backend)
    else:
        GroupedExpertsTE(moe_config, backend)
