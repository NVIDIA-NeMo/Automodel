# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""CPU tests for Qwen3-Next RMSNorm and GDN gated-norm backend dispatch."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from transformers.models.qwen3_next.configuration_qwen3_next import Qwen3NextConfig
from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextRMSNormGated

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_5.layers import Qwen3_5FusedRMSNorm, Qwen3_5FusedRMSNormGated
from nemo_automodel.components.models.qwen3_next import layers
from nemo_automodel.components.models.qwen3_next.layers import (
    Qwen3NextBackendRMSNormGated,
    Qwen3NextFp32GatedDeltaNet,
    Qwen3NextRMSNorm,
)
from nemo_automodel.components.models.qwen3_next.model import Block
from nemo_automodel.components.moe.config import MoEConfig


def _fp32_rms_norm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute fp32 Gemma-style RMSNorm reference ``(1 + weight) * rms_norm(x)``.

    Args:
        x: Input tensor of shape ``[..., dim]``.
        weight: RMSNorm gain parameter of shape ``[dim]``.
        eps: Variance epsilon for numerical stability.

    Returns:
        Normalized tensor of shape ``[..., dim]`` cast back to ``x.dtype``.
    """
    out = x.float()
    out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps)
    return (out * (1.0 + weight.float())).type_as(x)


def _native_rms_norm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute ``F.rms_norm``-based Gemma-style RMSNorm reference ``(1 + weight) * rms_norm(x)``.

    Args:
        x: Input tensor of shape ``[..., dim]``.
        weight: RMSNorm gain parameter of shape ``[dim]``.
        eps: Variance epsilon for numerical stability.

    Returns:
        Normalized tensor of shape ``[..., dim]`` in ``x.dtype``.
    """
    out = F.rms_norm(x, (x.shape[-1],), eps=eps)
    return (out * (1.0 + weight)).type_as(x)


def _small_config(layer_type: str = "linear_attention") -> Qwen3NextConfig:
    return Qwen3NextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=16,
        rms_norm_eps=1e-6,
        layer_types=[layer_type],
    )


def _small_moe_config(cfg: Qwen3NextConfig) -> MoEConfig:
    return MoEConfig(
        dim=cfg.hidden_size,
        inter_dim=cfg.intermediate_size,
        moe_inter_dim=16,
        n_routed_experts=2,
        n_shared_experts=0,
        n_activated_experts=1,
        n_expert_groups=0,
        n_limited_groups=0,
        train_gate=False,
        gate_bias_update_factor=0.0,
        score_func="softmax",
        route_scale=1.0,
        aux_loss_coeff=0.0,
        norm_topk_prob=False,
    )


class TestRMSNormDispatch:
    def test_default_dispatch_matches_fp32_reference(self):
        torch.manual_seed(0)
        norm = Qwen3NextRMSNorm(dim=16, eps=1e-6)
        norm.reset_parameters()
        x = torch.randn(4, 8, 16, dtype=torch.float32)
        assert torch.allclose(norm(x), _fp32_rms_norm_reference(x, norm.weight, norm.eps), atol=1e-6)

    def test_default_dispatch_matches_fp32_reference_bf16(self):
        torch.manual_seed(0)
        norm = Qwen3NextRMSNorm(dim=16, eps=1e-6)
        norm.reset_parameters()
        x = torch.randn(4, 8, 16, dtype=torch.bfloat16)
        out = norm(x)
        assert out.dtype == torch.bfloat16
        expected = _fp32_rms_norm_reference(x, norm.weight, norm.eps)
        assert torch.allclose(out.float(), expected.float(), atol=1e-2)

    def test_native_dtype_matches_native_reference(self):
        torch.manual_seed(0)
        norm = Qwen3NextRMSNorm(dim=16, eps=1e-6, rms_norm="torch")
        norm.reset_parameters()
        x = torch.randn(4, 8, 16, dtype=torch.float32)
        assert norm._native is True
        assert torch.allclose(norm(x), _native_rms_norm_reference(x, norm.weight, norm.eps), atol=1e-6)

    def test_native_fp16_forward_and_backward_finite_and_matches_fp32_reference(self):
        torch.manual_seed(0)
        # Scale inputs above sqrt(fp16_max) ~= 256 so squaring in fp16 would overflow to Inf/NaN.
        x_base = torch.randn(4, 8, 16, dtype=torch.float16) * 300.0
        grad_out = torch.randn(4, 8, 16, dtype=torch.float16)

        norm_torch = Qwen3NextRMSNorm(dim=16, eps=1e-6, rms_norm="torch").to(torch.float16)
        norm_fp32 = Qwen3NextRMSNorm(dim=16, eps=1e-6, rms_norm="torch_fp32").to(torch.float16)
        with torch.no_grad():
            init_weight = torch.randn(16, dtype=torch.float16) * 0.1
            norm_torch.weight.copy_(init_weight)
            norm_fp32.weight.copy_(init_weight)

        x_torch = x_base.clone().requires_grad_(True)
        out_torch = norm_torch(x_torch)
        out_torch.backward(grad_out)

        x_ref = x_base.clone().requires_grad_(True)
        out_ref = norm_fp32(x_ref)
        out_ref.backward(grad_out)

        assert out_torch.dtype == torch.float16
        assert torch.isfinite(out_torch).all()
        assert x_torch.grad is not None and torch.isfinite(x_torch.grad).all()
        assert norm_torch.weight.grad is not None and torch.isfinite(norm_torch.weight.grad).all()
        torch.testing.assert_close(out_torch.float(), out_ref.float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(x_torch.grad.float(), x_ref.grad.float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(norm_torch.weight.grad.float(), norm_fp32.weight.grad.float(), rtol=2e-2, atol=2e-2)

    def test_unsupported_rms_norm_backends_keep_fp32_core(self):
        for impl in ("te", "quack"):
            norm = Qwen3NextRMSNorm(dim=16, eps=1e-6, rms_norm=impl)
            assert norm._core is layers._rms_norm_fp32_core
            gated = Qwen3NextBackendRMSNormGated(16, eps=1e-6, rms_norm=impl)
            assert gated._core is layers._gated_norm_fp32_core


class TestGatedNorm:
    def _gdn(self, rms_norm: layers.RMSNormBackend = "torch_fp32") -> Qwen3NextFp32GatedDeltaNet:
        return Qwen3NextFp32GatedDeltaNet(_small_config("linear_attention"), layer_idx=0, rms_norm=rms_norm)

    def test_gdn_norm_is_swapped_and_weight_shared(self):
        gdn = self._gdn()
        assert isinstance(gdn.norm, Qwen3NextBackendRMSNormGated)
        assert isinstance(gdn.norm, Qwen3NextRMSNormGated)
        assert "norm.weight" in gdn.state_dict()

    def test_gdn_gated_norm_matches_hf_reference(self):
        torch.manual_seed(0)
        gdn = self._gdn()
        reference = Qwen3NextRMSNormGated(gdn.norm.weight.shape[0], eps=gdn.norm.variance_epsilon)
        reference.weight = gdn.norm.weight
        x = torch.randn(32, gdn.norm.weight.shape[0])
        gate = torch.randn(32, gdn.norm.weight.shape[0])
        assert torch.allclose(gdn.norm(x, gate), reference(x, gate), atol=1e-6)

    def test_gdn_gated_norm_native_backend_matches_scale_and_dtype(self):
        torch.manual_seed(0)
        gdn_fp32 = self._gdn(rms_norm="torch_fp32")
        gdn_native = self._gdn(rms_norm="torch")
        gdn_native.norm.weight = gdn_fp32.norm.weight
        x = torch.randn(32, gdn_fp32.norm.weight.shape[0], dtype=torch.bfloat16)
        gate = torch.randn(32, gdn_fp32.norm.weight.shape[0], dtype=torch.bfloat16)
        fp32_out = gdn_fp32.norm(x, gate)
        native_out = gdn_native.norm(x, gate)
        assert native_out.shape == fp32_out.shape
        assert native_out.dtype == fp32_out.dtype
        assert torch.allclose(native_out.float(), fp32_out.float(), rtol=0.05, atol=0.05)

    def test_gated_norm_native_fp16_forward_and_backward_finite_and_matches_fp32_reference(self):
        torch.manual_seed(0)
        # Scale hidden states above sqrt(fp16_max) ~= 256 so squaring in fp16 would overflow to Inf/NaN.
        x_base = torch.randn(32, 16, dtype=torch.float16) * 300.0
        gate_base = torch.randn(32, 16, dtype=torch.float16)
        grad_out = torch.randn(32, 16, dtype=torch.float16)

        norm_torch = Qwen3NextBackendRMSNormGated(16, eps=1e-6, rms_norm="torch").to(torch.float16)
        norm_fp32 = Qwen3NextBackendRMSNormGated(16, eps=1e-6, rms_norm="torch_fp32").to(torch.float16)
        with torch.no_grad():
            init_weight = torch.ones(16, dtype=torch.float16) + torch.randn(16, dtype=torch.float16) * 0.1
            norm_torch.weight.copy_(init_weight)
            norm_fp32.weight.copy_(init_weight)

        x_torch = x_base.clone().requires_grad_(True)
        gate_torch = gate_base.clone().requires_grad_(True)
        out_torch = norm_torch(x_torch, gate_torch)
        out_torch.backward(grad_out)

        x_ref = x_base.clone().requires_grad_(True)
        gate_ref = gate_base.clone().requires_grad_(True)
        out_ref = norm_fp32(x_ref, gate_ref)
        out_ref.backward(grad_out)

        assert out_torch.dtype == torch.float16
        assert torch.isfinite(out_torch).all()
        assert x_torch.grad is not None and torch.isfinite(x_torch.grad).all()
        assert gate_torch.grad is not None and torch.isfinite(gate_torch.grad).all()
        assert norm_torch.weight.grad is not None and torch.isfinite(norm_torch.weight.grad).all()
        torch.testing.assert_close(out_torch.float(), out_ref.float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(x_torch.grad.float(), x_ref.grad.float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(gate_torch.grad.float(), gate_ref.grad.float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(norm_torch.weight.grad.float(), norm_fp32.weight.grad.float(), rtol=2e-2, atol=2e-2)


class TestBlockAndAttentionPropagatesBackend:
    def test_attention_constructor_propagates_backend(self):
        cfg = _small_config("full_attention")
        backend = BackendConfig(
            linear="torch",
            attn="sdpa",
            rms_norm="torch",
            compile_norm=False,
            experts="torch",
            dispatcher="torch",
            fake_balanced_gate=False,
            enable_hf_state_dict_adapter=False,
        )
        attn = layers.Qwen3NextAttention(cfg, layer_idx=0, backend=backend)
        assert attn.q_norm._native is True
        assert attn.k_norm._native is True

    def test_block_propagates_backend_to_norms_and_gdn(self):
        cfg = _small_config("linear_attention")
        moe_cfg = _small_moe_config(cfg)
        backend = BackendConfig(
            linear="torch",
            attn="sdpa",
            rms_norm="torch",
            compile_norm=False,
            experts="torch",
            dispatcher="torch",
            fake_balanced_gate=False,
            enable_hf_state_dict_adapter=False,
        )
        block = Block(0, cfg, moe_cfg, backend)
        assert type(block.input_layernorm) is Qwen3NextRMSNorm
        assert type(block.post_attention_layernorm) is Qwen3NextRMSNorm
        assert type(block.linear_attn.norm) is Qwen3NextBackendRMSNormGated
        assert block.input_layernorm._native is True
        assert block.post_attention_layernorm._native is True
        assert block.linear_attn.norm._native is True

    @pytest.mark.parametrize("layer_type", ["linear_attention", "full_attention"])
    def test_block_compile_norm_installs_fused_norms_and_preserves_weight_identity(self, layer_type: str):
        cfg = _small_config(layer_type)
        moe_cfg = _small_moe_config(cfg)

        eager_backend = BackendConfig(
            linear="torch",
            attn="sdpa",
            rms_norm="torch_fp32",
            compile_norm=False,
            experts="torch",
            dispatcher="torch",
            fake_balanced_gate=False,
            enable_hf_state_dict_adapter=False,
        )
        block = Block(0, cfg, moe_cfg, eager_backend)
        input_weight = block.input_layernorm.weight
        post_weight = block.post_attention_layernorm.weight
        if layer_type == "linear_attention":
            gdn_weight = block.linear_attn.norm.weight
        else:
            q_weight = block.self_attn.q_norm.weight
            k_weight = block.self_attn.k_norm.weight

        block.install_fused_norms(cfg)

        assert isinstance(block.input_layernorm, Qwen3_5FusedRMSNorm)
        assert isinstance(block.post_attention_layernorm, Qwen3_5FusedRMSNorm)
        assert block.input_layernorm.weight is input_weight
        assert block.post_attention_layernorm.weight is post_weight
        if layer_type == "linear_attention":
            assert isinstance(block.linear_attn.norm, Qwen3_5FusedRMSNormGated)
            assert block.linear_attn.norm.weight is gdn_weight
        else:
            assert isinstance(block.self_attn.q_norm, Qwen3_5FusedRMSNorm)
            assert isinstance(block.self_attn.k_norm, Qwen3_5FusedRMSNorm)
            assert block.self_attn.q_norm.weight is q_weight
            assert block.self_attn.k_norm.weight is k_weight

        compiled_backend = BackendConfig(
            linear="torch",
            attn="sdpa",
            rms_norm="torch_fp32",
            compile_norm=True,
            experts="torch",
            dispatcher="torch",
            fake_balanced_gate=False,
            enable_hf_state_dict_adapter=False,
        )
        compiled_block = Block(0, cfg, moe_cfg, compiled_backend)
        assert isinstance(compiled_block.input_layernorm, Qwen3_5FusedRMSNorm)
        assert isinstance(compiled_block.post_attention_layernorm, Qwen3_5FusedRMSNorm)
        if layer_type == "linear_attention":
            assert isinstance(compiled_block.linear_attn.norm, Qwen3_5FusedRMSNormGated)
        else:
            assert isinstance(compiled_block.self_attn.q_norm, Qwen3_5FusedRMSNorm)
            assert isinstance(compiled_block.self_attn.k_norm, Qwen3_5FusedRMSNorm)
