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

from unittest.mock import patch

import torch
from transformers.models.qwen3_next.configuration_qwen3_next import Qwen3NextConfig
from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextRMSNormGated

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_next import layers
from nemo_automodel.components.models.qwen3_next.layers import (
    Qwen3NextBackendRMSNormGated,
    Qwen3NextFp32GatedDeltaNet,
    Qwen3NextRMSNorm,
)
from nemo_automodel.components.models.qwen3_next.model import Block
from nemo_automodel.components.moe.config import MoEConfig


def _fp32_rms_norm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    out = x.float()
    out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps)
    return (out * (1.0 + weight.float())).type_as(x)


def _native_rms_norm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return (out * (1.0 + weight)).type_as(x)


def _small_gdn_config() -> Qwen3NextConfig:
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
        layer_types=["linear_attention"],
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

    def test_configure_native_dtype_matches_native_reference(self):
        torch.manual_seed(0)
        norm = Qwen3NextRMSNorm(dim=16, eps=1e-6, rms_norm="torch")
        norm.reset_parameters()
        x = torch.randn(4, 8, 16, dtype=torch.float32)
        assert norm._native is True
        assert norm._compiled is False
        assert torch.allclose(norm(x), _native_rms_norm_reference(x, norm.weight, norm.eps), atol=1e-6)

    def test_configure_compiled_allclose_to_eager_fp32(self):
        torch.manual_seed(0)
        eager_norm = Qwen3NextRMSNorm(dim=16, eps=1e-6)
        eager_norm.reset_parameters()
        x = torch.randn(4, 8, 16, dtype=torch.float32)
        eager = eager_norm(x)
        compiled_norm = Qwen3NextRMSNorm(dim=16, eps=1e-6, rms_norm="torch_fp32", compile_norm=True)
        compiled_norm.reset_parameters()
        assert compiled_norm._compiled is True
        compiled = compiled_norm(x)
        assert torch.allclose(compiled, eager, atol=1e-6)

    def test_core_cache_compiles_once_per_setting(self):
        layers._resolve_rms_norm_core.cache_clear()
        layers._resolve_gated_norm_core.cache_clear()
        try:
            with patch.object(layers.torch, "compile", wraps=layers.torch.compile) as mock_compile:
                layers._resolve_rms_norm_core(False, True)
                layers._resolve_gated_norm_core(False, True)
                first_calls = mock_compile.call_count
                layers._resolve_rms_norm_core(False, True)
                layers._resolve_gated_norm_core(False, True)
            assert first_calls == 2
            assert mock_compile.call_count == first_calls
        finally:
            layers._resolve_rms_norm_core.cache_clear()
            layers._resolve_gated_norm_core.cache_clear()

    def test_unsupported_rms_norm_backends_keep_fp32_core(self):
        for impl in ("te", "quack"):
            norm = Qwen3NextRMSNorm(dim=16, eps=1e-6, rms_norm=impl)
            assert norm._core is layers._rms_norm_fp32_core
            gated = Qwen3NextBackendRMSNormGated(16, eps=1e-6, rms_norm=impl)
            assert gated._core is layers._gated_norm_fp32_core


class TestGatedNorm:
    def _gdn(self) -> Qwen3NextFp32GatedDeltaNet:
        return Qwen3NextFp32GatedDeltaNet(_small_gdn_config(), layer_idx=0)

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
        gdn = self._gdn()
        x = torch.randn(32, gdn.norm.weight.shape[0], dtype=torch.bfloat16)
        gate = torch.randn(32, gdn.norm.weight.shape[0], dtype=torch.bfloat16)
        fp32_out = gdn.norm(x, gate).clone()
        gdn.norm.configure(rms_norm="torch", compile_norm=False)
        native_out = gdn.norm(x, gate)
        assert native_out.shape == fp32_out.shape
        assert native_out.dtype == fp32_out.dtype
        assert torch.allclose(native_out.float(), fp32_out.float(), rtol=0.05, atol=0.05)


class TestBlockAndAttentionPropagatesBackend:
    def test_attention_constructor_propagates_backend(self):
        cfg = Qwen3NextConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=16,
            rms_norm_eps=1e-6,
            layer_types=["full_attention"],
        )
        backend = BackendConfig(
            linear="torch",
            attn="sdpa",
            rms_norm="torch",
            compile_norm=True,
            experts="torch",
            dispatcher="torch",
            fake_balanced_gate=False,
            enable_hf_state_dict_adapter=False,
        )
        attn = layers.Qwen3NextAttention(cfg, layer_idx=0, backend=backend)
        assert attn.q_norm._native is True
        assert attn.q_norm._compiled is True
        assert attn.k_norm._native is True
        assert attn.k_norm._compiled is True

    def test_block_propagates_backend_to_norms_and_gdn(self):
        cfg = _small_gdn_config()
        moe_cfg = MoEConfig(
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
        assert block.input_layernorm._native is True
        assert block.post_attention_layernorm._native is True
        assert block.linear_attn.norm._native is True
