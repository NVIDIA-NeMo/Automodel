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

"""CPU regression tests for Qwen3.5-MoE performance optimizations."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers.models.qwen3_5_moe")

from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

from nemo_automodel.components.datasets.packing import build_packed_sequence_metadata
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.packing import get_packing_capabilities
from nemo_automodel.components.models.qwen3_5.packing import prepare_gated_delta_packed_metadata
from nemo_automodel.components.models.qwen3_5_moe.cp_linear_attn import CPAwareGatedDeltaNet
from nemo_automodel.components.models.qwen3_5_moe.model import (
    Qwen3_5MoeBlock,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeTextModelBackend,
)
from nemo_automodel.components.models.qwen3_next.layers import Qwen3NextBackendRMSNormGated


def _tiny_qwen3_5_text_config() -> Qwen3_5MoeTextConfig:
    return Qwen3_5MoeTextConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=32,
        rms_norm_eps=1e-6,
        router_aux_loss_coef=0.01,
        pad_token_id=0,
        layer_types=["linear_attention", "full_attention"],
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        use_cache=False,
    )


def test_cp_aware_gdn_routes_norm_through_backend_dispatch():
    cfg = _tiny_qwen3_5_text_config()
    gdn_fp32 = CPAwareGatedDeltaNet(cfg, layer_idx=0, backend=BackendConfig(rms_norm="torch_fp32"))
    gdn_bf16 = CPAwareGatedDeltaNet(cfg, layer_idx=0, backend=BackendConfig(rms_norm="torch"))
    assert isinstance(gdn_fp32.norm, Qwen3NextBackendRMSNormGated)
    assert "norm.weight" in dict(gdn_fp32.named_parameters())

    x = torch.randn(8, 8, dtype=torch.bfloat16)
    gate = torch.randn(8, 8, dtype=torch.bfloat16)
    out_fp32 = gdn_fp32.norm(x, gate)
    out_bf16 = gdn_bf16.norm(x, gate)

    assert out_fp32.dtype == torch.bfloat16
    assert out_bf16.dtype == torch.bfloat16
    torch.testing.assert_close(out_bf16, out_fp32, atol=2e-2, rtol=2e-2)


def test_qwen3_5_moe_text_backend_propagates_norm_settings():
    cfg = _tiny_qwen3_5_text_config()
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
    model = Qwen3_5MoeTextModelBackend(cfg, backend)
    assert model.norm._native is True
    assert model.layers["0"].input_layernorm._native is True
    assert model.layers["0"].linear_attn.norm._native is True
    assert model.layers["1"].self_attn.q_norm._native is True


def test_qwen3_5_moe_get_packing_capabilities_te():
    model = Qwen3_5MoeForCausalLM.__new__(Qwen3_5MoeForCausalLM)
    torch.nn.Module.__init__(model)
    model.backend = BackendConfig(attn="te")
    caps = get_packing_capabilities("te", model=model)
    assert caps.packed_mask_type == "document_ids"
    assert caps.return_packed_sequence_metadata is True


def test_prepare_gated_delta_packed_metadata_precomputes_conv_seq_idx():
    padded_mask = torch.tensor([[1, 1, 2, 2, 0, 0]])
    padded_meta = build_packed_sequence_metadata(padded_mask)
    gdn_padded = prepare_gated_delta_packed_metadata(
        padded_mask,
        None,
        packed_token_indices=padded_meta["packed_token_indices"],
        cu_seqlens=padded_meta["cu_seqlens"],
    )
    assert gdn_padded is not None
    assert gdn_padded.has_padding is True
    assert gdn_padded.cu_seqlens_int32.dtype == torch.int32
    assert torch.equal(gdn_padded.conv_seq_idx, torch.tensor([[0, 0, 1, 1]], dtype=torch.int32))

    dense_mask = torch.tensor([[1, 1, 1, 2, 2, 2]])
    dense_meta = build_packed_sequence_metadata(dense_mask)
    gdn_dense = prepare_gated_delta_packed_metadata(
        dense_mask,
        None,
        packed_token_indices=dense_meta["packed_token_indices"],
        cu_seqlens=dense_meta["cu_seqlens"],
    )
    assert gdn_dense is not None
    assert gdn_dense.has_padding is False
    assert torch.equal(gdn_dense.conv_seq_idx, torch.tensor([[1, 1, 1, 2, 2, 2]], dtype=torch.int32))


@pytest.mark.parametrize("padded", [True, False])
def test_qwen3_5_moe_block_te_unpads_and_restores_shape(padded: bool):
    block = Qwen3_5MoeBlock.__new__(Qwen3_5MoeBlock)
    torch.nn.Module.__init__(block)
    block.layer_type = "full_attention"
    block.input_layernorm = torch.nn.Identity()
    block.post_attention_layernorm = torch.nn.Identity()
    captured: dict = {}

    def _mock_self_attn(x, *, freqs_cis, attention_mask=None, **kwargs):
        captured["x_shape"] = tuple(x.shape)
        captured["freqs_shape"] = tuple(freqs_cis.shape)
        captured["attention_mask"] = attention_mask
        captured["cu_seqlens"] = kwargs.get("cu_seqlens")
        return x

    block.self_attn = _mock_self_attn
    block.self_attn.backend = SimpleNamespace(attn="te")
    block._mlp = lambda *, x, padding_mask=None: torch.zeros_like(x)

    doc_mask = torch.tensor([[1, 1, 2, 2, 0, 0]]) if padded else torch.tensor([[1, 1, 1, 2, 2, 2]])
    meta = build_packed_sequence_metadata(doc_mask)
    x = torch.randn(1, 6, 8)
    freqs_cis = torch.randn(1, 6, 4)

    out = block(
        x,
        freqs_cis=freqs_cis,
        attention_mask=doc_mask,
        packed_token_indices=meta["packed_token_indices"],
        cu_seqlens=meta["cu_seqlens"],
    )
    expected_tokens = 4 if padded else 6
    assert captured["x_shape"] == (expected_tokens, 8)
    assert captured["freqs_shape"] == (expected_tokens, 4)
    assert captured["attention_mask"] is None
    assert captured["cu_seqlens"].dtype == torch.int32
    assert out.shape == x.shape
    torch.testing.assert_close(out[:, :expected_tokens], 2 * x[:, :expected_tokens])
    if padded:
        torch.testing.assert_close(out[:, 4:], x[:, 4:])
