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
from nemo_automodel.components.models.qwen3_5.layers import Qwen3_5FusedRMSNorm, Qwen3_5FusedRMSNormGated
from nemo_automodel.components.models.qwen3_5.packing import (
    prepare_gated_delta_packed_metadata,
    resolve_te_packed_metadata,
)
from nemo_automodel.components.models.qwen3_5_moe.cp_linear_attn import CPAwareGatedDeltaNet
from nemo_automodel.components.models.qwen3_5_moe.model import (
    Qwen3_5MoeBlock,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeMTPSublayer,
    Qwen3_5MoeTextModelBackend,
)
from nemo_automodel.components.models.qwen3_next.layers import Qwen3NextBackendRMSNormGated, Qwen3NextRMSNorm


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
    assert type(model.norm) is Qwen3NextRMSNorm
    assert model.norm._native is True
    assert model.layers["0"].input_layernorm._native is True
    assert model.layers["0"].linear_attn.norm._native is True
    assert model.layers["1"].self_attn.q_norm._native is True


def test_qwen3_5_moe_compile_norm_installs_fused_norms_and_preserves_weights():
    cfg = _tiny_qwen3_5_text_config()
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
    eager_model = Qwen3_5MoeTextModelBackend(cfg, eager_backend)
    assert type(eager_model.norm) is Qwen3NextRMSNorm

    # Verify Qwen3_5MoeBlock.install_fused_norms preserves weight identity for both layer types.
    lin_block = eager_model.layers["0"]
    lin_in_w = lin_block.input_layernorm.weight
    lin_post_w = lin_block.post_attention_layernorm.weight
    lin_gdn_w = lin_block.linear_attn.norm.weight
    lin_block.install_fused_norms(cfg)
    assert isinstance(lin_block.input_layernorm, Qwen3_5FusedRMSNorm)
    assert isinstance(lin_block.post_attention_layernorm, Qwen3_5FusedRMSNorm)
    assert isinstance(lin_block.linear_attn.norm, Qwen3_5FusedRMSNormGated)
    assert lin_block.input_layernorm.weight is lin_in_w
    assert lin_block.post_attention_layernorm.weight is lin_post_w
    assert lin_block.linear_attn.norm.weight is lin_gdn_w

    full_block = eager_model.layers["1"]
    full_in_w = full_block.input_layernorm.weight
    full_post_w = full_block.post_attention_layernorm.weight
    full_q_w = full_block.self_attn.q_norm.weight
    full_k_w = full_block.self_attn.k_norm.weight
    full_block.install_fused_norms(cfg)
    assert isinstance(full_block.input_layernorm, Qwen3_5FusedRMSNorm)
    assert isinstance(full_block.post_attention_layernorm, Qwen3_5FusedRMSNorm)
    assert isinstance(full_block.self_attn.q_norm, Qwen3_5FusedRMSNorm)
    assert isinstance(full_block.self_attn.k_norm, Qwen3_5FusedRMSNorm)
    assert full_block.input_layernorm.weight is full_in_w
    assert full_block.post_attention_layernorm.weight is full_post_w
    assert full_block.self_attn.q_norm.weight is full_q_w
    assert full_block.self_attn.k_norm.weight is full_k_w

    # Verify compile_norm=True installs fused norms across backbone, blocks, and MTP sublayer.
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
    compiled_model = Qwen3_5MoeTextModelBackend(cfg, compiled_backend)
    assert isinstance(compiled_model.norm, Qwen3_5FusedRMSNorm)
    assert isinstance(compiled_model.layers["0"].input_layernorm, Qwen3_5FusedRMSNorm)
    assert isinstance(compiled_model.layers["0"].post_attention_layernorm, Qwen3_5FusedRMSNorm)
    assert isinstance(compiled_model.layers["0"].linear_attn.norm, Qwen3_5FusedRMSNormGated)
    assert isinstance(compiled_model.layers["1"].input_layernorm, Qwen3_5FusedRMSNorm)
    assert isinstance(compiled_model.layers["1"].post_attention_layernorm, Qwen3_5FusedRMSNorm)
    assert isinstance(compiled_model.layers["1"].self_attn.q_norm, Qwen3_5FusedRMSNorm)
    assert isinstance(compiled_model.layers["1"].self_attn.k_norm, Qwen3_5FusedRMSNorm)

    mtp_compiled = Qwen3_5MoeMTPSublayer(
        layer_idx=cfg.num_hidden_layers,
        config=cfg,
        moe_config=compiled_model.moe_config,
        backend=compiled_backend,
        has_fusion=True,
        has_final_norm=True,
    )
    assert isinstance(mtp_compiled.input_layernorm, Qwen3_5FusedRMSNorm)
    assert isinstance(mtp_compiled.post_attention_layernorm, Qwen3_5FusedRMSNorm)
    assert isinstance(mtp_compiled.self_attn.q_norm, Qwen3_5FusedRMSNorm)
    assert isinstance(mtp_compiled.self_attn.k_norm, Qwen3_5FusedRMSNorm)
    assert isinstance(mtp_compiled.enorm, Qwen3_5FusedRMSNorm)
    assert isinstance(mtp_compiled.hnorm, Qwen3_5FusedRMSNorm)
    assert isinstance(mtp_compiled.final_layernorm, Qwen3_5FusedRMSNorm)

    mtp_eager = Qwen3_5MoeMTPSublayer(
        layer_idx=cfg.num_hidden_layers,
        config=cfg,
        moe_config=eager_model.moe_config,
        backend=eager_backend,
        has_fusion=True,
        has_final_norm=True,
    )
    assert type(mtp_eager.enorm) is Qwen3NextRMSNorm
    assert type(mtp_eager.hnorm) is Qwen3NextRMSNorm
    assert type(mtp_eager.final_layernorm) is Qwen3NextRMSNorm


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


def _make_full_attn_block(attn_backend: str, captured: dict) -> Qwen3_5MoeBlock:
    """Build a minimal full-attention ``Qwen3_5MoeBlock`` with stubbed submodules.

    Args:
        attn_backend: Attention backend name (e.g. ``"te"`` or ``"sdpa"``).
        captured: Dictionary mutated in-place to record ``self_attn`` and
            ``_mlp`` call inputs.

    Returns:
        Configured ``Qwen3_5MoeBlock`` instance suitable for CPU unit testing.
    """
    block = Qwen3_5MoeBlock.__new__(Qwen3_5MoeBlock)
    torch.nn.Module.__init__(block)
    block.layer_type = "full_attention"
    block.input_layernorm = torch.nn.Identity()
    block.post_attention_layernorm = torch.nn.Identity()

    def _mock_self_attn(
        x: torch.Tensor,
        *,
        freqs_cis: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        """Record attention inputs and echo ``x`` as the attention output.

        Args:
            x: Input hidden states of shape ``[tokens, hidden]`` (TE packed) or
                ``[batch, sequence, hidden]`` (SDPA/FA4).
            freqs_cis: Rotary embeddings of shape ``[tokens, rotary_dim]`` or
                ``[batch, sequence, rotary_dim]``.
            attention_mask: Optional attention mask passed to the backend.
            **kwargs: Additional attention arguments such as ``cu_seqlens`` of
                shape ``[documents + 1]``.

        Returns:
            Tensor matching ``x`` in shape and dtype.
        """
        captured["x_shape"] = tuple(x.shape)
        captured["freqs_shape"] = tuple(freqs_cis.shape)
        captured["attention_mask"] = attention_mask
        captured["cu_seqlens"] = kwargs.get("cu_seqlens")
        captured["packed_token_indices"] = kwargs.get("packed_token_indices")
        return x

    def _mock_mlp(*, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Record the MLP ``padding_mask`` and return zeros matching ``x``.

        Args:
            x: Post-attention hidden states of shape ``[tokens, hidden]`` or
                ``[batch, sequence, hidden]``.
            padding_mask: Optional boolean padding mask of shape ``[batch, sequence]``.

        Returns:
            Zero tensor matching ``x`` in shape and dtype.
        """
        captured["mlp_padding_mask"] = padding_mask
        return torch.zeros_like(x)

    block.self_attn = _mock_self_attn
    block.self_attn.backend = SimpleNamespace(attn=attn_backend)
    block._mlp = _mock_mlp
    return block


@pytest.mark.parametrize("padded", [True, False])
def test_qwen3_5_moe_block_te_unpads_and_restores_shape(padded: bool):
    captured: dict = {}
    block = _make_full_attn_block("te", captured)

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


def test_qwen3_5_moe_block_te_accepts_1d_int32_indices_and_reuses_gdn_metadata():
    captured: dict = {}
    block = _make_full_attn_block("te", captured)
    x = torch.randn(1, 6, 8)
    freqs_cis = torch.randn(1, 6, 4)

    # Direct caller passing 1D int32 indices + 1D int64 cu_seqlens
    indices_1d_i32 = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    cu_seqlens_1d_i64 = torch.tensor([0, 2, 4], dtype=torch.int64)
    out = block(
        x,
        freqs_cis=freqs_cis,
        packed_token_indices=indices_1d_i32,
        cu_seqlens=cu_seqlens_1d_i64,
    )
    assert captured["x_shape"] == (4, 8)
    assert captured["packed_token_indices"].dtype == torch.long
    assert captured["cu_seqlens"].dtype == torch.int32
    torch.testing.assert_close(out[:, :4], 2 * x[:, :4])
    torch.testing.assert_close(out[:, 4:], x[:, 4:])

    # Model-forward path reusing precomputed packed_gdn_metadata tensors
    doc_mask = torch.tensor([[1, 1, 2, 2, 0, 0]])
    meta = build_packed_sequence_metadata(doc_mask)
    gdn_meta = prepare_gated_delta_packed_metadata(
        doc_mask,
        None,
        packed_token_indices=meta["packed_token_indices"],
        cu_seqlens=meta["cu_seqlens"],
    )
    assert gdn_meta is not None
    captured.clear()
    block(
        x,
        freqs_cis=freqs_cis,
        attention_mask=doc_mask,
        packed_gdn_metadata=gdn_meta,
        packed_token_indices=gdn_meta.indices,
        cu_seqlens=gdn_meta.cu_seqlens_int32,
    )
    assert captured["packed_token_indices"] is gdn_meta.indices
    assert captured["cu_seqlens"] is gdn_meta.cu_seqlens_int32


def test_qwen3_5_moe_block_sdpa_dense_pack_skips_padding_mask_derivation():
    captured: dict = {}
    block = _make_full_attn_block("sdpa", captured)

    doc_mask = torch.tensor([[1, 1, 1, 2, 2, 2]])
    meta = build_packed_sequence_metadata(doc_mask)
    gdn_meta = prepare_gated_delta_packed_metadata(
        doc_mask,
        None,
        packed_token_indices=meta["packed_token_indices"],
        cu_seqlens=meta["cu_seqlens"],
    )
    assert gdn_meta is not None and gdn_meta.has_padding is False

    sdpa_mask = torch.tril(torch.ones(1, 1, 6, 6, dtype=torch.bool))
    x = torch.randn(1, 6, 8)
    freqs_cis = torch.randn(1, 6, 4)

    out = block(
        x,
        freqs_cis=freqs_cis,
        attention_mask=sdpa_mask,
        padding_mask=None,
        packed_gdn_metadata=gdn_meta,
    )
    assert out.shape == x.shape
    assert captured["attention_mask"] is sdpa_mask
    assert captured["mlp_padding_mask"] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_resolve_te_packed_metadata_transfers_cpu_tensors_to_cuda():
    doc_mask = torch.tensor([[1, 1, 2, 2, 0, 0]])
    meta = build_packed_sequence_metadata(doc_mask)
    cuda_dev = torch.device("cuda", torch.cuda.current_device())

    indices, cu_seqlens = resolve_te_packed_metadata(
        None,
        packed_token_indices=meta["packed_token_indices"],
        cu_seqlens=meta["cu_seqlens"],
        batch_size=1,
        sequence_length=6,
        device=cuda_dev,
    )
    assert indices.device == cuda_dev and indices.dtype == torch.long
    assert cu_seqlens.device == cuda_dev and cu_seqlens.dtype == torch.int32


def test_qwen3_5_moe_text_backend_te_passes_gdn_packed_metadata():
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
    model.backend = BackendConfig(
        linear="torch",
        attn="te",
        rms_norm="torch",
        compile_norm=False,
        experts="torch",
        dispatcher="torch",
        fake_balanced_gate=False,
        enable_hf_state_dict_adapter=False,
    )
    captured_layer_kwargs: list[dict] = []
    for layer_id in list(model.layers):
        model.layers[layer_id].forward = lambda x, **kwargs: captured_layer_kwargs.append(kwargs) or x

    doc_mask = torch.tensor([[1, 1, 2, 2, 0, 0]])
    meta = build_packed_sequence_metadata(doc_mask)
    embeds = torch.randn(1, 6, cfg.hidden_size)
    model(
        inputs_embeds=embeds,
        attention_mask=doc_mask,
        packed_token_indices=meta["packed_token_indices"],
        cu_seqlens=meta["cu_seqlens"],
    )
    assert len(captured_layer_kwargs) == 2
    gdn_meta = captured_layer_kwargs[0]["packed_gdn_metadata"]
    assert gdn_meta is not None
    assert captured_layer_kwargs[1]["packed_token_indices"] is gdn_meta.indices
    assert captured_layer_kwargs[1]["cu_seqlens"] is gdn_meta.cu_seqlens_int32
    assert captured_layer_kwargs[1]["padding_mask"] is not None

    # Dense packed input (no padding) keeps padding_mask=None
    captured_layer_kwargs.clear()
    dense_mask = torch.tensor([[1, 1, 1, 2, 2, 2]])
    dense_meta = build_packed_sequence_metadata(dense_mask)
    model(
        inputs_embeds=embeds,
        attention_mask=dense_mask,
        packed_token_indices=dense_meta["packed_token_indices"],
        cu_seqlens=dense_meta["cu_seqlens"],
    )
    assert captured_layer_kwargs[1]["padding_mask"] is None
