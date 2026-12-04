# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for the published Hugging Face arithmetic contract."""

import pytest
import torch

from nemo_automodel.components.models.ergo.config import ErgoConfig
from nemo_automodel.components.models.ergo.layers import ErgoGate, ErgoResidual

# Transformers releases before Ergo's upstream integration cannot run these
# reference comparisons. The pinned upstream parity job runs every case.
hf_ergo = pytest.importorskip("transformers.models.ergo.modeling_ergo")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("grad_enabled", [False, True])
def test_router_matches_hf_forward_and_backward(dtype: torch.dtype, grad_enabled: bool, device: str) -> None:
    torch.manual_seed(19)
    config = ErgoConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_experts=16, num_experts_per_tok=8
    )
    native = ErgoGate(config.build_moe_config(dtype), gate_precision=torch.float32).to(device)
    reference = hf_ergo.ErgoTopkRouter(config).to(device)
    with torch.no_grad():
        native.weight.normal_(std=0.04)
        native.e_score_correction_bias.uniform_(-0.03, 0.03)
        reference.linear.weight.copy_(native.weight)
        reference.e_score_correction_bias.copy_(native.e_score_correction_bias)
    master = native.weight.detach().clone()
    x = torch.randn(11, 64, device=device, dtype=dtype, requires_grad=grad_enabled)
    xr = x.detach().clone().requires_grad_(grad_enabled)
    with torch.set_grad_enabled(grad_enabled), torch.autocast(device, dtype=torch.bfloat16):
        logits = native._compute_router_logits(x)
        weights, indices, _ = native(x, torch.ones(11, device=device, dtype=torch.bool), None)
        ref_logits, ref_weights, ref_indices = reference(xr)
        torch.testing.assert_close(logits, ref_logits, rtol=0, atol=0)
        torch.testing.assert_close(indices, ref_indices, rtol=0, atol=0)
        torch.testing.assert_close(weights, ref_weights, rtol=0, atol=0)
        assert weights.dtype == torch.float32
        assert torch.equal(weights, weights.to(dtype).float())
        if grad_enabled:
            upstream = torch.randn_like(weights)
            (weights * upstream).sum().backward()
            (ref_weights * upstream).sum().backward()
            torch.testing.assert_close(x.grad, xr.grad, rtol=0, atol=0)
            torch.testing.assert_close(native.weight.grad, reference.linear.weight.grad, rtol=0, atol=0)
            assert native.weight.grad.abs().sum() > 0
    torch.testing.assert_close(native.weight, master, rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_residual_matches_hf_forward_and_backward(dtype: torch.dtype, device: str) -> None:
    torch.manual_seed(23)
    scales = torch.tensor([-1000.0, -100.0, -1.0, 0.0, 0.9, 1.0, 4.0, 80.0, 100.0, 1000.0])
    native = ErgoResidual(len(scales)).to(device)
    reference = hf_ergo.ErgoResidualGate(
        ErgoConfig(hidden_size=len(scales), num_attention_heads=1, num_key_value_heads=1, head_dim=10)
    ).to(device)
    with torch.no_grad():
        native.scale.copy_(scales)
        reference.weight.copy_(scales)
    branch = torch.randn(3, len(scales), device=device, dtype=dtype, requires_grad=True)
    residual = torch.randn(3, len(scales), device=device, requires_grad=True)
    ref_branch = branch.detach().clone().requires_grad_()
    ref_residual = residual.detach().clone().requires_grad_()
    actual, expected = native(branch, residual), reference(ref_branch, ref_residual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.randn_like(actual)
    (actual * grad).sum().backward()
    (expected * grad).sum().backward()
    for a, b in (
        (branch.grad, ref_branch.grad),
        (residual.grad, ref_residual.grad),
        (native.scale.grad, reference.weight.grad),
    ):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rope_backend", ["torch", "triton"])
def test_rotary_matches_hf_forward_and_backward(device: str, dtype: torch.dtype, rope_backend: str) -> None:
    from nemo_automodel.components.models.common import BackendConfig
    from nemo_automodel.components.models.ergo.layers import ErgoAttention

    torch.manual_seed(37)
    values = dict(
        hidden_size=512,
        head_dim=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=4,
        max_position_embeddings=2048,
    )
    config = ErgoConfig(**values)
    native = ErgoAttention(config, 0, BackendConfig(attn="sdpa", linear="torch", rope=rope_backend), dtype)
    reference = hf_ergo.ErgoRotaryEmbedding(hf_ergo.ErgoConfig(**values)).to(device)
    positions = torch.arange(520, device=device).unsqueeze(0)
    x = torch.randn(1, 520, 4, 128, device=device, dtype=dtype, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    # The residual stream used to build HF's rotary tables is FP32.
    cos, sin = reference(torch.zeros(1, 520, 512, device=device), positions, "sliding_attention")
    expected, _ = hf_ergo.apply_rotary_pos_emb(xr, xr, cos, sin, unsqueeze_dim=2)
    actual = native._rotate(x, positions)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(x.grad, xr.grad, rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_nonuniform_expert_and_shared_norms_match_hf(device: str) -> None:
    from nemo_automodel.components.models.ergo.layers import ErgoComputeRMSNorm, ErgoExpertOutputNorm

    torch.manual_seed(53)
    counts = torch.tensor([17, 0, 31, 5], device=device)
    config = hf_ergo.ErgoConfig(hidden_size=8192, num_experts=4)
    native = ErgoExpertOutputNorm(4, 8192, 1e-12).to(device)
    reference = hf_ergo.ErgoExpertNorm(config).to(device)
    with torch.no_grad():
        native.scale.uniform_(0.1, 2.0)
        reference.weight.copy_(native.scale)
    values = torch.randn(53, 8192, device=device, dtype=torch.bfloat16, requires_grad=True)
    ref_values = values.detach().clone().requires_grad_()
    expert_ids = torch.repeat_interleave(torch.arange(4, device=device), counts)
    actual, expected = native(values, counts), reference(ref_values, expert_ids)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(values.grad, ref_values.grad, rtol=0, atol=0)
    torch.testing.assert_close(native.scale.grad, reference.weight.grad, rtol=2e-5, atol=2e-5)
    assert native.scale.grad[1].count_nonzero() == 0

    shared = ErgoComputeRMSNorm(8192, 1e-12).to(device)
    ref_shared = hf_ergo.ErgoRMSNorm(8192, 1e-12).to(device)
    with torch.no_grad():
        shared.weight.uniform_(0.1, 2.0)
        ref_shared.weight.copy_(shared.weight)
    torch.testing.assert_close(shared(values.detach()), ref_shared(values.detach()), rtol=0, atol=0)
