# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Default training-path contracts chosen to reduce SGLang discrepancies."""

import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.ergo import kernels
from nemo_automodel.components.models.ergo.config import ErgoConfig
from nemo_automodel.components.models.ergo.layers import (
    ErgoAttention,
    ErgoBlend,
    ErgoBranchRMSNorm,
    ErgoGate,
    ErgoResidual,
)
from nemo_automodel.components.models.ergo.rope import ErgoRotaryFrequencies


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_router_keeps_fp32_probabilities_and_gradients(dtype: torch.dtype, device: str) -> None:
    torch.manual_seed(19)
    config = ErgoConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_experts=16, num_experts_per_tok=8
    )
    gate = ErgoGate(config.build_moe_config(dtype), gate_precision=torch.float32).to(device)
    with torch.no_grad():
        gate.weight.normal_(std=0.04)
        gate.e_score_correction_bias.uniform_(-0.03, 0.03)
    before = gate.weight.detach().clone()
    x = torch.randn(11, 64, dtype=dtype, device=device, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    wr = gate.weight.detach().clone().requires_grad_()
    projection = gate._compute_router_logits(x)
    # Independent FP32 VJP of the branch-rounded operands. Forward uses the
    # serving-style BF16-input/FP32-output GEMM even with gradients enabled.
    oracle_projection = F.linear(xr.float(), wr.to(dtype).float())
    upstream_projection = torch.randn_like(projection)
    projection.backward(upstream_projection)
    oracle_projection.backward(upstream_projection)
    torch.testing.assert_close(x.grad, xr.grad, rtol=0, atol=0)
    torch.testing.assert_close(gate.weight.grad, wr.grad, rtol=0, atol=0)
    x.grad = None
    gate.weight.grad = None
    with torch.no_grad():
        rounded_weight = wr.to(dtype)
        if device == "cuda" and dtype == torch.bfloat16:
            oracle_forward = torch.mm(x, rounded_weight.t(), out_dtype=torch.float32)
        else:
            oracle_forward = F.linear(x.float(), rounded_weight.float())
        torch.testing.assert_close(projection, oracle_forward, rtol=0, atol=0)
        scores = oracle_forward.sigmoid()
    indices = (scores + gate.e_score_correction_bias).topk(8, dim=-1).indices
    actual, selected, _ = gate(x, torch.ones(11, dtype=torch.bool, device=device), None)
    torch.testing.assert_close(selected.sort(-1).values, indices.sort(-1).values, rtol=0, atol=0)
    expected = scores.gather(1, selected)
    expected = expected / expected.sum(-1, keepdim=True) * config.moe_routed_scaling_factor
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.dtype == torch.float32
    assert not torch.equal(actual, actual.bfloat16().float())
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    assert x.grad.isfinite().all() and gate.weight.grad.isfinite().all()
    assert gate.weight.grad.abs().sum() > 0
    assert torch.equal(gate.weight, before)
    with torch.no_grad():
        scored, _, _ = gate(x, torch.ones(11, dtype=torch.bool, device=device), None)
    torch.testing.assert_close(scored, actual, rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_residual_source_forward_and_independent_fp64_gradient(device: str) -> None:
    torch.manual_seed(23)
    scales = torch.tensor([-1000.0, -100.0, -4.0, -1.0, 0.0, 0.9, 1.0, 4.0, 80.0, 100.0, 1000.0])
    scales = scales.to(device)
    module = ErgoResidual(scales.numel()).to(device)
    with torch.no_grad():
        module.scale.copy_(scales)
    branch = torch.randn(3, scales.numel(), device=device, requires_grad=True)
    residual = torch.randn_like(branch, requires_grad=True)
    beta = scales.sigmoid()
    alpha = torch.where(
        scales < 1.0, (1.0 - beta.square()).sqrt(), beta * (2.0 * (-scales).exp() + (-2.0 * scales).exp()).sqrt()
    )
    actual = module(branch, residual)
    # Independent FP64 emulation of one FP32 FMA: the residual product is
    # rounded first, then the exact branch product is added and rounded once.
    expected_forward = (beta.double() * branch.double() + (alpha * residual).double()).float()
    # CPU addcmul may use separate multiplication and addition; CUDA contracts
    # the branch product. The CUDA check is the serving-arithmetic regression.
    torch.testing.assert_close(actual, expected_forward, rtol=0, atol=0 if device == "cuda" else 2e-7)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    b, r, s = (t.detach().double().requires_grad_() for t in (branch, residual, module.scale))
    probability = s.sigmoid()
    coefficient = torch.sqrt(1 + probability) * torch.exp(-0.5 * F.softplus(s))
    expected = probability * b + coefficient * r
    expected.backward(upstream.double())
    for a, e in ((branch.grad, b.grad), (residual.grad, r.grad), (module.scale.grad, s.grad)):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a.double(), e, rtol=2e-5, atol=2e-7)
    with torch.no_grad():
        module.scale.add_(0.125)
    assert not torch.equal(module(branch, residual), actual)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FMA and Triton comparison")
@pytest.mark.parametrize("fused", [False, True])
def test_normalized_residual_fma_and_independent_gradient(fused: bool) -> None:
    """Unit-RMS rows isolate residual rounding from differences in norm reductions."""
    torch.manual_seed(71)
    norm = ErgoBranchRMSNorm(256, 1e-12, fused=fused).cuda()
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    branch = torch.ones(3, 256, device="cuda")
    branch[:, ::2] = -1
    branch.requires_grad_()
    residual = torch.randn_like(branch, requires_grad=True)
    beta = torch.rand(256, device="cuda", requires_grad=True)
    alpha = torch.rand(256, device="cuda", requires_grad=True)
    actual = norm(branch, ErgoBlend(beta, alpha, residual))
    normalized = branch * norm.weight
    expected = (beta.double() * normalized.double() + (alpha * residual).double()).float()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Prove that the fixture rejects the old two-rounding implementation.
    assert not torch.equal(expected, beta * normalized + alpha * residual)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    inputs = (branch, residual, beta, alpha, norm.weight)
    x, r, b, a, w = (value.detach().double().requires_grad_() for value in inputs)
    oracle = b * F.rms_norm(x, (256,), w, norm.eps) + a * r
    oracle.backward(upstream.double())
    for value, reference in zip(inputs, (x, r, b, a, w)):
        assert value.grad is not None and value.grad.isfinite().all()
        torch.testing.assert_close(value.grad.double(), reference.grad, rtol=2e-5, atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rounding comparison")
def test_rope_uses_cuda_fp32_trigonometry() -> None:
    config = ErgoConfig(max_position_embeddings=1024)
    cache = ErgoRotaryFrequencies(config)
    positions = torch.arange(520, device="cuda")[None]
    actual = cache(positions)
    channels = torch.arange(0, config.head_dim, 2, device="cuda", dtype=torch.float32)
    inverse = 1.0 / (config.rope_theta ** (channels / config.head_dim))
    angles = torch.einsum("i,j->ij", positions[0].float(), inverse)
    torch.testing.assert_close(actual[0].real, angles.cos(), rtol=0, atol=0)
    torch.testing.assert_close(actual[0].imag, angles.sin(), rtol=0, atol=0)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FMA"))]
)
def test_rotation_forward_and_gradient(packed: bool, device: str) -> None:
    """Check the FP32 contraction against FP64 emulation and the rotation's analytical transpose."""
    torch.manual_seed(21)
    config = ErgoConfig(
        hidden_size=16, head_dim=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64
    )
    backend = BackendConfig(attn="sdpa", linear="torch", rope_fusion=False)
    attention = ErgoAttention(config, 0, backend, torch.float32).to(device)
    positions = torch.arange(48, device=device).expand(2, -1)
    if packed:
        positions = positions.flatten()
    values = torch.randn(*positions.shape, 4, 4, device=device, requires_grad=True)
    actual = attention._rotate(values, positions)
    frequencies = attention.rotary_frequencies(positions).unsqueeze(-2)
    cos, sin = frequencies.real.double(), frequencies.imag.double()
    x, y = values.detach().double().unflatten(-1, (-1, 2)).unbind(-1)
    real = x * cos - (y * sin).float().double()
    imag = y * cos + (x * sin).float().double()
    expected = torch.stack((real, imag), dim=-1).flatten(-2).float()
    separate = torch.stack(
        ((x * cos).float() - (y * sin).float(), (y * cos).float() + (x * sin).float()), dim=-1
    ).flatten(-2)
    fused = device == "cuda" and kernels.HAVE_TRITON
    torch.testing.assert_close(actual, expected if fused else separate, rtol=0, atol=0)
    if fused:
        assert not torch.equal(actual[..., ::2], separate[..., ::2])
        assert not torch.equal(actual[..., 1::2], separate[..., 1::2])
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    u, v = upstream.double().unflatten(-1, (-1, 2)).unbind(-1)
    gradient = torch.stack((u * cos + v * sin, v * cos - u * sin), dim=-1).flatten(-2)
    torch.testing.assert_close(values.grad, gradient.float(), rtol=1e-6, atol=3e-7)
