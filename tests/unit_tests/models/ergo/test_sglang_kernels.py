# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Boundary checks and GPU operator proofs for the opt-in SGLang adapters."""

import importlib.util

import pytest
import torch

from nemo_automodel.components.models.ergo import sglang_kernels


def test_rmsnorm_rejects_cpu_without_importing_engine() -> None:
    with pytest.raises(ValueError, match="CUDA BF16"):
        sglang_kernels.rms_norm(torch.ones(2, 128, dtype=torch.bfloat16), torch.ones(128), 1e-12)


def test_alignment_requires_pinned_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match=sglang_kernels.SGLANG_REVISION):
        sglang_kernels.validate_sglang_source()


def _require_engine() -> None:
    if not torch.cuda.is_available() or importlib.util.find_spec("sglang") is None:
        pytest.skip("Requires CUDA and the pinned SGLang optional dependency")
    sglang_kernels.validate_sglang_source()


def _oracle_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x / (x.square().mean(-1, keepdim=True) + eps).sqrt() * weight


def _check_gradient(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # BF16 input gradients round once on return; compare to an independent
    # FP64 oracle without relaxing the much stricter forward byte criterion.
    assert torch.isfinite(actual).all()
    error = (actual.double() - expected).norm() / expected.norm().clamp_min(1e-30)
    assert error < 0.01
    torch.testing.assert_close(actual.double(), expected, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("rows", [5, 20, 520])
@pytest.mark.parametrize("with_addend", [False, True])
def test_rmsnorm_engine_bytes_and_gradient(rows: int, with_addend: bool) -> None:
    _require_engine()
    from sglang.kernels.ops.layernorm.fused_rmsnorm import fused_rmsnorm

    torch.manual_seed(819)
    x = torch.randn(rows, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(128, device="cuda", requires_grad=True)
    addend = torch.randn_like(x, requires_grad=True) if with_addend else None
    original = x.detach().clone()
    actual = sglang_kernels.rms_norm(x, weight, 1e-12, addend)
    with torch.no_grad():
        expected = fused_rmsnorm(x, weight, 1e-12, residual=addend)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(x, original)
    inputs = (x, weight, addend) if with_addend else (x, weight)
    upstream = torch.randn_like(actual)
    gradients = torch.autograd.grad(actual, inputs, upstream)
    oracle_inputs = tuple(value.detach().double().requires_grad_() for value in inputs)
    oracle = _oracle_norm(oracle_inputs[0], oracle_inputs[1], 1e-12)
    if with_addend:
        oracle = oracle + oracle_inputs[2]
    expected_gradients = torch.autograd.grad(oracle, oracle_inputs, upstream.double())
    for gradient, expected_gradient in zip(gradients, expected_gradients):
        _check_gradient(gradient, expected_gradient)


@pytest.mark.parametrize("hidden", [128, 8192])
def test_fused_residual_engine_bytes_and_gradient(hidden: int) -> None:
    _require_engine()
    from sglang.kernels.ops.layernorm.ergo_norm_residual import ergo_norm_residual_norm

    torch.manual_seed(820)
    branch = torch.randn(20, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    residual = torch.randn(20, hidden, device="cuda", requires_grad=True)
    weight, scale, next_weight = (torch.randn(hidden, device="cuda", requires_grad=True) for _ in range(3))
    inputs = (branch, residual, weight, scale, next_weight)
    actual = sglang_kernels.norm_residual_norm(*inputs, 1e-12)
    with torch.no_grad():
        beta, alpha = sglang_kernels.residual_coefficients(scale)
        expected = ergo_norm_residual_norm(
            branch,
            residual,
            branch_norm_weight=weight,
            branch_coefficient=beta,
            residual_coefficient=alpha,
            next_norm_weight=next_weight,
            eps=1e-12,
        )
    for value, reference in zip(actual, expected):
        dtype = torch.int16 if value.dtype == torch.bfloat16 else torch.int32
        assert torch.equal(value.view(dtype), reference.view(dtype))
    upstream = tuple(torch.randn_like(value) for value in actual)
    gradients = torch.autograd.grad(actual, inputs, upstream)
    oracle_inputs = tuple(value.detach().double().requires_grad_() for value in inputs)
    x, r, w, s, nw = oracle_inputs
    beta = s.sigmoid()
    blended = beta * _oracle_norm(x, w, 1e-12) + (1 - beta.square()).sqrt() * r
    expected_gradients = torch.autograd.grad(
        (blended, _oracle_norm(blended, nw, 1e-12)),
        oracle_inputs,
        tuple(value.double() for value in upstream),
    )
    for gradient, expected_gradient in zip(gradients, expected_gradients):
        _check_gradient(gradient, expected_gradient)


@pytest.mark.parametrize("rows", [5, 520])
def test_rotary_engine_bytes_and_gradient(rows: int) -> None:
    _require_engine()
    from sglang.kernels.ops.attention.rope import apply_rope_with_cos_sin_cache_inplace

    torch.manual_seed(821)
    query = torch.randn(rows, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    key = torch.randn(rows, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    angles = torch.randn(rows, 64, device="cuda")
    table = torch.cat((angles.cos(), angles.sin()), dim=-1)
    positions = torch.arange(rows, device="cuda")
    originals = (query.detach().clone(), key.detach().clone())
    actual = sglang_kernels.rotary(query, key, table, positions)
    expected = tuple(value.clone() for value in originals)
    apply_rope_with_cos_sin_cache_inplace(*expected, table, positions, is_neox=False)
    for value, reference, source, original in zip(actual, expected, (query, key), originals):
        assert torch.equal(value.view(torch.int16), reference.view(torch.int16))
        assert torch.equal(source, original)
    upstream = tuple(torch.randn_like(value) for value in actual)
    gradients = torch.autograd.grad(actual, (query, key), upstream)
    oracle_inputs = tuple(value.detach().double().requires_grad_() for value in (query, key))
    cos, sin = table.double().chunk(2, dim=-1)

    def oracle_rotate(value: torch.Tensor) -> torch.Tensor:
        even, odd = value.unflatten(-1, (-1, 2)).unbind(-1)
        return torch.stack(
            (even * cos[:, None] - odd * sin[:, None], odd * cos[:, None] + even * sin[:, None]), dim=-1
        ).flatten(-2)

    expected_gradients = torch.autograd.grad(
        tuple(oracle_rotate(value) for value in oracle_inputs),
        oracle_inputs,
        tuple(value.double() for value in upstream),
    )
    for gradient, expected_gradient in zip(gradients, expected_gradients):
        _check_gradient(gradient, expected_gradient)
