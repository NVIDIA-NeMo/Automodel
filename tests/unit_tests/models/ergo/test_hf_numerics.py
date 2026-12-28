# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for the published Hugging Face arithmetic contract."""

import pytest
import torch

# Transformers releases before Ergo's upstream integration cannot run these
# reference comparisons. The pinned upstream parity job runs every case.
hf_ergo = pytest.importorskip("transformers.models.ergo.modeling_ergo")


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
