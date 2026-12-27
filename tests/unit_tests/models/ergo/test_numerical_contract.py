# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression checks for the released mixed-precision arithmetic contract."""

import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components.models.ergo.layers import ErgoExpertOutputNorm


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_expert_norm_matches_weighted_reference_forward_and_backward(dtype: torch.dtype) -> None:
    """Uneven segments and experts without rows preserve weighted normalization."""
    torch.manual_seed(9411119)
    norm = ErgoExpertOutputNorm(6, 8192, 1e-12)
    with torch.no_grad():
        norm.scale.uniform_(0.2, 1.8)
    values = torch.randn(5, 8192, dtype=dtype, requires_grad=True)
    expected_values = values.detach().clone().requires_grad_()
    expected_scale = norm.scale.detach().clone().requires_grad_()
    counts = torch.tensor([0, 0, 3, 0, 2])
    actual = norm(values, counts)
    expected = torch.cat(
        [
            F.rms_norm(expected_values[:3], (8192,), expected_scale[2], 1e-12),
            F.rms_norm(expected_values[3:], (8192,), expected_scale[4], 1e-12),
        ]
    )
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(values.grad, expected_values.grad, rtol=0, atol=0)
    torch.testing.assert_close(norm.scale.grad, expected_scale.grad, rtol=0, atol=0)
    assert norm.scale.grad[[0, 1, 3, 5]].count_nonzero() == 0


def test_empty_expert_norm_has_connected_zero_gradients() -> None:
    norm = ErgoExpertOutputNorm(4, 16, 1e-12)
    values = torch.empty(0, 16, dtype=torch.bfloat16, requires_grad=True)
    output = norm(values, torch.zeros(4, dtype=torch.long))
    assert output.shape == values.shape and output.dtype == values.dtype
    output.float().sum().backward()
    assert values.grad is not None and values.grad.shape == values.shape
    assert norm.scale.grad is not None and norm.scale.grad.count_nonzero() == 0


def test_expert_norm_requires_the_per_expert_row_counts() -> None:
    """An expert path that does not pass the counts fails instead of skipping the per-expert scale."""
    norm = ErgoExpertOutputNorm(4, 16, 1e-12)
    with pytest.raises(ValueError, match="tokens_per_expert"):
        norm(torch.zeros(2, 16))
