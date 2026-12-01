# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the compute view preserves FP32 optimizer ownership and gradients."""

import pytest
import torch

from nemo_automodel.components.models.ergo.loss import ErgoFusedLinearCrossEntropy


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_compute_weight_preserves_master_and_gradients(dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    master = torch.nn.Parameter(torch.randn(17, 8, dtype=dtype))
    before = master.detach().clone()
    loss = ErgoFusedLinearCrossEntropy()
    compute = loss.materialize_lm_weight(master)
    assert compute.dtype == torch.bfloat16
    torch.testing.assert_close(compute, before.to(torch.bfloat16), rtol=0, atol=0)
    assert loss.materialize_lm_weight(compute) is compute
    assert master.dtype == dtype
    assert loss.logit_softcapping == 0
    upstream = torch.randn_like(compute)
    compute.backward(upstream)
    torch.testing.assert_close(master.grad, upstream.to(dtype), rtol=0, atol=0)
    torch.testing.assert_close(master, before, rtol=0, atol=0)
    optimizer = torch.optim.SGD([master], lr=0.125)
    optimizer.step()
    torch.testing.assert_close(master, before - upstream.to(dtype) * 0.125, rtol=0, atol=0)


def test_eval_compute_weight_does_not_require_gradient() -> None:
    master = torch.nn.Parameter(torch.randn(17, 8))
    with torch.no_grad():
        compute = ErgoFusedLinearCrossEntropy().materialize_lm_weight(master)
    assert compute.dtype == torch.bfloat16
    assert not compute.requires_grad
    assert master.requires_grad
