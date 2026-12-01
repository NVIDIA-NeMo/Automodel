# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The grouped GEMM expert path applies the per-expert output norm before routing weights."""

import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components._peft.lora import patch_moe_module
from nemo_automodel.components.models.ergo.layers import ErgoExpertOutputNorm
from nemo_automodel.components.moe.experts import GroupedExperts
from tests.unit_tests.models.ergo.test_model import backend, tiny_config


@pytest.mark.parametrize("lora", [False, True])
def test_grouped_dispatch_normalizes_each_route_with_its_expert_scale(lora: bool) -> None:
    """Compare with an explicit per-route computation; a masked token contributes nothing."""
    torch.manual_seed(49)
    config = tiny_config()
    experts = GroupedExperts(config.build_moe_config(torch.float32), backend())
    norm = ErgoExpertOutputNorm(4, config.hidden_size, 1e-12)
    with torch.no_grad():
        for parameter in experts.parameters():
            parameter.normal_(0.2, 0.05)
        norm.scale.uniform_(0.5, 1.5)
    up, down = experts.gate_and_up_projs.detach().clone(), experts.down_projs.detach().clone()
    if lora:
        # A new adapter starts as the identity, so the reference below is unchanged.
        experts = patch_moe_module(experts, dim=2, lora_dtype="float32")
    x = torch.randn(4, 16, requires_grad=True)
    weights = torch.rand(4, 2).requires_grad_()
    ids = torch.tensor([[0, 1], [1, 0], [0, 1], [2, 3]])
    valid = torch.tensor([True, True, True, False])
    actual = experts(x, valid, weights, ids, post_expert_output=norm)
    expected = torch.zeros(4, 16)
    for token in range(3):
        for slot in range(2):
            expert = int(ids[token, slot])
            route = F.relu(x[token].detach() @ up[expert]).square() @ down[expert]
            expected[token] += weights[token, slot].detach() * F.rms_norm(route, (16,), norm.scale[expert], 1e-12)
    torch.testing.assert_close(actual, expected.detach(), rtol=1e-5, atol=1e-6)
    assert actual[3].count_nonzero() == 0
    actual.square().sum().backward()
    assert x.grad.isfinite().all() and weights.grad.isfinite().all()
    assert x.grad[3].count_nonzero() == 0 and weights.grad[3].count_nonzero() == 0
    assert norm.scale.grad is not None and norm.scale.grad[2:].count_nonzero() == 0
    for parameter in experts.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None and parameter.grad.isfinite().all()
