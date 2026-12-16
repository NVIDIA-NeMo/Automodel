# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The balanced-gate performance mode of Ergo's MoE blocks."""

from dataclasses import replace

import pytest
import torch

from nemo_automodel.components.models.ergo.layers import ErgoMoE
from nemo_automodel.components.moe.layers import FakeBalancedGate
from tests.unit_tests.models.ergo.test_model import backend, tiny_config

pytestmark = pytest.mark.cpu_only


def _moe(**backend_overrides: bool | float) -> ErgoMoE:
    config = tiny_config()
    moe = ErgoMoE(config, config.build_moe_config(torch.float32), replace(backend(), **backend_overrides))
    with torch.no_grad():
        for parameter in moe.parameters():
            if parameter.ndim == 1 or parameter.shape == moe.experts.output_transform.scale.shape:
                parameter.fill_(1.0)
            else:
                torch.nn.init.normal_(parameter, std=0.2)
    return moe


def test_balanced_gate_routes_every_expert_the_same_rows_and_trains_the_experts() -> None:
    torch.manual_seed(0)
    moe = _moe(fake_balanced_gate=True)
    assert isinstance(moe.gate, FakeBalancedGate)
    x = torch.randn(2, 6, 16, requires_grad=True)

    weights, indices, _ = moe.gate(x.reshape(-1, 16), torch.ones(12, dtype=torch.bool), None)
    output = moe(x)
    output.square().sum().backward()

    # Twelve tokens with two of four experts each: every expert serves six rows, each weighted one half.
    assert torch.bincount(indices.flatten(), minlength=4).tolist() == [6, 6, 6, 6]
    assert torch.all(weights == 0.5)
    assert output.shape == x.shape and torch.isfinite(output).all()
    for parameter in (moe.experts.gate_and_up_projs, moe.experts.down_projs, moe.experts.output_transform.scale):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_capacity_padded_dispatch_is_still_rejected() -> None:
    with pytest.raises(ValueError, match="capacity-padded dispatch"):
        _moe(dispatcher="hybridep", dispatcher_capacity_factor=1.5)


@pytest.mark.parametrize("static_routing", [False, True])
def test_static_benchmark_routing_dispatches_padded_rows(static_routing: bool) -> None:
    """Static routing replays one dispatch, so packed padding must not change the dispatched rows."""
    torch.manual_seed(0)
    moe = _moe(fake_balanced_gate=True, benchmark_static_routing=static_routing)
    x = torch.randn(1, 12, 16)
    padding = torch.zeros(1, 12, dtype=torch.bool)
    padding[0, 9:] = True
    dispatched: list[torch.Tensor] = []
    moe.experts.register_forward_pre_hook(lambda module, args, kwargs: dispatched.append(args[1]), with_kwargs=True)

    padded = moe(x, padding)

    expected = torch.ones(12, dtype=torch.bool) if static_routing else ~padding.reshape(-1)
    assert torch.equal(dispatched[0], expected)
    # The routed sum of a padded row is zero unless that row was dispatched.
    routed_rows = (padded - moe(x)).reshape(12, 16)[9:].abs().sum(dim=1)
    assert torch.all(routed_rows == 0) if static_routing else torch.all(routed_rows > 0)
