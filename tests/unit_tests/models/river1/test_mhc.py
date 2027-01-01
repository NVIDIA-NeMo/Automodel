# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Four-stream mHC kernel selection, numerical checks and gradient ownership."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.river1 import layers
from nemo_automodel.components.models.river1.backend import River1BackendConfig
from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.layers import River1MHC
from nemo_automodel.components.models.river1.mhc import tile_mhc_available


def test_mhc_selection(monkeypatch, tiny_config):
    assert not River1MHC(tiny_config, BackendConfig()).use_tile
    assert not River1MHC(tiny_config, River1BackendConfig()).use_tile
    with pytest.raises(ValueError, match="mHC implementation"):
        River1BackendConfig(mhc="invalid")
    monkeypatch.setattr(layers, "tile_mhc_available", lambda: False)
    with pytest.raises(RuntimeError, match="TileKernels"):
        River1MHC(tiny_config, River1BackendConfig(mhc="tile_kernels"))


@pytest.mark.skipif(not torch.cuda.is_available() or not tile_mhc_available(), reason="requires CUDA and TileKernels")
def test_tile_mhc_recompute_and_independent_gradients():
    torch.manual_seed(703)
    config = River1Config()
    reference = River1MHC(config).cuda()
    optimized = River1MHC(config, River1BackendConfig(mhc="tile_kernels")).cuda()
    with torch.no_grad():
        # Asymmetric coefficients make the orientation of the transport matrix observable.
        reference.residual_bias.normal_()
        reference.pre_bias.normal_()
        reference.post_bias.normal_()
        reference.scale.fill_(0.4)
    optimized.load_state_dict(reference.state_dict())
    x = torch.randn(1, 64, 4, config.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    branch = torch.randn_like(x[:, :, 0], requires_grad=True)
    # Strided gradient and expanded gradient exercise both fused backward entry points.
    dy = torch.randn_like(x).view(1, 64, -1, 4).transpose(-1, -2)
    dr = torch.randn_like(branch[:, :1]).expand_as(branch)

    def evaluate(module, recompute):
        def apply(residual, update):
            read, post, comb = module(residual)
            return read, module.post(residual, update, post, comb)

        outputs = checkpoint(apply, x, branch, use_reentrant=False) if recompute else apply(x, branch)
        gradients = torch.autograd.grad(outputs, (x, branch, *module.parameters()), (dr, dy))
        return (*outputs, *gradients)

    expected = evaluate(reference, False)
    for recompute in (False, True):
        result = evaluate(optimized, recompute)
        for actual, target in zip(result, expected, strict=True):
            assert target.norm() > 0
            assert (actual.float() - target.float()).norm() < 0.005 * target.float().norm()
        assert not hasattr(x.untyped_storage(), "grad_from_mhc_post")
