# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""The tiled eager backward of the capped expert activation against the untiled one, on CPU."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from nemo_automodel.components.models.inkling2 import layers
from nemo_automodel.components.models.inkling2.backend import Inkling2BackendConfig
from nemo_automodel.components.models.inkling2.layers import capped_swiglu
from nemo_automodel.components.models.inkling2.model import Inkling2ForCausalLM

from .test_reference import tiny_config

GATE_CAP, UP_CAP = 4.0, 25.0


def _case(
    tokens: int, intermediate: int, dtype: torch.dtype, weight_dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gates and ups on both sides of their caps, one weight per token and an upstream gradient."""
    generator = torch.Generator().manual_seed(1000 * tokens + intermediate)
    scale = torch.tensor([3.0, 20.0]).repeat(intermediate)
    gate_up = (scale * torch.randn(tokens, 2 * intermediate, generator=generator)).to(dtype)
    weights = (0.1 + torch.rand(tokens, 1, generator=generator)).to(weight_dtype)
    grad_output = torch.randn(tokens, intermediate, generator=generator).to(dtype)
    return gate_up, weights, grad_output


def _small_tiles(monkeypatch: pytest.MonkeyPatch, elements: int) -> None:
    monkeypatch.setattr(layers, "_SWIGLU_GRAD_TILE_ELEMENTS", elements)


def test_invalid_swiglu_backward() -> None:
    with pytest.raises(ValueError, match="swiglu_backward"):
        Inkling2BackendConfig(swiglu_backward="unknown")


def test_models_keep_their_own_backward(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build two models before backward. Only the tiled model limits scratch to two rows."""
    cfg = tiny_config()
    cfg.num_hidden_layers = 1
    _small_tiles(monkeypatch, 2 * cfg.intermediate_size)
    gate_up, weights, upstream = _case(5, cfg.intermediate_size, torch.float32)
    gate_up.requires_grad_()
    weights.requires_grad_()
    eager = Inkling2ForCausalLM(cfg, backend=Inkling2BackendConfig(swiglu_backward="eager"))
    first = eager.layers["0"].mlp.experts.expert_activation_grouped(gate_up, weights)
    tiled = Inkling2ForCausalLM(cfg, backend=Inkling2BackendConfig(swiglu_backward="tiled"))
    second = tiled.layers["0"].mlp.experts.expert_activation_grouped(gate_up, weights)
    with patch.object(layers, "_swiglu_grad_core", wraps=layers._swiglu_grad_core) as core:
        eager_grads = torch.autograd.grad(first, (gate_up, weights), upstream)
        assert core.call_count == 1
        core.reset_mock()
        tiled_grads = torch.autograd.grad(second, (gate_up, weights), upstream)
        assert [call.args[0].shape[0] for call in core.call_args_list] == [2, 2, 1]
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(eager_grads, tiled_grads)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens,intermediate,tile_rows", [(37, 5, 8), (64, 16, 7), (101, 3, 1), (20, 4, 19)])
def test_tiled_gradients_equal_untiled(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    tokens: int,
    intermediate: int,
    tile_rows: int,
) -> None:
    """Tiles that divide the rows, leave a short last tile, or cover one row at a time."""
    gate_up, weights, grad_output = _case(tokens, intermediate, dtype, weight_dtype)
    for need_weights in (True, False):
        wanted_gate_up, wanted_weights = layers._swiglu_grad_core(
            gate_up, weights, grad_output, GATE_CAP, UP_CAP, need_weights
        )
        _small_tiles(monkeypatch, tile_rows * intermediate)
        tile_sizes = []
        original = layers._swiglu_grad_core

        def recording(tile_gate_up, *args):
            tile_sizes.append(tile_gate_up.shape[0])
            return original(tile_gate_up, *args)

        monkeypatch.setattr(layers, "_swiglu_grad_core", recording)
        got_gate_up, got_weights = layers._swiglu_grad_tiled(
            gate_up, weights, grad_output, GATE_CAP, UP_CAP, need_weights
        )
        monkeypatch.setattr(layers, "_swiglu_grad_core", original)
        assert len(tile_sizes) > 1 and max(tile_sizes) <= tile_rows and sum(tile_sizes) == tokens
        assert got_gate_up.dtype == wanted_gate_up.dtype and got_gate_up.shape == wanted_gate_up.shape
        assert torch.equal(got_gate_up, wanted_gate_up)
        if need_weights:
            assert got_weights is not None and wanted_weights is not None
            assert got_weights.dtype == wanted_weights.dtype and got_weights.shape == wanted_weights.shape
            torch.testing.assert_close(got_weights, wanted_weights, rtol=1e-6, atol=1e-6)
        else:
            assert got_weights is None and wanted_weights is None


def test_inputs_within_one_tile_use_the_untiled_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """A call that fits in one tile returns exactly what the untiled backward returns."""
    gate_up, weights, grad_output = _case(16, 8, torch.bfloat16)
    calls = []
    original = layers._swiglu_grad_core

    def counting(*args):
        calls.append(args[0].shape[0])
        return original(*args)

    monkeypatch.setattr(layers, "_swiglu_grad_core", counting)
    layers._swiglu_grad_tiled(gate_up, weights, grad_output, GATE_CAP, UP_CAP, True)
    assert calls == [16]


def test_rows_without_token_axis_use_the_untiled_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Experts without a routed token pass one row without the token axis."""
    generator = torch.Generator().manual_seed(7)
    gate_up = torch.randn(24, generator=generator).to(torch.bfloat16)
    weights = torch.rand(1, generator=generator)
    grad_output = torch.randn(12, generator=generator).to(torch.bfloat16)
    wanted = layers._swiglu_grad_core(gate_up, weights, grad_output, GATE_CAP, UP_CAP, True)
    _small_tiles(monkeypatch, 1)
    got = layers._swiglu_grad_tiled(gate_up, weights, grad_output, GATE_CAP, UP_CAP, True)
    assert torch.equal(got[0], wanted[0])
    assert got[1] is not None and wanted[1] is not None and torch.equal(got[1], wanted[1])


def test_strided_inputs_match(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inputs that are views with a step along the feature axis."""
    gate_up, weights, grad_output = _case(30, 6, torch.float32)
    wide_gate_up = torch.zeros(30, 24)
    wide_gate_up[:, ::2] = gate_up
    wide_grad = torch.zeros(30, 12)
    wide_grad[:, ::2] = grad_output
    wanted_gate_up, wanted_weights = layers._swiglu_grad_core(
        wide_gate_up[:, ::2], weights, wide_grad[:, ::2], GATE_CAP, UP_CAP, True
    )
    _small_tiles(monkeypatch, 4 * 6)
    got_gate_up, got_weights = layers._swiglu_grad_tiled(
        wide_gate_up[:, ::2], weights, wide_grad[:, ::2], GATE_CAP, UP_CAP, True
    )
    assert torch.equal(got_gate_up, wanted_gate_up)
    assert got_weights is not None and wanted_weights is not None and torch.equal(got_weights, wanted_weights)


def _autograd_grads(gate_up: torch.Tensor, weights: torch.Tensor, upstream: torch.Tensor):
    got_pairs = gate_up.clone().requires_grad_(True)
    got_weight = weights.clone().requires_grad_(True)
    out = capped_swiglu(got_pairs, got_weight, gate_softcap=GATE_CAP, up_softcap=UP_CAP)
    out.backward(upstream.to(gate_up.dtype))
    return got_pairs.grad, got_weight.grad


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_autograd_backward_is_unchanged_by_tiling(monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
    """Through autograd, the tiled backward returns the gradients of the untiled backward."""
    gate_up, weights, _ = _case(45, 10, dtype)
    upstream = torch.randn(45, 10, generator=torch.Generator().manual_seed(3))
    monkeypatch.setattr(layers, "_SWIGLU_GRAD_TILE_ELEMENTS", 1 << 30)
    wanted_gate_up, wanted_weights = _autograd_grads(gate_up, weights, upstream)
    _small_tiles(monkeypatch, 6 * 10)
    got_gate_up, got_weights = _autograd_grads(gate_up, weights, upstream)
    assert got_gate_up is not None and wanted_gate_up is not None
    assert got_weights is not None and wanted_weights is not None
    assert torch.equal(got_gate_up, wanted_gate_up)
    torch.testing.assert_close(got_weights, wanted_weights, rtol=1e-6, atol=1e-6)


def test_autograd_backward_matches_fp64_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """Through autograd, the tiled FP32 backward agrees with FP64 autograd of the activation."""
    gate_up, weights, _ = _case(45, 10, torch.float32)
    pairs = gate_up.double().requires_grad_(True)
    weight = weights.double().requires_grad_(True)
    gate, up = pairs[:, 0::2], pairs[:, 1::2]
    ref = GATE_CAP * torch.tanh(gate / GATE_CAP) * torch.sigmoid(gate) * (UP_CAP * torch.tanh(up / UP_CAP)) * weight
    upstream = torch.randn(45, 10, generator=torch.Generator().manual_seed(3))
    wanted_gate_up, wanted_weights = torch.autograd.grad((ref * upstream.double()).sum(), [pairs, weight])

    _small_tiles(monkeypatch, 6 * 10)
    got_gate_up, got_weights = _autograd_grads(gate_up, weights, upstream)
    assert got_gate_up is not None and got_weights is not None
    assert torch.allclose(got_gate_up.double(), wanted_gate_up, rtol=2e-5, atol=1e-6)
    scale = (upstream.double().abs().sum(-1, keepdim=True) * GATE_CAP * UP_CAP).clamp_min(1.0)
    assert ((got_weights.double() - wanted_weights).abs() / scale).max() < 1e-5
