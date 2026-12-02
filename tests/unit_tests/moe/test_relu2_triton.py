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

import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components.moe import relu2_triton
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.experts import get_expert_activation_for_deepep, relu2_deepep, relu2_grouped

pytestmark = pytest.mark.timeout(600)
requires_gpu_triton = pytest.mark.skipif(
    not torch.cuda.is_available() or not relu2_triton.HAVE_TRITON, reason="CUDA and Triton are required"
)


def _reference(x: torch.Tensor, probs: torch.Tensor | None) -> torch.Tensor:
    """The eager chain of the compiled activation.

    Args:
        x: Activation input of shape [rows, width].
        probs: Routing probabilities of shape [rows, 1], or None.

    Returns:
        Tensor of shape [rows, width] in the dtype of ``x``.
    """
    squared = F.relu(x).pow(2)
    return squared if probs is None else (squared * probs).to(x.dtype)


def _inputs(rows: int, width: int, dtype: torch.dtype, seed: int = 0):
    torch.manual_seed(seed)
    x = torch.randn(rows, width, device="cuda").to(dtype)
    x[0, :3] = torch.tensor([0.0, -0.0, -1.5], device="cuda", dtype=dtype)
    probs = torch.rand(rows, 1, device="cuda", dtype=torch.float32)
    grad = torch.randn(rows, width, device="cuda").to(dtype)
    return x, probs, grad


@requires_gpu_triton
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows,width", [(37, 300), (5, 4096), (1030, 640)])
def test_unweighted_activation_matches_the_eager_chain_bit_for_bit(dtype: torch.dtype, rows: int, width: int) -> None:
    values, _, grad = _inputs(rows, width, dtype)
    x = values.clone().requires_grad_()
    reference_x = values.clone().requires_grad_()

    output = relu2_triton.relu2_triton(x)
    reference = _reference(reference_x, None)
    output.backward(grad)
    reference.backward(grad)

    assert torch.equal(output, reference)
    assert torch.equal(output, F.relu(values.float()).square().to(dtype))
    assert torch.equal(x.grad, reference_x.grad)
    assert x.grad[0, :3].count_nonzero() == 0


@requires_gpu_triton
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_weighted_activation_matches_the_eager_chain(dtype: torch.dtype) -> None:
    values, weights, grad = _inputs(129, 1000, dtype, seed=1)
    x, probs = values.clone().requires_grad_(), weights.clone().requires_grad_()
    reference_x, reference_probs = values.clone().requires_grad_(), weights.clone().requires_grad_()

    output = relu2_triton.relu2_triton(x, probs)
    reference = _reference(reference_x, reference_probs)
    output.backward(grad)
    reference.backward(grad)

    # Every element is the same chain of exactly rounded operations; only the probability gradient is a sum.
    assert torch.equal(output, reference)
    assert torch.equal(x.grad, reference_x.grad)
    torch.testing.assert_close(probs.grad, reference_probs.grad, rtol=1e-5, atol=1e-5)


@requires_gpu_triton
def test_weighted_rounding_differs_from_a_single_rounding() -> None:
    """The squared values are rounded before the probability multiply; one rounding at the end is another chain."""
    x, probs, _ = _inputs(64, 2048, torch.bfloat16, seed=2)

    output = relu2_triton.relu2_triton(x, probs)
    rounded_once = (F.relu(x.float()).square() * probs).to(torch.bfloat16)

    assert torch.equal(output, _reference(x, probs))
    assert (output != rounded_once).float().mean() > 0.05


@requires_gpu_triton
def test_grouped_activation_prefers_triton_on_cuda_and_skips_an_unneeded_probability_gradient() -> None:
    x, probs, grad = _inputs(16, 64, torch.bfloat16)
    x.requires_grad_()

    output = relu2_grouped(x, probs)
    output.backward(grad)

    assert type(output.grad_fn).__name__.startswith("ReLU2Triton")
    assert x.grad is not None and probs.grad is None


@requires_gpu_triton
def test_rows_of_a_wider_tensor_are_read_in_place() -> None:
    wide = torch.randn(9, 96, device="cuda").to(torch.bfloat16)
    view = wide[:, :64]
    assert not view.is_contiguous() and relu2_triton.uses_triton_kernel(view, None)

    assert torch.equal(relu2_triton.relu2_triton(view), _reference(view, None))


@requires_gpu_triton
def test_empty_input_returns_an_empty_output_and_gradient() -> None:
    x = torch.zeros(0, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    probs = torch.zeros(0, 1, device="cuda", requires_grad=True)

    output = relu2_triton.relu2_triton(x, probs)
    output.sum().backward()

    assert output.shape == (0, 32) and x.grad.shape == (0, 32) and probs.grad.shape == (0, 1)


def test_cpu_inputs_take_the_compiled_path() -> None:
    torch.manual_seed(3)
    x = torch.randn(6, 8, requires_grad=True)
    probs = torch.rand(6, 1, requires_grad=True)
    assert not relu2_triton.uses_triton_kernel(x, probs)

    output = relu2_grouped(x, probs)
    output.backward(torch.ones_like(output))

    torch.testing.assert_close(output, _reference(x, probs), rtol=0, atol=0)
    assert x.grad is not None and probs.grad is not None


def test_guard_rejects_unsupported_layouts() -> None:
    x = torch.zeros(4, 8, dtype=torch.bfloat16)
    probs = torch.zeros(4, 1)
    assert not relu2_triton.uses_triton_kernel(x, probs)  # CPU
    if torch.cuda.is_available() and relu2_triton.HAVE_TRITON:
        x, probs = x.cuda(), probs.cuda()
        assert relu2_triton.uses_triton_kernel(x, probs)
        assert relu2_triton.uses_triton_kernel(x, None)
        assert not relu2_triton.uses_triton_kernel(x.t(), probs)  # strided columns
        assert not relu2_triton.uses_triton_kernel(x.reshape(2, 2, 8), None)  # not two-dimensional
        assert not relu2_triton.uses_triton_kernel(x, probs.to(torch.bfloat16))  # probs dtype
        assert not relu2_triton.uses_triton_kernel(x, probs[:2])  # one probability per row
        assert not relu2_triton.uses_triton_kernel(x.to(torch.float64), probs)  # dtype


def _relu2_config(**overrides: str) -> MoEConfig:
    return MoEConfig(
        n_routed_experts=4,
        n_shared_experts=0,
        n_activated_experts=2,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="softmax",
        route_scale=1.0,
        dim=16,
        inter_dim=32,
        moe_inter_dim=32,
        norm_topk_prob=False,
        expert_activation="relu2",
        **overrides,
    )


def test_triton_kernel_is_opt_in_for_grouped_experts() -> None:
    """Other models keep the compiled activation, whose BF16 result and memory the kernels do not reproduce."""
    assert get_expert_activation_for_deepep(_relu2_config()) is relu2_deepep
    assert get_expert_activation_for_deepep(_relu2_config(relu2_kernel="compiled")) is relu2_deepep
    assert get_expert_activation_for_deepep(_relu2_config(relu2_kernel="triton")) is relu2_grouped
