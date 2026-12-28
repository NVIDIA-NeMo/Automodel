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

"""``squared_relu``: Transformer Engine's kernels against the eager chains they stand in for."""

import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components.models.common import squared_relu as squared_relu_module
from nemo_automodel.components.models.common.squared_relu import squared_relu

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Transformer Engine's kernels run on CUDA")


def _eager(x: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Values and input gradient of ``F.relu(x).pow(2)``, the chain of the non-gated MLP."""
    leaf = x.detach().clone().requires_grad_(True)
    out = F.relu(leaf).pow(2)
    out.backward(grad)
    return out.detach(), leaf.grad


def _unused_kernels() -> None:
    """Stand-in for the kernel module where it must not be asked for."""
    raise AssertionError("Transformer Engine must not be asked for")


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("layout", ["contiguous", "every_other_row", "left_columns", "three_dimensions"])
def test_kernels_equal_the_eager_chains_bit_for_bit(dtype, layout):
    pytest.importorskip("transformer_engine")
    torch.manual_seed(9)
    base = (torch.randn(24, 128, device="cuda") * 3).to(dtype)
    x = {
        "contiguous": base,
        "every_other_row": base[::2],
        "left_columns": base[:, :64],
        "three_dimensions": base.view(4, 6, 128)[:, ::2],
    }[layout]
    assert x.is_contiguous() == (layout == "contiguous")
    grad = torch.randn(x.shape, device="cuda").to(dtype)

    leaf = x.detach().requires_grad_(True)
    out = squared_relu(leaf)
    out.backward(grad)

    # The output is a view of what the kernel returned.
    assert "_SquaredReLU" in out.grad_fn.next_functions[0][0].name()
    expected, expected_grad = _eager(x, grad)
    assert out.dtype == dtype and out.shape == x.shape
    assert torch.equal(out, expected)
    assert torch.equal(leaf.grad, expected_grad)
    # The chain that squares in FP32 and rounds once gives the same values.
    assert torch.equal(out, F.relu(x.float()).square().to(dtype))
    negative = x < 0
    assert negative.any() and torch.all(out[negative] == 0) and torch.all(leaf.grad[negative] == 0)
    assert torch.any(leaf.grad[~negative] != 0)


@pytest.mark.parametrize(
    "x",
    [torch.randn(4, 8), torch.randn(4, 8, dtype=torch.float64), torch.empty(0, 8)],
    ids=["cpu_fp32", "cpu_fp64", "no_rows"],
)
def test_cpu_and_empty_tensors_take_the_eager_chain(x, monkeypatch):
    monkeypatch.setattr(squared_relu_module, "_transformer_engine", _unused_kernels)
    leaf = x.clone().requires_grad_(True)
    out = squared_relu(leaf)
    out.sum().backward()
    expected, expected_grad = _eager(x, torch.ones_like(x))
    assert torch.equal(out, expected) and torch.equal(leaf.grad, expected_grad)


@requires_cuda
def test_fp64_on_cuda_takes_the_eager_chain(monkeypatch):
    monkeypatch.setattr(squared_relu_module, "_transformer_engine", _unused_kernels)
    x = torch.randn(4, 8, dtype=torch.float64, device="cuda")
    assert torch.equal(squared_relu(x), F.relu(x).pow(2))


def test_a_host_without_transformer_engine_takes_the_eager_chain(monkeypatch):
    monkeypatch.setattr(squared_relu_module, "_transformer_engine", lambda: None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(4, 8, device=device).to(torch.bfloat16)
    assert torch.equal(squared_relu(x), F.relu(x).pow(2))
