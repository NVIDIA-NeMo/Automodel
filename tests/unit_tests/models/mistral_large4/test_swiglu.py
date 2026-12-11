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
"""The fused routed-expert SwiGLU rounds exactly like the eager ``F.silu(gate) * up``."""

import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components.models.mistral_large4.swiglu import HAVE_TRITON, rounded_swiglu

requires_triton_gpu = pytest.mark.skipif(
    not (HAVE_TRITON and torch.cuda.is_available()), reason="requires Triton on a CUDA GPU"
)


def eager_swiglu(projections: torch.Tensor) -> torch.Tensor:
    gate, up = projections.chunk(2, dim=-1)
    return F.silu(gate) * up


def run(fn, leaf: torch.Tensor, inter: int, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    leaf = leaf.detach().clone().requires_grad_()
    out = fn(leaf[:, : 2 * inter])
    out.backward(grad)
    return out.detach(), leaf.grad


@requires_triton_gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("row_padding", [0, 40])
def test_fused_swiglu_matches_eager_bitwise(dtype, row_padding):
    """Forward and backward equal the eager ops bit for bit, also for rows inside a wider allocation."""
    torch.manual_seed(0)
    rows, inter = 999, 1000
    # Row scales from 1e-3 to 12 cover SiLU's linear region and its saturation (|gate| up to ~70).
    scale = torch.logspace(-3, 1.08, rows, device="cuda")[:, None]
    leaf = (torch.randn(rows, 2 * inter + row_padding, device="cuda") * scale).to(dtype)
    grad = torch.randn(rows, inter, device="cuda").to(dtype)

    out, grad_projections = run(rounded_swiglu, leaf, inter, grad)
    ref_out, ref_grad_projections = run(eager_swiglu, leaf, inter, grad)

    assert torch.equal(out, ref_out)
    assert torch.equal(grad_projections, ref_grad_projections)


@requires_triton_gpu
def test_fused_swiglu_handles_empty_rows():
    projections = torch.empty(0, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out = rounded_swiglu(projections)
    out.sum().backward()
    assert out.shape == (0, 32)
    assert projections.grad.shape == (0, 64)


def test_cpu_swiglu_is_the_eager_composition():
    torch.manual_seed(0)
    projections = torch.randn(7, 12, dtype=torch.bfloat16)
    assert torch.equal(rounded_swiglu(projections), eager_swiglu(projections))
