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

"""Check indexed QSA against an independent, per-slot FP64 attention reference."""

import pytest
import torch

from nemo_automodel.components.models.qwen3_8_flash_next.qsa import qsa_gqa_attention, select_qsa_cuda_kernel

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9, reason="Triton QSA requires SM90+"
)


def _reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, routes: torch.Tensor, scale: float) -> torch.Tensor:
    """Gather FP64 BSHD K/V by [batch, query, slot] indices and return a Q-shaped tensor."""
    # Indexing by slot preserves duplicates. Avoid all-negative-infinity softmax on empty rows.
    valid = (routes >= 0) & (routes < k.size(1))
    idx = routes.masked_fill(~valid, 0).long()
    batch = torch.arange(q.size(0), device=q.device)[:, None, None]
    grouped = q.unflatten(2, (k.size(2), -1))
    scores = torch.einsum("bqhgd,bqrhd->bqhgr", grouped, k[batch, idx]) * scale
    mask = valid[:, :, None, None, :]
    scores = scores.masked_fill(~mask, -torch.inf)
    weights = scores.masked_fill(~mask.any(-1, keepdim=True), 0).softmax(-1).masked_fill(~mask, 0)
    return torch.einsum("bqhgr,bqrhd->bqhgd", weights, v[batch, idx]).flatten(2, 3)


@pytest.mark.parametrize("heads,width", [(16, 2051), (24, 73)])
def test_triton_qsa_output_and_gradients(heads: int, width: int) -> None:
    """Local Q, global KV, strided BF16 inputs, repeated keys and empty rows."""
    torch.manual_seed(123)
    queries, keys = 7, 2113
    q = torch.randn(2, heads, queries, 256, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    k, v = torch.randn(2, 2, keys, 2, 256, device="cuda", dtype=q.dtype).unbind(0)
    ids = torch.randint(keys, (2, queries, width * 2), dtype=torch.int32, device="cuda")[..., ::2]
    ids[:, 0] = -1
    ids[:, 1, :-1] = -1
    ids[:, 2, 0] = keys
    ids[:, 3, 1] = ids[:, 3, 0]
    inputs = [x.detach().requires_grad_() for x in (q, k, v)]
    ref_inputs = [x.detach().double().requires_grad_() for x in inputs]
    expected = _reference(*ref_inputs, ids, 0.05)
    actual = qsa_gqa_attention(*inputs, ids, cuda_kernel=select_qsa_cuda_kernel("triton"), softmax_scale=0.05)
    grad = torch.randn_like(q)
    grads = torch.autograd.grad(actual, inputs, grad)
    reference = torch.autograd.grad(expected, ref_inputs, grad.double())
    assert not actual[:, 0].count_nonzero()
    assert not grads[0][:, 0].count_nonzero()
    for result, target in zip((actual, *grads), (expected, *reference), strict=True):
        assert result.dtype == torch.bfloat16 and result.shape == target.shape
        # Same BF16 relative L2 budget as the FA4 QSA tests.
        assert (result.double() - target).norm() <= 0.004 * target.norm() + 1e-8


def test_triton_qsa_backward_with_dominant_key() -> None:
    """A near-one probability makes the softmax derivative sensitive to rounding the output."""
    q = torch.zeros(1, 1, 8, 256, dtype=torch.bfloat16, device="cuda")
    k = torch.zeros(1, 2, 1, 256, dtype=q.dtype, device=q.device)
    v = torch.zeros_like(k)
    # Logits [6, 0] and values [1, 0] give O = sigmoid(6) in the first channel.
    # Rounding O to BF16 before forming 1 - O would distort dQ and dK.
    q[..., 0] = 16
    k[:, 0, :, 0] = 6
    v[:, 0, :, 0] = 1
    routes = torch.tensor([[[0, 1]]], device=q.device, dtype=torch.int32)
    inputs = [x.requires_grad_() for x in (q, k, v)]
    ref_inputs = [x.detach().double().requires_grad_() for x in inputs]
    y = qsa_gqa_attention(*inputs, routes, cuda_kernel=select_qsa_cuda_kernel("triton"))
    ref = _reference(*ref_inputs, routes, 1 / 16)
    gradients = torch.autograd.grad(y[..., 0].sum(), inputs)
    expected = torch.autograd.grad(ref[..., 0].sum(), ref_inputs)
    for actual, target in zip(gradients, expected, strict=True):
        torch.testing.assert_close(actual.double(), target, rtol=0.005, atol=1e-7)


def test_triton_qsa_bf16_residual_accuracy() -> None:
    """Check that intermediate BF16 rounding does not change the final BF16 results."""
    q = torch.zeros(1, 1, 1, 256, dtype=torch.bfloat16, device="cuda")
    k = torch.zeros(1, 2, 1, 256, dtype=q.dtype, device=q.device)
    v = torch.zeros_like(k)
    # Logits [0, -1] give output sigmoid(-1). The orthogonal components and dO=11
    # make early rounding of the score gradients and probabilities visible after the final cast.
    q[..., 0], q[..., 1] = 16, 3
    k[:, 1, :, 0], k[:, 1, :, 2] = -1, 3
    v[:, 1, :, 0] = 1
    routes = torch.tensor([[[0, 1]]], dtype=torch.int32, device=q.device)
    inputs = [x.requires_grad_() for x in (q, k, v)]
    ref_inputs = [x.detach().double().requires_grad_() for x in inputs]
    y = qsa_gqa_attention(*inputs, routes, cuda_kernel=select_qsa_cuda_kernel("triton"))
    ref = _reference(*ref_inputs, routes, 1 / 16)
    grad = torch.zeros_like(y)
    grad[..., 0] = 11
    gradients = torch.autograd.grad(y, inputs, grad)
    expected = torch.autograd.grad(ref, ref_inputs, grad.double())
    for actual, target in zip((y, *gradients), (ref, *expected), strict=True):
        torch.testing.assert_close(actual, target.bfloat16(), rtol=0, atol=0)


def test_triton_qsa_leading_empty_tiles() -> None:
    """Two empty tiles must leave the running maximum at negative infinity."""
    q = torch.zeros(1, 1, 1, 256, dtype=torch.bfloat16, device="cuda")
    k = torch.zeros(1, 2, 1, 256, dtype=q.dtype, device=q.device)
    v = torch.zeros_like(k)
    # If the empty tiles set the running maximum to zero, both exp(-200) weights underflow.
    q[..., 0] = 16
    k[..., 0] = -200
    k[:, 1, :, 1] = 1
    v[:, 1, :, 0] = 1
    routes = torch.tensor([[[-1] * 64 + [0, 1]]], dtype=torch.int32, device=q.device)
    inputs = [x.requires_grad_() for x in (q, k, v)]
    y = qsa_gqa_attention(*inputs, routes, cuda_kernel=select_qsa_cuda_kernel("triton"))
    # Identical logits give equal weights and dQ[1] = 0.5 * (1 - 0.5) / 16.
    torch.testing.assert_close(y[..., 0], torch.full_like(y[..., 0], 0.5), rtol=0, atol=0)
    (dq,) = torch.autograd.grad(y[..., 0].sum(), q)
    torch.testing.assert_close(dq[..., 1], torch.full_like(dq[..., 1], 1 / 64), rtol=0, atol=0)
