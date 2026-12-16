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
"""The compiled CUDA RMSNorm, query epilogue and rotary-key copy keep the eager roundings."""

from collections.abc import Callable, Sequence

import pytest
import torch
from torch._dynamo.utils import counters

from nemo_automodel.components.models.mistral_large4.rope_utils import (
    MistralLarge4RMSNorm,
    append_rotary_key,
    apply_interleaved_rope,
    rms_norm,
    rotate_and_scale_query,
    scale_query,
)

requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="the compiled kernels run on CUDA")
HEADS, NOPE, ROTARY = 4, 64, 64


def query_inputs(tokens: int, device: str) -> list[torch.Tensor]:
    """BF16 queries and SSMax parameters, FP32 rotary tables and log positions."""
    generator = torch.Generator().manual_seed(tokens)
    q = torch.randn(tokens, HEADS, NOPE + ROTARY, generator=generator).to(torch.bfloat16)
    positions = torch.arange(tokens) % 1500
    angles = positions.float()[:, None] * torch.rand(ROTARY // 2, generator=generator)
    s = (0.1 * torch.randn(HEADS, generator=generator)).to(torch.bfloat16)
    b = (1 + 0.1 * torch.randn(HEADS, generator=generator)).to(torch.bfloat16)
    return [t.to(device) for t in (q, angles.cos(), angles.sin(), s, b, (positions.float() + 1).log())]


def key_inputs(tokens: int, device: str) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(tokens)
    k = torch.randn(tokens, HEADS, NOPE, generator=generator).to(torch.bfloat16)
    return [k.to(device), torch.randn(tokens, ROTARY, generator=generator).to(torch.bfloat16).to(device)]


def norm_inputs(tokens: int, width: int, device: str) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(tokens)
    x = (3 * torch.randn(tokens, width, generator=generator)).to(torch.bfloat16)
    return [x.to(device), (1 + 0.1 * torch.randn(width, generator=generator)).to(torch.bfloat16).to(device)]


def eager_query(*inputs: torch.Tensor) -> torch.Tensor:
    q, cos, sin, s, b, log_positions = inputs
    rotated = torch.cat((q[..., :NOPE], apply_interleaved_rope(q[..., NOPE:], (cos, sin))), -1)
    return scale_query(rotated, log_positions, s, b)


def fused_query(*inputs: torch.Tensor) -> torch.Tensor:
    q, cos, sin, s, b, log_positions = inputs
    return rotate_and_scale_query(q, (cos, sin), s, b, log_positions)


def eager_key(k: torch.Tensor, rotary_key: torch.Tensor) -> torch.Tensor:
    return torch.cat((k, rotary_key[:, None].expand(-1, k.shape[1], -1)), -1)


def forward_backward(
    fn: Callable[..., torch.Tensor], inputs: Sequence[torch.Tensor], trainable: Sequence[int]
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Run fn on fresh leaves and backpropagate a seeded random gradient; return output and trainable grads."""
    leaves = [x.detach().clone().requires_grad_(i in trainable) for i, x in enumerate(inputs)]
    out = fn(*leaves)
    out.backward(torch.randn(out.shape, generator=torch.Generator().manual_seed(7)).to(out))
    return out.detach(), [leaves[i].grad for i in trainable]


@requires_gpu
@pytest.mark.parametrize("tokens", [999, 1000])
def test_query_epilogue_matches_eager_bitwise(tokens):
    """Rotation plus SSMax equals the eager ops bit for bit, including the SSMax parameter gradients."""
    inputs = query_inputs(tokens, "cuda")
    out, grads = forward_backward(fused_query, inputs, trainable=(0, 3, 4))
    ref_out, ref_grads = forward_backward(eager_query, inputs, trainable=(0, 3, 4))
    assert torch.equal(out, ref_out)
    for grad, ref_grad in zip(grads, ref_grads):
        assert torch.equal(grad, ref_grad)


@requires_gpu
def test_query_epilogue_can_be_compiled_by_caller() -> None:
    inputs = query_inputs(7, "cuda")
    compiled = torch.compile(fused_query, backend="aot_eager", fullgraph=True)
    actual = forward_backward(compiled, inputs, trainable=(0, 3, 4))
    expected = forward_backward(eager_query, inputs, trainable=(0, 3, 4))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@requires_gpu
def test_rms_norm_can_be_compiled_by_caller() -> None:
    x, weight = norm_inputs(7, 32, "cuda")
    norm = MistralLarge4RMSNorm(32, eps=1e-5, dtype=torch.bfloat16, compile_norm=True).cuda()
    with torch.no_grad():
        norm.weight.copy_(weight)
    x.requires_grad_()
    weight.requires_grad_()
    actual = torch.compile(norm, backend="aot_eager", fullgraph=True)(x)
    expected = rms_norm(x, weight, norm.eps)
    gradient = torch.randn_like(expected)
    actual_grads = torch.autograd.grad(actual, (x, norm.weight), gradient)
    expected_grads = torch.autograd.grad(expected, (x, weight), gradient)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_grads, expected_grads, atol=0, rtol=0)


@requires_gpu
@pytest.mark.parametrize("tokens", [999, 1000])
def test_rotary_key_copy_matches_eager_bitwise(tokens):
    inputs = key_inputs(tokens, "cuda")
    out, grads = forward_backward(append_rotary_key, inputs, trainable=(0, 1))
    ref_out, ref_grads = forward_backward(eager_key, inputs, trainable=(0, 1))
    assert torch.equal(out, ref_out)
    for grad, ref_grad in zip(grads, ref_grads):
        assert torch.equal(grad, ref_grad)


@requires_gpu
def test_compiled_rms_norm_differs_from_eager_by_at_most_two_ulp():
    """Only the FP32 order of the sum of squares differs: rare one-ulp flips, plus one in the weight product."""
    x, weight = norm_inputs(1000, 6144, "cuda")
    upstream = torch.randn(x.shape, generator=torch.Generator().manual_seed(7)).to(x)
    norm = MistralLarge4RMSNorm(6144, eps=1e-5, dtype=torch.bfloat16, compile_norm=True).cuda()
    with torch.no_grad():
        norm.weight.copy_(weight)

    def compiled_run() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        norm.weight.grad = None
        leaf = x.detach().clone().requires_grad_()
        out = norm(leaf)
        out.backward(upstream)
        return out.detach(), leaf.grad, norm.weight.grad.clone()

    out, grad_x, grad_weight = compiled_run()
    ref_leaf, ref_weight = x.detach().clone().requires_grad_(), weight.detach().clone().requires_grad_()
    ref_out = rms_norm(ref_leaf, ref_weight, 1e-5)
    ref_out.backward(upstream)

    assert (out != ref_out).float().mean() < 1e-4
    torch.testing.assert_close(out, ref_out.detach(), rtol=2**-6, atol=0)
    # Reordered FP32 reductions in the backward move each gradient by at most about one ulp
    # of the tensor's largest element.
    for grad, ref_grad in ((grad_x, ref_leaf.grad), (grad_weight, ref_weight.grad)):
        torch.testing.assert_close(grad, ref_grad, rtol=0, atol=2**-7 * ref_grad.abs().max().item())
    # The reordered reductions are fixed, not atomic: a second run gives the same bits.
    for first, second in zip((out, grad_x, grad_weight), compiled_run()):
        assert torch.equal(first, second)


@requires_gpu
def test_new_token_counts_reuse_the_compiled_graphs():
    """Token counts are symbolic: only the first call of each kernel and width compiles."""
    norm = MistralLarge4RMSNorm(48, eps=1e-5, dtype=torch.bfloat16, compile_norm=True).cuda()
    calls = {
        "norm": lambda tokens: norm(norm_inputs(tokens, 48, "cuda")[0]),
        "query": lambda tokens: fused_query(*query_inputs(tokens, "cuda")),
        "key": lambda tokens: append_rotary_key(*key_inputs(tokens, "cuda")),
    }
    for name, call in calls.items():
        call(5)
        compiled = counters["stats"]["unique_graphs"]
        for tokens in (6, 17, 300):
            call(tokens)
        assert counters["stats"]["unique_graphs"] == compiled, name


@requires_gpu
def test_rms_norm_stays_eager_without_compile_norm():
    """Without compile_norm, CUDA runs the eager operations, which the compiled kernel differs from."""
    x, weight = norm_inputs(1000, 6144, "cuda")
    norm = MistralLarge4RMSNorm(6144, eps=1e-5, dtype=torch.bfloat16).cuda()
    with torch.no_grad():
        norm.weight.copy_(weight)
    assert torch.equal(norm(x), rms_norm(x, weight, 1e-5))


def test_cpu_runs_the_eager_operations():
    x, weight = norm_inputs(7, 32, "cpu")
    norm = MistralLarge4RMSNorm(32, eps=1e-5, dtype=torch.bfloat16, compile_norm=True)
    with torch.no_grad():
        norm.weight.copy_(weight)
    assert torch.equal(norm(x), rms_norm(x, weight, 1e-5))
    inputs = query_inputs(7, "cpu")
    assert torch.equal(fused_query(*inputs), eager_query(*inputs))
    k, rotary_key = key_inputs(7, "cpu")
    assert torch.equal(append_rotary_key(k, rotary_key), eager_key(k, rotary_key))
