# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Scheduled GPU parity coverage for the Triton LoRA kernels."""

import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components._peft.lora import LoRATritonFunction
from nemo_automodel.components._peft.lora_kernel import (
    lora_da_dx_update_wrapper,
    lora_db_update_wrapper,
    lora_forward_wrapper,
)
from nemo_automodel.components._peft.lora_mlp import _swiglu_bwd_inplace, _swiglu_fwd

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="LoRA Triton kernels require CUDA")


def set_up_inputs(
    bs=1, seq_len=64, h=2048, lora_dim=16, scale=32, h2=1024, dtype: torch.dtype = torch.float32, device: str = "cuda"
):
    x = 0.05 * torch.randn((bs * seq_len, h), dtype=dtype, device=device)
    lora_a = 0.05 * torch.randn((lora_dim, h), dtype=dtype, device=device)
    lora_b = 0.05 * torch.randn((h2, lora_dim), dtype=dtype, device=device)
    dy = 0.001 * torch.randn((bs * seq_len, h2), dtype=dtype).to(device)

    return x, lora_a, lora_b, scale, dy


TEST_PARAMS = [
    {"bs": 1, "seq_len": 128, "h": 512, "lora_dim": 16, "scale": 32, "h2": 256, "dtype": torch.float32},
    {"bs": 1, "seq_len": 128, "h": 512, "lora_dim": 16, "scale": 32, "h2": 256, "dtype": torch.float16},
    {"bs": 1, "seq_len": 128, "h": 512, "lora_dim": 16, "scale": 32, "h2": 256, "dtype": torch.bfloat16},
    {"bs": 1, "seq_len": 100, "h": 500, "lora_dim": 8, "scale": 32, "h2": 224, "dtype": torch.float32},
    {"bs": 1, "seq_len": 100, "h": 500, "lora_dim": 8, "scale": 32, "h2": 224, "dtype": torch.float16},
    {"bs": 1, "seq_len": 100, "h": 500, "lora_dim": 8, "scale": 32, "h2": 224, "dtype": torch.bfloat16},
]


@pytest.mark.parametrize("lora_params", TEST_PARAMS)
def test_forward_kernel(lora_params):
    dtype = lora_params["dtype"]
    x, lora_a, lora_b, scale, _ = set_up_inputs(**lora_params)
    triton_fwd = LoRATritonFunction.apply(x, lora_a, lora_b, scale, dtype)
    baseline_fwd = torch.matmul(torch.matmul(x, lora_a.t()), lora_b.t()) * scale
    assert torch.allclose(triton_fwd, baseline_fwd, atol=6e-2, rtol=6e-2)


@pytest.mark.parametrize("lora_params", TEST_PARAMS)
def test_da_dx_kernel(lora_params):
    dtype = lora_params["dtype"]
    x, lora_a, lora_b, scale, dy = set_up_inputs(**lora_params)
    dyb = torch.matmul(dy, lora_b)
    baseline_dlora_a = torch.matmul(x.t(), dyb) * scale
    baseline_dx = torch.matmul(dyb, lora_a) * scale

    triton_dlora_a, triton_x = lora_da_dx_update_wrapper(x.t(), dy, lora_b, lora_a, scale, dtype=dtype)
    assert torch.allclose(baseline_dlora_a, triton_dlora_a, atol=6e-2, rtol=6e-2)
    assert torch.allclose(baseline_dx, triton_x, atol=6e-2, rtol=6e-2)


@pytest.mark.parametrize("lora_params", TEST_PARAMS)
def test_db_kernel(lora_params):
    dtype = lora_params["dtype"]
    x, lora_a, _, scale, dy = set_up_inputs(**lora_params)
    baseline_dlora_b = torch.matmul(dy.t(), torch.matmul(x, lora_a.t())) * scale
    triton_dlora_b = lora_db_update_wrapper(lora_a, x.t(), dy, scale, dtype=dtype)
    assert torch.allclose(baseline_dlora_b, triton_dlora_b, atol=6e-2, rtol=6e-2)


_WIDE_FEATURES = 2**15
# The element offset row * _WIDE_FEATURES first reaches 2**31, which int32 cannot hold, at this row.
_FIRST_WRAPPED_ROW = 2**31 // _WIDE_FEATURES


@pytest.mark.parametrize(
    ("in_features", "out_features"),
    [pytest.param(64, _WIDE_FEATURES, id="wide_output"), pytest.param(_WIDE_FEATURES, 64, id="wide_input")],
)
def test_lora_kernels_address_rows_past_int32_offsets(in_features: int, out_features: int) -> None:
    """Rows past element 2**31 of an activation or gradient must be read and written at their own address.

    The kernels used to compute ``row * row_stride`` in int32. From row 65536 of a 32768-wide operand that
    product wrapped negative, so loads and stores went before the buffer: an illegal-address fault or silent
    corruption (issue #5316). ``wide_output`` covers the forward output stores and the backward ``dy`` loads.
    ``wide_input`` covers the forward ``x`` loads, the backward ``dx`` stores, and the ``dB`` kernel's
    transposed ``x`` loads.

    Activations and output gradients are zero outside 128 rows around the first wrapped row, so the
    ``d_lora_A`` and ``d_lora_B`` reductions over all tokens depend only on rows next to it. The token count
    ends at that window: each wide tensor is 4.3 GB in bfloat16, and a case peaks at about 8 GiB.
    """
    rank, scale, dtype = 16, 2.0, torch.bfloat16
    window = slice(_FIRST_WRAPPED_ROW - 64, _FIRST_WRAPPED_ROW + 64)
    torch.manual_seed(0)
    x = torch.zeros(window.stop, in_features, dtype=dtype, device="cuda")
    x[window] = torch.randn(128, in_features, dtype=dtype, device="cuda")
    grad_out = torch.zeros(window.stop, out_features, dtype=dtype, device="cuda")
    grad_out[window] = torch.randn(128, out_features, dtype=dtype, device="cuda")
    lora_a = (torch.randn(rank, in_features, device="cuda") / in_features**0.5).to(dtype).requires_grad_()
    lora_b = (torch.randn(out_features, rank, device="cuda") / rank**0.5).to(dtype).requires_grad_()
    x.requires_grad_()

    out = LoRATritonFunction.apply(x, lora_a, lora_b, scale, dtype)
    out.backward(grad_out)

    # FP32 autograd reference on the window, the only rows that reach the reductions over all tokens.
    x_ref = x.detach()[window].float().requires_grad_()
    a_ref = lora_a.detach().float().requires_grad_()
    b_ref = lora_b.detach().float().requires_grad_()
    out_ref = F.linear(F.linear(x_ref, a_ref) * scale, b_ref)
    out_ref.backward(grad_out[window].float())
    checks = {
        "out": (out.detach()[window], out_ref.detach()),
        "d_x": (x.grad[window], x_ref.grad),
        "d_lora_A": (lora_a.grad, a_ref.grad),
        "d_lora_B": (lora_b.grad, b_ref.grad),
    }
    for name, (actual, expected) in checks.items():
        # bfloat16 rounding leaves about 0.25% relative error; a wrapped address returns unrelated memory.
        error = ((actual.float() - expected).norm() / expected.norm()).item()
        assert error < 1e-2, f"{name}: relative error {error:.3e} against the FP32 reference"


def test_forward_strided_offsets_past_uint32() -> None:
    """A five-row view can reach offset 2**32 even though its numel() is only 80."""
    dtype = torch.bfloat16
    identity = torch.eye(16, device="cuda", dtype=dtype)
    expected = torch.arange(80, device="cuda", dtype=dtype).reshape(5, 16)
    # Reuse one 8 GiB allocation to check both input and output addressing.
    view = torch.empty_strided((5, 16), (2**30, 1), device="cuda", dtype=dtype)
    view.copy_(expected)
    out = lora_forward_wrapper(view, identity, identity, res=None, scale=1.0, dtype=dtype)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    view.zero_()
    lora_forward_wrapper(expected, identity, identity, res=view, scale=1.0, dtype=dtype)
    torch.testing.assert_close(view, expected, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [4, 5])
def test_backward_strided_offsets_across_uint32(tokens: int) -> None:
    """Backward must address sparse views on either side of the uint32 limit.

    Four rows end at offset 3 * 2**30 and five at exactly 2**32. Reuse one
    8 GiB allocation for the dA/dX kernel's dy and the dB kernel's transposed x.
    """
    dtype = torch.bfloat16
    view = torch.empty_strided((tokens, 1), (2**30, 1), device="cuda", dtype=dtype)
    expected = torch.arange(1, tokens + 1, device="cuda", dtype=dtype).reshape(tokens, 1)
    view.copy_(expected)
    a = torch.ones(16, 1, device="cuda", dtype=dtype)
    b = torch.ones(1, 16, device="cuda", dtype=dtype)
    x = torch.ones(tokens, 1, device="cuda", dtype=dtype)
    scale = 2.0

    da, dx = lora_da_dx_update_wrapper(x.t(), view, b, a, scale, dtype=dtype)
    torch.testing.assert_close(da, (x.t() @ expected @ b) * scale, rtol=0, atol=0)
    torch.testing.assert_close(dx, (expected @ b @ a) * scale, rtol=0, atol=0)

    db = lora_db_update_wrapper(a, view.t(), x, scale, dtype=dtype)
    torch.testing.assert_close(db, (a @ expected.t() @ x).t() * scale, rtol=0, atol=0)


def test_swiglu_kernels_address_elements_past_int32_offsets() -> None:
    """The fused LoRA MLP's SwiGLU kernels must reach elements past offset 2**31 of their flat buffers.

    They index the flattened [tokens, intermediate] activations with ``program_id * BLOCK`` up to
    ``n_elements``. Both were int32: the offset wrapped negative at element 2**31, the start of row 65536 of
    a 32768-wide activation, and Triton truncated the count, so the kernels either faulted or wrote nothing
    (issue #5316). This checks the forward and the in-place backward on the two rows around that element.
    The three [65600, 32768] bfloat16 buffers take 4.3 GB each, about 12 GiB in total.
    """
    rows = slice(_FIRST_WRAPPED_ROW - 1, _FIRST_WRAPPED_ROW + 1)
    torch.manual_seed(0)
    e = torch.zeros(_FIRST_WRAPPED_ROW + 64, _WIDE_FEATURES, dtype=torch.bfloat16, device="cuda")
    g = torch.zeros_like(e)
    e[rows] = torch.randn(2, _WIDE_FEATURES, dtype=torch.bfloat16, device="cuda")
    g[rows] = torch.randn(2, _WIDE_FEATURES, dtype=torch.bfloat16, device="cuda")
    # FP32 autograd reference on the checked rows.
    e_ref = e[rows].float().requires_grad_()
    g_ref = g[rows].float().requires_grad_()
    h_ref = F.silu(e_ref) * g_ref

    h = _swiglu_fwd(e, g)
    torch.testing.assert_close(h[rows], h_ref.detach().to(torch.bfloat16))

    # Reuse h as the incoming gradient d_h; the backward overwrites (d_h, e, g) with (h, d_g, d_e).
    d_h = h
    h_ref.backward(d_h[rows].float())
    _swiglu_bwd_inplace(d_h, e, g)
    torch.testing.assert_close(d_h[rows], h_ref.detach().to(torch.bfloat16))
    torch.testing.assert_close(e[rows], g_ref.grad.to(torch.bfloat16))
    torch.testing.assert_close(g[rows], e_ref.grad.to(torch.bfloat16))


@pytest.mark.parametrize("lora_dtype", [torch.bfloat16, torch.float16])
def test_memory_efficient_lora_declines_triton_on_mixed_dtype(lora_dtype):
    """Mixed-dtype LoRA must fall back off the Triton kernels and match the torch path exactly.

    The kernels hand their operands to ``tl.dot``, which asserts one dtype, and they run outside
    autocast — so the FSDP2 ``output_dtype=float32`` layout from issue #3652 (FP32 activations,
    BF16 adapters) used to abort compilation with "Both operands must be same dtype".

    This calls ``apply_memory_efficient_lora`` directly rather than going through
    ``apply_lora_to_linear_modules``: ``patch_linear_module`` force-disables Triton whenever
    TransformerEngine is importable, and the CI image builds TE, so a recipe-level test could never
    reach the kernels here.
    """
    from nemo_automodel.components._peft.lora import apply_memory_efficient_lora

    torch.manual_seed(0)
    scale = 2.5  # != 1.0 so a dropped scale cannot hide
    x = torch.randn(64, 128, dtype=torch.float32, device="cuda")
    lora_a = (0.05 * torch.randn(16, 128, device="cuda")).to(lora_dtype)
    lora_b = (0.05 * torch.randn(96, 16, device="cuda")).to(lora_dtype)
    grad_out = torch.randn(64, 96, dtype=torch.float32, device="cuda")

    def run(use_triton_kernel):
        xg = x.clone().requires_grad_(True)
        a = lora_a.clone().requires_grad_(True)
        b = lora_b.clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=lora_dtype):
            out = apply_memory_efficient_lora(xg, a, b, scale, use_triton_kernel)
        (out.float() * grad_out).sum().backward()
        return out.float(), xg.grad, a.grad, b.grad

    triton_path = run(True)  # must not raise: the kernels are declined for mixed dtype
    torch_path = run(False)

    assert triton_path[1].dtype == torch.float32
    for name, got, want in zip(("out", "d_x", "d_lora_A", "d_lora_B"), triton_path, torch_path):
        # Declining means literally running the torch path, so this is exact, not approximate.
        torch.testing.assert_close(got, want, rtol=0, atol=0, msg=f"{name} diverged from the torch path")
