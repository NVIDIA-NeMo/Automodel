# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

import nemo_automodel.components.quantization.nvfp4 as nvfp4_module
from nemo_automodel.components.quantization.mxfp4 import _FP4_E2M1_TABLE
from nemo_automodel.components.quantization.nvfp4 import (
    E2M1_MAX,
    E4M3_MAX,
    NVFP4_BLOCK_SIZE,
    NVFP4GroupedMM,
    compile_nvfp4_dequantization,
    dequantize_nvfp4,
    quantize_nvfp4,
    quantize_nvfp4_modelopt,
)

E, N, K = 3, 16, 128  # [experts, out, in]; K blockable by 16 and 16-byte aligned for the grouped GEMM


def _grouped_mm_available(device: torch.device) -> bool:
    x = torch.randn(4, K, dtype=torch.bfloat16, device=device)
    w = torch.randn(2, K, N, dtype=torch.bfloat16, device=device)
    try:
        torch._grouped_mm(x, w, offs=torch.tensor([2, 4], dtype=torch.int32, device=device))
    except (RuntimeError, NotImplementedError):
        return False
    return True


def test_storage_layout_is_half_byte_per_param_plus_block_and_row_scales():
    w = torch.randn(E, N, K, dtype=torch.bfloat16)
    packed, scales, global_scale = quantize_nvfp4(w)
    assert packed.dtype == torch.uint8 and packed.shape == (E, N, K // 2)
    assert scales.dtype == torch.float8_e4m3fn and scales.shape == (E, N, K // NVFP4_BLOCK_SIZE)
    assert global_scale.dtype == torch.float32 and global_scale.shape == (E, N)
    assert packed.numel() + scales.numel() == w.numel() * 0.5625


def test_last_dim_must_be_blockable():
    with pytest.raises(ValueError, match="divisible"):
        quantize_nvfp4(torch.randn(2, 8, 40))


def test_modelopt_layout_decodes_even_column_from_the_low_nibble():
    """The ModelOpt / TensorRT-LLM packing keeps column 2i in the low nibble of byte i."""
    codes = torch.tensor([[1, 7, 9, 0]], dtype=torch.uint8)  # 0.5, 6.0, -0.5, 0.0
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    scales = torch.ones(1, 1, dtype=torch.float32).to(torch.float8_e4m3fn)
    packed = torch.cat([packed, torch.zeros(1, NVFP4_BLOCK_SIZE // 2 - 2, dtype=torch.uint8)], dim=-1)
    out = dequantize_nvfp4(packed, scales, torch.ones(1), torch.float32)
    assert out[0, :4].tolist() == [0.5, 6.0, -0.5, 0.0]


def test_values_on_the_e2m1_grid_round_trip_exactly():
    torch.manual_seed(0)
    n_blocks = K // NVFP4_BLOCK_SIZE
    codes = torch.randint(0, 16, (E, N, n_blocks, NVFP4_BLOCK_SIZE))
    codes[..., 0] = 7  # a +6.0 code in every block, so amax(block) / 6 recovers the block scale exactly
    # Power-of-two block scales with the row maximum fixed at 4: the row scale becomes 4 / 448 and every
    # recovered block scale is 2^e * 112 = 7 * 2^(e+4), representable in e4m3 (3 mantissa bits).
    exponents = torch.randint(-3, 3, (E, N, n_blocks))
    exponents[..., 0] = 2
    scales = 2.0 ** exponents.float()
    w = (_FP4_E2M1_TABLE[codes] * scales.unsqueeze(-1)).reshape(E, N, K)
    packed, q_scales, global_scale = quantize_nvfp4(w)
    torch.testing.assert_close(global_scale, torch.full((E, N), 4.0 / 448.0), rtol=0, atol=0)
    torch.testing.assert_close(q_scales.float(), scales * 112.0, rtol=0, atol=0)
    torch.testing.assert_close(dequantize_nvfp4(packed, q_scales, global_scale, torch.float32), w, rtol=1e-6, atol=1e-6)


def test_modelopt_quantization_uses_one_tensor_scale():
    torch.manual_seed(0)
    w = torch.randn(N, K, dtype=torch.bfloat16) * 3
    packed, scales, tensor_scale = quantize_nvfp4_modelopt(w)
    assert tensor_scale.shape == () and tensor_scale.dtype == torch.float32
    torch.testing.assert_close(tensor_scale, w.float().abs().amax() / (E2M1_MAX * E4M3_MAX), rtol=0, atol=0)
    assert packed.shape == (N, K // 2) and scales.shape == (N, K // NVFP4_BLOCK_SIZE)
    dq = dequantize_nvfp4(packed, scales, tensor_scale.expand(N), torch.float32)
    err = (dq - w.float()).abs()
    scale = scales.float() * tensor_scale
    assert torch.all(err.view(N, -1, NVFP4_BLOCK_SIZE) <= 1.0 * scale.unsqueeze(-1) + 1e-6)
    # The same codes and block scales come out of the row-wise API when the tensor scale is passed in.
    packed2, scales2, rows = quantize_nvfp4(w, global_scale=tensor_scale)
    assert torch.equal(packed2, packed) and torch.equal(scales2.view(torch.uint8), scales.view(torch.uint8))
    assert torch.equal(rows, tensor_scale.expand(N))


def test_chunked_dequantization_matches_single_chunk(monkeypatch):
    torch.manual_seed(0)
    packed, scales, global_scale = quantize_nvfp4(torch.randn(E, N, K, dtype=torch.bfloat16))
    whole = dequantize_nvfp4(packed, scales, global_scale, torch.bfloat16)
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_CHUNK_ELEMS", 5 * K)  # five rows per chunk, rows not divisible by it
    chunked = dequantize_nvfp4(packed, scales, global_scale, torch.bfloat16)
    assert torch.equal(whole, chunked)


def test_dequantize_rejects_mismatched_scale_shapes():
    packed, scales, global_scale = quantize_nvfp4(torch.randn(E, N, K))
    with pytest.raises(ValueError, match="scales shape"):
        dequantize_nvfp4(packed, scales[:, :, :-1], global_scale, torch.float32)
    with pytest.raises(ValueError, match="global_scale shape"):
        dequantize_nvfp4(packed, scales, global_scale[0], torch.float32)


def test_dequantize_error_is_bounded_by_the_e2m1_step():
    torch.manual_seed(0)
    w = torch.randn(E, N, K, dtype=torch.float32)
    packed, scales, global_scale = quantize_nvfp4(w)
    dq = dequantize_nvfp4(packed, scales, global_scale, torch.float32)
    scale = scales.to(torch.float32) * global_scale.unsqueeze(-1)  # [E, N, K // 16]
    err = (dq - w).abs().view(E, N, -1, NVFP4_BLOCK_SIZE)
    # Largest gap between consecutive e2m1 magnitudes is 2 (4 -> 6), so rounding costs at most one decode scale;
    # a block whose e4m3 scale rounded down clamps its amax to 6 at a cost below 0.4 scales.
    bound = 1.0 * scale.unsqueeze(-1) + 1e-6
    assert torch.all(err <= bound)
    assert torch.all(scales.to(torch.float32) <= E4M3_MAX)


def test_quantize_dequantize_idempotent():
    torch.manual_seed(0)
    w = torch.randn(E, N, K, dtype=torch.bfloat16)
    dq1 = dequantize_nvfp4(*quantize_nvfp4(w), torch.bfloat16)
    dq2 = dequantize_nvfp4(*quantize_nvfp4(dq1), torch.bfloat16)
    assert torch.equal(dq1, dq2)


def test_zero_row_decodes_to_zeros():
    w = torch.zeros(2, K, dtype=torch.bfloat16)
    w[1, NVFP4_BLOCK_SIZE:] = 1.5
    packed, scales, global_scale = quantize_nvfp4(w)
    dq = dequantize_nvfp4(packed, scales, global_scale, torch.bfloat16)
    assert torch.equal(dq[0], torch.zeros(K, dtype=torch.bfloat16))
    assert torch.equal(dq[1, :NVFP4_BLOCK_SIZE], torch.zeros(NVFP4_BLOCK_SIZE, dtype=torch.bfloat16))
    assert torch.equal(dq[1, NVFP4_BLOCK_SIZE:], torch.full((K - NVFP4_BLOCK_SIZE,), 1.5, dtype=torch.bfloat16))


def test_int8_packed_input_is_accepted():
    w = torch.randn(2, K, dtype=torch.bfloat16)
    packed, scales, global_scale = quantize_nvfp4(w)
    a = dequantize_nvfp4(packed, scales, global_scale, torch.float32)
    b = dequantize_nvfp4(packed.view(torch.int8), scales, global_scale, torch.float32)
    assert torch.equal(a, b)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_grouped_mm_dequantizes_and_backpropagates_to_the_input(device):
    device = torch.device(device)
    if not _grouped_mm_available(device):
        pytest.skip("torch._grouped_mm is not available on this device")
    torch.manual_seed(0)
    packed, scales, global_scale = quantize_nvfp4(torch.randn(E, N, K, dtype=torch.bfloat16, device=device))
    x = torch.randn(8, K, dtype=torch.bfloat16, device=device, requires_grad=True)
    offs = torch.tensor([3, 3, 8], dtype=torch.int32, device=device)  # expert 1 receives no tokens
    out = NVFP4GroupedMM.apply(x, packed, scales, global_scale, offs)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    x_ref = x.detach().clone().requires_grad_(True)
    w_t = dequantize_nvfp4(packed, scales, global_scale, torch.bfloat16)  # [E, N, K]
    ref = torch._grouped_mm(x_ref, w_t.transpose(-2, -1), offs=offs)
    ref.backward(grad_out)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=0, atol=0)


def _packed_like_a_checkpoint(
    rows: int, k: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random packed rows over every code, a spread of block scales, and a zero row.

    Args:
        rows: Number of rows.
        k: Columns per row, divisible by 16.
        device: Device of the tensors.

    Returns:
        Tuple of (``uint8`` codes ``[rows, k // 2]``, ``float8_e4m3fn`` block scales ``[rows, k // 16]``,
        ``float32`` row scales ``[rows]``).
    """
    generator = torch.Generator().manual_seed(0)
    packed = torch.randint(0, 256, (rows, k // 2), generator=generator, dtype=torch.uint8)
    # Block scales from the smallest e4m3 subnormal to the largest value, row scales over a few decades.
    exponents = torch.randint(-9, 9, (rows, k // NVFP4_BLOCK_SIZE), generator=generator)
    mantissas = 1.0 + torch.randint(0, 8, (rows, k // NVFP4_BLOCK_SIZE), generator=generator) / 8.0
    scales = (mantissas * 2.0**exponents).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    global_scale = torch.rand(rows, generator=generator) * 10.0 ** torch.randint(-6, 1, (rows,), generator=generator)
    packed[0] = 0
    return packed.to(device), scales.to(device), global_scale.to(device)


_BITS = {2: torch.int16, 4: torch.int32, 8: torch.int64}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_row_function_matches_the_loop_bit_for_bit(monkeypatch, dtype):
    """``_dequant_rows`` in eager PyTorch gives the bits of the loop in ``dequantize_nvfp4``."""
    packed, scales, global_scale = _packed_like_a_checkpoint(rows=24, k=K, device=torch.device("cpu"))
    global_scale[1] *= -1.0
    global_scale[2] = 1e-38  # products below the normal numbers
    expected = dequantize_nvfp4(packed, scales, global_scale, dtype)

    monkeypatch.setattr(nvfp4_module, "_dequant_rows_dispatch", nvfp4_module._dequant_rows)
    out = nvfp4_module._dequantize_compiled(packed, scales, global_scale, dtype)

    # The bits, so that a zero and a negative zero are told apart.
    assert out.dtype == dtype
    assert torch.equal(out.view(_BITS[dtype.itemsize]), expected.view(_BITS[dtype.itemsize]))


def _compile_fresh(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Run ``compile_nvfp4_dequantization`` from the uncompiled state; ``monkeypatch`` undoes it after the test.

    Returns:
        The list that receives the row count of every call of the compiled function.
    """
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_COMPILED", False)
    monkeypatch.setattr(nvfp4_module, "_dequant_rows_dispatch", nvfp4_module._dequant_rows)
    monkeypatch.setattr(nvfp4_module, "_compiled_shapes", set())
    monkeypatch.setattr(nvfp4_module, "_refused_shapes", set())
    monkeypatch.setattr(nvfp4_module, "_COMPILED_MIN_ELEMS", K)
    # Dynamo keeps the specializations with the code object of ``_dequant_rows``, not with the wrapper.
    torch.compiler.reset()
    compile_nvfp4_dequantization()
    compiled = nvfp4_module._dequant_rows_dispatch
    calls: list[int] = []

    def counted(codes: torch.Tensor, *args: object) -> torch.Tensor:
        # Only a call that ran compiled is counted: one past the recompile limit raises.
        out = compiled(codes, *args)
        calls.append(codes.shape[0])
        return out

    monkeypatch.setattr(nvfp4_module, "_dequant_rows_dispatch", counted)
    return calls


def _refuse(*args: object, **kwargs: object) -> None:
    raise AssertionError("the compiled function must not be called")


def test_compile_nvfp4_dequantization_wraps_once(monkeypatch):
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_COMPILED", False)
    monkeypatch.setattr(nvfp4_module, "_dequant_rows_dispatch", nvfp4_module._dequant_rows)
    compile_nvfp4_dequantization()
    assert nvfp4_module._DEQUANT_COMPILED is True
    compiled = nvfp4_module._dequant_rows_dispatch
    assert compiled is not nvfp4_module._dequant_rows
    compile_nvfp4_dequantization()
    assert nvfp4_module._dequant_rows_dispatch is compiled


def test_cpu_tensors_take_the_loop(monkeypatch):
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_COMPILED", True)
    monkeypatch.setattr(nvfp4_module, "_dequant_rows_dispatch", _refuse)
    monkeypatch.setattr(nvfp4_module, "_COMPILED_MIN_ELEMS", K)
    packed, scales, global_scale = _packed_like_a_checkpoint(rows=4, k=K, device=torch.device("cpu"))
    dequantize_nvfp4(packed, scales, global_scale, torch.bfloat16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the compiled path is for CUDA tensors")
def test_the_loop_is_taken_when_not_compiled_for_small_tensors_and_for_scale_gradients_on_cuda(monkeypatch):
    monkeypatch.setattr(nvfp4_module, "_dequant_rows_dispatch", _refuse)
    packed, scales, global_scale = _packed_like_a_checkpoint(rows=4, k=K, device=torch.device("cuda"))

    # Before ``compile_nvfp4_dequantization``, whatever the size.
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_COMPILED", False)
    monkeypatch.setattr(nvfp4_module, "_COMPILED_MIN_ELEMS", K)
    expected = dequantize_nvfp4(packed, scales, global_scale, torch.bfloat16)
    # After it: 4 rows of K values, one value under the least.
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_COMPILED", True)
    monkeypatch.setattr(nvfp4_module, "_COMPILED_MIN_ELEMS", 4 * K + 1)
    dequantize_nvfp4(packed, scales, global_scale, torch.bfloat16)
    monkeypatch.setattr(nvfp4_module, "_COMPILED_MIN_ELEMS", K)
    # Codes whose first byte no int64 can start at.
    shifted = torch.cat([packed.new_zeros(1), packed.flatten()])[1:].view(packed.shape)
    assert torch.equal(dequantize_nvfp4(shifted, scales, global_scale, torch.bfloat16), expected)
    out = dequantize_nvfp4(packed, scales, global_scale.requires_grad_(True), torch.bfloat16)
    assert out.requires_grad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the compiled path is for CUDA tensors")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_compiled_dequantization_matches_the_loop_bit_for_bit_on_cuda(monkeypatch, dtype):
    device = torch.device("cuda")
    packed, scales, global_scale = _packed_like_a_checkpoint(rows=24, k=K, device=device)
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_COMPILED", False)
    expected = dequantize_nvfp4(packed, scales, global_scale, dtype)

    calls = _compile_fresh(monkeypatch)
    out = dequantize_nvfp4(packed, scales, global_scale, dtype)

    assert calls == [24]
    assert out.dtype == dtype
    assert torch.equal(out.view(_BITS[dtype.itemsize]), expected.view(_BITS[dtype.itemsize]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the compiled path is for CUDA tensors")
def test_compiling_takes_no_pinned_host_memory_on_cuda(monkeypatch, tmp_path):
    """Compiling saves no copy of the weight in pinned host memory."""
    # A kernel chosen in an earlier run is not found here.
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    inputs = _packed_like_a_checkpoint(rows=4096, k=K, device=torch.device("cuda"))
    torch.compiler.reset()
    calls = _compile_fresh(monkeypatch)
    torch._C._host_emptyCache()
    before = torch.cuda.host_memory_stats()["allocated_bytes.current"]
    torch.cuda.empty_cache()
    # The peak leaves no room for a copy on the GPU.
    torch.cuda.reset_peak_memory_stats()

    out = dequantize_nvfp4(*inputs, torch.bfloat16)

    assert calls == [4096]
    grown = torch.cuda.host_memory_stats()["allocated_bytes.current"] - before
    assert grown < out.numel() * out.element_size()


def test_only_the_first_shapes_take_the_compiled_function(monkeypatch):
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_COMPILED", True)
    monkeypatch.setattr(nvfp4_module, "_COMPILED_MIN_ELEMS", 8 * K)
    monkeypatch.setattr(nvfp4_module, "_COMPILED_MAX_SHAPES", 3)
    monkeypatch.setattr(nvfp4_module, "_compiled_shapes", set())
    monkeypatch.setattr(nvfp4_module, "_refused_shapes", {(11, K // 2, torch.bfloat16, torch.device("cuda"), False)})

    class Codes:
        """The attributes of a CUDA tensor that the decision reads."""

        device = torch.device("cuda")

        def __init__(self, rows: int, offset: int = 0, inference: bool = False) -> None:
            self.shape, self.offset, self.inference = (rows, K // 2), offset, inference

        def numel(self) -> int:
            return self.shape[0] * self.shape[1]

        def storage_offset(self) -> int:
            return self.offset

        def is_inference(self) -> bool:
            return self.inference

    e4m3 = torch.empty(0, dtype=torch.float8_e4m3fn)

    def takes(
        rows: int, dtype: torch.dtype = torch.bfloat16, offset: int = 0, inference: bool = False, scales=e4m3
    ) -> bool:
        return nvfp4_module._takes_compiled(Codes(rows, offset, inference), scales, dtype)

    # A small weight, an output of another dtype, misaligned codes, scales that are not e4m3 and a refused shape take
    # no place.
    assert not takes(7)
    assert not takes(8, dtype=torch.float8_e4m3fn)
    assert not takes(8, offset=4)
    assert not takes(8, scales=torch.empty(0))
    assert not takes(11)
    assert takes(8) and takes(9) and takes(8, inference=True)
    assert not takes(10)
    assert not takes(8, dtype=torch.float16)
    assert takes(8) and takes(9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the compiled path is for CUDA tensors")
def test_compiled_dequantization_stays_compiled_in_both_passes_on_cuda(monkeypatch):
    """Every shape that takes the compiled function stays compiled, in autograd's thread of the backward pass too."""
    device = torch.device("cuda")
    inputs = [_packed_like_a_checkpoint(rows=rows, k=K, device=device) for rows in range(8, 14)]
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_COMPILED", False)
    expected = [dequantize_nvfp4(*tensors, torch.bfloat16) for tensors in inputs]
    outs: list[torch.Tensor] = []

    class Both(torch.autograd.Function):
        """Dequantizes every weight in the forward pass and again in the backward pass."""

        @staticmethod
        def forward(ctx: object, x: torch.Tensor) -> torch.Tensor:
            outs.extend(dequantize_nvfp4(*tensors, torch.bfloat16) for tensors in inputs)
            return x * 1

        @staticmethod
        def backward(ctx: object, grad: torch.Tensor) -> torch.Tensor:
            outs.extend(dequantize_nvfp4(*tensors, torch.bfloat16) for tensors in inputs)
            return grad

    def step() -> None:
        Both.apply(torch.ones(1, device=device, requires_grad=True)).sum().backward()

    calls = _compile_fresh(monkeypatch)
    step()
    graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    step()

    # The second step compiled nothing, and no shape met the recompile limit and went to the loop.
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == graphs
    assert nvfp4_module._refused_shapes == set()
    assert calls == [8, 9, 10, 11] * 4
    for out, want in zip(outs, expected * 4, strict=True):
        assert torch.equal(out, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the compiled path is for CUDA tensors")
def test_a_shape_past_the_recompile_limit_takes_the_loop_on_cuda(monkeypatch):
    """Past dynamo's recompile limit a weight goes to the loop, with its values, and not to eager PyTorch."""
    device = torch.device("cuda")
    first, second = (_packed_like_a_checkpoint(rows=rows, k=K, device=device) for rows in (8, 9))
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_COMPILED", False)
    expected = dequantize_nvfp4(*second, torch.bfloat16)

    calls = _compile_fresh(monkeypatch)
    # The patch is thread-local, as is the limit; both calls run in this thread.
    with torch._dynamo.config.patch(recompile_limit=1):
        dequantize_nvfp4(*first, torch.bfloat16)
        out = dequantize_nvfp4(*second, torch.bfloat16)
        again = dequantize_nvfp4(*second, torch.bfloat16)

    assert calls == [8]
    assert nvfp4_module._refused_shapes == {(9, K // 2, torch.bfloat16, first[0].device, False)}
    assert nvfp4_module._compiled_shapes == {(8, K // 2, torch.bfloat16, first[0].device, False)}
    assert torch.equal(out, expected) and torch.equal(again, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the compiled path is for CUDA tensors")
def test_grouped_mm_with_compiled_dequantization_matches_the_loop_on_cuda(monkeypatch):
    device = torch.device("cuda")
    if not _grouped_mm_available(device):
        pytest.skip("torch._grouped_mm is not available on this device")
    torch.manual_seed(0)
    packed, scales, global_scale = quantize_nvfp4(torch.randn(E, N, K, dtype=torch.bfloat16, device=device))
    offs = torch.tensor([3, 7, 12], dtype=torch.int32, device=device)

    def run() -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.randn(12, K, dtype=torch.bfloat16, device=device, generator=torch.Generator(device).manual_seed(1))
        x.requires_grad_(True)
        out = NVFP4GroupedMM.apply(x, packed, scales, global_scale, offs)
        out.float().square().sum().backward()
        return out.detach(), x.grad

    monkeypatch.setattr(nvfp4_module, "_DEQUANT_COMPILED", False)
    expected_out, expected_grad = run()
    calls = _compile_fresh(monkeypatch)
    out, grad = run()

    # 48 rows, in the forward pass and in the backward pass.
    assert calls == [48] * 2
    assert torch.equal(out, expected_out)
    assert torch.equal(grad, expected_grad)


def test_quantize_keeps_subnormal_block_scales():
    """e4m3 block scales reach 2^-9 (subnormal); clamping at the normal minimum would zero small blocks."""
    w = torch.zeros(1, 2 * NVFP4_BLOCK_SIZE)
    w[0, 0], w[0, 1] = 6.0 / 512, 1.0 / 512  # block 0: max code 6 at scale 2^-9, second value code 1
    w[0, NVFP4_BLOCK_SIZE] = 6.0  # block 1 keeps the row amax at 6
    packed, scales, global_scale = quantize_nvfp4(w, global_scale=torch.tensor(1.0))
    assert float(scales[0, 0]) == 2.0**-9 and float(scales[0, 1]) == 1.0
    dq = dequantize_nvfp4(packed, scales, global_scale, torch.float32)
    assert dq[0, 0].item() == 6.0 / 512 and dq[0, 1].item() == 1.0 / 512 and dq[0, NVFP4_BLOCK_SIZE].item() == 6.0
    assert torch.equal(dq[0, 2:NVFP4_BLOCK_SIZE], torch.zeros(NVFP4_BLOCK_SIZE - 2))
