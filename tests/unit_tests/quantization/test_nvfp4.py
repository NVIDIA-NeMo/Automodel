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
from nemo_automodel.components.models.common.utils import HAVE_TE, TENvfp4Config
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
from nemo_automodel.shared.import_utils import is_te_min_version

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


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_block_function_matches_the_loop_bit_for_bit(dtype):
    """``_dequant_blocks`` in eager PyTorch writes the bits of the loop in ``dequantize_nvfp4``."""
    packed, scales, global_scale = _packed_like_a_checkpoint(rows=24, k=K, device=torch.device("cpu"))
    expected = dequantize_nvfp4(packed, scales, global_scale, dtype)

    table = nvfp4_module._FP4_BYTE_TABLE.to(torch.float32)
    scale = scales.to(torch.float32) * global_scale.unsqueeze(-1)
    out = torch.empty(24, K, dtype=dtype)
    nvfp4_module._dequant_blocks(
        table, packed.reshape(-1, NVFP4_BLOCK_SIZE // 2), scale.reshape(-1), out.view(-1, NVFP4_BLOCK_SIZE)
    )

    assert torch.equal(out, expected)


@pytest.mark.parametrize(
    ("counts", "used"),
    [
        ((192,), {192}),
        ((64, 8), {64}),
        ((100, 37), {100}),
        ((150, 50, 1), {150, 50}),
        ((180, 16), {180, 16}),
        ((37,), {37}),
    ],
)
def test_pieces_match_the_loop_bit_for_bit(monkeypatch, counts, used):
    """Pieces that do not follow the rows, the last overlapping the one before, give the bits of the loop."""
    packed, scales, global_scale = _packed_like_a_checkpoint(rows=24, k=K, device=torch.device("cpu"))
    expected = dequantize_nvfp4(packed, scales, global_scale, torch.bfloat16)
    sizes = []

    def eager_blocks(table: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor, out: torch.Tensor) -> None:
        assert codes.shape[0] == scale.shape[0] == out.shape[0]
        sizes.append(out.shape[0])
        nvfp4_module._dequant_blocks(table, codes, scale, out)

    monkeypatch.setattr(nvfp4_module, "_dequant_blocks_dispatch", eager_blocks)
    monkeypatch.setattr(nvfp4_module, "_COMPILED_PIECE_BLOCKS", counts)
    out = torch.empty(24, K, dtype=torch.bfloat16)
    nvfp4_module._dequantize_compiled(
        packed.reshape(-1, NVFP4_BLOCK_SIZE // 2), scales.reshape(-1), global_scale, out.view(-1, NVFP4_BLOCK_SIZE)
    )

    assert torch.equal(out, expected)
    assert set(sizes) == used


def _compile_fresh(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Run ``compile_nvfp4_dequantization`` from the uncompiled state; ``monkeypatch`` undoes it after the test.

    Returns:
        The list that receives the block count of every call of the compiled function.
    """
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_COMPILED", False)
    monkeypatch.setattr(nvfp4_module, "_dequant_blocks_dispatch", nvfp4_module._dequant_blocks)
    compile_nvfp4_dequantization()
    compiled = nvfp4_module._dequant_blocks_dispatch
    calls: list[int] = []

    def counted(table: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor, out: torch.Tensor) -> None:
        calls.append(out.shape[0])
        compiled(table, codes, scale, out)

    monkeypatch.setattr(nvfp4_module, "_dequant_blocks_dispatch", counted)
    return calls


def _refuse(*args: object, **kwargs: object) -> None:
    raise AssertionError("the compiled function must not be called")


def test_compile_nvfp4_dequantization_wraps_once(monkeypatch):
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_COMPILED", False)
    monkeypatch.setattr(nvfp4_module, "_dequant_blocks_dispatch", nvfp4_module._dequant_blocks)
    compile_nvfp4_dequantization()
    assert nvfp4_module._DEQUANT_COMPILED is True
    compiled = nvfp4_module._dequant_blocks_dispatch
    assert compiled is not nvfp4_module._dequant_blocks
    compile_nvfp4_dequantization()
    assert nvfp4_module._dequant_blocks_dispatch is compiled


def test_cpu_tensors_take_the_loop(monkeypatch):
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_COMPILED", True)
    monkeypatch.setattr(nvfp4_module, "_dequant_blocks_dispatch", _refuse)
    monkeypatch.setattr(nvfp4_module, "_COMPILED_PIECE_BLOCKS", (1,))
    packed, scales, global_scale = _packed_like_a_checkpoint(rows=4, k=K, device=torch.device("cpu"))
    dequantize_nvfp4(packed, scales, global_scale, torch.bfloat16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the compiled path is for CUDA tensors")
def test_the_loop_is_taken_when_not_compiled_for_small_tensors_and_for_scale_gradients_on_cuda(monkeypatch):
    monkeypatch.setattr(nvfp4_module, "_dequant_blocks_dispatch", _refuse)
    packed, scales, global_scale = _packed_like_a_checkpoint(rows=4, k=K, device=torch.device("cuda"))

    # Before ``compile_nvfp4_dequantization``, whatever the size.
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_COMPILED", False)
    monkeypatch.setattr(nvfp4_module, "_COMPILED_PIECE_BLOCKS", (1,))
    dequantize_nvfp4(packed, scales, global_scale, torch.bfloat16)
    # After it: 4 rows of K values are 32 blocks, fewer than the smallest piece.
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_COMPILED", True)
    monkeypatch.setattr(nvfp4_module, "_COMPILED_PIECE_BLOCKS", (64, 33))
    dequantize_nvfp4(packed, scales, global_scale, torch.bfloat16)
    monkeypatch.setattr(nvfp4_module, "_COMPILED_PIECE_BLOCKS", (1,))
    out = dequantize_nvfp4(packed, scales, global_scale.requires_grad_(True), torch.float32)
    assert out.requires_grad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the compiled path is for CUDA tensors")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_compiled_dequantization_matches_the_loop_bit_for_bit_on_cuda(monkeypatch, dtype):
    device = torch.device("cuda")
    packed, scales, global_scale = _packed_like_a_checkpoint(rows=24, k=K, device=device)
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_COMPILED", False)
    expected = dequantize_nvfp4(packed, scales, global_scale, dtype)

    calls = _compile_fresh(monkeypatch)
    # 192 blocks in pieces of 37: five that do not follow the rows and a sixth that overlaps the fifth.
    monkeypatch.setattr(nvfp4_module, "_COMPILED_PIECE_BLOCKS", (37,))
    out = dequantize_nvfp4(packed, scales, global_scale, dtype)

    assert calls == [37] * 6
    assert out.dtype == dtype
    assert torch.equal(out, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the compiled path is for CUDA tensors")
def test_compiled_dequantization_serves_many_shapes_without_recompiling_on_cuda(monkeypatch):
    """More weight shapes than ``torch.compile`` recompiles a function for, then eager from there on."""
    device = torch.device("cuda")
    shapes = [(rows, k) for k in (K, 2 * K, 4 * K) for rows in (3, 5, 6, 9)]
    inputs = [_packed_like_a_checkpoint(rows=rows, k=k, device=device) for rows, k in shapes]
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_COMPILED", False)
    expected = [dequantize_nvfp4(*tensors, torch.bfloat16) for tensors in inputs]

    calls = _compile_fresh(monkeypatch)
    monkeypatch.setattr(nvfp4_module, "_COMPILED_PIECE_BLOCKS", (21,))
    dequantize_nvfp4(*_packed_like_a_checkpoint(rows=7, k=3 * K, device=device), torch.bfloat16)
    with torch.compiler.set_stance("fail_on_recompile"):
        outs = [dequantize_nvfp4(*tensors, torch.bfloat16) for tensors in inputs]

    assert set(calls) == {21}
    for out, want in zip(outs, expected, strict=True):
        assert torch.equal(out, want)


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
    monkeypatch.setattr(nvfp4_module, "_COMPILED_PIECE_BLOCKS", (100,))
    out, grad = run()

    # 384 blocks, forward and backward: three pieces of 100 and a fourth that overlaps the third, twice.
    assert calls == [100] * 8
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


# ``te_nvfp4`` through real Transformer Engine modules (Blackwell GPUs only).


def _nvfp4_capable() -> bool:
    return HAVE_TE and torch.cuda.is_available() and torch.cuda.get_device_capability() >= (10, 0)


requires_te_nvfp4 = pytest.mark.skipif(
    not (_nvfp4_capable() and is_te_min_version("2.19.0")),
    reason="requires Transformer Engine 2.19+ and an NVFP4 GPU",
)


@requires_te_nvfp4
def test_large_default_gemms_have_no_wrong_rows():
    """Default NVFP4 GEMMs at 4096 rows x 4608 x 4608, forward and backward: every row within rounding error.

    This is the size at which a row-scaled forward GEMM returns wrong rows with some cuBLASLt versions. The
    default recipe multiplies into a BF16 output and must be correct with every version.
    """
    import transformer_engine.pytorch as te

    torch.manual_seed(0)
    linear = te.Linear(4608, 4608, bias=False, params_dtype=torch.bfloat16).to("cuda")
    x = torch.randn(4096, 4608, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    output_grad = torch.randn(4096, 4608, device="cuda", dtype=torch.bfloat16)
    with TENvfp4Config().maybe_te_autocast():
        output = linear(x)
        output.backward(output_grad)
    weight, inputs, gradient = linear.weight.detach().float(), x.detach().float(), output_grad.float()
    results = {
        "output": (output.detach().float(), inputs @ weight.T),
        "input gradient": (x.grad.float(), gradient @ weight),
        "weight gradient": (linear.weight.grad.float(), gradient.T @ inputs),
    }
    for name, (value, exact) in results.items():
        row_error = (value - exact).norm(dim=1) / exact.norm(dim=1)
        # NVFP4 rounding gives every row an error of 0.15 to 0.19; a row from a defective GEMM is off by about 1.
        assert 0.05 < float(row_error.median()) and float(row_error.max()) < 0.3, (name, row_error.max())
