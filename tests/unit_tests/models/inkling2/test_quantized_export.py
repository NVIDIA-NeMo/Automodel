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

"""Released-layout encoders against scalar references, and the export of trained checkpoints."""

import json
import math
import struct
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from nemo_automodel.components.checkpoint.config import CheckpointingConfig
from nemo_automodel.components.models.inkling2 import quantization, quantized_export
from nemo_automodel.components.models.inkling2.config import Inkling2Config
from nemo_automodel.components.models.inkling2.model import Inkling2ForCausalLM
from nemo_automodel.components.models.inkling2.quantization import quantize_mxfp8_experts, quantize_nvfp4_experts
from nemo_automodel.components.models.inkling2.quantized_export import export_quantized, main

from .test_checkpoint import (
    checkpoint_config,
    decode_oracle,
    mixed_fixture,
    write_checkpoint,
    write_released_checkpoint_metadata,
)

pytestmark = pytest.mark.cpu_only

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
W13 = "model.llm.layers.0.mlp.experts.w13_weight"
W2_MXFP8 = "model.llm.layers.1.mlp.experts.w2_weight"


def f32(value: float) -> float:
    """Round a Python float to the nearest FP32 value."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def e4m3_grid(value: float) -> float:
    """Nearest value of a nonnegative number on the E4M3 grid (3 mantissa bits), ties to even, unbounded above."""
    if value == 0:
        return 0.0
    # Three mantissa bits per binade; below 2**-6 the subnormal step is 2**-9.
    step = 2.0 ** (max(math.frexp(value)[1] - 1, -6) - 3)
    return round(value / step) * step


def nearest_e4m3(value: float) -> float:
    """Nearest float8_e4m3fn magnitude of a nonnegative value, saturating at 448."""
    return min(e4m3_grid(value), 448.0)


def nearest_e2m1(value: float) -> int:
    """E2M1 code of the nearest magnitude, ties to the even code, saturating at 6; bit 3 is the sign bit."""
    magnitude = min(abs(value), 6.0)
    index = min(range(8), key=lambda i: (abs(E2M1[i] - magnitude), i % 2))
    return index | 8 if math.copysign(1.0, value) < 0 else index


def reference_nvfp4(
    weight: torch.Tensor, denominator: float, given_amax: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scalar NVFP4 encoding with FP32 rounding after every operation.

    Args:
        weight: Tensor of shape [experts, output, input], input a multiple of 16.
        denominator: The tensor's outer-scale denominator.
        given_amax: Optional FP32 amax [experts] to encode with instead of each expert's largest magnitude.

    Returns:
        uint8 codes [experts, output, input/2] (even column in the low nibble), float8_e4m3fn block scales
        [experts, output, input/16] and FP32 amax [experts].
    """
    experts, rows, width = weight.shape
    values = weight.float().tolist()
    codes = torch.zeros(experts, rows, width // 2, dtype=torch.uint8)
    scales = torch.zeros(experts, rows, width // 16)
    amax = torch.zeros(experts)
    for e in range(experts):
        expert_amax = max(abs(v) for row in values[e] for v in row) if given_amax is None else float(given_amax[e])
        amax[e] = expert_amax
        encode = f32(denominator / expert_amax) if expert_amax else 0.0
        outer = f32(expert_amax / denominator)
        for o in range(rows):
            for b in range(width // 16):
                block = values[e][o][16 * b : 16 * b + 16]
                scale = nearest_e4m3(f32(f32(max(abs(v) for v in block) / 6) * encode))
                scales[e, o, b] = scale
                decode = f32(scale * outer)
                for j, v in enumerate(block):
                    code = nearest_e2m1(f32(v / decode) if decode else math.copysign(0.0, v))
                    col = 16 * b + j
                    codes[e, o, col // 2] |= code << (4 * (col % 2))
    return codes, scales.to(torch.float8_e4m3fn), amax


def reference_mxfp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Scalar MXFP8 encoding: per row and 32 columns, the smallest 2**s at which max|w| rounds to at most 448.

    Args:
        weight: Tensor of shape [experts, output, input], input a multiple of 32.

    Returns:
        float8_e4m3fn values [experts, output, input] and uint8 scale bytes [experts, output, input/32].
    """
    experts, rows, width = weight.shape
    values = weight.float().tolist()
    out = torch.zeros(experts, rows, width)
    scales = torch.zeros(experts, rows, width // 32, dtype=torch.uint8)
    for e in range(experts):
        for o in range(rows):
            for b in range(width // 32):
                block = values[e][o][32 * b : 32 * b + 32]
                shared = -127
                while e4m3_grid(max(abs(v) for v in block) / 2.0**shared) > 448:
                    shared += 1
                scales[e, o, b] = shared + 127
                for j, v in enumerate(block):
                    out[e, o, 32 * b + j] = math.copysign(nearest_e4m3(abs(v) / 2.0**shared), v)
    return out.to(torch.float8_e4m3fn), scales


def special_weight(experts: int, rows: int, width: int) -> torch.Tensor:
    """Random [experts, rows, width] weights plus exact E2M1/E4M3 midpoints, zero blocks and a zero expert."""
    torch.manual_seed(7)
    weight = torch.randn(experts, rows, width) * torch.logspace(-3, 1, experts)[:, None, None]
    weight[1] = 0
    weight[2, 0, :32] = 0
    weight[3] = weight[3].clamp(-6, 6)
    # amax 10.5 = 2688 / 256: a block with maximum 6 gets block scale 256 and decode scale exactly 1.
    weight[3, 2, 0] = 10.5
    weight[3, 0, :16] = torch.tensor(
        [6, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5, 6]
    )
    weight[3, 0, 16:32] = torch.tensor([-0.1, -0.0, 0.1, -1e-30, 6] + [0] * 11)
    # With block maximum 7 the MXFP8 scale is 2**-6: the values below scale to E4M3 ties and subnormals.
    weight[3, 1, :32] = torch.tensor([448.0, 17, 19, 2.0**-9 * 1.5, -(2.0**-10), 232, 240, 1e-12] * 4) / 64
    # Block maxima 455 and 470 at that scale: the first still rounds to 448, the second takes the next scale.
    weight[3, 4, :32] = torch.tensor([455.0, -300, 17, 1] * 8) / 64
    weight[3, 5, :32] = torch.tensor([470.0, -300, 17, 1] * 8) / 64
    return weight


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_nvfp4_encoder_matches_the_scalar_reference(dtype: torch.dtype) -> None:
    weight = special_weight(4, 8, 64).to(dtype)
    for denominator in (2688.0, 1536.0):
        codes, scales, amax = quantize_nvfp4_experts(weight, torch.tensor([denominator]))
        ref_codes, ref_scales, ref_amax = reference_nvfp4(weight, denominator)
        assert codes.dtype == torch.uint8 and scales.dtype == torch.float8_e4m3fn and amax.dtype == torch.float32
        assert torch.equal(codes, ref_codes)
        assert torch.equal(scales.view(torch.uint8), ref_scales.view(torch.uint8))
        assert torch.equal(amax, ref_amax)
    # A given amax replaces the largest magnitude; below it, magnitudes saturate at block scale 448 and code 6.
    given = torch.tensor([0.004, 0.5, 3.0, 2.0])
    clipped = quantize_nvfp4_experts(weight, torch.tensor([2688.0]), given)
    ref_codes, ref_scales, _ = reference_nvfp4(weight, 2688.0, given)
    assert torch.equal(clipped.codes, ref_codes)
    assert torch.equal(clipped.scales.view(torch.uint8), ref_scales.view(torch.uint8))
    assert torch.equal(clipped.amax, given) and clipped.amax.data_ptr() != given.data_ptr()
    nibbles = torch.cat((clipped.codes[3] & 7, clipped.codes[3] >> 4 & 7))
    assert (clipped.scales[3].float() == 448).any() and (nibbles == 7).any()
    # Expert 3 block 0 holds every E2M1 midpoint at decode scale 1: ties go to the even code.
    codes, _, _ = quantize_nvfp4_experts(weight.float(), torch.tensor([2688.0]))
    nibbles = torch.stack((codes[3, 0, :8] & 15, codes[3, 0, :8] >> 4), -1).flatten().tolist()
    assert nibbles == [7, 0, 2, 2, 4, 4, 6, 6, 8, 10, 10, 12, 12, 14, 14, 7]
    # Negative values and -0.0 that round to zero keep the sign bit, as the release encodes them.
    assert (codes[3, 0, 8] & 15, codes[3, 0, 8] >> 4, codes[3, 0, 9] & 15, codes[3, 0, 9] >> 4) == (8, 8, 0, 8)
    assert amax[1] == 0 and not codes[1].any() and not scales[1].view(torch.uint8).any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mxfp8_encoder_matches_the_scalar_reference(dtype: torch.dtype) -> None:
    weight = special_weight(4, 8, 64).to(dtype)
    weight[0, 0, 0] = 1e30
    values, scales = quantize_mxfp8_experts(weight)
    ref_values, ref_scales = reference_mxfp8(weight)
    assert values.dtype == torch.float8_e4m3fn and scales.dtype == torch.uint8
    assert torch.equal(values.view(torch.uint8), ref_values.view(torch.uint8))
    assert torch.equal(scales, ref_scales)


def test_decoding_the_encoding_stays_within_half_a_step_and_fixes_grid_values() -> None:
    weight = special_weight(4, 8, 64)
    denominator = torch.tensor([2688.0])
    codes, scales, amax = quantize_nvfp4_experts(weight, denominator)
    decoded = decode_oracle(codes, scales, amax, denominator)
    # Half of the widest E2M1 step (4 to 6) at each block's decode scale; saturation stays inside it.
    block_decode = (scales.float() * (amax / denominator)[:, None, None]).repeat_interleave(16, dim=-1)
    assert torch.all((decoded - weight).abs() <= block_decode)
    again = quantize_nvfp4_experts(decoded, denominator)
    assert torch.equal(again.codes, codes) and torch.equal(again.scales.view(torch.uint8), scales.view(torch.uint8))
    # Under the amax the bytes were written with, the decoded values reproduce every byte, BF16-rounded too.
    for values in (decoded, decoded.bfloat16()):
        again = quantize_nvfp4_experts(values, denominator, amax)
        assert torch.equal(again.codes, codes) and torch.equal(again.amax, amax)
        assert torch.equal(again.scales.view(torch.uint8), scales.view(torch.uint8))
    values, exponents = quantize_mxfp8_experts(weight)
    decoded = decode_oracle(values, exponents)
    # Relative E4M3 rounding is at most 2**-4; below 2**-6 of the scale the absolute step is 2**-9.
    scale = torch.exp2(exponents.float() - 127).repeat_interleave(32, dim=-1)
    assert torch.all((decoded - weight).abs() <= torch.maximum(weight.abs() * 2.0**-4, scale * 2.0**-10))
    # Grid values decode to themselves; a block whose maximum rounded down to 224 may take the next lower scale.
    torch.testing.assert_close(decode_oracle(*quantize_mxfp8_experts(decoded)), decoded, rtol=0, atol=0)


@pytest.mark.parametrize(
    "case",
    ["nan", "inf", "width", "integer", "denominator", "denominator_shape", "amax_shape", "amax_dtype", "amax_value"],
)
def test_encoders_reject_inputs_the_layout_cannot_hold(case: str) -> None:
    weight = torch.randn(2, 4, 64)
    denominator = torch.tensor([2688.0])
    amax = None
    if case == "nan":
        weight[1, 2, 3] = float("nan")
    elif case == "inf":
        weight[0, 0, 0] = float("inf")
    elif case == "width":
        weight = torch.randn(2, 4, 40)
    elif case == "integer":
        weight = torch.ones(2, 4, 64, dtype=torch.int32)
    elif case == "denominator":
        denominator = torch.tensor([0.0])
    elif case == "denominator_shape":
        denominator = torch.tensor(2688.0)
    elif case == "amax_shape":
        amax = torch.ones(3)
    elif case == "amax_dtype":
        amax = torch.ones(2, dtype=torch.bfloat16)
    else:
        amax = torch.tensor([1.0, -1.0])
    with pytest.raises(ValueError):
        quantize_nvfp4_experts(weight, denominator, amax)
    if case in ("nan", "inf", "width", "integer"):
        with pytest.raises(ValueError):
            quantize_mxfp8_experts(weight)


def write_sharded(folder: Path, tensors: dict[str, torch.Tensor], shard_of: Callable[[str], str]) -> None:
    """Write ``tensors`` into the shard files that ``shard_of`` names, with their SafeTensors index."""
    weight_map = {key: shard_of(key) for key in tensors}
    for shard in sorted(set(weight_map.values())):
        group = {key: value.contiguous() for key, value in tensors.items() if weight_map[key] == shard}
        save_file(group, str(folder / shard), metadata={"format": "pt"})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))


def write_released(
    folder: Path, checkpoint: dict[str, torch.Tensor], shard_of: Callable[[str], str] | None = None
) -> Path:
    """Write a released two-layer checkpoint: NVFP4 layer 0, MXFP8 layer 1, sidecar and extra files."""
    folder.mkdir(parents=True)
    if shard_of is None:
        write_checkpoint(checkpoint, folder)
    else:
        write_sharded(folder, checkpoint, shard_of)
    write_released_checkpoint_metadata(folder, nvfp4_layers=[0], mxfp8_layers=[1])
    (folder / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 64}))
    # Inkling releases ship tiktoken/tokenizer.model; hidden entries like .cache/ are not part of the release.
    (folder / "tiktoken").mkdir()
    (folder / "tiktoken/tokenizer.model").write_bytes(b"tiktoken ranks")
    (folder / "tiktoken/.lock").write_bytes(b"")
    (folder / ".cache").mkdir()
    return folder


def released_tensors(folder: Path) -> dict[str, torch.Tensor]:
    with safe_open(str(folder / "model.safetensors"), framework="pt") as handle:
        return {key: handle.get_tensor(key) for key in handle.keys()}


def floating_export(model: Inkling2ForCausalLM, checkpoint: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """What a consolidated save of the unchanged model holds: released names, floating experts."""
    native = model.state_dict_adapter.from_hf(checkpoint)
    return {key: value.contiguous() for key, value in model.state_dict_adapter.to_hf(native).items()}


def write_trained(folder: Path, tensors: dict[str, torch.Tensor]) -> Path:
    folder.mkdir(parents=True)
    write_checkpoint(tensors, folder)
    return folder


def assert_same_bytes(actual: torch.Tensor, expected: torch.Tensor, key: str) -> None:
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, key
    assert torch.equal(actual.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8)), key


def raw(tensor: torch.Tensor) -> torch.Tensor:
    """Bytes of a tensor, flattened."""
    return tensor.reshape(-1).view(torch.uint8)


def decode_stored(stored: dict[str, torch.Tensor], key: str, denominator: torch.Tensor | None) -> torch.Tensor:
    """FP32 values [experts, output, input] of released-layout expert storage, decoded by the scalar oracle."""
    return decode_oracle(stored[key], stored[key + "_scale"], stored.get(key + "_amax"), denominator)


def expected_projection(
    checkpoint: dict[str, torch.Tensor], key: str, trained: torch.Tensor
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Scalar expectation for one expert projection of the export.

    An expert whose trained values equal its decoded released bytes keeps them. A changed expert takes the
    first candidate with the least squared error to its trained values: its released bytes; for NVFP4 the
    scalar encoding under its released amax, then under its own largest magnitude; for MXFP8 the scalar encoding.

    Returns:
        The projection's tensors with released names, the number of changed experts that keep their released
        bytes, and the number written with new bytes.
    """
    nvfp4 = checkpoint[key].dtype == torch.uint8
    names = [key, key + "_scale", *([key + "_amax"] if nvfp4 else [])]
    denominator = checkpoint.get(key + "_outer_scale_denominator")
    written = {name: checkpoint[name].clone() for name in names}
    rounded = requantized = 0
    for e in range(trained.shape[0]):
        target = trained[e : e + 1]
        release = {name: checkpoint[name][e : e + 1] for name in names}
        if torch.equal(raw(decode_stored(release, key, denominator).to(target.dtype)), raw(target)):
            continue
        candidates = [release]
        if nvfp4:
            for amax in (release[key + "_amax"], None):
                codes, scales, new_amax = reference_nvfp4(target, float(denominator[0]), amax)
                candidates.append({key: codes, key + "_scale": scales, key + "_amax": new_amax})
        else:
            values, exponents = reference_mxfp8(target)
            candidates.append({key: values, key + "_scale": exponents})
        errors = [
            float((decode_stored(c, key, denominator) - target.float()).square().sum(dtype=torch.float64))
            for c in candidates
        ]
        chosen = candidates[errors.index(min(errors))]
        new = any(not torch.equal(raw(chosen[name]), raw(release[name])) for name in names)
        rounded, requantized = rounded + (not new), requantized + new
        for name in names:
            # Float8 storage is assigned through uint8 views; amax is one FP32 value per expert.
            row = chosen[name] if name.endswith("_amax") else chosen[name].view(torch.uint8)
            (written[name] if name.endswith("_amax") else written[name].view(torch.uint8))[e : e + 1] = row
    return written, rounded, requantized


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_unchanged_training_save_exports_the_released_bytes(tmp_path: Path, dtype: torch.dtype) -> None:
    """Released checkpoint -> shared loader -> consolidated save -> export reproduces every released byte."""
    model, checkpoint, _ = mixed_fixture()
    released = write_released(tmp_path / "released", checkpoint)
    config = checkpoint_config()
    config.dtype = dtype
    model = Inkling2ForCausalLM(config)
    checkpointer = CheckpointingConfig(
        is_async=False,
        model_save_format="safetensors",
        save_consolidated="final",
        model_repo_id=str(released),
        original_model_root_dir=str(released),
        model_cache_dir=str(released),
    ).build(0, 0, 0)
    try:
        checkpointer.load_base_model(model, torch.device("cpu"), str(released), str(released))
        model.save_pretrained(str(tmp_path / "saved"), checkpointer=checkpointer, is_final_checkpoint=True)
    finally:
        checkpointer.close()
    floating = tmp_path / "saved/model/consolidated"
    saved = json.loads((floating / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(str(floating / saved[W13]), framework="pt") as handle:
        assert handle.get_tensor(W13).dtype == dtype
    # The floating save is not the released layout: its experts are floating, with no scales.
    assert set(saved) < set(checkpoint)
    out = tmp_path / "exported"
    summary = export_quantized(released=released, trained=floating, out=out)
    assert (summary.unchanged_experts, summary.rounded_to_release_experts, summary.requantized_experts) == (16, 0, 0)
    assert summary.converted_tensors == 0 and summary.released_only_tensors == 0
    exported = released_tensors(out)
    assert set(exported) == set(checkpoint)
    for key, value in checkpoint.items():
        assert_same_bytes(exported[key], value, key)
    names = ["config.json", "hf_quant_config.json", "model.safetensors.index.json", "tokenizer_config.json"]
    for name in [*names, "tiktoken/tokenizer.model"]:
        assert (out / name).read_bytes() == (released / name).read_bytes(), name
    assert sorted(p.name for p in out.iterdir()) == sorted([*names, "model.safetensors", "tiktoken"])
    assert [p.name for p in (out / "tiktoken").iterdir()] == ["tokenizer.model"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["exported", "released", "saved"]


def test_changed_experts_take_the_closest_encoding_and_the_others_keep_their_bytes(tmp_path: Path) -> None:
    model, checkpoint, _ = mixed_fixture()
    released = write_released(tmp_path / "released", checkpoint)
    trained = floating_export(model, checkpoint)
    torch.manual_seed(3)
    trained[W13][2] += 0.01 * torch.randn_like(trained[W13][2])
    trained[W2_MXFP8][3] *= 1.5
    # A changed tensor saved in another floating dtype than the release's is written in the released dtype.
    norm = "model.llm.norm.weight"
    assert checkpoint[norm].dtype == torch.float32
    trained[norm] = (trained[norm] + 1).bfloat16()
    out = tmp_path / "exported"
    summary = export_quantized(released=released, trained=write_trained(tmp_path / "trained", trained), out=out)
    assert (summary.unchanged_experts, summary.rounded_to_release_experts, summary.requantized_experts) == (14, 0, 2)
    assert (summary.kept_tensors, summary.converted_tensors) == (len(trained) - 5, 1)
    expected = {norm: trained[norm].float()}
    for key in (W13, W2_MXFP8):
        written, rounded, requantized = expected_projection(checkpoint, key, trained[key])
        assert (rounded, requantized) == (0, 1), key
        expected.update(written)
    exported = released_tensors(out)
    for key, value in checkpoint.items():
        assert_same_bytes(exported[key], expected.get(key, value), key)


def test_updates_below_half_a_step_keep_the_released_bytes_and_are_reported(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A release written by the encoders, trained in BF16: each changed expert takes its closest encoding."""
    model, checkpoint, _ = mixed_fixture()
    torch.manual_seed(11)
    denominator = checkpoint[W13 + "_outer_scale_denominator"]
    experts, rows, half = checkpoint[W13].shape
    source = torch.randn(experts, rows, 2 * half) * torch.tensor([0.02, 0.03, 0.05, 0.04])[:, None, None]
    codes, scales, amax = quantize_nvfp4_experts(source, denominator)
    values, exponents = quantize_mxfp8_experts(0.05 * torch.randn(checkpoint[W2_MXFP8].shape))
    checkpoint.update({W13: codes, W13 + "_scale": scales, W13 + "_amax": amax, W2_MXFP8: values})
    checkpoint[W2_MXFP8 + "_scale"] = exponents
    released = write_released(tmp_path / "released", checkpoint)
    trained = floating_export(model, checkpoint)
    w13, w2 = trained[W13].clone(), trained[W2_MXFP8].clone()
    step = (scales.float() * (amax / denominator)[:, None, None]).repeat_interleave(16, dim=-1)
    # Expert 0: every weight moves by at most 0.02 of its decode scale, less than a tenth of the smallest
    # half step (0.25 of the decode scale, between codes 0 and 0.5).
    w13[0] += 0.02 * step[0] * (2 * torch.rand_like(w13[0]) - 1)
    # Expert 1: updates that move codes, on weights below half its largest one, so its largest magnitude
    # changes only by BF16 rounding.
    small = w13[1].abs() < 0.5 * w13[1].abs().max()
    w13[1] = torch.where(small, w13[1] + 0.4 * step[1] * torch.randn_like(w13[1]), w13[1])
    # Expert 2: scaled past its released amax.
    w13[2] *= 1.5
    # MXFP8 expert 0: 1% updates below its block maxima, smaller than half an E4M3 step.
    block_max = w2[0].abs().reshape(*w2.shape[1:-1], -1, 32).amax(-1).repeat_interleave(32, dim=-1)
    w2[0] = torch.where(w2[0].abs() < block_max, w2[0] * (1 + 0.01 * torch.randn_like(w2[0]).clamp(-1, 1)), w2[0])
    trained[W13], trained[W2_MXFP8] = w13.bfloat16(), w2.bfloat16()
    caplog.set_level("WARNING", logger=quantized_export.__name__)
    out = tmp_path / "exported"
    summary = export_quantized(released=released, trained=write_trained(tmp_path / "trained", trained), out=out)
    assert (summary.unchanged_experts, summary.rounded_to_release_experts, summary.requantized_experts) == (12, 2, 2)
    assert "2 of 4 experts that training changed kept their released bytes" in caplog.text
    exported = released_tensors(out)
    for key, rounded_requantized in ((W13, (1, 2)), (W2_MXFP8, (1, 0))):
        written, *counts = expected_projection(checkpoint, key, trained[key])
        assert tuple(counts) == rounded_requantized, key
        for name, value in written.items():
            assert_same_bytes(exported[name], value, name)
    # Expert 0 and the MXFP8 expert keep every released byte, amax included.
    for name in (W13, W13 + "_scale", W13 + "_amax"):
        assert_same_bytes(exported[name][0], checkpoint[name][0], name)
    for name in (W2_MXFP8, W2_MXFP8 + "_scale"):
        assert_same_bytes(exported[name][0], checkpoint[name][0], name)
    # Expert 1 gets new codes under its released amax; expert 2 needs an amax of its own.
    assert not torch.equal(exported[W13][1], checkpoint[W13][1])
    assert exported[W13 + "_amax"][1] == amax[1] and trained[W13][1].float().abs().max() != amax[1]
    assert exported[W13 + "_amax"][2] == trained[W13][2].float().abs().max()
    # No expert is further from its trained values than its released bytes are.
    released_values = decode_stored(checkpoint, W13, denominator)
    exported_values = decode_stored(exported, W13, denominator)
    target = trained[W13].float()
    for e in range(3):
        assert (exported_values[e] - target[e]).square().sum() <= (released_values[e] - target[e]).square().sum()


def by_layer(key: str) -> str:
    """Released shards: layer 0 in the first file, everything else in the second."""
    return "model-00001-of-00002.safetensors" if ".layers.0." in key else "model-00002-of-00002.safetensors"


def test_sharded_export_in_small_chunks_matches_the_single_shard_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shards are written one by one from trained tensors spread over other shards, and chunked updates land."""
    model, checkpoint, _ = mixed_fixture()
    trained = floating_export(model, checkpoint)
    torch.manual_seed(3)
    trained[W13][2] += 0.01 * torch.randn_like(trained[W13][2])
    trained[W2_MXFP8][3] *= 1.5
    single = tmp_path / "single"
    single_summary = export_quantized(
        released=write_released(tmp_path / "released", checkpoint),
        trained=write_trained(tmp_path / "trained", trained),
        out=single,
    )
    # One expert per decode and encode chunk, so the changed experts 2 and 3 are written at a nonzero offset.
    monkeypatch.setattr(quantized_export, "_DECODE_ELEMENTS", 1)
    monkeypatch.setattr(quantization, "_CHUNK_ELEMENTS", 1)
    sharded_release = write_released(tmp_path / "released_sharded", checkpoint, by_layer)
    sharded_trained = tmp_path / "trained_sharded"
    sharded_trained.mkdir()
    write_sharded(sharded_trained, trained, lambda key: f"part-{len(key) % 3}.safetensors")
    out = tmp_path / "sharded"
    summary = export_quantized(released=sharded_release, trained=sharded_trained, out=out)
    assert summary == single_summary and single_summary.unchanged_experts == 14
    expected = released_tensors(single)
    for shard in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
        with safe_open(str(out / shard), framework="pt") as handle:
            assert handle.metadata() == {"format": "pt"}
            for key in handle.keys():
                assert by_layer(key) == shard, key
                assert_same_bytes(handle.get_tensor(key), expected.pop(key), key)
    assert not expected
    index = "model.safetensors.index.json"
    assert (out / index).read_bytes() == (sharded_release / index).read_bytes()
    # A block scale stored in another shard than its expert weight is rejected before anything is written.
    apart = write_released(
        tmp_path / "released_apart",
        checkpoint,
        lambda key: "b.safetensors" if key == W13 + "_scale" else "a.safetensors",
    )
    with pytest.raises(ValueError, match="stored apart"):
        export_quantized(released=apart, trained=sharded_trained, out=tmp_path / "apart")
    assert not (tmp_path / "apart").exists() and not (tmp_path / ".apart.partial").exists()


def test_fully_trained_export_reloads_through_the_released_loader(tmp_path: Path) -> None:
    model, checkpoint, _ = mixed_fixture()
    released = write_released(tmp_path / "released", checkpoint)
    trained = floating_export(model, checkpoint)
    torch.manual_seed(5)
    experts = [key for key in trained if ".mlp.experts." in key]
    for key in experts:
        trained[key] = (trained[key] + 0.05 * torch.randn_like(trained[key])).to(torch.bfloat16)
    out = tmp_path / "exported"
    assert (
        main(
            [
                "--released",
                str(released),
                "--trained",
                str(write_trained(tmp_path / "trained", trained)),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    exported = released_tensors(out)
    expected = {}
    for key in experts:
        layer = int(key.split(".")[3])
        native = f"layers.{layer}.mlp.experts." + ("gate_and_up_projs" if "w13" in key else "down_projs")
        written, _, _ = expected_projection(checkpoint, key, trained[key])
        for name, value in written.items():
            assert_same_bytes(exported[name], value, name)
        expected[native] = decode_stored(written, key, checkpoint.get(key + "_outer_scale_denominator"))
    # The export loads like the release: the sidecar selects the packed path and the decoded values match.
    config = Inkling2Config.from_dict(json.loads((out / "config.json").read_text()), name_or_path=str(out))
    reloaded = Inkling2ForCausalLM.from_config(config)
    assert reloaded.state_dict_adapter.nvfp4_layer_count == 1
    checkpointer = CheckpointingConfig(
        is_async=False,
        model_save_format="safetensors",
        model_repo_id=str(out),
        original_model_root_dir=str(out),
        model_cache_dir=str(out),
    ).build(0, 0, 0)
    try:
        checkpointer.load_base_model(reloaded, torch.device("cpu"), str(out), str(out))
    finally:
        checkpointer.close()
    state = reloaded.state_dict()
    for native, value in expected.items():
        torch.testing.assert_close(state[native], value.transpose(-1, -2), rtol=0, atol=0, msg=native)


def test_text_only_export_copies_the_vision_tower(tmp_path: Path) -> None:
    model, checkpoint, _ = mixed_fixture()
    checkpoint["model.visual.proj_in.weight"] = torch.randn(8, 4, dtype=torch.bfloat16)
    released = write_released(tmp_path / "released", checkpoint)
    trained = floating_export(model, checkpoint)
    assert not any(key.startswith("model.visual.") for key in trained)
    summary = export_quantized(
        released=released, trained=write_trained(tmp_path / "trained", trained), out=tmp_path / "out"
    )
    assert summary.released_only_tensors == 1
    exported = released_tensors(tmp_path / "out")
    assert_same_bytes(exported["model.visual.proj_in.weight"], checkpoint["model.visual.proj_in.weight"], "visual")


@pytest.mark.parametrize("case", ["missing", "unknown", "expert_shape", "tensor_shape", "out_exists", "partial_left"])
def test_mismatched_inputs_are_rejected_without_output(tmp_path: Path, case: str) -> None:
    model, checkpoint, _ = mixed_fixture()
    released = write_released(tmp_path / "released", checkpoint)
    trained = floating_export(model, checkpoint)
    out = tmp_path / "out"
    error: type[Exception] = ValueError
    if case == "missing":
        del trained["model.llm.layers.1.attn.wq_du.weight"]
        match = "model.llm.layers.1.attn.wq_du.weight"
    elif case == "unknown":
        trained["model.llm.layers.0.attn.extra.weight"] = torch.zeros(2)
        match = "model.llm.layers.0.attn.extra.weight"
    elif case == "expert_shape":
        trained[W13] = trained[W13].transpose(-1, -2).contiguous()
        match = W13
    elif case == "tensor_shape":
        trained["model.llm.norm.weight"] = torch.zeros(3)
        match = "model.llm.norm.weight"
    elif case == "out_exists":
        out.mkdir()
        error, match = FileExistsError, "already exists"
    else:
        # A killed export leaves its hidden work directory; the next run names it instead of failing in mkdir.
        (tmp_path / ".out.partial").mkdir()
        error, match = FileExistsError, "interrupted export"
    with pytest.raises(error, match=match):
        export_quantized(released=released, trained=write_trained(tmp_path / "trained", trained), out=out)
    assert out.exists() == (case == "out_exists")
    assert (tmp_path / ".out.partial").exists() == (case == "partial_left")
