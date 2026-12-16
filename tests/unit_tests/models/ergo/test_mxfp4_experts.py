# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ergo with the routed experts of the MXFP4 release kept packed.

A tiny checkpoint is written in the layout of the published MXFP4 weights (``Amazon-FMR/Ergo``): the routed
expert projections as U8 codes [experts, output, input // 2] and U8 block scales [experts, output, input // 32]
under ``up_proj`` / ``up_proj_scale`` / ``down_proj`` / ``down_proj_scale``, every other tensor as in the
floating-point release. The model loads it through the production base load and is compared with a
floating-point model whose experts hold the values this file's decoder gives for the same bytes (E2M1 code
table, biased power-of-two block exponents), not the production dequantizer.
"""

import json
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor.parallel import parallelize_module

from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules
from nemo_automodel.components._peft.lora_experts_mxfp4 import GroupedExpertsLoRAMXFP4
from nemo_automodel.components.checkpoint.checkpointing import Checkpointer
from nemo_automodel.components.checkpoint.config import CheckpointingConfig
from nemo_automodel.components.models.ergo.config import ErgoConfig
from nemo_automodel.components.models.ergo.layers import ErgoExpertOutputNorm
from nemo_automodel.components.models.ergo.model import ErgoForCausalLM
from nemo_automodel.components.moe.parallelizer import ExpertParallel
from nemo_automodel.components.moe.quantized_experts import (
    GroupedExpertsMXFP4,
    apply_mxfp4_to_moe_experts,
    packed_expert_parameters,
)
from nemo_automodel.components.quantization.mxfp4 import quantize_mxfp4
from tests.unit_tests.models.ergo.test_model import backend, prepare_spawned_worker, raw_state

# config.json of Amazon-FMR/Ergo, the MXFP4 release, at revision 368c86648a928e769539f3f720a42aa85450d1eb.
PUBLISHED_MXFP4_CONFIG = {
    "architectures": ["ErgoForCausalLM"],
    "bos_token_id": 2,
    "eos_token_id": 1,
    "first_dense_intermediate_size": 32768,
    "global_attention_every_n_layers": 4,
    "global_attention_scale": None,
    "head_dim": 128,
    "hidden_size": 8192,
    "intermediate_size": 4096,
    "local_attention_window": 512,
    "max_position_embeddings": 1048576,
    "model_flavor": "55b",
    "model_type": "ergo",
    "moe_expert_output_rms_norm": True,
    "moe_intermediate_size": 4096,
    "moe_latent_size": 0,
    "moe_load_balance_strategy": "deepseek",
    "moe_routed_scaling_factor": 2.8284271247461903,
    "moe_routing_method": "sigmoid_topk",
    "num_attention_heads": 64,
    "num_dense_blocks": 1,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 64,
    "num_key_value_heads": 8,
    "pad_token_id": 0,
    "quantization_config": {"quant_method": "mxfp4"},
    "rms_norm_eps": 1e-12,
    "rope_theta": 1000000.0,
    "shared_intermediate_size": 8192,
    "source_tp_size": 1,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "vocab_size": 262144,
}

MOE_LAYERS = (1, 2, 3)  # layer 0 of the tiny model is dense
EXPERTS = 4
HIDDEN = 64
EXPERT_HIDDEN = 96
BLOCK = 32
# Packed routed-expert tensors of one layer: published name, native parameter name, and native dtype. Stated
# here independently of the adapter.
PACKED_TENSORS = (
    ("up_proj", "gate_and_up_projs_packed", torch.int8),
    ("up_proj_scale", "gate_and_up_projs_scales", torch.float8_e8m0fnu),
    ("down_proj", "down_projs_packed", torch.int8),
    ("down_proj_scale", "down_projs_scales", torch.float8_e8m0fnu),
)
LORA_TARGETS = ["*.wqkv", "*.wo", "*.up", "*.down"]
IDS = torch.tensor([[3, 7, 1, 9, 4, 8, 6, 2, 11, 5]])

# FP32 logits of the packed model against the floating-point model holding the decoded expert weights. Both
# multiply the same operands in the same order; the packed GEMM reads its weights as a transposed view. Measured
# on CPU (aarch64), they were bit-identical for every route, with frozen and with LoRA experts, in FP32 and in
# BF16 compute (logits up to 1.73 in magnitude). The allowance covers a BLAS that orders the sums of a
# transposed operand differently: a few FP32 units in the last place in FP32 compute, and a few BF16 units in
# the last place of a branch output (2 ** -7 relative) in BF16 compute.
LOGITS_TOL = {"float32": 1e-5, "bfloat16": 2e-2}
# A decoder that swaps the two nibbles of a byte, or does not transpose, moves at least 89% of the logits by
# more than this, the largest by more than 1.6.
NEGATIVE_CONTROL_TOL = 5e-2
# LoRA loss and adapter gradients against LoRA on the decoded floating-point experts, in FP32. In one process
# both were bit-identical (gradients up to 0.26 in magnitude). On two expert-parallel ranks the loss was
# identical and the gradients differed by at most 1.5e-8: the ranks' routed outputs are added in another order.
LOSS_RTOL, LOSS_ATOL = 1e-5, 1e-6
GRAD_RTOL, GRAD_ATOL = 2e-4, 2e-6

_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def eager_activation() -> Iterator[None]:
    """Run the compiled ReLU squared eagerly; kernel compilation is outside these storage and layout tests."""
    with torch.compiler.set_stance("force_eager"):
        yield


def tiny_mxfp4_config(*, quantized: bool = True, dtype: str = "float32") -> ErgoConfig:
    """A four-layer Ergo whose expert widths are whole MXFP4 blocks and differ, so no transpose can pass."""
    return ErgoConfig(
        hidden_size=HIDDEN,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=64,
        num_experts=EXPERTS,
        num_experts_per_tok=2,
        first_dense_intermediate_size=64,
        moe_intermediate_size=EXPERT_HIDDEN,
        shared_intermediate_size=32,
        max_position_embeddings=1024,
        local_attention_window=3,
        torch_dtype=dtype,
        quantization_config={"quant_method": "mxfp4"} if quantized else None,
    )


def decode_published_mxfp4(
    codes: torch.Tensor, scales: torch.Tensor, *, swap_nibbles: bool = False, transpose: bool = True
) -> torch.Tensor:
    """Decode a published packed expert projection without the production dequantizer.

    Args:
        codes: U8 tensor of shape [experts, output, input // 2]; the low nibble of a byte holds the even input
            column and the high nibble the following odd column. Bit 3 of a nibble is the sign and bits 0-2
            index the E2M1 magnitudes.
        scales: U8 tensor of shape [experts, output, input // 32]: byte ``b`` is the scale ``2 ** (b - 127)``
            of 32 consecutive input columns.
        swap_nibbles: Negative control: read the high nibble as the even column.
        transpose: Return the layout of the floating-point release; ``False`` is a negative control.

    Returns:
        FP32 tensor of shape [experts, input, output], the layout of the floating-point release, or
        [experts, output, input] without ``transpose``. Every value is exact in FP32 and in BF16.
    """
    low, high = codes.long() & 0xF, codes.long() >> 4
    nibbles = torch.stack((high, low) if swap_nibbles else (low, high), dim=-1).flatten(-2)
    magnitude = torch.tensor(_E2M1_MAGNITUDES)[nibbles & 0x7]
    values = torch.where((nibbles & 0x8) != 0, -magnitude, magnitude)
    exponents = scales.long() - 127
    values = values * torch.ldexp(torch.ones_like(exponents, dtype=torch.float32), exponents).repeat_interleave(
        BLOCK, dim=-1
    )
    return values.transpose(1, 2).contiguous() if transpose else values


def published_states(config: ErgoConfig) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Random weights in the layout of the MXFP4 release, and the floating-point weights they stand for.

    Returns:
        The published MXFP4 state, whose expert projections are U8 codes [experts, output, input // 2] and U8
        scales [experts, output, input // 32], and the published floating-point state with those projections
        decoded to [experts, input, output]. Every other tensor is the same in both.
    """
    packed = raw_state(config)
    decoded = dict(packed)
    for layer in MOE_LAYERS:
        for name in ("up_proj", "down_proj"):
            key = f"layers.{layer}.feed_forward.{name}"
            # The floating-point release holds [experts, input, output]; the blocks run along the input.
            codes, scales = quantize_mxfp4(packed[key].transpose(1, 2).contiguous())
            packed[key] = codes.view(torch.uint8)
            packed[key + "_scale"] = scales.view(torch.uint8)
            decoded[key] = decode_published_mxfp4(packed[key], packed[key + "_scale"])
    return packed, decoded


def write_checkpoint(directory: Path, state: dict[str, torch.Tensor]) -> Path:
    """Write a one-file safetensors checkpoint and return its directory.

    Args:
        directory: Folder to create.
        state: Published names mapped to tensors of arbitrary shape, written with their dtypes.
    """
    directory.mkdir(parents=True)
    save_file(state, str(directory / "model.safetensors"))
    return directory


def peft_config(*, expert_lora: bool, expert_weight_format: str = "mxfp4") -> PeftConfig:
    """LoRA on the attention and dense projections, and on the routed experts when ``expert_lora``."""
    targets = [*LORA_TARGETS, "*.experts"] if expert_lora else LORA_TARGETS
    return PeftConfig(dim=2, alpha=4, target_modules=targets, expert_weight_format=expert_weight_format)


def packed_model(config: ErgoConfig, *, expert_lora: bool) -> ErgoForCausalLM:
    """Ergo on meta with packed routed experts, built in the order of ``apply_model_infrastructure``.

    Experts that LoRA targets become ``GroupedExpertsLoRAMXFP4``; the others are converted to the frozen
    ``GroupedExpertsMXFP4``.
    """
    with torch.device("meta"):
        model = ErgoForCausalLM(config, backend=backend())
        apply_lora_to_linear_modules(model, peft_config(expert_lora=expert_lora))
        apply_mxfp4_to_moe_experts(model)
    return model


def float_model(config: ErgoConfig, decoded: dict[str, torch.Tensor]) -> ErgoForCausalLM:
    """Build a floating-point Ergo holding a published floating-point state.

    Args:
        config: Configuration without a quantization block.
        decoded: Published names mapped to floating-point tensors in the layout of the BF16 release; the
            expert projections are [experts, input, output].
    """
    model = ErgoForCausalLM(config, backend=backend())
    model.initialize_weights(torch.device("cpu"))
    model.load_state_dict(model.state_dict_adapter.from_hf(dict(decoded)), strict=True)
    return model


def base_checkpointer(
    tmp_path: Path, checkpoint: Path, *, moe_mesh: DeviceMesh | None = None, dequantize: bool | None = None
) -> Checkpointer:
    """The checkpointer ``apply_model_infrastructure`` builds for the base load of a PEFT model."""
    return Checkpointer(
        CheckpointingConfig(
            enabled=True,
            checkpoint_dir=str(tmp_path / "out"),
            model_save_format="safetensors",
            model_cache_dir=str(tmp_path),
            model_repo_id=str(checkpoint),
            save_consolidated=False,
            is_peft=True,
            dequantize_base_checkpoint=dequantize,
        ),
        dp_rank=0,
        tp_rank=0,
        pp_rank=0,
        moe_mesh=moe_mesh,
    )


def assert_same_bytes(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    """Assert two tensors hold the same bytes.

    Args:
        actual: Tensor of arbitrary shape.
        expected: Tensor with the shape and element size of ``actual``; its dtype may differ, as U8 file bytes
            and the int8 or float8_e8m0fnu parameter they fill.
        name: Tensor name for the failure message.
    """
    assert actual.shape == expected.shape, (name, actual.shape, expected.shape)
    assert actual.dtype.itemsize == expected.dtype.itemsize, (name, actual.dtype, expected.dtype)
    assert torch.equal(
        actual.reshape(-1).contiguous().view(torch.uint8), expected.reshape(-1).contiguous().view(torch.uint8)
    ), name


def assert_packed_experts_hold(
    model: ErgoForCausalLM, packed: dict[str, torch.Tensor], rows: slice = slice(None)
) -> None:
    """Assert the packed expert parameters hold the published bytes, undecoded.

    Args:
        model: Model with packed routed experts, optionally sharded along the expert axis.
        packed: Published names mapped to tensors; the expert codes are U8 [experts, output, input // 2] and
            the scales U8 [experts, output, input // 32].
        rows: Experts this rank holds, as a slice of the expert axis.
    """
    for layer in MOE_LAYERS:
        experts = model.model.layers[str(layer)].feed_forward.experts
        for published, native, dtype in PACKED_TENSORS:
            parameter = experts.get_parameter(native)
            local = parameter.to_local() if isinstance(parameter, torch.distributed.tensor.DTensor) else parameter
            assert local.dtype == dtype and not parameter.requires_grad, (layer, native)
            assert_same_bytes(local, packed[f"layers.{layer}.feed_forward.{published}"][rows], f"{layer}.{native}")
        assert "gate_and_up_projs" not in dict(experts.named_parameters())
        assert "down_projs" not in dict(experts.named_parameters())


def test_published_mxfp4_config_resolves_and_other_quantization_is_rejected(tmp_path: Path) -> None:
    from nemo_automodel._transformers.model_init import get_hf_config

    (tmp_path / "config.json").write_text(json.dumps(PUBLISHED_MXFP4_CONFIG))
    config = get_hf_config(str(tmp_path), "sdpa", local_files_only=True)
    assert isinstance(config, ErgoConfig)
    assert config.quantization_config == {"quant_method": "mxfp4"}
    assert (config.num_hidden_layers, config.num_experts, config.moe_intermediate_size) == (64, 256, 4096)
    # A saved configuration keeps the block, and a floating-point configuration declares none.
    assert json.loads(config.to_json_string())["quantization_config"] == {"quant_method": "mxfp4"}
    assert ErgoConfig().quantization_config is None
    assert json.loads(ErgoConfig().to_json_string()).get("quantization_config") is None
    for other in ({"quant_method": "fp8"}, {"quant_method": "mxfp4", "block_size": 16}):
        with pytest.raises(ValueError, match="quantization_config"):
            ErgoConfig(**{**PUBLISHED_MXFP4_CONFIG, "quantization_config": other})


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("expert_lora", [False, True], ids=["frozen-experts", "lora-experts"])
@pytest.mark.parametrize("route", ["dcp", "dcp_quantized_config", "full_cpu"])
def test_base_load_fills_packed_experts_and_logits_match_the_decoded_float_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, expert_lora: bool, dtype: str
) -> None:
    """The standard base load fills the packed experts with the published bytes, and the model computes with them.

    ``dcp``: the low-memory DCP read into the byte views of the packed parameters.
    ``dcp_quantized_config``: the same read as several ranks take it, where the declared quantization method
    selects the dequantizing route. ``full_cpu``: the one-rank full-state conversion of that route.
    """
    config = tiny_mxfp4_config(dtype=dtype)
    packed, decoded = published_states(config)
    checkpoint = write_checkpoint(tmp_path / "mxfp4", packed)
    model = packed_model(config, expert_lora=expert_lora)
    assert model.state_dict_adapter.expert_storage_format == "mxfp4"
    for layer in MOE_LAYERS:
        experts = model.model.layers[str(layer)].feed_forward.experts
        assert isinstance(experts, GroupedExpertsLoRAMXFP4 if expert_lora else GroupedExpertsMXFP4)
        assert experts.gate_and_up_projs_packed.is_meta
    # The infrastructure lists the published names of the model while it is still on meta.
    assert set(packed) <= set(model.state_dict_adapter.to_hf(model.state_dict(), quantization=False))
    Checkpointer.initialize_model_weights(model, torch.device("cpu"), peft_init_method="xavier")
    if route == "dcp_quantized_config":
        monkeypatch.setenv("WORLD_SIZE", "8")

    base_checkpointer(tmp_path, checkpoint, dequantize=False if route == "dcp" else None).load_model(
        model, model_path=str(checkpoint), is_init_step=True
    )

    assert_packed_experts_hold(model, packed)
    reference = float_model(tiny_mxfp4_config(quantized=False, dtype=dtype), decoded)
    loaded = model.state_dict()
    for name, value in reference.state_dict().items():
        if not name.endswith(("gate_and_up_projs", "down_projs")):
            torch.testing.assert_close(loaded[name], value, rtol=0, atol=0, msg=name)
    # The adapters start at zero, so the logits are those of the base weights.
    logits, expected = model(IDS).logits, reference(IDS).logits
    assert logits.dtype == torch.float32 and torch.isfinite(logits).all()
    torch.testing.assert_close(logits, expected, rtol=LOGITS_TOL[dtype], atol=LOGITS_TOL[dtype])

    # Negative control: the comparison separates the published layout from the other nibble order and from
    # codes read without a transpose.
    for wrong in ({"swap_nibbles": True}, {"transpose": False}):
        wrong_state = dict(decoded)
        for layer in MOE_LAYERS:
            for name in ("up_proj", "down_proj"):
                key = f"layers.{layer}.feed_forward.{name}"
                value = decode_published_mxfp4(packed[key], packed[key + "_scale"], **wrong)
                # Without the transpose the two widths are exchanged; keep the reference loadable.
                wrong_state[key] = value if value.shape == decoded[key].shape else value.reshape(decoded[key].shape)
        wrong_logits = float_model(tiny_mxfp4_config(quantized=False, dtype=dtype), wrong_state)(IDS).logits
        assert not torch.allclose(logits, wrong_logits, rtol=NEGATIVE_CONTROL_TOL, atol=NEGATIVE_CONTROL_TOL)


def test_packed_experts_round_trip_through_the_adapter_in_the_published_layout(tmp_path: Path) -> None:
    config = tiny_mxfp4_config()
    packed, _ = published_states(config)
    checkpoint = write_checkpoint(tmp_path / "mxfp4", packed)
    model = packed_model(config, expert_lora=True)
    Checkpointer.initialize_model_weights(model, torch.device("cpu"), peft_init_method="xavier")
    base_checkpointer(tmp_path, checkpoint).load_model(model, model_path=str(checkpoint), is_init_step=True)
    adapter = model.state_dict_adapter
    base = {name: value for name, value in model.state_dict().items() if "lora_" not in name}

    exported = adapter.to_hf(base)

    # The export has the names, shapes and dtypes of the published tensors and the same bytes.
    assert set(exported) == set(packed)
    for name, value in packed.items():
        assert exported[name].dtype == value.dtype and exported[name].shape == value.shape, name
        torch.testing.assert_close(exported[name], value, rtol=0, atol=0, msg=name)
    for layer in MOE_LAYERS:
        prefix = f"layers.{layer}.feed_forward."
        assert exported[prefix + "up_proj"].shape == (EXPERTS, EXPERT_HIDDEN, HIDDEN // 2)
        assert exported[prefix + "up_proj_scale"].shape == (EXPERTS, EXPERT_HIDDEN, HIDDEN // BLOCK)
        assert exported[prefix + "down_proj"].shape == (EXPERTS, HIDDEN, EXPERT_HIDDEN // 2)
        assert exported[prefix + "down_proj_scale"].shape == (EXPERTS, HIDDEN, EXPERT_HIDDEN // BLOCK)
        for name in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale"):
            assert exported[prefix + name].dtype == torch.uint8

    # Reading the export back gives the native parameters, bytes unchanged.
    restored = adapter.from_hf(dict(exported))
    assert set(restored) == set(base)
    for name, value in base.items():
        assert restored[name].dtype == value.dtype, name
        assert_same_bytes(restored[name], value, name)

    # Checkpoint-read destinations are byte views of the packed parameters: a write lands in the model.
    destinations = adapter.to_hf(base, for_checkpoint_load=True, quantization=True)
    experts = model.model.layers["2"].feed_forward.experts
    destinations["layers.2.feed_forward.up_proj_scale"].fill_(131)
    destinations["layers.2.feed_forward.down_proj"].fill_(0x9A)
    # Byte 131 is the scale 2 ** 4, not the value 131 rounded to a power of two.
    torch.testing.assert_close(experts.gate_and_up_projs_scales.float(), torch.full((EXPERTS, EXPERT_HIDDEN, 2), 16.0))
    assert torch.all(experts.down_projs_packed.view(torch.uint8) == 0x9A)


def test_initialize_weights_leaves_packed_experts_and_initializes_the_rest(tmp_path: Path) -> None:
    config = tiny_mxfp4_config()
    packed, _ = published_states(config)
    checkpoint = write_checkpoint(tmp_path / "mxfp4", packed)
    model = packed_model(config, expert_lora=True)
    # The production initializer runs on a model whose packed experts are int8 and float8_e8m0fnu.
    Checkpointer.initialize_model_weights(model, torch.device("cpu"), peft_init_method="xavier")
    base_checkpointer(tmp_path, checkpoint).load_model(model, model_path=str(checkpoint), is_init_step=True)
    packed_parameters = packed_expert_parameters(model)
    assert len(packed_parameters) == 4 * len(MOE_LAYERS)
    before = {name: value.clone() for name, value in model.named_parameters()}

    model.initialize_weights(torch.device("cpu"))

    for name, parameter in model.named_parameters():
        if parameter in packed_parameters:
            assert_same_bytes(parameter, before[name], name)
        else:
            assert torch.isfinite(parameter).all(), name
            if parameter.ndim > 1:
                assert not torch.equal(parameter, before[name]), name


def test_expert_norm_stays_attached_and_frozen_after_both_conversions() -> None:
    """The LoRA swap and the frozen conversion both replace the expert module; the output norm moves with it."""
    for expert_lora in (False, True):
        with torch.device("meta"):
            model = ErgoForCausalLM(tiny_mxfp4_config(), backend=backend())
        norms = {layer: model.model.layers[str(layer)].feed_forward.experts.output_transform for layer in MOE_LAYERS}
        with torch.device("meta"):
            apply_lora_to_linear_modules(model, peft_config(expert_lora=expert_lora), skip_freeze=True)
            apply_mxfp4_to_moe_experts(model)
        for layer in MOE_LAYERS:
            experts = model.model.layers[str(layer)].feed_forward.experts
            assert isinstance(experts, GroupedExpertsLoRAMXFP4 if expert_lora else GroupedExpertsMXFP4)
            assert experts.output_transform is norms[layer]
            assert isinstance(experts.output_transform, ErgoExpertOutputNorm)
            assert not experts.output_transform.scale.requires_grad
            assert f"model.layers.{layer}.feed_forward.experts.output_transform.scale" in model.state_dict()


def test_lora_step_trains_adapters_only_and_matches_the_decoded_float_model(tmp_path: Path) -> None:
    """Loss and adapter gradients match LoRA on the decoded floating-point experts; the packed base stays put."""
    config = tiny_mxfp4_config()
    packed, decoded = published_states(config)
    checkpoint = write_checkpoint(tmp_path / "mxfp4", packed)
    model = packed_model(config, expert_lora=True)
    Checkpointer.initialize_model_weights(model, torch.device("cpu"), peft_init_method="xavier")
    base_checkpointer(tmp_path, checkpoint).load_model(model, model_path=str(checkpoint), is_init_step=True)
    reference = float_model(tiny_mxfp4_config(quantized=False), decoded)
    apply_lora_to_linear_modules(reference, peft_config(expert_lora=True, expert_weight_format="unquantized"))
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable and all("lora_" in name for name in trainable)
    assert set(trainable) == {name for name, parameter in reference.named_parameters() if parameter.requires_grad}
    torch.manual_seed(5)
    with torch.no_grad():
        # Non-zero B factors make every adapter gradient non-trivial.
        for name, parameter in trainable.items():
            parameter.normal_(std=0.05)
            reference.get_parameter(name).copy_(parameter)
    frozen = {name: value.clone() for name, value in model.state_dict().items() if "lora_" not in name}

    loss, expected_loss = model(IDS, labels=IDS).loss, reference(IDS, labels=IDS).loss
    torch.testing.assert_close(loss, expected_loss, rtol=LOSS_RTOL, atol=LOSS_ATOL)
    loss.backward()
    expected_loss.backward()
    for name, parameter in trainable.items():
        expected = reference.get_parameter(name).grad
        assert parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0, name
        torch.testing.assert_close(parameter.grad, expected, rtol=GRAD_RTOL, atol=GRAD_ATOL, msg=name)
    for name, parameter in model.named_parameters():
        if name not in trainable:
            assert parameter.grad is None, name

    optimizer = torch.optim.AdamW(trainable.values(), lr=0.01)
    before = {name: parameter.detach().clone() for name, parameter in trainable.items()}
    optimizer.step()
    for name, parameter in trainable.items():
        assert not torch.equal(parameter, before[name]), name
    for name, value in model.state_dict().items():
        if "lora_" not in name:
            assert_same_bytes(value, frozen[name], name)
    assert_packed_experts_hold(model, packed)


def test_storage_format_and_checkpoint_mismatches_are_rejected() -> None:
    quantized = ErgoForCausalLM(tiny_mxfp4_config(), backend=backend())
    adapter = quantized.state_dict_adapter
    assert adapter.expert_storage_format == "bf16"
    with pytest.raises(ValueError, match="storage format"):
        adapter.set_expert_storage_format("nvfp4")
    # The MXFP4 release is not dequantized into floating-point experts.
    with pytest.raises(ValueError, match="expert_weight_format: mxfp4"):
        adapter.to_hf(quantized.state_dict(), quantization=True, for_checkpoint_load=True)
    adapter.set_expert_storage_format("mxfp4")
    with pytest.raises(ValueError, match="stored as torch.float32"):
        adapter.from_hf({"layers.1.feed_forward.up_proj": torch.zeros(EXPERTS, HIDDEN, EXPERT_HIDDEN)})

    # Packed placeholders are filled by the MXFP4 release only: a floating-point configuration has no source.
    with torch.device("meta"):
        floating = ErgoForCausalLM(tiny_mxfp4_config(quantized=False), backend=backend())
        apply_lora_to_linear_modules(floating, peft_config(expert_lora=True))
        with pytest.raises(ValueError, match="config.json sets"):
            apply_mxfp4_to_moe_experts(floating)


def _ep_worker(rank: int, rendezvous: str, checkpoint: str, scratch: str) -> None:
    """Load the published MXFP4 checkpoint on one of two expert-parallel ranks and train one LoRA step."""
    torch.set_num_threads(1)
    prepare_spawned_worker()
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=120)
    )
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("ep",))
        config = tiny_mxfp4_config()
        packed, decoded = published_states(config)
        model = packed_model(config, expert_lora=True)
        for layer in MOE_LAYERS:
            parallelize_module(model.model.layers[str(layer)].feed_forward.experts, mesh, ExpertParallel())
        Checkpointer.initialize_model_weights(model, torch.device("cpu"), peft_init_method="xavier")

        # Each published expert tensor is one U8 destination with all four experts, of which a rank holds two.
        destinations = model.state_dict_adapter.to_hf(
            {name: value for name, value in model.state_dict().items() if "lora_" not in name},
            for_checkpoint_load=True,
            quantization=True,
        )
        for published, shape in (
            ("up_proj", (EXPERTS, EXPERT_HIDDEN, HIDDEN // 2)),
            ("up_proj_scale", (EXPERTS, EXPERT_HIDDEN, HIDDEN // BLOCK)),
            ("down_proj", (EXPERTS, HIDDEN, EXPERT_HIDDEN // 2)),
            ("down_proj_scale", (EXPERTS, HIDDEN, EXPERT_HIDDEN // BLOCK)),
        ):
            destination = destinations[f"layers.1.feed_forward.{published}"]
            assert destination.dtype == torch.uint8 and tuple(destination.shape) == shape, published
            assert tuple(destination.to_local().shape) == (2, *shape[1:]), published

        base_checkpointer(Path(scratch), Path(checkpoint), moe_mesh=mesh).load_model(
            model, model_path=checkpoint, is_init_step=True
        )

        # Rank 0 read experts 0 and 1 and rank 1 experts 2 and 3, byte for byte.
        assert_packed_experts_hold(model, packed, slice(2 * rank, 2 * rank + 2))
        reference = float_model(tiny_mxfp4_config(quantized=False), decoded)
        apply_lora_to_linear_modules(reference, peft_config(expert_lora=True, expert_weight_format="unquantized"))
        torch.manual_seed(5)
        with torch.no_grad():
            # Both ranks draw the same full adapters and keep their own expert rows.
            for name, parameter in reference.named_parameters():
                if parameter.requires_grad:
                    parameter.normal_(std=0.05)
                    target = model.get_parameter(name)
                    if isinstance(target, torch.distributed.tensor.DTensor):
                        target.to_local().copy_(parameter[2 * rank : 2 * rank + 2])
                    else:
                        target.copy_(parameter)
        loss, expected_loss = model(IDS, labels=IDS).loss, reference(IDS, labels=IDS).loss
        torch.testing.assert_close(loss, expected_loss, rtol=LOSS_RTOL, atol=LOSS_ATOL)
        loss.backward()
        expected_loss.backward()
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                assert parameter.grad is None, name
                continue
            expected = reference.get_parameter(name).grad
            if isinstance(parameter, torch.distributed.tensor.DTensor):
                # Both ranks run the same tokens, so each sees its experts' gradient from both copies.
                actual, expected = parameter.grad.to_local(), 2 * expected[2 * rank : 2 * rank + 2]
            else:
                actual = parameter.grad
            torch.testing.assert_close(actual, expected, rtol=GRAD_RTOL, atol=GRAD_ATOL, msg=name)
        assert_packed_experts_hold(model, packed, slice(2 * rank, 2 * rank + 2))
    finally:
        dist.destroy_process_group()


@pytest.mark.timeout(300)
def test_two_expert_parallel_ranks_load_their_own_packed_rows_and_train(tmp_path: Path) -> None:
    """Real two-process Gloo run: the DCP base load fills each rank's packed rows, and LoRA trains on them."""
    packed, _ = published_states(tiny_mxfp4_config())
    checkpoint = write_checkpoint(tmp_path / "mxfp4", packed)
    mp.spawn(
        _ep_worker,
        args=(str(tmp_path / "rendezvous"), str(checkpoint), str(tmp_path)),
        nprocs=2,
        join=True,
    )
