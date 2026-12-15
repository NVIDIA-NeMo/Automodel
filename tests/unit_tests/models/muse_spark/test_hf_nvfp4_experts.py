# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NVFP4 release of Muse Spark Open: stacked ModelOpt expert tensors loaded into packed expert storage."""

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor

from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules
from nemo_automodel.components.checkpoint import checkpointing
from nemo_automodel.components.models.muse_spark.configuration_muse_spark import MuseSparkConfig
from nemo_automodel.components.models.muse_spark.model import MuseSpark1xOmniForCausalLM
from nemo_automodel.components.models.muse_spark.nvfp4_checkpoint import validate_expert_tensors
from nemo_automodel.components.moe.experts import GroupedExperts
from nemo_automodel.components.moe.quantized_experts import (
    GroupedExpertsNVFP4,
    NVFP4ExpertStorageMixin,
    validate_model_built_nvfp4_experts,
)
from tests.unit_tests._peft.test_lora_experts_nvfp4_after_down import decode_nvfp4
from tests.unit_tests.models.muse_spark.conftest import tiny_backend
from tests.unit_tests.models.muse_spark.test_hf_release import tiny_hf_config

EXPERTS = 4
# Distinct widths, both whole 16-value NVFP4 blocks, so the two projections cannot be confused.
EXPERT_DIM = 16  # pooled expert width: contraction dim of gate/up, output rows of down
INTER = 32  # expert intermediate width: contraction dim of down, output rows of gate and of up
LAYERS = 4
# The release leaves the experts of its first and last decoder layer in floating point.
FLOAT_LAYERS = [0, 3]
PACKED_LAYERS = [1, 2]
HF_LAYER = "model.language_model.layers.{}.mlp.experts."
NATIVE_LAYER = "model.layers.{}.feed_forward.experts."
PROJECTIONS = (("gate_up_proj", "gate_and_up_projs"), ("down_proj", "down_projs"))


def float_config() -> MuseSparkConfig:
    """Tiny release config without a quantization block, as the unquantized release has it."""
    data = tiny_hf_config().to_dict()
    data["text_config"].update(moe_hidden_size=EXPERT_DIM, moe_intermediate_size=INTER)
    return MuseSparkConfig(**data)


def nvfp4_config(checkpoint_dir: str = "", quant_algo: str = "NVFP4") -> MuseSparkConfig:
    """Tiny release config with the quantization block of the NVFP4 release."""
    data = float_config().to_dict()
    data["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": quant_algo,
        "group_size": 16,
        "exclude_modules": ["layers.0.", "layers.3.", "self_attn", "lm_head"],
        "modules_to_not_convert": [
            "lm_head",
            *(f"model.language_model.layers.{layer}.mlp.experts" for layer in FLOAT_LAYERS),
            *(f"model.language_model.layers.{layer}.self_attn.q_proj" for layer in range(LAYERS)),
        ],
    }
    # from_dict records the checkpoint directory the way the pretrained load does.
    return MuseSparkConfig.from_dict(data, name_or_path=checkpoint_dir)


def stacked_checkpoint(seed: int = 0) -> dict[str, torch.Tensor]:
    """Random expert tensors in the release layout; no production quantizer is involved.

    Packed layers: ``uint8`` codes [experts, out, in / 2], ``float8_e4m3fn`` block scales
    [experts, out, in / 16], fp32 scales [experts, 2] (gate, up) or [experts] (down), and the
    activation scales that training ignores. Float layers: [experts, out, in] weights.
    """
    generator = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(LAYERS):
        prefix = HF_LAYER.format(layer)
        if layer in FLOAT_LAYERS:
            tensors[prefix + "gate_up_proj"] = torch.randn(EXPERTS, 2 * INTER, EXPERT_DIM, generator=generator)
            tensors[prefix + "down_proj"] = torch.randn(EXPERTS, EXPERT_DIM, INTER, generator=generator)
            continue
        for name, out_dim, in_dim, scales in (
            ("gate_up_proj", 2 * INTER, EXPERT_DIM, (EXPERTS, 2)),
            ("down_proj", EXPERT_DIM, INTER, (EXPERTS,)),
        ):
            shape = (EXPERTS, out_dim, in_dim // 2)
            tensors[prefix + name] = torch.randint(0, 256, shape, generator=generator, dtype=torch.uint8)
            # Positive, finite e4m3 bytes: sign bit clear, below the NaN encoding 0x7F.
            block_bytes = torch.randint(
                8, 127, (EXPERTS, out_dim, in_dim // 16), generator=generator, dtype=torch.uint8
            )
            tensors[prefix + name + "_weight_scale"] = block_bytes.view(torch.float8_e4m3fn)
            tensors[prefix + name + "_weight_scale_2"] = torch.rand(scales, generator=generator) + 0.5
            tensors[prefix + name + "_input_scale"] = torch.rand(scales, generator=generator)
    return tensors


def release_weights(checkpoint: dict[str, torch.Tensor], layer: int, name: str) -> torch.Tensor:
    """Decode one packed release projection with the in-test decoder (not the production dequantizer).

    Gate rows take scale 0, up rows scale 1, and down rows the projection's only scale.
    """
    prefix = HF_LAYER.format(layer) + name
    scales = checkpoint[prefix + "_weight_scale_2"].reshape(EXPERTS, -1)
    rows = scales.repeat_interleave(INTER if name == "gate_up_proj" else EXPERT_DIM, dim=1)
    return decode_nvfp4(checkpoint[prefix], checkpoint[prefix + "_weight_scale"], rows)


def same_bytes(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.dtype == torch.float8_e4m3fn:
        left, right = left.view(torch.uint8), right.view(torch.uint8)
    return torch.equal(left, right)


def test_quantization_block_decides_which_layers_hold_packed_experts() -> None:
    config = nvfp4_config()
    assert config.nvfp4_expert_layers == PACKED_LAYERS
    assert float_config().nvfp4_expert_layers == []
    # The HF schema carries the quantization block only; it restores the layers on reload.
    serialized = config.to_dict()
    assert "nvfp4_expert_layers" not in serialized
    assert MuseSparkConfig(**serialized).nvfp4_expert_layers == PACKED_LAYERS
    with pytest.raises(ValueError, match="quant_algo='MXFP4'"):
        nvfp4_config(quant_algo="MXFP4")

    # The model builds the storage the checkpoint holds, layer by layer, without any PEFT setting.
    experts = [
        layer.feed_forward.experts for layer in MuseSpark1xOmniForCausalLM(config, backend=tiny_backend()).model.layers
    ]
    assert [type(module) for module in experts] == [
        GroupedExperts,
        GroupedExpertsNVFP4,
        GroupedExpertsNVFP4,
        GroupedExperts,
    ]
    unquantized = MuseSpark1xOmniForCausalLM(float_config(), backend=tiny_backend())
    assert all(type(layer.feed_forward.experts) is GroupedExperts for layer in unquantized.model.layers)


def test_packed_experts_need_peft_and_the_base_checkpoint() -> None:
    packed = MuseSpark1xOmniForCausalLM(nvfp4_config(), backend=tiny_backend())
    setup = dict(device_mesh=None, ep_size=1, pp_size=1)
    validate_model_built_nvfp4_experts(packed, has_peft=True, loads_base_checkpoint=True, **setup)
    with pytest.raises(ValueError, match="Train it with LoRA"):
        validate_model_built_nvfp4_experts(packed, has_peft=False, loads_base_checkpoint=True, **setup)
    with pytest.raises(ValueError, match="load_base_model=True"):
        validate_model_built_nvfp4_experts(packed, has_peft=True, loads_base_checkpoint=False, **setup)
    # A model without packed experts is not concerned.
    unquantized = MuseSpark1xOmniForCausalLM(float_config(), backend=tiny_backend())
    validate_model_built_nvfp4_experts(unquantized, has_peft=False, loads_base_checkpoint=False, **setup)


def test_packed_experts_in_an_unquantized_layer_are_refused() -> None:
    """``peft.expert_weight_format: nvfp4`` would pack layers whose checkpoint experts are unquantized."""
    adapter = MuseSpark1xOmniForCausalLM(nvfp4_config(), backend=tiny_backend()).state_dict_adapter
    codes = torch.zeros(EXPERTS, EXPERT_DIM, INTER // 2, dtype=torch.uint8)
    name = NATIVE_LAYER.format(FLOAT_LAYERS[0]) + "down_projs_nvfp4"
    with pytest.raises(ValueError, match="remove peft.expert_weight_format"):
        adapter.to_hf({name: codes}, for_checkpoint_load=True)


def test_from_hf_fills_packed_storage_and_keeps_float_layers() -> None:
    adapter = MuseSpark1xOmniForCausalLM(nvfp4_config(), backend=tiny_backend()).state_dict_adapter
    checkpoint = stacked_checkpoint()
    native = adapter.from_hf(dict(checkpoint))

    assert not any("input_scale" in key for key in native)
    for layer in PACKED_LAYERS:
        hf, target = HF_LAYER.format(layer), NATIVE_LAYER.format(layer)
        for name, base in PROJECTIONS:
            assert target + base not in native
            codes, blocks, rows = (native[target + base + suffix] for suffix in ("_nvfp4", "_scales", "_global"))
            assert same_bytes(codes, checkpoint[hf + name])
            assert same_bytes(blocks, checkpoint[hf + name + "_weight_scale"])
            assert rows.dtype == torch.float32
            # Decoding the native tensors gives exactly the weights the release layout describes.
            assert torch.equal(decode_nvfp4(codes, blocks, rows), release_weights(checkpoint, layer, name))
    for layer in FLOAT_LAYERS:
        hf, target = HF_LAYER.format(layer), NATIVE_LAYER.format(layer)
        for name, base in PROJECTIONS:
            assert target + base + "_nvfp4" not in native
            assert torch.equal(native[target + base], checkpoint[hf + name].transpose(-1, -2))


def test_load_destinations_alias_packed_storage_and_round_trip() -> None:
    adapter = MuseSpark1xOmniForCausalLM(nvfp4_config(), backend=tiny_backend()).state_dict_adapter
    native = adapter.from_hf(stacked_checkpoint())
    packed = {key: value for key, value in native.items() if key.endswith(("_nvfp4", "_scales", "_global"))}

    destinations = adapter.to_hf(packed, for_checkpoint_load=True)
    for layer in PACKED_LAYERS:
        hf, target = HF_LAYER.format(layer), NATIVE_LAYER.format(layer)
        # Codes and block scales are loaded in place; the projection scales take the checkpoint shape.
        assert destinations[hf + "gate_up_proj"] is packed[target + "gate_and_up_projs_nvfp4"]
        assert destinations[hf + "down_proj_weight_scale"] is packed[target + "down_projs_scales"]
        assert destinations[hf + "gate_up_proj_weight_scale_2"].shape == (EXPERTS, 2)
        assert destinations[hf + "down_proj_weight_scale_2"].shape == (EXPERTS,)

    checkpoint = stacked_checkpoint(seed=1)
    for key, destination in destinations.items():
        if destination.dtype == torch.float8_e4m3fn:
            destination.view(torch.uint8).copy_(checkpoint[key].view(torch.uint8))
        else:
            destination.copy_(checkpoint[key])
    exported = adapter.to_hf(adapter.from_hf(destinations))
    assert set(exported) == set(destinations)
    for key, value in exported.items():
        assert same_bytes(value, checkpoint[key]), key


@pytest.fixture
def ep_mesh() -> Iterator[DeviceMesh]:
    """Single-rank expert-parallel mesh in this process, on a process group that the test owns."""
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    try:
        yield init_device_mesh("cpu", (1,), mesh_dim_names=("ep",))
    finally:
        dist.destroy_process_group()


def test_expert_parallel_dtensors_load_like_plain_tensors(ep_mesh: DeviceMesh) -> None:
    """A distributed load fills DTensor destinations; they must decode to the same weights."""
    adapter = MuseSpark1xOmniForCausalLM(nvfp4_config(), backend=tiny_backend()).state_dict_adapter
    native = adapter.from_hf(stacked_checkpoint(), device_mesh=ep_mesh)
    packed = {key: value for key, value in native.items() if key.endswith(("_nvfp4", "_scales", "_global"))}
    assert len(packed) == 6 * len(PACKED_LAYERS) and all(isinstance(value, DTensor) for value in packed.values())

    destinations = adapter.to_hf(packed, for_checkpoint_load=True)
    checkpoint = stacked_checkpoint(seed=1)
    for key, destination in destinations.items():
        assert isinstance(destination, DTensor) and destination.shape == checkpoint[key].shape, key
        local = destination.to_local()
        if local.dtype == torch.float8_e4m3fn:
            local.view(torch.uint8).copy_(checkpoint[key].view(torch.uint8))
        else:
            local.copy_(checkpoint[key])
    loaded = adapter.from_hf(destinations)
    for layer in PACKED_LAYERS:
        for name, base in PROJECTIONS:
            codes, blocks, rows = (
                loaded[NATIVE_LAYER.format(layer) + base + suffix].to_local().cpu()
                for suffix in ("_nvfp4", "_scales", "_global")
            )
            assert torch.equal(decode_nvfp4(codes, blocks, rows), release_weights(checkpoint, layer, name))


def test_only_the_nvfp4_expert_format_is_accepted() -> None:
    adapter = MuseSpark1xOmniForCausalLM(nvfp4_config(), backend=tiny_backend()).state_dict_adapter
    adapter.set_expert_storage_format("nvfp4")
    with pytest.raises(NotImplementedError, match="mxfp4"):
        adapter.set_expert_storage_format("mxfp4")


def test_checkpoint_check_accepts_the_release_layout(tmp_path: Path) -> None:
    save_file(stacked_checkpoint(), str(tmp_path / "model.safetensors"))
    config = nvfp4_config(str(tmp_path))
    assert config.name_or_path == str(tmp_path)
    validate_expert_tensors(config)
    # The adapter runs the same check when the load into packed experts is prepared.
    MuseSpark1xOmniForCausalLM(
        nvfp4_config(str(tmp_path)), backend=tiny_backend()
    ).state_dict_adapter.set_expert_storage_format("nvfp4")


@pytest.mark.parametrize(
    "layer,suffix,replacement,match",
    [
        # The load copies with dtype conversion: these would otherwise load without an error.
        (1, "down_proj", torch.zeros(EXPERTS, EXPERT_DIM, INTER // 2, dtype=torch.int32), "expected dtype U8"),
        (1, "down_proj_weight_scale", torch.zeros(EXPERTS, EXPERT_DIM, INTER // 16), "expected dtype F8_E4M3"),
        (1, "gate_up_proj_weight_scale_2", torch.ones(EXPERTS), "8 values"),
        (1, "down_proj_weight_scale_2", None, "holds tensors with suffixes"),
        # Packed codes where the quantization config leaves the experts unquantized, and the reverse.
        (0, "down_proj", torch.zeros(EXPERTS, EXPERT_DIM, INTER // 2, dtype=torch.uint8), "expected dtype BF16"),
        (2, "gate_up_proj", torch.zeros(EXPERTS, 2 * INTER, EXPERT_DIM, dtype=torch.bfloat16), "expected dtype U8"),
    ],
)
def test_checkpoint_check_rejects_expert_tensors_the_model_does_not_expect(
    tmp_path: Path, layer: int, suffix: str, replacement: torch.Tensor | None, match: str
) -> None:
    tensors = stacked_checkpoint()
    if replacement is None:
        del tensors[HF_LAYER.format(layer) + suffix]
    else:
        tensors[HF_LAYER.format(layer) + suffix] = replacement
    save_file(tensors, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match=match):
        validate_expert_tensors(nvfp4_config(str(tmp_path)))


def test_checkpoint_check_resolves_a_hub_id_in_the_local_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The shipped recipe names the checkpoint by its Hub ID; the check reads the cached snapshot like the load."""
    monkeypatch.setattr(checkpointing, "HF_HUB_CACHE", str(tmp_path))
    snapshot = tmp_path / "models--org--muse-spark-tiny" / "snapshots" / "0123abc"
    snapshot.mkdir(parents=True)
    tensors = stacked_checkpoint()
    # Right shape, wrong dtype: the load would convert these block scales without an error.
    tensors[HF_LAYER.format(1) + "down_proj_weight_scale"] = torch.zeros(EXPERTS, EXPERT_DIM, INTER // 16)
    save_file(tensors, str(snapshot / "model.safetensors"))
    with pytest.raises(ValueError, match="expected dtype F8_E4M3"):
        validate_expert_tensors(nvfp4_config("org/muse-spark-tiny"))
    save_file(stacked_checkpoint(), str(snapshot / "model.safetensors"))
    validate_expert_tensors(nvfp4_config("org/muse-spark-tiny"))


def lora_model(
    config: MuseSparkConfig, base_state: dict[str, torch.Tensor], targets: list[str]
) -> MuseSpark1xOmniForCausalLM:
    """Tiny model with LoRA applied the way the recipe applies it: no expert format is named."""
    model = MuseSpark1xOmniForCausalLM(config, backend=tiny_backend())
    model.initialize_weights(torch.device("cpu"), dtype=torch.float32)
    # The two configs differ only in the storage of the packed layers' experts.
    model.load_state_dict(base_state, strict=False)
    apply_lora_to_linear_modules(model, PeftConfig(target_modules=targets, dim=2, alpha=4), skip_freeze=True)
    return model


@pytest.mark.parametrize("expert_lora", [True, False], ids=["experts-lora", "attention-only-lora"])
def test_packed_model_matches_a_float_model_with_independently_decoded_experts(expert_lora: bool) -> None:
    """Without LoRA on the experts, the packed layers run the frozen packed classes."""
    torch.manual_seed(5)
    checkpoint = stacked_checkpoint()
    targets = ["*.self_attn.q_proj", "*.self_attn.v_proj"] + (["*.feed_forward.experts"] if expert_lora else [])
    base = MuseSpark1xOmniForCausalLM(float_config(), backend=tiny_backend())
    base.initialize_weights(torch.device("cpu"), dtype=torch.float32)
    with torch.no_grad():
        # The initializer zeroes the residual gates and the zero-centered norm gains, including the final
        # norm, so the logits would be zero whatever the experts hold.
        for parameter in base.parameters():
            if parameter.abs().max() == 0:
                parameter.uniform_(0.4, 0.8)
    base_state = base.state_dict()

    packed = lora_model(nvfp4_config(), base_state, targets)
    experts = [layer.feed_forward.experts for layer in packed.model.layers]
    # Only the layers the release quantized hold packed storage.
    assert [isinstance(module, NVFP4ExpertStorageMixin) for module in experts] == [False, True, True, False]
    result = packed.load_state_dict(packed.state_dict_adapter.from_hf(dict(checkpoint)), strict=False)
    assert not result.unexpected_keys
    with torch.no_grad():
        for name, parameter in packed.named_parameters():
            if "lora_" in name and "_B" in name:
                parameter.normal_(std=0.05)

    def reference(swap_gate_up: bool) -> MuseSpark1xOmniForCausalLM:
        """Float model whose packed-layer experts are the in-test decode of the stacked checkpoint."""
        decoded = {key: value for key, value in checkpoint.items() if "_scale" not in key}
        for layer in PACKED_LAYERS:
            for name, _ in PROJECTIONS:
                weights = release_weights(checkpoint, layer, name).to(torch.float32)
                if swap_gate_up and name == "gate_up_proj":
                    weights = weights.roll(INTER, dims=1)
                decoded[HF_LAYER.format(layer) + name] = weights
        model = lora_model(float_config(), base_state, targets)
        assert not model.load_state_dict(model.state_dict_adapter.from_hf(decoded), strict=False).unexpected_keys
        factors = {key: value for key, value in packed.state_dict().items() if "lora_" in key}
        assert not model.load_state_dict(factors, strict=False).unexpected_keys
        return model

    input_ids = torch.tensor([[1, 5, 9, 13, 17, 21, 25, 29], [2, 6, 10, 14, 18, 22, 26, 30]])
    outputs, gradients = [], []
    for model in (packed, reference(swap_gate_up=False)):
        model.train()
        logits = model(input_ids=input_ids).logits
        logits.square().mean().backward()
        outputs.append(logits.detach())
        gradients.append({name: parameter.grad for name, parameter in model.named_parameters() if "lora_" in name})
    # fp32 model: the production decode rounds block scale times row scale once more than the fp64 decoder.
    assert outputs[0].abs().max() > 0.01
    torch.testing.assert_close(outputs[0], outputs[1], rtol=1e-4, atol=1e-5)
    assert gradients[0].keys() == gradients[1].keys()
    assert sum("experts" in name for name in gradients[0]) == (4 * LAYERS if expert_lora else 0)
    for name, gradient in gradients[0].items():
        assert gradient is not None and gradient.abs().max() > 0, name
        torch.testing.assert_close(gradient, gradients[1][name], rtol=1e-3, atol=1e-6)

    # Negative control: a reference with the gate and up halves exchanged is a different model.
    wrong = reference(swap_gate_up=True).train()
    assert not torch.allclose(wrong(input_ids=input_ids).logits, outputs[0], rtol=1e-2, atol=1e-3)
