# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NemoChonk: translation of the released ``params.json``, the released weight layout, the multi-head indexer."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from nemo_automodel.components.checkpoint.checkpointing import Checkpointer
from nemo_automodel.components.checkpoint.config import CheckpointingConfig
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.nemochonk.config import NemoChonkConfig, NemoChonkParams, config_dict_from_params
from nemo_automodel.components.models.nemochonk.model import NemoChonkForCausalLM
from nemo_automodel.components.models.nemotron_shortcut.config import Nemotron4TextConfig
from nemo_automodel.components.models.nemotron_shortcut.layers import Nemotron4MultiHeadIndexer
from nemo_automodel.components.models.nemotron_shortcut.vision import _rotate

PATTERN = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
INDEXER = {"topk": 2048, "n_heads": 8, "head_dim": 128, "rope_head_dim": 0, "match_nope": True, "ssmax_scaling": False}
INDEXER = {**INDEXER, "norm_eps": 1e-06, "fp8_indexer": True}
# The values of the released ``params.json``.
RELEASED_PARAMS: NemoChonkParams = {
    "dim": 5632,
    "n_layers": 92,
    "head_dim": 256,
    "hidden_dim": 22528,
    "n_heads": 32,
    "n_kv_heads": 1,
    "rope_theta": 10000.0,
    "norm_eps": 1e-05,
    "vocab_size": 262144,
    "tied_embeddings": False,
    "max_position_embeddings": 1048576,
    "ragged_attention": None,
    "nope": "nope",
    "softmax_tanh_gating": None,
    "llama_4_scaling": None,
    "q_lora_rank": None,
    "qk_rope_head_dim": None,
    "qk_nope_head_dim": None,
    "kv_lora_rank": None,
    "v_head_dim": None,
    "ssmax_scaling": False,
    "lerope": False,
    "dsa": {
        **INDEXER,
        "sharing": ",".join("full" if symbol == "*" else "off" for symbol in PATTERN),
        "fp8_kv_cache": True,
    },
    "yarn": None,
    "kv_sharing": None,
    "moe": {
        "expert_parallel": 1,
        "expert_model_parallel": 1,
        "route_every_n": 1,
        "first_k_dense_replace": 0,
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "num_expert_groups": 1,
        "num_expert_groups_per_tok": 1,
        "routed_scale": 3.16,
        "expert_hidden_dim": 7168,
        "num_shared_experts": 1,
        "expert_latent_dim": 1536,
        "expert_latent_rms_norm": True,
        "shortcut_moe_pos1": True,
        "experts_fake_quant": "mxfp4",
        "renorm_strategy": "NORMALIZED_SIGMOID",
        "use_load_balancing_bias": True,
        "router_bias_space": "logit",
    },
    "vision_encoder": {
        "image_token_id": 10,
        "image_break_token_id": 12,
        "image_end_token_id": 13,
        "intermediate_size": 6144,
        "num_hidden_layers": 30,
        "num_attention_heads": 16,
        "mm_projector_id": "patch_merge",
        "spatial_merge_size": 2,
        "hidden_size": 2048,
        "num_channels": 3,
        "image_size": 1540,
        "max_image_size": 1540,
        "patch_size": 14,
        "rope_theta": 10000.0,
        "add_pre_mm_projector_layer_norm": True,
        "adapter_bias": False,
        "projector_gelu_tanh_approximate": True,
    },
    "mtp": {
        "n_layers": 1,
        "depth": 3,
        "ragged_attention": None,
        "target_activation_layers": "-1",
        "norm_strategy": "megatron",
        "dspark": None,
        "is_moe": True,
        "nope": "nope",
        "dsa": {**INDEXER, "sharing": None, "fp8_kv_cache": False},
    },
    "hybrid_layer_pattern": PATTERN,
    "layer_naming_convention": "megatron",
    "ffn_type": "squared_relu",
    "squared_relu_tanh_clamp_scale": 16.0,
    "unemb_logits_in_fp32": True,
    "gdp": {
        "n_qk_heads": 40,
        "n_v_heads": 40,
        "qk_head_dim": 128,
        "v_head_dim": 64,
        "conv_kernel_size": 4,
        "output_gate": "mamba2",
        "decay": {"activation": "softplus", "lower_bound": -20.0},
        "num_householder": 3,
    },
    "residual": {
        "residual_discount": None,
        "wide_residual": {
            "num_residuals": 3,
            "wide_embedding": False,
            "write_init_scale": 0.01,
            "retention": {"init": 0.999, "max_forget": 0.1},
        },
    },
    "converted": {"PackMxfp4RoutedExperts": True},
}
TINY_PATTERN = "MME*E-"
# GDP sizes of the tiny model: heads, value width per head, key width per head, Householder steps.
HEADS, VALUE, KEY, STEPS = 4, 4, 8, 3


def tiny_params() -> NemoChonkParams:
    """The released parameters with every size shrunk, on a pattern with one block of each kind."""
    params = copy.deepcopy(RELEASED_PARAMS)
    params.update(dim=64, head_dim=8, hidden_dim=128, n_heads=4, vocab_size=128, max_position_embeddings=64)
    params.update(hybrid_layer_pattern=TINY_PATTERN, n_layers=len(TINY_PATTERN))
    params["moe"].update(num_experts=8, num_experts_per_tok=2, expert_hidden_dim=64, expert_latent_dim=32)
    params["gdp"].update(n_qk_heads=HEADS, n_v_heads=HEADS, qk_head_dim=KEY, v_head_dim=VALUE)
    params["dsa"].update(topk=4, n_heads=2, head_dim=8, sharing="off,off,off,full,off,off")
    params["mtp"]["dsa"].update(topk=4, n_heads=2, head_dim=8)
    return params


@pytest.mark.cpu_only
def test_routing_replay_reaches_shortcut_layers(clean_router_replay_registry: None) -> None:
    from nemo_automodel.components.moe.router_replay import RouterReplay

    config = NemoChonkConfig(**config_dict_from_params(tiny_params()))
    backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch")
    model = NemoChonkForCausalLM.from_config(config, backend, moe_overrides={"enable_routing_replay": True})
    gate = model.model.language_model.layers["2"].moe.gate
    assert gate.router_replay is not None
    with torch.no_grad(), RouterReplay.record():
        gate.weight.zero_()
        _, ids, _ = gate(torch.ones(3, config.text_config.hidden_size), torch.ones(3, dtype=torch.bool), None)
    torch.testing.assert_close(gate.router_replay.recorded_indices, ids)


def test_released_params_resolve_to_the_nemochonk_classes(tmp_path: Path) -> None:
    from nemo_automodel import NeMoAutoModelForCausalLM
    from nemo_automodel._transformers.model_init import _init_model, get_hf_config

    text = config_dict_from_params(RELEASED_PARAMS)["text_config"]
    kinds = {kind: text["layer_types"].count(kind) for kind in set(text["layer_types"])}
    assert kinds == {"linear_attention": 16, "mlp": 4, "shortcut_moe_gdp": 24, "shortcut_moe_attn": 12}
    assert (text["index_topk"], text["index_num_heads"], text["index_head_dim"]) == (2048, 8, 128)
    assert (text["gdp_g_clamp_value"], text["num_nextn_predict_layers"], text["moe_latent_size"]) == (20.0, 3, 1536)
    assert text["gdp_fp32_update_gate"] is True and Nemotron4TextConfig().gdp_fp32_update_gate is False

    # A value the implementation does not run and a field it does not know are both errors.
    with pytest.raises(NotImplementedError, match="nope"):
        config_dict_from_params({**RELEASED_PARAMS, "nope": "rope"})
    with pytest.raises(NotImplementedError, match="sharing"):
        shared = RELEASED_PARAMS["dsa"]["sharing"].replace("full", "shared")
        config_dict_from_params({**RELEASED_PARAMS, "dsa": {**RELEASED_PARAMS["dsa"], "sharing": shared}})
    with pytest.raises(ValueError, match="new_field"):
        config_dict_from_params({**RELEASED_PARAMS, "moe": {**RELEASED_PARAMS["moe"], "new_field": 1}})

    # A released directory has params.json and no config.json; the released contents of both sizes resolve.
    for name, params in (("flash", RELEASED_PARAMS), ("nano", nano_params()), ("tiny", tiny_params())):
        (tmp_path / name).mkdir()
        (tmp_path / name / "params.json").write_text(json.dumps(params))
        resolved = get_hf_config(str(tmp_path / name), "sdpa", local_files_only=True)
        assert type(resolved) is NemoChonkConfig and resolved.name_or_path == str(tmp_path / name)
        assert resolved.mxfp8_projections is (name == "nano")
    assert not list(tmp_path.rglob("config.json"))
    # A directory with a config.json is read from it, as before.
    (tmp_path / "prepared").mkdir()
    (tmp_path / "prepared" / "config.json").write_text(
        json.dumps({**config_dict_from_params(tiny_params()), "fp8_kv_cache": False})
    )
    assert get_hf_config(str(tmp_path / "prepared"), "sdpa", local_files_only=True).fp8_kv_cache is False
    assert isinstance(resolved, NemoChonkConfig) and isinstance(resolved.text_config, Nemotron4TextConfig)
    assert resolved.quantization_config == {"quant_method": "mxfp4", "quantized_modules": "routed_experts"}
    assert (resolved.image_token_id, resolved.fp8_indexer, resolved.fp8_kv_cache) == (10, True, True)
    backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch")
    is_custom, model = _init_model(
        NeMoAutoModelForCausalLM,
        str(tmp_path / "tiny"),
        "sdpa",
        torch.bfloat16,
        None,
        False,
        backend=backend,
    )
    assert is_custom and type(model) is NemoChonkForCausalLM
    assert type(model.model.language_model.layers["2"].self_attn.indexer) is Nemotron4MultiHeadIndexer
    # The vision block is translated onto the Pixtral tower of the base model; a projector it does not build is an error.
    assert resolved.vision_config["rope_parameters"] == {"rope_type": "axial", "rope_theta": 10000.0}
    assert (resolved.vision_config["hidden_act"], resolved.vision_config["image_size"]) == ("silu", 1540)
    assert (resolved.projector_hidden_act, resolved.projector_norm_eps) == ("gelu_pytorch_tanh", 1e-5)
    assert (resolved.multimodal_projector_bias, resolved.spatial_merge_size) == (False, 2)
    with pytest.raises(NotImplementedError, match="mm_projector_id"):
        vision = {**RELEASED_PARAMS["vision_encoder"], "mm_projector_id": "mlp"}
        config_dict_from_params({**RELEASED_PARAMS, "vision_encoder": vision})
    with pytest.raises(NotImplementedError, match="indexer loss"):
        NemoChonkForCausalLM(resolved, backend, indexer_loss_coeff=0.1)


# Released tensor names of one sublayer, by its symbol in the pattern; an ``E`` keeps its tensors under the
# sublayer before it. ``experts`` stands for the packed values and the scales of every routed expert.
CONNECTION = ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit")
MIXER = ("attention_norm.weight", *(f"attention_connection.{name}" for name in CONNECTION))
GDP = (*MIXER, "attention.wo.weight", "attention.o_norm.weight", "attention.decay.A_log", "attention.decay.dt_bias")
GDP = (*GDP, *(f"attention.{name}.weight" for name in ("wo_gate", "wv", "wk", "wq", "w_beta", "w_decay")))
GDP = (*GDP, *(f"attention.{name}_conv1d.weight" for name in "vkq"))
INDEXER_NAMES = ("q_input_norm.weight", "q_input_norm.bias", "wq_b.weight", "wk.weight", "weights_proj.weight")
INDEXER_NAMES = (*INDEXER_NAMES, "k_norm.weight", "k_norm.bias")
ATTENTION = (
    *(f"attention.w{name}.weight" for name in "qkvo"),
    *(f"attention.indexer.{name}" for name in INDEXER_NAMES),
)
MOE = ("ffn_norm.weight", "gate.weight", "router_biases", "routed_expert_down_proj.weight", "routed_expert_norm.weight")
MOE = (*MOE, "routed_expert_up_proj.weight", "shared_experts.w1.weight", "shared_experts.w2.weight", "experts")
SHORTCUT = ("shortcut_moe_pre_norm.weight", "shortcut_moe_reader.read_logit")
MLP = ("ffn_norm.weight", "ffn.ffn.w1.weight", "ffn.ffn.w2.weight", *(f"ffn_connection.{name}" for name in CONNECTION))
RELEASED_NAMES = {
    "M": GDP,
    "*": (*MIXER, *ATTENTION),
    "E": (*MOE, *SHORTCUT, *(f"ffn_connection.{name}" for name in CONNECTION)),
    "-": MLP,
}
TOP_LEVEL = ("tok_embeddings.weight", "output.weight", "norm.weight", "wide_residual_readout.read_logit")
MTP = ("mtp_linear.weight", "mtp_norm.weight", "mtp_norm_e.weight", "mtp_norm_h.weight")
MTP = (*MTP, *(f"mtp_layers.0.{name}" for name in ("attention_norm.weight", *ATTENTION, *MOE)))
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


# What the released Nano ``params.json`` changes besides sizes.
NANO_QUANTIZATION = {
    "qscheme_act": "BLOCK",
    "qformat_weight": "fp8_e4m3",
    "qdynamic_act": True,
    "qscheme_weight": "BLOCK",
    "use_ue8m0_for_qscales": True,
    "block_size_out": 1,
    "block_size_in": 32,
    "quantize_kv_a": False,
    "qformat_act": "fp8_e4m3",
    "quantize_attn_projections": True,
    "quantize_indexer_q_projection": True,
}


def nano_params() -> NemoChonkParams:
    """The released Nano ``params.json`` at the sizes of ``RELEASED_PARAMS``."""
    nano = copy.deepcopy(RELEASED_PARAMS)
    nano["moe"]["router_bias_space"] = "score"
    nano["gdp"]["decay"]["lower_bound"] = None
    nano["mtp"]["shortcut_moe"] = True
    nano["quantization"] = dict(NANO_QUANTIZATION)
    return nano


def test_a_checkpoint_without_config_json_loads_only_if_its_params_are_nemochonk(tmp_path: Path) -> None:
    from nemo_automodel._transformers.model_init import get_hf_config

    # The params.json of another model released in the same layout is rejected by name.
    (tmp_path / "params.json").write_text(
        json.dumps({"dim": 4096, "n_layers": 32, "head_dim": 128, "vocab_size": 32768})
    )
    with pytest.raises(ValueError, match="not the params.json of a NemoChonk checkpoint"):
        get_hf_config(str(tmp_path), "sdpa", local_files_only=True)
    # With neither file, the error is the one a directory without config.json always gave.
    (tmp_path / "params.json").unlink()
    with pytest.raises(ValueError, match="Unrecognized model in .* `model_type` key in its config.json"):
        get_hf_config(str(tmp_path), "sdpa", local_files_only=True)


def test_nano_params_change_the_bias_space_the_decay_clamp_and_the_prediction_shortcut() -> None:
    nano = nano_params()
    config = config_dict_from_params(nano)
    text, flash = config["text_config"], config_dict_from_params(RELEASED_PARAMS)
    assert (text["moe_router_bias_space"], text["gdp_g_clamp_value"], text["moe_shortcut_disable_mtp"]) == (
        "score",
        None,
        False,
    )
    assert flash["text_config"]["moe_shortcut_disable_mtp"] is True
    assert (config["mxfp8_projections"], flash["mxfp8_projections"]) == (True, False)

    # Only the OCP MXFP8 description is known: another block size, format or an extra field is an error.
    for field, value in (("block_size_in", 16), ("qformat_weight", "fp4"), ("quantize_kv_a", True)):
        with pytest.raises(NotImplementedError, match=field):
            config_dict_from_params({**nano, "quantization": {**NANO_QUANTIZATION, field: value}})
    with pytest.raises(ValueError, match="qformat_classif"):
        config_dict_from_params({**nano, "quantization": {**NANO_QUANTIZATION, "qformat_classif": "fp8_e4m3"}})


def released_names(experts: int) -> set[str]:
    """Names of the text tensors of a released file with the tiny pattern."""
    names = [*TOP_LEVEL, *MTP]
    for index, symbol in enumerate(TINY_PATTERN):
        owner = index - 1 if symbol == "E" else index
        names += [f"layers.{owner}.{name}" for name in RELEASED_NAMES[symbol]]
    packed = [f"{expert}.{projection}.{kind}" for expert in range(experts) for projection in ("w1", "w2")
              for kind in ("weight", "weight_scale")]  # fmt: skip
    return {
        name if not name.endswith(".experts") else f"{name}.{suffix}"
        for name in names
        for suffix in (packed if name.endswith(".experts") else [""])
    }


def unpack_by_hand(packed: torch.Tensor, scale: torch.Tensor, low_nibble_first: bool = True) -> torch.Tensor:
    """Decode packed MXFP4 [rows, columns / 2] with E8M0 exponents [rows, columns / 32] from the definition."""
    rows, half = packed.shape
    values = torch.empty(rows, 2 * half)
    for row in range(rows):
        for index in range(half):
            byte = int(packed[row, index])
            nibbles = (byte & 15, byte >> 4) if low_nibble_first else (byte >> 4, byte & 15)
            for offset, nibble in enumerate(nibbles):
                column = 2 * index + offset
                magnitude = E2M1[nibble & 7] * 2.0 ** (int(scale[row, column // 32]) - 127)
                values[row, column] = -magnitude if nibble & 8 else magnitude
    return values


def test_released_weights_load_into_the_nemotron4_layout() -> None:
    config = NemoChonkConfig(**config_dict_from_params(tiny_params()))
    backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch")
    model = NemoChonkForCausalLM(config, backend)
    state = model.state_dict()
    torch.manual_seed(0)
    released: dict[str, torch.Tensor] = {}
    completed: set[str] = set()
    for part in model.state_dict_adapter.iter_checkpoint_load_parts(state):
        for name, destination in part.checkpoint_tensors.items():
            if destination.dtype == torch.uint8:
                # Scale exponents of 2^-7 to 2^-1 keep every value exact in BF16, as in the released file.
                low, high = (120, 127) if name.endswith("weight_scale") else (0, 256)
                released[name] = torch.randint(low, high, destination.shape, dtype=torch.uint8)
            else:
                released[name] = torch.randn(destination.shape).to(destination.dtype)
            destination.copy_(released[name])
        part.finish()
        assert not completed & part.model_keys
        completed |= part.model_keys
    # Every model tensor is filled once, from exactly the text tensors of a released file, in the file's dtypes.
    assert completed == set(state)
    assert set(released) == released_names(config.text_config.n_routed_experts)
    assert {name for name, value in released.items() if value.dtype == torch.float32} == {
        "layers.1.router_biases",
        "layers.3.router_biases",
        "mtp_layers.0.router_biases",
    }

    def native(name: str) -> torch.Tensor:
        return state[f"model.language_model.{name}"].float()

    # Tensors with one layout in both: the MoE of pattern "ME" at sublayers 1-2 is layer 1, the MLP is layer 3.
    assert torch.equal(native("layers.1.moe.gate.e_score_correction_bias"), released["layers.1.router_biases"])
    assert torch.equal(
        native("layers.1.moe.fc1_latent_proj.weight"), released["layers.1.routed_expert_down_proj.weight"]
    )
    assert torch.equal(
        native("layers.2.self_attn.indexer.wq_b.weight"), released["layers.3.attention.indexer.wq_b.weight"]
    )
    assert torch.equal(native("layers.3.mlp.up_proj.weight"), released["layers.5.ffn.ffn.w1.weight"])
    assert torch.equal(native("layers.3.residual_connection.retention_logit"),
                       released["layers.5.ffn_connection.writer.discount.retention_logit"].float())  # fmt: skip
    assert torch.equal(native("layers.0.mixer._fp32_params.A_log"), released["layers.0.attention.decay.A_log"].float())
    assert torch.equal(state["mtp.layers.0.eh_proj.weight"], released["mtp_linear.weight"])

    # Routed experts: [experts, input, output], each the transpose of the unpacked [output, input] tensor.
    for native_name, projection in (("gate_and_up_projs", "w1"), ("down_projs", "w2")):
        packed = released[f"layers.3.experts.5.{projection}.weight"]
        scale = released[f"layers.3.experts.5.{projection}.weight_scale"]
        loaded = native(f"layers.2.moe.experts.{native_name}")[5]
        assert torch.equal(loaded, unpack_by_hand(packed, scale).transpose(0, 1))
        assert not torch.equal(loaded, unpack_by_hand(packed, scale, low_nibble_first=False).transpose(0, 1))

    # GDP: the released rows go head by head, the rows of ``in_proj`` and ``conv1d`` Householder step by step.
    def reordered(name: str, width: int) -> torch.Tensor:
        rows = released[f"layers.0.attention.{name}.weight"].float()
        return torch.stack(
            [rows[(head * STEPS + step) * width + channel]
             for step in range(STEPS) for head in range(HEADS) for channel in range(width)]
        )  # fmt: skip

    def as_released(name: str) -> torch.Tensor:
        return released[f"layers.0.attention.{name}.weight"].float()

    in_proj = [as_released("wo_gate"), reordered("wv", VALUE), reordered("wk", KEY), as_released("wq")]
    in_proj += [reordered("w_beta", 1), as_released("w_decay")]
    assert torch.equal(native("layers.0.mixer.in_proj.weight"), torch.cat(in_proj))
    conv = [reordered("v_conv1d", VALUE), reordered("k_conv1d", KEY), as_released("q_conv1d")]
    assert torch.equal(native("layers.0.mixer.conv1d.weight"), torch.cat(conv).unsqueeze(1))


# Released tensor names of the vision tower's blocks and of the projector.
VISION_BLOCK = ("attention_norm.weight", "ffn_norm.weight", "attention.wq.weight", "attention.wk.weight")
VISION_BLOCK = (*VISION_BLOCK, "attention.wv.weight", "attention.wo.weight")
VISION_BLOCK = (*VISION_BLOCK, "feed_forward.w1.weight", "feed_forward.w2.weight", "feed_forward.w3.weight")
VISION = ("vision_encoder.patch_conv.weight", "vision_encoder.ln_pre.weight", "pre_mm_projector_norm.weight")
VISION = (*VISION, "patch_merger.merging_layer.weight", "vision_language_adapter.w_in.weight")
VISION = (*VISION, "vision_language_adapter.w_out.weight")
VISION_HEADS, VISION_HEAD_DIM, VISION_LAYERS = 2, 16, 2


def test_a_second_checkpoint_save_completes(tmp_path: Path) -> None:
    """Every save of unpacked weights drops ``quantization_config`` from the config; the second finds none."""
    config = NemoChonkConfig(**config_dict_from_params(tiny_params()))
    backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch")
    model = NemoChonkForCausalLM(config, backend)
    checkpointer = Checkpointer(
        CheckpointingConfig(enabled=True, checkpoint_dir=str(tmp_path), model_save_format="safetensors"),
        dp_rank=0,
        tp_rank=0,
        pp_rank=0,
    )
    for step in ("step_2", "step_4"):
        model.save_pretrained(str(tmp_path / step), checkpointer=checkpointer)
        assert (tmp_path / step / "model" / ".hf_metadata" / "config.json").is_file()


def test_released_vision_weights_load_with_the_rotary_pairs_of_the_tower() -> None:
    params = tiny_params()
    params["vision_encoder"].update(
        hidden_size=VISION_HEADS * VISION_HEAD_DIM,
        intermediate_size=48,
        num_hidden_layers=VISION_LAYERS,
        num_attention_heads=VISION_HEADS,
    )
    config = NemoChonkConfig(**config_dict_from_params(params))
    backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch")
    model = NemoChonkForCausalLM(config, backend, build_vision_tower=True)
    state = model.state_dict()
    torch.manual_seed(0)
    released: dict[str, torch.Tensor] = {}
    for part in model.state_dict_adapter.iter_checkpoint_load_parts(state):
        for name, destination in part.checkpoint_tensors.items():
            if destination.dtype == torch.uint8:
                released[name] = torch.randint(120, 127, destination.shape, dtype=torch.uint8)
            else:
                released[name] = torch.randn(destination.shape).to(destination.dtype)
            destination.copy_(released[name])
        part.finish()
    blocks = {
        f"vision_encoder.transformer.layers.{layer}.{name}" for layer in range(VISION_LAYERS) for name in VISION_BLOCK
    }
    assert set(released) == released_names(config.text_config.n_routed_experts) | blocks | set(VISION)

    def tower(name: str) -> torch.Tensor:
        return state[f"model.vision_tower.transformer.layers.1.{name}.weight"].float()

    def file(name: str) -> torch.Tensor:
        return released[f"vision_encoder.transformer.layers.1.{name}.weight"].float()

    # Query and key: the released pair (2p, 2p + 1) of a head is the tower's pair (p, p + head_dim / 2).
    half = VISION_HEAD_DIM // 2
    for ours, theirs in (("attention.q_proj", "attention.wq"), ("attention.k_proj", "attention.wk")):
        for head in range(VISION_HEADS):
            for pair in range(half):
                first = head * VISION_HEAD_DIM
                assert torch.equal(tower(ours)[first + pair], file(theirs)[first + 2 * pair])
                assert torch.equal(tower(ours)[first + half + pair], file(theirs)[first + 2 * pair + 1])
    for ours, theirs in (("attention.v_proj", "attention.wv"), ("attention.o_proj", "attention.wo")):
        assert torch.equal(tower(ours), file(theirs))
    for ours, theirs in (("gate_proj", "w1"), ("up_proj", "w3"), ("down_proj", "w2")):
        assert torch.equal(tower(f"feed_forward.{ours}"), file(f"feed_forward.{theirs}"))
    assert torch.equal(
        state["model.multi_modal_projector.linear_1.weight"], released["vision_language_adapter.w_in.weight"]
    )

    # Attention scores on a 3 x 5 patch grid. Released: pair p of a head turns by row * theta^(-4p / head_dim)
    # for the first half of the pairs and by column * theta^(-(4(p - half / 2) + 2) / head_dim) for the second.
    rows, columns, theta = 3, 5, params["vision_encoder"]["rope_theta"]
    angle = torch.empty(rows * columns, half, dtype=torch.float64)
    for row in range(rows):
        for column in range(columns):
            for pair in range(half):
                frequency = pair if pair < half // 2 else pair - half // 2
                exponent = (4 * frequency + (0 if pair < half // 2 else 2)) / VISION_HEAD_DIM
                angle[row * columns + column, pair] = (row if pair < half // 2 else column) * theta**-exponent
    hidden = torch.randn(rows * columns, VISION_HEADS * VISION_HEAD_DIM, dtype=torch.float64)
    turn = torch.polar(torch.ones_like(angle), angle)[:, None]  # [patches, 1, pairs]

    def released_scores() -> torch.Tensor:
        pairs = [
            torch.view_as_complex((hidden @ file(name).double().T).view(-1, VISION_HEADS, half, 2)) * turn
            for name in ("attention.wq", "attention.wk")
        ]
        return torch.einsum("ihp,jhp->hij", pairs[0], pairs[1].conj()).real

    cos, sin = model.model.vision_tower.rotary(rows, columns, torch.float64)

    def tower_scores(query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        turned = [
            _rotate((hidden @ weight.double().T).view(-1, VISION_HEADS, VISION_HEAD_DIM).transpose(0, 1), cos, sin)
            for weight in (query, key)
        ]
        return torch.einsum("hic,hjc->hij", turned[0], turned[1])

    assert torch.allclose(
        tower_scores(tower("attention.q_proj"), tower("attention.k_proj")), released_scores(), atol=1e-4
    )
    # The released channel order in the tower gives other scores.
    assert not torch.allclose(tower_scores(file("attention.wq"), file("attention.wk")), released_scores(), atol=1.0)

    # A checkpoint written during training holds the tower's layout and is read back without a second reorder.
    name = "model.vision_tower.transformer.layers.1.attention.q_proj.weight"
    published = model.state_dict_adapter.to_hf(state)
    assert torch.equal(published[name], state[name])
    assert torch.equal(model.state_dict_adapter.from_hf(published)[name], state[name])


def test_multi_head_indexer_accumulates_its_head_weights_in_fp32(monkeypatch: pytest.MonkeyPatch) -> None:
    config = NemoChonkConfig(**config_dict_from_params(tiny_params())).text_config
    heads = config.index_num_heads
    indexer = Nemotron4MultiHeadIndexer(config, torch.bfloat16)
    generator = torch.Generator().manual_seed(0)
    for parameter in indexer.parameters():
        parameter.copy_(torch.randn(parameter.shape, generator=generator))
    hidden = torch.randn(1, 64, config.hidden_size, generator=generator).to(torch.bfloat16)
    linear = torch.nn.functional.linear

    def linear_rounding_every_step(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """A BF16 product that keeps its running sum in BF16, which a GPU kernel may do; the CPU one does not."""
        if value.dtype != torch.bfloat16:
            return linear(value, weight)
        total = torch.zeros(*value.shape[:-1], weight.shape[0], dtype=torch.bfloat16)
        for column in range(value.shape[-1]):
            total = total + value[..., column : column + 1] * weight[:, column]
        return total

    # Every product of two BF16 values is exact in FP64; the sum is rounded once.
    expected = (hidden[0].double() @ indexer.weights_proj.weight.double().T).to(torch.bfloat16)
    assert not torch.equal(linear_rounding_every_step(hidden[0], indexer.weights_proj.weight), expected)

    monkeypatch.setattr(torch.nn.functional, "linear", linear_rounding_every_step)
    query, _ = indexer.project(hidden)
    assert query.dtype == torch.bfloat16 and indexer.weights_proj.weight.dtype == torch.bfloat16
    assert torch.equal(query[0, :, -heads:], expected)


def test_multi_head_indexer_selects_by_the_reference_score() -> None:
    config = NemoChonkConfig(**config_dict_from_params(tiny_params())).text_config
    heads, width, topk, sequence = config.index_num_heads, config.index_head_dim, config.index_topk, 12
    torch.manual_seed(0)
    indexer = Nemotron4MultiHeadIndexer(config, torch.float32)
    for parameter in indexer.parameters():
        torch.nn.init.normal_(parameter)
    hidden = torch.randn(1, sequence, config.hidden_size)

    def layer_norm(value: torch.Tensor, norm: torch.nn.LayerNorm) -> torch.Tensor:
        centered = value - value.mean(-1, keepdim=True)
        return centered / (centered.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt() * norm.weight + norm.bias

    # score(t, s) = sum_h w[t, h] * relu(q[t, h] . k[s]) / sqrt(head_dim * heads)
    query = (layer_norm(hidden[0], indexer.q_input_norm) @ indexer.wq_b.weight.T).view(sequence, heads, width)
    key = layer_norm(hidden[0] @ indexer.wk.weight.T, indexer.k_norm)
    weight = hidden[0] @ indexer.weights_proj.weight.T
    expected = torch.zeros(sequence, sequence)
    for target in range(sequence):
        for source in range(sequence):
            for head in range(heads):
                dot = torch.dot(query[target, head], key[source])
                expected[target, source] += weight[target, head] * dot.clamp_min(0.0) / (width * heads) ** 0.5

    projected_query, projected_key = indexer.project(hidden)
    scores = indexer.scores(projected_query, projected_key.transpose(-1, -2))
    assert torch.allclose(scores[0], expected, rtol=1e-5, atol=1e-5)
    # Leaving out the per-head weight changes the scores: the comparison sees the weighting.
    assert not torch.allclose(scores[0], (expected / weight.mean()).abs(), rtol=1e-2, atol=1e-2)

    # Keys both heads reject score exactly 0 and tie, so the selection is compared by score, not by position.
    selected = indexer(hidden)[0]
    dropped = 0
    for target in range(sequence):
        kept = sorted(set(selected[target].tolist()) - {-1})
        assert len(kept) == min(target + 1, topk) and kept[-1] <= target
        best = expected[target, : target + 1].topk(len(kept)).values
        assert torch.allclose(expected[target, kept].sort(descending=True).values, best, rtol=1e-5, atol=1e-5)
        dropped += target + 1 - len(kept)
    assert dropped == sum(range(1, sequence - topk + 1))
