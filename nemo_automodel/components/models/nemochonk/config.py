# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Provenance: the meaning of the ``params.json`` fields follows the model code of Mistral's vLLM fork at commit
# 16916ca8d880553d3fa46e40715654c1b6d2f2c3, vllm/models/mistral/mistral_large5/nvidia/model.py
# (https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/model.py),
# Apache License 2.0, Copyright contributors to the vLLM project. A reference only: no code is copied.

"""Configuration of NemoChonk: the ``params.json`` of the released checkpoint, translated to Nemotron Shortcut fields.

The checkpoint ships in Mistral's layout: ``params.json`` instead of ``config.json``.
:func:`config_dict_from_params` translates it, and config loading calls :func:`config_json_from_release` for
a checkpoint without ``config.json``, so ``NemoChonkConfig`` is built from the release as it is. Every
``params.json`` field is either mapped to a field of the Nemotron Shortcut configuration or required to hold the one
value this implementation runs; an unknown field or another value is an error.
"""

from __future__ import annotations

import json
from dataclasses import field
from pathlib import Path
from typing import Literal, NotRequired, TypeAlias, TypedDict

from huggingface_hub.dataclasses import strict

from nemo_automodel.components.models.nemotron_shortcut.config import (
    LayerType,
    Nemotron4Config,
    Nemotron4TextConfigDict,
    Nemotron4VisionConfigDict,
    RouterBiasSpace,
)

ParamsScalar: TypeAlias = str | int | float | bool | None


class NemoChonkDsaParams(TypedDict, total=False):
    """``dsa`` block: sparse attention and its indexer."""

    topk: int
    n_heads: int
    head_dim: int
    rope_head_dim: int
    match_nope: bool
    ssmax_scaling: bool
    norm_eps: float
    sharing: str | None
    fp8_indexer: bool
    fp8_kv_cache: bool


class NemoChonkMoeParams(TypedDict):
    """``moe`` block: the routed and shared experts."""

    expert_parallel: int
    expert_model_parallel: int
    route_every_n: int
    first_k_dense_replace: int
    num_experts: int
    num_experts_per_tok: int
    num_expert_groups: int
    num_expert_groups_per_tok: int
    routed_scale: float
    expert_hidden_dim: int
    num_shared_experts: int
    expert_latent_dim: int
    expert_latent_rms_norm: bool
    shortcut_moe_pos1: bool
    experts_fake_quant: str
    renorm_strategy: str
    use_load_balancing_bias: bool
    router_bias_space: RouterBiasSpace


class NemoChonkVisionParams(TypedDict):
    """``vision_encoder`` block: a Pixtral tower, a patch merger and a two-layer projector to the text width.

    ``image_break_token_id``, ``image_end_token_id`` and ``max_image_size`` belong to the tokenizer and the image
    preprocessing; the model reads none of them.
    """

    image_token_id: int
    image_break_token_id: int
    image_end_token_id: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    mm_projector_id: str
    spatial_merge_size: int
    hidden_size: int
    num_channels: int
    image_size: int
    max_image_size: int
    patch_size: int
    rope_theta: float
    add_pre_mm_projector_layer_norm: bool
    adapter_bias: bool
    projector_gelu_tanh_approximate: bool


class NemoChonkMtpParams(TypedDict):
    """``mtp`` block: the multi-token prediction head."""

    n_layers: int
    depth: int
    ragged_attention: None
    target_activation_layers: str
    norm_strategy: str
    dspark: None
    is_moe: bool
    nope: str
    shortcut_moe: NotRequired[bool]
    dsa: NemoChonkDsaParams


class NemoChonkGdpDecayParams(TypedDict):
    """``gdp.decay`` block."""

    activation: str
    lower_bound: float | None


class NemoChonkGdpParams(TypedDict):
    """``gdp`` block: the gated delta product mixers."""

    n_qk_heads: int
    n_v_heads: int
    qk_head_dim: int
    v_head_dim: int
    conv_kernel_size: int
    output_gate: str
    decay: NemoChonkGdpDecayParams
    num_householder: int


class NemoChonkRetentionParams(TypedDict):
    """``residual.wide_residual.retention`` block."""

    init: float
    max_forget: float


class NemoChonkWideResidualParams(TypedDict):
    """``residual.wide_residual`` block."""

    num_residuals: int
    wide_embedding: bool
    write_init_scale: float
    retention: NemoChonkRetentionParams


class NemoChonkResidualParams(TypedDict):
    """``residual`` block."""

    residual_discount: None
    wide_residual: NemoChonkWideResidualParams


class NemoChonkConvertedParams(TypedDict):
    """``converted`` block: how the weights were packed for release."""

    PackMxfp4RoutedExperts: bool


class NemoChonkQuantizationParams(TypedDict):
    """``quantization`` block: the precision the checkpoint is served at, as OCP MXFP8.

    A checkpoint with this block stores, next to the BF16 weight of every attention projection, indexer query
    projection, MLP and shared-expert projection and of the prediction head's input projection, one FP32
    power-of-two scale per 32 input columns (``qscale_weight``). The server rounds ``weight / scale`` to FP8
    E4M3 with them and quantizes the inputs of those projections the same way.
    """

    qformat_weight: Literal["fp8_e4m3"]
    qscheme_weight: Literal["BLOCK"]
    block_size_out: Literal[1]
    block_size_in: Literal[32]
    use_ue8m0_for_qscales: Literal[True]
    qformat_act: Literal["fp8_e4m3"]
    qscheme_act: Literal["BLOCK"]
    qdynamic_act: Literal[True]
    quantize_attn_projections: Literal[True]
    quantize_indexer_q_projection: Literal[True]
    quantize_kv_a: Literal[False]


class NemoChonkParams(TypedDict):
    """The released ``params.json``."""

    dim: int
    n_layers: int
    head_dim: int
    hidden_dim: int
    n_heads: int
    n_kv_heads: int
    rope_theta: float
    norm_eps: float
    vocab_size: int
    tied_embeddings: bool
    max_position_embeddings: int
    ragged_attention: None
    nope: str
    softmax_tanh_gating: None
    llama_4_scaling: None
    q_lora_rank: None
    qk_rope_head_dim: None
    qk_nope_head_dim: None
    kv_lora_rank: None
    v_head_dim: None
    ssmax_scaling: bool
    lerope: bool
    dsa: NemoChonkDsaParams
    yarn: None
    kv_sharing: None
    moe: NemoChonkMoeParams
    vision_encoder: NemoChonkVisionParams
    mtp: NemoChonkMtpParams
    hybrid_layer_pattern: str
    layer_naming_convention: str
    ffn_type: str
    squared_relu_tanh_clamp_scale: float
    unemb_logits_in_fp32: bool
    gdp: NemoChonkGdpParams
    residual: NemoChonkResidualParams
    quantization: NotRequired[NemoChonkQuantizationParams]
    converted: NemoChonkConvertedParams


class NemoChonkQuantizationConfig(TypedDict):
    """``quantization_config`` block of the translated ``config.json``.

    ``quant_method`` makes the checkpoint loader ask the state-dict adapter for the checkpoint's own tensors,
    which the adapter unpacks to the model dtype.
    """

    quant_method: Literal["mxfp4"]
    quantized_modules: Literal["routed_experts"]


class NemoChonkConfigDict(TypedDict):
    """The translated ``config.json``."""

    architectures: list[str]
    model_type: str
    dtype: str
    tie_word_embeddings: bool
    image_token_id: int
    vision_config: Nemotron4VisionConfigDict
    projector_hidden_act: str
    projector_norm_eps: float
    multimodal_projector_bias: bool
    spatial_merge_size: int
    text_config: Nemotron4TextConfigDict
    quantization_config: NemoChonkQuantizationConfig
    fp8_indexer: bool
    fp8_kv_cache: bool
    mxfp8_projections: bool


# Top-level fields that must hold exactly this value. ``rope_theta`` is not read: ``nope`` turns the rotary
# encoding off in every layer.
_REQUIRED: dict[str, ParamsScalar] = {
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
    "yarn": None,
    "kv_sharing": None,
    "tied_embeddings": False,
    "layer_naming_convention": "megatron",
    "ffn_type": "squared_relu",
    "unemb_logits_in_fp32": True,
}
_REQUIRED_MOE: dict[str, ParamsScalar] = {
    "expert_parallel": 1,
    "expert_model_parallel": 1,
    "route_every_n": 1,
    "first_k_dense_replace": 0,
    "num_expert_groups": 1,
    "num_expert_groups_per_tok": 1,
    "num_shared_experts": 1,
    "expert_latent_rms_norm": True,
    "shortcut_moe_pos1": True,
    "experts_fake_quant": "mxfp4",
    "renorm_strategy": "NORMALIZED_SIGMOID",
    "use_load_balancing_bias": True,
}
# The base tower always norms the patch features and merges them before the projector.
_REQUIRED_VISION: dict[str, ParamsScalar] = {"mm_projector_id": "patch_merge", "add_pre_mm_projector_layer_norm": True}
_REQUIRED_DSA: dict[str, ParamsScalar] = {"rope_head_dim": 0, "match_nope": True, "ssmax_scaling": False}
# The one ``quantization`` block this implementation knows: OCP MXFP8 weights and inputs.
_REQUIRED_QUANTIZATION: dict[str, ParamsScalar] = {
    "qformat_weight": "fp8_e4m3",
    "qscheme_weight": "BLOCK",
    "block_size_out": 1,
    "block_size_in": 32,
    "use_ue8m0_for_qscales": True,
    "qformat_act": "fp8_e4m3",
    "qscheme_act": "BLOCK",
    "qdynamic_act": True,
    "quantize_attn_projections": True,
    "quantize_indexer_q_projection": True,
    "quantize_kv_a": False,
}
_REQUIRED_MTP: dict[str, ParamsScalar] = {
    "n_layers": 1,
    "ragged_attention": None,
    "target_activation_layers": "-1",
    "norm_strategy": "megatron",
    "dspark": None,
    "is_moe": True,
    "nope": "nope",
}


def _require(block: str, values: dict[str, ParamsScalar], required: dict[str, ParamsScalar]) -> None:
    """Raise unless every field of ``required`` is present in ``values`` with the required value."""
    for name, value in required.items():
        if name not in values:
            raise ValueError(f"NemoChonk params.json has no {block}{name}")
        if values[name] != value or type(values[name]) is not type(value):
            raise NotImplementedError(
                f"NemoChonk supports {block}{name}={value!r} only, the checkpoint has {values[name]!r}"
            )


def _reject_unknown(block: str, values: dict[str, ParamsScalar], known: frozenset[str]) -> None:
    """Raise if ``values`` has a field that this translation does not read."""
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"Unknown NemoChonk params.json fields {block}{unknown}")


def layer_types_from_pattern(pattern: str) -> list[LayerType]:
    """Translate ``hybrid_layer_pattern`` into the layer types of the Nemotron Shortcut configuration.

    Each character is a sublayer: ``M`` a gated delta product mixer, ``*`` an attention, ``-`` an MLP and ``E``
    a shortcut MoE, which belongs to the mixer before it.

    Args:
        pattern: The checkpoint's ``hybrid_layer_pattern``.

    Returns:
        One layer type per mixer without an MoE, per MLP and per mixer with its MoE, in order.

    Raises:
        NotImplementedError: If an attention has no MoE, or an MoE does not follow a mixer.
    """
    layer_types: list[LayerType] = []
    index = 0
    while index < len(pattern):
        symbol, follower = pattern[index], pattern[index + 1 : index + 2]
        if symbol in "M*" and follower == "E":
            layer_types.append("shortcut_moe_gdp" if symbol == "M" else "shortcut_moe_attn")
            index += 2
        elif symbol == "M":
            layer_types.append("linear_attention")
            index += 1
        elif symbol == "-":
            layer_types.append("mlp")
            index += 1
        else:
            raise NotImplementedError(
                f"NemoChonk hybrid_layer_pattern has {symbol!r} at sublayer {index}, which is not a mixer with or "
                "without an MoE, or an MLP"
            )
    return layer_types


def sublayer_indices(layer_types: list[LayerType]) -> list[int]:
    """Return, for every layer, the sublayer index its checkpoint tensors are stored under.

    A shortcut-MoE layer spans two sublayers and keeps all its tensors under the first, the mixer's.

    Args:
        layer_types: Layer types of the text configuration.

    Returns:
        One index into ``hybrid_layer_pattern`` per layer.
    """
    indices, index = [], 0
    for layer_type in layer_types:
        indices.append(index)
        index += 2 if layer_type.startswith("shortcut_moe") else 1
    return indices


def _index_fields(dsa: NemoChonkDsaParams, block: str) -> tuple[int, int, int, float]:
    """Validate a ``dsa`` block and return ``(topk, heads, head_dim, norm_eps)``."""
    _reject_unknown(block, dsa, frozenset(NemoChonkDsaParams.__annotations__))
    _require(block, dsa, _REQUIRED_DSA)
    if not dsa.get("fp8_indexer", True) and "fp8_indexer" in dsa:
        raise NotImplementedError(f"NemoChonk supports {block}fp8_indexer=True only")
    return dsa["topk"], dsa["n_heads"], dsa["head_dim"], dsa["norm_eps"]


def config_dict_from_params(params: NemoChonkParams) -> NemoChonkConfigDict:
    """Translate the released ``params.json`` into the ``config.json`` that ``NemoChonkConfig`` reads.

    Args:
        params: Contents of ``params.json``.

    Returns:
        Configuration with the Nemotron Shortcut ``text_config`` fields and the ``vision_encoder`` block as the
        Nemotron Shortcut ``vision_config`` and projector settings. ``fp8_indexer`` and ``fp8_kv_cache`` are carried
        over as read, and ``mxfp8_projections`` says whether ``params.json`` has a ``quantization`` block; they name
        the precision the checkpoint is served at, and this implementation selects keys, attends and projects in the
        model dtype with the stored BF16 weights.

    Raises:
        ValueError: If a field is unknown, a required field is missing, or two fields contradict each other.
        KeyError: If a mapped field is missing.
        NotImplementedError: If a field holds a value this implementation does not run.
    """
    _reject_unknown("", params, frozenset(NemoChonkParams.__annotations__))
    _require("", params, _REQUIRED)
    moe, gdp, mtp, dsa = params["moe"], params["gdp"], params["mtp"], params["dsa"]
    wide = params["residual"]["wide_residual"]
    _reject_unknown("moe.", moe, frozenset(NemoChonkMoeParams.__annotations__))
    _require("moe.", moe, _REQUIRED_MOE)
    _reject_unknown("mtp.", mtp, frozenset(NemoChonkMtpParams.__annotations__))
    _require("mtp.", mtp, _REQUIRED_MTP)
    _reject_unknown("gdp.", gdp, frozenset(NemoChonkGdpParams.__annotations__))
    _require("gdp.", gdp, {"output_gate": "mamba2"})
    _require("gdp.decay.", gdp["decay"], {"activation": "softplus"})
    _reject_unknown("residual.", params["residual"], frozenset(NemoChonkResidualParams.__annotations__))
    _require("residual.", params["residual"], {"residual_discount": None})
    _reject_unknown("residual.wide_residual.", wide, frozenset(NemoChonkWideResidualParams.__annotations__))
    _require("residual.wide_residual.", wide, {"wide_embedding": False})
    vision = params["vision_encoder"]
    _reject_unknown("vision_encoder.", vision, frozenset(NemoChonkVisionParams.__annotations__))
    _require("vision_encoder.", vision, _REQUIRED_VISION)
    _reject_unknown("converted.", params["converted"], frozenset(NemoChonkConvertedParams.__annotations__))
    _require("converted.", params["converted"], {"PackMxfp4RoutedExperts": True})
    quantization = params.get("quantization")
    if quantization is not None:
        _reject_unknown("quantization.", quantization, frozenset(NemoChonkQuantizationParams.__annotations__))
        _require("quantization.", quantization, _REQUIRED_QUANTIZATION)

    pattern = params["hybrid_layer_pattern"]
    if params["n_layers"] != len(pattern):
        raise ValueError(f"NemoChonk n_layers={params['n_layers']} but hybrid_layer_pattern has {len(pattern)}")
    index = _index_fields(dsa, "dsa.")
    if _index_fields(mtp["dsa"], "mtp.dsa.") != index or mtp["dsa"].get("sharing") is not None:
        raise NotImplementedError("NemoChonk needs the prediction head's indexer to equal the decoder's, unshared")
    # Every attention has its own indexer: "full" on the attention sublayers, "off" on every other one.
    sharing = (dsa.get("sharing") or ",".join("full" if s == "*" else "off" for s in pattern)).split(",")
    if sharing != ["full" if symbol == "*" else "off" for symbol in pattern]:
        raise NotImplementedError("NemoChonk supports dsa.sharing='full' on every attention sublayer only")
    _reject_unknown("gdp.decay.", gdp["decay"], frozenset(NemoChonkGdpDecayParams.__annotations__))
    # Without a lower bound the log decay is not clamped.
    lower_bound = gdp["decay"]["lower_bound"]
    if lower_bound is not None and lower_bound >= 0:
        raise ValueError(f"NemoChonk gdp.decay.lower_bound must be negative or null, got {lower_bound}")

    text_config: Nemotron4TextConfigDict = {
        "model_type": "nemotron4_text",
        "vocab_size": params["vocab_size"],
        "hidden_size": params["dim"],
        "layer_types": layer_types_from_pattern(pattern),
        "max_position_embeddings": params["max_position_embeddings"],
        "tie_word_embeddings": False,
        "rms_norm_eps": params["norm_eps"],
        "residual_in_fp32": False,
        "num_attention_heads": params["n_heads"],
        "num_key_value_heads": params["n_kv_heads"],
        "head_dim": params["head_dim"],
        "index_topk": index[0],
        "index_num_heads": index[1],
        "index_head_dim": index[2],
        "index_norm_eps": index[3],
        "intermediate_size": params["hidden_dim"],
        "mlp_hidden_act": "relu2",
        "activation_clamp_value": params["squared_relu_tanh_clamp_scale"],
        "gdp_num_heads": gdp["n_v_heads"],
        "gdp_head_dim": gdp["v_head_dim"],
        "gdp_key_head_dim": gdp["qk_head_dim"],
        "gdp_num_groups": gdp["n_qk_heads"],
        "gdp_num_householder": gdp["num_householder"],
        # The reference implementation of this checkpoint gives the kernel FP32 update gates.
        "gdp_fp32_update_gate": True,
        "gdp_conv_kernel": gdp["conv_kernel_size"],
        "gdp_norm_eps": params["norm_eps"],
        "gdp_g_clamp_value": None if lower_bound is None else -lower_bound,
        "n_routed_experts": moe["num_experts"],
        "num_experts_per_tok": moe["num_experts_per_tok"],
        "moe_intermediate_size": moe["expert_hidden_dim"],
        "moe_shared_expert_intermediate_size": moe["expert_hidden_dim"],
        "moe_latent_size": moe["expert_latent_dim"],
        "moe_use_norm_before_up_proj": True,
        "routed_scaling_factor": moe["routed_scale"],
        "moe_shortcut_post_norm": False,
        "moe_router_bias_space": moe["router_bias_space"],
        # Without ``mtp.shortcut_moe`` the block of the prediction head has no shortcut and no shortcut norm.
        "moe_shortcut_disable_mtp": not mtp.get("shortcut_moe", False),
        "wide_residual_num_streams": wide["num_residuals"],
        "wide_residual_learned_retention": True,
        "wide_residual_retention_init": wide["retention"]["init"],
        "wide_residual_retention_max_forget": wide["retention"]["max_forget"],
        "wide_residual_streamwise_sigmoid_init_scale": wide["write_init_scale"],
        "num_nextn_predict_layers": mtp["depth"],
        "mtp_use_repeated_layer": True,
    }
    return {
        "architectures": ["NemoChonkForCausalLM"],
        "model_type": "nemochonk",
        "dtype": "bfloat16",
        "tie_word_embeddings": False,
        "image_token_id": vision["image_token_id"],
        # The Pixtral tower of the reference: gated SiLU MLP, norm epsilon 1e-5, an axial rotary embedding.
        "vision_config": {
            "model_type": "pixtral",
            "hidden_size": vision["hidden_size"],
            "intermediate_size": vision["intermediate_size"],
            "num_hidden_layers": vision["num_hidden_layers"],
            "num_attention_heads": vision["num_attention_heads"],
            "num_channels": vision["num_channels"],
            "image_size": vision["image_size"],
            "patch_size": vision["patch_size"],
            "hidden_act": "silu",
            "rope_parameters": {"rope_type": "axial", "rope_theta": vision["rope_theta"]},
        },
        "projector_hidden_act": "gelu_pytorch_tanh" if vision["projector_gelu_tanh_approximate"] else "gelu",
        # The reference gives the norm before the projector the epsilon of the text norms.
        "projector_norm_eps": params["norm_eps"],
        "multimodal_projector_bias": vision["adapter_bias"],
        "spatial_merge_size": vision["spatial_merge_size"],
        "text_config": text_config,
        "quantization_config": {"quant_method": "mxfp4", "quantized_modules": "routed_experts"},
        "fp8_indexer": dsa.get("fp8_indexer", True),
        "fp8_kv_cache": dsa.get("fp8_kv_cache", False),
        "mxfp8_projections": quantization is not None,
    }


def config_json_from_release(params_file: Path) -> str:
    """Build the ``config.json`` text of the released checkpoint that ``params_file`` belongs to.

    Config loading calls this for a checkpoint that has ``params.json`` and no ``config.json``. Other models
    released in Mistral's layout have a ``params.json`` too, so one that is not NemoChonk's is rejected here.

    Args:
        params_file: The ``params.json`` of the checkpoint.

    Returns:
        ``config_dict_from_params`` of the file, as JSON.

    Raises:
        ValueError: If the file is not the ``params.json`` of a NemoChonk checkpoint.
    """
    params = json.loads(params_file.read_text())
    if "hybrid_layer_pattern" not in params or "gdp" not in params:
        raise ValueError(
            f"{params_file} is not the params.json of a NemoChonk checkpoint (it has no hybrid_layer_pattern "
            "and gdp). A checkpoint with params.json and no config.json loads only if it is NemoChonk."
        )
    return json.dumps(config_dict_from_params(params), indent=2)


@strict
class NemoChonkConfig(Nemotron4Config):
    """Checkpoint configuration of NemoChonk (``model_type: nemochonk``), as ``config_dict_from_params`` writes it.

    The text decoder is the Nemotron Shortcut decoder with the multi-head indexer. ``quantization_config`` names the
    packed MXFP4 routed experts of the released weights. ``fp8_indexer``, ``fp8_kv_cache`` and
    ``mxfp8_projections`` record the precision the checkpoint is served at; this implementation runs all three
    in the model dtype.
    """

    model_type = "nemochonk"

    # No class attribute: a save of unpacked weights deletes the field from the instance, and the next save
    # must not find it again on the class.
    quantization_config: NemoChonkQuantizationConfig | None = field(default_factory=lambda: None)
    fp8_indexer: bool = True
    fp8_kv_cache: bool = False
    mxfp8_projections: bool = False

    def require_supported(self) -> None:
        """Reject what this implementation does not run; the model constructor calls it.

        Raises:
            NotImplementedError: If the text decoder has no multi-head indexer, or a setting of Nemotron Shortcut is
                not implemented.
        """
        super().require_supported()
        if self.text_config.index_num_heads is None:
            raise NotImplementedError(
                "NemoChonk needs text_config.index_num_heads: its attention uses the multi-head indexer"
            )
