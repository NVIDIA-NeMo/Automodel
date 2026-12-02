# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read and write Ergo checkpoints in the tensor names and layouts of the published weights."""

from __future__ import annotations

import re
from typing import Literal, TypedDict, Unpack

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from nemo_automodel.components.checkpoint.state_dict_adapter import StateDictAdapter
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.ergo.config import ErgoConfig
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.state_dict_mixin import MoESplitExpertsStateDictMixin

# Tensors outside the decoder layers: native name and published name.
_TOP_LEVEL_NAMES: tuple[tuple[str, str], ...] = (
    ("model.embed_tokens.weight", "tok_embeddings.weight"),
    ("model.norm.weight", "norm.weight"),
    ("lm_head.weight", "output.weight"),
)
# Tensors of one decoder layer: native name inside the layer, published name inside the layer, and whether the
# published matrix is [input, output], the transpose of the module's [output, input] weight.
_LAYER_NAMES: tuple[tuple[str, str, bool], ...] = (
    ("attention_norm.weight", "attention_norm.weight", False),
    ("attention.wqkv.weight", "attention.wqkv.weight", False),
    ("attention.wo.weight", "attention.wo.weight", False),
    ("attention.q_norm.weight", "attention.q_norm.weight", False),
    ("attention.k_norm.weight", "attention.k_norm.weight", False),
    ("post_attention_norm.weight", "post_attention_norm.weight", False),
    ("post_attention_residual.scale", "post_attention_residual.scale", False),
    ("ffn_norm.weight", "ffn_norm.weight", False),
    ("post_ffn_norm.weight", "post_ffn_norm.weight", False),
    ("post_ffn_residual.scale", "post_ffn_residual.scale", False),
    ("feed_forward.up.weight", "feed_forward.up.weight", False),
    ("feed_forward.down.weight", "feed_forward.down.weight", False),
    ("feed_forward.gate.weight", "feed_forward.gate_kernel", True),
    ("feed_forward.gate.e_score_correction_bias", "feed_forward.router_bias", False),
    ("feed_forward.experts.gate_and_up_projs", "feed_forward.up_proj", False),
    ("feed_forward.experts.down_projs", "feed_forward.down_proj", False),
    ("feed_forward.experts.output_transform.scale", "feed_forward.expert_output_norm.scale", False),
    ("feed_forward.shared.up.weight", "feed_forward.shared_up_proj", True),
    ("feed_forward.shared.down.weight", "feed_forward.shared_down_proj", True),
    ("feed_forward.shared_norm.weight", "feed_forward.shared_expert_output_norm.scale", False),
)
_PUBLISHED_TOP_LEVEL = dict(_TOP_LEVEL_NAMES)
_NATIVE_TOP_LEVEL = {published: native for native, published in _TOP_LEVEL_NAMES}
_PUBLISHED_LAYER = {native: (published, transposed) for native, published, transposed in _LAYER_NAMES}
_NATIVE_LAYER = {published: (native, transposed) for native, published, transposed in _LAYER_NAMES}
_NATIVE_LAYER_TENSOR = re.compile(r"model\.(?P<layer>layers\.\d+\.)(?P<leaf>.+)")
_PUBLISHED_LAYER_TENSOR = re.compile(r"(?P<layer>layers\.\d+\.)(?P<leaf>.+)")
# Routed-expert tensors of the MXFP4 release, which replace ``up_proj`` and ``down_proj`` of ``_LAYER_NAMES``
# when the experts are stored packed: native name inside the layer, published name inside the layer, and the
# dtype of the native parameter. Codes are [experts, output, input // 2], two E2M1 values per byte with the even
# input column in the low nibble. Scales are [experts, output, input // 32], the biased exponent of one
# power-of-two scale per 32 input columns. The files hold both as U8.
_PACKED_EXPERT_NAMES: tuple[tuple[str, str, torch.dtype], ...] = (
    ("feed_forward.experts.gate_and_up_projs_packed", "feed_forward.up_proj", torch.int8),
    ("feed_forward.experts.gate_and_up_projs_scales", "feed_forward.up_proj_scale", torch.float8_e8m0fnu),
    ("feed_forward.experts.down_projs_packed", "feed_forward.down_proj", torch.int8),
    ("feed_forward.experts.down_projs_scales", "feed_forward.down_proj_scale", torch.float8_e8m0fnu),
)
_PUBLISHED_PACKED = {native: published for native, published, _ in _PACKED_EXPERT_NAMES}
_NATIVE_PACKED = {published: (native, dtype) for native, published, dtype in _PACKED_EXPERT_NAMES}

ExpertStorageFormat = Literal["bf16", "mxfp4"]


class ErgoConversionOptions(TypedDict, total=False):
    """Options the checkpoint code passes to ``to_hf``.

    Attributes:
        exclude_key_regex: Checkpoint names matching this pattern are left out.
        quantization: Whether the result is read from a base checkpoint that declares a quantization method. Its
            routed experts are packed, so they load into packed experts only.
        device_mesh: Expert-parallel mesh of the model, unused because tensors keep their own placements.
        for_checkpoint_load: Whether the result is the set of destinations a checkpoint read fills.
        v4_compatible: Write expert LoRA weights in the per-expert layout.
        legacy_paramwrapper_layout: Write fused expert LoRA weights in the layout of peft before 0.19.1.
    """

    exclude_key_regex: str
    quantization: bool
    device_mesh: DeviceMesh | None
    for_checkpoint_load: bool
    v4_compatible: bool
    legacy_paramwrapper_layout: bool


def _published_name(fqn: str) -> tuple[str, bool] | None:
    """Map a native base-weight name to its published name.

    Args:
        fqn: Native state-dict name.

    Returns:
        The published name and whether the published matrix is the transpose of the native one, or ``None`` when
        ``fqn`` is not a base weight of the model, such as a LoRA weight.
    """
    if fqn in _PUBLISHED_TOP_LEVEL:
        return _PUBLISHED_TOP_LEVEL[fqn], False
    match = _NATIVE_LAYER_TENSOR.fullmatch(fqn)
    if match is None or match["leaf"] not in _PUBLISHED_LAYER:
        return None
    leaf, transposed = _PUBLISHED_LAYER[match["leaf"]]
    return match["layer"] + leaf, transposed


def _native_name(key: str) -> tuple[str, bool] | None:
    """Map a published tensor name to its native name; the inverse of ``_published_name``.

    Args:
        key: Checkpoint tensor name.

    Returns:
        The native state-dict name and whether the published matrix is the transpose of the native one, or
        ``None`` when ``key`` is not a published base weight.
    """
    if key in _NATIVE_TOP_LEVEL:
        return _NATIVE_TOP_LEVEL[key], False
    match = _PUBLISHED_LAYER_TENSOR.fullmatch(key)
    if match is None or match["leaf"] not in _NATIVE_LAYER:
        return None
    leaf, transposed = _NATIVE_LAYER[match["leaf"]]
    return "model." + match["layer"] + leaf, transposed


def _published_packed_name(fqn: str) -> str | None:
    """Map the native name of a packed routed-expert tensor to its published name.

    Args:
        fqn: Native state-dict name.

    Returns:
        The published name, or ``None`` when ``fqn`` is not a packed routed-expert tensor.
    """
    match = _NATIVE_LAYER_TENSOR.fullmatch(fqn)
    if match is None or match["leaf"] not in _PUBLISHED_PACKED:
        return None
    return match["layer"] + _PUBLISHED_PACKED[match["leaf"]]


def _native_packed_name(key: str) -> tuple[str, torch.dtype] | None:
    """Map the published name of a packed routed-expert tensor to its native name and dtype.

    Args:
        key: Checkpoint tensor name.

    Returns:
        The native state-dict name and the dtype of that parameter, or ``None`` when ``key`` is not a packed
        routed-expert tensor of the MXFP4 release.
    """
    match = _PUBLISHED_LAYER_TENSOR.fullmatch(key)
    if match is None or match["leaf"] not in _NATIVE_PACKED:
        return None
    leaf, dtype = _NATIVE_PACKED[match["leaf"]]
    return "model." + match["layer"] + leaf, dtype


def _reinterpret_bytes(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """View a tensor of one-byte elements in another one-byte dtype; no value is converted.

    Args:
        tensor: Tensor of arbitrary shape whose dtype has one byte per element (uint8, int8 or
            float8_e8m0fnu), optionally a DTensor.
        dtype: One-byte dtype of the result.

    Returns:
        A view of the same bytes with the shape of ``tensor``, so a write to either is seen by both. A DTensor
        gives a DTensor on the same mesh with the same placements and the same local rows.
    """
    if isinstance(tensor, DTensor):
        return DTensor.from_local(
            tensor.to_local().view(dtype),
            tensor.device_mesh,
            tensor.placements,
            shape=tensor.shape,
            stride=tensor.stride(),
        )
    return tensor.view(dtype)


class ErgoStateDictAdapter(MoESplitExpertsStateDictMixin, StateDictAdapter):
    """Rename between the native module names and the names of the published Ergo weights.

    The published weights load as downloaded and checkpoints are written under the same names. No tensor is
    copied or cast. Three matrices are published as [input, output] and are exchanged as transposed views of the
    module weights: the router ``gate_kernel`` and the shared expert's ``shared_up_proj`` and
    ``shared_down_proj``. The expert projections ``up_proj`` [experts, hidden, expert_hidden] and ``down_proj``
    [experts, expert_hidden, hidden] have the layout of the grouped expert parameters and are exchanged whole,
    so a rank that holds a shard of the experts reads and writes only its own rows. Expert LoRA weights keep the
    shared expert LoRA layouts, and other names pass through unchanged.

    With ``expert_storage_format`` ``"mxfp4"`` the routed experts are the packed parameters of
    ``MXFP4ExpertStorageMixin`` and are exchanged in the layout of the MXFP4 release instead: ``up_proj`` and
    ``down_proj`` hold the U8 codes [experts, output, input // 2], and ``up_proj_scale`` and ``down_proj_scale``
    the U8 block scales [experts, output, input // 32]. They are the bytes of the int8 codes and
    float8_e8m0fnu scales of the module, exchanged whole as byte views. Every other tensor of that release is
    exchanged as for floating-point experts.
    """

    _supports_low_memory_dcp_load = True

    def __init__(self, config: ErgoConfig, moe_config: MoEConfig, backend: BackendConfig, dtype: torch.dtype) -> None:
        self.config = config
        self.moe_config = moe_config
        self.backend = backend
        self.dtype = dtype
        self._uses_model_prefix = True
        self.expert_storage_format: ExpertStorageFormat = "bf16"

    @property
    def _expert_path_segment(self) -> str:
        return "feed_forward.experts"

    def set_expert_storage_format(self, storage_format: ExpertStorageFormat) -> None:
        """Select the layout in which the routed-expert projections are exchanged with checkpoints.

        The packed-expert conversion calls this with ``"mxfp4"`` when the experts hold packed placeholders that
        the base checkpoint fills.

        Args:
            storage_format: ``"bf16"`` for floating-point experts, ``"mxfp4"`` for packed experts.

        Raises:
            ValueError: If the format is unknown, or ``"mxfp4"`` is selected for a checkpoint whose
                configuration does not declare MXFP4 routed experts.
        """
        if storage_format not in ("bf16", "mxfp4"):
            raise ValueError(f"Unsupported Ergo expert storage format: {storage_format!r}")
        if storage_format == "mxfp4" and self.config.quantization_config is None:
            raise ValueError(
                "Packed MXFP4 experts are filled from the MXFP4 release, whose config.json sets "
                "quantization_config.quant_method to 'mxfp4'; this configuration declares floating-point "
                "experts. Use that release, or expert_weight_format='unquantized'."
            )
        self.expert_storage_format = storage_format

    def convert_single_tensor_to_hf(
        self, fqn: str, tensor: torch.Tensor, **kwargs: Unpack[ErgoConversionOptions]
    ) -> list[tuple[str, torch.Tensor]]:
        """Rename one native tensor to its published name and layout.

        Args:
            fqn: Native state-dict name.
            tensor: Native tensor of arbitrary shape, optionally a DTensor.
            **kwargs: Conversion options; see ``ErgoConversionOptions``.

        Returns:
            Published name and tensor pairs. A base weight gives one pair whose tensor is the input or its
            transposed view; a packed routed-expert tensor gives the U8 view of its bytes. Expert LoRA weights
            give the pairs of the shared expert LoRA layouts. Any other name gives the input unchanged. Names
            matching ``exclude_key_regex`` give no pair.
        """
        packed = _published_packed_name(fqn) if self.expert_storage_format == "mxfp4" else None
        published = _published_name(fqn)
        if packed is not None:
            converted = [(packed, _reinterpret_bytes(tensor, torch.uint8))]
        elif published is not None:
            key, transposed = published
            converted = [(key, tensor.transpose(0, 1) if transposed else tensor)]
        else:
            converted = self._convert_single_merged_expert_to_hf_split_experts(fqn, tensor, **kwargs)
            if converted is None:
                converted = [(fqn, tensor)]
        exclude = kwargs.get("exclude_key_regex")
        return [(key, value) for key, value in converted if exclude is None or not re.search(exclude, key)]

    def to_hf(
        self, state_dict: dict[str, torch.Tensor], **kwargs: Unpack[ErgoConversionOptions]
    ) -> dict[str, torch.Tensor]:
        """Rename a native state dict to the published names and layouts.

        Args:
            state_dict: Native names mapped to tensors of arbitrary shape, optionally DTensors.
            **kwargs: Conversion options; see ``ErgoConversionOptions``.

        Returns:
            Published names mapped to the input tensors or views of them, so a checkpoint read that fills the
            result fills the model.

        Raises:
            ValueError: If the base checkpoint is quantized and the routed experts are stored in floating point.
        """
        if kwargs.get("quantization", False) and self.expert_storage_format != "mxfp4":
            raise ValueError(
                "This checkpoint stores its routed experts packed (quantization_config.quant_method='mxfp4'), "
                "and they are not dequantized into floating-point experts. Load it with "
                "peft.expert_weight_format: mxfp4, or use the BF16 weights."
            )
        return {
            key: value
            for fqn, tensor in state_dict.items()
            for key, value in self.convert_single_tensor_to_hf(fqn, tensor, **kwargs)
        }

    def from_hf(
        self, hf_state_dict: dict[str, torch.Tensor], device_mesh: DeviceMesh | None = None
    ) -> dict[str, torch.Tensor]:
        """Rename a state dict with published names to native names and layouts.

        Args:
            hf_state_dict: Published names mapped to tensors of arbitrary shape, optionally DTensors: the
                destinations ``to_hf`` handed to a checkpoint read, or tensors read from the files.
            device_mesh: Expert-parallel mesh, unused because tensors keep their own placements.

        Returns:
            Native names mapped to the input tensors or views of them: transposed views, and for packed routed
            experts the int8 code and float8_e8m0fnu scale views of the published bytes. Expert LoRA weights
            are recombined into their native layout.

        Raises:
            ValueError: If a packed routed-expert tensor is not stored with one byte per element.
        """
        del device_mesh
        native: dict[str, torch.Tensor] = {}
        for key, value in hf_state_dict.items():
            packed = _native_packed_name(key) if self.expert_storage_format == "mxfp4" else None
            if packed is not None:
                name, dtype = packed
                if value.dtype.itemsize != 1:
                    raise ValueError(
                        f"{key} is stored as {value.dtype}; packed MXFP4 experts are read from the U8 codes and "
                        "scales of the MXFP4 release"
                    )
                native[name] = _reinterpret_bytes(value, dtype)
                continue
            target = _native_name(key)
            if target is None:
                native[key] = value
                continue
            name, transposed = target
            native[name] = value.transpose(0, 1) if transposed else value
        native = self._recombine_lora_expert_keys(native)
        return self._convert_paramwrapper_to_native(native)
