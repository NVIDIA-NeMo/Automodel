# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read and write Ergo checkpoints in the tensor names and layouts of the published weights."""

from __future__ import annotations

import re
from typing import TypedDict, Unpack

import torch
from torch.distributed.device_mesh import DeviceMesh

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


class ErgoConversionOptions(TypedDict, total=False):
    """Options the checkpoint code passes to ``to_hf``.

    Attributes:
        exclude_key_regex: Checkpoint names matching this pattern are left out.
        quantization: Whether the base checkpoint is quantized; this adapter exchanges floating-point weights.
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


class ErgoStateDictAdapter(MoESplitExpertsStateDictMixin, StateDictAdapter):
    """Rename between the native module names and the names of the published Ergo weights.

    The published weights load as downloaded and checkpoints are written under the same names. No tensor is
    copied or cast. Three matrices are published as [input, output] and are exchanged as transposed views of the
    module weights: the router ``gate_kernel`` and the shared expert's ``shared_up_proj`` and
    ``shared_down_proj``. The expert projections ``up_proj`` [experts, hidden, expert_hidden] and ``down_proj``
    [experts, expert_hidden, hidden] have the layout of the grouped expert parameters and are exchanged whole,
    so a rank that holds a shard of the experts reads and writes only its own rows. Expert LoRA weights keep the
    shared expert LoRA layouts, and other names pass through unchanged.
    """

    _supports_low_memory_dcp_load = True

    def __init__(self, config: ErgoConfig, moe_config: MoEConfig, backend: BackendConfig, dtype: torch.dtype) -> None:
        self.config = config
        self.moe_config = moe_config
        self.backend = backend
        self.dtype = dtype
        self._uses_model_prefix = True

    @property
    def _expert_path_segment(self) -> str:
        return "feed_forward.experts"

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
            transposed view. Expert LoRA weights give the pairs of the shared expert LoRA layouts. Any other name
            gives the input unchanged. Names matching ``exclude_key_regex`` give no pair.
        """
        published = _published_name(fqn)
        if published is not None:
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
            Published names mapped to the input tensors or transposed views of them, so a checkpoint read that
            fills the result fills the model.
        """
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
            Native names mapped to the input tensors or transposed views of them. Expert LoRA weights are
            recombined into their native layout.
        """
        del device_mesh
        native: dict[str, torch.Tensor] = {}
        for key, value in hf_state_dict.items():
            target = _native_name(key)
            if target is None:
                native[key] = value
                continue
            name, transposed = target
            native[name] = value.transpose(0, 1) if transposed else value
        native = self._recombine_lora_expert_keys(native)
        return self._convert_paramwrapper_to_native(native)
