# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exchange Nemotron Shortcut weights between the native modules and the published checkpoint layout."""

from __future__ import annotations

import re
from typing import TypedDict, Unpack

import torch
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.checkpoint.state_dict_adapter import StateDictAdapter

# Published text weights and the published vision weights that the text model does not build.
TEXT_KEY_PREFIXES = ("model.language_model.", "lm_head.")
VISION_KEY_PREFIXES = ("model.vision_tower.", "model.multi_modal_projector.")
# Adapter tensors of a PEFT export: the checkpoint code names them under this prefix and places them itself.
PEFT_KEY_PREFIX = "base_model.model."

# Native names that differ from the published ones. The grouped expert parameters are [experts, input, output]
# and their published forms [experts, output, input]; the GDP decay parameters sit in the mixer's FP32 module.
_NATIVE_TO_PUBLISHED_EXPERTS = {
    ".moe.experts.gate_and_up_projs": ".moe.experts.up_proj",
    ".moe.experts.down_projs": ".moe.experts.down_proj",
}
_NATIVE_TO_PUBLISHED_DECAY = {
    ".mixer._fp32_params.A_log": ".mixer.A_log",
    ".mixer._fp32_params.dt_bias": ".mixer.dt_bias",
}
# The prediction head is a sibling of the text decoder here and a child of it in the checkpoint, where its
# attention and MoE sit in a ``block`` of their own.
MTP_KEY_PREFIX = "mtp.layers."
PUBLISHED_MTP_KEY_PREFIX = "model.language_model.mtp.layers."
_MTP_FUSION_NAMES = ("enorm", "hnorm", "eh_proj", "final_layernorm")
_PUBLISHED_TO_NATIVE_EXPERTS = {published: native for native, published in _NATIVE_TO_PUBLISHED_EXPERTS.items()}
_PUBLISHED_TO_NATIVE_DECAY = {published: native for native, published in _NATIVE_TO_PUBLISHED_DECAY.items()}


class Nemotron4ConversionOptions(TypedDict, total=False):
    """Options the checkpoint code passes to ``to_hf``.

    Attributes:
        exclude_key_regex: Checkpoint names matching this pattern are left out.
        quantization: Whether the base checkpoint declares a quantization method; unused.
        device_mesh: Expert-parallel mesh of the model, unused because tensors keep their own placements.
        for_checkpoint_load: Whether the result is the set of destinations a checkpoint read fills.
    """

    exclude_key_regex: str
    quantization: bool
    device_mesh: DeviceMesh | None
    for_checkpoint_load: bool


def _renamed(name: str, table: dict[str, str]) -> str | None:
    """Return ``name`` with its suffix replaced through ``table``, or None when no suffix of the table matches."""
    for suffix, replacement in table.items():
        if name.endswith(suffix):
            return name[: -len(suffix)] + replacement
    return None


def _native_mtp_name(key: str) -> str:
    """Return the native name of a published prediction-head tensor ``mtp.layers.<depth>.[block.]<rest>``."""
    depth, _, rest = key[len(PUBLISHED_MTP_KEY_PREFIX) :].partition(".")
    if rest.startswith("block."):
        rest = rest[len("block.") :]
    elif not rest.startswith(_MTP_FUSION_NAMES):
        raise ValueError(f"Unexpected Nemotron Shortcut checkpoint tensor {key!r}")
    return f"{MTP_KEY_PREFIX}{depth}.{rest}"


def _published_mtp_name(fqn: str) -> str:
    """Return the published name of a native prediction-head tensor ``mtp.layers.<depth>.<rest>``."""
    depth, _, rest = fqn[len(MTP_KEY_PREFIX) :].partition(".")
    block = "" if rest.startswith(_MTP_FUSION_NAMES) else "block."
    return f"{PUBLISHED_MTP_KEY_PREFIX}{depth}.{block}{rest}"


class Nemotron4StateDictAdapter(StateDictAdapter):
    """Rename between the native module names and the names of the published Nemotron Shortcut weights.

    The text weights keep their published names (``model.language_model.*`` and ``lm_head.weight``), except
    the GDP decay parameters ``mixer.A_log`` and ``mixer.dt_bias``, which the model holds in
    ``mixer._fp32_params``. Only the routed experts change layout: the checkpoint stores ``up_proj`` [experts, expert_hidden, latent] and
    ``down_proj`` [experts, latent, expert_hidden] as [experts, output, input], and the grouped expert
    parameters ``gate_and_up_projs`` and ``down_projs`` are [experts, input, output]. They are exchanged as
    views with the last two axes swapped, so no tensor is copied or cast and a rank that holds a shard of the
    experts reads and writes only its own rows. The vision tower and the multimodal projector keep their
    published names when the model holds them and are dropped by name otherwise; so are the weights of the
    multi-token prediction head, which the model holds as ``mtp.layers.*`` without the checkpoint's ``block``
    level. Any other unknown name is an error.
    """

    _supports_low_memory_dcp_load = True

    def __init__(self, keep_vision: bool = False, keep_mtp: bool = False) -> None:
        """Set which optional weights of a checkpoint are kept.

        Args:
            keep_vision: The model holds the vision tower and the projector, under their published names.
            keep_mtp: The model holds the multi-token prediction head.
        """
        self.keep_vision = keep_vision
        self.keep_mtp = keep_mtp

    def convert_single_tensor_to_hf(
        self, fqn: str, tensor: torch.Tensor, **kwargs: Unpack[Nemotron4ConversionOptions]
    ) -> list[tuple[str, torch.Tensor]]:
        """Rename one native tensor to its published name and layout.

        Args:
            fqn: Native state-dict name.
            tensor: Native tensor of arbitrary shape, optionally a DTensor. Routed-expert projections are
                [experts, input, output], sharded along axis 0 under expert parallelism.
            **kwargs: Conversion options; see ``Nemotron4ConversionOptions``.

        Returns:
            One published name and tensor pair: a routed-expert projection as the view [experts, output, input]
            of the input, any other tensor unchanged. No pair for a published name matching
            ``exclude_key_regex``.
        """
        published = _renamed(fqn, _NATIVE_TO_PUBLISHED_EXPERTS)
        key, value = (fqn, tensor) if published is None else (published, tensor.transpose(1, 2))
        key = _renamed(key, _NATIVE_TO_PUBLISHED_DECAY) or key
        if key.startswith(MTP_KEY_PREFIX):
            key = _published_mtp_name(key)
        exclude = kwargs.get("exclude_key_regex")
        return [] if exclude is not None and re.search(exclude, key) else [(key, value)]

    def to_hf(
        self, state_dict: dict[str, torch.Tensor], **kwargs: Unpack[Nemotron4ConversionOptions]
    ) -> dict[str, torch.Tensor]:
        """Rename a native state dict to the published names and layouts.

        Args:
            state_dict: Native names mapped to tensors of arbitrary shape, optionally DTensors.
            **kwargs: Conversion options; see ``Nemotron4ConversionOptions``.

        Returns:
            Published names mapped to the input tensors or views of them, so a checkpoint read that fills the
            result fills the model.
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
            hf_state_dict: Published names mapped to tensors of arbitrary shape, optionally DTensors. Routed
                expert projections are [experts, output, input].
            device_mesh: Expert-parallel mesh, unused because tensors keep their own placements.

        Returns:
            Native names mapped to the input tensors or views of them; routed-expert projections are the views
            [experts, input, output]. Vision-tower, projector and prediction-head tensors are left out unless the
            model holds them; the adapter tensors of a PEFT export keep their names.

        Raises:
            ValueError: If a name belongs neither to the text model nor to the vision weights that are dropped.
        """
        del device_mesh
        native: dict[str, torch.Tensor] = {}
        for key, value in hf_state_dict.items():
            if key.startswith(VISION_KEY_PREFIXES):
                if self.keep_vision:
                    native[key] = value
                continue
            if key.startswith(PEFT_KEY_PREFIX):
                native[key] = value
                continue
            if not key.startswith(TEXT_KEY_PREFIXES):
                raise ValueError(f"Unexpected Nemotron Shortcut checkpoint tensor {key!r}")
            if key.startswith(PUBLISHED_MTP_KEY_PREFIX):
                if not self.keep_mtp:
                    continue
                key = _native_mtp_name(key)
            name = _renamed(key, _PUBLISHED_TO_NATIVE_EXPERTS)
            if name is not None:
                native[name] = value.transpose(1, 2)
            else:
                native[_renamed(key, _PUBLISHED_TO_NATIVE_DECAY) or key] = value
        return native
