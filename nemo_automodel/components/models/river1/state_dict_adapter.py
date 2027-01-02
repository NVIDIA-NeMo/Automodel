# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Map River-1 checkpoint tensors to native module storage.

Architecture reference (modeling_river1.py and model.safetensors.index.json)
https://huggingface.co/riverai-org/River-1-Base/tree/ddbd2d063c14c2d8f905eba3088f02e3214776cc
River-1 Open Model License Agreement, Copyright © River AI Inc.
"""

import re

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard

from nemo_automodel.components.checkpoint.state_dict_adapter import StateDictAdapter
from nemo_automodel.components.models.common import BackendConfig

from .config import River1Config

# Native suffix, checkpoint suffix, and whether the matrix changes axis order.
_RULES = (
    ("mlp.moe.gate.router", "mlp.router", False),
    ("mlp.moe.gate.router_bias", "mlp.router_bias", False),
    ("mlp.moe.fc1_latent_proj.0.weight", "mlp.w_latent_down", True),
    ("mlp.moe.fc1_latent_proj.1.weight", "mlp.latent_norm.weight", False),
    ("mlp.moe.fc2_latent_proj.weight", "mlp.w_latent_up", True),
    ("mlp.moe.experts.down_projs", "mlp.expert_mlp.w_down", False),
    ("engram.table.weight", "engram.table", False),
)
_ATTENTION_LINEAR_RULES = tuple((f"attn.{role}_proj.weight", f"attn.w_{role}", True) for role in "qkvoc")
_FUSED = "mlp.moe.experts.gate_and_up_projs"
_GATE = "mlp.expert_mlp.w_gate"
_UP = "mlp.expert_mlp.w_up"
_SHARED_NATIVE = re.compile(r"(layers\.\d+\.)mlp\.moe\.shared_experts\.(gate|up|down)_proj\.weight")
_SHARED_HF = re.compile(r"(layers\.\d+\.)shared\.(\d+)\.w_(gate|up|down)")


def _rename(key: str, rules: tuple[tuple[str, str, bool], ...], *, to_hf: bool) -> tuple[str, bool]:
    for native, checkpoint, transpose in rules:
        source, target = (native, checkpoint) if to_hf else (checkpoint, native)
        if key.endswith("." + source):
            return key.removesuffix(source) + target, transpose
    return key, False


def _split_experts(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(tensor, DTensor):
        return tensor.chunk(2, dim=-1)
    if any(p.is_shard(tensor.ndim - 1) for p in tensor.placements):
        raise ValueError("River-1 requires a complete gate/up axis on each rank")
    # A DTensor split may redistribute shards. Expose the local slices with the original mesh instead.
    shape = torch.Size((*tensor.shape[:-1], tensor.shape[-1] // 2))
    return tuple(
        DTensor.from_local(view, tensor.device_mesh, tensor.placements, shape=shape, stride=tensor.stride())
        for view in tensor.to_local().chunk(2, dim=-1)
    )


def _join_experts(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    local_gate = gate.to_local() if isinstance(gate, DTensor) else gate
    local_up = up.to_local() if isinstance(up, DTensor) else up
    # Direct DCP destinations are adjacent columns of the same allocation. Recover that view without a copy.
    if (
        local_gate.untyped_storage() is local_up.untyped_storage()
        and local_gate.shape == local_up.shape
        and local_gate.stride() == local_up.stride()
        and local_up.storage_offset() == local_gate.storage_offset() + local_gate.shape[-1] * local_gate.stride(-1)
    ):
        fused = local_gate.as_strided((*local_gate.shape[:-1], 2 * local_gate.shape[-1]), local_gate.stride())
        if isinstance(gate, DTensor):
            shape = torch.Size((*gate.shape[:-1], 2 * gate.shape[-1]))
            return DTensor.from_local(fused, gate.device_mesh, gate.placements, shape=shape, stride=gate.stride())
        return fused
    # Independent HF weights, e.g. when importing an in-memory state dictionary.
    return torch.cat((gate, up), dim=-1)


def _shared_axis(projection: str) -> int:
    return 1 if projection == "down" else 0


def _shards_axis(tensor: torch.Tensor, axis: int) -> bool:
    """Whether a tensor of shape [out, in] is a DTensor sharded along ``axis``."""
    return isinstance(tensor, DTensor) and any(p.is_shard(axis) for p in tensor.placements)


def _split_shared(tensor: torch.Tensor, count: int, axis: int) -> list[torch.Tensor]:
    """Split a merged shared-expert projection into per-expert checkpoint matrices.

    Args:
        tensor: Tensor of shape [out, in] that concatenates ``count`` experts along ``axis``.
            A DTensor has that global shape and may be sharded along either axis.
        count: Number of shared experts.
        axis: Concatenation axis, 0 for gate and up and 1 for down.

    Returns:
        One tensor of shape [in, out] per expert. Views alias ``tensor`` unless it is sharded
        along ``axis``; those alias a copy resharded along the other axis.
    """
    if _shards_axis(tensor, axis):
        # Moving the shards to the other axis keeps each rank's temporary at one shard.
        tensor = tensor.redistribute(placements=[Shard(1 - axis) if p.is_shard(axis) else p for p in tensor.placements])
    return [part.T for part in tensor.chunk(count, dim=axis)]


@torch.no_grad()
def _join_shared(parts: list[torch.Tensor], axis: int, destination: torch.Tensor | None) -> torch.Tensor:
    """Merge per-expert checkpoint matrices into one shared-expert projection.

    Args:
        parts: One tensor of shape [in, out] per expert, in expert order. DTensors are
            sharded along the axis that is not concatenated.
        axis: Concatenation axis of the native [out, in] layout.
        destination: Native tensor of shape [out, in] that ``parts`` were split from for a
            DCP load, or None for independently supplied weights.

    Returns:
        Tensor of shape [out, in]. A given destination is filled in place and returned.
    """
    if destination is None:
        return torch.cat([part.T for part in parts], dim=axis)
    if _shards_axis(destination, axis):
        merged = torch.cat([part.T for part in parts], dim=axis)
        destination.copy_(merged.redistribute(placements=destination.placements))
    return destination


class River1StateDictAdapter(StateDictAdapter):
    """Translate River-1 weights between native modules and the Hugging Face checkpoint.

    Args:
        config: River-1 model configuration.
        backend: Expert and dispatcher configuration used to determine whether model storage
            can serve directly as the checkpoint read destination.
    """

    def __init__(self, config: River1Config, backend: BackendConfig):
        self._rules = _RULES + _ATTENTION_LINEAR_RULES if config.use_lora_projections else _RULES
        self._num_shared = config.num_shared_experts
        # Native shared-expert storage that the next from_hf completes after a DCP load.
        self._shared_destinations: dict[str, torch.Tensor] = {}
        # Native GroupedExperts and DeepEP return their existing tensors. TE can stack
        # individual GroupedLinear parameters in state_dict(), allocating a separate copy.
        self._supports_low_memory_dcp_load = backend.dispatcher == "torch" or (
            backend.dispatcher != "mok" and backend.experts in ("gmm", "torch_mm", "torch_mm_mxfp8")
        )

    def convert_single_tensor_to_hf(self, fqn: str, tensor: torch.Tensor, **kwargs) -> list[tuple[str, torch.Tensor]]:
        """Expose a native tensor in the released checkpoint layout.

        Args:
            fqn: Fully qualified native parameter or buffer name.
            tensor: Native tensor, possibly sharded across a device mesh.
            **kwargs: Additional options from the checkpoint writer.

        Returns:
            Checkpoint names paired with tensor views. A fused expert matrix produces two views
            and a merged shared-expert matrix one per expert.
        """
        if fqn == "model.embed_tokens.weight":
            return [("token_embed", tensor)]
        if fqn == "lm_head.weight":
            return [("output_proj", tensor.T)]
        name = fqn.removeprefix("model.")
        if name.endswith("." + _FUSED):
            prefix = name.removesuffix(_FUSED)
            gate, up = _split_experts(tensor)
            return [(prefix + _GATE, gate), (prefix + _UP, up)]
        if shared := _SHARED_NATIVE.fullmatch(name):
            prefix, projection = shared.groups()
            parts = _split_shared(tensor, self._num_shared, _shared_axis(projection))
            return [(f"{prefix}shared.{i}.w_{projection}", part) for i, part in enumerate(parts)]
        name, transpose = _rename(name, self._rules, to_hf=True)
        return [(name, tensor.T if transpose else tensor)]

    def to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        exclude_key_regex: str | None = None,
        for_checkpoint_load: bool = False,
        **kwargs: bool | DeviceMesh | None,
    ) -> dict[str, torch.Tensor]:
        """Expose the checkpoint destinations that DCP can fill in place.

        Args:
            state_dict: Native model state containing the storage to read or write.
            exclude_key_regex: Optional pattern matching native names to omit.
            for_checkpoint_load: Remember the shared-expert storage so that the next
                ``from_hf`` completes it in place.
            **kwargs: Additional checkpoint conversion options.

        Returns:
            HF parameter names mapped to views with their checkpoint shapes and placements.
            Shared-expert matrices sharded along their concatenation axis are resharded copies.
        """
        if for_checkpoint_load:
            self._shared_destinations = {
                key: tensor
                for key, tensor in state_dict.items()
                if _SHARED_NATIVE.fullmatch(key.removeprefix("model."))
            }
        return {
            hf_key: value
            for key, tensor in state_dict.items()
            if not (exclude_key_regex and re.match(exclude_key_regex, key))
            for hf_key, value in self.convert_single_tensor_to_hf(key, tensor)
        }

    def from_hf(
        self, hf_state_dict: dict[str, torch.Tensor], device_mesh: DeviceMesh | None = None, **kwargs
    ) -> dict[str, torch.Tensor]:
        """Restore native names and orientations after checkpoint loading.

        Args:
            hf_state_dict: Released checkpoint tensors or populated DCP destination views.
            device_mesh: Optional mesh supplied by the loader. Sharded inputs carry their own placements.
            **kwargs: Additional options from the checkpoint loader.

        Returns:
            Native weights. Adjacent gate and up views reuse their fused storage, while independently
            supplied HF expert weights are concatenated in gate/up order. Shared experts are
            concatenated in expert order, in place after ``to_hf(for_checkpoint_load=True)``.
        """
        destinations, self._shared_destinations = self._shared_destinations, {}
        result = {}
        for key, tensor in hf_state_dict.items():
            if key == "token_embed":
                result["model.embed_tokens.weight"] = tensor
            elif key == "output_proj":
                result["lm_head.weight"] = tensor.T
            elif key.endswith("." + _GATE):
                prefix = key.removesuffix(_GATE)
                result["model." + prefix + _FUSED] = _join_experts(tensor, hf_state_dict[prefix + _UP])
            elif key.endswith("." + _UP):
                if key.removesuffix(_UP) + _GATE not in hf_state_dict:
                    raise ValueError(f"Missing matching River-1 gate weight for {key}")
            elif shared := _SHARED_HF.fullmatch(key):
                prefix, index, projection = shared.groups()
                if index == "0":
                    parts = [hf_state_dict[f"{prefix}shared.{i}.w_{projection}"] for i in range(self._num_shared)]
                    native = f"model.{prefix}mlp.moe.shared_experts.{projection}_proj.weight"
                    result[native] = _join_shared(parts, _shared_axis(projection), destinations.get(native))
            else:
                name, transpose = _rename(key, self._rules, to_hf=False)
                prefix = "model." if name.startswith(("layers.", "embed.", "final.")) else ""
                result[prefix + name] = tensor.T if transpose else tensor
        return result
