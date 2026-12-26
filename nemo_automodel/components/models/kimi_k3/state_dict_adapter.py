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

"""State-dict conversion for native Kimi K3 and its MXFP4 checkpoint."""

from __future__ import annotations

import re
from typing import Any

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from nemo_automodel.components.checkpoint.state_dict_adapter import StateDictAdapter
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.state_dict_mixin import MoESplitExpertsStateDictMixin

_HF_TO_GENERIC_EXPERT_PROJ = {
    "w1": "gate_proj",
    "w2": "down_proj",
    "w3": "up_proj",
}
_GENERIC_TO_HF_EXPERT_PROJ = {value: key for key, value in _HF_TO_GENERIC_EXPERT_PROJ.items()}
_FP32_KEY_PARTS = (
    "A_log",
    "dt_bias",
    "e_score_correction_bias",
    "q_conv1d.weight",
    "k_conv1d.weight",
    "v_conv1d.weight",
    "o_norm.weight",
)
_KDA_FP32_HOLDER = re.compile(r"(\.self_attn)\._fp32_params\.")
_KDA_FP32_OP_HOLDER = re.compile(r"(\.self_attn\.(?:q_conv1d|k_conv1d|v_conv1d|o_norm))\._fp32_params\.")
_KDA_FP32_OP_PARAM = re.compile(r"(\.self_attn\.(?:q_conv1d|k_conv1d|v_conv1d|o_norm))\.(weight)$")
_KDA_FP32_PARAM_NAMES = ("A_log", "dt_bias")
_MXFP4_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def dequantize_mxfp4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Decode K3 ``[out, in / 2]`` MXFP4 bytes into ``[out, in]`` weights."""
    packed = weight_packed.to_local() if hasattr(weight_packed, "to_local") else weight_packed
    scales = weight_scale.to_local() if hasattr(weight_scale, "to_local") else weight_scale
    if packed.ndim != 2 or scales.ndim != 2:
        raise ValueError(f"K3 MXFP4 tensors must be rank two, got {packed.shape=} and {scales.shape=}.")
    if packed.shape[0] != scales.shape[0] or packed.shape[1] != scales.shape[1] * 16:
        raise ValueError(f"Incompatible K3 MXFP4 shapes: {packed.shape=} and {scales.shape=}.")

    output_features, groups = scales.shape
    blocks = packed.reshape(output_features, groups, 16).to(torch.uint8)
    lookup = torch.tensor(_MXFP4_VALUES, dtype=dtype, device=blocks.device)
    unpacked = torch.empty(output_features, groups, 32, dtype=dtype, device=blocks.device)
    unpacked[..., 0::2] = lookup[(blocks & 0x0F).long()]
    unpacked[..., 1::2] = lookup[(blocks >> 4).long()]
    exponents = scales.to(torch.int32).sub(127).unsqueeze(-1)
    return torch.ldexp(unpacked, exponents).reshape(output_features, groups * 32)


def _upcast_fp32_state_tensor(key: str, value: Any) -> Any:
    if isinstance(value, torch.Tensor) and any(part in key for part in _FP32_KEY_PARTS):
        return value.to(torch.float32)
    return value


def _strip_kda_fp32_holder(key: str) -> str:
    key = _KDA_FP32_OP_HOLDER.sub(r"\1.", key)
    return _KDA_FP32_HOLDER.sub(r"\1.", key)


def _route_kda_fp32_holder(key: str) -> str:
    if "._fp32_params." in key:
        return key
    routed = _KDA_FP32_OP_PARAM.sub(r"\1._fp32_params.\2", key)
    if routed != key:
        return routed
    if not key.endswith(_KDA_FP32_PARAM_NAMES):
        return key
    if ".self_attn." not in key:
        return key
    head, tail = key.rsplit(".self_attn.", 1)
    return f"{head}.self_attn._fp32_params.{tail}"


# The decoder block calls its feed-forward ``mlp`` for both the dense and the MoE
# case, so only the MoE-owned children are renamed. Dense layers keep
# ``mlp.{gate,up,down}_proj`` on both sides and must not be touched, which is why
# these are exact path segments rather than a blanket ``mlp`` rewrite.
_MOE_CHILD_SEGMENTS = (
    "gate.",
    "shared_experts.",
    "routed_expert_down_proj.",
    "routed_expert_up_proj.",
    "routed_expert_norm.",
)


def _hf_moe_key_to_native(key: str) -> str:
    """Rewrite a checkpoint MoE key onto the decoder block's ``mlp`` submodule."""
    for segment in _MOE_CHILD_SEGMENTS:
        key = key.replace(f".block_sparse_moe.{segment}", f".mlp.{segment}")
    return key


def _native_moe_key_to_hf(key: str) -> str:
    """Inverse of :func:`_hf_moe_key_to_native`."""
    for segment in _MOE_CHILD_SEGMENTS:
        key = key.replace(f".mlp.{segment}", f".block_sparse_moe.{segment}")
    return key


class KimiK3StateDictAdapter(MoESplitExpertsStateDictMixin, StateDictAdapter):
    """Convert K3 split/packed experts to AutoModel grouped experts.

    HF stores routed experts as per-expert Kimi names:

    * ``block_sparse_moe.experts.{E}.w1.weight``: SwiGLU gate projection, shape [inter, hidden].
    * ``block_sparse_moe.experts.{E}.w3.weight``: SwiGLU up projection, shape [inter, hidden].
    * ``block_sparse_moe.experts.{E}.w2.weight``: down projection, shape [hidden, inter].

    Automodel stores grouped experts as:

    * ``mlp.experts.gate_and_up_projs`` with shape [experts, hidden, 2 * inter].
    * ``mlp.experts.down_projs`` with shape [experts, inter, hidden].

    The decoder block names both its dense and its MoE feed-forward ``mlp`` (the
    naming the custom-MoE parallelizer looks for), so the checkpoint's
    ``block_sparse_moe`` path segment is translated here in both directions.
    """

    def __init__(
        self,
        config: Any,
        moe_config: MoEConfig,
        backend: BackendConfig,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.config = getattr(config, "text_config", config)
        self.moe_config = moe_config
        self.backend = backend
        self.dtype = dtype
        self._uses_model_prefix = True

    @property
    def _expert_path_segment(self) -> str:
        return "mlp.experts"

    # The prefix is deliberately open-ended: besides the bare native ``model.``
    # root, PEFT saves carry keys under the ``base_model.model.`` outer prefix,
    # and those expert LoRA keys (``...gate_proj.lora_A.weight``) need the same
    # w1/w2/w3 renames as the plain expert weights or the saved adapter ends up
    # with key names that don't exist in the checkpoint layout.
    def _map_hf_expert_key_to_generic(self, key: str) -> str:
        match = re.match(
            r"(?P<prefix>.*?layers\.\d+)\.block_sparse_moe\.experts\.(?P<expert>\d+)\."
            r"(?P<proj>w1|w2|w3)(?P<lora>\.lora_[AB])?\.weight$",
            key,
        )
        if match is None:
            return key
        projection = _HF_TO_GENERIC_EXPERT_PROJ[match.group("proj")]
        lora = match.group("lora") or ""
        return f"{match.group('prefix')}.mlp.experts.{match.group('expert')}.{projection}{lora}.weight"

    def map_peft_target_module_to_hf(self, name: str, *, v4_compatible: bool = False) -> str:
        """Convert a native PEFT target-module path to the checkpoint layout.

        adapter_config.json's target_modules must name modules that exist in the
        HF model (PEFT suffix-matches them), so entries need the same renames the
        state-dict keys get: per-expert projections become w1/w2/w3 under
        block_sparse_moe, and the other MoE-owned children (shared_experts,
        routed_expert_*, gate) move from mlp. to block_sparse_moe. as well.
        Dense-layer mlp paths pass through unchanged.

        Args:
            name: A target-module name in native layout.
            v4_compatible: Legacy export selection; K3 uses the same module names in both formats.

        Returns:
            Target-module name in the HF K3 layout.
        """
        # Same segment renames as _native_moe_key_to_hf, but target-module paths
        # can END at the segment (e.g. ...mlp.routed_expert_up_proj), which the
        # key-oriented trailing-dot replace never matches.
        for segment in _MOE_CHILD_SEGMENTS:
            seg = re.escape(segment.rstrip("."))
            name = re.sub(rf"\.mlp\.{seg}(?=\.|$)", f".block_sparse_moe.{segment.rstrip('.')}", name)
        match = re.match(
            r"(?P<prefix>.*?layers\.\d+)\.mlp\.experts\.(?P<expert>\d+)\."
            r"(?P<proj>gate_proj|up_proj|down_proj)$",
            name,
        )
        if match is None:
            return name
        projection = _GENERIC_TO_HF_EXPERT_PROJ[match.group("proj")]
        return f"{match.group('prefix')}.block_sparse_moe.experts.{match.group('expert')}.{projection}"

    def _map_generic_expert_key_to_hf(self, key: str) -> str:
        match = re.match(
            r"(?P<prefix>.*?layers\.\d+)\.mlp\.experts\.(?P<expert>\d+)\."
            r"(?P<proj>gate_proj|up_proj|down_proj)(?P<lora>\.lora_[AB])?\.weight$",
            key,
        )
        if match is None:
            return key
        projection = _GENERIC_TO_HF_EXPERT_PROJ[match.group("proj")]
        lora = match.group("lora") or ""
        return f"{match.group('prefix')}.block_sparse_moe.experts.{match.group('expert')}.{projection}{lora}.weight"

    def to_hf(
        self,
        state_dict: dict[str, Any],
        exclude_key_regex: str | None = None,
        quantization: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Convert Automodel native tensors to Kimi HF checkpoint keys."""
        previous_device_mesh = getattr(self, "_active_device_mesh", None)
        self._active_device_mesh = kwargs.get("device_mesh")
        if quantization:
            self._mxfp4_load_views: dict[str, torch.Tensor] = {}
        hf_state_dict: dict[str, Any] = {}
        try:
            for fqn, tensor in state_dict.items():
                converted_tensors = self.convert_single_tensor_to_hf(
                    fqn,
                    tensor,
                    exclude_key_regex=exclude_key_regex,
                    quantization=quantization,
                    **kwargs,
                )
                for key, value in converted_tensors:
                    hf_state_dict[key] = value
        finally:
            self._active_device_mesh = previous_device_mesh
        return hf_state_dict

    def convert_single_tensor_to_hf(self, fqn: str, tensor: Any, **kwargs: Any) -> list[tuple[str, Any]]:
        """Convert one Automodel tensor to one or more Kimi HF tensors.

        Args:
            fqn: Fully qualified native tensor name.
            tensor: Grouped expert weights have global shapes [experts, latent, 2 * inter]
                (gate then up) and [experts, inter, latent] (down), where latent and inter
                are the routed input and intermediate widths. EP Shard(0) selects local
                experts. Optional ep_shard Shard(1) also splits the second axis evenly,
                giving [local_experts, local_latent, 2 * inter] or [local_experts,
                local_inter, latent]. Other tensors retain their native layouts.
            **kwargs: Adapter options forwarded by checkpoint save/load.

        Returns:
            HF key/tensor pairs for local experts: w1 and w3 [inter, latent], w2
            [latent, inter]. Each retains any ep_shard Shard(1) on its input width.
            Plain load targets can alias grouped storage. For MXFP4, return independent
            buffers as in _make_mxfp4_load_destinations and retain only plain splits
            for decoding into views. The merger rebuilds DTensor splits from local data.
            Other tensors may alias the input; KDA A_log pads the last axis to a multiple of 128.
        """
        exclude_key_regex = kwargs.get("exclude_key_regex", None)
        split_kwargs = kwargs
        if kwargs.get("quantization", False):
            # Split the floating-point destinations before allocating the packed buffers.
            split_kwargs = {**kwargs, "quantization": False}
        expert_result = self._convert_single_merged_expert_to_hf_split_experts(fqn, tensor, **split_kwargs)
        result = expert_result if expert_result is not None else [(fqn, tensor)]
        result = [(_strip_kda_fp32_holder(key), value) for key, value in result]
        result = [(self._map_generic_expert_key_to_hf(key), value) for key, value in result]
        result = [(_native_moe_key_to_hf(key), value) for key, value in result]
        result = [(self._add_hf_text_prefix(key), value) for key, value in result]
        result = [(key, self._pad_checkpoint_a_log(key, value)) for key, value in result]
        if kwargs.get("quantization", False):
            packed_result: list[tuple[str, Any]] = []
            for key, value in result:
                if re.search(r"\.block_sparse_moe\.experts\.\d+\.w[123]\.weight$", key):
                    load_views = getattr(self, "_mxfp4_load_views", None)
                    if load_views is not None and not isinstance(value, DTensor):
                        load_views[self._strip_hf_text_prefix(key)] = value
                    packed_result.extend(self._make_mxfp4_load_destinations(key, value))
                else:
                    packed_result.append((key, value))
            result = packed_result
        if exclude_key_regex:
            result = [(key, value) for key, value in result if not re.match(exclude_key_regex, key)]
        return result

    def from_hf(
        self,
        hf_state_dict: dict[str, Any],
        device_mesh: DeviceMesh | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Convert Kimi HF checkpoint keys to Automodel native keys.

        Args:
            hf_state_dict: HF state dict whose routed expert tensors use split Kimi names.
            device_mesh: Optional EP/FSDP mesh used to load only local expert shards.
            **kwargs: Adapter options forwarded by checkpoint load.

        Returns:
            Native state dict with grouped routed expert tensors.
        """
        self._uses_model_prefix = True
        stripped_state_dict = {
            self._strip_hf_text_prefix(key): self._normalize_checkpoint_tensor(key, value)
            for key, value in hf_state_dict.items()
        }
        self._dequantize_packed_experts(stripped_state_dict)
        generic_state_dict = {
            _route_kda_fp32_holder(_hf_moe_key_to_native(self._map_hf_expert_key_to_generic(key))): value
            for key, value in stripped_state_dict.items()
        }
        return self._from_hf_w_merged_experts(generic_state_dict, device_mesh)

    @staticmethod
    def _add_hf_text_prefix(key: str) -> str:
        """Prefix native text keys while leaving vision/projector keys unchanged.

        PEFT adapter keys keep their ``base_model.model.`` outer prefix, so for
        those the ``language_model.`` namespace goes inside it — matching how
        PEFT names modules on the actual HF model.
        """
        if key.startswith(("model.", "lm_head.")):
            return f"language_model.{key}"
        if key.startswith(("base_model.model.model.", "base_model.model.lm_head.")):
            return "base_model.model.language_model." + key.removeprefix("base_model.model.")
        return key

    @staticmethod
    def _strip_hf_text_prefix(key: str) -> str:
        """Remove the K3 checkpoint's ``language_model.`` namespace."""
        if key.startswith("base_model.model.language_model."):
            return "base_model.model." + key.removeprefix("base_model.model.language_model.")
        return key.removeprefix("language_model.")

    def _normalize_checkpoint_tensor(self, key: str, value: Any) -> Any:
        """Remove K3's zero padding from the per-head KDA decay parameter."""
        value = _upcast_fp32_state_tensor(key, value)
        if not key.endswith(".self_attn.A_log") or not isinstance(value, torch.Tensor):
            return value
        num_heads = self.config.linear_attn_config["num_heads"]
        if value.shape[-1] < num_heads:
            raise ValueError(f"K3 {key} has {value.shape[-1]} entries, expected at least {num_heads}.")
        return value[..., :num_heads]

    def _pad_checkpoint_a_log(self, key: str, value: Any) -> Any:
        """Restore the 128-entry checkpoint storage layout for KDA ``A_log``."""
        if not key.endswith(".self_attn.A_log") or not isinstance(value, torch.Tensor):
            return value
        num_heads = self.config.linear_attn_config["num_heads"]
        checkpoint_size = ((num_heads + 127) // 128) * 128
        if value.shape[-1] == checkpoint_size:
            return value
        if value.shape[-1] != num_heads:
            raise ValueError(f"K3 {key} has {value.shape[-1]} entries, expected {num_heads}.")
        padding = value.new_zeros(*value.shape[:-1], checkpoint_size - num_heads)
        return torch.cat((value, padding), dim=-1)

    @staticmethod
    def _make_mxfp4_load_destinations(key: str, weight: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
        """Allocate rank-local MXFP4 targets with the global shapes DCP reads.

        Args:
            key: Released expert projection name.
            weight: Floating-point projection of global shape [output, input].
                An ep_shard Shard(1) splits it evenly into [output, local_input].
                Both input widths must be multiples of 32.

        Returns:
            Independent uint8 targets on the weight's device and mesh: packed
            bytes [output, input / 2] and scales [output, input / 32]. Shard(1)
            targets have local shapes [output, local_input / 2] and
            [output, local_input / 32]. Plain tensors use the global shapes.
        """
        local = weight.to_local() if isinstance(weight, DTensor) else weight
        output_features, input_features = local.shape
        if weight.shape[1] % 32 or input_features % 32:
            raise ValueError(
                f"K3 MXFP4 input dimensions for {key} must be divisible by 32, "
                f"got global {weight.shape[1]} and local {input_features}."
            )
        packed = local.new_empty((output_features, input_features // 2), dtype=torch.uint8)
        scale = local.new_empty((output_features, input_features // 32), dtype=torch.uint8)
        if isinstance(weight, DTensor):
            packed = DTensor.from_local(packed, weight.device_mesh, weight.placements)
            scale = DTensor.from_local(scale, weight.device_mesh, weight.placements)
        return [(f"{key}_packed", packed), (f"{key}_scale", scale)]

    def _dequantize_packed_experts(self, state_dict: dict[str, Any]) -> None:
        """Decode packed experts, writing directly into model views when available."""
        grouped: dict[str, dict[str, torch.Tensor]] = {}
        pattern = re.compile(
            r"(?P<base>model\.layers\.\d+\.block_sparse_moe\.experts\.\d+\.w[123]\.weight)"
            r"_(?P<kind>packed|scale)$"
        )
        for key in list(state_dict):
            match = pattern.fullmatch(key)
            if match is None:
                continue
            grouped.setdefault(match.group("base"), {})[match.group("kind")] = state_dict.pop(key)

        load_views = getattr(self, "_mxfp4_load_views", None) or {}
        for base in list(grouped):
            tensors = grouped.pop(base)
            if set(tensors) != {"packed", "scale"}:
                raise RuntimeError(f"Incomplete K3 MXFP4 pair for {base}: found {sorted(tensors)}.")
            decoded = dequantize_mxfp4(
                tensors["packed"],
                tensors["scale"],
                dtype=self.dtype,
            )
            destination = load_views.get(base)
            if destination is None:
                state_dict[base] = decoded
            else:
                destination.copy_(decoded)
                # Keep a zero-copy HF-shaped value in the state dict. The generic
                # MoE merger sees the registered in-place native key, counts it as
                # loaded, and skips rebuilding the grouped tensor.
                state_dict[base] = destination
            del decoded, tensors
        if hasattr(self, "_mxfp4_load_views"):
            del self._mxfp4_load_views

    def _split_experts_weights(self, weight: torch.Tensor, n_experts: int) -> list[torch.Tensor]:
        """Split grouped experts, tolerating DTensors whose mesh dim is not named ``ep``.

        Args:
            weight: Grouped routed-expert tensor of shape [experts, ...]. May be a plain tensor or a DTensor
                sharded or replicated over the expert axis; for Shard(0), the local shard covers this rank's
                expert slice.
            n_experts: Global number of routed experts.

        Returns:
            List of per-expert tensors of shape [...] for the experts local to this rank.
        """
        from torch.distributed._tensor.placement_types import Replicate, Shard

        from nemo_automodel.components.moe.state_dict_utils import get_sharded_expert_range, get_submesh, is_dtensor

        if not is_dtensor(weight) or "ep" in weight.device_mesh.mesh_dim_names:
            return super()._split_experts_weights(weight, n_experts)

        local_tensor = weight.to_local()
        placement = weight.placements[-1] if weight.placements else None
        if isinstance(placement, Replicate):
            start_expert = 0
            local_n_experts = n_experts
        elif isinstance(placement, Shard) and placement.dim == 0:
            mesh = getattr(self, "_active_device_mesh", None)
            if mesh is not None and "ep" in mesh.mesh_dim_names:
                ep_mesh = get_submesh(mesh, ("ep",))
                mesh_rank = ep_mesh.get_local_rank()
                mesh_size = ep_mesh.size()
            else:
                mesh_rank = weight.device_mesh.get_local_rank()
                mesh_size = weight.device_mesh.size()
            start_expert, end_expert = get_sharded_expert_range(n_experts, mesh_size, mesh_rank)
            local_n_experts = end_expert - start_expert
        else:
            start_expert = 0
            local_n_experts = local_tensor.shape[0]

        if local_tensor.shape[0] != local_n_experts:
            raise ValueError(
                f"Expected local Kimi expert tensor first dimension to be {local_n_experts} "
                f"(experts {start_expert}:{start_expert + local_n_experts}), got {local_tensor.shape[0]}"
            )

        self._last_expert_ids = list(range(start_expert, start_expert + local_n_experts))
        return [local_tensor[i] for i in range(local_n_experts)]
