# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""ModelOpt split expert checkpoint mapping for NVFP4-resident grouped experts."""

import glob
import json
import math
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.moe.state_dict_mixin import MoESplitExpertsStateDictMixin
from nemo_automodel.components.moe.state_dict_utils import (
    create_dtensor_from_local,
    get_expert_range_for_rank_from_mesh,
    get_submesh,
    is_dtensor,
    validate_dtensor_expert_sharding,
)
from nemo_automodel.components.quantization.nvfp4 import NVFP4_BLOCK_SIZE

# Native packed-parameter suffix (see ``NVFP4ExpertStorageMixin``) -> ModelOpt per-expert checkpoint tensor.
_NVFP4_CHECKPOINT_SUFFIX = {"_nvfp4": "weight", "_scales": "weight_scale", "_global": "weight_scale_2"}
_NVFP4_PARAM_SUFFIX = {ckpt: param for param, ckpt in _NVFP4_CHECKPOINT_SUFFIX.items()}
_NVFP4_PROJECTIONS = {"gate_and_up_projs": ("gate_proj", "up_proj"), "down_projs": ("down_proj",)}


@dataclass(frozen=True)
class ExpertTensorSpec:
    """What one routed-expert checkpoint tensor must look like in the safetensors header.

    Attributes:
        dtypes: Accepted safetensors dtype names, such as ``"U8"`` or ``"F8_E4M3"``.
        shape: Required shape, or ``None`` when only the element count is fixed.
        num_values: Required element count when ``shape`` is ``None`` (a scale stored 0-dim or as ``[1]``).
    """

    dtypes: tuple[str, ...]
    shape: tuple[int, ...] | None = None
    num_values: int | None = None


class ExpertCheckpointLayout(ABC):
    """State-dict adapter of a model that builds packed NVFP4 experts for the layers its checkpoint quantizes.

    The base-checkpoint load converts dtypes on the way, so floating-point weights read into packed experts
    could load without an error. The adapter states the packed tensors the model reads, and the safetensors
    headers are compared with them before the load. Floating-point layers are not listed: codes have half the
    columns of the floating-point weight, so the load itself refuses them.
    """

    @abstractmethod
    def set_expert_storage_format(self, storage_format: str) -> None:
        """Select the routed-expert storage the checkpoint load emits; ``"nvfp4"`` keeps the tensors packed."""

    @abstractmethod
    def expected_expert_tensors(self) -> dict[str, ExpertTensorSpec]:
        """Return the packed routed-expert tensors the built model reads, by checkpoint tensor name."""

    def validate_expert_tensors(self, checkpoint_dir: str) -> None:
        """Refuse a checkpoint whose packed routed-expert tensors differ from ``expected_expert_tensors()``.

        Args:
            checkpoint_dir: Local directory with the checkpoint's ``*.safetensors`` files. A directory without
                safetensors files is not checked.

        Raises:
            ValueError: If an expected tensor is missing or has another dtype, shape or element count.
        """
        files = glob.glob(os.path.join(checkpoint_dir, "*.safetensors"))
        if not files:
            return
        expected = self.expected_expert_tensors()
        found: dict[str, tuple[str, tuple[int, ...]]] = {}
        for file_name in files:
            with open(file_name, "rb") as stream:
                header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
            for key, entry in header.items():
                if key in expected:
                    found[key] = (entry["dtype"], tuple(entry["shape"]))
        missing = [key for key in expected if key not in found]
        if missing:
            raise ValueError(
                f"{checkpoint_dir}: {len(missing)} of {len(expected)} routed-expert tensors the model expects are "
                f"not in the checkpoint; first: {missing[:3]}. The checkpoint's expert format does not match its "
                "config."
            )
        for key, spec in expected.items():
            dtype, shape = found[key]
            shape_ok = shape == spec.shape if spec.shape is not None else math.prod(shape) == spec.num_values
            if dtype not in spec.dtypes or not shape_ok:
                wanted = f"shape {list(spec.shape)}" if spec.shape is not None else f"{spec.num_values} value(s)"
                raise ValueError(
                    f"{key}: the model expects dtype {' or '.join(spec.dtypes)} and {wanted}, the checkpoint holds "
                    f"{dtype} {list(shape)}. The checkpoint's expert format does not match its config."
                )


class ModelOptNVFP4StateDictMixin(MoESplitExpertsStateDictMixin, ExpertCheckpointLayout):
    """Load ModelOpt per-expert tensors directly into grouped expert storage."""

    expert_storage_format = "bf16"
    _inplace_loaded_native_keys: set[str] | None = None

    def _nvfp4_projections(self, base: str) -> tuple[str, ...]:
        if base == "gate_and_up_projs" and not self._is_gated_moe:
            return ("up_proj",)
        return _NVFP4_PROJECTIONS[base]

    def set_expert_storage_format(self, storage_format: str) -> None:
        """Select the routed-expert storage emitted during checkpoint loading (``"bf16"`` or ``"nvfp4"``)."""
        if storage_format not in ("bf16", "nvfp4"):
            raise ValueError(f"Unsupported expert storage format: {storage_format}")
        self.expert_storage_format = storage_format

    def _modelopt_nvfp4_expert_tensors(self, experts_name: str) -> dict[str, ExpertTensorSpec]:
        """Return the ModelOpt NVFP4 tensors of one layer's routed experts.

        Args:
            experts_name: Checkpoint name of the layer's expert list, such as ``model.layers.3.mlp.experts``.

        Returns:
            Per expert and projection: ``weight`` (4-bit codes, [out, in / 2]), ``weight_scale`` (E4M3,
            [out, in / NVFP4_BLOCK_SIZE]) and ``weight_scale_2`` (one FP32 value).
        """
        projections = [name for base in _NVFP4_PROJECTIONS for name in self._nvfp4_projections(base)]
        expected: dict[str, ExpertTensorSpec] = {}
        for expert in range(self.moe_config.n_routed_experts):
            for projection in projections:
                out_dim, in_dim = self._nvfp4_expert_dims[projection]
                name = f"{experts_name}.{expert}.{projection}"
                expected[f"{name}.weight"] = ExpertTensorSpec(("U8", "I8"), (out_dim, in_dim // 2))
                expected[f"{name}.weight_scale"] = ExpertTensorSpec(("F8_E4M3",), (out_dim, in_dim // NVFP4_BLOCK_SIZE))
                expected[f"{name}.weight_scale_2"] = ExpertTensorSpec(("F32",), num_values=1)
        return expected

    @property
    def _nvfp4_expert_dims(self) -> dict[str, tuple[int, int]]:
        """Per-projection checkpoint shape ``[out, in]`` of the routed experts (before packing)."""
        hidden, inter = self.moe_config.expert_dim, self.moe_config.moe_inter_dim
        return {"gate_proj": (inter, hidden), "up_proj": (inter, hidden), "down_proj": (hidden, inter)}

    def _convert_nvfp4_expert_to_hf(
        self, fqn: str, tensor: torch.Tensor, *, for_checkpoint_load: bool = False
    ) -> list[tuple[str, torch.Tensor]] | None:
        """Split one grouped packed expert parameter into per-expert ModelOpt checkpoint tensors.

        Args:
            fqn: Native parameter name; returns ``None`` unless it is a packed expert parameter.
            tensor: Grouped tensor ``[experts, ...]`` in checkpoint orientation (gate rows before up rows for the
                fused projection). An EP DTensor contributes only the experts local to this rank.
            for_checkpoint_load: Emit DCP destinations: the codes and block scales are views into ``tensor``
                (registered as loaded in place when it is model storage, i.e. a DTensor or a CUDA tensor) and
                each ``weight_scale_2`` is a fresh 0-dim tensor that ``from_hf`` expands per row.

        Returns:
            ``(hf_key, tensor)`` pairs: ``weight`` ``uint8`` [out, in / 2], ``weight_scale`` ``float8_e4m3fn``
            [out, in / 16] and ``weight_scale_2`` ``float32`` 0-dim per expert and projection.
        """
        expert_segment = self._expert_path_segment
        match = re.search(
            rf"layers\.(\d+)\.{re.escape(expert_segment)}\.(gate_and_up_projs|down_projs)(_nvfp4|_scales|_global)$",
            fqn,
        )
        if match is None:
            return None
        layer_num, base, param_suffix = match.groups()
        n_experts = self.moe_config.n_routed_experts
        inter = self.moe_config.moe_inter_dim
        if is_dtensor(tensor):
            validate_dtensor_expert_sharding(tensor, n_experts, fqn)
        splits = self._split_experts_weights(tensor, n_experts)
        model_storage = is_dtensor(tensor) or (
            isinstance(tensor, torch.Tensor) and tensor.is_cuda and not tensor.is_meta
        )
        if for_checkpoint_load and param_suffix != "_global" and model_storage:
            self._register_inplace_loaded_key(fqn, None)

        checkpoint_suffix = _NVFP4_CHECKPOINT_SUFFIX[param_suffix]
        projections = self._nvfp4_projections(base)
        result = []
        for i, expert_tensor in enumerate(splits):
            expert_id = self._last_expert_ids[i]
            pieces = expert_tensor.split(inter, dim=0) if len(projections) == 2 else (expert_tensor,)
            for projection, piece in zip(projections, pieces):
                key = (
                    f"{self._hf_prefix}layers.{layer_num}.{expert_segment}.{expert_id}.{projection}.{checkpoint_suffix}"
                )
                if param_suffix == "_global":
                    if for_checkpoint_load:
                        value = torch.empty((), dtype=torch.float32, device=piece.device)
                    else:
                        value = self._nvfp4_tensor_scale(piece, key)
                else:
                    value = piece if for_checkpoint_load else piece.contiguous()
                result.append((key, value))
        return result

    @staticmethod
    def _nvfp4_tensor_scale(row_scales: torch.Tensor, key: str) -> torch.Tensor:
        """Collapse one projection's per-row scales ``[out]`` to the 0-dim per-tensor scale ModelOpt stores.

        Shape-only (meta) tensors, as passed by ``get_hf_state_dict_keys`` before sharding, skip the value check.
        """
        if not row_scales.is_meta and not torch.equal(row_scales, row_scales[:1].expand_as(row_scales)):
            raise ValueError(
                f"{key}: the per-row tensor scales differ, so this projection has no single ModelOpt "
                "weight_scale_2 (only experts loaded from a ModelOpt NVFP4 checkpoint can be exported)"
            )
        return row_scales[0].clone()

    def _aggregate_nvfp4_experts(
        self, hf_state_dict: dict[str, torch.Tensor], device_mesh: DeviceMesh | None
    ) -> tuple[dict[str, torch.Tensor], set[str]]:
        """Pop the per-expert NVFP4 tensors of this rank's experts and stack them into the packed parameters.

        Args:
            hf_state_dict: Checkpoint mapping; every routed-expert ``weight`` / ``weight_scale`` /
                ``weight_scale_2`` / ``input_scale`` entry is removed from it.
            device_mesh: Optional expert-parallel mesh selecting the local experts.

        Returns:
            The packed native entries (``*_nvfp4`` ``uint8``, ``*_scales`` ``float8_e4m3fn``, ``*_global``
            ``float32`` with the per-tensor scale repeated per output row; gate rows before up rows), wrapped as
            EP DTensors when a mesh is given, and the native keys whose destinations DCP already filled in place.

        Raises:
            RuntimeError: If a required expert tensor is missing.
            ValueError: If a tensor does not have the ModelOpt NVFP4 dtype or shape.
        """
        n_experts = self.moe_config.n_routed_experts
        expert_segment = self._expert_path_segment
        pattern = re.compile(
            rf"^(?P<prefix>(?:model\.)?(?:language_model\.)?)layers\.(?P<layer>\d+)\.{re.escape(expert_segment)}\."
            rf"(?P<expert>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.(?P<suffix>weight|weight_scale|weight_scale_2|input_scale)$"
        )
        if device_mesh is not None:
            start_expert, end_expert = get_expert_range_for_rank_from_mesh(device_mesh, n_experts)
            rank = (
                get_submesh(device_mesh, ("ep",)).get_rank()
                if "ep" in device_mesh.mesh_dim_names
                else device_mesh.get_rank()
            )
        else:
            start_expert, end_expert, rank = 0, n_experts, None
        local_experts = range(start_expert, end_expert)
        inplace_loaded = self._inplace_loaded_native_keys or set()

        # native grouped key -> expert id -> (projection, checkpoint suffix) -> tensor
        groups: dict[str, dict[int, dict[tuple[str, str], torch.Tensor]]] = {}
        view_loaded: set[str] = set()
        for key in list(hf_state_dict.keys()):
            match = pattern.match(key)
            if match is None:
                continue
            value = hf_state_dict.pop(key)
            suffix = match.group("suffix")
            if suffix == "input_scale":
                continue
            base = "down_projs" if match.group("proj") == "down_proj" else "gate_and_up_projs"
            native_key = f"{match.group('prefix')}layers.{match.group('layer')}.{expert_segment}.{base}"
            if native_key + _NVFP4_PARAM_SUFFIX[suffix] in inplace_loaded:
                # DCP wrote the checkpoint bytes through the view; the model already holds them.
                view_loaded.add(native_key + _NVFP4_PARAM_SUFFIX[suffix])
                del value
                continue
            expert_id = int(match.group("expert"))
            if start_expert <= expert_id < end_expert:
                groups.setdefault(native_key, {}).setdefault(expert_id, {})[(match.group("proj"), suffix)] = value

        out: dict[str, torch.Tensor] = {}
        for native_key, experts in groups.items():
            base = native_key.rsplit(".", 1)[1]
            projections = self._nvfp4_projections(base)
            # Entries whose destinations DCP filled in place are already in the model: only the rest are rebuilt.
            suffixes = [s for s in _NVFP4_PARAM_SUFFIX if native_key + _NVFP4_PARAM_SUFFIX[s] not in view_loaded]
            needed = [
                (expert_id, projection, suffix)
                for expert_id in local_experts
                for projection in projections
                for suffix in suffixes
                if (projection, suffix) not in experts.get(expert_id, {})
            ]
            if needed:
                missing = [
                    f"{native_key[: -len(base)]}{expert_id}.{projection}.{suffix}"
                    for expert_id, projection, suffix in needed
                ]
                raise RuntimeError(
                    f"NVFP4 expert tensors missing from checkpoint{f' (rank {rank})' if rank is not None else ''}: "
                    f"{len(missing)} of {len(local_experts) * len(projections) * len(suffixes)} required "
                    f"tensors not found for {native_key}. First few: {missing[:5]}"
                )
            stacks: dict[str, list[torch.Tensor]] = {suffix: [] for suffix in suffixes}
            for expert_id in local_experts:
                for suffix in suffixes:
                    pieces = [
                        self._nvfp4_checkpoint_tensor(
                            f"{native_key[: -len(base)]}{expert_id}.{projection}.{suffix}",
                            projection,
                            suffix,
                            experts[expert_id][(projection, suffix)],
                        )
                        for projection in projections
                    ]
                    stacks[suffix].append(torch.cat(pieces, dim=0) if len(pieces) > 1 else pieces[0])
                del experts[expert_id]
            for suffix, pieces in stacks.items():
                out[native_key + _NVFP4_PARAM_SUFFIX[suffix]] = create_dtensor_from_local(
                    torch.stack(pieces, dim=0), device_mesh, rank
                )
            del stacks
        return out, view_loaded

    def _nvfp4_checkpoint_tensor(self, key: str, projection: str, suffix: str, value: torch.Tensor) -> torch.Tensor:
        """Validate one ModelOpt NVFP4 checkpoint tensor and return it in the native per-expert layout.

        Returns:
            ``weight`` as ``uint8`` [out, in / 2], ``weight_scale`` as ``float8_e4m3fn`` [out, in / 16] and
            ``weight_scale_2`` as ``float32`` [out] (the per-tensor scale repeated per output row).
        """
        out_dim, in_dim = self._nvfp4_expert_dims[projection]
        tensor = value.to_local() if is_dtensor(value) else value
        if suffix == "weight":
            if tensor.dtype not in (torch.uint8, torch.int8):
                raise ValueError(f"{key}: expected uint8 packed fp4 codes, got {tensor.dtype}")
            expected = (out_dim, in_dim // 2)
            if tuple(tensor.shape) != expected:
                raise ValueError(
                    f"{key}: packed shape {tuple(tensor.shape)} does not match the configured {expected} "
                    f"(moe_inter_dim={self.moe_config.moe_inter_dim}, expert_dim={self.moe_config.expert_dim})"
                )
            return tensor.view(torch.uint8)
        if suffix == "weight_scale":
            if tensor.dtype != torch.float8_e4m3fn:
                raise ValueError(f"{key}: expected float8_e4m3fn block scales, got {tensor.dtype}")
            expected = (out_dim, in_dim // NVFP4_BLOCK_SIZE)
            if tuple(tensor.shape) != expected:
                raise ValueError(
                    f"{key}: block-scale shape {tuple(tensor.shape)} does not match {expected} "
                    f"(one scale per {NVFP4_BLOCK_SIZE} columns)"
                )
            return tensor
        if tensor.numel() != 1:
            raise ValueError(f"{key}: expected a scalar per-tensor scale, got shape {tuple(tensor.shape)}")
        scale = tensor.reshape(()).to(torch.float32)
        if not torch.isfinite(scale) or scale <= 0:
            raise ValueError(f"{key}: the per-tensor scale must be finite and positive, got {scale.item()}")
        return scale.expand(out_dim).contiguous()
