# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

"""State dict adapter for Step3p5 model.

Step3p5 uses grouped MoELinear weights with shape [n_exp, out, in], different from
the standard per-expert format. This adapter handles conversion between:

HF Format (Step3p5):
    model.layers.{L}.moe.gate_proj.weight    # [n_exp, inter, dim]
    model.layers.{L}.moe.up_proj.weight      # [n_exp, inter, dim]
    model.layers.{L}.moe.down_proj.weight    # [n_exp, dim, inter]
    model.layers.{L}.moe.gate.weight         # [n_exp, dim] (router)
        model.layers.{L}.moe.router_bias         # [n_exp] (post-sigmoid router correction bias, optional)
    model.layers.{L}.share_expert.*.weight   # Shared expert

Native Format (Automodel):
    model.layers.{L}.moe.experts.gate_and_up_projs  # [n_exp, dim, 2*inter]
    model.layers.{L}.moe.experts.down_projs         # [n_exp, inter, dim]
    model.layers.{L}.moe.gate.weight                # [n_exp, dim]
    model.layers.{L}.moe.gate.e_score_correction_bias # [n_exp]
    model.layers.{L}.share_expert.*.weight

Note: Router gate weights and shared expert weights pass through with the same key names.
Only the expert MLP weights (gate_proj, up_proj, down_proj) need transformation.
"""

import logging
import re
from typing import Any, Optional

import torch
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.checkpoint.state_dict_adapter import StateDictAdapter
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.state_dict_utils import (
    create_dtensor_from_local,
    get_expert_range_for_rank_from_mesh,
    get_submesh,
    is_dtensor,
)

logger = logging.getLogger(__name__)


def _swap_shard_placements_1_2(placements: tuple) -> tuple:
    """Swap Shard dim 1 and dim 2 in DTensor placements after a transpose(1, 2).

    When we transpose a 3-D tensor's dims 1 and 2, any Shard placement on those
    dims must be swapped so that ``DTensor.from_local`` infers the correct global
    shape.  Without this, the shard multiplier is applied to the wrong axis.
    """
    from torch.distributed._tensor import Shard

    new = []
    for p in placements:
        if isinstance(p, Shard) and p.dim == 1:
            new.append(Shard(2))
        elif isinstance(p, Shard) and p.dim == 2:
            new.append(Shard(1))
        else:
            new.append(p)
    return tuple(new)


def _create_dtensor_from_local_or_reference(
    local_tensor: torch.Tensor,
    reference_dtensor: Optional["torch.Tensor"],
    device_mesh: Optional["DeviceMesh"] = None,
    rank: int | None = None,
    placements_override: tuple | None = None,
) -> torch.Tensor:
    """Create a DTensor from a local tensor.

    Prefers using reference_dtensor's mesh/placements if available (for preserving
    DTensor structure from DCP-loaded tensors). Falls back to creating a new DTensor
    using device_mesh if reference is not a DTensor.

    Args:
        local_tensor: Local portion of the tensor after transformation
        reference_dtensor: Optional DTensor to copy mesh/placements from
        device_mesh: Device mesh for EP (used if reference is not DTensor)
        rank: Current rank for device placement
        placements_override: If provided, use these placements instead of the
            reference DTensor's placements. Useful after transposing the local
            tensor, where shard dimensions need to be swapped.

    Returns:
        DTensor if mesh is available, otherwise local_tensor
    """
    from torch.distributed._tensor import DTensor

    if reference_dtensor is not None and is_dtensor(reference_dtensor):
        placements = placements_override if placements_override is not None else reference_dtensor.placements
        return DTensor.from_local(local_tensor, reference_dtensor.device_mesh, placements)
    elif device_mesh is not None:
        # Create DTensor using the provided mesh
        return create_dtensor_from_local(local_tensor, device_mesh, rank)
    else:
        # No mesh available, return regular tensor
        return local_tensor


def _fuse_gate_up(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Join expert gate and up projections into the native fused layout.

    A checkpoint load fills ``gate`` and ``up`` through views of one native fused tensor (see
    ``Step3p5StateDictAdapter._convert_native_to_hf``). That tensor is then their fused form, so it is returned as a
    view instead of copying the loaded expert weights.

    Args:
        gate: Tensor of shape [experts, hidden, intermediate].
        up: Tensor of shape [experts, hidden, intermediate], with the dtype and device of ``gate``.

    Returns:
        Tensor of shape [experts, hidden, 2 * intermediate] holding ``gate`` then ``up`` on its last axis. It aliases
        the inputs' memory when ``up`` directly follows ``gate`` on the last axis of one buffer, and is newly
        allocated otherwise.
    """
    adjacent_in_one_buffer = (
        not gate.is_meta
        and gate.untyped_storage().data_ptr() == up.untyped_storage().data_ptr()
        and gate.dtype == up.dtype
        and gate.shape == up.shape
        and gate.stride() == up.stride()
        and up.storage_offset() == gate.storage_offset() + gate.shape[-1] * gate.stride(-1)
    )
    if adjacent_in_one_buffer:
        return gate.as_strided((*gate.shape[:-1], 2 * gate.shape[-1]), gate.stride(), gate.storage_offset())
    return torch.cat([gate, up], dim=-1)


class Step3p5StateDictAdapter(StateDictAdapter):
    """Converts between HF Step3p5 checkpoints and Automodel grouped-experts native format.

    Step3p5 HF uses grouped MoELinear with shape [n_experts, out_features, in_features]:
        model.layers.{L}.moe.gate_proj.weight  # [n_exp, inter, dim]
        model.layers.{L}.moe.up_proj.weight    # [n_exp, inter, dim]
        model.layers.{L}.moe.down_proj.weight  # [n_exp, dim, inter]

    Automodel native format uses:
        model.layers.{L}.moe.experts.gate_and_up_projs  # [n_exp, dim, 2*inter]
        model.layers.{L}.moe.experts.down_projs         # [n_exp, inter, dim]
    """

    def __init__(
        self,
        config: Any,
        moe_config: MoEConfig,
        backend: BackendConfig,
        dtype: torch.dtype = torch.float32,
    ):
        self.config = config
        self.moe_config = moe_config
        self.backend = backend
        self.dtype = dtype
        self._uses_model_prefix = True

    @property
    def _hf_prefix(self) -> str:
        """Prefix for HuggingFace format keys."""
        return "model." if self._uses_model_prefix else ""

    def to_hf(
        self,
        state_dict: dict[str, Any],
        exclude_key_regex: str | None = None,
        quantization: bool = False,
        **kwargs,
    ) -> dict[str, Any]:
        """Convert from native model state dict to HuggingFace format.

        Args:
            state_dict: Native state mapping; expert tensors have the layouts documented by ``_convert_native_to_hf``.
            exclude_key_regex: Optional pattern selecting HF keys to omit.
            quantization: Whether quantized export is requested; this adapter converts all tensors unquantized.
            **kwargs: Checkpointer options. ``for_checkpoint_load=True`` requests DCP load destinations, whose expert
                tensors are views of the native tensors (see ``_convert_native_to_hf``).

        Returns:
            HF state mapping with grouped expert tensors of shape [experts, out, in].
        """
        hf_state_dict = {}

        for fqn, tensor in state_dict.items():
            converted_tensors = self.convert_single_tensor_to_hf(
                fqn, tensor, exclude_key_regex=exclude_key_regex, quantization=quantization, **kwargs
            )
            for key, value in converted_tensors:
                hf_state_dict[key] = value

        return hf_state_dict

    def from_hf(
        self,
        hf_state_dict: dict[str, Any],
        device_mesh: Optional["DeviceMesh"] = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Convert HF checkpoint to native format.

        Handles Step3p5's grouped MoELinear format:
        - [n_exp, inter, dim] gate_proj/up_proj -> [n_exp, dim, 2*inter] gate_and_up_projs
        - [n_exp, dim, inter] down_proj -> [n_exp, inter, dim] down_projs

        Args:
            hf_state_dict: HF state mapping. Expert gate and up tensors have shape [experts, intermediate, hidden]
                and down tensors [experts, hidden, intermediate]. DTensors carry their rank's experts, sharded on
                the experts axis; plain tensors hold all experts and are sliced to this rank's experts when
                ``device_mesh`` is given.
            device_mesh: Optional expert mesh used to slice plain tensors and wrap native results as DTensors.
            **kwargs: Checkpointer options, unused by this conversion.

        Returns:
            Native state mapping. Expert tensors have shape [experts, hidden, 2 * intermediate] for
            gate_and_up_projs and [experts, intermediate, hidden] for down_projs, in the adapter's dtype; DTensor
            inputs give DTensors on the input's mesh with Shard(1) and Shard(2) swapped to follow the transpose.
            Inputs already in the adapter's dtype convert without copies when gate and up are the two halves of
            one buffer, as the destinations ``to_hf`` returns for a checkpoint load are: the results then view the
            whole native tensors those destinations were taken from. Otherwise gate_and_up_projs is newly allocated.
        """
        # Detect prefix
        for key in hf_state_dict.keys():
            if ".moe.gate_proj.weight" in key or ".moe.up_proj.weight" in key:
                self._uses_model_prefix = key.startswith("model.")
                break

        n_experts = self.moe_config.n_routed_experts

        if device_mesh is not None:
            start_expert, end_expert = get_expert_range_for_rank_from_mesh(device_mesh, n_experts)
            rank = (
                get_submesh(device_mesh, ("ep",)).get_rank()
                if "ep" in device_mesh.mesh_dim_names
                else device_mesh.get_rank()
            )
        else:
            start_expert, end_expert = 0, n_experts
            rank = None

        state_dict: dict[str, Any] = {}
        # Track gate_proj and up_proj tensors to merge them
        pending_gate_up: dict[str, dict[str, torch.Tensor]] = {}

        # Pattern for Step3p5 grouped MoE expert weights (gate_proj, up_proj, down_proj)
        # Note: This pattern does NOT match router gate (moe.gate.weight/bias) or shared experts
        moe_pattern = re.compile(
            r"(?P<prefix>(?:model\.)?(?:language_model\.)?)layers\.(?P<layer>\d+)\.moe\.(?P<proj>gate_proj|up_proj|down_proj)\.weight"
        )

        # Pattern for router gate weights that need expert slicing for EP.
        # HF Step3p5 uses moe.router_bias as a post-sigmoid expert-selection
        # correction, not as a linear bias term.
        router_gate_pattern = re.compile(
            r"(?P<prefix>(?:model\.)?(?:language_model\.)?)layers\.(?P<layer>\d+)\.moe\.(?P<param>gate\.weight|gate\.bias|router_bias|gate\.e_score_correction_bias)"
        )

        for key, value in hf_state_dict.items():
            m = moe_pattern.match(key)
            router_m = router_gate_pattern.match(key)

            if m:
                prefix = m.group("prefix") or ""
                layer_num = m.group("layer")
                proj = m.group("proj")

                # For expert parallelism with regular tensors, slice the experts dimension.
                # If the value is already a DTensor (from DCP loading), it's already sharded
                # and we should not slice it again.
                if device_mesh is not None and not is_dtensor(value):
                    value = value[start_expert:end_expert]

                if proj in ("gate_proj", "up_proj"):
                    # Collect gate_proj and up_proj to merge
                    layer_key = f"{prefix}layers.{layer_num}"
                    if layer_key not in pending_gate_up:
                        pending_gate_up[layer_key] = {}

                    pending_gate_up[layer_key][proj] = value

                    # Check if we have both gate_proj and up_proj
                    if "gate_proj" in pending_gate_up[layer_key] and "up_proj" in pending_gate_up[layer_key]:
                        gate_weight = pending_gate_up[layer_key]["gate_proj"]  # [n_exp, inter, dim]
                        up_weight = pending_gate_up[layer_key]["up_proj"]  # [n_exp, inter, dim]

                        # Keep reference to original DTensor for mesh/placements (if available)
                        reference_dtensor = gate_weight if is_dtensor(gate_weight) else None

                        # Extract local tensors if DTensor for transformation
                        gate_local = gate_weight.to_local() if is_dtensor(gate_weight) else gate_weight
                        up_local = up_weight.to_local() if is_dtensor(up_weight) else up_weight

                        # Transpose: [n_exp, inter, dim] -> [n_exp, dim, inter]
                        gate_t = gate_local.transpose(1, 2)
                        up_t = up_local.transpose(1, 2)

                        # Fuse: [n_exp, dim, 2*inter]. Load destinations are halves of the native tensor, so this
                        # returns that tensor instead of a copy.
                        merged = _fuse_gate_up(gate_t, up_t).to(self.dtype)

                        native_key = f"{prefix}layers.{layer_num}.moe.experts.gate_and_up_projs"
                        # Create DTensor using reference or device_mesh.
                        # Swap Shard(1)↔Shard(2) because we transposed dims 1 and 2.
                        swapped = (
                            _swap_shard_placements_1_2(reference_dtensor.placements)
                            if reference_dtensor is not None and is_dtensor(reference_dtensor)
                            else None
                        )
                        state_dict[native_key] = _create_dtensor_from_local_or_reference(
                            merged, reference_dtensor, device_mesh, rank, placements_override=swapped
                        )

                        # Clean up
                        del pending_gate_up[layer_key]

                elif proj == "down_proj":
                    # down_proj: [n_exp, dim, inter] -> [n_exp, inter, dim]
                    # Keep reference for DTensor recreation (if available)
                    reference_dtensor = value if is_dtensor(value) else None

                    down_local = value.to_local() if is_dtensor(value) else value
                    down_t = down_local.transpose(1, 2).to(self.dtype)

                    native_key = f"{prefix}layers.{layer_num}.moe.experts.down_projs"
                    # Create DTensor using reference or device_mesh.
                    # Swap Shard(1)↔Shard(2) because we transposed dims 1 and 2.
                    swapped = (
                        _swap_shard_placements_1_2(reference_dtensor.placements)
                        if reference_dtensor is not None and is_dtensor(reference_dtensor)
                        else None
                    )
                    state_dict[native_key] = _create_dtensor_from_local_or_reference(
                        down_t, reference_dtensor, device_mesh, rank, placements_override=swapped
                    )

            elif router_m:
                # Router gate weight/bias - handle key mapping
                # Note: Router weights are NOT sliced for EP - they are replicated
                # because all ranks need full routing information
                param = router_m.group("param")
                prefix = router_m.group("prefix") or ""
                layer_num = router_m.group("layer")

                # Map HF router_bias to the native correction buffer used by
                # Gate(score_func="sigmoid_with_bias").
                if param == "router_bias":
                    native_key = f"{prefix}layers.{layer_num}.moe.gate.e_score_correction_bias"
                else:
                    native_key = key

                state_dict[native_key] = value

            else:
                # Non-MoE weights pass through unchanged (embeddings, norms, attention, shared experts, etc.)
                state_dict[key] = value

        return state_dict

    def convert_single_tensor_to_hf(
        self,
        fqn: str,
        tensor: Any,
        *,
        for_checkpoint_load: bool = False,
        **kwargs,
    ) -> list[tuple[str, Any]]:
        """Convert a single tensor from native format to HuggingFace format.

        Args:
            fqn: Fully qualified name of the tensor in native format
            tensor: The tensor to convert
            for_checkpoint_load: Whether the results are DCP load destinations; expert results are then views of
                ``tensor`` (see ``_convert_native_to_hf``).
            **kwargs: Additional arguments for conversion

        Returns:
            List of (fqn, tensor) tuples in HuggingFace format
        """
        exclude_key_regex = kwargs.get("exclude_key_regex", None)

        result = self._convert_native_to_hf(fqn, tensor, for_checkpoint_load=for_checkpoint_load)
        if result is None:
            result = [(fqn, tensor)]

        if exclude_key_regex:
            result = [(k, v) for k, v in result if not re.match(exclude_key_regex, k)]

        return result

    def _convert_native_to_hf(
        self,
        fqn: str,
        tensor: torch.Tensor,
        *,
        for_checkpoint_load: bool = False,
    ) -> list[tuple[str, torch.Tensor]] | None:
        """Convert native format expert tensors to HF Step3p5 format.

        Native: gate_and_up_projs [n_exp, dim, 2*inter] -> HF: gate_proj, up_proj [n_exp, inter, dim]
        Native: down_projs [n_exp, inter, dim] -> HF: down_proj [n_exp, dim, inter]

        Preserves DTensor structure when input is a DTensor.

        Args:
            fqn: Native key of ``tensor``.
            tensor: Native tensor. Expert tensors have shape [experts, hidden, 2 * intermediate] for
                gate_and_up_projs and [experts, intermediate, hidden] for down_projs; DTensors shard the experts
                axis over the expert mesh and may also shard the hidden or intermediate axis.
            for_checkpoint_load: Whether the results are DCP load destinations. Expert results are then views of
                ``tensor``, so the load writes the checkpoint into ``tensor`` and ``from_hf`` turns the results
                back into ``tensor`` without copying. Otherwise they are contiguous copies that do not alias it.

        Returns:
            HF key/tensor pairs, or None when ``fqn`` keeps its native key. Expert results have shape [experts,
            intermediate, hidden] for gate_proj and up_proj and [experts, hidden, intermediate] for down_proj;
            DTensor inputs give DTensors on the input's mesh with Shard(1) and Shard(2) swapped.
        """
        from torch.distributed._tensor import DTensor

        inter_dim = self.moe_config.moe_inter_dim
        prefix = self._hf_prefix

        # Handle gate_and_up_projs
        if ".moe.experts.gate_and_up_projs" in fqn:
            layer_match = re.search(r"layers\.(\d+)", fqn)
            if layer_match is None:
                return None

            layer_num = layer_match.group(1)

            # Check if input is DTensor to preserve structure
            tensor_is_dtensor = is_dtensor(tensor)
            if tensor_is_dtensor:
                device_mesh = tensor.device_mesh
                placements = tensor.placements
                local_tensor = tensor.to_local()
            else:
                local_tensor = tensor

            # Split gate and up: [n_exp, dim, 2*inter] -> [n_exp, dim, inter] each
            gate_t = local_tensor[:, :, :inter_dim]  # [n_exp, dim, inter]
            up_t = local_tensor[:, :, inter_dim:]  # [n_exp, dim, inter]

            # Transpose: [n_exp, dim, inter] -> [n_exp, inter, dim]
            gate_weight = gate_t.transpose(1, 2)
            up_weight = up_t.transpose(1, 2)
            if not for_checkpoint_load:
                gate_weight = gate_weight.contiguous()
                up_weight = up_weight.contiguous()

            # Wrap in DTensor if original was DTensor.
            # Swap Shard(1)↔Shard(2) because we transposed dims 1 and 2.
            if tensor_is_dtensor:
                swapped = _swap_shard_placements_1_2(placements)
                gate_weight = DTensor.from_local(gate_weight, device_mesh, swapped)
                up_weight = DTensor.from_local(up_weight, device_mesh, swapped)

            return [
                (f"{prefix}layers.{layer_num}.moe.gate_proj.weight", gate_weight),
                (f"{prefix}layers.{layer_num}.moe.up_proj.weight", up_weight),
            ]

        # Handle down_projs
        if ".moe.experts.down_projs" in fqn:
            layer_match = re.search(r"layers\.(\d+)", fqn)
            if layer_match is None:
                return None

            layer_num = layer_match.group(1)

            # Check if input is DTensor to preserve structure
            tensor_is_dtensor = is_dtensor(tensor)
            if tensor_is_dtensor:
                device_mesh = tensor.device_mesh
                placements = tensor.placements
                local_tensor = tensor.to_local()
            else:
                local_tensor = tensor

            # Transpose: [n_exp, inter, dim] -> [n_exp, dim, inter]
            down_weight = local_tensor.transpose(1, 2)
            if not for_checkpoint_load:
                down_weight = down_weight.contiguous()

            # Wrap in DTensor if original was DTensor.
            # Swap Shard(1)↔Shard(2) because we transposed dims 1 and 2.
            if tensor_is_dtensor:
                swapped = _swap_shard_placements_1_2(placements)
                down_weight = DTensor.from_local(down_weight, device_mesh, swapped)

            return [
                (f"{prefix}layers.{layer_num}.moe.down_proj.weight", down_weight),
            ]

        # Handle native correction bias -> HF router_bias mapping for to_hf.
        if ".moe.gate.e_score_correction_bias" in fqn:
            layer_match = re.search(r"layers\.(\d+)", fqn)
            if layer_match is None:
                return None
            layer_num = layer_match.group(1)
            return [(f"{prefix}layers.{layer_num}.moe.router_bias", tensor)]

        # Backward compatibility for older native checkpoints that stored the
        # Step3 router correction in gate.bias.
        if ".moe.gate.bias" in fqn:
            layer_match = re.search(r"layers\.(\d+)", fqn)
            if layer_match is None:
                return None
            layer_num = layer_match.group(1)
            return [(f"{prefix}layers.{layer_num}.moe.router_bias", tensor)]

        # Router gate weight and shared expert weights pass through unchanged
        # These keys include: moe.gate.weight, share_expert.*
        return None
