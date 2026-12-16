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

"""State-dict adapter between Hugging Face Beam checkpoints and the native grouped-experts layout."""

import re
from typing import TYPE_CHECKING, Any

import torch
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.models.beam.quantization import nvfp4_expert_layers
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_moe.state_dict_adapter import Qwen3MoeStateDictAdapter
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.nvfp4_state_dict import ModelOptNVFP4StateDictMixin
from nemo_automodel.shared.checkpoint_tensor_spec import CheckpointTensorSpec

if TYPE_CHECKING:
    from nemo_automodel.components.models.beam.config import BeamConfig


class BeamStateDictAdapter(ModelOptNVFP4StateDictMixin, Qwen3MoeStateDictAdapter):
    """Converts between Hugging Face Beam checkpoints and the grouped-experts native format.

    Beam stores its experts exactly like Qwen3-MoE, so the Qwen3-MoE conversion (including fused PEFT v5
    ParamWrapper LoRA export/import and low-memory DCP loading) applies unchanged. The native module tree
    mirrors the HF one, so every tensor outside the experts keeps its HF name and passes through unchanged
    (attention projections and ``gate_bias``, q/k norms, the four per-layer norms, the dense MLP,
    ``mlp.gate.weight`` and the ``mlp.gate.e_score_correction_bias`` buffer, embeddings, final norm,
    ``lm_head``). Experts differ:

    HF checkpoint (per expert, the ``qwen2_moe`` conversion mapping)::

        model.layers.{L}.mlp.experts.{E}.gate_proj.weight   [moe_inter_dim, hidden]
        model.layers.{L}.mlp.experts.{E}.up_proj.weight     [moe_inter_dim, hidden]
        model.layers.{L}.mlp.experts.{E}.down_proj.weight   [hidden, moe_inter_dim]

    Native (grouped)::

        model.layers.{L}.mlp.experts.gate_and_up_projs      [n_experts, hidden, 2 * moe_inter_dim]
        model.layers.{L}.mlp.experts.down_projs             [n_experts, moe_inter_dim, hidden]

    ``to_hf`` therefore writes the per-expert layout that ``transformers`` itself produces with
    ``save_pretrained``, not the stacked in-memory layout.

    With ``set_expert_storage_format("nvfp4")`` (selected when the model built packed experts for an NVFP4
    checkpoint) the routed experts are instead mapped onto the packed parameters of ``NVFP4ExpertStorageMixin``
    without ever materializing them in floating point. A ModelOpt NVFP4 export stores each expert projection
    as ``weight`` (``uint8`` fp4-e2m1 codes, two per byte, [out, in / 2]), ``weight_scale`` (``float8_e4m3fn``,
    one per 16 columns, [out, in / 16]) and ``weight_scale_2`` (``float32`` per-tensor scale, 0-dim); the
    inference-only ``input_scale`` is dropped. Natively, gate and up rows are concatenated (gate first) and the
    experts stacked::

        model.layers.{L}.mlp.experts.gate_and_up_projs_nvfp4    uint8          [n_experts, 2 * moe_inter_dim, hidden / 2]
        model.layers.{L}.mlp.experts.gate_and_up_projs_scales   float8_e4m3fn  [n_experts, 2 * moe_inter_dim, hidden / 16]
        model.layers.{L}.mlp.experts.gate_and_up_projs_global   float32        [n_experts, 2 * moe_inter_dim]
        model.layers.{L}.mlp.experts.down_projs_nvfp4           uint8          [n_experts, hidden, moe_inter_dim / 2]
        model.layers.{L}.mlp.experts.down_projs_scales          float8_e4m3fn  [n_experts, hidden, moe_inter_dim / 16]
        model.layers.{L}.mlp.experts.down_projs_global          float32        [n_experts, hidden]

    The per-tensor scale is kept once per output row (``*_global``) so the fused gate/up parameter carries the
    two projections' scales exactly. During a checkpoint load the codes and block scales are exposed as
    per-expert views into the model's own storage (DCP writes the checkpoint bytes straight through them,
    including the EP-sharded path), and the 0-dim ``weight_scale_2`` entries are read into scalars that
    ``from_hf`` expands per row.
    """

    def __init__(
        self,
        config: "BeamConfig",
        moe_config: MoEConfig,
        backend: BackendConfig,
        dtype: torch.dtype = torch.float32,
        expert_storage_format: str = "bf16",
    ) -> None:
        super().__init__(config, moe_config, backend, dtype)
        self.expert_storage_format = "bf16"
        self.set_expert_storage_format(expert_storage_format)

    def expected_expert_tensors(self) -> dict[str, CheckpointTensorSpec]:
        """Return the packed expert tensors of the layers the checkpoint's quantization config makes NVFP4."""
        expected: dict[str, CheckpointTensorSpec] = {}
        for layer in nvfp4_expert_layers(self.config):
            expected.update(self._modelopt_nvfp4_expert_tensors(f"model.layers.{layer}.mlp.experts"))
        return expected

    # ------------------------------------------------------------------
    # to_hf: grouped packed parameters -> per-expert ModelOpt tensors
    # ------------------------------------------------------------------

    def convert_single_tensor_to_hf(self, fqn: str, tensor: Any, **kwargs) -> list[tuple[str, Any]]:
        """Convert one native tensor to the HF layout, splitting packed NVFP4 experts per expert.

        Packed expert parameters (``*_nvfp4`` / ``*_scales`` / ``*_global``) only exist on NVFP4-resident
        modules, so they are mapped regardless of the selected storage format; everything else follows the
        Qwen3-MoE conversion.
        """
        packed = self._convert_nvfp4_expert_to_hf(
            fqn, tensor, for_checkpoint_load=kwargs.get("for_checkpoint_load", False)
        )
        if packed is None:
            return super().convert_single_tensor_to_hf(fqn, tensor, **kwargs)
        exclude_key_regex = kwargs.get("exclude_key_regex")
        if exclude_key_regex:
            packed = [(k, v) for k, v in packed if not re.match(exclude_key_regex, k)]
        return packed

    # ------------------------------------------------------------------
    # from_hf: per-expert ModelOpt tensors -> grouped packed parameters
    # ------------------------------------------------------------------

    def from_hf(
        self,
        hf_state_dict: dict[str, Any],
        device_mesh: DeviceMesh | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Convert an HF checkpoint to the native format.

        With NVFP4 expert storage the per-expert packed tensors are aggregated first (see
        ``_aggregate_nvfp4_experts``); every other key, including LoRA adapters, follows the Qwen3-MoE path.
        """
        if self.expert_storage_format != "nvfp4":
            return super().from_hf(hf_state_dict, device_mesh=device_mesh, **kwargs)
        for key in hf_state_dict:
            if f".{self._expert_path_segment}." in key and key.endswith(".weight"):
                self._uses_model_prefix = key.startswith("model.")
                break
        packed, view_loaded = self._aggregate_nvfp4_experts(hf_state_dict, device_mesh)
        state_dict = super().from_hf(hf_state_dict, device_mesh=device_mesh, **kwargs)
        state_dict.update(packed)
        if view_loaded:
            self._inplace_loaded_native_keys -= view_loaded
            self._view_loaded_native_keys = self.view_loaded_native_keys | view_loaded
        return state_dict
