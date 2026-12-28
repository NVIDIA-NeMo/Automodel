# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Released BF16 GLM-5.4 tensor names and split-expert checkpoint layout."""

import re

import torch
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.glm_loop.config import GlmLoopTextConfig
from nemo_automodel.components.models.glm_moe_dsa.state_dict_adapter import GlmMoeDsaStateDictAdapter
from nemo_automodel.components.moe.config import MoEConfig

_PEFT_PREFIX = "base_model.model."
_TEXT_MODULE = re.compile(r"^model\.(?=layers\.|norm(?:\.|$)|embed_tokens(?:\.|$)|loop_damp_gates\.)")
_LAYER = re.compile(r"^model\.language_model\.layers\.(\d+)\.")
_RELEASE_GATE = re.compile(r"^loop_region_gate_1_(\d+)\.")
_NATIVE_GATE = re.compile(r"^model\.loop_damp_gates\.(\d+)\.(weight|bias)$")


def _hf_key(name: str) -> str:
    """Convert full state keys, preserving the PEFT wrapper around module names."""
    if match := _NATIVE_GATE.fullmatch(name):
        return f"loop_region_gate_1_{match[1]}.{match[2]}"
    prefix = _PEFT_PREFIX if name.startswith(_PEFT_PREFIX) else ""
    return prefix + _TEXT_MODULE.sub("model.language_model.", name.removeprefix(prefix))


def _native_key(name: str) -> str:
    """Restore the native decoder prefix for both base and LoRA checkpoint keys."""
    if match := _RELEASE_GATE.match(name):
        return f"model.loop_damp_gates.{match[1]}." + name[match.end() :]
    prefix = _PEFT_PREFIX if name.startswith(_PEFT_PREFIX) else ""
    key = name.removeprefix(prefix)
    return prefix + (
        "model." + key.removeprefix("model.language_model.") if key.startswith("model.language_model.") else key
    )


class GlmLoopStateDictAdapter(GlmMoeDsaStateDictAdapter):
    """Load the BF16 decoder and vision tower, and export their released tensor names.

    Expert DCP destinations are shared with the GLM split-expert loader. Rename its
    outputs after splitting so the in-place write record always uses native names.
    """

    _supports_low_memory_dcp_load = True

    def __init__(
        self,
        config: GlmLoopTextConfig,
        moe_config: MoEConfig,
        backend: BackendConfig,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__(config, moe_config, backend, dtype)

    @property
    def _v5_peft_target_parameters(self) -> tuple[str, ...]:
        """HF's native GLM-5.4 experts use the fused Transformers-v5 parameter layout."""
        return ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")

    def from_hf(
        self,
        hf_state_dict: dict[str, torch.Tensor],
        device_mesh: DeviceMesh | None = None,
        **kwargs: bool | str | None,
    ) -> dict[str, torch.Tensor]:
        """Convert HF weights or LoRA tensors, ignoring the checkpoint-only MTP layer."""
        renamed = {}
        for key, value in hf_state_dict.items():
            if (match := _LAYER.match(key)) and int(match[1]) >= self.config.num_hidden_layers:
                continue
            if key.endswith("_scale_inv"):
                raise ValueError("GLM-5.4 requires the released BF16 checkpoint")
            renamed[_native_key(key)] = value
        return self._from_hf_w_merged_experts(renamed, device_mesh)

    def convert_single_tensor_to_hf(
        self, fqn: str, tensor: torch.Tensor, *, exclude_key_regex: str | None = None, **kwargs: bool
    ) -> list[tuple[str, torch.Tensor]]:
        """Split native experts and map the resulting tensors into the HF namespace."""
        # The checkpoint loader requests quantization=True even for BF16 weights.
        result = super().convert_single_tensor_to_hf(fqn, tensor, **{**kwargs, "quantization": False})
        mapped = [(_hf_key(key), value) for key, value in result]
        if exclude_key_regex:
            mapped = [(key, value) for key, value in mapped if not re.match(exclude_key_regex, key)]
        return mapped

    def map_peft_target_module_to_hf(self, name: str, *, v4_compatible: bool = False) -> str:
        """Return the runtime HF module path used in adapter_config.json."""
        return _hf_key(name)
