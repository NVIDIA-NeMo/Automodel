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

"""NVFP4-resident expert LoRA implementations."""

from typing import ClassVar

import torch

from nemo_automodel.components._peft.lora_experts import GroupedExpertsDeepEPLoRA, GroupedExpertsLoRA, LoraAInitMethod
from nemo_automodel.components.moe.quantized_experts import (
    GroupedExpertsDeepEPNVFP4,
    GroupedExpertsNVFP4,
    NVFP4ExpertStorageMixin,
)


class GroupedExpertsLoRANVFP4(NVFP4ExpertStorageMixin, GroupedExpertsLoRA):
    """GroupedExperts + LoRA with the frozen base weights resident in packed NVFP4.

    The base gate/up and down projections are stored in the ModelOpt NVFP4 checkpoint format: packed
    fp4-e2m1 uint8, ``float8_e4m3fn`` block scales and fp32 per-row tensor scales, in the checkpoint
    orientation ``[n_experts, out_dim, in_dim]``. ``NVFP4GroupedMM`` dequantizes them on the fly during
    forward and backward (see ``NVFP4ExpertStorageMixin``). Only the LoRA adapters (and optional expert
    biases) remain in floating point.

    The packed base weights are created empty and filled by the standard base-checkpoint load from the
    NVFP4 checkpoint through the model's state-dict adapter; unquantized weights are not converted.
    """

    _sums_top_k_after_ep_reduce: ClassVar[bool] = False
    _placeholder_weights_after_down: ClassVar[bool] = False

    def __init__(
        self,
        orig_module: GroupedExpertsNVFP4,
        lora_dim: int = 8,
        alpha: int = 32,
        lora_A_init_method: LoraAInitMethod | str = "xavier",
        lora_dtype: torch.dtype | str | None = None,
    ) -> None:
        """Initialize the parent's adapters, then take over the packed base storage of ``orig_module``.

        ``orig_module`` holds the packed experts that a model built for its NVFP4 checkpoint.
        """
        with torch.device(self._packed_device(orig_module)):
            super().__init__(
                orig_module,
                lora_dim=lora_dim,
                alpha=alpha,
                lora_A_init_method=lora_A_init_method,
                lora_dtype=lora_dtype,
            )
        self._adopt_nvfp4_storage(orig_module)


class GroupedExpertsDeepEPLoRANVFP4(NVFP4ExpertStorageMixin, GroupedExpertsDeepEPLoRA):
    """GroupedExpertsDeepEP + LoRA with the frozen base weights resident in packed NVFP4.

    The DeepEP fused all-to-all token dispatch is reused unchanged from
    ``GroupedExpertsDeepEPLoRA``; only the two frozen base grouped GEMMs read the packed
    fp4-e2m1 + e4m3 + per-tensor-scale base weights via ``NVFP4GroupedMM`` instead of bf16. The LoRA A/B
    adapters (and optional expert biases) stay in floating point and their grouped GEMMs
    are unchanged.

    The DeepEP parent always uses native grouped MM.
    The packed bases are created empty and filled by the standard base-checkpoint load through the
    model's state-dict adapter; unquantized weights are not converted.
    """

    def __init__(
        self,
        orig_module: GroupedExpertsDeepEPNVFP4,
        lora_dim: int = 8,
        alpha: int = 32,
        lora_A_init_method: LoraAInitMethod | str = "xavier",
        lora_dtype: torch.dtype | str | None = None,
    ) -> None:
        """Initialize the parent's adapters, then take over the packed base storage of ``orig_module``.

        ``orig_module`` holds the packed experts that a model built for its NVFP4 checkpoint.
        """
        with torch.device(self._packed_device(orig_module)):
            super().__init__(
                orig_module,
                lora_dim=lora_dim,
                alpha=alpha,
                lora_A_init_method=lora_A_init_method,
                lora_dtype=lora_dtype,
            )
        self._adopt_nvfp4_storage(orig_module)
