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

"""MXFP4-resident expert LoRA implementations."""

import torch

from nemo_automodel.components._peft.lora_experts import GroupedExpertsDeepEPLoRA, GroupedExpertsLoRA, LoraAInitMethod
from nemo_automodel.components.moe.experts import GroupedExperts, GroupedExpertsDeepEP
from nemo_automodel.components.moe.quantized_experts import MXFP4ExpertStorageMixin


class GroupedExpertsLoRAMXFP4(MXFP4ExpertStorageMixin, GroupedExpertsLoRA):
    """GroupedExperts + LoRA with the frozen base weights resident in packed mxfp4.

    The base gate/up and down projections are stored as packed fp4-e2m1 int8 plus
    ``float8_e8m0fnu`` block scales (checkpoint orientation ``[n_experts, out_dim,
    in_dim]``) and dequantized on the fly inside ``MXFP4GroupedMM`` during forward
    and backward (see ``MXFP4ExpertStorageMixin``). Only the LoRA adapters (and
    optional expert biases) remain in floating point.

    Meta base weights become packed placeholders for direct checkpoint loading;
    materialized base weights are quantized immediately.
    """

    def __init__(
        self,
        orig_module: GroupedExperts,
        lora_dim: int = 8,
        alpha: int = 32,
        lora_A_init_method: LoraAInitMethod | str = "xavier",
        lora_dtype: torch.dtype | str | None = None,
    ) -> None:
        """Initialize the parent's adapters, then replace the frozen base storage."""
        with torch.device(orig_module.gate_and_up_projs.device):
            super().__init__(
                orig_module,
                lora_dim=lora_dim,
                alpha=alpha,
                lora_A_init_method=lora_A_init_method,
                lora_dtype=lora_dtype,
            )
        self._init_mxfp4_storage()


class GroupedExpertsDeepEPLoRAMXFP4(MXFP4ExpertStorageMixin, GroupedExpertsDeepEPLoRA):
    """GroupedExpertsDeepEP + LoRA with the frozen base weights resident in packed mxfp4.

    The DeepEP fused all-to-all token dispatch is reused unchanged from
    ``GroupedExpertsDeepEPLoRA``; only the two frozen base grouped GEMMs read the packed
    fp4-e2m1 + e8m0 base weights via ``MXFP4GroupedMM`` instead of bf16. The LoRA A/B
    adapters (and optional expert biases) stay in floating point and their grouped GEMMs
    are unchanged.

    The DeepEP parent always uses native grouped MM.
    Meta bases become packed checkpoint placeholders; materialized bases
    are quantized immediately.
    """

    def __init__(
        self,
        orig_module: GroupedExpertsDeepEP,
        lora_dim: int = 8,
        alpha: int = 32,
        lora_A_init_method: LoraAInitMethod | str = "xavier",
        lora_dtype: torch.dtype | str | None = None,
    ) -> None:
        """Initialize the parent's adapters, then replace the frozen base storage."""
        with torch.device(orig_module.gate_and_up_projs.device):
            super().__init__(
                orig_module,
                lora_dim=lora_dim,
                alpha=alpha,
                lora_A_init_method=lora_A_init_method,
                lora_dtype=lora_dtype,
            )
        self._init_mxfp4_storage()
