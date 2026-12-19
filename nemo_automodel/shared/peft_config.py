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

"""PEFT configuration without adapter or distributed runtime dependencies."""

from dataclasses import dataclass, field
from typing import Literal

import torch


@dataclass
class PeftConfig:
    """Declarative adapter settings shared by execution and checkpoint boundaries."""

    target_modules: list[str] | str | None = field(default_factory=list)
    exclude_modules: list[str] | str | None = field(default_factory=list)
    match_all_linear: bool = False
    dim: int = 8
    alpha: int = 32
    # Note: we currently support DoRA for nn.Linear only.
    use_dora: bool = False
    dropout: float = 0.0
    dropout_position: Literal["pre", "post"] = "post"
    lora_A_init: str = "xavier"
    lora_dtype: torch.dtype | str | None = None
    use_memory_efficient_lora: bool = True
    use_triton: bool = False
    moe_rank_scaling: bool = False
    # Storage mode, not a torch dtype: "unquantized" uses the ordinary floating-point
    # experts with the model's configured precision (including FP32). "mxfp4"
    # stores frozen expert bases as fp4-e2m1 + e8m0 scales and requires torch_mm.
    # "nvfp4" is deprecated and converts nothing: a model whose checkpoint stores routed
    # experts as NVFP4 builds packed storage for them from the checkpoint's quantization
    # config. The value only asserts that the model did so, and is refused otherwise.
    # Packed formats require backend.experts='torch_mm' (with the torch, DeepEP or
    # HybridEP expert dispatcher) and, on several ranks, expert parallelism over the
    # whole non-pipeline mesh (ep_size == world_size // pp_size): see
    # validate_packed_expert_topology.
    expert_weight_format: Literal["unquantized", "mxfp4", "nvfp4"] = "unquantized"
