# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Inkling2 runtime kernel selection."""

from dataclasses import dataclass
from typing import Literal, get_args

from nemo_automodel.components.models.common import AttentionBackend, BackendConfig

SwiGLUBackward = Literal["auto", "eager", "tiled", "triton"]


@dataclass(kw_only=True)
class Inkling2BackendConfig(BackendConfig):
    """Select the capped SwiGLU backward independently of the forward and other FP32 chains.

    Attributes:
        swiglu_backward: ``auto`` prefers Triton when this model enables ``compile_norm``
            and otherwise uses ``tiled``. ``triton`` prefers the one-pass CUDA kernel even
            without compilation. Both fall back to ``tiled`` for unsupported inputs or
            missing Triton. ``tiled`` bounds eager scratch on large routed batches;
            ``eager`` always runs the original full-batch derivative.
    """

    attn: AttentionBackend = "eager"
    linear: Literal["torch", "te", "quack"] = "torch"
    rms_norm: Literal["torch", "torch_fp32", "te", "quack"] = "torch"
    experts: Literal["torch", "te", "gmm", "torch_mm", "torch_mm_mxfp8"] = "torch"
    dispatcher: Literal["torch", "deepep", "hybridep", "uccl_ep", "nccl_ep", "mok"] = "torch"
    swiglu_backward: SwiGLUBackward = "auto"

    def __post_init__(self) -> None:
        super().__post_init__()
        choices = get_args(SwiGLUBackward)
        if self.swiglu_backward not in choices:
            raise ValueError(f"Unsupported swiglu_backward={self.swiglu_backward!r}; expected one of {choices}.")
