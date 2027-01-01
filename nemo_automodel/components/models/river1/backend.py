# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""River-1 execution options."""

from dataclasses import dataclass
from typing import Literal

from nemo_automodel.components.models.common import BackendConfig


@dataclass(kw_only=True)
class River1BackendConfig(BackendConfig):
    """Select the residual mixing implementation independently of attention.

    Attributes:
        mhc: Use FP32 PyTorch operations or TileKernels for four-stream BF16
            read, Sinkhorn normalization and residual update on CUDA.
    """

    mhc: Literal["torch", "tile_kernels"] = "torch"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.mhc not in ("torch", "tile_kernels"):
            raise ValueError(f"Unsupported River-1 mHC implementation {self.mhc!r}")
