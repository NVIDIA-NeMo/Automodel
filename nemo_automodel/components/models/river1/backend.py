# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""River-1 execution options."""

from dataclasses import dataclass, field
from typing import Literal

from nemo_automodel.components.models.common import BackendConfig


@dataclass(kw_only=True)
class River1BackendConfig(BackendConfig):
    """Select the residual mixing implementation independently of attention.

    Attributes:
        mhc: Use FP32 PyTorch operations or TileKernels for four-stream BF16
            read, Sinkhorn normalization and residual update on CUDA.
        fused: Run the fast training path: compiled elementwise chains, causal-conv1d short
            convolutions, an mHC projection on BF16 tensor cores, one attention layout per
            batch, router weights inside the expert activation, and one FSDP group for the
            FP32 controllers of all blocks.
        checkpoint_free_layers: One count per pipeline stage. Under activation checkpointing
            with expert parallelism, that many layers at the end of the stage keep their
            activations. Later stages hold fewer microbatches and can afford more.
    """

    mhc: Literal["torch", "tile_kernels"] = "torch"
    fused: bool = False
    checkpoint_free_layers: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.mhc not in ("torch", "tile_kernels"):
            raise ValueError(f"Unsupported River-1 mHC implementation {self.mhc!r}")


def is_fused(backend: BackendConfig | None) -> bool:
    """Whether the backend selects River-1's fused training path."""
    return isinstance(backend, River1BackendConfig) and backend.fused
