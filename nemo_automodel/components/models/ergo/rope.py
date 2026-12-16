# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source-equivalent CPU RoPE tables with a model-owned device cache.

The arithmetic contract is documented in layers.py's release provenance.
DeepSeek's shared helpers allow default-device construction and fused rotation;
Ergo requires CPU FP32 table construction and its existing complex rotation.
"""

from collections.abc import Callable
from typing import Self

import torch
from torch import nn

from nemo_automodel.components.models.ergo.config import ErgoConfig


class ErgoRotaryFrequencies(nn.Module):
    """Share one derived table across attention layers, outside checkpoint state.

    These caches deliberately are not buffers: Module.to(dtype) would cast complex
    buffers to real values, and to_empty would destroy their contents. The CPU
    master remains complex64; module transforms invalidate only the device copy.
    Construction is lazy so meta initialization allocates no frequency table.
    """

    def __init__(self, config: ErgoConfig) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.max_positions = config.max_position_embeddings
        self.theta = config.rope_theta
        self._cpu_frequencies: torch.Tensor | None = None
        self._device_frequencies: torch.Tensor | None = None

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Self:
        self._device_frequencies = None
        return super()._apply(fn, recurse=recurse)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """Select CPU-rounded complex64 frequencies on the positions' device.

        Args:
            positions: Integer IDs [batch, sequence] or packed [tokens], in
                [0, max_position_embeddings). Resets and repeated IDs are valid.

        Returns:
            Complex64 frequencies [batch, sequence, head_dim / 2] or
            [tokens, head_dim / 2], on the input device.
        """
        # Explicit device and dtype also cover CUDA/meta default-device contexts.
        # A table first used for inference must still be usable in backward.
        with torch.inference_mode(False):
            if self._cpu_frequencies is None:
                channels = torch.arange(0, self.head_dim, 2, device="cpu", dtype=torch.float32)
                inverse = 1.0 / (self.theta ** (channels / self.head_dim))
                indices = torch.arange(self.max_positions, device="cpu")
                # FP32 angles lose the low bits of large positions, which makes the rotation between two
                # tokens depend on their absolute position. Build the angles in FP64 and round the table once.
                angles = torch.outer(indices.double(), inverse.double())
                self._cpu_frequencies = torch.polar(torch.ones_like(angles), angles).to(torch.complex64)
            if self._device_frequencies is None or self._device_frequencies.device != positions.device:
                self._device_frequencies = self._cpu_frequencies.to(positions.device)
        return self._device_frequencies[positions]
