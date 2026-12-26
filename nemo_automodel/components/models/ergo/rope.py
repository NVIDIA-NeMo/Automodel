# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device-local FP32 RoPE tables following SGLang's serving arithmetic.

Source contract: https://github.com/sgl-project/sglang at revision
 d87fc00dc1bcc9593d9221ca3283ce597e580fc4, Apache-2.0,
 python/sglang/srt/layers/rotary_embedding/base.py. Table construction uses FP32
 angles and trigonometry on the execution device, including during training.
"""

from collections.abc import Callable
from typing import Self

import torch
from torch import nn

from nemo_automodel.components.models.ergo.config import ErgoConfig


class ErgoRotaryFrequencies(nn.Module):
    """Share one derived table across attention layers, outside checkpoint state.

    These caches deliberately are not buffers: Module.to(dtype) would cast complex
    buffers to real values, and to_empty would destroy their contents. The
    derived table remains complex64; module transforms invalidate the cache.
    Construction is lazy so meta initialization allocates no frequency table.
    """

    def __init__(self, config: ErgoConfig) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.max_positions = config.max_position_embeddings
        self.theta = config.rope_theta
        self._device_frequencies: torch.Tensor | None = None

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Self:
        self._device_frequencies = None
        return super()._apply(fn, recurse=recurse)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """Select FP32-rounded complex64 frequencies built on the positions' device.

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
            if self._device_frequencies is None or self._device_frequencies.device != positions.device:
                channels = torch.arange(0, self.head_dim, 2, device=positions.device, dtype=torch.float32)
                inverse = 1.0 / (self.theta ** (channels / self.head_dim))
                indices = torch.arange(self.max_positions, device=positions.device, dtype=torch.float32)
                angles = torch.outer(indices, inverse)
                self._device_frequencies = torch.complex(angles.cos(), angles.sin())
        return self._device_frequencies[positions]
