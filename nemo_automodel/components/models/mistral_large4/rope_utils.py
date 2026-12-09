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

"""Mistral Large 4 rotary, SSMax and RMSNorm numerics.

The operations follow the precision and operation order of the released Transformers 5.22.2
implementation (``transformers.models.mistral_large4`` and its Pixtral vision tower):
tables and normalization statistics are computed in FP32, while rotations, SSMax
scaling and the RMSNorm weight product run in the activation dtype.
"""

import math

import torch
from torch import nn

from nemo_automodel.components.models.mistral_large4.config import MistralLarge4Config


class MistralLarge4Rotary(nn.Module):
    """Shared learnable LeRoPE frequencies; build angles in FP32 after dtype casts.

    The YaRN inverse frequencies are blended before the LeRoPE scale is applied,
    as in the released implementation, so the FP32 angles round identically.
    """

    def __init__(self, config: MistralLarge4Config) -> None:
        super().__init__()
        self.config = config
        self.alpha = nn.Parameter(torch.zeros(config.qk_rope_head_dim // 2, dtype=torch.float32))

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Build differentiable interleaved YaRN tables.

        Args:
            positions: Integer tensor of shape [tokens] containing document-relative positions.

        Returns:
            FP32 cosine and sine tensors, each of shape [tokens, rotary_dim / 2].
            No low-precision frequency buffer is retained between calls.
        """
        c = self.config
        dim = c.qk_rope_head_dim
        pos_freq = c.rope_theta ** (torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32) / dim)
        low = math.floor(
            dim
            * math.log(c.yarn_original_max_position_embeddings / (c.yarn_beta_fast * 2 * math.pi))
            / (2 * math.log(c.rope_theta))
        )
        high = math.ceil(
            dim
            * math.log(c.yarn_original_max_position_embeddings / (c.yarn_beta_slow * 2 * math.pi))
            / (2 * math.log(c.rope_theta))
        )
        low, high = max(low, 0), min(high, dim - 1)
        ramp = (
            (torch.arange(dim // 2, device=positions.device, dtype=torch.float32) - low)
            / (high - low if high != low else 0.001)
        ).clamp(0, 1)
        extrapolation_weight = 1 - ramp
        inv_freq = (1.0 / (c.yarn_factor * pos_freq)) * (1 - extrapolation_weight) + (
            1.0 / pos_freq
        ) * extrapolation_weight
        freq = inv_freq * self.alpha.float().exp()
        angles = positions.float()[:, None] * freq[None, :]
        return angles.cos(), angles.sin()


def apply_interleaved_rope(x: torch.Tensor, tables: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Rotate adjacent channel pairs in the activation dtype, as the released implementation does.

    Args:
        x: Tensor of shape [tokens, heads, rotary_dim] or [tokens, rotary_dim], channel pairs
            (2i, 2i + 1) rotated by angle i.
        tables: FP32 cosine and sine tensors of shape [tokens, rotary_dim / 2], rounded to x.dtype.

    Returns:
        Independent tensor with x's shape and dtype holding the rotated even channels followed by
        the rotated odd channels. Queries and keys share this layout, so their dot products are
        unchanged by it; it also fixes the summation order of those dot products to the reference.
    """
    cos, sin = (table.to(x.dtype) for table in tables)
    if x.ndim == 3:
        cos, sin = cos[:, None], sin[:, None]
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.cat((even * cos - odd * sin, odd * cos + even * sin), -1)


class SSMax(nn.Module):
    """Per-head s * log(position + 1) + b in the query's compute dtype."""

    def __init__(self, heads: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.s = nn.Parameter(torch.zeros(heads, dtype=dtype))
        self.b = nn.Parameter(torch.ones(heads, dtype=dtype))

    def forward(self, q: torch.Tensor, log_positions: torch.Tensor) -> torch.Tensor:
        """Scale a query without modifying storage shared with another consumer.

        Args:
            q: Tensor of shape [tokens, heads, head_dim].
            log_positions: FP32 tensor of shape [tokens].

        Returns:
            Independent tensor of shape [tokens, heads, head_dim] in q.dtype.
        """
        scale = log_positions.to(q.dtype)[:, None] * self.s.to(q.dtype)[None, :] + self.b.to(q.dtype)[None, :]
        return q * scale[..., None]


class MistralLarge4RMSNorm(nn.Module):
    """RMSNorm with FP32 statistics and the weight product in the activation dtype."""

    def __init__(self, dim: int, *, eps: float, dtype: torch.dtype) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize in FP32, round to x.dtype, then scale by the weight.

        Args:
            x: Floating tensor of shape [..., dim], with arbitrary leading dimensions.

        Returns:
            Independent tensor with x's shape and the dtype of ``weight * x``.
        """
        hidden = x.float()
        hidden = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * hidden.to(x.dtype)
