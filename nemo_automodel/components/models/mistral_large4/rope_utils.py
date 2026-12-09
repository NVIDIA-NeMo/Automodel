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

"""Mistral Large 4 rotary, SSMax and normalization numerics.

The operations follow the precision and operation order of the released Transformers 5.22.2
implementation (``transformers.models.mistral_large4`` and its Pixtral vision tower):
tables and normalization statistics are computed in FP32, while rotations, SSMax
scaling and the RMSNorm weight product run in the activation dtype. The indexer key
LayerNorm alone runs entirely in FP32, with FP32 parameters; on CUDA it is bitwise equal
to the released BF16 LayerNorm, and on CPU it differs by at most one BF16 ulp.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from nemo_automodel.components.models.mistral_large4.config import MistralLarge4Config


class MistralLarge4Rotary(nn.Module):
    """Fixed LeRoPE frequency scales; build angles in FP32 after dtype casts.

    ``alpha`` is a persistent FP32 buffer loaded from the checkpoint and never trained,
    as in the released implementation. The YaRN inverse frequencies are blended before
    the LeRoPE scale is applied, so the FP32 angles round identically to the release.
    """

    def __init__(self, config: MistralLarge4Config) -> None:
        super().__init__()
        self.config = config
        self.register_buffer("alpha", torch.zeros(config.qk_rope_head_dim // 2, dtype=torch.float32))

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Build interleaved YaRN tables.

        Args:
            positions: Integer tensor of shape [tokens] containing document-relative positions.

        Returns:
            FP32 cosine and sine tensors, each of shape [tokens, rotary_dim / 2], without
            autograd history. No low-precision frequency buffer is retained between calls.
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


class FP32LayerNorm(nn.LayerNorm):
    """Normalize indexer keys with FP32 parameters and FP32 arithmetic."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize in FP32 and restore the input activation dtype.

        Args:
            x: Tensor of shape [..., index_dim], with arbitrary leading dimensions.

        Returns:
            Independent tensor with the input shape and dtype. Parameters compute in
            FP32 also when FSDP gathers them in the enclosing layer's BF16.
        """
        weight, bias = self.weight.float(), self.bias.float()
        return F.layer_norm(x.float(), self.normalized_shape, weight, bias, self.eps).to(x.dtype)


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
