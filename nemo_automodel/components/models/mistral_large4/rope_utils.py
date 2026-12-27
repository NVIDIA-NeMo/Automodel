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

On CUDA, the rotation and SSMax scaling of attention queries and the per-head copy of the
shared rotary key each run as one compiled kernel per pass, bitwise equal to the eager
operations. With ``BackendConfig.compile_norm``, the RMSNorm runs as one compiled kernel per
pass too; it sums the FP32 squares in another order, so a few outputs per million differ
from the eager operations, by at most two BF16 ulp. The compiled kernels round to the
activation dtype wherever the eager operations do, in the backward pass too.
``tests/unit_tests/models/mistral_large4/test_rope_utils.py`` checks these claims. On CPU
the eager operations run.
"""

import math
from collections.abc import Callable
from typing import ParamSpec

import torch
from torch import nn
from torch.nn import functional as F

from nemo_automodel.components.models.mistral_large4.config import MistralLarge4Config

_P = ParamSpec("_P")


def _compile_for_cuda(fn: Callable[_P, torch.Tensor]) -> Callable[_P, torch.Tensor]:
    """Compile an eager composition into one kernel per pass with its activation-dtype roundings.

    ``dynamic=False`` keeps head and channel widths constant, giving one graph per input width
    and autograd signature. Callers mark token dimensions with ``torch._dynamo.maybe_mark_dynamic``,
    so new token counts reuse a graph; they would otherwise recompile until Dynamo's recompile
    limit, then run eagerly. ``emulate_precision_casts`` rounds wherever the eager operations do,
    in the generated backward too.
    """
    return torch.compile(
        fn, dynamic=False, fullgraph=True, options={"emulate_precision_casts": True, "batch_invariant": True}
    )


def _mark_token_dims(*tensors: torch.Tensor, dimensions: int | list[int] = 0) -> None:
    """Mark the token axes of [tokens, ...] or [..., channels] inputs as dynamic.

    Args:
        *tensors: Inputs whose specified axes may vary between calls.
        dimensions: Token axis or axes to mark.
    """
    if torch.compiler.is_compiling():
        # An enclosing torch.compile has already started tracing these inputs.
        return
    for tensor in tensors:
        torch._dynamo.maybe_mark_dynamic(tensor, dimensions)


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


def scale_query(q: torch.Tensor, log_positions: torch.Tensor, s: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Apply SSMax, ``q * (s * log(position + 1) + b)`` per head, in q.dtype.

    Args:
        q: Tensor of shape [tokens, heads, head_dim].
        log_positions: FP32 tensor of shape [tokens].
        s: Per-head scale of shape [heads].
        b: Per-head bias of shape [heads].

    Returns:
        Independent tensor of shape [tokens, heads, head_dim] in q.dtype.
    """
    scale = log_positions.to(q.dtype)[:, None] * s.to(q.dtype)[None, :] + b.to(q.dtype)[None, :]
    return q * scale[..., None]


def _rotate_and_scale_query(
    q: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    s: torch.Tensor,
    b: torch.Tensor,
    log_positions: torch.Tensor,
) -> torch.Tensor:
    """Rotate and scale queries with the same layouts as rotate_and_scale_query.

    Args:
        q: Queries [tokens, heads, head_dim].
        cos: FP32 rotary cosine table [tokens, rotary_dim / 2].
        sin: Matching rotary sine table [tokens, rotary_dim / 2].
        s: SSMax scale [heads].
        b: SSMax bias [heads].
        log_positions: FP32 log positions [tokens].

    Returns:
        Rotated and scaled queries [tokens, heads, head_dim].
    """
    nope = q.shape[-1] - 2 * cos.shape[-1]
    rotated = torch.cat((q[..., :nope], apply_interleaved_rope(q[..., nope:], (cos, sin))), -1)
    return scale_query(rotated, log_positions, s, b)


_compiled_rotate_and_scale_query = _compile_for_cuda(_rotate_and_scale_query)


def rotate_and_scale_query(
    q: torch.Tensor,
    tables: tuple[torch.Tensor, torch.Tensor],
    s: torch.Tensor,
    b: torch.Tensor,
    log_positions: torch.Tensor,
) -> torch.Tensor:
    """Rotate each head's trailing rotary channels, then apply SSMax.

    Args:
        q: Tensor of shape [tokens, heads, head_dim]; the last rotary_dim channels rotate.
        tables: FP32 cosine and sine tensors of shape [tokens, rotary_dim / 2].
        s: Per-head SSMax scale of shape [heads].
        b: Per-head SSMax bias of shape [heads].
        log_positions: FP32 tensor of shape [tokens].

    Returns:
        Independent tensor of shape [tokens, heads, head_dim] in q.dtype: apply_interleaved_rope
        on the rotary channels, then scale_query. On CUDA one compiled kernel per pass computes it,
        bitwise equal to those eager operations in both passes.
    """
    cos, sin = tables
    if not q.is_cuda:
        return _rotate_and_scale_query(q, cos, sin, s, b, log_positions)
    _mark_token_dims(q, cos, sin, log_positions)
    return _compiled_rotate_and_scale_query(q, cos, sin, s, b, log_positions)


def _append_rotary_key(k: torch.Tensor, rotary_key: torch.Tensor) -> torch.Tensor:
    """Append the shared rotary key to each head.

    Args:
        k: Non-rotary keys [tokens, heads, nope_dim].
        rotary_key: Shared rotary keys [tokens, rotary_dim].

    Returns:
        Complete keys [tokens, heads, nope_dim + rotary_dim].
    """
    return torch.cat((k, rotary_key[:, None].expand(-1, k.shape[1], -1)), -1)


_compiled_append_rotary_key = _compile_for_cuda(_append_rotary_key)


def append_rotary_key(k: torch.Tensor, rotary_key: torch.Tensor) -> torch.Tensor:
    """Append the rotary key, which all heads share, to each head's key.

    Args:
        k: Tensor of shape [tokens, heads, nope_dim].
        rotary_key: Tensor of shape [tokens, rotary_dim] in k.dtype.

    Returns:
        Independent tensor of shape [tokens, heads, nope_dim + rotary_dim]. On CUDA one compiled
        kernel per pass computes it, bitwise equal to the eager concatenation in both passes.
    """
    if not k.is_cuda:
        return _append_rotary_key(k, rotary_key)
    _mark_token_dims(k, rotary_key)
    return _compiled_append_rotary_key(k, rotary_key)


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
        return scale_query(q, log_positions, self.s, self.b)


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


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Normalize in FP32, round to x.dtype, then scale by the weight.

    Args:
        x: Floating tensor of shape [..., dim], with arbitrary leading dimensions.
        weight: Tensor of shape [dim].
        eps: Stabilizer added to the mean square.

    Returns:
        Independent tensor with x's shape and the dtype of ``weight * x``.
    """
    hidden = x.float()
    hidden = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + eps)
    return weight * hidden.to(x.dtype)


_compiled_rms_norm = _compile_for_cuda(rms_norm)


class MistralLarge4RMSNorm(nn.Module):
    """RMSNorm with FP32 statistics and the weight product in the activation dtype."""

    def __init__(self, dim: int, *, eps: float, dtype: torch.dtype, compile_norm: bool = False) -> None:
        """Create the norm.

        Args:
            dim: Size of the normalized last dimension.
            eps: Stabilizer added to the mean square.
            dtype: Weight dtype.
            compile_norm: On CUDA, compute each pass with one compiled kernel
                (``BackendConfig.compile_norm``) instead of the eager operations.
        """
        super().__init__()
        self.eps = eps
        self.compile_norm = compile_norm
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply rms_norm with this module's weight.

        Args:
            x: Floating tensor of shape [..., dim], with arbitrary leading dimensions.

        Returns:
            Independent tensor with x's shape and the dtype of ``weight * x``. With ``compile_norm``
            on CUDA, one compiled kernel per pass computes it; a few elements per million differ
            from the eager operations, by at most two BF16 ulp.
        """
        if not (self.compile_norm and x.is_cuda):
            return rms_norm(x, self.weight, self.eps)
        _mark_token_dims(x, dimensions=list(range(x.dim() - 1)))
        return _compiled_rms_norm(x, self.weight, self.eps)
