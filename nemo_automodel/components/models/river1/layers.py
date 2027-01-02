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

"""Training layers for River-1's gated norms, document convolution, and residual streams.

Architecture reference (modeling_river1.py)
https://huggingface.co/riverai-org/River-1-Base/tree/ddbd2d063c14c2d8f905eba3088f02e3214776cc
River-1 Open Model License Agreement, Copyright © River AI Inc.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.sinkhorn import sinkhorn_normalize_tile_kernels, sinkhorn_normalize_torch
from nemo_automodel.components.models.inkling2.context_parallel import gather_preceding
from nemo_automodel.components.models.river1 import fused
from nemo_automodel.components.models.river1.backend import River1BackendConfig, is_fused
from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.mhc import TilePost, split_projection, tile_mhc_available, tile_read


def river_rms_norm(x: Tensor, eps: float, weight: Tensor | None = None) -> Tensor:
    """Use the reference reduction order before rounding the normalized activations.

    Args:
        x: Activations [..., width].
        eps: Stability constant added to the FP32 mean square.
        weight: Optional channel scales [width] applied in FP32.

    Returns:
        Normalized activations in the shape and dtype of the input.
    """
    values = x.float()
    scaled = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
    if weight is not None:
        scaled = scaled * weight.float()
    return scaled.to(x.dtype)


class River1RMSNorm(nn.Module):
    """Apply learned RMS normalization with FP32 reductions and scaling."""

    def __init__(self, dim: int, eps: float, fused: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.fused = fused

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def forward(self, x: Tensor) -> Tensor:
        """Normalize the last dimension of an activation [..., H], preserving shape and dtype."""
        if self.fused:
            return fused.compiled(fused.rms_norm)(x, self.weight, self.eps)
        return river_rms_norm(x, self.eps, self.weight)


class River1NormGate(nn.Module):
    """Compute the feature-wise gate for a normalized activation."""

    def __init__(self, dim: int, rank: int, fused: bool = False) -> None:
        super().__init__()
        self.w_down = nn.Parameter(torch.empty(dim, rank))
        self.w_up = nn.Parameter(torch.empty(rank, dim))
        self.fused = fused
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.w_down, std=self.w_down.size(0) ** -0.5)
        nn.init.normal_(self.w_up, std=self.w_up.size(0) ** -0.5)

    def forward(self, y: Tensor) -> Tensor:
        """Return one sigmoid gate per feature of the normalized input [..., H]."""
        hidden = F.silu(torch.matmul(y, self.w_down.to(y.dtype)))
        return torch.matmul(hidden, self.w_up.to(y.dtype)).sigmoid()


def gated_norm(x: Tensor, norm: River1RMSNorm, gate: River1NormGate | None) -> Tensor:
    """Normalize [..., H] and apply the optional low-rank gate."""
    y = norm(x)
    if gate is None:
        return y
    if gate.fused:
        hidden = fused.compiled(fused.silu)(torch.matmul(y, gate.w_down.to(y.dtype)))
        return fused.compiled(fused.gate_mul)(y, torch.matmul(hidden, gate.w_up.to(y.dtype)))
    return y * gate(y)


class River1GatedRMSNorm(nn.Module):
    """Normalize embeddings and optionally apply a learned low-rank gate."""

    def __init__(self, dim: int, eps: float, gate_rank: int | None, fused: bool = False) -> None:
        super().__init__()
        self.norm = River1RMSNorm(dim, eps, fused)
        self.gated_norm = River1NormGate(dim, gate_rank, fused) if gate_rank is not None else None

    def forward(self, x: Tensor) -> Tensor:
        """Return normalized, optionally gated embeddings with the input shape [..., H]."""
        return gated_norm(x, self.norm, self.gated_norm)


class River1ShortConv(nn.Module):
    """Depthwise causal taps whose source and destination share a document ID."""

    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        self.cp_mesh: DeviceMesh | None = None
        self.weight = nn.ParameterList([nn.Parameter(torch.empty(channels)) for _ in range(kernel_size)])
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for lag, weight in enumerate(self.weight):
            nn.init.constant_(weight, float(lag == 0))

    def forward(self, x: Tensor, docs: Tensor, layout: fused.BatchLayout | None = None) -> Tensor:
        """Filter local activations [B, L, C] within global contiguous document IDs [B, S].

        A layout selects the fused kernel for unsharded rows.
        """
        if layout is not None:
            return fused.fast_short_conv(x, tuple(self.weight), docs, layout)
        local_length = x.size(1)
        history = len(self.weight) - 1
        if self.cp_mesh is not None and self.cp_mesh.size() > 1 and history:
            start = self.cp_mesh.get_local_rank() * local_length
            prefix = gather_preceding(x[:, -history:], self.cp_mesh, history, differentiable=True)
            x = torch.cat((prefix, x), dim=1)
            docs = docs[:, max(0, start - history) : start + local_length]
            # Match the halo's absent leading tokens with an ID outside the real document range.
            docs = F.pad(docs, (max(0, history - start), 0), value=-1)
        y = x[:, -local_length:] * self.weight[0].to(x.dtype)
        for lag in range(1, min(len(self.weight), x.size(1))):
            count = min(local_length, x.size(1) - lag)
            source = x[:, -count - lag : -lag]
            same_doc = docs[:, -count:] == docs[:, -count - lag : -lag]
            tap = (source * self.weight[lag].to(x.dtype)).masked_fill(~same_doc.unsqueeze(-1), 0)
            y = y + F.pad(tap, (0, 0, local_length - count, 0))
        return y


def _softcap(logits: Tensor, cap: float | None) -> Tensor:
    if cap is None:
        return logits
    return logits * torch.rsqrt(1 + (logits / cap).square())


def _read_streams(
    x: Tensor, logits: Tensor, config: River1Config, use_tile: bool = False, use_fused: bool = False
) -> Tensor:
    if config.mhc_pre_simplex:
        weights = logits.softmax(-1)
    else:
        weights = _softcap(logits, config.mhc_pre_softcap).sigmoid() + config.mhc_eps
    if use_fused:
        return fused.compiled(fused.mhc_read)(x, weights)
    if use_tile:
        return tile_read(x, weights)
    return (weights.unsqueeze(-1) * x.float()).sum(-2).to(x.dtype)


def _stream_logits(x: Tensor, projection: Tensor, eps: float) -> Tensor:
    flat = x.flatten(-2).float()
    inverse_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
    return F.linear(flat, projection.float()) * inverse_rms


def _fused_stream_logits(x: Tensor, projection: Tensor, eps: float) -> Tensor:
    if x.dtype == torch.bfloat16:
        return split_projection(x, projection, eps)
    return _stream_logits(x, projection, eps)


class River1MHC(nn.Module):
    """Mix residual streams into the sublayer input and distribute its output."""

    def __init__(self, config: River1Config, backend: BackendConfig | None = None):
        super().__init__()
        self.config = config
        self.use_tile = isinstance(backend, River1BackendConfig) and backend.mhc == "tile_kernels"
        self.fused = is_fused(backend) and config.mhc_pre_simplex and config.mhc_post_softcap is not None
        if self.use_tile and not tile_mhc_available():
            raise RuntimeError("River-1 mHC requires TileKernels with pre-mix, Sinkhorn and post kernels")
        n = config.mhc_streams
        self.projection = nn.Parameter(torch.empty(n * (n + 2), n * config.hidden_size, dtype=torch.float32))
        self.scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        self.pre_bias = nn.Parameter(torch.empty(n, dtype=torch.float32))
        self.post_bias = nn.Parameter(torch.empty(n, dtype=torch.float32))
        self.residual_bias = nn.Parameter(torch.empty(n, n, dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.projection, std=self.projection.size(1) ** -0.5)
        nn.init.constant_(self.scale, 0.01)
        nn.init.zeros_(self.pre_bias)
        nn.init.zeros_(self.post_bias)
        bias = self.residual_bias
        if isinstance(bias, DTensor):
            # On the global diagonal, local_col - local_row equals row_offset - col_offset.
            _, (row_offset, col_offset) = compute_local_shape_and_global_offset(
                bias.shape, bias.device_mesh, bias.placements
            )
            with torch.no_grad():
                shard = bias.to_local()
                shard.zero_()
                shard.diagonal(offset=row_offset - col_offset).fill_(1)
        else:
            nn.init.eye_(bias)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Read a sublayer input from hidden streams [B, S, N, H].

        Returns:
            Read activations [B, S, H] in the input dtype, FP32 branch gates [B, S, N],
            and FP32 transport weights [B, S, N, N] indexed by source then destination.
        """
        config = self.config
        n = config.mhc_streams
        with torch.autocast(device_type=x.device.type, enabled=False):
            if self.fused:
                projected = _fused_stream_logits(x, self.projection, config.layer_norm_eps)
                weights, post, comb = fused.compiled(fused.mhc_gates)(
                    projected, self.scale, self.pre_bias, self.post_bias, self.residual_bias, config.mhc_post_softcap
                )
                normalize = sinkhorn_normalize_tile_kernels if self.use_tile else sinkhorn_normalize_torch
                comb = normalize(comb, config.mhc_sinkhorn_iters, config.mhc_eps)
                return fused.compiled(fused.mhc_read)(x, weights), post, comb
            projected = _stream_logits(x, self.projection, config.layer_norm_eps)
            pre, post, comb = projected.split((n, n, n * n), dim=-1)
            read = _read_streams(x, pre * self.scale[0] + self.pre_bias, config, self.use_tile)
            post = 2 * _softcap(post * self.scale[1] + self.post_bias, config.mhc_post_softcap).sigmoid()
            comb = comb.unflatten(-1, (n, n)) * self.scale[2] + self.residual_bias
            normalize = sinkhorn_normalize_tile_kernels if self.use_tile else sinkhorn_normalize_torch
            comb = normalize(comb, config.mhc_sinkhorn_iters, config.mhc_eps)
        return read, post, comb

    def post(self, x: Tensor, branch: Tensor, post: Tensor, comb: Tensor) -> Tensor:
        """Update streams [B, S, N, H] and preserve their input dtype.

        Args:
            x: Residual streams [B, S, N, H].
            branch: Sublayer output [B, S, H].
            post: FP32 branch gates [B, S, N].
            comb: FP32 source-to-destination transport weights [B, S, N, N].
        """
        with torch.autocast(device_type=x.device.type, enabled=False):
            if self.use_tile:
                return TilePost.apply(x, branch, post, comb)
            mixed = comb.transpose(-1, -2) @ x.float()
            return (mixed + post.unsqueeze(-1) * branch.float().unsqueeze(-2)).to(x.dtype)


class River1FinalMHC(nn.Module):
    """Learn one readout over the final residual streams."""

    def __init__(self, config: River1Config, fused: bool = False) -> None:
        super().__init__()
        self.config = config
        n = config.mhc_streams
        self.projection = nn.Parameter(torch.empty(n, n * config.hidden_size, dtype=torch.float32))
        self.scale = nn.Parameter(torch.empty(1, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(n, dtype=torch.float32))
        self.fused = fused
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.projection, std=self.projection.size(1) ** -0.5)
        nn.init.constant_(self.scale, 0.01)
        nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Reduce final streams [B, S, N, H] to hidden activations [B, S, H] in the input dtype."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            if self.fused:
                logits = _fused_stream_logits(x, self.projection, self.config.layer_norm_eps)
                return _read_streams(x, logits * self.scale + self.bias, self.config, use_fused=True)
            logits = _stream_logits(x, self.projection, self.config.layer_norm_eps)
            return _read_streams(x, logits * self.scale + self.bias, self.config)


class River1FinalBlock(nn.Module):
    """Collapse streams, normalize, and optionally gate the readout."""

    def __init__(self, config: River1Config, fused: bool = False) -> None:
        super().__init__()
        self.mhc = River1FinalMHC(config, fused)
        self.norm = River1RMSNorm(config.hidden_size, config.layer_norm_eps, fused)
        self.gated_norm = (
            River1NormGate(config.hidden_size, config.gated_norm_rank, fused)
            if "readout" in config.gated_norm_sites
            else None
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return normalized readout features [B, S, H] for the final streams [B, S, N, H]."""
        return gated_norm(self.mhc(x), self.norm, self.gated_norm)
