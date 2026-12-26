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

# Track 3 protocol, MIT, Copyright (c) 2024 Keller Jordan.
# https://github.com/KellerJordan/modded-nanogpt/tree/5b957bb4bc594be249c50a70e350e659b32075fb
# records/track_3_optimization/results/{20260430_adamh,20260430_muonh}/*.txt and
# {a63a68d1-24aa-4a22-af9a-224e43209ea4,1bd8db7a-f3a3-4195-856d-cab7e0816443}.txt.
# See examples/llm_pretrain/track3 for the source manifest and MIT notice.

"""Track 3's from-scratch GPT for the AutoModel pretraining recipe."""

from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from nemo_automodel.components.models.common.utils import BackendConfig


class _Projection(nn.Linear):
    """Keep FP32 masters and cast both operands to the activation dtype."""

    def forward(self, x: Tensor) -> Tensor:
        """Map ``[..., in_features]`` to ``[..., out_features]`` in ``x``'s dtype, on ``x``'s device."""
        return F.linear(x, self.weight.to(x.dtype), self.bias.to(x.dtype))


class _GainNorm(nn.Module):
    def __init__(self, width: int, *, fp32: bool) -> None:
        super().__init__()
        self.fp32 = fp32
        self.gains = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        """Normalize ``[..., width]`` over the last axis, in FP32 when ``fp32``; returns ``x``'s shape and dtype."""
        if not self.fp32:
            return F.rms_norm(x, self.gains.shape, weight=self.gains.to(x.dtype))
        return (F.rms_norm(x.float(), self.gains.shape) * self.gains).to(x.dtype)


class _HalfRotary(nn.Module):
    """Rotate half the feature pairs, with the Track 3 sign convention."""

    def __init__(self, head_dim: int) -> None:
        super().__init__()
        pairs = head_dim // 4
        frequencies = (1 / 1024) ** torch.linspace(0, 1, pairs, dtype=torch.float32)
        self.register_buffer("angular_freq", F.pad(frequencies, (0, pairs)))

    def forward(self, x: Tensor) -> Tensor:
        """Rotate ``[batch, seq, heads, head_dim]`` by sequence position in FP32; returns ``x``'s shape and dtype."""
        positions = torch.arange(x.shape[1], dtype=torch.float32, device=x.device)
        phases = torch.outer(positions, self.angular_freq)[None, :, None, :]
        c, s = phases.cos(), phases.sin()
        re, im = x.float().chunk(2, dim=-1)
        return torch.cat((re * c + im * s, re * (-s) + im * c), dim=-1).to(x.dtype)


class _Attention(nn.Module):
    def __init__(self, width: int, head_dim: int) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.q = _Projection(width, width)
        self.k = _Projection(width, width)
        self.v = _Projection(width, width)
        self.proj = _Projection(width, width)
        self.rotary = _HalfRotary(head_dim)

    def _query_or_key(self, x: Tensor) -> Tensor:
        """Turn a ``[batch, seq, width]`` projection into normalized, rotated ``[batch, heads, seq, head_dim]``."""
        # Q/K normalization uses the activation dtype's default epsilon.
        heads = x.unflatten(-1, (-1, self.head_dim))
        return self.rotary(F.rms_norm(heads, (self.head_dim,))).transpose(1, 2)

    def forward(self, x: Tensor) -> Tensor:
        """Apply causal self-attention to ``[batch, seq, width]``; returns the same shape and dtype."""
        q = self._query_or_key(self.q(x))
        k = self._query_or_key(self.k(x))
        v = self.v(x).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=0.12)
        return self.proj(mixed.transpose(1, 2).contiguous().view_as(x))


class _FeedForward(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.fc = _Projection(width, 4 * width)
        self.proj = _Projection(4 * width, width)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the squared-ReLU MLP to ``[batch, seq, width]``; returns the same shape and dtype."""
        return self.proj(F.relu(self.fc(x)).square())


class _DecoderBlock(nn.Module):
    def __init__(self, width: int, head_dim: int, *, fp32_norm: bool) -> None:
        super().__init__()
        self.attn = _Attention(width, head_dim)
        self.mlp = _FeedForward(width)
        self.norm1 = _GainNorm(width, fp32=fp32_norm)
        self.norm2 = _GainNorm(width, fp32=fp32_norm)

    def forward(self, x: Tensor) -> Tensor:
        """Apply attention and MLP residual updates to ``[batch, seq, width]``; returns the same shape and dtype."""
        residual = x + self.attn(self.norm1(x))
        return residual + self.mlp(self.norm2(residual))


class Track3GPT(nn.Module):
    """Untied GPT trained from scratch in the Track 3 benchmark.

    Args:
        variant: Select the published initialization and residual RMSNorm precision.
        device: Destination for the CPU-created model before the final initialization pass.
        vocab_size: Padded GPT-2 vocabulary size.
        num_layers: Number of residual blocks.
        model_dim: Residual stream width.
        head_dim: Width of one attention head.
        backend: Only the native PyTorch backend matches this fixed experiment.
    """

    def __init__(
        self,
        *,
        variant: Literal["adamw", "hyperball", "muonw"],
        device: torch.device | str = "cuda",
        vocab_size: int = 50304,
        num_layers: int = 12,
        model_dim: int = 768,
        head_dim: int = 128,
        backend: BackendConfig | None = None,
    ) -> None:
        super().__init__()
        if variant not in ("adamw", "hyperball", "muonw"):
            raise ValueError(f"Unknown Track 3 variant {variant!r}")
        if head_dim <= 0 or head_dim % 4 or model_dim % head_dim:
            raise ValueError("head_dim must divide model_dim and be a positive multiple of four")
        # Submission #12 normalizes residuals and applies gains in the activation dtype.
        norm_backend = "torch" if variant == "muonw" else "torch_fp32"
        self.backend = backend or BackendConfig(
            attn="sdpa", linear="torch", rms_norm=norm_backend, rope="torch", rope_fusion=False
        )
        if (
            self.backend.attn != "sdpa"
            or self.backend.linear != "torch"
            or self.backend.rms_norm != norm_backend
            or self.backend.rope != "torch"
            or self.backend.rope_fusion
        ):
            raise ValueError(f"Track 3 requires SDPA, torch linear, {norm_backend} RMSNorm and unfused torch RoPE")
        # The reference draws the base parameters from the CPU generator in this order.
        fp32_norm = self.backend.rms_norm == "torch_fp32"
        with torch.device("cpu"):
            self.embed = nn.Embedding(vocab_size, model_dim).bfloat16()
            self.blocks = nn.ModuleList(
                _DecoderBlock(model_dim, head_dim, fp32_norm=fp32_norm) for _ in range(num_layers)
            )
            self.proj = _Projection(model_dim, vocab_size)
            self.norm1 = _GainNorm(model_dim, fp32=fp32_norm)
            self.norm2 = _GainNorm(model_dim, fp32=fp32_norm)
        self.to(device)
        self._initialize(variant)

    @torch.no_grad()
    def _initialize(self, initialization: str) -> None:
        if initialization == "muonw":
            # The tuned Muon submission redraws parameters on the target device,
            # including the unit gains. Keep the same RNG advancement.
            for name, param in self.named_parameters():
                if name.endswith("bias") or "proj.weight" in name:
                    param.zero_()
                elif name.endswith("gains"):
                    param.normal_(mean=1, std=0)
                elif name == "embed.weight":
                    param.normal_()
                else:
                    param.normal_(std=0.33**0.5 / param.shape[-1] ** 0.5)
            return

        self.proj.weight.zero_()
        self.proj.bias.zero_()
        for block in self.blocks:
            block.attn.proj.bias.zero_()
            block.mlp.proj.bias.zero_()
            if initialization == "hyperball":
                block.attn.proj.weight.mul_(1.25)
                block.mlp.fc.weight.mul_(1.5)
                block.mlp.proj.weight.mul_(3.0)
            else:
                block.attn.proj.weight.zero_()
                block.mlp.proj.weight.zero_()

    def forward(self, input_ids: Tensor, labels: Tensor | None = None) -> Tensor:
        """Return soft-capped logits or summed cross-entropy on already shifted labels.

        The model is a plain module on one device (replicated per rank under DDP) and computes BF16 activations.

        Args:
            input_ids: Integer token ids of shape ``[batch, seq]`` on the model's device.
            labels: Optional int64 next-token ids of shape ``[batch, seq]`` on the same device.

        Returns:
            FP32 logits of shape ``[batch, seq, vocab_size]`` without ``labels``; otherwise the FP32 scalar sum
            of token cross-entropy.
        """
        x = self.norm1(self.embed(input_ids))
        for block in self.blocks:
            x = block(x)
        logits = self.proj(self.norm2(x)).float()
        logits = 15 * logits * (logits.square() + 225).rsqrt()
        if labels is None:
            return logits
        return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum")
