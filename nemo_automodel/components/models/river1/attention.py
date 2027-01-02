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

"""River-1 hybrid attention for training.

Architecture reference (modeling_river1.py)
https://huggingface.co/riverai-org/River-1-Base/tree/ddbd2d063c14c2d8f905eba3088f02e3214776cc
River-1 Open Model License Agreement, Copyright © River AI Inc.
"""

from bisect import bisect_right
from itertools import accumulate

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.nn import functional as F

from nemo_automodel.components.models.common.utils import BackendConfig
from nemo_automodel.components.models.inkling2.context_parallel import gather_sequence
from nemo_automodel.shared.import_utils import safe_import_from

from . import fused
from .backend import is_fused
from .config import River1Config
from .layers import River1MHC, River1NormGate, River1RMSNorm, River1ShortConv, gated_norm, river_rms_norm

_HAS_VARLEN, varlen_attn = safe_import_from("torch.nn.attention.varlen", "varlen_attn")


def _varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    docs: torch.Tensor,
    start: int,
    window: int | None,
    te_attention: nn.Module | None = None,
) -> torch.Tensor:
    """Run fused causal attention on the packed document fragments intersecting this CP rank.

    Args:
        q: Local queries [B, L, Hq, D].
        k: Global keys [B, S, Hkv, D].
        v: Global values [B, S, Hkv, D].
        positions: Global token positions [B, S], increasing within each document.
            Sliding attention requires consecutive positions within a document.
        docs: Global contiguous document IDs [B, S], unique within each batch row.
        start: First global sequence index of the local contiguous queries.
        window: Number of visible tokens, including the current token, or None for full history.
        te_attention: Optional THD Transformer Engine attention with a bottom-right causal mask.

    Returns:
        Local attended values [B, L, Hq, D] in the query dtype.
    """
    if te_attention is None and not _HAS_VARLEN:
        raise ImportError("River1 CUDA torch attention requires torch.nn.attention.varlen.varlen_attn")
    batch, length, heads, width = q.shape
    end = start + length
    document_ids = docs[:, :end]
    same_document = document_ids[:, 1:] == document_ids[:, :-1]
    steps = positions[:, 1:end] - positions[:, : end - 1]
    invalid = steps <= 0 if window is None else steps != 1
    if (same_document & invalid).any():
        raise ValueError("River1 varlen attention needs increasing positions, with unit strides for sliding attention")

    q_lengths: list[int] = []
    k_lengths: list[int] = []
    key_rows, value_rows = [], []
    for row in range(batch):
        cuts = ((~same_document[row]).nonzero().flatten() + 1).tolist()
        # Each Q fragment ends at the same document position as its K fragment.
        # Bottom-right causal masking therefore includes the preceding CP ranks' history.
        first = bisect_right(cuts, start)
        key_start = cuts[first - 1] if first else 0
        if window is not None:
            # Keep fused attention's 128-key blocks aligned to the document even
            # when a CP shard starts mid-window. Cropping at the first visible
            # key can change BF16 rounding. The window mask still excludes any
            # extra keys (at most 127) at the front of this fragment.
            discard = max(0, start - key_start - window + 1)
            key_start += discard // 128 * 128
        ends = [*cuts[first:], end]
        q_lengths.extend(b - a for a, b in zip([start, *ends[:-1]], ends, strict=True))
        k_lengths.extend(b - a for a, b in zip([key_start, *ends[:-1]], ends, strict=True))
        key_rows.append(k[row, key_start:end])
        value_rows.append(v[row, key_start:end])

    keys = key_rows[0] if batch == 1 else torch.cat(key_rows)
    values = value_rows[0] if batch == 1 else torch.cat(value_rows)
    cu_q = torch.tensor(list(accumulate(q_lengths, initial=0)), dtype=torch.int32, device=q.device)
    cu_k = torch.tensor(list(accumulate(k_lengths, initial=0)), dtype=torch.int32, device=q.device)
    queries = q.reshape(-1, heads, width)
    if te_attention is not None:
        # TE identifies separate THD allocations by their storage offsets. A CP
        # slice can be contiguous with a nonzero offset, so contiguous() alone
        # does not give it an independent base address.
        queries, keys, values = (
            t.clone(memory_format=torch.contiguous_format) if t.storage_offset() else t for t in (queries, keys, values)
        )
        return te_attention(
            queries,
            keys,
            values,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_k,
            max_seqlen_q=max(q_lengths),
            max_seqlen_kv=max(k_lengths),
            pad_between_seqs=False,
        ).reshape_as(q)
    output = varlen_attn(
        queries,
        keys,
        values,
        cu_q,
        cu_k,
        max(q_lengths),
        max(k_lengths),
        window_size=(-1 if window is None else window - 1, 0),
        enable_gqa=heads != keys.size(1),
    )
    return output.reshape_as(q)


def _rotary_angles(positions: torch.Tensor, width: int, theta: float) -> torch.Tensor:
    """Return FP64 angles [B, S, width/2] for integer positions [B, S]."""
    frequencies = theta ** (-torch.arange(0, width, 2, device=positions.device, dtype=torch.float64) / width)
    return positions.unsqueeze(-1) * frequencies


def _rotate(x: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent channels of [B, S, heads, D] with FP32 tables [B, S, 1, width/2]."""
    width = cosine.shape[-1] * 2
    even, odd = x[..., :width].float().unflatten(-1, (-1, 2)).unbind(-1)
    pair = torch.stack((cosine * even - sine * odd, sine * even + cosine * odd), dim=-1)
    return torch.cat((pair.flatten(-2).to(x.dtype), x[..., width:]), dim=-1)


def _visible(
    positions: torch.Tensor, docs: torch.Tensor, window: int | None, queries: slice = slice(None)
) -> torch.Tensor:
    """Build a [B, 1, local_queries, global_keys] mask from global [B, S] document metadata."""
    distance = positions[:, queries].unsqueeze(-1) - positions.unsqueeze(-2)
    mask = (docs[:, queries].unsqueeze(-1) == docs.unsqueeze(-2)) & (distance >= 0)
    if window is not None:
        mask = mask & (distance < window)
    return mask.unsqueeze(1)


def _ssmax(positions: torch.Tensor, docs: torch.Tensor, clipped: bool) -> torch.Tensor:
    """Compute document-relative FP32 query scales [B, S, 1, 1] from integer token metadata [B, S]."""
    starts = F.pad(docs[:, 1:] != docs[:, :-1], (1, 0), value=True)
    indices = torch.arange(docs.size(1), device=docs.device)
    start_indices = torch.where(starts, indices, 0).cummax(dim=1).values
    offsets = positions - positions.gather(1, start_indices)
    base = 1 + (offsets.float() + 1) / 2048
    if clipped:
        base = (base / 3).clamp_min(1)
    return base.pow(0.1)[:, :, None, None]


def _eager_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """FP32 attention of [B, Lq, Hq, D] over [B, Lk, Hkv, D] under a [B, 1, Lq, Lk] mask."""
    group = q.size(2) // k.size(2)
    # The released reference rounds only after the probability/value product.
    query = q.float().transpose(1, 2)
    key = k.float().repeat_interleave(group, dim=2).transpose(1, 2)
    value = v.float().repeat_interleave(group, dim=2).transpose(1, 2)
    scores = (query @ key.transpose(-1, -2)) * (q.size(-1) ** -0.5)
    probs = scores.masked_fill(~mask, -torch.inf).softmax(dim=-1)
    return (probs @ value).transpose(1, 2).to(q.dtype)


@torch.no_grad()
def batch_layout(positions: torch.Tensor, docs: torch.Tensor, config: River1Config) -> fused.BatchLayout:
    """Build the metadata that every layer of the fused path reads for unsharded rows [B, L]."""
    batch, length = docs.shape
    same = docs[:, 1:] == docs[:, :-1]
    steps = positions[:, 1:] - positions[:, :-1]
    cuts = (~same).nonzero()
    bad = (same & (steps != 1)).any().to(cuts.dtype).expand(1, 2)
    # One host transfer per batch.
    host = torch.cat((bad, cuts)).tolist()
    if host[0][0]:
        raise ValueError("River1 fused attention needs consecutive positions within a document")
    offsets = sorted({row * length for row in range(batch + 1)} | {row * length + col + 1 for row, col in host[1:]})
    angles = _rotary_angles(positions, config.rotary_dim, config.rope_theta).unsqueeze(-2)
    return fused.BatchLayout(
        segments=docs.int() if len(host) > 1 else None,
        cu_seqlens=torch.tensor(offsets, dtype=torch.int32, device=docs.device),
        max_length=max(b - a for a, b in zip(offsets, offsets[1:])),
        cosine=angles.cos().float(),
        sine=angles.sin().float(),
        scale=(
            _ssmax(positions, docs, config.global_ssmax_clipped)
            if config.global_ssmax
            else torch.ones(batch, length, 1, 1, device=docs.device)
        ),
    )


class River1Attention(nn.Module):
    """Local windowed GQA and global projected MLA with exclusive attention."""

    def __init__(self, config: River1Config, layer_idx: int, backend: BackendConfig) -> None:
        super().__init__()
        if backend.attn not in ("sdpa", "torch", "eager", "te"):
            raise ValueError(f"River1 attention supports sdpa, torch, eager or te, got {backend.attn}")
        self.cp_mesh: DeviceMesh | None = None
        self.eager = backend.attn == "eager"
        self.use_varlen = backend.attn in ("torch", "te")
        self.config = config
        self.is_global = config.is_global_layer(layer_idx)
        self.is_mla = config.is_mla_layer(layer_idx)
        self.num_heads = config.layer_num_heads(layer_idx)
        self.num_kv_heads = config.layer_num_kv_heads(layer_idx)
        self.head_dim = config.layer_head_dim(layer_idx)
        self.rotary_dim = config.layer_rotary_dim(layer_idx)
        if self.rotary_dim and config.rotary_pairs != "adjacent":
            raise ValueError("River1 rotary_pairs must be adjacent")
        if self.rotary_dim % 2 or not 0 <= self.rotary_dim <= self.head_dim:
            raise ValueError("rotary_dim must be even and fit within each attention head")
        if self.num_heads % self.num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        use_fused = is_fused(backend)
        self.dense_attention: nn.Module | None = None
        self.te_attention: nn.Module | None = None
        if backend.attn == "te":
            available, DotProductAttention = safe_import_from(
                "transformer_engine.pytorch.attention", "DotProductAttention"
            )
            if not available:
                raise ImportError("River1 backend.attn='te' requires Transformer Engine")
            # Only queries are sharded here. The first fragment can start partway
            # through a document, so align its shorter Q with the end of K/V.
            self.te_attention = DotProductAttention(
                num_attention_heads=self.num_heads,
                kv_channels=self.head_dim,
                num_gqa_groups=self.num_kv_heads,
                attention_dropout=0.0,
                qkv_format="thd",
                attn_mask_type="padding_causal_bottom_right",
                bottom_right_diagonal=True,
                window_size=(-1 if self.is_global else config.sliding_window - 1, 0),
                softmax_scale=self.head_dim**-0.5,
            )
            if use_fused:
                # One document per row needs no offsets; the dense layout skips THD bookkeeping.
                self.dense_attention = DotProductAttention(
                    num_attention_heads=self.num_heads,
                    kv_channels=self.head_dim,
                    num_gqa_groups=self.num_kv_heads,
                    attention_dropout=0.0,
                    qkv_format="bshd",
                    attn_mask_type="causal",
                    window_size=(-1 if self.is_global else config.sliding_window - 1, 0),
                    softmax_scale=self.head_dim**-0.5,
                )
        h = config.hidden_size
        self.mhc = River1MHC(config, backend)
        self.norm = River1RMSNorm(h, config.layer_norm_eps, use_fused)
        self.gated_norm = (
            River1NormGate(h, config.gated_norm_rank, use_fused) if "attention" in config.gated_norm_sites else None
        )
        query_width = self.num_heads * self.head_dim
        if config.use_lora_projections:
            self.q_proj = nn.Linear(h, query_width, bias=False)
            self.o_proj = nn.Linear(query_width, h, bias=False)
        else:
            self.w_q = nn.Parameter(torch.empty(h, query_width))
            self.w_o = nn.Parameter(torch.empty(query_width, h))
        self.attn_gate = nn.Parameter(torch.empty(h, self.num_heads))
        if self.is_mla:
            width = config.global_mla_latent_dim
            kv_width = self.num_kv_heads * self.head_dim
            if config.use_lora_projections:
                self.c_proj = nn.Linear(h, width, bias=False)
            else:
                self.w_c = nn.Parameter(torch.empty(h, width))
            self.sconv_c = River1ShortConv(width, config.short_conv_kernel)
        else:
            width = h
            kv_width = config.stored_kv_heads * self.head_dim
            self.sconv_k = River1ShortConv(kv_width, config.short_conv_kernel)
        if config.use_lora_projections:
            self.k_proj = nn.Linear(width, kv_width, bias=False)
            self.v_proj = nn.Linear(width, kv_width, bias=False)
        else:
            self.w_k = nn.Parameter(torch.empty(width, kv_width))
            self.w_v = nn.Parameter(torch.empty(width, kv_width))

    def setup_cp_attention(self, cp_mesh: DeviceMesh) -> None:
        """Use the 1D context mesh for attention KV and short-convolution history."""
        self.cp_mesh = cp_mesh
        conv = self.sconv_c if self.is_mla else self.sconv_k
        conv.cp_mesh = cp_mesh

    def forward(
        self, read: torch.Tensor, positions: torch.Tensor, docs: torch.Tensor, layout: fused.BatchLayout | None = None
    ) -> torch.Tensor:
        """Compute the residual branch for this rank's contiguous query shard.

        Args:
            read: Floating mHC readout [batch, local_sequence, hidden_size].
            positions: Integer token positions [batch, global_sequence], increasing within each document.
            docs: Integer document IDs [batch, global_sequence], unique per document within each batch row.
            layout: Metadata from :func:`batch_layout`; selects the fused path for unsharded rows.

        Returns:
            Projected attention output [batch, local_sequence, hidden_size] in the output projection dtype.
        """
        if layout is not None:
            return self._forward_fused(read, positions, docs, layout)
        c = self.config
        local_length = read.size(1)
        cp_rank = self.cp_mesh.get_local_rank() if self.cp_mesh is not None else 0
        start = cp_rank * local_length
        queries = slice(start, start + local_length)
        x = self.norm(read)
        if self.gated_norm is not None:
            x = x * self.gated_norm(x)
        q = self.q_proj(x) if c.use_lora_projections else x @ self.w_q.to(x.dtype)
        q = q.unflatten(-1, (self.num_heads, self.head_dim))
        source = x
        if self.is_mla:
            source = self.sconv_c(self.c_proj(x) if c.use_lora_projections else x @ self.w_c.to(x.dtype), docs)
        keys = self.k_proj(source) if c.use_lora_projections else source @ self.w_k.to(source.dtype)
        if not self.is_mla:
            keys = self.sconv_k(keys, docs)
        k = keys.unflatten(-1, (-1, self.head_dim))[:, :, : self.num_kv_heads]
        v = self.v_proj(source) if c.use_lora_projections else source @ self.w_v.to(source.dtype)
        v = v.unflatten(-1, (-1, self.head_dim))[:, :, : self.num_kv_heads]
        q = river_rms_norm(q, c.qk_norm_eps)
        k = river_rms_norm(k, c.qk_norm_eps)
        if self.rotary_dim:
            angles = _rotary_angles(positions[:, queries], self.rotary_dim, c.rope_theta).unsqueeze(-2)
            cosine, sine = angles.cos().float(), angles.sin().float()
            q, k = _rotate(q, cosine, sine), _rotate(k, cosine, sine)
        q = q * c.qk_mult
        if self.is_global and c.global_ssmax:
            scale = _ssmax(positions, docs, c.global_ssmax_clipped)
            q = (q.float() * scale[:, queries]).to(q.dtype)
        own = v.unsqueeze(-2)
        k = gather_sequence(k, self.cp_mesh, differentiable=True)
        v = gather_sequence(v, self.cp_mesh, differentiable=True)
        window = None if self.is_global else c.sliding_window
        group = self.num_heads // self.num_kv_heads
        if self.te_attention is not None or (self.use_varlen and q.is_cuda):
            y = _varlen_attention(q, k, v, positions, docs, start, window, self.te_attention)
        elif self.eager:
            y = _eager_attention(q, k, v, _visible(positions, docs, window, queries))
        else:
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=_visible(positions, docs, window, queries),
                enable_gqa=group != 1,
            ).transpose(1, 2)
        y = y.unflatten(-2, (self.num_kv_heads, group))
        squared_norm = own.square().sum(-1, keepdim=True)
        coefficient = (y * own).sum(-1, keepdim=True) / (squared_norm + c.exclusive_self_attention_eps)
        exclusive = (y - coefficient * own).flatten(-3, -2)
        gate = (2 * torch.sigmoid(x @ self.attn_gate.to(x.dtype))).unsqueeze(-1)
        output = (exclusive * gate).flatten(-2)
        return self.o_proj(output) if c.use_lora_projections else output @ self.w_o.to(x.dtype)

    def _forward_fused(
        self, read: torch.Tensor, positions: torch.Tensor, docs: torch.Tensor, layout: fused.BatchLayout
    ) -> torch.Tensor:
        """Unsharded attention with a shared layout and compiled per-head chains."""
        c = self.config
        x = gated_norm(read, self.norm, self.gated_norm)
        q = (self.q_proj(x) if c.use_lora_projections else x @ self.w_q.to(x.dtype)).unflatten(
            -1, (self.num_heads, self.head_dim)
        )
        source = x
        if self.is_mla:
            source = self.sconv_c(self.c_proj(x) if c.use_lora_projections else x @ self.w_c.to(x.dtype), docs, layout)
        keys = self.k_proj(source) if c.use_lora_projections else source @ self.w_k.to(source.dtype)
        if not self.is_mla:
            keys = self.sconv_k(keys, docs, layout)
        k = keys.unflatten(-1, (-1, self.head_dim))[:, :, : self.num_kv_heads]
        v = self.v_proj(source) if c.use_lora_projections else source @ self.w_v.to(source.dtype)
        v = v.unflatten(-1, (-1, self.head_dim))[:, :, : self.num_kv_heads]
        if self.rotary_dim:
            q, k = fused.compiled(fused.qk_rope)(q, k, layout.cosine, layout.sine, c.qk_norm_eps, c.qk_mult)
        else:
            scale = layout.scale if self.is_global else 1.0
            q, k = fused.compiled(fused.qk_scale)(q, k, scale, c.qk_norm_eps, c.qk_mult)
        window = None if self.is_global else c.sliding_window
        if self.dense_attention is not None and layout.segments is None:
            y = self.dense_attention(q, k, v).view_as(q)
        elif self.te_attention is not None:
            y = self.te_attention(
                q.flatten(0, 1),
                k.flatten(0, 1),
                v.flatten(0, 1),
                cu_seqlens_q=layout.cu_seqlens,
                cu_seqlens_kv=layout.cu_seqlens,
                max_seqlen_q=layout.max_length,
                max_seqlen_kv=layout.max_length,
                pad_between_seqs=False,
            ).view_as(q)
        elif self.use_varlen and q.is_cuda:
            y = _varlen_attention(q, k, v, positions, docs, 0, window)
        elif self.eager:
            y = _eager_attention(q, k, v, _visible(positions, docs, window))
        else:
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=_visible(positions, docs, window),
                enable_gqa=self.num_heads != self.num_kv_heads,
            ).transpose(1, 2)
        gate = x @ self.attn_gate.to(x.dtype)
        output = fused.compiled(fused.exclusive_gate)(y, v, gate, c.exclusive_self_attention_eps)
        return self.o_proj(output) if c.use_lora_projections else output @ self.w_o.to(x.dtype)
