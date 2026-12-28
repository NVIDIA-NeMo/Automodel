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

"""MiniMax M3 VL text-backbone layers.

Stage 1 covers the dense + MoE text path (no sparse-attention index branch and
no MTP).  Mirrors the canonical sglang reference
``sglang.srt.models.minimax_m3`` (``MiniMaxM3Attention`` / ``MiniMaxM3MLP`` /
``MiniMaxM3MoE`` / ``MiniMaxM3DecoderLayer``):

* per-head **Gemma** RMSNorm on Q/K (``qk_norm_type='per_head'``,
  ``use_gemma_norm=True``),
* partial RoPE (``rotary_dim=64`` of ``head_dim=128``) reusing the gpt_oss
  rotary utilities (as the existing ``minimax_m2`` backbone does),
* SwiGLU-OAI activation ``gate * sigmoid(alpha * gate) * (up + 1)`` with gate
  clamped ``max=limit`` and up clamped ``+/-limit`` for dense and shared experts,
* per-layer dense-vs-MoE selection from ``moe_layer_freq``.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from functools import lru_cache
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from nemo_automodel.components.attention.utils import (
    initialize_attn_module_and_func,
    postprocess_output_for_attn,
    preprocess_args_and_kwargs_for_attn,
)
from nemo_automodel.components.models.common import BackendConfig, initialize_linear_module
from nemo_automodel.components.models.gpt_oss.rope_utils import apply_rotary_emb_qk
from nemo_automodel.components.models.minimax_m3_vl.msa import MSAMicrobatch, require_msa_support, sparse_attention
from nemo_automodel.components.models.minimax_m3_vl.recompute import sparse_route_replay
from nemo_automodel.components.moe.layers import MoE, MoEConfig


def _rms_norm_core(x: torch.Tensor, weight: torch.Tensor, eps: float, gemma: bool) -> torch.Tensor:
    """Evaluate M3's FP32 normalization and scale before the final activation cast.

    Args:
        x: Tensor of shape [..., hidden], with arbitrary leading dimensions.
        weight: Tensor of shape [hidden], zero-centered when gemma is true.
        eps: Variance epsilon.
        gemma: Whether to add one to the FP32 scale.

    Returns:
        Tensor of shape [..., hidden], with x's dtype and independently owned storage.
    """
    dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    weight = weight.float()
    if gemma:
        weight = weight + 1.0
    return (x * weight).to(dtype)


@lru_cache(maxsize=1)
def _compiled_rms_norm() -> Callable[[torch.Tensor, torch.Tensor, float, bool], torch.Tensor]:
    """Share one lazily compiled stateless core while keeping eager instances eager."""
    return torch.compile(_rms_norm_core, fullgraph=True, dynamic=True, options={"use_fast_math": False})


class MiniMaxM3RMSNorm(nn.Module):
    """RMSNorm with optional Gemma-style zero-centered gamma (``x_normed * (1 + w)``).

    When ``gemma=True`` the learnable weight is centered at 0 and the effective
    scale is ``1 + weight`` (matching HF ``GemmaRMSNorm`` and the sglang M3
    reference). Used both for hidden-size norms and, with ``dim=head_dim``, for
    per-head Q/K normalization (the input is normalized over its last dim, so a
    ``[..., num_heads, head_dim]`` tensor is normalized independently per head).
    """

    def __init__(self, dim: int, eps: float = 1e-6, gemma: bool = True, *, compile_norm: bool = False) -> None:
        super().__init__()
        self.eps = eps
        self.gemma = gemma
        self._norm = _compiled_rms_norm() if compile_norm else _rms_norm_core
        self.weight = nn.Parameter(torch.zeros(dim) if gemma else torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize the last dimension with FP32 variance and weight arithmetic.

        Args:
            x: Tensor of shape [..., hidden], with arbitrary leading dimensions.

        Returns:
            Tensor of shape [..., hidden], preserving the activation dtype.
        """
        return self._norm(x, self.weight, self.eps, self.gemma)

    def reset_parameters(self) -> None:
        if self.gemma:
            nn.init.zeros_(self.weight)
        else:
            nn.init.ones_(self.weight)


def swiglu_oai(gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    """GPT-OSS / MiniMax-M3 SwiGLU-OAI: ``gate * sigmoid(alpha * gate) * (up + 1)``.

    Gate is clamped ``max=limit`` and up is clamped ``+/-limit`` (when
    ``limit > 0``), computed in fp32 and cast back. Equivalent to sglang's
    ``swiglu_no_interleaved_with_alpha_and_limit``.
    """
    dtype = gate.dtype
    gate = gate.float()
    up = up.float()
    if limit > 0.0:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    out = gate * torch.sigmoid(alpha * gate) * (up + 1.0)
    return out.to(dtype)


class MiniMaxM3MLP(nn.Module):
    """Dense / shared-expert MLP with SwiGLU-OAI activation (separate gate/up/down)."""

    def __init__(self, config: Any, intermediate_size: int, backend: BackendConfig):
        super().__init__()
        self.alpha = float(getattr(config, "swiglu_alpha", 1.702))
        self.limit = float(getattr(config, "swiglu_limit", 7.0))
        self.gate_proj = initialize_linear_module(backend.linear, config.hidden_size, intermediate_size, bias=False)
        self.up_proj = initialize_linear_module(backend.linear, config.hidden_size, intermediate_size, bias=False)
        self.down_proj = initialize_linear_module(backend.linear, intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(swiglu_oai(self.gate_proj(x), self.up_proj(x), self.alpha, self.limit))

    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02) -> None:
        for linear in (self.gate_proj, self.up_proj, self.down_proj):
            nn.init.trunc_normal_(linear.weight, mean=0.0, std=init_std)


# Cap the fp32 indexer-score tensor [B, H_idx, q_chunk, Tk] per chunk. At 128k with
# cp_size=8 the full [B, H_idx, T_local, T_global] scores would be hundreds of GB
# (the real long-context OOM, not FlexAttention) -- so select_sparse_blocks chunks
# the query dim to keep each chunk's scores within this budget. No effect on small
# (eager / 4k) cases, which fit in a single chunk.
_SELECT_SCORE_BUDGET_BYTES = 2 * (1024**3)


def document_start_slots(document_ids: torch.Tensor | None) -> torch.Tensor | None:
    """Locate the first global slot of each contiguous document.

    Args:
        document_ids: Optional integer map [batch, keys] in global token order.
            A change in ID starts a new run. The caller handles padding.

    Returns:
        Int64 offsets [batch, keys] on the same device, or None when document_ids is None.
    """
    if document_ids is None:
        return None
    slots = torch.arange(document_ids.shape[1], device=document_ids.device)
    starts = document_ids != document_ids.roll(1, dims=1)
    return torch.where(starts, slots, 0).cummax(dim=1).values


@torch.no_grad()
def _select_sparse_blocks_chunk(
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    q_positions: torch.Tensor,
    *,
    block_size: int,
    topk_blocks: int,
    init_blocks: int,
    local_blocks: int,
    score_type: str,
    document_starts: torch.Tensor | None,
) -> torch.Tensor:
    """Select key blocks for one local query chunk using FP32 scores.

    Args:
        idx_q: Tensor of shape [batch, queries, index_heads, head_dim].
        idx_k: Tensor of shape [batch, keys, 1, head_dim].
        q_positions: Integer tensor of shape [queries] with global positions.
        block_size: Number of tokens in each key block.
        topk_blocks: Number of score-selected blocks per query and index head.
        init_blocks: Number of initial blocks always selected.
        local_blocks: Number of recent blocks always selected.
        score_type: Block score reduction, max or log-sum-exp.
        document_starts: Optional int64 [batch, keys] global start slot per document token.

    Returns:
        Boolean selection mask [batch, index_heads, queries, key_blocks].
        Packed rows number blocks from the start of the query's document.
    """
    bsz, tq, h_idx, dim = idx_q.shape
    tk = idx_k.shape[1]
    device = idx_q.device
    scale = dim**-0.5
    neg_inf = float("-inf")

    q = idx_q.permute(0, 2, 1, 3).float()  # [B, H_idx, Tq, D]
    k = idx_k.permute(0, 2, 1, 3).float()  # [B, 1, Tk, D]
    with torch.autocast(device_type=device.type, enabled=False):
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale  # [B, H_idx, Tq, Tk]

    kpos = torch.arange(tk, device=device)
    positions = q_positions[None, :]
    if document_starts is not None:
        # Masking attention alone lets other documents consume the top-k budget.
        # Align each score row to its own block zero before pooling, including
        # when the first key of the document is not on a global block boundary.
        starts = document_starts.index_select(1, q_positions)
        positions = positions - starts
        source = (starts[..., None] + kpos).clamp_max_(tk - 1)
        scores = scores.gather(-1, source[:, None].expand_as(scores))
        del source
    scores.masked_fill_(kpos > positions[:, None, :, None], neg_inf)

    num_blocks = (tk + block_size - 1) // block_size
    pad = num_blocks * block_size - tk
    if pad:
        scores = F.pad(scores, (0, pad), value=neg_inf)
    scores = scores.view(bsz, h_idx, tq, num_blocks, block_size)
    if score_type == "lse":
        block_score = torch.logsumexp(scores, dim=-1)
    else:  # "max"
        block_score = scores.amax(dim=-1)  # [B, H_idx, Tq, num_blocks]

    blk = torch.arange(num_blocks, device=device)
    cur_block = (positions // block_size)[:, None, :, None]
    causal_block = blk <= cur_block
    forced = ((blk == cur_block) & (local_blocks > 0)) | (blk < init_blocks)
    sel = block_score.masked_fill(forced & causal_block, float("inf"))

    k_eff = min(topk_blocks, num_blocks)
    topk_idx = sel.topk(k_eff, dim=-1).indices  # [B, H_idx, Tq, k_eff]
    block_sel = torch.zeros_like(block_score, dtype=torch.bool).scatter_(-1, topk_idx, True)
    block_sel = block_sel & causal_block  # drop non-causal padding picks
    return block_sel  # [B, H_idx, Tq, num_blocks]


@torch.no_grad()
def select_sparse_blocks(
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    *,
    block_size: int,
    topk_blocks: int,
    init_blocks: int,
    local_blocks: int,
    score_type: str = "max",
    q_positions: torch.Tensor | None = None,
    document_starts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select, per query, which key blocks to attend to (DSA block top-k).

    Mirrors the sglang ``minimax_sparse`` selection (``block_size_q=1`` ->
    per-query-position): the index score for (query ``i``, key ``j``) is
    ``(idx_q[i] . idx_k[j]) * idx_dim**-0.5`` with causal masking; keys are
    grouped into blocks of ``block_size`` and reduced per block (``max`` or
    ``lse``). For each query, the current block (``local_blocks``) and the first
    ``init_blocks`` are always kept and the remaining budget is filled with the
    highest-scoring causal blocks, up to ``min(topk_blocks, valid_blocks)``.

    Queries and keys are decoupled so the same selection serves the eager square
    case (``Tq == Tk``, ``q_positions`` defaulting to ``arange``) and the
    context-parallel case (local queries ``Tq`` against the gathered global key
    sequence ``Tk``, with ``q_positions`` giving each local query's global
    position). Block zero begins at the query's document start, or global slot
    zero for unpacked inputs. The query dim is chunked so the fp32 score tensor stays
    within ``_SELECT_SCORE_BUDGET_BYTES`` (the long-context memory bottleneck);
    per-query independence makes chunking exact (concatenated along Tq).

    Args:
        idx_q: ``[B, Tq, H_idx, D]`` index queries (post norm + RoPE).
        idx_k: ``[B, Tk, 1, D]`` shared index key (post norm + RoPE).
        q_positions: ``[Tq]`` long global position of each query; defaults to
            ``arange(Tq)`` (the eager square case).
        document_starts: Optional int64 [B, Tk] global document start per key.

    Returns:
        ``[B, H_idx, Tq, num_blocks]`` bool block-selection mask (causal +
        forced init/local blocks + top-k). Non-differentiable (hard selection).
    """
    bsz, tq, h_idx, dim = idx_q.shape
    tk = idx_k.shape[1]
    device = idx_q.device
    if q_positions is None:
        q_positions = torch.arange(tq, device=device)
    q_positions = q_positions.to(device=device, dtype=torch.long)

    kwargs = dict(
        block_size=block_size,
        topk_blocks=topk_blocks,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        score_type=score_type,
        document_starts=document_starts,
    )

    # The packed gather holds two FP32 score tensors and one int64 key index shared across heads.
    bytes_per_key = 2 * h_idx * 4 + 8 if document_starts is not None else h_idx * 4
    bytes_per_query = max(1, bsz * tk * bytes_per_key)
    q_chunk = max(1, min(tq, _SELECT_SCORE_BUDGET_BYTES // bytes_per_query))
    if q_chunk >= tq:
        return _select_sparse_blocks_chunk(idx_q, idx_k, q_positions, **kwargs)

    chunks = [
        _select_sparse_blocks_chunk(idx_q[:, s : s + q_chunk], idx_k, q_positions[s : s + q_chunk], **kwargs)
        for s in range(0, tq, q_chunk)
    ]
    return torch.cat(chunks, dim=2)  # concat along Tq


@torch.no_grad()
def build_block_sparse_attn_mask(
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    *,
    block_size: int,
    topk_blocks: int,
    init_blocks: int,
    local_blocks: int,
    num_q_heads: int,
    score_type: str = "max",
    document_starts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build the boolean ``[B, num_q_heads, T, T]`` block-sparse causal keep-mask.

    Eager (i.e non-CP) path: selects blocks via :func:`select_sparse_blocks` over the
    square sequence, expands the block selection to a per-key mask, intersects
    with token-level causal, and returns a **boolean** keep-mask (``True`` where
    attended) repeat-interleaved across GQA groups.

    NOTE: returns a boolean mask, NOT an additive ``0``/``-inf`` bias. An additive
    ``-inf`` bias is numerically unsafe under SDPA in bf16 -- it leaks past the mask
    at early (few-key) positions, while ``finfo.min`` produces NaNs. SDPA masks
    correctly with a boolean ``attn_mask`` (matching the CP path's FlexAttention
    ``BlockMask``).

    Args:
        idx_q: ``[B, T, H_idx, D]`` index queries (post norm + RoPE).
        idx_k: ``[B, T, 1, D]`` shared index key (post norm + RoPE).
        num_q_heads: number of main attention heads; the per-idx-head mask is
            expanded ``num_q_heads // H_idx`` times (GQA, repeat-interleave).
        document_starts: Optional int64 [B, T] global document start per key.

    Returns:
        Boolean keep mask [B, num_q_heads, T, T] in the original token order.
    """
    bsz, seqlen, h_idx, dim = idx_q.shape
    device = idx_q.device

    block_sel = select_sparse_blocks(
        idx_q,
        idx_k,
        block_size=block_size,
        topk_blocks=topk_blocks,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        score_type=score_type,
        document_starts=document_starts,
    )  # [B, H_idx, T, num_blocks]

    causal = torch.tril(torch.ones(seqlen, seqlen, dtype=torch.bool, device=device))
    if document_starts is None:
        key_sel = block_sel.repeat_interleave(block_size, dim=-1)[..., :seqlen]
    else:
        keys = torch.arange(seqlen, device=device)
        blocks = (keys - document_starts) // block_size
        key_sel = block_sel.gather(-1, blocks[:, None, None, :].expand(bsz, h_idx, seqlen, seqlen))
        key_sel &= keys >= document_starts[:, None, :, None]
    key_sel = key_sel & causal[None, None]

    rep = num_q_heads // h_idx
    return key_sel.repeat_interleave(rep, dim=1)  # [B, num_q_heads, Tq, Tk] bool (True == attend)


def _padding_mask_to_keep_mask(attention_mask: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Convert an incoming padding mask to a boolean key keep-mask broadcastable to ``ref``.

    Accepts a 2-D ``[B, T]`` keep-mask (1/True = attend) or an already-boolean 4-D mask;
    returns a boolean mask (``True`` where the key is attendable) to be AND-ed with the
    block-sparse keep-mask. Boolean (not additive) so the eager SDPA path is bf16-safe --
    see :func:`build_block_sparse_attn_mask`.
    """
    if attention_mask.is_floating_point() and attention_mask.dim() >= 3:
        raise ValueError(
            "MiniMax M3 expects a padding keep-mask (2-D [B, T] keep-mask or 4-D bool); got a "
            f"4-D float mask of shape {tuple(attention_mask.shape)}. Additive float masks are not "
            "supported (they leak under bf16 SDPA -- see build_block_sparse_attn_mask)."
        )
    mask = attention_mask
    if mask.dim() == 2:
        mask = mask[:, None, None, :]  # [B, 1, 1, T] keep-mask -> masks padded *keys*
    return mask.bool().to(device=ref.device)


class MiniMaxM3Indexer(nn.Module):
    """Lightning indexer (selection-only) for MiniMax M3 sparse-attention layers.

    Projects hidden states to ``num_index_heads`` index queries and a single
    shared index key (``disable_index_value=True`` for M3, so there is no index
    value/output projection). Per-head Gemma RMSNorm + partial RoPE mirror the
    main attention. The produced ``idx_q``/``idx_k`` feed
    :func:`build_block_sparse_attn_bias` to select which key blocks each query
    attends to.
    """

    def __init__(self, config: Any, sparse_cfg: dict, backend: BackendConfig):
        super().__init__()
        self.backend = backend
        self.num_index_heads = sparse_cfg["sparse_num_index_heads"]
        self.index_head_dim = sparse_cfg["sparse_index_dim"]
        self.block_size = sparse_cfg["sparse_block_size"]
        self.topk_blocks = sparse_cfg["sparse_topk_blocks"]
        self.init_blocks = sparse_cfg.get("sparse_init_block", 0)
        self.local_blocks = sparse_cfg.get("sparse_local_block", 1)
        self.score_type = sparse_cfg.get("sparse_score_type", "max")
        gemma = getattr(config, "use_gemma_norm", False)

        self.index_q_proj = initialize_linear_module(
            backend.linear, config.hidden_size, self.num_index_heads * self.index_head_dim, bias=False
        )
        self.index_k_proj = initialize_linear_module(
            backend.linear, config.hidden_size, self.index_head_dim, bias=False
        )
        self.index_q_norm = MiniMaxM3RMSNorm(
            self.index_head_dim, eps=config.rms_norm_eps, gemma=gemma, compile_norm=backend.compile_norm
        )
        self.index_k_norm = MiniMaxM3RMSNorm(
            self.index_head_dim, eps=config.rms_norm_eps, gemma=gemma, compile_norm=backend.compile_norm
        )

    def project_qk(
        self,
        x: torch.Tensor,
        *,
        freqs_cis: torch.Tensor,
        cp_size: int,
        cp_rank: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project x[..., hidden] and freqs_cis[..., rotary] to rotated index_q[..., num_index_heads, index_head_dim]
        and index_k[..., 1, index_head_dim]; ``...`` is [batch, sequence] or [tokens]."""
        token_shape = x.shape[:-1]
        idx_q = self.index_q_norm(self.index_q_proj(x).view(*token_shape, self.num_index_heads, self.index_head_dim))
        idx_k = self.index_k_norm(self.index_k_proj(x).view(*token_shape, 1, self.index_head_dim))
        qkv_format = "thd" if x.dim() == 2 else "bshd"
        return apply_rotary_emb_qk(
            idx_q,
            idx_k,
            freqs_cis,
            format=qkv_format,
            rope_fusion=self.backend.rope_fusion,
            cp_size=cp_size,
            cp_rank=cp_rank,
        )

    def forward(
        self, x: torch.Tensor, *, freqs_cis: torch.Tensor, num_q_heads: int, **attn_kwargs: Any
    ) -> torch.Tensor:
        """Build the eager indexer mask.

        Args:
            x: Hidden states [batch, sequence, hidden].
            freqs_cis: Rotary table [batch, sequence, rotary].
            num_q_heads: Main attention head count.
            **attn_kwargs: Optional packed document IDs [batch, sequence] in
                ``_packed_seq_ids``, and rotary context-parallel options.

        Returns:
            Boolean keep mask [batch, num_q_heads, sequence, sequence].
        """
        idx_q, idx_k = self.project_qk(
            x,
            freqs_cis=freqs_cis,
            cp_size=attn_kwargs.get("cp_size", 1),
            cp_rank=attn_kwargs.get("cp_rank", 0),
        )
        return build_block_sparse_attn_mask(
            idx_q,
            idx_k,
            block_size=self.block_size,
            topk_blocks=self.topk_blocks,
            init_blocks=self.init_blocks,
            local_blocks=self.local_blocks,
            num_q_heads=num_q_heads,
            score_type=self.score_type,
            document_starts=document_start_slots(attn_kwargs.get("_packed_seq_ids")),
        )

    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02):
        nn.init.trunc_normal_(self.index_q_proj.weight, mean=0.0, std=init_std)
        nn.init.trunc_normal_(self.index_k_proj.weight, mean=0.0, std=init_std)
        self.index_q_norm.reset_parameters()
        self.index_k_norm.reset_parameters()


class MiniMaxM3Attention(nn.Module):
    """MiniMax M3 GQA attention with per-head Gemma Q/K norm and partial RoPE.

    When ``is_sparse_attention_layer`` is set, an additional lightning indexer
    (``index_q/k_proj`` + per-head Gemma norm) selects, per query, the top-k key
    *blocks* to attend to (block-level DeepSeek-style sparse attention). M3 sets
    ``disable_index_value=True`` so the index branch is selection-only.
    """

    def __init__(
        self,
        config: Any,
        backend: BackendConfig,
        *,
        is_sparse_attention_layer: bool = False,
    ):
        super().__init__()
        self.backend = backend
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // self.num_heads
        self.use_qk_norm = getattr(config, "use_qk_norm", False)
        self.is_sparse_attention_layer = is_sparse_attention_layer
        gemma = getattr(config, "use_gemma_norm", False)

        # Fail loudly on unsupported configs: M3 does not implement the attention
        # output gate, and only per-head QK norm is supported (the only mode the
        # sparse index branch is valid for).
        assert not getattr(config, "attention_output_gate", False), (
            "MiniMax M3 attention_output_gate is not implemented"
        )
        qk_norm_type = getattr(config, "qk_norm_type", "per_head")
        if self.use_qk_norm or is_sparse_attention_layer:
            assert qk_norm_type == "per_head", f"MiniMax M3 only supports qk_norm_type='per_head', got {qk_norm_type!r}"

        self.q_proj = initialize_linear_module(
            backend.linear, config.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = initialize_linear_module(
            backend.linear, config.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = initialize_linear_module(
            backend.linear, config.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = initialize_linear_module(
            backend.linear, self.num_heads * self.head_dim, config.hidden_size, bias=False
        )

        if self.use_qk_norm:
            self.q_norm = MiniMaxM3RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, gemma=gemma, compile_norm=backend.compile_norm
            )
            self.k_norm = MiniMaxM3RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, gemma=gemma, compile_norm=backend.compile_norm
            )
        else:
            self.q_norm = None
            self.k_norm = None

        self.indexer = (
            MiniMaxM3Indexer(config, config.sparse_attention_config, backend) if is_sparse_attention_layer else None
        )

        self.attn_module, self.attn_func = self._initialize_attention()

    def _initialize_attention(self) -> tuple[nn.Module | None, Any]:
        """Return the ``(attn_module, attn_func)`` of ``backend.attn``; a layer with its own kernels overrides this."""
        return initialize_attn_module_and_func(
            attn_impl=self.backend.attn,
            num_attention_heads=self.num_heads,
            num_qk_channels=self.head_dim,
            num_v_channels=self.head_dim,
            softmax_scale=self.head_dim**-0.5,
            num_gqa_groups=self.num_kv_heads,
        )

    def _project_qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project x[..., hidden] to q[..., num_heads, head_dim] and k/v[..., num_kv_heads, head_dim].

        Per-head QK norm (over head_dim) is applied before RoPE, matching the sglang reference
        (``_qk_norm`` then ``rotary_emb``).
        """
        leading = tuple(x.shape[:-1])
        q = self.q_proj(x).view(*leading, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(*leading, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(*leading, self.num_kv_heads, self.head_dim)
        if self.q_norm is None:
            return q, k, v
        return self.q_norm(q), self.k_norm(k), v

    def forward(
        self,
        x: torch.Tensor,
        *,
        freqs_cis: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        msa: MSAMicrobatch | None = None,
        **attn_kwargs: Any,
    ) -> torch.Tensor:
        """Apply attention to this rank's hidden states.

        Args:
            x: Hidden states [batch, local_sequence, hidden]. Under load-balanced CP, the rank's
                head chunk precedes its tail chunk. MSA packs these states to [tokens, hidden].
            freqs_cis: Rotary table, packed alongside ``x``.
            attention_mask: [batch, sequence] or [batch, heads, sequence, sequence]; None with ``msa``,
                whose documents travel as ``cu_seqlens`` in ``attn_kwargs`` instead.
            msa: The model-owned packed microbatch, given to every attention layer once MSA is on.
            **attn_kwargs: For packed CP, ``cp_document_ids`` is an integer tensor
                [batch, global_sequence] in original token order, including CP padding.
                Positive IDs identify documents and zero marks padding. ``packed_cp_mesh``
                identifies the ranks holding the key and value chunks.

        Returns:
            Hidden states [batch, local_sequence, hidden] in the same order as x.
            MSA fills unpacked padding rows with zeros.
        """
        # padding_mask / position_ids are only consumed by the CP-aware sparse
        # subclass; drop them here so they never reach the indexer or the attention
        # backend kwargs (eager path uses freqs_cis, not raw position_ids).
        attn_kwargs.pop("padding_mask", None)
        attn_kwargs.pop("position_ids", None)
        if msa is not None:
            x, freqs_cis = msa.pack(x), msa.pack(freqs_cis)
        qkv_format = "thd" if x.dim() == 2 else "bshd"
        q, k, v = self._project_qkv(x)

        if self.indexer is not None:
            if qkv_format != "bshd":
                raise NotImplementedError("MiniMax M3 sparse attention currently supports bshd format only.")
            sparse_keep = self.indexer(x, freqs_cis=freqs_cis, num_q_heads=self.num_heads, **attn_kwargs)
            # Preserve the caller's padding mask: padded keys must stay masked
            # rather than becoming eligible for top-k block selection. Boolean AND
            # (not additive) so SDPA is bf16-safe -- see build_block_sparse_attn_mask.
            if attention_mask is not None:
                sparse_keep = sparse_keep & _padding_mask_to_keep_mask(attention_mask, sparse_keep)
            attention_mask = sparse_keep

        q, k = apply_rotary_emb_qk(
            q,
            k,
            freqs_cis,
            format=qkv_format,
            rope_fusion=self.backend.rope_fusion,
            cu_seqlens=attn_kwargs.get("cu_seqlens", None),
            cp_size=attn_kwargs.get("cp_size", 1),
            cp_rank=attn_kwargs.get("cp_rank", 0),
        )

        sdpa_context = nullcontext()
        packed_cp_mesh = attn_kwargs.get("packed_cp_mesh")
        if packed_cp_mesh is not None:
            # Only dense SDPA reaches this branch. Sparse CP has its own gathered-key forward.
            from nemo_automodel.components.models.minimax_m3_vl.cp_sparse_attn import (
                gather_packed_dense_kv,
                local_sdpa_context,
            )

            k, v, attention_mask = gather_packed_dense_kv(k, v, attn_kwargs["cp_document_ids"], packed_cp_mesh)
            sdpa_context = local_sdpa_context(packed_cp_mesh)
        q, k, v, _attn_kwargs = preprocess_args_and_kwargs_for_attn(
            q, k, v, attention_mask, self.backend.attn, **attn_kwargs
        )
        with sdpa_context:
            out = self.attn_func(q, k, v, **_attn_kwargs)
        out = postprocess_output_for_attn(out, self.backend.attn)

        flatten_dim = 2 if qkv_format == "bshd" else 1
        out = self.o_proj(out.flatten(flatten_dim))
        return msa.unpack(out) if msa is not None else out

    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02):
        for linear in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            nn.init.trunc_normal_(linear.weight, mean=0.0, std=init_std)
        if self.q_norm is not None:
            self.q_norm.reset_parameters()
            self.k_norm.reset_parameters()
        if self.indexer is not None:
            self.indexer.init_weights(buffer_device, init_std)


class MiniMaxM3MSAAttention(MiniMaxM3Attention):
    """A sparse attention layer running MSA's SM100 kernels on compact packed documents.

    Same interface as :class:`MiniMaxM3Attention`. Rejections are layered by when the answer can change:
    backend and topology at construction, context parallelism at ``setup_cp_attention``, and runtime
    arguments once per microbatch in ``MSAMicrobatch.build``.
    """

    def __init__(self, config: Any, backend: BackendConfig) -> None:
        super().__init__(config, backend, is_sparse_attention_layer=True)
        require_msa_support(self, backend)

    def _initialize_attention(self) -> tuple[None, None]:
        """Own no generic backend: building one would import TransformerEngine before any MSA rejection
        can fire, and a leftover ``DotProductAttention`` would send ``apply_cp`` down TE's context-parallel
        branch (moe/parallelizer.py) instead of the ``setup_cp_attention`` rejection below."""
        return None, None

    def setup_cp_attention(self, cp_mesh: Any) -> None:
        """Reject context parallelism; ``apply_cp`` dispatches on this method's presence and would otherwise
        only log a warning, leaving CP silently unapplied."""
        raise NotImplementedError(
            "MiniMax M3 backend.sparse_attn='msa' requires cp_size=1; disable context parallelism "
            "or set backend.sparse_attn='generic'."
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        freqs_cis: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        msa: MSAMicrobatch,
        **attn_kwargs: Any,
    ) -> torch.Tensor:
        """Map x[batch, sequence, hidden] and freqs_cis[batch, sequence, rotary] to output[batch, sequence, hidden].

        Both are packed to [tokens, ...] by ``msa`` and the output unpacked with zero padding rows.
        ``attention_mask`` and ``attn_kwargs`` are ignored: document isolation travels in ``msa``.
        """
        x, freqs_cis = msa.pack(x), msa.pack(freqs_cis)
        q, k, v = self._project_qkv(x)
        with torch.no_grad():
            index_q, index_k = self.indexer.project_qk(x, freqs_cis=freqs_cis, cp_size=1, cp_rank=0)
            q2k = msa.select_blocks(index_q, index_k)
        q, k = apply_rotary_emb_qk(q, k, freqs_cis, format="thd", rope_fusion=False)
        return msa.unpack(self.o_proj(sparse_attention(q, k, v, q2k, msa).flatten(1)))


class Block(nn.Module):
    """MiniMax M3 decoder block: attention + (dense MLP or MoE) with Gemma norms.

    ``moe_layer_freq[layer_idx] == 0`` -> dense ``MiniMaxM3MLP`` (with
    ``dense_intermediate_size``); otherwise a routed ``MoE`` plus a separate
    SwiGLU-OAI shared expert (kept M3-local rather than using ``MoE``'s built-in
    shared expert, whose generic ``MLP`` does not implement SwiGLU-OAI).
    """

    def __init__(self, layer_idx: int, config: Any, moe_config: MoEConfig, backend: BackendConfig):
        super().__init__()
        self.layer_idx = layer_idx

        # Sparse-attention layers are selected by sparse_attention_config's
        # ``sparse_attention_freq`` (layers 0-2 are dense, 3-59 sparse for M3).
        sparse_cfg = getattr(config, "sparse_attention_config", None)
        if sparse_cfg is not None and sparse_cfg.get("use_sparse_attention", True):
            sparse_freq = sparse_cfg.get("sparse_attention_freq")
            is_sparse_attention_layer = sparse_freq is None or sparse_freq[layer_idx] != 0
        else:
            is_sparse_attention_layer = False

        if is_sparse_attention_layer:
            # MiniMaxM3Indexer only implements the selection-only branch
            # (disable_index_value=True; no index value/output projections).
            disable_flags = sparse_cfg.get("sparse_disable_index_value")
            assert disable_flags is None or disable_flags[layer_idx] != 0, (
                f"MiniMax M3 sparse layer {layer_idx} has disable_index_value=0 (index value/output "
                "projections), which is not supported (only the selection-only indexer is implemented)."
            )
        if is_sparse_attention_layer and backend.sparse_attn == "msa":
            # MSA owns packing, block selection and the SM100 kernels; it never reaches the generic
            # attention backend and rejects CP in setup_cp_attention.
            self.self_attn = MiniMaxM3MSAAttention(config, backend)
        elif is_sparse_attention_layer:
            # Sparse layers use the CP-aware attention so context parallelism can
            # rebuild a correct global-sequence block-sparse mask (FlexAttention).
            # It selects the local Flex path for supported CUDA SDPA/FA4 inputs,
            # or the gathered-key path under CP. Other SDPA cases keep the eager
            # implementation. Lazy import breaks the layers/cp_sparse_attn cycle.
            from nemo_automodel.components.models.minimax_m3_vl.cp_sparse_attn import MiniMaxM3CPSparseAttention

            self.self_attn = MiniMaxM3CPSparseAttention(
                config, backend, is_sparse_attention_layer=is_sparse_attention_layer
            )
        else:
            self.self_attn = MiniMaxM3Attention(config, backend, is_sparse_attention_layer=is_sparse_attention_layer)

        moe_layer_freq = getattr(config, "moe_layer_freq", None)
        self.is_moe_layer = True if moe_layer_freq is None else moe_layer_freq[layer_idx] != 0

        if self.is_moe_layer:
            self.mlp = MoE(moe_config, backend)
            n_shared = getattr(config, "n_shared_experts", 0) or 0
            if n_shared > 0:
                shared_inter = getattr(config, "shared_intermediate_size", config.intermediate_size) * n_shared
                self.shared_experts = MiniMaxM3MLP(config, shared_inter, backend)
            else:
                self.shared_experts = None
        else:
            self.mlp = MiniMaxM3MLP(config, config.dense_intermediate_size, backend)
            self.shared_experts = None

        gemma = getattr(config, "use_gemma_norm", False)
        self.input_layernorm = MiniMaxM3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, gemma=gemma, compile_norm=backend.compile_norm
        )
        self.post_attention_layernorm = MiniMaxM3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, gemma=gemma, compile_norm=backend.compile_norm
        )

    def nemo_checkpoint_context_fn(
        self,
        context_fn: Callable[[], tuple[AbstractContextManager, AbstractContextManager]] | None,
    ) -> Callable[[], tuple[AbstractContextManager, AbstractContextManager]] | None:
        """Compose sparse-selection replay with existing activation-checkpoint contexts.

        Args:
            context_fn: Existing forward/recompute context factory, or None.

        Returns:
            A factory owning a fresh selection recorder for every checkpointed
            sparse call. Dense and MSA blocks retain the original factory.
            CP and CPU fallback attention do not consume the replay channel.
        """
        if not self.self_attn.is_sparse_attention_layer or self.self_attn.backend.sparse_attn != "generic":
            return context_fn
        return sparse_route_replay.checkpoint_context_fn(context_fn)

    def forward(
        self,
        x: torch.Tensor,
        *,
        freqs_cis: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        **attn_kwargs: Any,
    ) -> torch.Tensor:
        if attention_mask is not None and padding_mask is None:
            # Derive a per-token [B, T] pad mask (True = pad) for the MoE router.
            # Needed because packed sequences without CP pass a 4-D block-causal mask
            # ([B, 1, T, T]) here, and the router needs a flat [B, T]; the old
            # logical_not() left it 4-D and crashed the MoE (T*T vs T). (Under CP the
            # mask is stripped before the model, so this only fires on packed-no-CP.)
            # A 2-D mask is a keep/indexed mask ([B, T], non-zero = real). A packed
            # block-causal mask is 4-D ([B, 1, T, T]); a token is real iff it attends
            # itself (diagonal True), so pad tokens (all-False rows) -> True here.
            if attention_mask.dim() >= 3:
                diag = torch.diagonal(attention_mask.bool(), dim1=-2, dim2=-1)  # [..., T]
                padding_mask = diag.reshape(attention_mask.shape[0], -1).logical_not()
            else:
                padding_mask = attention_mask.bool().logical_not()

        attn_out = self.self_attn(
            x=self.input_layernorm(x),
            freqs_cis=freqs_cis,
            attention_mask=attention_mask,
            # Consumed by CP-aware sparse attention to mask interior pad keys after
            # gathering CP shards; popped (ignored) by the eager attention forward.
            padding_mask=padding_mask,
            **attn_kwargs,
        )
        x = x + attn_out

        normed = self.post_attention_layernorm(x)
        if self.is_moe_layer:
            mlp_out = self.mlp(normed, padding_mask)
            if self.shared_experts is not None:
                mlp_out = mlp_out + self.shared_experts(normed)
        else:
            mlp_out = self.mlp(normed)
        x = x + mlp_out
        return x

    def init_weights(self, buffer_device: torch.device):
        self.input_layernorm.reset_parameters()
        self.post_attention_layernorm.reset_parameters()
        self.self_attn.init_weights(buffer_device)
        self.mlp.init_weights(buffer_device)
        if self.shared_experts is not None:
            self.shared_experts.init_weights(buffer_device)
