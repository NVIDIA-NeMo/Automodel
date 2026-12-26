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

"""GLM-5.4 sparse attention across physical loop iterations."""

from __future__ import annotations

from typing import TypedDict, Unpack

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed import ProcessGroup

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.cudnn_sparse_attention import cudnn_sparse_attention
from nemo_automodel.components.models.glm_loop.config import GlmLoopTextConfig
from nemo_automodel.components.models.glm_moe_dsa.cp import GatherOrder, glm_dsa_cp_all_gather, glm_dsa_gather_replay
from nemo_automodel.components.models.glm_moe_dsa.kernels.cudnn_dsa import CudnnDsaPackedMetadata
from nemo_automodel.components.models.glm_moe_dsa.layers import (
    GlmMoeDsaIndexer,
    GlmMoeDsaMLA,
    absorbed_sparse_query,
    hadamard_transform,
    hadamard_transform_torch,
)
from nemo_automodel.components.models.glm_moe_dsa.model import Block
from nemo_automodel.components.models.glm_moe_dsa.optimized_kernels import tilelang_sparse_attention


class _PackedArgs(TypedDict, total=False):
    cu_seqlens: torch.Tensor
    cu_seqlens_padded: torch.Tensor
    glm_dsa_cp_query_indices: torch.Tensor
    _glm_dsa_cp_group: ProcessGroup
    _glm_dsa_cp_gather_order: GatherOrder
    _cudnn_dsa_packed_metadata: CudnnDsaPackedMetadata


def _rotate(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent input channels into real and imaginary output halves.

    Args:
        x: Tensor of shape [..., heads, rotary_dim] with packed or batched token axes.
        freqs: Complex frequencies of shape [..., rotary_dim / 2], with the same token axes.

    Returns:
        Rotated tensor with the shape and dtype of x. BF16 checkpoints round sine/cosine
        and both products to BF16, as in the released model's text attention.
    """
    angles = freqs.reshape(*x.shape[:-2], 1, x.size(-1) // 2)
    c, s = angles.real.to(x.dtype), angles.imag.to(x.dtype)
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.cat((even * c - odd * s, odd * c + even * s), dim=-1)


class _IndexerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize the key projection in FP32.

        Args:
            x: Tensor of shape [..., index_head_dim] with arbitrary token axes.

        Returns:
            Normalized keys with the same shape and dtype as x.
        """
        with torch.autocast(x.device.type, enabled=False):
            return F.layer_norm(x.float(), self.normalized_shape, self.weight.float(), self.bias.float(), self.eps).to(
                x.dtype
            )


class _LoopIndexer(GlmMoeDsaIndexer):
    supports_dense_cp = True

    def __init__(self, config: GlmLoopTextConfig, backend: BackendConfig) -> None:
        super().__init__(config, backend)
        self.k_norm = _IndexerNorm(self.head_dim, eps=1e-6, dtype=torch.float32)

    def _rotate_projected(self, x: torch.Tensor, freqs_cis: torch.Tensor, qkv_format: str) -> torch.Tensor:
        """Apply the GLM-5.4 indexer rotation and normalized Hadamard.

        Args:
            x: Projected queries or keys of shape [..., heads, index_head_dim].
            freqs_cis: Complex frequencies of shape [..., rope_dim / 2] on matching token axes.
            qkv_format: BSHD or packed THD.

        Returns:
            Tensor of the same shape and dtype, after FP32 butterflies and one output cast.
        """
        rot, plain = x.split((self.qk_rope_head_dim, self.qk_nope_head_dim), dim=-1)
        projected = torch.cat((_rotate(rot, freqs_cis), plain), dim=-1)
        transform = hadamard_transform if projected.is_cuda else hadamard_transform_torch
        return transform(projected.float(), scale=self.head_dim**-0.5).to(projected.dtype)


def _query_ranges(
    x: torch.Tensor, metadata: _PackedArgs, padding_mask: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Locate each query's document in global padded storage.

    Args:
        x: Local hidden states of shape [tokens, hidden] or [batch, sequence, hidden].
        metadata: Optional compact and padded document offsets [documents + 1], global
            query coordinates [local_tokens], or the model's prepared cuDNN metadata.
        padding_mask: Optional padding flags on the local token axes of x.

    Returns:
        Global document starts and causal prefix lengths, each on the query token axes
        (broadcastable over batch). Zero length marks a padded query.
    """
    planned = metadata.get("_cudnn_dsa_packed_metadata")
    if planned is not None:
        return planned.starts, planned.causal_lengths
    rows = metadata.get("glm_dsa_cp_query_indices")
    if rows is None:
        rows = torch.arange(x.shape[-2], device=x.device, dtype=torch.int32)
    rows = rows.reshape(-1)
    starts = torch.zeros_like(rows)
    lengths = rows + 1
    if x.ndim == 2 and "cu_seqlens" in metadata:
        compact = metadata["cu_seqlens"].flatten()
        padded = metadata.get("cu_seqlens_padded", compact).flatten()
        doc = torch.searchsorted(padded[1:], rows, right=True).clamp_max(padded.numel() - 2)
        starts = padded[doc]
        relative = rows - starts
        lengths = torch.where(relative < compact.diff()[doc], relative + 1, 0)
    if padding_mask is not None:
        lengths = torch.where(padding_mask.bool(), 0, lengths)
    return starts, lengths


class GlmLoopMLA(GlmMoeDsaMLA):
    """GLM-5.4 MLA with a sparse first-cycle bank and a causal current-cycle window."""

    indexer_cls = _LoopIndexer

    def __init__(self, config: GlmLoopTextConfig, backend: BackendConfig, skip_topk: bool = False) -> None:
        if backend.attn not in ("sdpa", "cudnn", "tilelang"):
            raise ValueError("GLM-5.4 attention requires backend.attn in {'sdpa', 'cudnn', 'tilelang'}.")
        super().__init__(config, backend, skip_topk, latent_norm_eps=config.rms_norm_eps)
        self.window = config.loop_swa_window

    def _sdpa(self, q: torch.Tensor, bank: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Expand both banks together and normalize over their combined key dimension.

        Args:
            q: Queries of shape [..., local_queries, heads, qk_head_dim], optionally batched.
            bank: Compressed KV of shape [..., global_keys, kv_lora_rank + rope_dim].
            mask: Boolean mask of shape [batch, 1, local_queries, global_keys], True to attend.

        Returns:
            Attention values of shape [..., local_queries, heads, v_head_dim].
        """
        compressed, rotary = bank.split((self.kv_lora_rank, self.qk_rope_head_dim), dim=-1)
        projected = self.kv_b_proj(compressed).unflatten(-1, (self.n_heads, -1))
        plain, v = projected.split((self.qk_nope_head_dim, self.v_head_dim), dim=-1)
        k = torch.cat((plain, rotary.unsqueeze(-2).expand(*plain.shape[:-1], -1)), dim=-1)
        out = F.scaled_dot_product_attention(
            q.transpose(-3, -2),
            k.transpose(-3, -2),
            v.transpose(-3, -2),
            attn_mask=mask if q.ndim == 4 else mask[0],
            scale=self.softmax_scale,
        )
        return out.transpose(-3, -2)

    def _sparse(
        self,
        q_plain: torch.Tensor,
        q_rot: torch.Tensor,
        bank: torch.Tensor,
        indices: torch.Tensor,
        lengths: torch.Tensor,
        metadata: _PackedArgs,
    ) -> torch.Tensor:
        """Run a single sparse attention operation on the combined bank.

        Args:
            q_plain: Queries of shape [local_tokens, heads, qk_nope_head_dim].
            q_rot: Rotated queries of shape [local_tokens, heads, rope_dim].
            bank: Compressed KV of shape [global_bank_tokens, kv_lora_rank + rope_dim].
            indices: Bank coordinates of shape [local_tokens, 1, sparse_width], invalid slots -1.
            lengths: Valid counts of shape [local_tokens]. cuDNN requires sorted valid prefixes.
            metadata: Native cuDNN metadata containing optional indices of nonempty local queries.

        Returns:
            Values of shape [local_tokens, heads, v_head_dim].
        """
        weight = self._kv_b_weight()
        w_key, w_value = weight.reshape(self.n_heads, -1, self.kv_lora_rank).split(
            (self.qk_nope_head_dim, self.v_head_dim), dim=1
        )
        q = absorbed_sparse_query(q_plain, q_rot, w_key.to(q_plain.dtype)).to(torch.bfloat16)
        bank = bank.unsqueeze(1).to(torch.bfloat16)
        w_value = w_value.to(q.dtype)
        if self.backend.attn == "tilelang":
            # The kernel requires a nonempty first key tile even for a fully padded query.
            # Give empty rows a dummy key and remove its contribution, including in backward.
            indices = torch.cat((torch.where(lengths[:, None, None] == 0, 0, indices[..., :1]), indices[..., 1:]), -1)
            indices = F.pad(indices, (0, -indices.shape[-1] % 64), value=-1)
            values = tilelang_sparse_attention(q, bank, indices, w_value, self.softmax_scale)
            return values.masked_fill(lengths[:, None, None] == 0, 0)

        planned = metadata.get("_cudnn_dsa_packed_metadata")
        values = cudnn_sparse_attention(
            q,
            bank,
            indices,
            self.softmax_scale,
            topk_length=lengths.contiguous(),
            all_rows_nonempty=planned is not None and planned.all_rows_nonempty,
            valid_row_indices=planned.valid_row_indices if planned is not None else None,
        )
        return torch.einsum("thc,hdc->thd", values, w_value)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        loop_prefix_kv: torch.Tensor | None = None,
        save_kv: bool = False,
        **metadata: Unpack[_PackedArgs],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Attend to the selected prefix keys plus second-cycle local keys when present.

        Args:
            x: Local hidden states of shape [batch, sequence, hidden] or packed [local_tokens, hidden].
            freqs_cis: Complex frequencies with the local token axes and trailing dimension rope_dim/2.
            attention_mask: Optional [batch, sequence] keep mask or [batch, 1, queries, keys]
                boolean or additive causal/padding mask for SDPA.
            padding_mask: Optional boolean padding flags with x's local token axes.
            prev_topk_indices: Selection from the preceding anchor or corresponding first-cycle block.
                Batched layout is [batch, sequence, k], packed layout is [local_tokens, 1, index_topk].
            loop_prefix_kv: Optional first-cycle latent KV with global token axes and trailing
                dimension kv_lora_rank + rope_dim. Its gradient flows to the first cycle.
            save_kv: Return the gathered current bank for reuse by later cycles.
            **metadata: Native packed offsets [documents + 1], local-to-global query rows
                [local_tokens], group and gather permutation for contiguous or head/tail CP.

        Returns:
            Output with x's shape, top-k indices in prev_topk_indices layout (-1 marks invalid
            keys), and the current global KV bank in loop_prefix_kv layout when requested.
        """
        packed = x.ndim == 2
        dense = self.backend.attn == "sdpa"
        if not dense and not packed:
            raise ValueError("cuDNN and TileLang GLM-5.4 attention require packed THD input.")
        if not dense and attention_mask is not None:
            raise ValueError("Use cu_seqlens and padding_mask for packed sparse attention.")
        token_axes = x.shape[:-1]
        latent_q = self.q_a_layernorm(self.q_a_proj(x))
        q_plain, q_rot = (
            self.q_b_proj(latent_q)
            .reshape(*token_axes, self.n_heads, self.qk_head_dim)
            .split((self.qk_nope_head_dim, self.qk_rope_head_dim), -1)
        )
        q_rot = _rotate(q_rot, freqs_cis)
        latent, k_rot = self.kv_a_proj_with_mqa(x).split((self.kv_lora_rank, self.qk_rope_head_dim), -1)
        bank = torch.cat((self.kv_a_layernorm(latent), _rotate(k_rot.unsqueeze(-2), freqs_cis).squeeze(-2)), -1)
        bank = glm_dsa_cp_all_gather(
            bank,
            dim=0,
            cp_group=metadata.get("_glm_dsa_cp_group"),
            order=metadata.get("_glm_dsa_cp_gather_order"),
            replay=glm_dsa_gather_replay,
        )
        saved = bank if save_kv else None
        key_count = bank.shape[-2]
        starts, causal_lengths = _query_ranges(x, metadata, padding_mask)
        if dense:
            keys = torch.arange(key_count, device=x.device)
            allowed = (keys >= starts[..., None]) & (keys < (starts + causal_lengths)[..., None])
            allowed = allowed.view(-1, 1, x.shape[-2], key_count)
            if padding_mask is not None:
                key_padding = glm_dsa_cp_all_gather(
                    padding_mask,
                    dim=0,
                    cp_group=metadata.get("_glm_dsa_cp_group"),
                    order=metadata.get("_glm_dsa_cp_gather_order"),
                )
                allowed = allowed & ~key_padding.reshape(-1, 1, 1, key_count).bool()
            if attention_mask is not None:
                if attention_mask.ndim <= 2:
                    allowed = allowed & attention_mask.reshape(-1, 1, 1, key_count).bool()
                else:
                    allowed = allowed & (attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0)
        if self.indexer is not None and loop_prefix_kv is None:
            topk = self._select_topk(x, latent_q, freqs_cis, allowed if dense else None, **metadata)
            if self.backend.attn == "tilelang":
                topk = topk.masked_fill(causal_lengths[:, None, None] == 0, -1)
            if dense:
                raw = topk.reshape(-1, 1, x.shape[-2], topk.shape[-1])
                valid = allowed.expand(raw.shape[0], -1, -1, -1).gather(-1, raw).view_as(topk)
                topk = topk.masked_fill(~valid, -1)
                if packed:
                    topk = F.pad(topk.int().unsqueeze(1), (0, self.index_topk - topk.shape[-1]), value=-1)
        else:
            if prev_topk_indices is None:
                raise ValueError("A shared indexer or later loop cycle requires prev_topk_indices.")
            topk = prev_topk_indices

        if dense:
            positions = topk.view(-1, 1, x.shape[-2], topk.shape[-1]).long()
            # Use one extra column for -1 slots so they cannot overwrite a valid key zero.
            prefix_mask = allowed.new_zeros((*positions.shape[:-1], key_count + 1))
            prefix_mask.scatter_(-1, positions.masked_fill(positions < 0, key_count), True)
            mask = prefix_mask[..., :key_count] & allowed
            if loop_prefix_kv is not None:
                window_mask = keys >= (starts + causal_lengths - self.window)[..., None]
                window_mask = allowed & window_mask.reshape(-1, 1, x.shape[-2], key_count)
                mask = torch.cat((mask, window_mask.expand_as(mask)), dim=-1)
                bank = torch.cat((loop_prefix_kv, bank), dim=-2)
            values = self._sdpa(torch.cat((q_plain, q_rot), -1), bank, mask)
        else:
            lengths = causal_lengths.clamp_max(self.index_topk).to(torch.int32)
            indices = topk
            if loop_prefix_kv is not None:
                # The cuDNN indexer returns ascending compact prefixes. Insert window coordinates immediately
                # after each prefix so forward and backward can use their lengths without re-sorting 2K keys.
                width = min(self.window, key_count)
                count = causal_lengths.clamp_max(width)
                offsets = torch.arange(width, device=x.device, dtype=torch.int32)
                window = (key_count + starts + causal_lengths - count)[:, None] + offsets
                window = window.masked_fill(offsets >= count[:, None], -1)
                if self.backend.attn == "tilelang":
                    indices = torch.cat((indices, window.unsqueeze(1)), dim=-1)
                else:
                    indices = F.pad(indices, (0, width), value=-1)
                    indices.scatter_(-1, (lengths[:, None] + offsets).long().unsqueeze(1), window.int().unsqueeze(1))
                lengths = (lengths + count).to(torch.int32)
                bank = torch.cat((loop_prefix_kv, bank), dim=0)
            values = self._sparse(q_plain, q_rot, bank, indices, lengths, metadata)
        return self.o_proj(values.flatten(-2)), topk, saved


class GlmLoopBlock(Block):
    """A physical GLM-5.4 block whose attention can read its own first-cycle KV."""

    attention_cls = GlmLoopMLA

    def forward(
        self,
        x: torch.Tensor,
        *,
        freqs_cis: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        loop_prefix_kv: torch.Tensor | None = None,
        save_kv: bool = False,
        loop_visit: int = 0,
        **metadata: Unpack[_PackedArgs],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Apply attention, the residual MLP or MoE, and carry the selection and first-cycle KV.

        Args:
            x: Local hidden states of shape [batch, sequence, hidden] or [local_tokens, hidden].
            freqs_cis: Complex frequencies with x's token axes and trailing dimension rope_dim/2.
            attention_mask: Optional batched key mask [batch, sequence] or full mask [batch, 1, queries, keys].
            padding_mask: Boolean padding mask on x's token axes, also used for MoE routing.
            prev_topk_indices: Prior selection in the layout of GlmLoopMLA.forward.
            loop_prefix_kv: First-cycle global compressed KV in the layout of GlmLoopMLA.forward.
            save_kv: Return the current global compressed KV for another cycle.
            loop_visit: Zero-based run index of this block in the forward pass (the loop cycle for a loop
                block). Stored on the gate's ``router_replay`` inside this call so whole-block activation
                checkpointing repeats the assignment on backward recomputation.
            **metadata: Packed/CP metadata described by GlmLoopMLA.forward.

        Returns:
            Updated hidden states with x's shape, top-k indices and optional saved KV as in GlmLoopMLA.forward.
        """
        if padding_mask is None and attention_mask is not None and attention_mask.ndim <= 2:
            padding_mask = ~attention_mask.bool()
        out, topk, kv = self.self_attn(
            self.input_layernorm(x),
            freqs_cis,
            attention_mask=attention_mask,
            padding_mask=padding_mask,
            prev_topk_indices=prev_topk_indices,
            loop_prefix_kv=loop_prefix_kv,
            save_kv=save_kv,
            **metadata,
        )
        x = x + out
        replay = getattr(getattr(self.mlp, "gate", None), "router_replay", None)
        if replay is not None:
            replay.visit = loop_visit
        return x + self._mlp(self.post_attention_layernorm(x), padding_mask), topk, kv
