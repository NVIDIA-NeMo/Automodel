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

"""Floating DSA/MLA baseline with explicit, differentiable per-forward KV sharing."""

import functools
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.distributed._functional_collectives as funcol
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.nn import functional as F

from nemo_automodel.components.attention.fa4 import import_fa4_modules
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.glm_moe_dsa.optimized_kernels import (
    is_dsa_kernel_available,
    tilelang_sparse_attention,
)
from nemo_automodel.components.models.mistral_large4.config import MistralLarge4Config
from nemo_automodel.components.models.mistral_large4.context_parallel import gather_tokens
from nemo_automodel.components.models.mistral_large4.rope_utils import (
    FP32LayerNorm,
    MistralLarge4RMSNorm,
    SSMax,
    append_rotary_key,
    apply_interleaved_rope,
    rotate_and_scale_query,
)
from nemo_automodel.shared.import_utils import safe_import

_INDEXER_NORM_EPS = 1e-6


def sparse_mla(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    value_weight: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """Run sparse MLA on local packed queries and gathered latent KV.

    Args:
        q: Contiguous CUDA BF16 [local_tokens, heads, 576] absorbed queries.
            The last 64 coordinates are rotary keys, or zeros in NoPE layers.
        kv: CUDA BF16 [global_tokens, 576] latent/rotary KV in CP-rank order.
        indices: Integer [local_tokens, selected_keys] global KV coordinates;
            -1 denotes invalid slots. Caller enforces document/causal boundaries.
        value_weight: BF16 [heads, value_dim, 512] differentiable KV-B value weight.
        scale: Original Mistral head-dimension attention scale.

    Returns:
        BF16 [local_tokens, heads, value_dim]. Empty query rows are zero and
        retain autograd dependencies, including the CP collective on KV.
        Inputs are never mutated. No dense query-by-global-key mask is built.
    """
    if not is_dsa_kernel_available("sparse_attn"):
        raise RuntimeError("Mistral TileLang sparse MLA requires the TileLang kernel dependencies")
    if q.device.type != "cuda" or q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16:
        raise ValueError("Mistral TileLang sparse MLA requires CUDA BF16 queries and KV")
    # External CUDA kernels read raw pointers and do not trigger PyTorch tensor
    # dispatch. Complete and unwrap functional all-gather before passing KV to
    # TileLang; wait_tensor preserves the collective autograd edge.
    kv = funcol.wait_tensor(kv)
    # The kernel consumes selected KV only; its block width is 64. Keep
    # real top-k choices unchanged and fill extra slots with the -1 sentinel.
    selected = F.pad(indices.to(torch.int32), (0, (-indices.shape[-1]) % 64), value=-1)
    rows = (selected >= 0).any(-1).nonzero(as_tuple=True)[0]
    # Do not send all-masked queries to the sparse softmax (0/0). Keep the KV
    # autograd edge even when this CP rank owns no valid queries, so every peer
    # executes the same backward collectives and returns remote-key gradients.
    zero = (q.sum() + kv.sum() + value_weight.sum()) * 0.0
    output = q.new_zeros((q.shape[0], q.shape[1], value_weight.shape[1])) + zero
    if rows.numel():
        values = tilelang_sparse_attention(
            q.index_select(0, rows).contiguous(),
            kv[:, None].contiguous(),
            selected.index_select(0, rows)[:, None].contiguous(),
            value_weight,
            scale,
        )
        output = output.index_copy(0, rows, values)
    return output


@functools.cache
def _flash_varlen_kernel(backend: str) -> Callable:
    """Import the FlashAttention 3 (Hopper) or FlashAttention 4 varlen entry point once."""
    if backend == "fa3":
        available, interface = safe_import("flash_attn_interface")
        if not available:
            raise ImportError(
                "backend.attn='fa3' requires FlashAttention 3 (flash_attn_interface), which is built for Hopper (SM90)."
            )
    else:
        (interface,) = import_fa4_modules("flash_attn.cute.interface")
    return interface.flash_attn_varlen_func


def flash_varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    scale: float,
    causal: bool,
    backend: str,
) -> torch.Tensor:
    """Run FlashAttention 3 or 4 within each segment of the concatenated queries and keys.

    Args:
        q: Queries [query_tokens, heads, qk_head_dim], the segments' queries concatenated.
        k: Keys [key_tokens, heads, qk_head_dim], the segments' keys concatenated.
        v: Values [key_tokens, heads, v_head_dim].
        cu_seqlens_q: int32 [segments + 1] cumulative query counts of the segments.
        cu_seqlens_k: int32 [segments + 1] cumulative key counts of the segments.
        max_seqlen_q: Longest query segment.
        max_seqlen_k: Longest key segment.
        scale: Softmax scale applied to the query-key product.
        causal: Mask keys after each query, aligning the mask to the bottom-right corner of each
            segment; otherwise every query attends to its whole key segment.
        backend: "fa3" or "fa4".

    Returns:
        Attention output [query_tokens, heads, v_head_dim].
    """
    output = _flash_varlen_kernel(backend)(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=scale,
        causal=causal,
    )
    # FlashAttention 4 also returns the log-sum-exp.
    return output if backend == "fa3" else output[0]


def _largest_group(starts: torch.Tensor, members: torch.Tensor) -> torch.Tensor:
    """Count the members of the largest group, on the device.

    Args:
        starts: bool [tokens], true where a group starts; a group lasts until the next start.
        members: bool [tokens], the tokens that count toward their group.

    Returns:
        int64 scalar, zero without members.
    """
    sizes = torch.zeros(starts.numel() + 1, dtype=torch.long, device=starts.device)
    return sizes.scatter_add_(0, starts.cumsum(0), members.long()).max()


@dataclass(frozen=True)
class ValidTokens:
    """Valid tokens of a dense selection, so FlashAttention spends no work on padding.

    Each document's valid keys form one varlen segment, cut where the local shard ends because
    later keys are invisible to the local queries. The segments are laid out once per forward,
    before the checkpointed blocks, so a block's recompute runs the same operations as its forward.

    Attributes:
        keys: int64 [valid_keys] ascending global positions of the valid keys.
        queries: int64 [valid_queries] ascending local positions of the valid queries.
        cu_seqlens_q: int32 [segments + 1] cumulative counts of the segments' local queries.
        cu_seqlens_k: int32 [segments + 1] cumulative counts of the segments' keys.
        max_seqlen_q: Longest query segment.
        max_seqlen_k: Longest key segment.
    """

    keys: torch.Tensor
    queries: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int

    @classmethod
    def from_documents(
        cls, documents: torch.Tensor, start: int, count: int, *, index_topk: int, device: torch.device
    ) -> "ValidTokens | None":
        """Lay out the valid tokens when every query selects all of its allowed keys.

        Args:
            documents: int64 [key_tokens] 1-based document IDs of the CP-global keys, 0 for padding,
                on the compute device or as a host copy.
            start: Global position of the first local token.
            count: Number of local tokens; the valid ones are the local queries.
            index_topk: DSA selection budget per query.
            device: Compute device, which receives the layout.

        Returns:
            The valid tokens, or None when a document has more than ``index_topk`` valid keys or
            is not one contiguous run of them. Both depend on the global keys only, so all CP
            ranks agree. The layout is built where ``documents`` live: from a host copy the host
            never waits for the GPU, and from the compute device it reads the counts back once.
        """
        valid = documents > 0
        position = torch.arange(documents.numel(), device=documents.device)
        local = valid & (position >= start) & (position < start + count)
        # A run is a maximal stretch of valid keys of one document.
        first = F.pad(documents[1:] != documents[:-1], (1, 0), value=True) & valid
        cut = first | (valid & (position == start + count))
        # Sorted, the documents that own a run repeat exactly when one owns several.
        owners = torch.where(first, documents, 0).sort().values
        split = ((owners[1:] == owners[:-1]) & (owners[1:] > 0)).sum()
        longest, split, segments, key_count, query_start, query_count, max_seqlen_q, max_seqlen_k = torch.stack(
            (
                _largest_group(first, valid),
                split,
                cut.sum(),
                valid.sum(),
                valid[:start].sum(),
                local.sum(),
                _largest_group(cut, local),
                _largest_group(cut, valid),
            )
        ).tolist()
        if longest > index_topk or split:
            return None
        # Stable sorts list the marked positions in order, with their counts already on the host.
        keys = torch.argsort(~valid, stable=True)[:key_count]
        queries = torch.argsort(~local[start : start + count], stable=True)[:query_count]
        # Each segment starts at its first key's index among the valid keys.
        starts = valid.cumsum(0)[torch.argsort(~cut, stable=True)[:segments]] - 1
        cu_seqlens_k = F.pad(starts, (0, 1), value=key_count)
        cu_seqlens_q = cu_seqlens_k.clamp(query_start, query_start + query_count) - query_start
        # A blocking copy would wait for the device to finish its queued work.
        layout = (
            tensor.to(device, non_blocking=True) for tensor in (keys, queries, cu_seqlens_q.int(), cu_seqlens_k.int())
        )
        return cls(*layout, max_seqlen_q, max_seqlen_k)


@dataclass(frozen=True)
class SequenceLayout:
    """Local token metadata plus optional CP-global keys, all flattened in rank order.

    Attributes:
        key_documents: Optional int64 [1, key_tokens] 1-based key document IDs, 0 for
            padding, built once per forward; their runs are the documents' key segments.
        dense_selection: Every document is one contiguous run of at most index_topk valid
            keys, so every query selects all of its allowed keys: attention is causal within
            each document and no backend runs the indexer.
        valid_tokens: The valid keys and local queries of a dense selection, else None.
    """

    positions: torch.Tensor
    sequence_ids: torch.Tensor
    valid: torch.Tensor
    cp_mesh: DeviceMesh | None = None
    key_sequence_ids: torch.Tensor | None = None
    key_valid: torch.Tensor | None = None
    key_documents: torch.Tensor | None = None
    dense_selection: bool = False
    valid_tokens: ValidTokens | None = None

    @classmethod
    def from_tokens(
        cls,
        positions: torch.Tensor,
        sequence_ids: torch.Tensor,
        valid: torch.Tensor,
        cp_mesh: DeviceMesh | None,
        *,
        index_topk: int,
        host_documents: torch.Tensor | None = None,
    ) -> "SequenceLayout":
        """Gather CP key metadata and decide whether DSA selection is dense.

        Args:
            positions: Integer document-relative positions [tokens], CP-local.
            sequence_ids: Nonnegative integer document IDs [tokens], CP-local.
            valid: Bool validity [tokens], CP-local.
            cp_mesh: Optional CP mesh whose ranks hold contiguous shards.
            index_topk: DSA selection budget per query.
            host_documents: Optional host copy, int64 with CP * tokens elements, of the 1-based
                key document IDs, 0 for padding.

        Returns:
            Layout with CP-global key documents and validity [CP * tokens]. Every CP rank
            derives the same dense flag from the same global keys. With ``host_documents`` the
            host decides without waiting for the GPU; otherwise it reads the device once.
        """
        key_ids = gather_tokens(sequence_ids, cp_mesh, differentiable=False)
        key_valid = gather_tokens(valid, cp_mesh, differentiable=False)
        documents = torch.where(key_valid, key_ids + 1, 0)
        source = documents
        if host_documents is not None:
            source = host_documents.reshape(-1)
            # The device checks the copy against its own keys; the host does not wait for the answer.
            torch._assert_async((source.to(documents.device, non_blocking=True) == documents).all())
        start = 0 if cp_mesh is None else cp_mesh.get_local_rank() * valid.numel()
        # A query's allowed keys are its document's valid keys up to itself. Padding that
        # splits a document into several runs would separate them into different segments.
        tokens = ValidTokens.from_documents(
            source, start, valid.numel(), index_topk=index_topk, device=documents.device
        )
        dense = tokens is not None
        return cls(positions, sequence_ids, valid, cp_mesh, key_ids, key_valid, documents[None], dense, tokens)

    def allowed(self, start: int, end: int) -> torch.Tensor:
        """Return an independent bool [query_tokens, key_tokens] causal document mask."""
        key_doc = self.sequence_ids if self.key_sequence_ids is None else self.key_sequence_ids
        key_valid = self.valid if self.key_valid is None else self.key_valid
        rows = torch.arange(key_valid.numel(), device=self.valid.device)
        offset = 0 if self.cp_mesh is None else self.cp_mesh.get_local_rank() * self.valid.numel()
        queries = torch.arange(start, end, device=self.valid.device) + offset
        return (
            (self.sequence_ids[start:end, None] == key_doc[None, :])
            & (rows[None, :] <= queries[:, None])
            & key_valid[None, :]
            & self.valid[start:end, None]
        )


class MistralLarge4Indexer(nn.Module):
    """Frozen hard DSA selector; an indexer training objective has not been specified."""

    def __init__(self, config: MistralLarge4Config, *, layer_idx: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.config = config
        self.use_rope = not config.indexer_nope_layer_flags[layer_idx]
        self.q_input_norm = nn.LayerNorm(config.hidden_size, eps=_INDEXER_NORM_EPS, dtype=dtype)
        self.wq_b = nn.Linear(config.hidden_size, config.index_n_heads * config.index_head_dim, bias=False, dtype=dtype)
        self.wk = nn.Linear(config.hidden_size, config.index_head_dim, bias=False, dtype=dtype)
        self.weights_proj = nn.Linear(config.hidden_size, config.index_n_heads, bias=False, dtype=dtype)
        self.k_norm = FP32LayerNorm(config.index_head_dim, eps=_INDEXER_NORM_EPS, dtype=torch.float32)
        self.ssmax = SSMax(config.index_n_heads, dtype)
        self.requires_grad_(False)

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        tables: tuple[torch.Tensor, torch.Tensor],
        layout: SequenceLayout,
    ) -> torch.Tensor:
        """Select valid causal keys with stable ascending-key tie breaking.

        Args:
            x: Floating tensor [tokens, hidden].
            tables: FP32 cosine/sine pair, each [tokens, rotary_dim / 2].
            layout: Local positions/document IDs/validity [tokens], optional global CP key metadata.

        Returns:
            Independent int64 indices [tokens, min(topk, tokens)], with -1 for
            missing keys. Selection is discrete and carries no LM-loss gradient.
            This floating baseline does not round queries/keys to serving FP8.
        """
        c = self.config
        q = self.wq_b(self.q_input_norm(x)).unflatten(-1, (c.index_n_heads, c.index_head_dim))
        k = self.k_norm(self.wk(x))
        q = self.ssmax(q, (layout.positions.float() + 1).log())
        if self.use_rope:
            d = c.qk_rope_head_dim
            q = torch.cat((apply_interleaved_rope(q[..., :d], tables), q[..., d:]), -1)
            k = torch.cat((apply_interleaved_rope(k[..., :d], tables), k[..., d:]), -1)
        k = gather_tokens(k, layout.cp_mesh, differentiable=False)
        selected = []
        # Head weights and scores stay FP32 inside an enclosing autocast region too. For a BF16
        # checkpoint the released implementation runs this projection in BF16 (its keep-in-FP32
        # entry applies to FP16 loads only); FP32 differs by at most half a BF16 ulp per weight.
        with torch.autocast(x.device.type, enabled=False):
            weights = F.linear(x.float(), self.weights_proj.weight.float()) * c.index_n_heads**-0.5
            # Query chunking bounds temporary scores; no persistent sequence-squared cache.
            for start in range(0, x.shape[0], 128):
                end = min(start + 128, x.shape[0])
                scores = torch.einsum("thd,sd->ths", q[start:end].float(), k.float()) * c.index_head_dim**-0.5
                scores = torch.einsum("th,ths->ts", weights[start:end], scores.relu())
                scores = scores.masked_fill(~layout.allowed(start, end), -torch.inf)
                values, indices = scores.sort(dim=-1, descending=True, stable=True)
                width = min(c.index_topk, k.shape[0])
                selected.append(indices[:, :width].masked_fill(~values[:, :width].isfinite(), -1))
        return torch.cat(selected)


class MistralLarge4Attention(nn.Module):
    """Direct-query MLA; KV consumers retain their source's autograd graph."""

    def __init__(
        self, config: MistralLarge4Config, backend: BackendConfig, *, layer_idx: int, dtype: torch.dtype
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.attn_backend = backend.attn
        self.use_rope = not config.nope_layer_flags[layer_idx]
        self.shares_kv = config.kv_source_layers[layer_idx] != layer_idx
        self.nope_dim = config.qk_nope_head_dim if self.use_rope else config.head_dim
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * config.head_dim, bias=False, dtype=dtype
        )
        if not self.shares_kv:
            self.kv_a_proj_with_mqa = nn.Linear(
                config.hidden_size,
                config.kv_lora_rank + (config.qk_rope_head_dim if self.use_rope else 0),
                bias=False,
                dtype=dtype,
            )
            self.kv_a_layernorm = MistralLarge4RMSNorm(
                config.kv_lora_rank, eps=config.rms_norm_eps, dtype=dtype, compile_norm=backend.compile_norm
            )
        self.kv_b_proj = nn.Linear(
            config.kv_lora_rank,
            config.num_attention_heads * (self.nope_dim + config.v_head_dim),
            bias=False,
            dtype=dtype,
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * config.v_head_dim, config.hidden_size, bias=False, dtype=dtype
        )
        self.ssmax = SSMax(config.num_attention_heads, dtype)
        self.indexer = (
            MistralLarge4Indexer(config, layer_idx=layer_idx, dtype=dtype)
            if config.index_sharing[layer_idx] == "full"
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        tables: tuple[torch.Tensor, torch.Tensor],
        layout: SequenceLayout,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None,
        indices: torch.Tensor | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor | None]:
        """Run selected sparse MLA, expanded-KV FlashAttention or the SDPA reference (including LoRA).

        Args:
            x: Floating tensor [tokens, hidden].
            tables: FP32 cosine/sine pair, each [tokens, rotary_dim / 2].
            layout: Local positions/document IDs/validity [tokens], optional global CP key metadata.
            shared_kv: Optional source latent [tokens, latent_dim] and rotated
                keys [tokens, rotary_dim], or [tokens, 0] for NoPE. Never detached.
            indices: Optional preceding full indexer's int64 selected keys
                [tokens, min(topk, tokens)], with -1 padding; None for a dense selection.

        Returns:
            Output [tokens, hidden], latent/rotary pair in shared_kv layouts,
            and selected keys in indices layout, or None for a dense selection.
            KV and indices may alias inputs; none of the inputs are modified.
            KV sharing stays local to each CP shard.
        """
        c = self.config
        if self.shares_kv:
            if shared_kv is None:
                raise ValueError(f"Layer {self.layer_idx} is missing source KV")
            latent, k_pe = shared_kv
        else:
            kv = self.kv_a_proj_with_mqa(x)
            latent = self.kv_a_layernorm(kv[..., : c.kv_lora_rank])
            k_pe = (
                apply_interleaved_rope(kv[..., c.kv_lora_rank :], tables)
                if self.use_rope
                else x.new_empty((x.shape[0], 0))
            )
        tokens = layout.valid_tokens if self.attn_backend in ("fa3", "fa4") else None
        query_input, query_tables, positions = x, tables, layout.positions
        if tokens is not None:
            query_input = x.index_select(0, tokens.queries)
            query_tables = (tables[0][tokens.queries], tables[1][tokens.queries])
            positions = positions[tokens.queries]
        q = self.q_proj(query_input).unflatten(-1, (c.num_attention_heads, c.head_dim))
        log_positions = (positions.float() + 1).log()
        if self.use_rope:
            q = rotate_and_scale_query(q, query_tables, self.ssmax.s, self.ssmax.b, log_positions)
        else:
            q = self.ssmax(q, log_positions)
        # Checked on every forward, also when a dense selection skips the indexer.
        if self.indexer is not None and any(p.requires_grad for p in self.indexer.parameters()):
            raise ValueError("DSA indexer must remain frozen until its training objective is specified")
        if layout.dense_selection:
            indices = None
        else:
            if self.indexer is not None:
                indices = self.indexer(x, tables, layout)
            if indices is None:
                raise ValueError("IndexShare requires preceding full-layer indices")
        if self.attn_backend == "tilelang":
            out = self._sparse_forward(q, latent, k_pe, indices, layout)
            return self.o_proj(out.flatten(-2)), (latent, k_pe), indices
        # Preserve the full latent cache for shared layers and fixed-size pipeline boundaries.
        # With CP disabled, the local valid keys can be selected before the KV up-projection.
        key_input, key_tail = latent, k_pe
        if tokens is not None and layout.cp_mesh is None:
            key_input = latent.index_select(0, tokens.keys)
            key_tail = k_pe.index_select(0, tokens.keys)
        kv = self.kv_b_proj(key_input).unflatten(-1, (c.num_attention_heads, self.nope_dim + c.v_head_dim))
        k, v = kv.split((self.nope_dim, c.v_head_dim), -1)
        if self.use_rope:
            k = append_rotary_key(k, key_tail)
        # Transport equal-sized shards before selecting CP-global keys. Keep the
        # reference SDPA operand layout, including when the gather is local.
        # FlashAttention without CP already holds the valid keys and reads strided K/V.
        if tokens is None or layout.cp_mesh is not None:
            transported = gather_tokens(torch.cat((k, v), -1), layout.cp_mesh, differentiable=True)
            k, v = transported.split((c.head_dim, c.v_head_dim), -1)
            if tokens is not None:
                k, v = k.index_select(0, tokens.keys), v.index_select(0, tokens.keys)
        if tokens is not None:
            if q.shape[0]:
                out = flash_varlen_attention(
                    q,
                    k,
                    v,
                    tokens.cu_seqlens_q,
                    tokens.cu_seqlens_k,
                    tokens.max_seqlen_q,
                    tokens.max_seqlen_k,
                    scale=c.head_dim**-0.5,
                    causal=True,
                    backend=self.attn_backend,
                )
            else:
                # Keep remote-key gradients connected when this CP rank has no queries.
                out = q.new_empty((0, c.num_attention_heads, c.v_head_dim)) + (q.sum() + k.sum() + v.sum()) * 0.0
            projected = self.o_proj(out.flatten(-2))
            return projected.new_zeros(x.shape).index_copy(0, tokens.queries, projected), (latent, k_pe), indices
        allowed = layout.allowed(0, x.shape[0])
        if not layout.dense_selection:
            # scatter_add correctly handles multiple -1 slots clamped to zero.
            mask = torch.zeros((x.shape[0], k.shape[0]), device=x.device, dtype=torch.int32)
            mask.scatter_add_(1, indices.clamp_min(0), (indices >= 0).to(torch.int32))
            allowed = mask.bool() & allowed
        # One SDPA call over all queries avoids rounding separate chunks of K/V gradients.
        out = F.scaled_dot_product_attention(
            q[None].transpose(1, 2),
            k[None].transpose(1, 2),
            v[None].transpose(1, 2),
            attn_mask=allowed[None, None],
            dropout_p=0.0,
            scale=c.head_dim**-0.5,
        )[0].transpose(0, 1)
        return self.o_proj(out.flatten(-2)), (latent, k_pe), indices

    def _sparse_forward(
        self,
        q: torch.Tensor,
        latent: torch.Tensor,
        k_pe: torch.Tensor,
        indices: torch.Tensor | None,
        layout: SequenceLayout,
    ) -> torch.Tensor:
        """Absorb KV-B into queries/outputs and gather compressed KV for sparse MLA.

        Args:
            q: Local [tokens, heads, head_dim] rotated/scaled queries.
            latent: Local [tokens, 512] normalized KV, possibly shared from another layer.
            k_pe: Local [tokens, 64] rotated keys, or [tokens, 0] for NoPE.
            indices: Integer [tokens, selected_keys] global KV indices with -1 padding, or
                None for a dense selection of every allowed key.
            layout: Local/global document, position and validity metadata as documented
                by SequenceLayout. Global keys use CP-rank concatenation order.

        Returns:
            Local [tokens, heads, value_dim] attention outputs. KV-B effective weights
            stay differentiable, retaining nonzero LoRA A/B gradients. NoPE uses a
            zero rotary tail so the same 512+64 kernel applies exactly.
        """
        c = self.config
        materialize = getattr(self.kv_b_proj, "materialize_effective_weight", None)
        weight = materialize() if materialize is not None else self.kv_b_proj.weight
        weight = weight.view(c.num_attention_heads, self.nope_dim + c.v_head_dim, c.kv_lora_rank)
        key_weight, value_weight = weight.split((self.nope_dim, c.v_head_dim), dim=1)
        q_absorbed = torch.einsum("thd,hdc->thc", q[..., : self.nope_dim], key_weight.to(q.dtype))
        q_tail = q[..., self.nope_dim :] if self.use_rope else q.new_zeros((*q.shape[:-1], 64))
        key_tail = k_pe if self.use_rope else latent.new_zeros((latent.shape[0], 64))
        kv = gather_tokens(torch.cat((latent, key_tail), -1), layout.cp_mesh, differentiable=True)
        key_docs = layout.sequence_ids if layout.key_sequence_ids is None else layout.key_sequence_ids
        key_valid = layout.valid if layout.key_valid is None else layout.key_valid
        offset = 0 if layout.cp_mesh is None else layout.cp_mesh.get_local_rank() * q.shape[0]
        query_indices = torch.arange(q.shape[0], device=q.device) + offset
        if indices is None:
            # Dense selection: candidates run from each query's document start, since every
            # document is one contiguous run; the mask below drops keys outside the document.
            documents = layout.key_documents[0]
            keys = torch.arange(documents.numel(), device=documents.device)
            first = F.pad(documents[1:] != documents[:-1], (1, 0), value=True)
            starts = torch.where(first, keys, 0).cummax(0).values[query_indices]
            indices = starts[:, None] + torch.arange(min(c.index_topk, kv.shape[0]), device=q.device)
        safe = indices.clamp(0, kv.shape[0] - 1)
        allowed = (
            (indices >= 0)
            & (indices < kv.shape[0])
            & (indices <= query_indices[:, None])
            & (layout.sequence_ids[:, None] == key_docs[safe])
            & layout.valid[:, None]
            & key_valid[safe]
        )
        return sparse_mla(
            torch.cat((q_absorbed, q_tail), -1).contiguous(),
            kv,
            indices.masked_fill(~allowed, -1),
            value_weight.to(q.dtype),
            scale=c.head_dim**-0.5,
        )
