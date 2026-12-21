# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Provenance: the blocks follow the model's reference implementation by its authors (Apache License 2.0,
# Copyright NVIDIA Corporation and the HuggingFace Inc. team), not published yet; the URL and revision are added
# when it is.
# The indexer loss (``Nemotron4Indexer.loss`` with ``_target`` and ``_divergence``) follows
# ``compute_gqa_dsa_indexer_loss`` of Megatron-LM at commit a3ce7355d88bbcf97de59f959c2daf112c275e71:
# https://github.com/NVIDIA/Megatron-LM/blob/a3ce7355d88bbcf97de59f959c2daf112c275e71/megatron/core/transformer/experimental_attention_variant/dsa_gqa.py
# Copyright (c) 2026, NVIDIA CORPORATION, under the BSD 3-Clause license of that repository's LICENSE file.

"""Blocks of the Nemotron Shortcut text decoder.

Every block reads a branch input from the wide residual (``num_streams`` copies of the hidden width, carried
flattened as [batch, sequence, num_streams * hidden]) as a learned mix of the streams, and writes the branch
output back to every stream with a learned per-stream gain after a learned per-stream retention.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from nemo_automodel.components.attention.utils import (
    initialize_attn_module_and_func,
    postprocess_output_for_attn,
    preprocess_args_and_kwargs_for_attn,
)
from nemo_automodel.components.models.common import (
    BackendConfig,
    initialize_linear_module,
    initialize_rms_norm_module,
)
from nemo_automodel.components.models.mistral_large4.attention import weighted_relu_index_scores
from nemo_automodel.components.models.nemotron_shortcut.config import LayerType, Nemotron4TextConfig
from nemo_automodel.components.models.nemotron_shortcut.cp import gather_sequence
from nemo_automodel.components.models.nemotron_shortcut.gdp import Nemotron4GDPMixer, Nemotron4PackedRows
from nemo_automodel.components.models.nemotron_shortcut.moe import Nemotron4MLP, Nemotron4MoE
from nemo_automodel.components.models.nemotron_shortcut.regions import (
    StreamRegions,
    eager_input_only_region,
    read_chain,
    stream_regions,
    write_factors_chain,
)
from nemo_automodel.components.models.qwen3_8_flash_next.fa4_qsa import fa4_sparse_gqa_attention
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.megatron.moe_utils import MoEAuxLossAutoScaler

# The stream arithmetic of the blocks without ``BackendConfig.compile_hc``: the FP32 chains of the compiled
# regions, run as written. The node keeps its inputs and no FP32 tensor of the streams' size.
_READ = eager_input_only_region(read_chain)
_WRITE = eager_input_only_region(write_factors_chain)
_ATTENTION_BACKENDS = ("sdpa", "fa4")
# Queries the indexer scores at a time: the transient scores are [batch, chunk, sequence] in FP32, and those of
# the indexer loss [batch, heads, chunk, sequence].
_INDEXER_QUERY_CHUNK = 1024
# Floor inside the logarithms of the indexer loss.
_INDEXER_LOSS_EPS = 1e-10


class Nemotron4WideResidualRead(nn.Module):
    """FP32 logits of one read from the wide residual.

    The logits live in their own module, under the checkpoint's name, so that FSDP gathers them in FP32 beside
    the lower-precision weights of the block. ``forward`` returns the read weights for ``read_streams``.
    """

    def __init__(self, num_streams: int) -> None:
        super().__init__()
        self.logit = nn.Parameter(torch.zeros(num_streams, dtype=torch.float32))

    def forward(self, logits: bool = False) -> torch.Tensor:
        """Return the read weights, or the logits for a compiled stream region.

        Args:
            logits: Whether to return the logits; the call still runs the FSDP hooks of the module.

        Returns:
            FP32 tensor of shape [num_streams]: ``sigmoid(logit)``, or a view of ``logit``.
        """
        if logits:
            # A view, not the parameter: FSDP registers a backward hook on every output of the module, and a
            # hook on the parameter itself would stay and run in every later backward pass.
            return self.logit.view_as(self.logit)
        return torch.sigmoid(self.logit.float())


class Nemotron4WideResidualConnection(nn.Module):
    """FP32 read, write and retention logits of one branch on the wide residual.

    ``forward`` returns the gains for ``read_streams`` and ``write_streams``; see ``Nemotron4WideResidualRead``
    for why the logits have a module of their own.
    """

    def __init__(self, num_streams: int, retention_max_forget: float) -> None:
        super().__init__()
        self.retention_max_forget = retention_max_forget
        self.read_logit = nn.Parameter(torch.zeros(num_streams, dtype=torch.float32))
        self.write_logit = nn.Parameter(torch.zeros(num_streams, dtype=torch.float32))
        self.retention_logit = nn.Parameter(torch.zeros(num_streams, dtype=torch.float32))

    def forward(self, logits: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the gains of the branch, or the logits for a compiled stream region.

        Args:
            logits: Whether to return the logits; the call still runs the FSDP hooks of the module.

        Returns:
            Three FP32 tensors of shape [num_streams]: the read weights ``sigmoid(read_logit)``, the write gains
            ``2 * sigmoid(write_logit)`` and the retention ``1 - max_forget * sigmoid(-retention_logit)``; or
            views of the read, write and retention logits.
        """
        if logits:
            # Views, not the parameters; see ``Nemotron4WideResidualRead.forward``.
            return (
                self.read_logit.view_as(self.read_logit),
                self.write_logit.view_as(self.write_logit),
                self.retention_logit.view_as(self.retention_logit),
            )
        read = torch.sigmoid(self.read_logit.float())
        write = 2.0 * torch.sigmoid(self.write_logit.float())
        retention = 1.0 - self.retention_max_forget * torch.sigmoid(-self.retention_logit.float())
        return read, write, retention


def read_streams(streams: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Read one hidden-width tensor from the wide residual as a weighted mix of the streams.

    Args:
        streams: Tensor of shape [batch, sequence, num_streams * hidden]; stream ``i`` is the slice
            ``[..., i * hidden : (i + 1) * hidden]``.
        weights: FP32 tensor of shape [num_streams].

    Returns:
        Tensor of shape [batch, sequence, hidden] in the dtype of ``streams``: the mix is computed in FP32 with
        the FP32 weights and rounded once.
    """
    return _READ(streams, weights)


def write_streams(
    streams: torch.Tensor, update: torch.Tensor, write: torch.Tensor, retention: torch.Tensor
) -> torch.Tensor:
    """Scale every stream by its retention and add the branch output with the stream's write gain.

    Args:
        streams: Tensor of shape [batch, sequence, num_streams * hidden], stream-major along the last axis.
        update: Tensor of shape [batch, sequence, hidden]; the branch output.
        write: FP32 tensor of shape [num_streams]; the write gains.
        retention: FP32 tensor of shape [num_streams]; the retention factors.

    Returns:
        A new tensor with the shape and dtype of ``streams``: ``streams[i] * retention[i] + update * write[i]``,
        computed in FP32 with the FP32 factors and rounded once. A retention such as 0.999 lies between two
        BF16 values and would act as 1.0 if it were rounded to the dtype of the streams first.
    """
    return _WRITE(streams, update, write, retention)


def block_stream_regions(config: Nemotron4TextConfig, backend: BackendConfig) -> StreamRegions | None:
    """Return the compiled stream regions of ``BackendConfig.compile_hc``, or ``None`` when it is off.

    The regions compute the block norms themselves, in FP32 like ``rms_norm='torch_fp32'``.

    Raises:
        ValueError: If ``compile_hc`` is set with another ``rms_norm`` backend.
    """
    if not backend.compile_hc:
        return None
    if backend.rms_norm != "torch_fp32":
        raise ValueError(
            f"Nemotron Shortcut compile_hc computes the block norms in FP32 and needs rms_norm='torch_fp32', "
            f"got rms_norm={backend.rms_norm!r}"
        )
    return stream_regions(config.rms_norm_eps, config.wide_residual_retention_max_forget)


class Nemotron4IndexerProjection(nn.Module):
    """Weight of one indexer projection, under the checkpoint's name ``weight``.

    Frozen unless the indexer loss is enabled. Not an ``nn.Linear``, so that a LoRA pattern such as ``*_proj``
    attaches no adapter to a projection that the language-model loss does not reach.
    """

    def __init__(self, in_features: int, out_features: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype), requires_grad=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project [..., in_features] to [..., out_features] in the dtype of the weight."""
        return F.linear(hidden_states, self.weight)


class Nemotron4IndexerBase(nn.Module):
    """Key selection of sparse attention: every query keeps its ``index_topk`` highest-scoring visible keys.

    A subclass holds the projections that read the input of the attention (``project``) and scores a chunk of
    queries against the keys of the row (``scores``). All attention heads share the selection, which is a set
    of indices: the language-model loss sends no gradient into the projections.
    """

    # Queries scored at a time.
    query_chunk = _INDEXER_QUERY_CHUNK

    def __init__(self, index_topk: int) -> None:
        super().__init__()
        self.index_topk = index_topk
        self.loss_coeff = 0.0

    def project(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project the input of the attention, [batch, sequence, hidden], to the indexer queries and keys.

        Returns:
            Queries of shape [batch, sequence, query_width] and keys of shape [batch, sequence, key_width], in
            the model dtype.
        """
        raise NotImplementedError

    def scores(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        """Score a chunk of queries, [batch, chunk, query_width], against FP32 keys [batch, key_width, sequence].

        Returns:
            FP32 tensor of shape [batch, chunk, sequence].
        """
        raise NotImplementedError

    def enable_loss(self, coeff: float, use_sparse_loss: bool) -> None:
        """Make the projections trainable by an indexer loss with weight ``coeff``."""
        raise NotImplementedError

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        rows: Nemotron4PackedRows | None = None,
    ) -> torch.Tensor:
        """Select the keys of every query among the keys it may see.

        A query may see itself and the tokens before it in its document (its segment of ``rows``, or the valid
        tokens of its row). The queries are scored in chunks of ``query_chunk``, so the scores held at any time
        do not grow with the number of queries of the row.

        Args:
            hidden_states: Tensor of shape [batch, local_sequence, hidden]: the input of the attention; with
                context parallelism this rank's tokens.
            attention_mask: Optional boolean tensor of shape [batch, sequence], true for valid tokens; unused
                with ``rows``.
            rows: Optional layout of packed rows. With context parallelism every rank scores its own queries
                against the keys gathered from the whole rows.

        Returns:
            Int32 tensor of shape [batch, local_sequence, index_topk] with the positions in the row of the keys
            each query keeps, in no particular order: all its visible keys when it has at most ``index_topk``
            of them, otherwise its ``index_topk`` highest-scoring visible keys. Unused entries are -1. The row
            exceeds ``index_topk``.
        """
        query, key = self.project(hidden_states)
        first = 0
        if rows is not None and rows.cp is not None:
            key, first = gather_sequence(key, rows.cp), rows.cp.rank * query.shape[1]
        key = key.float().transpose(-1, -2)
        position = torch.arange(key.shape[-1], device=query.device)
        kept = []
        # ``chunk`` holds positions in the row: those of this rank's queries.
        for chunk in position[first : first + query.shape[1]].split(self.query_chunk):
            with torch.autocast(device_type=query.device.type, enabled=False):
                scores = self.scores(query[:, chunk - first], key)
            hidden = _hidden_keys(chunk, position, attention_mask, rows)
            top = scores.masked_fill_(hidden, float("-inf")).topk(self.index_topk, dim=-1)
            # A query with fewer visible keys than ``index_topk`` also picked hidden ones.
            kept.append(top.indices.to(torch.int32).masked_fill_(top.values == float("-inf"), -1))
        return torch.cat(kept, dim=1)


class Nemotron4Indexer(Nemotron4IndexerBase):
    """Single-head indexer: one query projection and one key projection of width ``index_head_dim``.

    The score of a query and a key is the plain dot product of the two projections, accumulated in FP32 from
    projections computed in the model dtype. The projections are frozen unless ``enable_loss`` sets a
    coefficient; ``loss`` then trains them to predict the attention weights.
    """

    def __init__(self, config: Nemotron4TextConfig, dtype: torch.dtype) -> None:
        super().__init__(config.index_topk)
        self.score_scale = config.index_head_dim**-0.5
        self.attention_scale = config.head_dim**-0.5
        self.use_sparse_loss = False
        # The divergence of the last training forward, before the coefficient; None until then.
        self.last_loss: torch.Tensor | None = None
        self.q_proj = Nemotron4IndexerProjection(config.hidden_size, config.index_head_dim, dtype)
        self.k_proj = Nemotron4IndexerProjection(config.hidden_size, config.index_head_dim, dtype)

    def project(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the queries and keys, each of shape [batch, sequence, index_head_dim]."""
        return self.q_proj(hidden_states), self.k_proj(hidden_states)

    def scores(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        """Return the FP32 dot products [batch, chunk, sequence] of queries [batch, chunk, index_head_dim]."""
        return torch.matmul(query.float(), key)

    def enable_loss(self, coeff: float, use_sparse_loss: bool) -> None:
        """Make the projections trainable by ``loss``.

        Args:
            coeff: Positive weight of the loss.
            use_sparse_loss: Compare the two distributions over the selected keys instead of all visible keys.
        """
        self.loss_coeff = coeff
        self.use_sparse_loss = use_sparse_loss
        self.requires_grad_(True)

    def loss(
        self,
        hidden_states: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        selected: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        rows: Nemotron4PackedRows | None,
    ) -> torch.Tensor:
        """Divergence of the indexer's key distribution from the attention weights, times the coefficient.

        For every query the target is the softmax of the attention scores, summed over the heads and
        normalized; the prediction is the softmax of the indexer scores divided by ``sqrt(index_head_dim)``.
        Inputs and target are detached: the gradient reaches the two projections only. The queries are taken
        in chunks of ``_INDEXER_QUERY_CHUNK``. The target of a chunk is computed once and kept for the backward
        pass ([batch, chunk, sequence] in FP32); the prediction is recomputed there, so the other tensors held
        at any time are [batch, heads, chunk, sequence] whatever the row length.

        Without activation checkpointing of the block, the targets of all chunks stay until the backward pass:
        batch x sequence x sequence FP32 values per attention block. Measured on the Nano model with EP16 on
        GB300 (276.6 GiB per GPU): a device peak of 270.2 GiB with two rows of 6,656 tokens per rank and of
        274.4 GiB with one row of 13,312 tokens.

        Args:
            hidden_states: Tensor of shape [batch, sequence, hidden]: the input of the attention.
            query: Attention queries of shape [batch, sequence, heads, head_dim].
            key: Attention keys of shape [batch, sequence, key_heads, head_dim].
            selected: Key positions the attention keeps, as ``forward`` returns them, or None when the row is
                at most ``index_topk`` tokens. The sparse loss takes both distributions over them, the dense
                loss over the keys a query may see.
            attention_mask: Optional boolean tensor of shape [batch, sequence], true for the queries that
                count; without ``rows`` also the keys a query may see.
            rows: Optional layout of packed rows.

        Returns:
            FP32 scalar: the Kullback-Leibler divergence summed over the keys and averaged over the queries
            that count, times the coefficient.

        Raises:
            RuntimeError: If the projections are frozen, as under a PEFT method.
        """
        if not self.q_proj.weight.requires_grad:
            raise RuntimeError(
                "The Nemotron Shortcut indexer loss (indexer_loss_coeff) trains the indexer projections, but the base "
                "weights, the indexer included, are frozen (a PEFT recipe freezes them)"
            )
        hidden_states = hidden_states.detach()
        batch, sequence, _ = hidden_states.shape
        index_key = self.k_proj(hidden_states).float().transpose(-1, -2)
        position = torch.arange(sequence, device=hidden_states.device)
        total = index_key.new_zeros(())
        for chunk in position.split(_INDEXER_QUERY_CHUNK):
            hidden = _hidden_keys(chunk, position, attention_mask, rows)
            if self.use_sparse_loss and selected is not None:
                # The unused entries (-1) land in a column past the row that is dropped.
                kept = torch.zeros(batch, chunk.numel(), sequence + 1, dtype=torch.bool, device=selected.device)
                hidden = ~kept.scatter_(-1, selected[:, chunk].long() % (sequence + 1), True)[..., :sequence]
            divergence = checkpoint(
                self._divergence,
                self.q_proj(hidden_states[:, chunk]),
                index_key,
                self._target(query[:, chunk], key, hidden),
                hidden,
                use_reentrant=False,
            )
            total = total + (divergence if attention_mask is None else divergence * attention_mask[:, chunk]).sum()
        mean = total / (batch * sequence if attention_mask is None else attention_mask.sum().clamp_min(1))
        self.last_loss = mean.detach()
        return mean * self.loss_coeff

    @torch.no_grad()
    def _target(self, query: torch.Tensor, key: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Attention weights of one chunk of queries, summed over the heads and normalized.

        Args:
            query: Attention queries of shape [batch, chunk, heads, head_dim].
            key: Attention keys of shape [batch, sequence, key_heads, head_dim].
            hidden: Boolean tensor of shape [batch or 1, chunk, sequence], true for the keys left out.

        Returns:
            FP32 tensor of shape [batch, chunk, sequence].
        """
        with torch.autocast(device_type=query.device.type, enabled=False):
            target = query.new_zeros(query.shape[0], query.shape[1], key.shape[1], dtype=torch.float32)
            # [batch, key_heads, heads per key head, chunk, head_dim]
            heads = query.unflatten(2, (key.shape[2], -1)).permute(0, 2, 3, 1, 4)
            for group in range(key.shape[2]):
                group_keys = key[:, :, group].float().transpose(-1, -2).unsqueeze(1)
                # [batch, heads per key head, chunk, sequence]
                attention = torch.matmul(heads[:, group].float(), group_keys) * self.attention_scale
                target += torch.softmax(attention.masked_fill_(hidden.unsqueeze(1), float("-inf")), dim=-1).sum(dim=1)
            return target.div_(target.sum(dim=-1, keepdim=True))

    def _divergence(
        self, index_query: torch.Tensor, index_key: torch.Tensor, target: torch.Tensor, hidden: torch.Tensor
    ) -> torch.Tensor:
        """Divergence of one chunk of queries.

        Args:
            index_query: Indexer queries of shape [batch, chunk, index_head_dim].
            index_key: FP32 indexer keys of shape [batch, index_head_dim, sequence].
            target: FP32 attention weights of shape [batch, chunk, sequence], as ``_target`` returns them.
            hidden: Boolean tensor of shape [batch or 1, chunk, sequence], true for the keys left out.

        Returns:
            FP32 tensor of shape [batch, chunk].
        """
        with torch.autocast(device_type=index_query.device.type, enabled=False):
            scores = torch.matmul(index_query.float(), index_key) * self.score_scale
            predicted = torch.softmax(scores.masked_fill(hidden, float("-inf")), dim=-1)
            divergence = target * (torch.log(target + _INDEXER_LOSS_EPS) - torch.log(predicted + _INDEXER_LOSS_EPS))
            return divergence.sum(dim=-1)


class Nemotron4MultiHeadIndexer(Nemotron4IndexerBase):
    """Multi-head indexer: ``index_num_heads`` query heads, one key and a weight per query head.

    The queries read the layer-normed input, the keys are layer-normed after their projection, and the score of
    a query and a key is ``sum_h weight[h] * relu(query[h] . key) / sqrt(index_head_dim * index_num_heads)``.
    Projections and norms run in the model dtype and the scores are accumulated in FP32. The head weights are the
    exception: a BF16 product this narrow comes out of the GPU with bits, and for some sizes an error, that
    depend on the number of tokens in the call, so they are accumulated in FP32 and then rounded to the model
    dtype. The indexer is frozen: no loss is defined for it.
    """

    # The scores of a chunk are [batch, chunk, heads, sequence] before the heads are summed.
    query_chunk = 128

    def __init__(self, config: Nemotron4TextConfig, dtype: torch.dtype) -> None:
        super().__init__(config.index_topk)
        self.num_heads = config.index_num_heads
        self.head_dim = config.index_head_dim
        self.q_input_norm = nn.LayerNorm(config.hidden_size, eps=config.index_norm_eps, dtype=dtype)
        self.wq_b = Nemotron4IndexerProjection(config.hidden_size, self.num_heads * self.head_dim, dtype)
        self.wk = Nemotron4IndexerProjection(config.hidden_size, self.head_dim, dtype)
        self.weights_proj = Nemotron4IndexerProjection(config.hidden_size, self.num_heads, dtype)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=config.index_norm_eps, dtype=dtype)
        self.requires_grad_(False)

    def project(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the query heads followed by their weights, [batch, sequence, index_num_heads *
        (index_head_dim + 1)], and the normed keys, [batch, sequence, index_head_dim]."""
        query = self.wq_b(self.q_input_norm(hidden_states))
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            weights = F.linear(hidden_states.float(), self.weights_proj.weight.float()).to(query.dtype)
        return torch.cat((query, weights), dim=-1), self.k_norm(self.wk(hidden_states))

    def scores(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        """Return the head-weighted rectified dot products [batch, chunk, sequence] in FP32."""
        heads = query[..., : -self.num_heads].float().unflatten(-1, (self.num_heads, self.head_dim))
        weights = query[..., -self.num_heads :].float() * self.num_heads**-0.5
        return weighted_relu_index_scores(heads, key.transpose(-1, -2), weights)

    def enable_loss(self, coeff: float, use_sparse_loss: bool) -> None:
        """Reject the indexer loss, which is defined for the single-head indexer only."""
        raise NotImplementedError(
            "The Nemotron Shortcut indexer loss (indexer_loss_coeff) is not implemented for the multi-head indexer"
        )


def _hidden_keys(
    chunk: torch.Tensor, position: torch.Tensor, attention_mask: torch.Tensor | None, rows: Nemotron4PackedRows | None
) -> torch.Tensor:
    """Mark the keys that a chunk of queries may not see.

    A query sees itself and the tokens before it in its document: its segment of ``rows``, or the valid tokens
    of its row.

    Args:
        chunk: Int64 tensor of shape [chunk] with the row positions of the queries.
        position: Int64 tensor of shape [sequence] with the row positions of the keys.
        attention_mask: Optional boolean tensor of shape [batch, sequence], true for valid tokens; unused with
            ``rows``.
        rows: Optional layout of packed rows.

    Returns:
        Boolean tensor of shape [batch or 1, chunk, sequence], true for the hidden keys.
    """
    hidden = (position > chunk.unsqueeze(-1)).unsqueeze(0)
    if rows is not None:
        # Two tokens share a segment when it starts at the same row index.
        start = position - rows.position
        hidden = hidden | (start[:, chunk].unsqueeze(-1) != start.unsqueeze(-2))
    elif attention_mask is not None:
        hidden = hidden | ~attention_mask.bool().unsqueeze(-2)
    return hidden


class Nemotron4Attention(nn.Module):
    """Causal grouped-query attention without positional encoding.

    When ``index_topk`` is set and the row is longer, every query attends only to the keys selected by the
    indexer. Otherwise it attends to every visible key using the dense kernel, or the route kernel under
    context parallelism.

    ``attn='fa4'`` hands the selected key positions to the FlashAttention 4 route kernel, which holds one byte
    per query and key for all heads and no score matrix: the path for training. ``attn='sdpa'`` turns them into
    a boolean mask of shape [batch, sequence, sequence] and is the CPU and FP32 reference.

    With context parallelism a rank attends from its own tokens to the keys and values gathered from the whole
    rows: the selection, the masks and the kernel's table are [local tokens, row], so they shrink with the
    number of ranks, and the selected positions are positions in the row.

    With the indexer loss enabled (``Nemotron4Indexer.enable_loss``) a training forward attaches the loss to
    the output through ``MoEAuxLossAutoScaler``: the backward pass of the language-model loss then also runs
    the backward pass of the indexer loss. That is the mechanism of the MoE balancing loss, another loss that
    a layer computes from its own input and that no output of the model carries; the recipes set its scale
    every step (``BaseRecipe._set_moe_aux_loss_backward_scale``), which makes the gradient that of the
    indexer loss averaged over the model forwards of the optimizer step.
    """

    def __init__(self, config: Nemotron4TextConfig, backend: BackendConfig, dtype: torch.dtype) -> None:
        super().__init__()
        if backend.attn not in _ATTENTION_BACKENDS:
            raise ValueError(f"Nemotron Shortcut attention supports {_ATTENTION_BACKENDS}, got attn={backend.attn!r}")
        self.backend = backend
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        linear = backend.linear
        self.q_proj = initialize_linear_module(linear, config.hidden_size, self.num_heads * self.head_dim, dtype=dtype)
        self.k_proj = initialize_linear_module(
            linear, config.hidden_size, self.num_kv_heads * self.head_dim, dtype=dtype
        )
        self.v_proj = initialize_linear_module(
            linear, config.hidden_size, self.num_kv_heads * self.head_dim, dtype=dtype
        )
        self.o_proj = initialize_linear_module(linear, self.num_heads * self.head_dim, config.hidden_size, dtype=dtype)
        self.attn_module, self.attn_func = initialize_attn_module_and_func(
            backend.attn,
            self.num_heads,
            self.head_dim,
            self.head_dim,
            self.head_dim**-0.5,
            num_gqa_groups=self.num_kv_heads,
        )
        indexer_cls = Nemotron4Indexer if config.index_num_heads is None else Nemotron4MultiHeadIndexer
        self.indexer = indexer_cls(config, dtype) if config.index_topk is not None else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        rows: Nemotron4PackedRows | None = None,
    ) -> torch.Tensor:
        """Attend every token to itself and the valid tokens before it in its document.

        Args:
            hidden_states: Tensor of shape [batch, sequence, hidden].
            attention_mask: Optional boolean tensor of shape [batch, sequence], true for valid tokens; rows are
                right-padded. Padded keys are not attended. Unused with ``rows``, whose padding runs are
                segments of their own.
            rows: Optional layout of packed rows; without it every row is one document.

        Returns:
            Tensor with the shape and dtype of ``hidden_states``.
        """
        batch, sequence, _ = hidden_states.shape
        indexer_input = hidden_states
        train_indexer = (
            self.indexer is not None and self.indexer.loss_coeff > 0 and self.training and torch.is_grad_enabled()
        )
        query = self.q_proj(hidden_states).view(batch, sequence, self.num_heads, self.head_dim)
        key = self.k_proj(hidden_states).view(batch, sequence, self.num_kv_heads, self.head_dim)
        value = self.v_proj(hidden_states).view(batch, sequence, self.num_kv_heads, self.head_dim)
        attn = self.backend.attn
        cp = None if rows is None else rows.cp
        if train_indexer:
            if cp is not None:
                raise NotImplementedError(
                    "The Nemotron Shortcut indexer loss (indexer_loss_coeff) is not implemented with context "
                    "parallelism"
                )
            loss_query, loss_key = query.detach(), key.detach()
        # ``first`` is the place of the local queries in the rows of ``keys`` tokens that hold the keys.
        first, keys = 0, sequence
        if cp is not None:
            # Every rank attends from its own tokens to the keys and values of the whole rows.
            key, value = gather_sequence(key, cp), gather_sequence(value, cp)
            first, keys = cp.rank * sequence, key.shape[1]
        sparse = self.indexer is not None and keys > self.indexer.index_topk
        selected = self.indexer(indexer_input, attention_mask, rows) if sparse else None
        indexer_loss = None
        if train_indexer:
            indexer_loss = self.indexer.loss(indexer_input, loss_query, loss_key, selected, attention_mask, rows)
        # With context parallelism a row short enough to stay dense has no kernel call of local queries over
        # documents: the route kernel then gets every visible key.
        routed = sparse or cp is not None
        if (attn == "sdpa" and (sparse or rows is not None)) or (routed and not sparse):
            if rows is not None:
                # Two tokens share a segment when it starts at the same row index; the mask is causal inside it.
                start = torch.arange(keys, device=hidden_states.device) - rows.position
                visible = (start[:, first : first + sequence].unsqueeze(-1) == start.unsqueeze(-2)).tril(first)
            else:
                visible = torch.ones(1, sequence, sequence, dtype=torch.bool, device=hidden_states.device).tril()
                if attention_mask is not None:
                    visible = visible & attention_mask.bool().unsqueeze(1)
            mask = visible
            if selected is not None:
                # The unused entries (-1) land in a column past the row that is dropped.
                mask = torch.zeros(batch, sequence, keys + 1, dtype=torch.bool, device=selected.device)
                mask = mask.scatter_(-1, selected.long() % (keys + 1), True)[..., :keys]
            elif attn == "fa4":
                selected = torch.arange(keys, dtype=torch.int32, device=mask.device).where(mask, -1)
        if routed and attn == "fa4":
            output = fa4_sparse_gqa_attention(query, key, value, selected, softmax_scale=self.head_dim**-0.5)
        else:
            if rows is None and not sparse:
                args = preprocess_args_and_kwargs_for_attn(query, key, value, attention_mask, attn)
            elif attn == "sdpa":
                args = preprocess_args_and_kwargs_for_attn(query, key, value, mask.unsqueeze(1), attn)
            else:
                # The row length bounds every segment, so no host value is read for the longest one.
                args = preprocess_args_and_kwargs_for_attn(
                    query, key, value, None, attn, cu_seqlens=rows.offsets, max_seqlen=sequence
                )
            query, key, value, kwargs = args
            output = postprocess_output_for_attn(self.attn_func(query, key, value, **kwargs), attn)
        output = self.o_proj(output.reshape(batch, sequence, self.num_heads * self.head_dim))
        if indexer_loss is not None:
            output = MoEAuxLossAutoScaler.apply(output, indexer_loss)
        return output


# The expert parallelizer prepares context parallelism block by block: it wires the attention of the layer types
# it knows and takes a block that names no type for full attention. This model moves the inputs of its mixers
# between the ranks itself (cp.py), so its blocks name a type that needs no wiring.
CP_LAYER_TYPE = "nemotron4"


class Nemotron4Block(nn.Module):
    """Single-branch block: a GDP mixer (``linear_attention``), attention (``full_attention``) or an MLP (``mlp``).

    The branch module is registered as ``mixer``, ``self_attn`` or ``mlp``, the names of the checkpoint.
    """

    def __init__(
        self, config: Nemotron4TextConfig, layer_type: LayerType, backend: BackendConfig, dtype: torch.dtype
    ) -> None:
        super().__init__()
        self.is_mixer = layer_type == "linear_attention"
        self.layer_type = CP_LAYER_TYPE
        self.regions = block_stream_regions(config, backend)
        self.input_layernorm = initialize_rms_norm_module(
            backend.rms_norm, config.hidden_size, eps=config.rms_norm_eps, dtype=dtype
        )
        # The same setup reads `moe` or `mlp` of every block.
        self.mlp = None
        if self.is_mixer:
            self.mixer = Nemotron4GDPMixer(config, backend, dtype)
        elif layer_type == "full_attention":
            self.self_attn = Nemotron4Attention(config, backend, dtype)
        else:
            self.mlp = Nemotron4MLP(
                config.hidden_size,
                config.intermediate_size,
                config.activation_clamp_value,
                backend.linear,
                dtype,
                backend.compile_norm,
            )
        self.residual_connection = Nemotron4WideResidualConnection(
            config.wide_residual_num_streams, config.wide_residual_retention_max_forget
        )

    def indexers(self) -> list[Nemotron4IndexerBase]:
        """Return the indexer if this block uses sparse attention."""
        if self.is_mixer or self.mlp is not None or self.self_attn.indexer is None:
            return []
        return [self.self_attn.indexer]

    def forward(
        self,
        streams: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        rows: Nemotron4PackedRows | None = None,
    ) -> torch.Tensor:
        """Read the branch input, run the branch and write its output back.

        Args:
            streams: Tensor of shape [batch, sequence, num_streams * hidden], stream-major along the last axis.
            attention_mask: Optional boolean tensor of shape [batch, sequence], true for valid tokens.
            padding_mask: Optional boolean tensor of shape [batch, sequence]; unused, accepted so that every
                block takes the same arguments.
            rows: Optional layout of packed rows; without it every row is one document.

        Returns:
            A new tensor with the shape and dtype of ``streams``.
        """
        del padding_mask
        norm = self.input_layernorm
        if self.regions is not None:
            read, write, retention = self.residual_connection(logits=True)
            branch_input = self.regions.read_norm(streams, read, norm.weight)
        else:
            read, write, retention = self.residual_connection()
            branch_input = norm(read_streams(streams, read).to(norm.weight.dtype))
        if self.mlp is not None:
            update = self.mlp(branch_input)
        else:
            sequence_mixer = self.mixer if self.is_mixer else self.self_attn
            update = sequence_mixer(branch_input, attention_mask, rows)
        if self.regions is not None:
            return self.regions.write(streams, update, write, retention)
        return write_streams(streams, update, write, retention)


class Nemotron4ShortcutMoEBlock(nn.Module):
    """Sequence mixer followed by a MoE whose routed experts read the residual from before the mixer.

    The router and the routed experts take their input from the block's incoming residual (the shortcut), so
    they do not depend on this block's mixer. The shared expert reads the residual after the mixer wrote to it.
    The mixer is attention (``shortcut_moe_attn``, registered as ``self_attn``) or GDP (``shortcut_moe_gdp``,
    registered as ``mixer``).
    """

    def __init__(
        self,
        config: Nemotron4TextConfig,
        layer_type: LayerType,
        moe_config: MoEConfig,
        backend: BackendConfig,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        num_streams = config.wide_residual_num_streams
        max_forget = config.wide_residual_retention_max_forget
        self.is_attention = layer_type == "shortcut_moe_attn"
        self.layer_type = CP_LAYER_TYPE
        self.regions = block_stream_regions(config, backend)
        self.shortcut_read = Nemotron4WideResidualRead(num_streams)
        self.shortcut_input_layernorm = initialize_rms_norm_module(
            backend.rms_norm, config.hidden_size, eps=config.rms_norm_eps, dtype=dtype
        )
        self.input_layernorm = initialize_rms_norm_module(
            backend.rms_norm, config.hidden_size, eps=config.rms_norm_eps, dtype=dtype
        )
        if self.is_attention:
            self.self_attn = Nemotron4Attention(config, backend, dtype)
        else:
            self.mixer = Nemotron4GDPMixer(config, backend, dtype)
        self.mixer_residual_connection = Nemotron4WideResidualConnection(num_streams, max_forget)
        self.pre_moe_layernorm = initialize_rms_norm_module(
            backend.rms_norm, config.hidden_size, eps=config.rms_norm_eps, dtype=dtype
        )
        self.moe = Nemotron4MoE(config, moe_config, backend)
        self.moe_residual_connection = Nemotron4WideResidualConnection(num_streams, max_forget)

    def indexers(self) -> list[Nemotron4IndexerBase]:
        """Return the indexer if this block uses sparse attention."""
        return [self.self_attn.indexer] if self.is_attention and self.self_attn.indexer is not None else []

    def forward(
        self,
        streams: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        rows: Nemotron4PackedRows | None = None,
    ) -> torch.Tensor:
        """Run the mixer and the MoE and write both outputs to the wide residual.

        Args:
            streams: Tensor of shape [batch, sequence, num_streams * hidden], stream-major along the last axis.
            attention_mask: Optional boolean tensor of shape [batch, sequence], true for valid tokens.
            padding_mask: Optional boolean tensor of shape [batch, sequence], true for padding; padded tokens
                are not routed to experts.
            rows: Optional layout of packed rows; without it every row is one document.

        Returns:
            A new tensor with the shape and dtype of ``streams``.
        """
        mixer = self.self_attn if self.is_attention else self.mixer
        if self.regions is not None:
            return self._forward_regions(streams, mixer, attention_mask, padding_mask, rows)
        dtype = self.input_layernorm.weight.dtype
        routed_input = self.shortcut_input_layernorm(read_streams(streams, self.shortcut_read()).to(dtype))
        # The routed experts read only the shortcut input, so their dispatch is issued before the mixer.
        routed = self.moe(routed_input, padding_mask)
        read, write, retention = self.mixer_residual_connection()
        mixer_input = self.input_layernorm(read_streams(streams, read).to(dtype))
        streams = write_streams(streams, mixer(mixer_input, attention_mask, rows), write, retention)
        read, write, retention = self.moe_residual_connection()
        shared_input = self.pre_moe_layernorm(read_streams(streams, read).to(dtype))
        return write_streams(streams, routed + self.moe.shared_experts(shared_input), write, retention)

    def _forward_regions(
        self,
        streams: torch.Tensor,
        mixer: nn.Module,
        attention_mask: torch.Tensor | None,
        padding_mask: torch.Tensor | None,
        rows: Nemotron4PackedRows | None,
    ) -> torch.Tensor:
        """``forward`` with the stream arithmetic in three compiled regions (``BackendConfig.compile_hc``).

        The two reads of the incoming streams and their norms are one region; the mixer's write, the read of
        the written streams and its norm are one; the last write is one.
        """
        mixer_read, mixer_write, mixer_retention = self.mixer_residual_connection(logits=True)
        routed_input, mixer_input = self.regions.read_pair_norm(
            streams,
            self.shortcut_read(logits=True),
            mixer_read,
            self.shortcut_input_layernorm.weight,
            self.input_layernorm.weight,
        )
        routed = self.moe(routed_input, padding_mask)
        read, write, retention = self.moe_residual_connection(logits=True)
        streams, shared_input = self.regions.write_read_norm(
            streams,
            mixer(mixer_input, attention_mask, rows),
            mixer_write,
            mixer_retention,
            read,
            self.pre_moe_layernorm.weight,
        )
        return self.regions.write(streams, routed + self.moe.shared_experts(shared_input), write, retention)
