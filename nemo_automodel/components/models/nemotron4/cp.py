# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Context parallelism for Nemotron 4: contiguous token shards, sequence mixers run over heads.

Rank ``r`` of the context-parallel group holds the tokens ``[r * local, (r + 1) * local)`` of every row. Everything
that works token by token (projections, norms, the wide residual, the experts, the head) runs on the local tokens.
The three operations that couple tokens get their inputs from the other ranks:

- the GDP recurrence runs on the whole row for ``heads / cp_size`` heads per rank: an all-to-all turns
  [local tokens, all heads] into [all tokens, local heads] before the kernel and back after it, so the kernel
  and the document resets are those of one device;
- softmax attention and its indexer keep the local queries and gather the keys and values of the whole rows
  from every rank, so their work per rank is [local tokens, row];
- the causal convolution reads the last ``kernel - 1`` tokens of the rank before it.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.distributed.context_parallel.sharder import ShardLayout, shard_batch_contiguous


@dataclass(frozen=True)
class Nemotron4CPContext:
    """Place of this process in the context-parallel group, made by the batch sharder for every forward.

    Attributes:
        group: Process group whose rank-ordered token shards form the rows.
        rank: Rank of this process in ``group``.
        size: Number of ranks in ``group``.
    """

    group: dist.ProcessGroup
    rank: int
    size: int


BatchValue = torch.Tensor | str | Nemotron4CPContext | None


class _AllToAll(torch.autograd.Function):
    """Send block ``j`` of the leading axis to rank ``j`` and receive block ``i`` from rank ``i``.

    The exchange is a permutation over the group, so the gradient takes the same route back.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx, blocks: torch.Tensor, group: dist.ProcessGroup
    ) -> torch.Tensor:  # noqa: D102
        ctx.group = group
        received = torch.empty_like(blocks)
        dist.all_to_all_single(received, blocks, group=group)
        return received

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:  # noqa: D102
        grad = grad.contiguous()
        returned = torch.empty_like(grad)
        dist.all_to_all_single(returned, grad, group=ctx.group)
        return returned, None


def sequence_to_heads(tensor: torch.Tensor, cp: Nemotron4CPContext) -> torch.Tensor:
    """Exchange the local tokens of all heads for all tokens of this rank's heads.

    Args:
        tensor: Tensor of shape [batch, local_sequence, heads, width]; ``heads`` is a multiple of ``cp.size``.
        cp: Place of this process in the context-parallel group.

    Returns:
        Tensor of shape [batch, local_sequence * cp.size, heads / cp.size, width] with the tokens in row order
        and the heads ``[cp.rank * heads / cp.size, (cp.rank + 1) * heads / cp.size)``.

    Raises:
        ValueError: If ``cp.size`` does not divide ``heads``.
    """
    batch, local, heads, width = tensor.shape
    if heads % cp.size:
        raise ValueError(
            f"Nemotron 4 context parallelism gives every rank the same number of heads: cp_size {cp.size} does not divide {heads} heads"
        )
    blocks = tensor.reshape(batch, local, cp.size, heads // cp.size, width).permute(2, 0, 1, 3, 4).contiguous()
    received = _AllToAll.apply(blocks, cp.group)
    return received.permute(1, 0, 2, 3, 4).reshape(batch, cp.size * local, heads // cp.size, width)


def heads_to_sequence(tensor: torch.Tensor, cp: Nemotron4CPContext) -> torch.Tensor:
    """Undo :func:`sequence_to_heads` for a kernel output.

    Args:
        tensor: Tensor of shape [batch, sequence, local_heads, width] with all tokens of this rank's heads.
        cp: Place of this process in the context-parallel group.

    Returns:
        Tensor of shape [batch, sequence / cp.size, local_heads * cp.size, width] with this rank's tokens.
    """
    batch, sequence, heads, width = tensor.shape
    blocks = tensor.reshape(batch, cp.size, sequence // cp.size, heads, width).transpose(0, 1).contiguous()
    received = _AllToAll.apply(blocks, cp.group)
    return received.permute(1, 2, 0, 3, 4).reshape(batch, sequence // cp.size, cp.size * heads, width)


def gather_sequence(tensor: torch.Tensor, cp: Nemotron4CPContext) -> torch.Tensor:
    """Collect the local tokens of every rank.

    Args:
        tensor: Tensor of shape [batch, local_sequence, ...].
        cp: Place of this process in the context-parallel group.

    Returns:
        Tensor of shape [batch, local_sequence * cp.size, ...] with the tokens in row order. Gradients of every
        rank's use return to the rank that holds the tokens.
    """
    received = _AllToAll.apply(tensor.unsqueeze(0).expand(cp.size, *tensor.shape).contiguous(), cp.group)
    return received.transpose(0, 1).flatten(1, 2)


def left_halo(tensor: torch.Tensor, cp: Nemotron4CPContext, history: int) -> torch.Tensor:
    """Fetch the last tokens of the rank before this one.

    Args:
        tensor: Tensor of shape [batch, local_sequence, channels] with ``local_sequence >= history``.
        cp: Place of this process in the context-parallel group.
        history: Number of tokens to fetch.

    Returns:
        Tensor of shape [batch, history, channels]: the tokens just before this rank's first token, zeros on
        rank 0.
    """
    tails = gather_sequence(tensor[:, -history:], cp).unflatten(1, (cp.size, history))
    if cp.rank:
        return tails[:, cp.rank - 1]
    # Rank 0 keeps an empty slice of the tails in its graph, so that every rank takes part in the exchange of the
    # backward pass.
    return torch.zeros_like(tails[:, 0]) + tails[..., :0].sum()


def shard_batch_for_nemotron4_cp(
    cp_mesh: DeviceMesh | None,
    tp_mesh: DeviceMesh | None,
    batch: dict[str, BatchValue],
    *,
    loss_mask: torch.Tensor | None = None,
    padding_token_id: int = 0,
    pad_multiple: int,
) -> tuple[Callable[[], contextlib.AbstractContextManager[None]], dict[str, BatchValue], ShardLayout]:
    """Keep this rank's contiguous slice of the token tensors and the document lengths of the whole rows.

    Args:
        cp_mesh: One-dimensional context-parallel mesh, or None without context parallelism; the batch is then
            returned as it is.
        tp_mesh: Tensor-parallel mesh; passed through to the shared sharder.
        batch: Full-sequence batch with ``input_ids`` and ``labels`` of shape [batch, sequence]. Rows from the
            packed-sequence loader carry ``seq_lens`` and ``seq_lens_padded`` of shape [batch, max_documents];
            other rows may carry a right-padded ``attention_mask`` or ``padding_mask`` of shape [batch, sequence].
        loss_mask: Optional tensor of shape [batch, sequence], sharded with the batch.
        padding_token_id: Token appended where the sequence is extended to a multiple of the shard length.
        pad_multiple: Every rank's shard length is a multiple of this value.

    Returns:
        A null context factory, the batch with local ``input_ids``, ``labels`` and ``position_ids`` of shape
        [batch, padded_sequence / cp_size], the unchanged ``seq_lens`` and ``seq_lens_padded`` of the whole rows
        and a ``cp_context``, and the layout of the shard.

    Raises:
        ValueError: If a mask comes with ``seq_lens``, a mask is not right-padded or holds document ids, or the
            spans of ``seq_lens`` overrun the row.
    """
    if cp_mesh is None or cp_mesh.size() == 1:
        # One rank holds the whole rows: the model reads the batch as the loader made it.
        sequence = batch["input_ids"].shape[1]
        return contextlib.nullcontext, batch, ShardLayout(original_seq_len=sequence, padded_seq_len=sequence)
    seq_lens = batch.pop("seq_lens", None)
    seq_lens_padded = batch.pop("seq_lens_padded", None)
    batch.pop("qkv_format", None)
    attention_mask, padding_mask = batch.pop("attention_mask", None), batch.pop("padding_mask", None)
    if seq_lens is None:
        # One document per row: its length stands for the mask.
        input_ids = batch["input_ids"]
        valid = torch.ones_like(input_ids, dtype=torch.bool)
        if attention_mask is not None:
            if attention_mask.dtype != torch.bool and bool((attention_mask > 1).any()):
                raise ValueError(
                    "Nemotron 4 takes a 0/1 attention_mask; document ids of packed rows are not supported, "
                    "pass seq_lens"
                )
            valid = attention_mask != 0
        elif padding_mask is not None:
            valid = ~padding_mask.bool()
        seq_lens = valid.sum(dim=-1, keepdim=True)
        if not torch.equal(valid, torch.arange(valid.shape[1], device=valid.device) < seq_lens):
            raise ValueError("Nemotron 4 context parallelism takes right-padded rows or packed rows with seq_lens")
    elif attention_mask is not None or padding_mask is not None:
        raise ValueError("Nemotron 4 derives the masks of packed rows from seq_lens; pass no mask with it")
    else:
        # The model checks the spans against the row it receives, which is longer after the padding below.
        spans = (seq_lens if seq_lens_padded is None else seq_lens_padded).clamp_min(0)
        if bool((spans.sum(dim=-1) > batch["input_ids"].shape[1]).any()):
            raise ValueError("Nemotron 4 packed rows need spans that fit the row")
    # The numbering of the image tokens is made on the whole rows; every rank keeps the slice of its tokens.
    numbered = "image_feature_index" in batch
    context_factory, batch, layout = shard_batch_contiguous(
        cp_mesh,
        tp_mesh,
        batch,
        loss_mask=loss_mask,
        padding_token_id=padding_token_id,
        pad_multiple=pad_multiple,
        extra_seq_keys={"image_feature_index": 1} if numbered else None,
        extra_pad_values={"image_feature_index": -1} if numbered else None,
    )
    batch["seq_lens"], batch["seq_lens_padded"] = seq_lens, seq_lens_padded
    group = cp_mesh.get_group()
    batch["cp_context"] = Nemotron4CPContext(group=group, rank=dist.get_rank(group), size=cp_mesh.size())
    return context_factory, batch, layout
