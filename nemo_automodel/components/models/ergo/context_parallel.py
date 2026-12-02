# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ergo document-preserving batch preparation over the shared CP sharder."""

from __future__ import annotations

import contextlib
from collections.abc import Callable

import torch
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.distributed.context_parallel.sharder import ShardLayout, shard_batch_contiguous
from nemo_automodel.components.distributed.context_parallel.utils import make_cp_batch_for_te
from nemo_automodel.shared.import_utils import safe_import


def shard_batch(
    cp_mesh: DeviceMesh,
    tp_mesh: DeviceMesh | None,
    batch: dict[str, torch.Tensor | str],
    *,
    loss_mask: torch.Tensor | None = None,
    padding_token_id: int = 0,
) -> tuple[Callable[[], contextlib.AbstractContextManager], dict[str, torch.Tensor | str], ShardLayout]:
    """Keep IDs global for embedding, and shard auxiliaries in contiguous order.

    Args:
        cp_mesh: Stage-local context mesh. Peers receive the same full batch.
        tp_mesh: Unused TP mesh passed to the shared sharder.
        batch: Global IDs, labels, positions, masks [batch, sequence]. The
            attention mask contains document IDs (zero means padding); positions
            must be supplied for packed documents. Entries are replaced in place,
            but input tensor storage is never modified. Native THD is unsupported.
        loss_mask: Optional global supervision weights [batch, sequence].
        padding_token_id: Sentinel passed to shared padding machinery.

    Returns:
        Null context factory, prepared batch, and contiguous shard layout.
        IDs remain [batch, sequence]; every auxiliary token stream becomes
        [batch, padded_sequence / CP]. Padding has document ID zero, an ignored
        label and a true padding mask. Labels must already be shifted by recipes.
    """
    if batch.get("qkv_format", "bshd") != "bshd" or "cu_seqlens" in batch:
        raise ValueError("Ergo SDPA CP supports BSHD document-ID packing; native THD requires TE")
    ids = batch["input_ids"]
    if not isinstance(ids, torch.Tensor) or ids.ndim != 2:
        raise ValueError("Ergo CP requires input_ids [batch, sequence]")
    docs = batch.pop("attention_mask", torch.ones_like(ids))
    if not isinstance(docs, torch.Tensor) or docs.shape != ids.shape or docs.is_floating_point():
        raise ValueError("Ergo CP attention_mask must contain integer document IDs matching input_ids")
    if bool((docs < 0).any()):
        raise ValueError("Ergo CP document IDs must be nonnegative")
    if bool((docs > 1).any()) and "position_ids" not in batch:
        raise ValueError("Ergo packed CP requires document-relative position_ids")
    padding = batch.get("padding_mask", docs == 0)
    if not isinstance(padding, torch.Tensor) or padding.shape != ids.shape or padding.dtype != torch.bool:
        raise ValueError("Ergo CP padding_mask must be boolean and match input_ids")
    padding = padding | (docs == 0)
    batch["padding_mask"] = padding
    # The shared helper consumes attention_mask. Carry documents as explicit
    # token metadata so its binary-mask normalization cannot erase boundaries.
    batch["ergo_document_ids"] = docs.masked_fill(padding, 0)
    context, prepared, layout = shard_batch_contiguous(
        cp_mesh,
        tp_mesh,
        batch,
        loss_mask=loss_mask if loss_mask is not None else batch.pop("loss_mask", None),
        padding_token_id=padding_token_id,
        extra_seq_keys={"ergo_document_ids": 1},
        shard_primary=False,
    )
    prepared["attention_mask"] = prepared.pop("ergo_document_ids")
    return context, prepared, layout


def shard_te_batch(
    cp_mesh: DeviceMesh | None,
    tp_mesh: DeviceMesh | None,
    batch: dict[str, torch.Tensor | str],
    *,
    num_chunks: int,
    loss_mask: torch.Tensor | None = None,
    padding_token_id: int = 0,
) -> tuple[
    Callable[[], contextlib.AbstractContextManager], dict[str, torch.Tensor | str | int | bool], ShardLayout | None
]:
    """Keep packed stage-zero IDs global while TE owns the token partition.

    Args:
        cp_mesh: This pipeline stage's context mesh; None means CP1.
        tp_mesh: Unused TP mesh from the shared sharder contract.
        batch: IDs, labels and positions [batch, sequence], real/padded document
            lengths [batch, documents], and optional loss weights of the ID shape.
            Tensor storage is retained unchanged; the returned mapping is new.
        num_chunks: Number of PP microbatches, evenly dividing the batch dimension.
        loss_mask: Optional supervision weights [batch, sequence].
        padding_token_id: Filler passed to the shared TE preparation.

    Returns:
        Null context, prepared mapping and single-chunk layout (None for multiple
        independent PP token spaces). IDs are [chunks, global_tokens_per_chunk];
        labels, positions, padding, loss weights and ergo_te_local_indices are
        [chunks, local_tokens_per_chunk]. Shared TE cumulative offsets describe
        the global documents; each stage consumes only its local residual stream.
    """
    del tp_mesh
    ids = batch["input_ids"]
    if num_chunks < 1 or not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.shape[0] % num_chunks:
        raise ValueError("Ergo TE packing requires [batch, sequence] IDs and evenly dividing PP chunks")
    lengths = batch["seq_lens"]
    if not isinstance(lengths, torch.Tensor):
        raise ValueError("Ergo TE packing requires per-document seq_lens")
    source_weights = loss_mask if loss_mask is not None else batch.get("loss_mask")
    prepared, indices = make_cp_batch_for_te(
        cp_mesh,
        dict(batch),
        num_chunks=num_chunks,
        padding_token_id=padding_token_id,
        return_local_indices=True,
    )
    global_ids = ids.reshape(num_chunks, -1)
    if num_chunks > 1:
        cp_size = cp_mesh.size() if cp_mesh is not None else 1
        if cp_size > 1:
            available, tex = safe_import("transformer_engine_torch")
            if not available:
                raise ImportError("Ergo packed TE CP requires transformer_engine_torch")
            indices = torch.stack(
                [
                    tex.thd_get_partitioned_indices(
                        cu[cu != -1000], global_ids.shape[1], cp_size, cp_mesh.get_local_rank()
                    )
                    for cu in prepared["cu_seqlens"]
                ]
            )
        else:
            indices = torch.arange(global_ids.shape[1], device=ids.device).expand(num_chunks, -1)
    indices = indices.reshape(num_chunks, -1).long()
    prepared["input_ids"] = global_ids
    prepared["ergo_te_local_indices"] = indices
    for key in ("labels", "position_ids", "padding_mask"):
        prepared[key] = prepared[key].reshape(num_chunks, -1)
    prepared["labels"] = prepared["labels"].masked_fill(prepared["padding_mask"], -100)
    if source_weights is not None:
        if not isinstance(source_weights, torch.Tensor) or source_weights.shape != ids.shape:
            raise ValueError("Ergo TE loss weights must match the global input IDs")
        prepared["loss_mask"] = source_weights.reshape(num_chunks, -1).gather(1, indices)
        prepared["loss_mask"] = prepared["loss_mask"].masked_fill(prepared["padding_mask"], 0)
    layout = None
    if num_chunks == 1:
        layout = ShardLayout(
            local_token_global_indices=indices.flatten(), padded_seq_len=ids.numel(), input_row_shape=tuple(ids.shape)
        )
    return contextlib.nullcontext, prepared, layout
