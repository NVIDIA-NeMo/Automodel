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

"""Build River1 document metadata before contiguous context partitioning."""

from collections.abc import Callable
from typing import TypeAlias, cast

import torch
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.distributed.context_parallel.sharder import (
    ContextParallelSharder,
    ShardLayout,
    contiguous_local_indices,
    convert_attention_mask_to_padding_mask,
    shard_batch_contiguous,
    shard_batch_identity,
)
from nemo_automodel.components.models.river1.packing import prepare_inputs, thd_document_layout

CPBatch: TypeAlias = dict[str, torch.Tensor | int | str | None]


def prepare_cp_inputs(batch: CPBatch, *, num_chunks: int = 1) -> dict[str, ContextParallelSharder]:
    """Supply the recipe with the contiguous sharder for global River1 text batches."""
    if num_chunks < 1:
        raise ValueError("River1 CP requires at least one chunk")
    return {
        "cp_sharder": ContextParallelSharder(shard_batch=_shard, local_token_global_indices=contiguous_local_indices)
    }


def _shard(
    cp_mesh: DeviceMesh | None,
    tp_mesh: DeviceMesh | None,
    batch: CPBatch,
    *,
    loss_mask: torch.Tensor | None = None,
    padding_token_id: int = 0,
) -> tuple[Callable, CPBatch, ShardLayout]:
    ids = torch.atleast_2d(cast(torch.Tensor, batch["input_ids"]))
    if ids.ndim != 2 or min(ids.shape) == 0:
        raise ValueError("River1 requires nonempty input_ids [tokens] or [batch, sequence]")
    batch["input_ids"] = ids
    # A dense block mask must reach prepare_inputs before the shared converter removes it.
    mask = cast(torch.Tensor | None, batch.get("attention_mask"))
    convert_attention_mask_to_padding_mask(batch)
    padding = cast(torch.Tensor | None, batch.pop("padding_mask", None))
    lengths = cast(torch.Tensor | None, batch.pop("seq_lens", None))
    padded = cast(torch.Tensor | None, batch.pop("seq_lens_padded", None))
    cu = cast(torch.Tensor | None, batch.pop("cu_seqlens", None))
    cu_padded = cast(torch.Tensor | None, batch.pop("cu_seqlens_padded", None))
    packed_ids = cast(torch.Tensor | None, batch.pop("_packed_seq_ids", None))
    seq_idx = cast(torch.Tensor | None, batch.pop("seq_idx", None))
    if seq_idx is None:
        seq_idx = packed_ids
    if padding is None and (lengths is not None or cu is not None):
        thd_groups, padding = thd_document_layout(ids, lengths, padded, cu, cu_padded)
        if seq_idx is None and (mask is None or mask.ndim != 4):
            seq_idx = thd_groups
    if padding is None and packed_ids is not None:
        padding = packed_ids == 0
    padding = torch.zeros_like(ids, dtype=torch.bool) if padding is None else padding.reshape_as(ids).bool()
    positions, docs = prepare_inputs(
        ids,
        cast(torch.Tensor | None, batch.get("position_ids")),
        seq_idx,
        mask,
        cu,
        lengths,
        padded,
        cu_padded,
        padding,
    )
    batch.update(position_ids=positions, river_doc_ids=docs, padding_mask=padding)
    for key in ("qkv_format", "pad_between_seqs", "packed_token_indices", "document_ids", "max_seqlen"):
        batch.pop(key, None)
    labels = cast(torch.Tensor | None, batch.get("labels"))
    resident_loss_mask = cast(torch.Tensor | None, batch.pop("loss_mask", None))
    if loss_mask is None:
        loss_mask = resident_loss_mask
    if labels is None:
        labels, loss_mask = loss_mask, None
    if labels is not None:
        batch["labels"] = labels.reshape_as(ids).masked_fill(padding, -100)
    if loss_mask is not None:
        loss_mask = loss_mask.reshape_as(ids).masked_fill(padding, 0)
        batch["loss_mask"] = loss_mask
    if cp_mesh is None or cp_mesh.size() == 1:
        return shard_batch_identity(cp_mesh, tp_mesh, batch)
    return shard_batch_contiguous(
        cp_mesh,
        tp_mesh,
        batch,
        loss_mask=loss_mask,
        padding_token_id=padding_token_id,
        extra_seq_keys={"river_doc_ids": 1},
        extra_pad_values={"river_doc_ids": ids.size(1)},
    )
