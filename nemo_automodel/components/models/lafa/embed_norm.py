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
#
# Provenance: adapted from large-flow-lms (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0:
#   src/lafa/flow_model.py (_capture_embed_norms lines 419-433 and _post_step_project lines 435-455, with the row
#     norms of _embedding_row_norms lines 404-417)
#   src/lafa/callbacks.py (EmbedNormProjectCallback, lines 139-150: capture before the first step, projection after
#     each optimizer step)
# Changes: the original gathers the rows of a DeepSpeed ZeRO-3 shard through ``ds_tensor``; this reads the local rows
# of an FSDP2 ``DTensor`` and assembles the norm vector with one all-reduce over the mesh dimensions that shard the
# rows. The original silently skips a projection while the buffer is zero; here the caller captures first. The original
# leaves a frozen embedding alone by its flow setting; here any frozen embedding is left alone.

"""Embedding-norm projection: keep every embedding row at the norm it had before training.

After each optimizer step the original rescales every row of the token embedding back to its captured norm, so the
embedding table only rotates and the noise scale of the flow stays calibrated. The captured norms live in the model's
``_embed_init_norm`` buffer, a Tensor of shape [vocab, 1] that FSDP2 replicates and the checkpoint saves.

Both functions read the embedding as FSDP2 stores it: a ``DTensor`` of shape [vocab, hidden] whose placements are
``Replicate`` or ``Shard(0)`` on each mesh dimension (the rows are the sharded axis), or a plain Tensor.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from nemo_automodel.components.models.lafa.model import LafaForCausalLM

# The original's floor under a row's current norm, so a zero row is not divided by zero.
_NORM_FLOOR = 1e-8


@dataclass(frozen=True)
class _LocalRows:
    """The rows of the embedding this rank holds.

    Attributes:
        local: Tensor of shape [local_vocab, hidden] aliasing the rank's storage of the embedding.
        offset: Index of ``local``'s first row in the global [vocab, hidden] table.
        row_groups: Process groups of the mesh dimensions that shard the rows; the ranks of one group hold different
            rows. Empty for a plain Tensor and for a fully replicated DTensor.
    """

    local: torch.Tensor
    offset: int
    row_groups: tuple[dist.ProcessGroup, ...]


def _local_rows(weight: torch.Tensor) -> _LocalRows:
    """Return the rows of ``weight`` this rank holds.

    Args:
        weight: Tensor or DTensor of shape [vocab, hidden]. A DTensor's placements must each be ``Replicate`` or
            ``Shard(0)``.

    Returns:
        The local rows, their offset and the row-sharding process groups.

    Raises:
        ValueError: If ``weight`` is not 2-D or has another placement, such as a hidden-axis shard.
        RuntimeError: If the local tensor's shape disagrees with the DTensor's metadata.
    """
    if weight.ndim != 2:
        raise ValueError(f"The embedding must be [vocab, hidden], got shape {tuple(weight.shape)}.")
    if not isinstance(weight, DTensor):
        return _LocalRows(local=weight, offset=0, row_groups=())
    placements = tuple(weight.placements)
    row_groups = []
    for mesh_dim, placement in enumerate(placements):
        if type(placement) is Shard and placement.dim == 0:
            row_groups.append(weight.device_mesh.get_group(mesh_dim))
        elif type(placement) is not Replicate:
            raise ValueError(
                f"Embedding-norm projection needs the embedding sharded on its rows (Shard(0)) or replicated, got "
                f"placements {placements}."
            )
    local_shape, global_offset = compute_local_shape_and_global_offset(
        tuple(weight.shape), weight.device_mesh, placements
    )
    local = weight.to_local()
    if tuple(local.shape) != tuple(local_shape):
        raise RuntimeError(
            f"Embedding local shape mismatch: DTensor says {tuple(local_shape)}, tensor is {tuple(local.shape)}."
        )
    return _LocalRows(local=local, offset=int(global_offset[0]), row_groups=tuple(row_groups))


def _norms_buffer(model: LafaForCausalLM) -> torch.Tensor:
    """Return the model's ``_embed_init_norm`` buffer, a Tensor of shape [vocab, 1], checked to be a plain Tensor."""
    buffer = model.embed_init_norm
    if isinstance(buffer, DTensor):
        raise ValueError("The embedding-norm buffer must be a replicated plain Tensor, not a DTensor.")
    return buffer


@torch.no_grad()
def capture_embedding_row_norms(model: LafaForCausalLM) -> bool:
    """Store the embedding's current row norms in ``_embed_init_norm``, unless the buffer already holds norms.

    The buffer counts as holding norms when any entry is nonzero, as in the original. A resumed run and a released
    checkpoint therefore keep theirs. Norms are computed in float32 and stored in the buffer's dtype.

    Every rank must call this: it all-reduces over the row-sharding groups of the embedding, which assembles the
    [vocab] norm vector from each rank's rows. Replicate dimensions are not reduced, so replicas are not double
    counted.

    Args:
        model: The model; its token embedding has shape [vocab, hidden] and its buffer shape [vocab, 1].

    Returns:
        True if the norms were captured, False if the buffer already held norms.

    Raises:
        ValueError: If the embedding has an unsupported placement or the buffer's rows differ from the embedding's.
    """
    buffer = _norms_buffer(model)
    rows = _local_rows(model.get_input_embeddings().weight)
    vocab = _vocab_size(model)
    if buffer.shape != (vocab, 1):
        raise ValueError(f"The norm buffer has shape {tuple(buffer.shape)}, the embedding has {vocab} rows.")
    if bool(buffer.ne(0).any()):
        return False
    norms = torch.zeros(vocab, dtype=torch.float32, device=buffer.device)
    local_norms = rows.local.detach().float().norm(dim=-1)
    norms[rows.offset : rows.offset + local_norms.numel()] = local_norms.to(buffer.device)
    for group in rows.row_groups:
        dist.all_reduce(norms, op=dist.ReduceOp.SUM, group=group)
    buffer.copy_(norms.unsqueeze(-1))
    return True


@torch.no_grad()
def project_embedding_rows(model: LafaForCausalLM) -> None:
    """Rescale each local embedding row to the norm stored in ``_embed_init_norm``; no communication.

    Mutates the embedding in place; a frozen embedding (``requires_grad`` False) is left as it is. The caller must have
    captured the norms first; a zero target row is rescaled to zero. Call it after the optimizer step and before
    anything that reads the weights, such as the EMA update.

    Args:
        model: The model; its token embedding has shape [vocab, hidden] and its buffer shape [vocab, 1].

    Raises:
        ValueError: If the embedding has an unsupported placement or the buffer's rows differ from the embedding's.
    """
    buffer = _norms_buffer(model)
    weight = model.get_input_embeddings().weight
    rows = _local_rows(weight)
    vocab = _vocab_size(model)
    if buffer.shape != (vocab, 1):
        raise ValueError(f"The norm buffer has shape {tuple(buffer.shape)}, the embedding has {vocab} rows.")
    if not weight.requires_grad:
        return
    target = buffer[rows.offset : rows.offset + rows.local.size(0), 0].float().to(rows.local.device)
    current = rows.local.float().norm(dim=-1).clamp_min(_NORM_FLOOR)
    rows.local.mul_((target / current).unsqueeze(-1).to(rows.local.dtype))


def _vocab_size(model: LafaForCausalLM) -> int:
    """Return the global number of embedding rows."""
    return int(model.get_input_embeddings().weight.shape[0])
