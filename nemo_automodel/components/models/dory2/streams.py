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

"""Token-stream layout, generation cache and context-parallel batch handling of Dory2.

Every Dory2 layer works on a flat token stream ``[tokens, hidden]`` with sequence boundaries ``cu_seqlens``. This
module builds that stream from packed THD batches, padded batches and document-id batches, keeps the per-loop
generation cache, and shards packed batches for context parallelism.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

import torch

from nemo_automodel.components.models.dory.model import DoryCache
from nemo_automodel.components.models.dory2.config import Dory2Config
from nemo_automodel.shared.import_utils import safe_import_from

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext
    from torch.distributed.device_mesh import DeviceMesh
    from transformer_engine.common.recipe import Recipe

    from nemo_automodel.components.distributed.context_parallel.sharder import ShardLayout

__all__ = ["Dory2Cache"]


# ---------------------------------------------------------------------------------------------------
# Per-forward layout of the token stream
# ---------------------------------------------------------------------------------------------------


@dataclass
class _ContextParallel:
    """fla context-parallel contexts of this rank's contiguous slice of the packed rows.

    Attributes:
        conv: Context of the token stream, for the GDP convolution.
        recurrence: Context of the GDP's virtual stream of ``linear_num_householder`` steps per token.
    """

    conv: FLACPContext
    recurrence: FLACPContext


@dataclass
class _Generation:
    """State of a forward that reads or writes a :class:`Dory2Cache`.

    Attributes:
        cache: The cache.
        rows: Number of sequences (batch rows).
        incremental: Whether the cache already holds tokens of every row; each row then brings ``new_tokens``
            valid tokens that continue its cached sequence.
        new_tokens: Tokens per row in this forward.
        valid: Boolean tensor of shape [rows, new_tokens] marking the valid (non-padding) new tokens.
        key_mask: Boolean tensor of shape [rows, cached + new_tokens] marking the valid keys, for incremental
            forwards.
    """

    cache: Dory2Cache
    rows: int
    incremental: bool
    new_tokens: int
    valid: torch.Tensor
    key_mask: torch.Tensor | None = None


@dataclass(frozen=True)
class _GDPPartition:
    """A contiguous group of complete documents.

    Attributes:
        tokens: Number of physical token positions in this partition.
        cu_seqlens: Fresh int32 boundaries of shape [documents + 1] on the stream device, from zero to
            ``tokens``. The partition owns the rebased offsets.
        cu_seqlens_cpu: Int64 CPU tensor of shape [documents + 1] with the same rebased offsets.
    """

    tokens: int
    cu_seqlens: torch.Tensor
    cu_seqlens_cpu: torch.Tensor


def _gdp_partitions(
    cu_seqlens: torch.Tensor, limit: int, *, host_offsets: Sequence[int] | None = None
) -> tuple[_GDPPartition, ...]:
    """Group adjacent documents under a soft per-call token limit.

    Args:
        cu_seqlens: Int32 physical token boundaries of shape [documents + 1] on the flattened stream's
            device, from zero to the total number of tokens.
        limit: Desired maximum number of physical stream positions per call. Oversized documents remain intact.
        host_offsets: Optional host copy of the same boundaries, in stream order.

    Returns:
        Ordered disjoint partitions, with boundaries rebased to zero on the original dtype and device.
        An empty tuple means one call over the original stream is sufficient.
    """
    boundaries = cu_seqlens.tolist() if host_offsets is None else host_offsets
    partitions = []
    first = 0
    for end in range(2, len(boundaries)):
        split_token = boundaries[end - 1]
        start_token = boundaries[first]
        # Empty sequences can repeat offsets. Only cut when both sides contain rows.
        if start_token < split_token < boundaries[end] and boundaries[end] - start_token > limit:
            partitions.append(
                _GDPPartition(
                    split_token - start_token,
                    cu_seqlens[first:end] - start_token,
                    torch.tensor(boundaries[first:end], dtype=torch.int64, device="cpu") - start_token,
                )
            )
            first = end - 1
    if not partitions:
        return ()
    start_token = boundaries[first]
    partitions.append(
        _GDPPartition(
            boundaries[-1] - start_token,
            cu_seqlens[first:] - start_token,
            torch.tensor(boundaries[first:], dtype=torch.int64, device="cpu") - start_token,
        )
    )
    return tuple(partitions)


@dataclass
class _Stream:
    """Layout of the flat token stream of one forward, shared by every layer.

    Attributes:
        cu_seqlens: Int32 tensor of shape [sequences + 1]: the sequence boundaries over the tokens. Under context
            parallelism, the boundaries of this rank's slice.
        max_seqlen: Longest sequence.
        cp: fla contexts under context parallelism, else None.
        generation: Cache state when generating, else None.
        fp8_recipe: Transformer Engine FP8 recipe of the forward, replayed by activation-checkpoint recomputation.
        conditioning_group_sizes: Token counts for contiguous conditioning groups in a mixed-depth pass.
        padded_tail: Whether THD preparation appended an implicit padding sequence.
        gdp_workspace_tokens: Soft GDP token limit for this packed stream, or zero for the whole stream.
    """

    cu_seqlens: torch.Tensor
    max_seqlen: int
    cp: _ContextParallel | None = None
    generation: _Generation | None = None
    fp8_recipe: Recipe | None = None
    conditioning_group_sizes: tuple[int, ...] = ()
    padded_tail: bool = False
    gdp_workspace_tokens: int = 0

    @cached_property
    def host_cu_seqlens(self) -> tuple[int, ...]:
        """Read-only host boundaries shared by the packed layout planners."""
        return tuple(self.cu_seqlens.tolist())

    @cached_property
    def gdp_partitions(self) -> tuple[_GDPPartition, ...]:
        """Complete-document GDP partitions for this stream's physical offsets."""
        if not self.gdp_workspace_tokens:
            return ()
        return _gdp_partitions(self.cu_seqlens, self.gdp_workspace_tokens, host_offsets=self.host_cu_seqlens)


# ---------------------------------------------------------------------------------------------------
# Generation cache
# ---------------------------------------------------------------------------------------------------


class Dory2Cache(DoryCache):
    """Generation cache with one slot per layer execution: recurrent layers have one slot per loop.

    Slot ``layer_idx + loop * num_hidden_layers`` holds the keys and values of an attention layer (in the
    ``DynamicCache`` layers) or the convolution and recurrent states of a GDP layer. Rows are left-padded; the padded
    keys are masked with the attention mask that ``generate`` passes.
    """

    def __init__(self) -> None:
        """Create an empty cache; slots are filled on first use."""
        super().__init__()
        self.conv_states: dict[int, torch.Tensor] = {}
        self.recurrent_states: dict[int, torch.Tensor] = {}
        self.tokens = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Return the number of cached tokens per row (including left padding).

        Args:
            layer_idx: Unused; every slot holds the same tokens.

        Returns:
            The cached sequence length.
        """
        return self.tokens

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        """Reorder the rows of every slot for beam search: keys, values, convolution and recurrent states.

        Args:
            beam_idx: Int64 tensor of shape [rows]; the old row that each new row continues.
        """
        super().reorder_cache(beam_idx)
        for states in (self.conv_states, self.recurrent_states):
            for slot, state in states.items():
                states[slot] = state.index_select(0, beam_idx.to(state.device))


def _shard_batch_for_cp(
    cp_mesh: DeviceMesh,
    tp_mesh: DeviceMesh | None,
    batch: dict[str, Any],
    *,
    loss_mask: torch.Tensor | None = None,
    padding_token_id: int = 0,
) -> tuple[Callable[[], AbstractContextManager[None]], dict[str, Any], ShardLayout]:
    """Block-diagonal CP batch sharding that requires document ids for packed batches.

    Args:
        cp_mesh: Context-parallel mesh.
        tp_mesh: Tensor-parallel mesh (unused by the sharding).
        batch: The full-sequence batch; ``input_ids`` and the other sequence tensors have shape [1, sequence].
        loss_mask: Optional tensor of shape [1, sequence], sharded with the batch.
        padding_token_id: Fill value of the padded ``input_ids``.

    Returns:
        The ``(context factory, batch, layout)`` of ``make_cp_blockdiag_batch_and_ctx``.

    Raises:
        ValueError: For a packed THD batch without ``_packed_seq_ids`` under context parallelism (its documents
            could not be told apart).
    """
    from nemo_automodel.components.distributed.blockdiag_cp import make_cp_blockdiag_batch_and_ctx

    if cp_mesh is not None and cp_mesh.size() > 1:
        if batch.get("qkv_format") == "thd" and batch.get("_packed_seq_ids") is None:
            raise ValueError(
                "Dory2 context parallelism needs the document ids of packed rows (_packed_seq_ids, from the "
                "neat-packing collater); the THD collater's batches do not carry them"
            )
        batch.pop("qkv_format", None)
        batch.pop("cu_seqlens_padded", None)
    return make_cp_blockdiag_batch_and_ctx(
        cp_mesh, tp_mesh, batch, loss_mask=loss_mask, padding_token_id=padding_token_id
    )


def _current_context_parallel(config: Dory2Config) -> _ContextParallel | None:
    """fla contexts of the active block-diagonal CP step, or None outside one.

    Args:
        config: Model configuration (convolution width, steps per token).

    Returns:
        The contexts, built from the step's global document boundaries.
    """
    from nemo_automodel.components.distributed.blockdiag_cp import current_blockdiag_cp_state

    state = current_blockdiag_cp_state()
    if state is None:
        return None
    available, build_cp_context = safe_import_from("fla.ops.cp", "build_cp_context")
    if not available:
        raise ImportError("Dory2 context parallelism requires flash-linear-attention >= 0.5 (fla.ops.cp)")
    m = config.linear_num_householder
    conv = build_cp_context(
        state.packed_cu_seqlens,
        state.group,
        conv1d_kernel_size=config.linear_conv_kernel_dim,
        cu_seqlens_cpu=state.packed_cu_seqlens_cpu,
    )
    recurrence = build_cp_context(
        state.packed_cu_seqlens * m, state.group, cu_seqlens_cpu=state.packed_cu_seqlens_cpu * m
    )
    return _ContextParallel(conv=conv, recurrence=recurrence)


def _thd_stream(
    cu_seqlens: torch.Tensor | None,
    max_seqlen: int | torch.Tensor | None,
    tokens: int,
    fp8_recipe: Recipe | None,
    *,
    gdp_workspace_tokens: int = 0,
) -> _Stream:
    """Layout of a packed THD batch.

    Args:
        cu_seqlens: The batch's int32 sequence boundaries, possibly ``[1, documents + 1]`` padded with ``-1000``.
        max_seqlen: The longest sequence (int or one-element tensor), or None to compute it.
        tokens: Number of tokens.
        fp8_recipe: FP8 recipe of the forward.
        gdp_workspace_tokens: Soft token limit per GDP call, or zero for the whole pack.

    Returns:
        The stream layout.

    Raises:
        ValueError: Without ``cu_seqlens``, or if they do not end at ``tokens``.
    """
    if cu_seqlens is None:
        raise ValueError("Packed THD input requires cu_seqlens")
    flat = cu_seqlens.reshape(-1)
    cu_seqlens = flat[flat != -1000].to(torch.int32).contiguous()
    if max_seqlen is None:
        max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max())
    padded_tail = int(cu_seqlens[-1]) != tokens
    if padded_tail:
        # The collater pads the stream after the last document: that padding forms its own sequence.
        cu_seqlens = torch.cat([cu_seqlens, cu_seqlens.new_tensor([tokens])])
        max_seqlen = max(int(max_seqlen), tokens - int(cu_seqlens[-2]))
    return _Stream(
        cu_seqlens,
        int(max_seqlen),
        fp8_recipe=fp8_recipe,
        padded_tail=padded_tail,
        gdp_workspace_tokens=gdp_workspace_tokens if gdp_workspace_tokens < tokens else 0,
    )


def _document_ids(
    attention_mask: torch.Tensor | None,
    packed_seq_ids: torch.Tensor | None,
    rows: int,
    new_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    """Document id of every new token (0 = padding, rows numbered independently).

    Args:
        attention_mask: Optional tensor of shape [rows, total_sequence]: 0/1 validity, or document ids.
        packed_seq_ids: Optional document ids of shape [rows, new_tokens] (preferred over ``attention_mask``).
        rows: Batch rows.
        new_tokens: Tokens per row in this forward; with a cache, the last ``new_tokens`` columns of
            ``attention_mask`` are the new ones.
        device: Device of the result when both masks are None.

    Returns:
        Int64 tensor of shape [rows, new_tokens].
    """
    if packed_seq_ids is not None:
        return packed_seq_ids.long()
    if attention_mask is None:
        return torch.ones(rows, new_tokens, dtype=torch.long, device=device)
    return attention_mask[:, -new_tokens:].long()


def _rows_stream(
    document_ids: torch.Tensor,
    generation: _Generation | None,
    fp8_recipe: Recipe | None,
    *,
    gdp_workspace_tokens: int = 0,
) -> _Stream:
    """Layout of the valid tokens of a [rows, sequence] batch, one sequence per document of every row.

    Args:
        document_ids: Int64 tensor of shape [rows, sequence] on the token device (0 = padding).
            Positive document IDs are local to each row. Boundaries occur where valid IDs change
            within a row, or between rows. This input is read-only.
        generation: Cache state when generating (then one sequence per row).
        fp8_recipe: FP8 recipe of the forward.
        gdp_workspace_tokens: Soft token limit per GDP call when rows contain multiple documents.
            Use zero to keep the whole stream.

    Returns:
        The stream layout over the valid tokens, row after row.
    """
    valid = document_ids > 0
    flat_ids = document_ids[valid]
    row_of = torch.arange(document_ids.shape[0], device=document_ids.device).unsqueeze(1).expand_as(document_ids)
    flat_rows = row_of[valid]
    starts = torch.ones_like(flat_ids, dtype=torch.bool)
    packed = None
    if flat_ids.numel() > 1:
        new_doc = flat_ids[1:] != flat_ids[:-1]
        new_row = flat_rows[1:] != flat_rows[:-1]
        starts[1:] = new_doc | new_row
        if generation is None and 0 < gdp_workspace_tokens < flat_ids.numel():
            packed = (new_doc & ~new_row).any()
    boundaries = torch.nonzero(starts).flatten().to(torch.int32)
    total = torch.tensor([flat_ids.numel()], dtype=torch.int32, device=document_ids.device)
    cu_seqlens = torch.cat([boundaries, total])
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    if generation is not None and lengths.numel() != generation.rows:
        raise ValueError("Dory2 generation takes one sequence per row (left padding, no document ids)")
    if packed is None:
        max_seqlen = int(lengths.max()) if lengths.numel() else 0
        workspace_tokens = 0
    else:
        # Transfer the packed flag with the maximum length already required on the host.
        max_seqlen, is_packed = torch.stack((lengths.max(), packed)).tolist()
        workspace_tokens = gdp_workspace_tokens if is_packed else 0
    return _Stream(
        cu_seqlens,
        max_seqlen,
        generation=generation,
        fp8_recipe=fp8_recipe,
        gdp_workspace_tokens=workspace_tokens,
    )


def _scatter_rows(flat: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Place the valid tokens back into their rows, with zeros at the padding.

    Args:
        flat: Tensor of shape [valid_tokens, hidden].
        valid: Boolean tensor of shape [rows, sequence].

    Returns:
        Tensor of shape [rows, sequence, hidden].
    """
    output = flat.new_zeros(*valid.shape, flat.shape[-1])
    output[valid] = flat
    return output
