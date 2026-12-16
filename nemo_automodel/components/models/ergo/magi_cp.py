# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-owned packed context parallelism with MagiAttention.

MagiAttention partitions the tokens of a packed row across the context-parallel ranks and exchanges only
the keys and values each rank's queries can attend. A local layer attends at most
``local_attention_window`` keys of the query's document, so its exchange is a narrow band; a global layer
exchanges the causal keys of each document. The two masks share one token partition, so the residual
stream never moves between layers.

The plan follows ``muse_spark/magi_cp.py``: one dispatch per pack in 512-token chunks, a full-causal key and window
keys that share its token partition, and plans selected per pipeline microbatch. It stays separate because the
input contracts differ: Ergo concatenates the packs of one pipeline microbatch into one token stream and has a
single window, ``local_attention_window``; Muse dispatches one pack per microbatch and builds one key per entry of
``layer_sliding_windows``.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import torch
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.distributed.context_parallel.sharder import ContextParallelSharder, ShardLayout
from nemo_automodel.components.distributed.context_parallel.utils import make_cp_batch_for_te
from nemo_automodel.components.models.ergo.config import ErgoConfig
from nemo_automodel.shared.import_utils import safe_import

logger = logging.getLogger(__name__)

# Token fields that follow the token partition, with the value of the padding tokens Magi adds.
_TOKEN_FIELD_PADDING: dict[str, int | bool] = {
    "position_ids": 0,
    "labels": -100,
    "loss_mask": 0,
    "padding_mask": True,
}


class _MagiAttentionKey(Protocol):
    """Magi key fields consumed by the Ergo integration."""

    total_seqlen_q: int


class _ErgoMagiModel(Protocol):
    """Ergo model state needed to build model-owned Magi CP inputs."""

    config: ErgoConfig
    cp_mesh: DeviceMesh | None


@dataclass(frozen=True)
class ErgoMagiPlan:
    """Attention keys of one packed microbatch; every mask keeps the same dispatched token order.

    Attributes:
        keys: Magi key by window length, with zero for full causal attention.
    """

    keys: dict[int, _MagiAttentionKey]

    def attention(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *, window: int, scale: float
    ) -> torch.Tensor:
        """Compute local THD output with Magi's own key/value communication.

        Args:
            query: CP-local queries of shape [tokens, heads, head_dim].
            key: CP-local keys of shape [tokens, kv_heads, head_dim].
            value: CP-local values of shape [tokens, kv_heads, head_dim].
            window: Sliding-window length in tokens, the query included, or zero for full causal attention.
            scale: Attention score scale.

        Returns:
            Attention output of shape [tokens, heads, head_dim] in the local token order.
        """
        available, api = safe_import("magi_attention.api")
        if not available:
            raise ImportError("Ergo Magi CP requires magi_attention")
        output, _ = api.calc_attn(
            query.contiguous(), key.contiguous(), value.contiguous(), self.keys[window], softmax_scale=scale
        )
        return output


@dataclass(frozen=True)
class ErgoMagiBatchPlans:
    """Plans of the pipeline microbatches of one step; the pipeline's index tensor selects each.

    Attributes:
        plans: One plan per microbatch, in batch order.
    """

    plans: tuple[ErgoMagiPlan, ...]

    def select(self, microbatch_index: torch.Tensor) -> ErgoMagiPlan:
        """Return the plan of one microbatch.

        Args:
            microbatch_index: Int64 tensor of shape [1]: the microbatch's position in the step's batch,
                split from an ``arange`` by the pipeline schedule.

        Returns:
            The immutable plan of that microbatch.
        """
        if microbatch_index.numel() != 1:
            raise ValueError("Ergo Magi PP requires one microbatch index per forward")
        index = int(microbatch_index.item())
        if not 0 <= index < len(self.plans):
            raise IndexError(f"Ergo Magi PP microbatch index {index} is outside [0, {len(self.plans)})")
        return self.plans[index]


ErgoMagiBatchValue = torch.Tensor | str | int | float | bool | ErgoMagiPlan | ErgoMagiBatchPlans | None
ErgoMagiBatch = dict[str, ErgoMagiBatchValue]


def _build_magi_plan(
    cu_seqlens: torch.Tensor, *, config: ErgoConfig, group: torch.distributed.ProcessGroup
) -> ErgoMagiPlan:
    """Build the full-causal and the local-window key of one packed microbatch.

    Args:
        cu_seqlens: CPU int32 padded document boundaries of shape [documents + 1].
        config: Ergo attention configuration.
        group: This pipeline stage's context-parallel process group.

    Returns:
        Keys for full causal attention and for the local window, with identical local token ownership.
    """
    available, api = safe_import("magi_attention.api")
    configs_available, configs = safe_import("magi_attention.config")
    if not available or not configs_available:
        raise ImportError("Ergo Magi CP requires magi_attention")
    window = config.local_attention_window
    full_key = api.magi_attn_varlen_key(
        cu_seqlens,
        cu_seqlens,
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
        0,
        group,
        causal=True,
        dist_attn_config=configs.DistAttnConfig(dispatch_config=configs.DispatchConfig(chunk_size=window)),
    )
    # Magi's window counts the keys before the query; the model's window includes the query.
    local_key = api.make_varlen_key_for_new_mask_after_dispatch(
        cu_seqlens, cu_seqlens, full_key, causal=False, window_size=(window - 1, 0)
    )
    if not torch.equal(api.get_position_ids(local_key).cpu(), api.get_position_ids(full_key).cpu()):
        raise RuntimeError("Ergo Magi local and global masks must share token ownership")
    return ErgoMagiPlan({0: full_key, window: local_key})


def prepare_magi_inputs(
    model: _ErgoMagiModel, batch: ErgoMagiBatch, *, num_chunks: int
) -> dict[str, ContextParallelSharder]:
    """Prepare model-owned packed CP, with one independent plan per pipeline microbatch.

    Args:
        model: Ergo model or pipeline stage with a bound context-parallel mesh.
        batch: Global token IDs, labels and positions of shape [batch, sequence] and packed document
            lengths of shape [batch, documents].
        num_chunks: Number of pipeline microbatches, which evenly divides the batch size. The packed rows of
            one microbatch form one token stream.

    Returns:
        A model-owned CP sharder. Token IDs stay global with shape [chunks, tokens]; labels, positions,
        masks and the local-token indices are CP-local with shape [chunks, local_tokens].
    """
    if batch.get("qkv_format") != "thd":
        raise NotImplementedError("Ergo Magi context parallelism requires packed THD inputs")

    def shard_magi(
        cp_mesh: DeviceMesh | None,
        tp_mesh: DeviceMesh | None,
        local_batch: ErgoMagiBatch,
        *,
        loss_mask: torch.Tensor | None = None,
        padding_token_id: int = 0,
    ) -> tuple[Callable[[], contextlib.AbstractContextManager[None]], ErgoMagiBatch, ShardLayout | None]:
        """Dispatch each pack's token-aligned tensors with its own attention plan.

        Args:
            cp_mesh: Context-parallel mesh of this pipeline stage.
            tp_mesh: Unused tensor-parallel mesh.
            local_batch: Global token IDs of shape [batch, sequence] and document lengths of shape
                [batch, documents]. Tensor storage is not modified.
            loss_mask: Optional supervision weights of shape [batch, sequence]; the batch's own
                ``loss_mask`` is used when None.
            padding_token_id: Filler passed to the shared THD preparation.

        Returns:
            A null context factory, the sharded batch, and the token layout of a single microbatch (None
            for several, whose token spaces are independent). Token IDs have shape [chunks, tokens], the
            rows of each microbatch concatenated; labels, positions, padding, loss weights and
            ``ergo_local_indices`` have shape [chunks, local_tokens]. The plans live in the batch until the
            backward has run.
        """
        del tp_mesh
        ids = local_batch["input_ids"]
        if num_chunks < 1 or not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.shape[0] % num_chunks:
            raise ValueError("Ergo Magi packing requires [batch, sequence] IDs and evenly dividing PP chunks")
        available, api = safe_import("magi_attention.api")
        if not available:
            raise ImportError("Ergo Magi CP requires magi_attention")
        mesh = cp_mesh if cp_mesh is not None else model.cp_mesh
        if mesh is None:
            raise ValueError("Ergo Magi context parallelism requires a context-parallel mesh")
        group = mesh.get_group()
        global_batch: ErgoMagiBatch = make_cp_batch_for_te(
            None, dict(local_batch), qkv_format="thd", padding_token_id=padding_token_id, num_chunks=num_chunks
        )
        weights = loss_mask if loss_mask is not None else local_batch.get("loss_mask")
        if weights is not None:
            if not isinstance(weights, torch.Tensor) or weights.shape != ids.shape:
                raise ValueError("Ergo Magi loss weights must match the global input IDs")
            global_batch["loss_mask"] = weights
        boundaries = global_batch.get("cu_seqlens_padded", global_batch["cu_seqlens"])
        if not isinstance(boundaries, torch.Tensor):
            raise TypeError("Ergo Magi packed boundaries must be tensors")
        tokens = ids.numel() // num_chunks
        plans: list[ErgoMagiPlan] = []
        indices: list[torch.Tensor] = []
        fields: dict[str, list[torch.Tensor]] = {name: [] for name in _TOKEN_FIELD_PADDING if name in global_batch}
        for chunk, chunk_boundaries in enumerate(boundaries.reshape(num_chunks, -1)):
            cu_seqlens = chunk_boundaries[chunk_boundaries >= 0].to(device="cpu", dtype=torch.int32)
            if int(cu_seqlens[-1]) != tokens:
                raise ValueError("Ergo Magi packed boundaries must span each complete padded microbatch")
            plan = _build_magi_plan(cu_seqlens, config=model.config, group=group)
            plans.append(plan)
            indices.append(api.get_position_ids(plan.keys[0]).to(device=ids.device, dtype=torch.long))
            for name, chunks in fields.items():
                tensor = global_batch[name]
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError(f"Ergo Magi token field {name!r} must be a tensor")
                chunks.append(
                    api.dispatch(
                        tensor.reshape(num_chunks, -1)[chunk], plan.keys[0], pad_value=_TOKEN_FIELD_PADDING[name]
                    )
                )
        if any(chunk_indices.numel() != indices[0].numel() for chunk_indices in indices):
            raise ValueError("Ergo Magi PP requires packs of one length, so every microbatch has the same local shape")
        sharded = dict(global_batch)
        sharded.pop("attention_mask", None)
        for name, chunks in fields.items():
            sharded[name] = torch.stack(chunks)
        sharded["labels"] = sharded["labels"].masked_fill(sharded["padding_mask"], -100)
        if "loss_mask" in sharded:
            sharded["loss_mask"] = sharded["loss_mask"].masked_fill(sharded["padding_mask"], 0)
        sharded["qkv_format"] = "thd"
        sharded["input_ids"] = ids.reshape(num_chunks, -1)
        sharded["ergo_local_indices"] = torch.stack(indices)
        sharded["ergo_magi_plans"] = ErgoMagiBatchPlans(tuple(plans))
        # The pipeline splits this index with the token rows, so each microbatch's forward finds its plan.
        sharded["ergo_magi_microbatch"] = torch.arange(num_chunks, dtype=torch.long)
        if group.rank() == 0:
            logger.info(
                "Ergo Magi CP: cp=%d microbatches=%d local_tokens=%d", group.size(), num_chunks, indices[0].numel()
            )
        layout = None
        if num_chunks == 1:
            layout = ShardLayout(
                local_token_global_indices=indices[0],
                padded_seq_len=plans[0].keys[0].total_seqlen_q,
                original_seq_len=ids.numel(),
                input_row_shape=tuple(ids.shape),
            )
        return contextlib.nullcontext, sharded, layout

    return {"cp_sharder": ContextParallelSharder(shard_batch=shard_magi)}
