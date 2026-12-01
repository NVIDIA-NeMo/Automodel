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

"""Shared FlashMLA-forward/cuDNN-backward sparse latent attention."""

from __future__ import annotations

import math
from typing import Any

import torch

from nemo_automodel.shared.import_utils import safe_import_from

_HAS_CUDNN_DSA, _CUDNN_DSA = safe_import_from(
    "cudnn",
    "DSA",
    msg=(
        "cuDNN sparse-attention kernels are unavailable. Install "
        "nvidia-cudnn-frontend[cutedsl] to use backend.attn='cudnn'."
    ),
)
_HAS_FLASH_MLA, _FLASH_MLA_SPARSE_FWD = safe_import_from(
    "flash_mla",
    "flash_mla_sparse_fwd",
    msg="FlashMLA sparse prefill is unavailable. Install the FlashMLA nv_dev package.",
)

_SUPPORTED_ATTENTION_HEAD_DIMS = (512, 576)
_VALUE_HEAD_DIM = 512
_FLASH_MLA_TOPK_ALIGNMENT = 512
# cuDNN Frontend >= 1.29 ships its own SM100 sparse-prefill forward (``sparse_attention_forward_wrapper``); it stands
# in for FlashMLA when that package is absent. Resolved lazily so tests can patch ``_CUDNN_DSA``. The kernel rejects
# other architectures, so SM90 still needs FlashMLA for the forward.


def _on_sm100_family() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


def _cudnn_forward_available() -> bool:
    return (
        bool(_HAS_CUDNN_DSA)
        and callable(getattr(_CUDNN_DSA, "sparse_attention_forward_wrapper", None))
        and _on_sm100_family()
    )


def is_cudnn_sparse_attention_available() -> bool:
    """Return whether the cuDNN backward and a sparse forward (FlashMLA, or cuDNN >= 1.29 on SM100) are usable."""
    return bool(_HAS_CUDNN_DSA) and (bool(_HAS_FLASH_MLA) or _cudnn_forward_available())


def _require_available() -> None:
    """Raise when the optional sparse-attention runtimes are unavailable."""
    if not is_cudnn_sparse_attention_available():
        raise RuntimeError(
            "cuDNN sparse attention requires nvidia-cudnn-frontend[cutedsl] (>= 1.29 for its forward kernel, "
            "which runs only on SM100-family GPUs, or any version with the backward kernel plus FlashMLA's "
            "flash_mla_sparse_fwd, which also covers SM90)."
        )


def _require_cuda_tensors(operation: str, *tensors: torch.Tensor) -> tuple[int, int]:
    """Validate that arbitrary-layout input tensors share one SM90+ CUDA device.

    Args:
        operation: Name included in validation errors.
        *tensors: Tensors with arbitrary shapes that must share one CUDA device.

    Returns:
        CUDA compute capability as ``(major, minor)``.
    """
    if not tensors or any(not tensor.is_cuda for tensor in tensors):
        raise RuntimeError(f"{operation} requires CUDA tensors.")
    device = tensors[0].device
    if any(tensor.device != device for tensor in tensors[1:]):
        raise ValueError(f"{operation} requires every tensor on the same CUDA device.")
    major, minor = torch.cuda.get_device_capability(device)
    if major < 9:
        raise RuntimeError(f"{operation} requires SM90 or later, got SM{major}{minor}.")
    return major, minor


def _compact_and_sort_indices(indices: torch.Tensor, key_count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonicalize sparse indices into an ascending valid prefix.

    Args:
        indices: Integer tensor of shape ``[query_tokens, sparse_width]`` with
            global K/V coordinates and negative invalid entries.
        key_count: Number of rows in the flattened K/V tensor.

    Returns:
        A contiguous int32 index tensor of shape ``[query_tokens, sparse_width]``
        with an ascending valid prefix and ``-1`` suffix, and a contiguous int32
        tensor of shape ``[query_tokens]`` containing valid-prefix lengths.
    """
    valid = (indices >= 0) & (indices < key_count)
    topk_length = valid.sum(dim=-1, dtype=torch.int32)
    # One sort does both jobs: valid coordinates ascend, and the key_count sentinel
    # (strictly above every valid coordinate) pushes invalid entries behind them.
    # Sorting int32 values directly halves the radix passes of an int64 argsort and
    # removes the two gathers of the previous compact-then-sort implementation.
    sort_key = torch.where(valid, indices, key_count).to(torch.int32)
    sorted_key, _ = sort_key.sort(dim=-1)
    return sorted_key.masked_fill(sorted_key == key_count, -1).contiguous(), topk_length.contiguous()


def _pad_to_topk_alignment(indices: torch.Tensor) -> torch.Tensor:
    """Pad the sparse width of ``[query_tokens, sparse_width]`` indices to the FlashMLA alignment with ``-1``."""
    padded_topk = math.ceil(indices.shape[-1] / _FLASH_MLA_TOPK_ALIGNMENT) * _FLASH_MLA_TOPK_ALIGNMENT
    if padded_topk == indices.shape[-1]:
        return indices
    return torch.nn.functional.pad(indices, (0, padded_topk - indices.shape[-1]), value=-1)


def plan_sparse_indices(indices: torch.Tensor, key_count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonicalize sparse indices once for every call that will consume them.

    :func:`cudnn_sparse_attention` derives this per call when ``topk_length`` is ``None``: the compact
    ascending valid prefix, padded to the FlashMLA alignment, and the valid-prefix lengths. A model whose
    layers share one selection (DeepSeek-V4.1's CSA2 lineages) builds the plan once and passes
    ``topk_length`` precomputed, so the sort and its prologue run once per selection instead of once per layer.

    Args:
        indices: Integer tensor of shape ``[query_tokens, sparse_width]`` with global K/V coordinates and
            negative invalid entries.
        key_count: Number of rows in the flattened K/V tensor.

    Returns:
        Contiguous int32 indices of shape ``[query_tokens, padded_width]`` (ascending valid prefix, ``-1``
        suffix, ``padded_width`` a multiple of 512) and contiguous int32 valid-prefix lengths of shape
        ``[query_tokens]``.
    """
    sorted_indices, topk_length = _compact_and_sort_indices(indices, key_count)
    return _pad_to_topk_alignment(sorted_indices).contiguous(), topk_length


def _padded_head_count(num_heads: int, major: int) -> int:
    """Return the FlashMLA-supported query-head count for one SM generation."""
    if major >= 10:
        # FlashMLA rejects H96, but accepts its zero-padded H128 forward.
        if num_heads == 96:
            return 128
        for padded in (64, 128):
            if num_heads == padded or (num_heads < padded and padded % num_heads == 0):
                return padded
        alignment = 128
    else:
        alignment = 64
    if num_heads % alignment == 0:
        return num_heads
    if num_heads < alignment and alignment % num_heads == 0:
        return alignment
    raise ValueError(f"FlashMLA sparse prefill requires the query-head count to divide {alignment}, got H={num_heads}.")


def _pad_attention_heads(
    q: torch.Tensor, attn_sink: torch.Tensor, padded_heads: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad query and attention-sink head axes for FlashMLA.

    Args:
        q: Query tensor of shape ``[query_tokens, heads, head_dim]``.
        attn_sink: FP32 attention-sink tensor of shape ``[heads]``.
        padded_heads: FlashMLA-compatible output head count.

    Returns:
        Query tensor of shape ``[query_tokens, padded_heads, head_dim]`` and
        attention-sink tensor of shape ``[padded_heads]``. Inputs are returned
        unchanged when ``heads == padded_heads``.
    """
    if q.shape[1] == padded_heads:
        return q, attn_sink
    q_padded = q.new_zeros((q.shape[0], padded_heads, q.shape[2]))
    q_padded[:, : q.shape[1]] = q
    sink_padded = attn_sink.new_full((padded_heads,), float("-inf"))
    sink_padded[: q.shape[1]] = attn_sink
    return q_padded, sink_padded


class _CudnnSparseAttention(torch.autograd.Function):
    """Pair FlashMLA forward with cuDNN backward for latent THD attention."""

    @staticmethod
    def forward(
        ctx: Any,  # noqa: ANN401
        q: torch.Tensor,
        kv_latent: torch.Tensor,
        topk_indices: torch.Tensor,
        softmax_scale: float,
        padded_heads: int,
        topk_length: torch.Tensor | None,
        all_rows_nonempty: bool,
        valid_row_indices: torch.Tensor | None,
        attn_sink: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the sparse forward (FlashMLA, else cuDNN) and save tensors required by cuDNN backward.

        Args:
            ctx: Autograd context used to save forward tensors and scalar metadata.
            q: CUDA BF16 query tensor of shape ``[query_tokens, heads, head_dim]``.
            kv_latent: CUDA BF16 latent K/V tensor of shape ``[key_tokens, 1, head_dim]``.
            topk_indices: CUDA int32 tensor of shape ``[query_tokens, 1, sparse_width]``
                containing global K/V coordinates and invalid entries marked ``-1``.
            softmax_scale: Scale applied to query-key scores.
            padded_heads: FlashMLA-compatible padded head count.
            topk_length: Optional int32 valid-prefix lengths of shape ``[query_tokens]``.
            all_rows_nonempty: Whether every query has a positive valid prefix.
            valid_row_indices: Optional int64 indices of nonempty queries with shape
                ``[valid_query_tokens]``.
            attn_sink: Optional FP32 per-head attention-sink logits of shape ``[heads]``
                (DeepSeek-V4.1); ``None`` keeps the sink disabled (``-inf``).

        Returns:
            CUDA BF16 latent values of shape ``[query_tokens, heads, 512]``.
        """
        kv = kv_latent.squeeze(1).contiguous()
        if topk_length is None:
            indices, topk_length = plan_sparse_indices(topk_indices.squeeze(1), kv.shape[0])
        else:
            indices = _pad_to_topk_alignment(topk_indices.squeeze(1).contiguous())

        has_sink = attn_sink is not None
        if attn_sink is None:
            attn_sink = torch.full((q.shape[1],), float("-inf"), dtype=torch.float32, device=q.device)
        attn_sink = attn_sink.detach().to(torch.float32).contiguous()
        q_kernel, sink_kernel = _pad_attention_heads(q.contiguous(), attn_sink, padded_heads)
        if _HAS_FLASH_MLA:
            out_kernel, _max_logits, lse_kernel = _FLASH_MLA_SPARSE_FWD(
                q_kernel,
                kv.unsqueeze(1),
                indices.unsqueeze(1),
                softmax_scale,
                d_v=_VALUE_HEAD_DIM,
                attn_sink=sink_kernel,
                topk_length=topk_length,
                indexer_topk=0,
            )
        else:
            # cuDNN >= 1.29 sparse-prefill forward; same layouts as the backward wrapper (Q [S,H,D], KV [S_kv,D]).
            fwd = _CUDNN_DSA.sparse_attention_forward_wrapper(
                q_kernel,
                kv,
                indices,
                attn_sink=sink_kernel,
                topk_length=topk_length,
                softmax_scale=softmax_scale,
            )
            out_kernel, lse_kernel = fwd["out"], fwd["lse"]
        out = out_kernel[:, : q.shape[1]].contiguous()
        lse = lse_kernel[:, : q.shape[1]].contiguous()
        if not all_rows_nonempty:
            out.masked_fill_(topk_length.eq(0).view(-1, 1, 1), 0)
        cached_valid_rows = (
            valid_row_indices if valid_row_indices is not None else torch.empty(0, dtype=torch.int64, device=q.device)
        )
        ctx.save_for_backward(q, kv, out, lse, attn_sink, indices.clamp_min(0), topk_length, cached_valid_rows)
        ctx.softmax_scale = softmax_scale
        ctx.padded_heads = padded_heads
        ctx.all_rows_nonempty = all_rows_nonempty
        ctx.has_cached_valid_rows = valid_row_indices is not None
        ctx.has_sink = has_sink
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # noqa: ANN401
        """Map output gradients to query and gathered latent-KV layouts.

        Args:
            ctx: Autograd context populated by :meth:`forward`.
            grad_output: CUDA BF16 output gradient of shape
                ``[query_tokens, heads, 512]``.

        Returns:
            Gradients for the nine forward inputs: query tensor of shape
            ``[query_tokens, heads, head_dim]``, latent K/V tensor of shape
            ``[key_tokens, 1, head_dim]``, ``None`` for scalar and metadata
            inputs, and the FP32 sink gradient of shape ``[heads]`` when a sink
            was given (``None`` otherwise).
        """
        q, kv, out, lse, attn_sink, indices, topk_length, cached_valid_rows = ctx.saved_tensors
        valid_row_indices = None
        if not ctx.all_rows_nonempty:
            valid_row_indices = (
                cached_valid_rows
                if ctx.has_cached_valid_rows
                else torch.nonzero(topk_length > 0, as_tuple=False).flatten()
            )

        q_input = q
        out_input = out
        grad_input = grad_output
        lse_input = lse
        indices_kernel = indices
        topk_length_kernel = topk_length
        if valid_row_indices is not None:
            if valid_row_indices.numel() == 0:
                # No local query attends to any key (a context-parallel shard made of pack padding, for
                # example): every gradient is zero and nothing runs. The SM100 backward rejects the
                # size-1 dummy tensors this branch used to build ("stride_order is not consistent"), and the
                # zero latent gradient still takes part in the CP reduce-scatter of the gathered K/V.
                grad_sink = (
                    torch.zeros(q.shape[1], dtype=torch.float32, device=q.device)
                    if ctx.has_sink and ctx.needs_input_grad[8]
                    else None
                )
                return (
                    torch.zeros_like(q),
                    torch.zeros_like(kv).unsqueeze(1),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    grad_sink,
                )
            q_input = q.index_select(0, valid_row_indices)
            out_input = out.index_select(0, valid_row_indices)
            grad_input = grad_output.index_select(0, valid_row_indices)
            lse_input = lse.index_select(0, valid_row_indices)
            indices_kernel = indices.index_select(0, valid_row_indices)
            topk_length_kernel = topk_length.index_select(0, valid_row_indices)

        # cuDNN supports native H96 (including D576); only FlashMLA forward needs head padding.
        backward_heads = 96 if q.shape[1] == 96 else ctx.padded_heads
        q_kernel, sink_kernel = _pad_attention_heads(q_input, attn_sink, backward_heads)
        if backward_heads == q.shape[1]:
            out_kernel = out_input
            grad_kernel = grad_input.contiguous()
            lse_kernel = lse_input
        else:
            out_kernel = out_input.new_zeros((out_input.shape[0], backward_heads, out_input.shape[2]))
            out_kernel[:, : out_input.shape[1]] = out_input
            grad_kernel = grad_input.new_zeros((grad_input.shape[0], backward_heads, grad_input.shape[2]))
            grad_kernel[:, : grad_input.shape[1]] = grad_input
            lse_kernel = lse_input.new_zeros((lse_input.shape[0], backward_heads))
            lse_kernel[:, : lse_input.shape[1]] = lse_input

        result = _CUDNN_DSA.sparse_attention_backward_wrapper(
            q_kernel.contiguous(),
            kv,
            out_kernel.contiguous(),
            grad_kernel.contiguous(),
            lse_kernel.contiguous(),
            sink_kernel,
            indices_kernel,
            softmax_scale=ctx.softmax_scale,
            topk_length=topk_length_kernel,
        )
        if valid_row_indices is None:
            grad_q = result["dq"][:, : q.shape[1]].contiguous()
        else:
            grad_q = torch.zeros_like(q)
            grad_q.index_copy_(0, valid_row_indices, result["dq"][:, : q.shape[1]])
        grad_kv = result["dkv"].unsqueeze(1).contiguous()
        grad_sink = None
        if ctx.has_sink and ctx.needs_input_grad[8]:
            d_sink = result.get("d_sink") if hasattr(result, "get") else None
            if d_sink is None:
                raise RuntimeError("cuDNN sparse attention backward did not return d_sink for the attention sink.")
            grad_sink = d_sink[: q.shape[1]].to(torch.float32).contiguous()
        return grad_q, grad_kv, None, None, None, None, None, None, grad_sink


def cudnn_indexer_scores(
    queries: torch.Tensor,
    pool_keys: torch.Tensor,
    weights: torch.Tensor,
    query_positions: torch.Tensor,
    *,
    pool_size: int,
    scale: float,
) -> torch.Tensor:
    """Compute head-reduced index scores without the per-head score workspace.

    Args:
        queries: BF16 index queries [1, queries, index_heads, index_head_dim].
        pool_keys: BF16 compressed keys [pools, index_head_dim].
        weights: Unscaled BF16 head weights [1, queries, index_heads].
        query_positions: Contiguous document-local positions [queries].
        pool_size: Number of raw document tokens represented by one pool.
        scale: Positive combined query-key and head-reduction scale.

    Returns:
        FP32 scores [1, queries, pools], with invisible pools masked to -inf.
    """
    if not _HAS_CUDNN_DSA:
        raise RuntimeError("The cuDNN indexer requires nvidia-cudnn-frontend with DSA support.")
    _require_cuda_tensors("cuDNN indexer", queries, pool_keys, weights, query_positions)
    if any(tensor.dtype != torch.bfloat16 for tensor in (queries, pool_keys, weights)):
        raise TypeError("cuDNN indexer queries, pool keys, and unscaled weights must be BF16.")
    if queries.shape[1] == 0 or pool_keys.shape[0] == 0:
        return queries.new_empty((1, queries.shape[1], pool_keys.shape[0]), dtype=torch.float32)
    return _CUDNN_DSA.indexer_forward_wrapper(
        queries.contiguous(),
        pool_keys.unsqueeze(0).unsqueeze(2).contiguous(),
        weights.contiguous(),
        ratio=pool_size,
        q_causal_offsets=query_positions[:1].to(torch.int32),
        sm_scale=scale,
    )["scores"]


def cudnn_sparse_attention(
    q: torch.Tensor,
    kv_latent: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    topk_length: torch.Tensor | None = None,
    all_rows_nonempty: bool = False,
    valid_row_indices: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run sparse latent attention with FlashMLA forward and cuDNN backward.

    Args:
        q: Contiguous CUDA BF16 query tensor of shape
            ``[query_tokens, heads, head_dim]``, where ``head_dim`` is 512 or 576.
        kv_latent: Contiguous CUDA BF16 latent K/V tensor of shape
            ``[key_tokens, 1, head_dim]``.
        topk_indices: Contiguous CUDA int32 tensor of shape
            ``[query_tokens, 1, sparse_width]`` with global K/V coordinates and
            invalid entries marked ``-1``.
        softmax_scale: Scale forwarded unchanged to FlashMLA and cuDNN backward.
        topk_length: Optional contiguous CUDA int32 valid-prefix lengths of shape
            ``[query_tokens]``. When supplied, ``topk_indices`` must already contain
            a compact, ascending valid prefix.
        all_rows_nonempty: Whether every query has a positive valid-prefix length.
        valid_row_indices: Optional contiguous CUDA int64 indices of nonempty queries
            with shape ``[valid_query_tokens]``.
        attn_sink: Optional FP32 per-head attention-sink logits of shape ``[heads]``
            (DeepSeek-V4.1's learnable sink). Differentiable; ``None`` disables the sink.

    Returns:
        Contiguous CUDA BF16 latent output tensor of shape
        ``[query_tokens, heads, 512]``.

    Raises:
        RuntimeError: If optional kernels, CUDA, or SM90+ are unavailable.
        TypeError: If compute tensors are not BF16 or indices are not int32.
        ValueError: If tensor layouts, dimensions, sparse width, or scale are invalid.
    """
    _require_available()
    major, _ = _require_cuda_tensors("cuDNN DSA sparse attention", q, kv_latent, topk_indices)
    if q.dtype != torch.bfloat16 or kv_latent.dtype != torch.bfloat16:
        raise TypeError(f"q and kv_latent must be bfloat16, got {q.dtype} and {kv_latent.dtype}.")
    if topk_indices.dtype != torch.int32:
        raise TypeError(f"topk_indices must be int32, got {topk_indices.dtype}.")
    if q.ndim != 3 or q.shape[-1] not in _SUPPORTED_ATTENTION_HEAD_DIMS:
        raise ValueError(
            f"q must have shape [query_tokens, heads, head_dim] with head_dim in "
            f"{_SUPPORTED_ATTENTION_HEAD_DIMS}, got {tuple(q.shape)}."
        )
    head_dim = q.shape[-1]
    if kv_latent.ndim != 3 or kv_latent.shape[1:] != (1, head_dim):
        raise ValueError(f"kv_latent must have shape [key_tokens, 1, {head_dim}], got {tuple(kv_latent.shape)}.")
    if topk_indices.ndim != 3 or topk_indices.shape[:2] != (q.shape[0], 1):
        raise ValueError(
            f"topk_indices must have shape [query_tokens, 1, sparse_width], got {tuple(topk_indices.shape)}."
        )
    if topk_indices.shape[-1] <= 0:
        raise ValueError(f"sparse_width must be positive, got {topk_indices.shape[-1]}.")
    if kv_latent.shape[0] >= torch.iinfo(torch.int32).max:
        raise ValueError("The flattened K/V token count must fit in an int32 global index.")
    if not isinstance(softmax_scale, (float, int)) or not math.isfinite(float(softmax_scale)):
        raise TypeError("softmax_scale must be a finite Python float.")
    if float(softmax_scale) <= 0.0:
        raise ValueError(f"softmax_scale must be positive, got {softmax_scale}.")
    if not isinstance(all_rows_nonempty, bool):
        raise TypeError(f"all_rows_nonempty must be a bool, got {type(all_rows_nonempty).__name__}.")
    if all_rows_nonempty and valid_row_indices is not None:
        raise ValueError("valid_row_indices must be None when all_rows_nonempty is true.")
    if topk_length is not None:
        if topk_length.shape != (q.shape[0],) or topk_length.dtype != torch.int32 or topk_length.device != q.device:
            raise ValueError(
                "topk_length must be an int32 tensor on the query device with shape "
                f"{(q.shape[0],)}, got shape={tuple(topk_length.shape)}, "
                f"dtype={topk_length.dtype}, device={topk_length.device}."
            )
        if not topk_length.is_contiguous():
            raise ValueError("topk_length must be contiguous.")
    if valid_row_indices is not None:
        if topk_length is None:
            raise ValueError("valid_row_indices requires precomputed topk_length metadata.")
        if (
            valid_row_indices.ndim != 1
            or valid_row_indices.dtype != torch.int64
            or valid_row_indices.device != q.device
            or not valid_row_indices.is_contiguous()
        ):
            raise ValueError("valid_row_indices must be a contiguous int64 tensor on the query device.")
        if valid_row_indices.numel() > q.shape[0]:
            raise ValueError("valid_row_indices cannot contain more entries than query rows.")

    padded_heads = _padded_head_count(q.shape[1], major)
    if attn_sink is not None:
        if attn_sink.shape != (q.shape[1],) or attn_sink.dtype != torch.float32 or attn_sink.device != q.device:
            raise ValueError(
                "attn_sink must be an FP32 tensor on the query device with shape "
                f"{(q.shape[1],)}, got shape={tuple(attn_sink.shape)}, dtype={attn_sink.dtype}, device={attn_sink.device}."
            )
        attn_sink = attn_sink.contiguous()
    return _CudnnSparseAttention.apply(
        q.contiguous(),
        kv_latent.contiguous(),
        topk_indices.contiguous(),
        float(softmax_scale),
        padded_heads,
        topk_length,
        all_rows_nonempty,
        valid_row_indices,
        attn_sink,
    )


__all__ = [
    "cudnn_indexer_scores",
    "cudnn_sparse_attention",
    "is_cudnn_sparse_attention_available",
    "plan_sparse_indices",
]
