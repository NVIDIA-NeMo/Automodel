# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

import re
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Dict, Literal, Optional

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn_f
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as torch_checkpoint
from torch.autograd import Function
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from nemo_automodel.components.moe import swiglu_triton
from nemo_automodel.components.moe.config import MoEConfig, NcclEpConfig
from nemo_automodel.components.moe.megatron.fused_a2a import hybridep_combine_output_cached
from nemo_automodel.components.moe.megatron.moe_utils import (
    weighted_bias_geglu_impl,
    weighted_bias_swiglu_impl,
)
from nemo_automodel.components.moe.megatron.token_dispatcher import (
    HybridEPPipelineRuntimeInitializer,
    MoEFlexTokenDispatcher,
    TokenDispatcherConfig,
)
from nemo_automodel.components.moe.mxfp8 import select_grouped_mm
from nemo_automodel.components.moe.optimized_ops import _apply_router_weight_fp32, _compile_router_weight_cores
from nemo_automodel.components.moe.state_dict_utils import create_dtensor_from_local
from nemo_automodel.components.quantization.nvfp4 import compile_nvfp4_dequantization
from nemo_automodel.shared.import_utils import is_te_min_version, safe_import, safe_import_te
from nemo_automodel.shared.matrix_layout import TransposedMatrixModule

_HAVE_TE, transformer_engine = safe_import_te()
_HAVE_TRITON, triton = safe_import("triton")
_HAVE_TRITON_LANGUAGE, tl = safe_import("triton.language")
_BIAS_GRAD_TRITON_AVAILABLE = _HAVE_TRITON and _HAVE_TRITON_LANGUAGE and hasattr(tl, "make_tensor_descriptor")
# Bound each GPT-OSS-sized FP32 temporary to about 45 MiB while leaving small
# dispatches on the faster single-operation path.
_BIAS_CHUNK_ROWS = 4096
_BIAS_CHUNK_THRESHOLD = 12288
# Above this size, materializing both grouped-GEMM intermediates for biased experts
# can exhaust memory even when bias additions themselves are bounded. Recompute
# row chunks during backward instead of retaining full expert-MLP activations.
# Bias-free experts retain whole-dispatch GEMMs for throughput.
_EXPERT_MLP_CHUNK_BYTES = 512 * 1024 * 1024
# HybridEP combine reads BF16 tokens even when the expert parameters are stored in FP32.
# Warm up with the activation dtype used by the pipeline. FP8 dispatch is disabled in init_hybrid_ep_buffer.
_HYBRID_EP_WARMUP_DTYPE = torch.bfloat16


if _HAVE_TRITON and _HAVE_TRITON_LANGUAGE:

    @triton.jit
    def _weighted_bias_add_kernel(
        value_ptr,
        bias_ptr,
        expert_ids_ptr,
        probs_ptr,
        output_ptr,
        numel,
        hidden: tl.constexpr,
        value_stride_0: tl.constexpr,
        value_stride_1: tl.constexpr,
        bias_stride_0: tl.constexpr,
        bias_stride_1: tl.constexpr,
        probs_stride_0: tl.constexpr,
        output_stride_0: tl.constexpr,
        output_stride_1: tl.constexpr,
        BLOCK: tl.constexpr,
    ):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """Add weighted expert bias without expanded bias or FP32 activation buffers.

        Args:
            value_ptr: Tensor of shape [tokens, hidden] containing grouped expert outputs.
            bias_ptr: Tensor of shape [experts, hidden] containing per-expert biases.
            expert_ids_ptr: Contiguous integer tensor of shape [tokens] mapping each row to its expert.
            probs_ptr: FP32 tensor of shape [tokens, 1] containing routing weights.
            output_ptr: Tensor of shape [tokens, hidden], optionally aliasing ``value_ptr`` exactly.
            numel: Number of output elements.
            hidden: Feature count.
            value_stride_0: Value row stride.
            value_stride_1: Value feature stride.
            bias_stride_0: Bias expert stride.
            bias_stride_1: Bias feature stride.
            probs_stride_0: Probability row stride.
            output_stride_0: Output row stride.
            output_stride_1: Output feature stride.
            BLOCK: Number of elements processed by each program.
        """
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < numel
        rows, cols = offsets // hidden, offsets % hidden
        experts = tl.load(expert_ids_ptr + rows, mask, other=0)
        value = tl.load(value_ptr + rows * value_stride_0 + cols * value_stride_1, mask, other=0).to(tl.float32)
        bias = tl.load(bias_ptr + experts * bias_stride_0 + cols * bias_stride_1, mask, other=0).to(tl.float32)
        probs = tl.load(probs_ptr + rows * probs_stride_0, mask, other=0)
        tl.store(output_ptr + rows * output_stride_0 + cols * output_stride_1, value + bias * probs, mask)

    @triton.jit
    def _weighted_bias_probs_grad_kernel(
        grad_output_ptr,
        bias_ptr,
        expert_ids_ptr,
        grad_probs_ptr,
        hidden: tl.constexpr,
        grad_stride_0: tl.constexpr,
        grad_stride_1: tl.constexpr,
        bias_stride_0: tl.constexpr,
        bias_stride_1: tl.constexpr,
        probs_stride_0: tl.constexpr,
        BLOCK: tl.constexpr,
    ):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """Reduce each row's bias-weighted gradient without expanded bias buffers.

        Args:
            grad_output_ptr: Upstream gradient of shape [tokens, hidden].
            bias_ptr: Per-expert bias of shape [experts, hidden].
            expert_ids_ptr: Contiguous integer tensor of shape [tokens] mapping each row to its expert.
            grad_probs_ptr: FP32 probability gradient of shape [tokens, 1].
            hidden: Feature count.
            grad_stride_0: Upstream-gradient row stride.
            grad_stride_1: Upstream-gradient feature stride.
            bias_stride_0: Bias expert stride.
            bias_stride_1: Bias feature stride.
            probs_stride_0: Probability-gradient row stride.
            BLOCK: Power-of-two feature extent processed by each program.
        """
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        expert = tl.load(expert_ids_ptr + row)
        grad = tl.load(grad_output_ptr + row * grad_stride_0 + cols * grad_stride_1, cols < hidden, other=0)
        bias = tl.load(bias_ptr + expert * bias_stride_0 + cols * bias_stride_1, cols < hidden, other=0)
        grad_probs = tl.sum(grad.to(tl.float32) * bias.to(tl.float32), axis=0)
        tl.store(grad_probs_ptr + row * probs_stride_0, grad_probs)


def _allocate_triton_workspace(size: int, alignment: int, stream: int | None) -> torch.Tensor:
    """Allocate device workspace required by Triton tensor descriptors.

    Args:
        size: Workspace size in bytes.
        alignment: Required byte alignment. CUDA allocations already provide at least 256-byte alignment.
        stream: CUDA stream pointer requesting the allocation, or ``None`` outside a stream.

    Returns:
        One-dimensional CUDA byte tensor with ``size`` elements.
    """
    del alignment, stream
    return torch.empty(size, dtype=torch.int8, device=torch.device("cuda", torch.cuda.current_device()))


if _BIAS_GRAD_TRITON_AVAILABLE:

    @triton.jit
    def _deterministic_bias_grad_kernel(
        grad_output_ptr,
        token_offsets_ptr,
        probs_ptr,
        grad_bias_ptr,
        n_tokens,
        hidden: tl.constexpr,
        USE_PROBS: tl.constexpr,
        BLOCK_TOKENS: tl.constexpr,
        BLOCK_HIDDEN: tl.constexpr,
    ):
        """Reduce one expert's contiguous token gradients without atomic writes.

        ``grad_output_ptr`` is a contiguous row-major ``[tokens, hidden]`` allocation and ``probs_ptr`` is a
        contiguous FP32 ``[tokens, 1]`` allocation when ``USE_PROBS`` is true. The caller ensures the gradient row
        stride is descriptor-aligned and token offsets fit in int32. Each program exclusively owns one contiguous
        FP32 ``[expert, hidden block]`` tile in ``grad_bias_ptr``, so the reduction order is deterministic.
        """
        expert_idx = tl.program_id(0)
        hidden_block_start = tl.program_id(1) * BLOCK_HIDDEN
        hidden_offsets = hidden_block_start + tl.arange(0, BLOCK_HIDDEN)
        token_start = tl.load(token_offsets_ptr + expert_idx).to(tl.int32)
        token_end = tl.load(token_offsets_ptr + expert_idx + 1).to(tl.int32)
        grad_output = tl.make_tensor_descriptor(
            grad_output_ptr,
            shape=[n_tokens, hidden],
            strides=[hidden, 1],
            block_shape=[BLOCK_TOKENS, BLOCK_HIDDEN],
        )

        total = tl.zeros((BLOCK_HIDDEN,), dtype=tl.float32)
        compensation = tl.zeros((BLOCK_HIDDEN,), dtype=tl.float32)
        for token_block_start in range(token_start, token_end, BLOCK_TOKENS):
            token_offsets = token_block_start + tl.arange(0, BLOCK_TOKENS)
            values = grad_output.load([token_block_start, hidden_block_start]).to(tl.float32)
            values = tl.where(token_offsets[:, None] < token_end, values, 0.0)
            if USE_PROBS:
                probs = tl.load(probs_ptr + token_offsets, mask=token_offsets < token_end, other=0.0).to(tl.float32)
                values *= probs[:, None]
            block_sum = tl.sum(values, axis=0)

            # Kahan compensation protects the serial accumulation of the balanced
            # per-block reductions when positive and negative gradients cancel.
            corrected = block_sum - compensation
            updated = total + corrected
            compensation = (updated - total) - corrected
            total = updated

        tl.store(grad_bias_ptr + expert_idx * hidden + hidden_offsets, total, mask=hidden_offsets < hidden)

# ── EP variable-length collective helpers ──


class _AllGatherConcatVarlenFn(Function):
    """All-gather with variable local lengths and autograd-safe backward.

    Backward uses all-reduce + local narrow instead of reduce-scatter to avoid
    monitoredBarrier deadlocks observed with mixed FSDP/EP backward collective ordering.
    """

    @staticmethod
    def forward(ctx, local_tensor: torch.Tensor, group: dist.ProcessGroup, gathered_lens: list[int], max_len: int):
        local_len = local_tensor.size(0)
        if local_len < max_len:
            pad_shape = (max_len - local_len,) + tuple(local_tensor.shape[1:])
            pad = torch.zeros(pad_shape, dtype=local_tensor.dtype, device=local_tensor.device)
            local_padded = torch.cat([local_tensor, pad], dim=0)
        else:
            local_padded = local_tensor

        world_size = len(gathered_lens)
        gathered = [torch.empty_like(local_padded) for _ in range(world_size)]
        dist.all_gather(gathered, local_padded, group=group)
        gathered = [g[:n] for g, n in zip(gathered, gathered_lens)]

        ctx.group = group
        ctx.gathered_lens = gathered_lens
        ctx.rank = dist.get_rank(group)
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_full = grad_output.contiguous()
        start = sum(ctx.gathered_lens[: ctx.rank])
        local_len = ctx.gathered_lens[ctx.rank]
        dist.all_reduce(grad_full, op=dist.ReduceOp.SUM, group=ctx.group)
        grad_local = grad_full.narrow(0, start, local_len).contiguous()
        return grad_local, None, None, None


if TYPE_CHECKING:
    from transformer_engine.common.recipe import Recipe
    from transformer_engine.pytorch import GroupedLinear
else:
    # Without Transformer Engine this is a placeholder: it can be subclassed and raises when constructed.
    GroupedLinear = transformer_engine.pytorch.GroupedLinear if _HAVE_TE else transformer_engine

    from nemo_automodel.components.models.common.utils import BackendConfig


def is_gated_activation(activation: str) -> bool:
    """Check if activation requires gating (gate_proj + up_proj).

    Gated activations (SwiGLU, Quick-GEGLU) use both gate_proj and up_proj,
    requiring gate_and_up_projs tensor with shape [n_experts, dim, 2*inter_dim].

    Non-gated activations (ReLU²) only use up_proj, requiring up_projs tensor
    with shape [n_experts, dim, inter_dim] - 50% memory savings.
    """
    return activation in ("swiglu", "swigluoai", "quick_geglu", "geglu")


def _resolve_m_splits(
    tokens_per_expert: torch.Tensor | list | tuple,
    static_routing: bool,
    cached_m_splits: list | None,
) -> list:
    """Resolve the per-expert split sizes for TE's grouped GEMM.

    Args:
        tokens_per_expert: Per-local-expert token counts of shape [num_local_experts]
            (CUDA tensor from the flex dispatcher, or an already-materialized sequence).
        static_routing: Benchmark-only static-routing mode (see
            ``BackendConfig.benchmark_static_routing``) under which the counts are
            constant for every microbatch.
        cached_m_splits: The first microbatch's split list, or None before it is known.

    Returns:
        The split sizes as a Python list. Under static routing with a warm cache the
        cached list is returned as-is — skipping the per-call device-to-host
        ``.tolist()`` sync (and its repeat under activation-checkpoint recompute);
        otherwise the counts are materialized from ``tokens_per_expert``.
    """
    if static_routing and cached_m_splits is not None:
        return cached_m_splits
    if isinstance(tokens_per_expert, torch.Tensor):
        return tokens_per_expert.tolist()
    return list(tokens_per_expert)


def _permute_tokens_for_grouped_mm(
    indices: torch.Tensor,
    weights: torch.Tensor,
    token_mask: torch.Tensor,
    n_local_experts: int,
    experts_start_idx: int,
    *,
    return_slot_ids: bool = False,
):
    """Permute tokens by expert assignment and compute offs for torch._grouped_mm.

    Takes the raw router outputs and produces sorted token IDs, routing weights,
    tokens_per_expert counts, and cumulative offsets ready for grouped GEMM.

    Returns:
        sorted_token_ids: Token indices sorted by expert assignment.
        sorted_slot_ids: When requested, flattened ``[token, top-k]`` assignment
            indices in the same order.
        sorted_weights: Routing weights in the same sorted order.
        tokens_per_expert: Count of tokens per local expert.
        offs: Cumulative token counts (int32) for torch._grouped_mm.
    """
    num_tokens, topk = indices.shape
    experts_end_idx = experts_start_idx + n_local_experts

    # Mask invalid tokens
    indices = indices.masked_fill(~token_mask.unsqueeze(-1), -1)

    # Flatten [num_tokens, topk] -> [num_tokens * topk]
    flat_indices = indices.view(-1)
    flat_weights = weights.float().view(-1)
    token_ids = torch.arange(num_tokens, device=indices.device).unsqueeze(1).expand(-1, topk).reshape(-1)

    # Filter to local experts
    local_mask = (flat_indices >= experts_start_idx) & (flat_indices < experts_end_idx)
    local_expert_ids = flat_indices[local_mask] - experts_start_idx
    local_token_ids = token_ids[local_mask]
    local_weights = flat_weights[local_mask]

    # Sort by expert to group tokens contiguously
    sort_order = local_expert_ids.argsort(stable=True)
    sorted_expert_ids = local_expert_ids[sort_order]
    sorted_token_ids = local_token_ids[sort_order]
    sorted_weights = local_weights[sort_order]

    # Compute tokens_per_expert and offs
    tokens_per_expert = torch.bincount(sorted_expert_ids, minlength=n_local_experts)
    offs = tokens_per_expert.cumsum(dim=0).to(torch.int32)

    if return_slot_ids:
        sorted_slot_ids = local_mask.nonzero(as_tuple=True)[0][sort_order]
        return sorted_token_ids, sorted_slot_ids, sorted_weights, tokens_per_expert, offs
    return sorted_token_ids, sorted_weights, tokens_per_expert, offs


def _segment_reduce_bias_grad(
    grad_output: torch.Tensor,
    token_counts: torch.Tensor,
    accumulation_dtype: torch.dtype,
) -> torch.Tensor:
    """Reduce contiguous expert segments into an accumulation-dtype tensor.

    Args:
        grad_output: Tensor of shape [tokens, hidden], grouped contiguously by expert.
        token_counts: Tensor of shape [experts] containing each contiguous segment length.
        accumulation_dtype: Dtype used by the segmented sums.

    Returns:
        Tensor of shape [experts, hidden] in ``accumulation_dtype``.
    """
    accumulation_input = grad_output.to(accumulation_dtype)
    hidden = accumulation_input.shape[1]
    flattened_by_hidden = accumulation_input.transpose(0, 1).contiguous().view(-1)
    repeated_counts = token_counts.repeat(hidden)
    grad_bias = torch.segment_reduce(
        flattened_by_hidden,
        "sum",
        lengths=repeated_counts,
        axis=0,
        unsafe=True,
    )
    return grad_bias.view(hidden, token_counts.numel()).transpose(0, 1).contiguous()


def _reduce_bias_grad_fallback(grad_output: torch.Tensor, token_counts: torch.Tensor) -> torch.Tensor:
    """Reduce grouped token gradients without requiring Triton.

    Args:
        grad_output: Tensor of shape [tokens, hidden], grouped contiguously by expert.
        token_counts: Tensor of shape [experts] containing each contiguous segment length.

    Returns:
        Tensor of shape [experts, hidden] with one gradient sum per expert.
    """
    accumulation_dtype = (
        torch.float64 if not grad_output.is_cuda and grad_output.dtype != torch.float64 else torch.float32
    )
    if grad_output.dtype == torch.float64:
        accumulation_dtype = torch.float64
    return _segment_reduce_bias_grad(grad_output, token_counts, accumulation_dtype).to(grad_output.dtype)


def _reduce_bias_grad_triton(
    grad_output: torch.Tensor,
    token_counts: torch.Tensor,
    probs: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Reduce grouped CUDA token gradients with deterministic compensated FP32 sums.

    Args:
        grad_output: Contiguous CUDA tensor of shape [tokens, hidden], grouped by expert. Supported dtypes are
            FP16, BF16, and FP32.
        token_counts: Contiguous CUDA tensor of shape [experts] containing each segment length.
        probs: Optional FP32 routing probabilities of shape [tokens, 1].
        output_dtype: Result dtype. Defaults to ``grad_output.dtype``.

    Returns:
        CUDA tensor of shape [experts, hidden] and ``output_dtype`` when provided,
        otherwise the same dtype as ``grad_output``.
    """
    grad_output = grad_output.contiguous()
    if probs is not None:
        probs = probs.contiguous()
    hidden = grad_output.shape[1]
    token_offsets = torch.cat((token_counts.new_zeros(1), token_counts.cumsum(dim=0)))
    grad_bias = torch.empty((token_counts.numel(), hidden), dtype=torch.float32, device=grad_output.device)
    block_hidden = 16
    grid = (token_counts.numel(), triton.cdiv(hidden, block_hidden))
    if not torch.compiler.is_compiling():
        triton.set_allocator(_allocate_triton_workspace)
    _deterministic_bias_grad_kernel[grid](
        grad_output,
        token_offsets,
        probs if probs is not None else grad_output,
        grad_bias,
        grad_output.shape[0],
        hidden,
        USE_PROBS=probs is not None,
        BLOCK_TOKENS=128,
        BLOCK_HIDDEN=block_hidden,
        num_warps=4,
    )
    return grad_bias.to(output_dtype or grad_output.dtype)


class _DeterministicBiasRepeatInterleave(Function):
    """Expand expert biases while reducing their gradients deterministically."""

    @staticmethod
    def forward(ctx, bias, token_counts, output_size):
        """Expand each expert bias over its contiguous token group.

        Args:
            ctx: Autograd context used to retain the token counts for backward.
            bias: Tensor of shape [experts, hidden].
            token_counts: Tensor of shape [experts] containing nonnegative token counts.
            output_size: Total number of grouped tokens.

        Returns:
            Tensor of shape [tokens, hidden], with each expert row repeated for its tokens.
        """
        ctx.save_for_backward(token_counts)
        return torch.repeat_interleave(bias, token_counts, dim=0, output_size=output_size)

    @staticmethod
    def backward(ctx, grad_output):
        """Reduce expanded bias gradients with one deterministic segmented reduction.

        Args:
            ctx: Autograd context containing the forward token counts.
            grad_output: Tensor of shape [tokens, hidden].

        Returns:
            Tuple containing the bias gradient of shape [experts, hidden] and no gradients for token counts or size.
        """
        (token_counts,) = ctx.saved_tensors
        use_triton = (
            _BIAS_GRAD_TRITON_AVAILABLE
            and grad_output.is_cuda
            and grad_output.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and grad_output.shape[0] < 2**31
            and grad_output.shape[1] * grad_output.element_size() % 16 == 0
            and not torch.is_grad_enabled()
        )
        grad_bias = (
            _reduce_bias_grad_triton(grad_output, token_counts)
            if use_triton
            else _reduce_bias_grad_fallback(grad_output, token_counts)
        )
        return grad_bias, None, None


def _reduce_bias_grad_chunked_fallback(
    grad_output: torch.Tensor,
    token_counts: torch.Tensor,
    probs: torch.Tensor | None,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Reduce bias gradients without full-size intermediates.

    Args:
        grad_output: Tensor of shape [tokens, hidden], grouped contiguously by expert.
        token_counts: Tensor of shape [experts] containing each contiguous segment length.
        probs: Optional routing probabilities of shape [tokens, 1].
        output_dtype: Result dtype.

    Returns:
        Tensor of shape [experts, hidden] with one weighted gradient sum per expert.
    """
    product_dtype = torch.promote_types(grad_output.dtype, output_dtype)
    if probs is not None:
        product_dtype = torch.promote_types(product_dtype, probs.dtype)
    accumulation_dtype = torch.float64 if not grad_output.is_cuda or product_dtype == torch.float64 else torch.float32
    token_offsets = torch.cat((token_counts.new_zeros(1), token_counts.cumsum(dim=0)))
    partials = []
    for chunk_start in range(0, grad_output.shape[0], _BIAS_CHUNK_ROWS):
        chunk_end = min(chunk_start + _BIAS_CHUNK_ROWS, grad_output.shape[0])
        chunk = grad_output[chunk_start:chunk_end].to(product_dtype)
        if probs is not None:
            chunk = chunk * probs[chunk_start:chunk_end].to(product_dtype)
        clipped_offsets = token_offsets.clamp(min=chunk_start, max=chunk_end)
        chunk_counts = clipped_offsets[1:] - clipped_offsets[:-1]
        partials.append(_segment_reduce_bias_grad(chunk, chunk_counts, accumulation_dtype))
    if not partials:
        return torch.zeros(
            (token_counts.numel(), grad_output.shape[1]),
            dtype=output_dtype,
            device=grad_output.device,
        )
    return torch.stack(partials).sum(dim=0).to(output_dtype)


class _ChunkedBiasAdd(Function):
    """Add expert bias without materializing a full-size expanded bias."""

    @staticmethod
    def forward(ctx, value, bias, token_counts, probs=None, reuse_input=False):
        """Add optionally weighted expert bias with bounded temporary memory.

        Args:
            ctx: Autograd context used to retain the compact inputs.
            value: Grouped expert output of shape [tokens, hidden].
            bias: Per-expert bias of shape [experts, hidden].
            token_counts: Tensor of shape [experts] containing nonnegative token counts.
            probs: Optional FP32 routing probabilities of shape [tokens, 1].
            reuse_input: Whether the caller transfers ownership of ``value`` so its storage can hold the result.

        Returns:
            Tensor of shape [tokens, hidden] and the same dtype as ``value``.
        """
        expert_ids = torch.repeat_interleave(
            torch.arange(token_counts.numel(), device=token_counts.device),
            token_counts,
            output_size=value.shape[0],
        )
        ctx.has_probs = probs is not None
        tensors_to_save = (bias, token_counts) if probs is None else (bias, token_counts, probs)
        ctx.save_for_backward(*tensors_to_save)
        if reuse_input:
            ctx.mark_dirty(value)
            output = value
        else:
            output = torch.empty_like(value)
        compute_dtype = torch.promote_types(value.dtype, bias.dtype)
        if probs is not None:
            compute_dtype = torch.promote_types(compute_dtype, probs.dtype)
        if (
            _HAVE_TRITON
            and _HAVE_TRITON_LANGUAGE
            and value.is_cuda
            and probs is not None
            and probs.dtype == torch.float32
            and compute_dtype == torch.float32
            and value.numel() > 0
        ):
            # Keep the bounded-memory contract while avoiding one sequence of
            # gather/cast/multiply/add/copy launches for every 4096 token rows.
            _weighted_bias_add_kernel[(triton.cdiv(value.numel(), 1024),)](
                value,
                bias,
                expert_ids,
                probs,
                output,
                value.numel(),
                value.shape[1],
                *value.stride(),
                *bias.stride(),
                probs.stride(0),
                *output.stride(),
                BLOCK=1024,
                enable_fp_fusion=False,
            )
            return output
        for start in range(0, value.shape[0], _BIAS_CHUNK_ROWS):
            end = min(start + _BIAS_CHUNK_ROWS, value.shape[0])
            bias_rows = bias.index_select(0, expert_ids[start:end]).to(compute_dtype)
            if probs is not None:
                bias_rows = bias_rows * probs[start:end].to(compute_dtype)
            output[start:end] = (value[start:end].to(compute_dtype) + bias_rows).to(value.dtype)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """Compute value, bias, and probability gradients in bounded memory.

        Args:
            ctx: Autograd context containing bias, token counts, and optional probabilities.
            grad_output: Upstream gradient of shape [tokens, hidden].

        Returns:
            Gradients for ``value``, ``bias``, and ``probs``; token counts are non-differentiable.
        """
        if ctx.has_probs:
            bias, token_counts, probs = ctx.saved_tensors
        else:
            bias, token_counts = ctx.saved_tensors
            probs = None
        grad_value = grad_output if ctx.needs_input_grad[0] else None
        grad_bias = None
        grad_probs = None
        if ctx.needs_input_grad[1]:
            use_triton = (
                _BIAS_GRAD_TRITON_AVAILABLE
                and grad_output.is_cuda
                and grad_output.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and (probs is None or probs.dtype == torch.float32)
                and bias.dtype != torch.float64
                and grad_output.shape[0] < 2**31
                and grad_output.shape[1] * grad_output.element_size() % 16 == 0
                and not torch.is_grad_enabled()
            )
            if use_triton:
                grad_bias = _reduce_bias_grad_triton(grad_output, token_counts, probs, bias.dtype)
            else:
                grad_bias = _reduce_bias_grad_chunked_fallback(grad_output, token_counts, probs, bias.dtype)
        if probs is not None and ctx.needs_input_grad[3]:
            grad_probs = torch.empty_like(probs)
            compute_dtype = torch.promote_types(probs.dtype, torch.promote_types(grad_output.dtype, bias.dtype))
            if (
                _HAVE_TRITON
                and _HAVE_TRITON_LANGUAGE
                and grad_output.is_cuda
                and probs.dtype == torch.float32
                and compute_dtype == torch.float32
                and grad_output.numel() > 0
                and grad_output.shape[1] <= 8192
                and not torch.is_grad_enabled()
            ):
                expert_ids = torch.repeat_interleave(
                    torch.arange(token_counts.numel(), device=token_counts.device),
                    token_counts,
                    output_size=grad_output.shape[0],
                )
                _weighted_bias_probs_grad_kernel[(grad_output.shape[0],)](
                    grad_output,
                    bias,
                    expert_ids,
                    grad_probs,
                    grad_output.shape[1],
                    *grad_output.stride(),
                    *bias.stride(),
                    grad_probs.stride(0),
                    BLOCK=triton.next_power_of_2(grad_output.shape[1]),
                    enable_fp_fusion=False,
                )
            else:
                token_offsets = torch.cat((token_counts.new_zeros(1), token_counts.cumsum(dim=0)))
                for start in range(0, grad_output.shape[0], _BIAS_CHUNK_ROWS):
                    end = min(start + _BIAS_CHUNK_ROWS, grad_output.shape[0])
                    clipped_offsets = token_offsets.clamp(min=start, max=end)
                    chunk_counts = clipped_offsets[1:] - clipped_offsets[:-1]
                    bias_rows = _DeterministicBiasRepeatInterleave.apply(bias, chunk_counts, end - start).to(
                        compute_dtype
                    )
                    grad_probs[start:end] = (
                        (grad_output[start:end].to(compute_dtype) * bias_rows).sum(dim=-1, keepdim=True).to(probs.dtype)
                    )
        return grad_value, grad_bias, None, grad_probs, None


def _apply_bias(value, bias, tokens_per_expert, permuted_probs=None, reuse_input=False):
    """Apply per-expert bias to grouped GEMM output.

    NOTE: torch._grouped_mm accepts a `bias` kwarg in its schema but raises
    "RuntimeError: Bias not supported yet" as of PyTorch 2.9.0.
    Additionally, down projection bias needs weighting by routing probs
    (bias * permuted_probs) which native bias support wouldn't handle.

    Args:
        value: Output from grouped GEMM, shape [total_tokens, features].
        bias: Per-expert bias, shape [num_experts, features].
        tokens_per_expert: Token counts, shape [num_experts].
        permuted_probs: Optional routing probabilities broadcastable to
            [total_tokens, features], typically [total_tokens, 1].
        reuse_input: Reuse ``value`` storage for the result when the bounded-memory path supports it. The caller
            must not read ``value`` afterward or pass storage retained by a selective-checkpoint cache.

    Returns:
        Grouped GEMM output with per-expert bias applied, shape
        [total_tokens, features]. Inputs are not mutated unless ``reuse_input`` is true.
    """
    if bias is None:
        return value
    if not isinstance(bias, torch.Tensor):
        bias = torch.stack(tuple(bias))

    shape = value.shape
    # Keep owned 2D outputs off the view-mutation path: AOTAutograd cannot trace
    # the CopySlices backward created by marking a redundant reshape dirty.
    flat_value = value if value.ndim == 2 else value.reshape(-1, shape[-1])
    token_counts = torch.as_tensor(tokens_per_expert, device=bias.device, dtype=torch.long)
    chunkable_probs = permuted_probs is None or (
        permuted_probs.dim() == 2 and permuted_probs.shape == (flat_value.shape[0], 1)
    )
    if chunkable_probs and (reuse_input or flat_value.shape[0] > _BIAS_CHUNK_THRESHOLD):
        return _ChunkedBiasAdd.apply(flat_value, bias, token_counts, permuted_probs, reuse_input).view(shape)
    if torch.is_grad_enabled() and bias.requires_grad:
        bias_to_expand = bias
        if permuted_probs is not None:
            bias_to_expand = bias.to(torch.promote_types(bias.dtype, permuted_probs.dtype))
        expanded_bias = _DeterministicBiasRepeatInterleave.apply(bias_to_expand, token_counts, flat_value.shape[0])
    else:
        expanded_bias = torch.repeat_interleave(bias, token_counts, dim=0, output_size=flat_value.shape[0])
    if permuted_probs is not None:
        expanded_bias = expanded_bias * permuted_probs
    return (flat_value + expanded_bias).view(shape).to(value.dtype)


def _apply_per_expert_output(
    per_expert_output: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    values: torch.Tensor,
    tokens_per_expert: torch.Tensor | None,
) -> torch.Tensor:
    """Call a ``per_expert_output`` callback of a grouped GEMM expert path.

    Args:
        per_expert_output: Callback from expert outputs and their per-expert row counts to a tensor of the same shape.
        values: Expert outputs [routed_tokens, hidden] grouped by local expert in ascending order, or the
            placeholder row [hidden] or [1, hidden] of a rank that received no tokens.
        tokens_per_expert: Integer row counts [local_experts] of the segments of ``values``, or ``None`` for the
            placeholder row, which is computed with the first local expert.

    Returns:
        The callback's result, with the shape of ``values``.
    """
    if tokens_per_expert is None:
        one_row = torch.ones(1, dtype=torch.long, device=values.device)
        return per_expert_output(values.reshape(1, -1), one_row).reshape(values.shape)
    return per_expert_output(values, tokens_per_expert)


ProjectionName = Literal["gate_and_up_projs", "down_projs"]


def _to_local(tensor: torch.Tensor) -> torch.Tensor:
    """Return the local shard of a DTensor shaped [experts, ...], or the tensor unchanged."""
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


class GroupedExpertsBase(TransposedMatrixModule, nn.Module):
    """What every grouped-experts class shares: the weights of the expert MLPs and the MLP computed with them.

    A routed expert is a small MLP: a gate/up projection, an activation and a down projection, with optional
    biases. This class holds those two weight matrices for all experts and computes the MLP on rows that are
    already grouped by expert. A subclass decides how tokens reach the experts: ``GroupedExperts`` gathers and
    sorts them on the rank, ``GroupedExpertsDeepEP`` dispatches them with DeepEP / HybridEP.

    Two mixins replace one part each and leave the dispatch alone. A storage mixin
    (``MXFP4ExpertStorageMixin``, ``NVFP4ExpertStorageMixin``) keeps the weights packed and overrides how they
    are multiplied: ``_multiply_base_weight``, ``_first_expert_weight`` and ``_ep_sharded_weight``.
    ``GroupedExpertsLoRAMixin`` adds the adapter term to each projection: ``_apply_projection``,
    ``_apply_projection_on_empty_rank`` and, in the per-expert loop, ``_apply_projection_for_one_expert``.

    The class attributes record where the expert classes behave differently. The shared forwards keep each
    class as it was; a class that deviates overrides the attribute.

    Attributes:
        gate_and_up_projs (nn.Parameter): Gate and up projection (gated activation) or up projection alone, of
            shape [experts, expert_dim, gate_up_dim].
        down_projs (nn.Parameter): Down projection of shape [experts, inter_dim, expert_dim].
        gate_up_proj_bias (nn.Parameter | None): Bias of shape [experts, gate_up_dim], with ``config.expert_bias``.
        down_proj_bias (nn.Parameter | None): Bias of shape [experts, expert_dim], with ``config.expert_bias``.
    """

    gate_and_up_projs: nn.Parameter | DTensor
    down_projs: nn.Parameter | DTensor
    gate_up_proj_bias: nn.Parameter | DTensor | None
    down_proj_bias: nn.Parameter | DTensor | None

    # Whether ``per_expert_output`` is implemented.
    _accepts_per_expert_output: ClassVar[bool] = True
    # Grouped GEMM path: whether the expert biases are cast to the activation dtype before they are added. The
    # per-expert loop always casts them: an FP32 bias would promote a BF16 activation ahead of the down projection.
    _casts_bias_to_activation_dtype: ClassVar[bool] = False
    # Local dispatch with the router weight after the down projection: whether the top-k outputs of a token
    # keep one slot each and are summed after the EP reduction, or are summed while they are scattered.
    _sums_top_k_after_ep_reduce: ClassVar[bool] = True
    # Local dispatch, rank without routes: whether the placeholder applies the router weight after the down
    # projection when the config asks for it, or always inside the activation.
    _placeholder_weights_after_down: ClassVar[bool] = True
    # Local dispatch, rank without routes: whether the results of the output callbacks are multiplied by zero.
    _placeholder_zeroes_callbacks: ClassVar[bool] = False
    # Local dispatch, rank without routes: whether the placeholder runs no rows through an expert, or one zeroed
    # row. No rows add nothing to the output whatever an output callback does, and work on an input without tokens.
    _placeholder_has_no_rows: ClassVar[bool] = False
    # DeepEP dispatch, rank without rows: whether the placeholder runs the dispatched zero rows (which keeps
    # the dispatch backward) or a zeroed row of the local input.
    _empty_rank_runs_dispatched_rows: ClassVar[bool] = True

    def __init__(self, config: MoEConfig, backend: Optional["BackendConfig"] = None) -> None:
        """Keep the configuration and allocate the expert weights.

        Args:
            config: MoE configuration containing expert parameters.
            backend: Backend configuration. ``backend.experts == "torch_mm_mxfp8"`` routes the grouped GEMMs
                through torchao's MXFP8 kernel (see ``_torch_mm_experts_fwd``).
        """
        super().__init__()
        self.config = config
        self.expert_bias = config.expert_bias
        self.is_gated = is_gated_activation(config.expert_activation)
        self.use_mxfp8 = backend is not None and backend.experts == "torch_mm_mxfp8"
        if backend is not None and backend.compile_router_weight:
            _compile_router_weight_cores()
        if backend is not None and backend.compile_nvfp4_dequant:
            compile_nvfp4_dequantization()
        self._create_projections()

    def _create_projections(self) -> None:
        """Allocate the unquantized projections and, with ``config.expert_bias``, their biases; all uninitialised.

        The gate/up projection is [experts, expert_dim, 2 * inter_dim] for a gated activation (SwiGLU,
        Quick-GEGLU) and [experts, expert_dim, inter_dim] otherwise (ReLU squared); the down projection is
        [experts, inter_dim, expert_dim]; the biases are [experts, out_dim] of their projection.
        """
        config = self.config
        experts, expert_dim, inter_dim, dtype = (
            config.n_routed_experts,
            config.expert_dim,
            config.moe_inter_dim,
            config.dtype,
        )
        up_proj_dim = inter_dim * 2 if self.is_gated else inter_dim
        self.gate_and_up_projs = nn.Parameter(torch.empty(experts, expert_dim, up_proj_dim, dtype=dtype))
        self.down_projs = nn.Parameter(torch.empty(experts, inter_dim, expert_dim, dtype=dtype))
        self._create_biases(up_proj_dim)

    def _create_biases(self, up_proj_dim: int) -> None:
        """Allocate the biases of the two projections, uninitialised; ``None`` for experts without biases."""
        experts, dtype = self.config.n_routed_experts, self.config.dtype
        if self.expert_bias:
            self.gate_up_proj_bias = nn.Parameter(torch.empty(experts, up_proj_dim, dtype=dtype))
            self.down_proj_bias = nn.Parameter(torch.empty(experts, self.config.expert_dim, dtype=dtype))
        else:
            self.gate_up_proj_bias = None
            self.down_proj_bias = None

    def _ep_sharded_weight(self) -> torch.Tensor:
        """Return the parameter whose DTensor placement gives the expert-parallel mesh of local dispatch."""
        return self.gate_and_up_projs

    def _unquantized_weight(self, name: ProjectionName, dtype: torch.dtype) -> torch.Tensor:
        """Return the local unquantized projection ``name`` [local_experts, in_dim, out_dim] in ``dtype``.

        The cast lets FP32-stored parameters (FP32 master weights) feed kernels that need the activation dtype;
        it is a no-op when the dtypes already match.
        """
        weight = self.gate_and_up_projs if name == "gate_and_up_projs" else self.down_projs
        return _to_local(weight).to(dtype)

    def _local_bias(self, bias: torch.Tensor | None, dtype: torch.dtype | None) -> torch.Tensor | None:
        """Return the local shard of an expert bias [local_experts, features], or None without biases.

        The bias is cast to ``dtype``; it keeps its stored dtype when ``dtype`` is None.
        """
        if bias is None:
            return None
        return _to_local(bias) if dtype is None else _to_local(bias).to(dtype)

    def _multiply_base_weight(self, rows: torch.Tensor, name: ProjectionName, offs: torch.Tensor) -> torch.Tensor:
        """Multiply routed activations by the base projection ``name``.

        Args:
            rows: Tensor of shape [routed_tokens, in_dim], grouped contiguously by local expert.
            name: Base projection parameter name.
            offs: Int32 tensor of shape [local_experts], holding cumulative row counts.

        Returns:
            Tensor of shape [routed_tokens, out_dim] with the activation dtype and device.
        """
        # torch._grouped_mm has no bias argument; select_grouped_mm routes through torchao MXFP8 (with the
        # contiguous-operand relayout and a clamped quantizer input) when use_mxfp8, else torch._grouped_mm.
        return select_grouped_mm(self.use_mxfp8)(rows, self._unquantized_weight(name, rows.dtype), offs)

    def _first_expert_weight(self, name: ProjectionName, dtype: torch.dtype) -> torch.Tensor:
        """Return the first local expert's base projection ``name`` as [in_dim, out_dim] in ``dtype``."""
        return self._unquantized_weight(name, dtype)[0]

    def _apply_projection(self, rows: torch.Tensor, name: ProjectionName, offs: torch.Tensor) -> torch.Tensor:
        """Apply projection ``name`` of each row's expert; the tensors are those of ``_multiply_base_weight``."""
        return self._multiply_base_weight(rows, name, offs)

    def _apply_projection_on_empty_rank(self, rows: torch.Tensor, name: ProjectionName) -> torch.Tensor:
        """Apply projection ``name`` of the first local expert on a rank that received no rows.

        Args:
            rows: Tensor of shape [..., in_dim], holding zeros or no rows.
            name: Base projection parameter name.

        Returns:
            Tensor of shape [..., out_dim].
        """
        return torch.matmul(rows, self._first_expert_weight(name, rows.dtype))

    def _expert_loop_weights(self, name: ProjectionName, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        """Return what ``_apply_projection_for_one_expert`` multiplies by for projection ``name``.

        The per-expert loop fetches them once, before it visits the experts.

        Args:
            name: Base projection parameter name.
            dtype: Dtype of the activations, which the returned tensors are cast to.

        Returns:
            One-element tuple: the local base projection of shape [local_experts, in_dim, out_dim].
        """
        return (self._unquantized_weight(name, dtype),)

    def _apply_projection_for_one_expert(
        self, rows: torch.Tensor, loop_weights: tuple[torch.Tensor, ...], local_idx: int
    ) -> torch.Tensor:
        """Apply a projection of one local expert to the rows routed to it.

        Args:
            rows: Tensor of shape [expert_tokens, in_dim].
            loop_weights: Result of ``_expert_loop_weights``: one tensor, the base projections of shape
                [local_experts, in_dim, out_dim].
            local_idx: Index of the expert among the local experts.

        Returns:
            Tensor of shape [expert_tokens, out_dim].
        """
        (weight,) = loop_weights
        return rows @ weight[local_idx]

    def _mlp_on_grouped_rows(
        self,
        rows: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        offs: torch.Tensor,
        activation_probs: torch.Tensor,
        probs: torch.Tensor,
        activation: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Run rows grouped by expert through gate/up projection, bias, activation, down projection and bias.

        Args:
            rows: Tensor of shape [routed_tokens, hidden], grouped contiguously by local expert.
            tokens_per_expert: Integer tensor of shape [local_experts] with the row count of each group.
            offs: Int32 tensor of shape [local_experts], holding cumulative row counts.
            activation_probs: Tensor of shape [routed_tokens, 1] that the activation multiplies in: the routing
                probabilities, or ones when the router weight is applied after the down projection.
            probs: Tensor of shape [routed_tokens, 1] with the routing probabilities; they weight the down bias
                unless the router weight is applied after the down projection.
            activation: Expert activation from [routed_tokens, gate_up] and [routed_tokens, 1] to
                [routed_tokens, intermediate].

        Returns:
            Tensor of shape [routed_tokens, hidden], before the after-down router weight.
        """
        bias_dtype = rows.dtype if self._casts_bias_to_activation_dtype else None
        out = self._apply_projection(rows, "gate_and_up_projs", offs)
        # Selective checkpointing may retain either GEMM output; the bias add must not mutate it.
        out = _apply_bias(out, self._local_bias(self.gate_up_proj_bias, bias_dtype), tokens_per_expert)
        out = activation(out, activation_probs)
        out = self._apply_projection(out, "down_projs", offs)
        bias_probs = None if self.config.apply_router_weight_after_down else probs
        return _apply_bias(out, self._local_bias(self.down_proj_bias, bias_dtype), tokens_per_expert, bias_probs)


class GroupedExperts(GroupedExpertsBase):
    """
    Sparse MoE implementation using all-gather/reduce-scatter primitives.

    Supports two compute backends:
    - Per-expert loop with gather/scatter (default)
    - torch._grouped_mm with argsort-based permutation (backend.experts="torch_mm";
      "gmm" remains a deprecated compatibility alias)

    Attributes:
        n_routed_experts (int): Total number of experts in the model.
        gate_and_up_projs (nn.Parameter): Linear layer for gate+up (gated) or just up (non-gated).
        down_projs (nn.Parameter): Linear layer for hidden-to-output transformation.
    """

    _casts_bias_to_activation_dtype: ClassVar[bool] = True
    _placeholder_weights_after_down: ClassVar[bool] = False

    def __init__(self, config: MoEConfig, backend: Optional["BackendConfig"] = None):
        """
        Initializes the GroupedExperts module.

        Args:
            config: MoE configuration containing expert parameters.
            backend: Backend configuration. When backend.experts is "torch_mm",
                uses torch._grouped_mm instead of per-expert loop.
        """
        super().__init__(config, backend)
        self.n_routed_experts = config.n_routed_experts
        # "gmm" is a deprecated compatibility alias for "torch_mm"; "torch_mm_mxfp8" dispatches identically.
        self.use_torch_mm = backend is not None and backend.experts in ("gmm", "torch_mm", "torch_mm_mxfp8")
        self.expert_activation_grouped = get_expert_activation_for_deepep(config)

    @staticmethod
    def _gather_ep_inputs(
        x: torch.Tensor,
        token_mask: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        *,
        ep_group: dist.ProcessGroup,
        ep_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        """Gather unequal token shards across the expert-parallel group.

        Args:
            x: Tensor of shape [local_tokens, hidden], containing local activations.
            token_mask: Tensor of shape [local_tokens], marking valid tokens.
            weights: Tensor of shape [local_tokens, topk], containing routing probabilities.
            indices: Tensor of shape [local_tokens, topk], containing global expert IDs.
            ep_group: Expert-parallel process group.
            ep_size: Number of ranks in ep_group.

        Returns:
            Activations [gathered_tokens, hidden], routing weights [gathered_tokens, topk],
            expert IDs [gathered_tokens, topk], mask [gathered_tokens], and per-rank token counts,
            concatenated in rank order without padding. Activations and FP32 routing weights
            retain their autograd connections.
        """
        local_num_tokens = x.size(0)

        # Exchange per-rank token counts
        local_len_t = torch.tensor([local_num_tokens], device=x.device, dtype=torch.int64)
        gathered_len_t = [torch.zeros_like(local_len_t) for _ in range(ep_size)]
        dist.all_gather(gathered_len_t, local_len_t, group=ep_group)
        gathered_lens = [int(t.item()) for t in gathered_len_t]
        max_len = max(gathered_lens)

        def _all_gather_dim0_var(local_tensor: torch.Tensor, *, differentiable: bool) -> torch.Tensor:
            """Gather along the token axis, padding only for communication.

            Args:
                local_tensor: Tensor of shape [local_tokens, ...], with matching trailing axes across ranks.
                differentiable: Whether backward reduces gradients to each source rank.

            Returns:
                Tensor of shape [gathered_tokens, ...], concatenated in rank order without padding.
            """
            if differentiable:
                return _AllGatherConcatVarlenFn.apply(local_tensor, ep_group, gathered_lens, max_len)
            if max_len > local_tensor.size(0):
                pad_shape = (max_len - local_tensor.size(0),) + tuple(local_tensor.shape[1:])
                pad = torch.zeros(pad_shape, dtype=local_tensor.dtype, device=local_tensor.device)
                local_padded = torch.cat([local_tensor, pad], dim=0)
            else:
                local_padded = local_tensor
            gathered = [torch.empty_like(local_padded) for _ in range(ep_size)]
            dist.all_gather(gathered, local_padded, group=ep_group)
            gathered = [g[:n] for g, n in zip(gathered, gathered_lens)]
            return torch.cat(gathered, dim=0)

        x = _all_gather_dim0_var(x, differentiable=True)
        # Routing probabilities participate in the main-loss gradient.
        # A plain ``dist.all_gather`` detaches every gathered tensor and
        # silently leaves the router trainable only through auxiliary
        # losses.  Use the same autograd-safe variable-length gather as
        # activations so each source rank receives its local weight grad.
        weights = _all_gather_dim0_var(weights.float(), differentiable=True)
        indices = _all_gather_dim0_var(indices, differentiable=False)
        token_mask = _all_gather_dim0_var(token_mask, differentiable=False)

        return x, weights, indices, token_mask, gathered_lens

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        post_expert_output: Callable[[torch.Tensor], torch.Tensor] | None = None,
        per_expert_output: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Forward pass for the grouped experts.

        Args:
            x (torch.Tensor): Input tensor. Shape is [num_tokens, model_dim].
            token_mask (torch.Tensor): Boolean mask indicating valid tokens.
                Shape is [num_tokens].
            weights (torch.Tensor): Routing weights for the selected experts.
                Shape is [num_tokens, num_activated_experts].
            indices (torch.Tensor): Indices of the selected experts.
                Shape is [num_tokens, num_activated_experts].
            post_expert_output: Optional operation applied independently to each
                routed expert output after its down projection and before the
                routing-weighted top-k reduction. The input and output layout is
                ``[routed_tokens, expert_dim]``.
            per_expert_output: Optional operation that differs per expert, applied at the same
                point on the grouped GEMM path. It receives the expert outputs
                ``[routed_tokens, expert_dim]``, grouped by local expert in ascending order, and
                the row counts of those groups ``[local_experts]``. Packed NVFP4 experts do not
                support it.

        Returns:
            torch.Tensor: Output tensor after expert computation.
                Shape is [num_tokens, model_dim]
        """
        if per_expert_output is not None and not self._accepts_per_expert_output:
            raise NotImplementedError("per_expert_output is not supported with packed expert weights")
        assert not isinstance(x, DTensor)
        input_dtype = x.dtype

        ep_mesh_carrier = self._ep_sharded_weight()
        if isinstance(ep_mesh_carrier, DTensor):
            ep_mesh = ep_mesh_carrier.device_mesh
            assert ep_mesh is not None
            assert ep_mesh.ndim == 1, "We only support 1D mesh for MoE"
            ep_size = ep_mesh.size()
            ep_rank = ep_mesh.get_local_rank()
        else:
            ep_mesh = None
            ep_size = 1
            ep_rank = 0

        assert self.n_routed_experts % ep_size == 0, (
            f"Number of experts must be divisible by ep_size (ep_size={ep_size})"
        )

        # EP variable-length all-gather
        if ep_size > 1:
            ep_group = ep_mesh.get_group()
            local_num_tokens = x.size(0)

            x, weights, indices, token_mask, gathered_lens = self._gather_ep_inputs(
                x, token_mask, weights, indices, ep_group=ep_group, ep_size=ep_size
            )

        n_local_experts = self.n_routed_experts // ep_size
        experts_start_idx = ep_rank * n_local_experts

        if self.use_torch_mm:
            y = self._forward_grouped_mm(
                x,
                token_mask,
                weights,
                indices,
                n_local_experts,
                experts_start_idx,
                post_expert_output,
                per_expert_output,
            )
        else:
            if per_expert_output is not None:
                raise ValueError("per_expert_output requires the grouped GEMM expert path")
            y = self._forward_loop(
                x, weights, indices, token_mask, n_local_experts, experts_start_idx, post_expert_output
            )

        if ep_size > 1:
            # Keep the differentiable all-gather path attached to x without materializing a full-size zero tensor.
            y.add_(x.sum(dtype=torch.float32) * 0.0)

            # Reduce and narrow to the original per-rank token boundaries.
            y = dist_nn_f.all_reduce(y, op=dist.ReduceOp.SUM, group=ep_group)
            start = sum(gathered_lens[:ep_rank])
            y = y.narrow(0, start, local_num_tokens).contiguous()

        if self.config.apply_router_weight_after_down and self._sums_top_k_after_ep_reduce:
            y = y.sum(dim=1)
        return y.to(input_dtype)

    def _forward_loop(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        token_mask: torch.Tensor,
        n_local_experts: int,
        experts_start_idx: int,
        post_expert_output: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> torch.Tensor:
        """Per-expert loop forward path using gather/scatter.

        ``GroupedExpertsLoRA`` runs this loop too: ``_expert_loop_weights`` and
        ``_apply_projection_for_one_expert`` add its adapter term to both projections. A rank without routes
        runs a placeholder that adds zeros: its last expert on no rows (``_placeholder_has_no_rows``), or one
        zeroed row through its first expert after the loop.

        Args:
            x: Tensor of shape [tokens, hidden], gathered across the EP group.
            weights: Tensor of shape [tokens, top_k] with routing probabilities.
            indices: Integer tensor of shape [tokens, top_k] with global expert IDs.
            token_mask: Boolean tensor of shape [tokens] selecting valid tokens.
            n_local_experts: Number of experts on this rank.
            experts_start_idx: First global expert ID on this rank.
            post_expert_output: Optional transform preserving [routed_tokens, hidden], applied after the down
                projection and before the after-down router weight.

        Returns:
            FP32 tensor before the EP reduction: [tokens, hidden], or [tokens, top_k, hidden] with one routed
            expert output per slot when ``apply_router_weight_after_down`` is set.
        """
        after_down = self.config.apply_router_weight_after_down
        gate_and_up_projs = self._expert_loop_weights("gate_and_up_projs", x.dtype)
        down_projs = self._expert_loop_weights("down_projs", x.dtype)
        gate_up_proj_bias = self._local_bias(self.gate_up_proj_bias, x.dtype)
        down_proj_bias = self._local_bias(self.down_proj_bias, x.dtype)

        output_shape = (x.shape[0], weights.shape[1], x.shape[1]) if after_down else x.shape
        y = torch.zeros(output_shape, dtype=torch.float32, device=x.device)

        active_local_experts = 0
        last_expert = experts_start_idx + n_local_experts - 1
        for i in range(experts_start_idx, last_expert + 1):
            indices_mask = torch.logical_and(indices == i, token_mask.unsqueeze(-1))
            idx, top = torch.where(indices_mask)

            # A rank without routes runs its last expert on no rows (``_placeholder_has_no_rows``), so that
            # autograd still reaches the input, the routing weights and the expert parameters.
            runs_no_rows = self._placeholder_has_no_rows and i == last_expert and active_local_experts == 0
            if idx.numel() == 0 and not runs_no_rows:
                continue
            active_local_experts += 1

            local_idx = i - experts_start_idx
            idx_b = idx[:, None].expand(-1, x.size(1))
            x_idx = x.gather(dim=0, index=idx_b)

            # Up projection (separate from activation, matching DeepEP pattern)
            gate_and_up_out = self._apply_projection_for_one_expert(x_idx, gate_and_up_projs, local_idx)
            if gate_up_proj_bias is not None:
                gate_and_up_out = gate_and_up_out + gate_up_proj_bias[local_idx]

            # Weighted activation (routing weight applied BETWEEN up and down projections)
            # Uses WeightedSwiGLUFunction with float32 backward precision
            w = weights[idx, top, None]
            activated = self.expert_activation_grouped(gate_and_up_out, torch.ones_like(w) if after_down else w)

            # Down projection
            expert_out = self._apply_projection_for_one_expert(activated, down_projs, local_idx)
            if down_proj_bias is not None:
                expert_out = expert_out + (down_proj_bias[local_idx] if after_down else down_proj_bias[local_idx] * w)

            if post_expert_output is not None:
                expert_out = post_expert_output(expert_out)

            if after_down:
                expert_out = _apply_router_weight_fp32(expert_out, w, torch.float32)
                slot_ids = idx * weights.shape[1] + top
                slot_ids_b = slot_ids[:, None].expand(-1, x.size(1))
                y.view(-1, x.size(1)).scatter_add_(dim=0, index=slot_ids_b, src=expert_out)
            else:
                y.scatter_add_(dim=0, index=idx_b, src=expert_out.float())

        # Dummy computation on one zeroed row for gradient flow when no tokens routed locally
        if active_local_experts == 0:
            dummy_x = torch.zeros_like(x[0]).unsqueeze(0)
            dummy_weight = weights[0, 0, None].unsqueeze(0)
            # The weight is applied after the down projection, as on the token path, or always inside the
            # activation (``_placeholder_weights_after_down``). Either way it stays attached: under EP its
            # all-gather backward is a collective that every rank must enter.
            weight_after_down = after_down and self._placeholder_weights_after_down
            gate_and_up_out = self._apply_projection_for_one_expert(dummy_x, gate_and_up_projs, 0)
            activated = self.expert_activation_grouped(
                gate_and_up_out, torch.ones_like(dummy_weight) if weight_after_down else dummy_weight
            )
            expert_out = self._apply_projection_for_one_expert(activated, down_projs, 0)
            if post_expert_output is not None:
                expert_out = post_expert_output(expert_out)
            if weight_after_down:
                expert_out = _apply_router_weight_fp32(expert_out, dummy_weight, torch.float32)
            y.view(-1, x.size(1))[0] += expert_out[0]

        return y

    def _forward_grouped_mm(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        n_local_experts: int,
        experts_start_idx: int,
        post_expert_output: Callable[[torch.Tensor], torch.Tensor] | None,
        per_expert_output: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None,
    ) -> torch.Tensor:
        """Compute the local experts' contribution with grouped GEMMs, before the EP reduction.

        Args:
            x: Tensor of shape [tokens, hidden], gathered across the EP group.
            token_mask: Boolean tensor of shape [tokens] selecting valid tokens.
            weights: Tensor of shape [tokens, top_k] with differentiable routing probabilities.
            indices: Integer tensor of shape [tokens, top_k] with global expert IDs.
            n_local_experts: Number of experts on this rank.
            experts_start_idx: First global expert ID on this rank.
            post_expert_output: Optional transform preserving [routed_tokens, hidden], applied after the down
                projection and before the after-down router weight.
            per_expert_output: Optional per-expert transform of [routed_tokens, hidden] and the row counts
                [local_experts], applied after ``post_expert_output``.

        Returns:
            FP32 tensor before the EP reduction: [tokens, hidden], or [tokens, top_k, hidden] with one routed
            expert output per slot when the top-k sum runs after the EP reduction. A rank without local routes
            contributes zeros.
        """
        token_ids, slot_ids, sorted_weights, tokens_per_expert, offs = _permute_tokens_for_grouped_mm(
            indices, weights, token_mask, n_local_experts, experts_start_idx, return_slot_ids=True
        )
        after_down = self.config.apply_router_weight_after_down
        per_slot = after_down and self._sums_top_k_after_ep_reduce
        y = torch.zeros(
            (x.shape[0], weights.shape[1], x.shape[1]) if per_slot else x.shape, dtype=torch.float32, device=x.device
        )

        if token_ids.numel() > 0:
            probs = sorted_weights.unsqueeze(-1)
            out = self._mlp_on_grouped_rows(
                x[token_ids],
                tokens_per_expert,
                offs,
                torch.ones_like(probs) if after_down else probs,
                probs,
                self.expert_activation_grouped,
            )
            if post_expert_output is not None:
                out = post_expert_output(out)
            if per_expert_output is not None:
                out = _apply_per_expert_output(per_expert_output, out, tokens_per_expert)
            if after_down:
                # Chunked custom-autograd multiply (saves the raw inputs only), in FP32 for the FP32 scatter.
                out = _apply_router_weight_fp32(out, probs, torch.float32)
            if per_slot:
                # One slot per routed expert output: the top-k sum runs after the EP reduction, in slot order.
                y.view(-1, x.size(1)).scatter_add_(0, slot_ids.unsqueeze(1).expand_as(out), out)
            else:
                y.scatter_add_(0, token_ids.unsqueeze(1).expand_as(out), out.float())
        else:
            out = self._output_without_routes(x, weights, tokens_per_expert, post_expert_output, per_expert_output)
            if self._placeholder_has_no_rows:
                # No rows: adds zero and keeps the output attached to the placeholder.
                y.add_(out.sum(dtype=torch.float32))
            elif per_slot:
                y[0, 0] += out[0]
            else:
                y[0] += out[0]

        return y

    def _output_without_routes(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        post_expert_output: Callable[[torch.Tensor], torch.Tensor] | None,
        per_expert_output: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None,
    ) -> torch.Tensor:
        """Run a placeholder through the first local expert on a rank that received no routes.

        The placeholder is one zeroed row or, with ``_placeholder_has_no_rows``, no rows. The result adds zeros
        to the output and keeps the autograd edges to ``x``, the routing weight and the expert parameters: under
        EP their gradients feed collectives that every rank must enter.

        Args:
            x: Tensor of shape [tokens, hidden], gathered across the EP group.
            weights: Tensor of shape [tokens, top_k] with routing probabilities.
            tokens_per_expert: Integer tensor of shape [local_experts], all zeros here.
            post_expert_output: Optional transform preserving [routed_tokens, hidden].
            per_expert_output: Optional per-expert transform of [routed_tokens, hidden] and the row counts.

        Returns:
            Tensor of shape [1, hidden], or [0, hidden] for a placeholder without rows.
        """
        if self._placeholder_has_no_rows:
            rows, weight, row_counts = x[:0], weights[:0, :1], tokens_per_expert
        else:
            rows, weight, row_counts = x[0] * 0, weights[0, 0, None].unsqueeze(0), None
        after_down = self.config.apply_router_weight_after_down and self._placeholder_weights_after_down
        out = self._apply_projection_on_empty_rank(rows, "gate_and_up_projs")
        out = self.expert_activation_grouped(out, torch.ones_like(weight) if after_down else weight)
        out = self._apply_projection_on_empty_rank(out, "down_projs")
        if post_expert_output is not None:
            out = post_expert_output(out)
            if self._placeholder_zeroes_callbacks:
                out = out * 0
        if per_expert_output is not None:
            out = _apply_per_expert_output(per_expert_output, out, row_counts)
            if self._placeholder_zeroes_callbacks:
                out = out * 0
        if after_down:
            out = _apply_router_weight_fp32(out, weight, torch.float32)
        return out

    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02) -> None:
        self.apply(partial(_init_weights, buffer_device=buffer_device, init_std=init_std))


@torch.compile(fullgraph=True, options={"max_autotune": True})
def quick_geglu_deepep(
    x,
    permuted_probs,
    alpha: float = 1.702,
    limit: float = 7.0,
    linear_offset: float = 1.0,
):
    """Apply DeepEP Quick-GEGLU activation and routing probabilities."""

    gate_out, up_out = x[..., ::2], x[..., 1::2]
    # Clamp the input values
    gate_out = gate_out.clamp(min=None, max=limit)
    up_out = up_out.clamp(min=-limit, max=limit)
    out_glu = gate_out * torch.sigmoid(alpha * gate_out)
    # Note we add an extra bias of 1 to the linear layer
    inter = out_glu * (up_out + linear_offset)
    return (inter * permuted_probs).to(x.dtype)


@torch.compile(fullgraph=True, options={"max_autotune": True})
def swiglu_oai_deepep(x, permuted_probs, alpha: float = 1.702, limit: float = 7.0):
    """SwiGLU-OAI (GPT-OSS / MiniMax-M3) activation for grouped experts.

    Computes ``gate * sigmoid(alpha * gate) * (up + 1)`` in fp32 with gate
    clamped ``max=limit`` and up clamped ``+/-limit`` (when ``limit > 0``).

    Unlike :func:`quick_geglu_deepep` (which expects an *interleaved* gate/up
    layout, ``x[..., ::2]`` / ``x[..., 1::2]``), this reads the *concatenated*
    ``[gate | up]`` layout produced by ``MoESplitExpertsStateDictMixin``
    (``torch.cat([gate_t, up_t], dim=-1)``), matching sglang's
    ``swiglu_no_interleaved_with_alpha_and_limit``.
    """
    gate, up = torch.chunk(x, 2, dim=-1)
    gate = gate.float()
    up = up.float()
    if limit > 0.0:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    inter = gate * torch.sigmoid(alpha * gate) * (up + 1.0)
    return (inter * permuted_probs).to(x.dtype)


@torch.compile(fullgraph=True, options={"max_autotune": True})
def relu2_deepep(x, permuted_probs):
    """ReLU² activation for DeepEP: relu(x)^2

    For DeepEP with ReLU², x is the output of the up projection (already computed).
    x already has shape [..., inter_dim] from efficient up_proj.
    """
    inter = F.relu(x).pow(2)
    return (inter * permuted_probs).to(x.dtype)


@torch.compile(fullgraph=True, options={"max_autotune": True})
def _swiglu_clamped_deepep_compiled(
    x: torch.Tensor,
    permuted_probs: torch.Tensor,
    limit: float,
    *,
    clamp_after_activation: bool = False,
) -> torch.Tensor:
    """Clamped SwiGLU (DeepSeek V4 style) for DeepEP.

    Gate is clamped at ``max=limit`` and up at ``(-limit, +limit)`` in FP32
    before ``silu(gate) * up``; the result is multiplied by the permuted
    routing probs and cast back.  Matches the official V4 Expert.forward::

        gate = self.w1(x).float()
        up   = self.w3(x).float()
        if self.swiglu_limit > 0:
            up   = torch.clamp(up,   min=-swiglu_limit, max=swiglu_limit)
            gate = torch.clamp(gate,                     max=swiglu_limit)
        y = F.silu(gate) * up

    When ``clamp_after_activation=True``, clamp ``silu(gate)`` instead, as
    required by Step-5. The default preserves DeepSeek V4 arithmetic.

    ``x`` has shape ``[..., 2 * inter_dim]`` with gate in the first half
    and up in the second half (same layout as ``weighted_bias_swiglu_impl``).
    """
    gate, up = torch.chunk(x, 2, dim=-1)
    gate = gate.float()
    up = up.float().clamp(min=-limit, max=limit)
    activated = F.silu(gate).clamp(max=limit) if clamp_after_activation else F.silu(gate.clamp(max=limit))
    return (activated * up * permuted_probs).to(x.dtype)


def swiglu_clamped_deepep(x, permuted_probs, limit: float, *, clamp_after_activation: bool = False):
    """Clamped SwiGLU (DeepSeek V4 style) for DeepEP: Triton kernels on CUDA, the compiled function elsewhere.

    See :mod:`nemo_automodel.components.moe.swiglu_triton` for the kernels and the layout guard.
    The Triton kernels implement DeepSeek V4 order only; Step-5's clamp after SiLU uses the compiled path.
    """
    if clamp_after_activation:
        return _swiglu_clamped_deepep_compiled(x, permuted_probs, limit, clamp_after_activation=True)
    if swiglu_triton.uses_triton_kernel(x, permuted_probs):
        return swiglu_triton.swiglu_clamped_triton(x, permuted_probs, limit)
    return _swiglu_clamped_deepep_compiled(x, permuted_probs, limit)


def get_expert_activation_for_deepep(config: MoEConfig):
    """Return the DeepEP expert activation function selected by the MoE config."""

    if config.expert_activation == "swiglu":
        # DeepSeek V4 uses a clamped FP32 variant when swiglu_limit > 0.
        if config.swiglu_limit > 0.0:
            return partial(
                swiglu_clamped_deepep,
                limit=config.swiglu_limit,
                clamp_after_activation=config.swiglu_clamp_after_activation,
            )
        return weighted_bias_swiglu_impl
    elif config.expert_activation == "swigluoai":
        return partial(
            swiglu_oai_deepep,
            alpha=config.activation_alpha,
            limit=config.activation_limit,
        )
    elif config.expert_activation == "quick_geglu":
        return partial(
            quick_geglu_deepep,
            limit=config.activation_limit,
            alpha=config.activation_alpha,
            linear_offset=1.0,
        )
    elif config.expert_activation == "geglu":
        return weighted_bias_geglu_impl
    elif config.expert_activation == "relu2":
        return relu2_deepep
    else:
        raise ValueError(f"Invalid expert activation: {config.expert_activation}")


def _stabilize_empty_routing_probs_dtype(permuted_probs: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
    """Keep empty expert probabilities stable across checkpoint recomputation.

    DeepEP may return an empty probability tensor in either the router dtype or
    the activation dtype. With non-reentrant activation checkpointing, a later
    recomputation can choose the other representation, and PyTorch checkpointing rejects
    the resulting saved-tensor metadata change even though both tensors contain
    zero elements. Empty probabilities have no numerical contribution, so
    canonicalize only that case to the dispatched activation dtype. Non-empty
    probabilities retain their original (normally FP32) router precision.
    """
    if permuted_probs.numel() == 0 and permuted_probs.dtype != compute_dtype:
        return permuted_probs.to(compute_dtype)
    return permuted_probs


def _checkpointed_chunked_expert_mlp(
    hidden_states: torch.Tensor,
    gate_and_up_projs: torch.Tensor,
    down_projs: torch.Tensor,
    gate_up_proj_bias: torch.Tensor | None,
    down_proj_bias: torch.Tensor | None,
    tokens_per_expert: torch.Tensor,
    permuted_probs: torch.Tensor,
    activation_fn,
    apply_router_weight_after_down: bool,
) -> torch.Tensor:
    """Run a grouped expert MLP in bounded row chunks.

    Each chunk is independently checkpointed, so backward recomputes its two
    grouped GEMMs instead of retaining full ``[tokens, 2 * inter_dim]`` and
    ``[tokens, inter_dim]`` activations. The final ``[tokens, hidden]`` tensor
    is allocated once and populated by slice assignment; no concatenation or
    stateful scratch buffer is used.

    The checkpoint callback captures the input dtype rather than the routed
    tensor so an enclosing activation checkpoint can release that tensor.

    This helper is for the plain ``torch._grouped_mm`` path. MXFP8 uses a
    different quantization contract and remains on its existing whole-dispatch
    implementation.

    Args:
        hidden_states: Tensor of shape [tokens, hidden], with rows grouped contiguously by expert.
        gate_and_up_projs: Tensor of shape [experts, hidden, gate_up], where ``gate_up`` stores the fused gate and
            up projections in the ordering required by ``activation_fn``.
        down_projs: Tensor of shape [experts, intermediate, hidden].
        gate_up_proj_bias: Optional tensor of shape [experts, gate_up].
        down_proj_bias: Optional tensor of shape [experts, hidden].
        tokens_per_expert: Tensor of shape [experts] containing the number of contiguous rows for each expert.
        permuted_probs: Tensor of shape [tokens, 1] containing each routed token's probability.
        activation_fn: Callable mapping tensors of shape [chunk_tokens, gate_up] and [chunk_tokens, 1] to a tensor
            of shape [chunk_tokens, intermediate].
        apply_router_weight_after_down: Whether to apply ``permuted_probs`` after the down projection instead of in
            ``activation_fn``.

    Returns:
        Tensor of shape [tokens, hidden] in ``hidden_states.dtype`` with independent storage.
    """
    output = torch.empty(
        (hidden_states.shape[0], down_projs.shape[-1]),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    token_counts = torch.as_tensor(tokens_per_expert, device=hidden_states.device, dtype=torch.long)
    token_offsets = torch.cat((token_counts.new_zeros(1), token_counts.cumsum(dim=0)))
    grouped_mm = select_grouped_mm(use_mxfp8=False)

    # Share one cast across all chunks so autograd combines bias gradients in
    # FP32 before casting back to a low-precision parameter. Casting inside
    # run_chunk would round every contribution before accumulation.
    if gate_up_proj_bias is not None and gate_up_proj_bias.dtype in (torch.float16, torch.bfloat16):
        gate_up_proj_bias = gate_up_proj_bias.float()
    if down_proj_bias is not None and down_proj_bias.dtype in (torch.float16, torch.bfloat16):
        down_proj_bias = down_proj_bias.float()

    hidden_dtype = hidden_states.dtype

    def run_chunk(
        chunk_hidden,
        chunk_probs,
        chunk_counts,
        gate_up_weights,
        down_weights,
        gate_up_bias,
        down_bias,
    ):
        """Compute one contiguous routing chunk.

        Args:
            chunk_hidden: Tensor of shape [chunk_tokens, hidden].
            chunk_probs: Tensor of shape [chunk_tokens, 1].
            chunk_counts: Tensor of shape [experts] containing this chunk's per-expert row counts.
            gate_up_weights: Tensor of shape [experts, hidden, gate_up].
            down_weights: Tensor of shape [experts, intermediate, hidden].
            gate_up_bias: Optional tensor of shape [experts, gate_up].
            down_bias: Optional tensor of shape [experts, hidden].

        Returns:
            Tensor of shape [chunk_tokens, hidden].
        """
        chunk_offs = chunk_counts.cumsum(dim=0).to(torch.int32)
        gate_up = grouped_mm(chunk_hidden, gate_up_weights, chunk_offs)
        # An outer selective checkpoint may retain either GEMM output.
        gate_up = _apply_bias(gate_up, gate_up_bias, chunk_counts)
        activation_probs = torch.ones_like(chunk_probs) if apply_router_weight_after_down else chunk_probs
        activated = activation_fn(gate_up, activation_probs)
        expert_output = grouped_mm(activated, down_weights, chunk_offs)
        expert_output = _apply_bias(
            expert_output,
            down_bias,
            chunk_counts,
            None if apply_router_weight_after_down else chunk_probs,
        )
        if apply_router_weight_after_down:
            expert_output = _apply_router_weight_fp32(expert_output, chunk_probs, hidden_dtype)
        return expert_output

    for chunk_start in range(0, hidden_states.shape[0], _BIAS_CHUNK_ROWS):
        chunk_end = min(chunk_start + _BIAS_CHUNK_ROWS, hidden_states.shape[0])
        clipped_offsets = token_offsets.clamp(min=chunk_start, max=chunk_end)
        chunk_counts = clipped_offsets[1:] - clipped_offsets[:-1]
        args = (
            hidden_states[chunk_start:chunk_end],
            permuted_probs[chunk_start:chunk_end],
            chunk_counts,
            gate_and_up_projs,
            down_projs,
            gate_up_proj_bias,
            down_proj_bias,
        )
        if torch.is_grad_enabled():
            chunk_output = torch_checkpoint.checkpoint(run_chunk, *args, use_reentrant=False)
        else:
            chunk_output = run_chunk(*args)
        output[chunk_start:chunk_end] = chunk_output
    return output


class GroupedExpertsDeepEP(GroupedExpertsBase):
    """
    Sparse MoE implementation using grouped GEMM with DeepEP token dispatch.

    Uses torch._grouped_mm for the canonical ``experts="torch_mm"`` backend.
    ``experts="gmm"`` remains a deprecated compatibility alias.

    Once the experts for a particular token have been identified, this module
    is invoked to compute and average the output of the activated experts.

    Attributes:
        n_routed_experts (int): Total number of experts in the model.
        gate_and_up_projs (nn.Parameter): Linear layer for gate+up (gated) or just up (non-gated).
        down_projs (nn.Parameter): Linear layer for hidden-to-output transformation.
    """

    token_dispatcher: MoEFlexTokenDispatcher | None

    def __init__(
        self,
        config: MoEConfig,
        backend: Optional["BackendConfig"] = None,
        dispatcher_backend: str = "deepep",
        dispatcher_num_sms: int = 20,
        dispatcher_share_token_dispatcher: bool = True,
        dispatcher_async_dispatch: bool = False,
    ):
        """
        Allocate the expert weights and record the dispatcher settings.

        The token dispatcher itself is created by ``init_token_dispatcher``, once the EP mesh is known.

        Args:
            config: MoE configuration containing expert parameters.
            backend: Backend configuration. ``torch_mm`` and its deprecated ``gmm``
                compatibility alias both use torch._grouped_mm.
            dispatcher_backend: Backend for the flex token dispatcher ("deepep" or "hybridep").
            dispatcher_num_sms: Number of SMs to use for the dispatcher backend.
            dispatcher_share_token_dispatcher: Whether to share a flex dispatcher communication manager across layers.
            dispatcher_async_dispatch: Whether DeepEP/UCCL-EP dispatch and combine should run asynchronously.
        """
        super().__init__(config, backend)
        # Benchmark-only (BackendConfig.benchmark_static_routing, validated there): routing
        # metadata is identical per microbatch, so host copies of it can be cached.
        self.static_routing = backend is not None and backend.benchmark_static_routing
        self.nccl_ep = backend.nccl_ep if backend is not None else NcclEpConfig()
        self.dispatcher_backend = dispatcher_backend
        self.dispatcher_num_sms = dispatcher_num_sms
        self.dispatcher_share_token_dispatcher = dispatcher_share_token_dispatcher
        self.dispatcher_async_dispatch = dispatcher_async_dispatch
        self.dispatcher_hybridep_permute_fusion = (
            backend.dispatcher_hybridep_permute_fusion if backend is not None else False
        )
        self.dispatcher_hybridep_compact_routing = (
            backend.dispatcher_hybridep_compact_routing if backend is not None else False
        )
        self.dispatcher_hybridep_num_sms_preprocessing = (
            backend.dispatcher_hybridep_num_sms_preprocessing if backend is not None else None
        )
        self.dispatcher_hybridep_num_blocks_permute = (
            backend.dispatcher_hybridep_num_blocks_permute if backend is not None else None
        )
        self.dispatcher_hybridep_num_blocks_unpermute = (
            backend.dispatcher_hybridep_num_blocks_unpermute if backend is not None else None
        )
        self.dispatcher_hybridep_max_tokens_per_rank = (
            backend.dispatcher_hybridep_max_tokens_per_rank if backend is not None else None
        )
        # HybridEP capacity mode (BackendConfig.dispatcher_capacity_factor): the dispatcher returns
        # device-side tokens_per_expert and buffers of a fixed capacity, so the per-microbatch
        # count_nonzero host read in forward is skipped as well (rows are never empty).
        self.dispatcher_capacity_factor = backend.dispatcher_capacity_factor if backend is not None else None
        self.dispatcher_equal_token_counts = backend.dispatcher_equal_token_counts if backend is not None else False
        # BackendConfig.dispatcher_recompute_cache (validated there: HybridEP only): under block activation
        # checkpointing the combine output of the checkpoint forward is served in the recompute ("combine");
        # "moe_tail" also skips the down projection's GEMM there (_DownProjGroupedMM), which is only sound when
        # nothing reads that output: the router weight must be applied inside the activation.
        self.dispatcher_recompute_cache = backend.dispatcher_recompute_cache if backend is not None else "none"
        if self.dispatcher_recompute_cache == "moe_tail" and config.apply_router_weight_after_down:
            raise ValueError(
                "dispatcher_recompute_cache='moe_tail' requires apply_router_weight_after_down=False: the deferred "
                "down projection's output is never materialised in the recompute"
            )
        # Whether the dispatched buffer always has rows: with static routing (forced balance, no noise)
        # every expert receives tokens by construction, and capacity mode never dispatches an empty
        # buffer. The forward then skips the count_nonzero device-to-host read (one per microbatch, and
        # again per activation-checkpoint recompute). A replacement module copies it with the other
        # dispatcher settings.
        self.dispatch_rows_never_empty = self.static_routing or self.dispatcher_capacity_factor is not None
        if self.dispatcher_capacity_factor is not None and self.expert_bias:
            # Capacity mode pads the dispatched buffer past the routed row count while tokens_per_expert
            # still sums to the routed rows; _apply_bias sizes its repeat_interleave from the buffer rows,
            # so the bias add would trip a device-side size assert. Keep such models on the blocking path.
            raise ValueError(
                "dispatcher_capacity_factor is not supported for experts with expert_bias=True; "
                "leave it at None (blocking HybridEP dispatch) for this model."
            )

        # Until init_token_dispatcher gets the EP mesh: one rank that holds every expert, and no dispatcher.
        self.n_routed_experts = config.n_routed_experts
        self.ep_size = 1
        self.ep_rank = 0
        self.token_dispatcher = None
        self.expert_activation = get_expert_activation_for_deepep(config)

    def _copy_dispatcher_settings(self, orig_module: "GroupedExpertsDeepEP") -> None:
        """Take over the dispatcher settings of ``orig_module``, the experts that this module replaces.

        A replacement (a LoRA wrapper, frozen packed experts) is constructed without a ``BackendConfig``. The
        shared dispatcher is built from the first layer and checked against the others, so every setting has
        to travel with the replacement, or the requested mode silently reverts to its default (review of #4395).
        """
        self.dispatcher_backend = orig_module.dispatcher_backend
        self.dispatcher_num_sms = orig_module.dispatcher_num_sms
        self.dispatcher_share_token_dispatcher = orig_module.dispatcher_share_token_dispatcher
        self.dispatcher_async_dispatch = orig_module.dispatcher_async_dispatch
        self.nccl_ep = orig_module.nccl_ep
        self.dispatcher_hybridep_permute_fusion = orig_module.dispatcher_hybridep_permute_fusion
        self.dispatcher_hybridep_compact_routing = orig_module.dispatcher_hybridep_compact_routing
        self.dispatcher_hybridep_num_sms_preprocessing = orig_module.dispatcher_hybridep_num_sms_preprocessing
        self.dispatcher_hybridep_num_blocks_permute = orig_module.dispatcher_hybridep_num_blocks_permute
        self.dispatcher_hybridep_num_blocks_unpermute = orig_module.dispatcher_hybridep_num_blocks_unpermute
        self.dispatcher_hybridep_max_tokens_per_rank = orig_module.dispatcher_hybridep_max_tokens_per_rank
        # Sync-free dispatch knobs: BackendConfig.dispatcher_capacity_factor / dispatcher_equal_token_counts.
        self.dispatcher_capacity_factor = orig_module.dispatcher_capacity_factor
        self.dispatcher_equal_token_counts = orig_module.dispatcher_equal_token_counts
        self.dispatch_rows_never_empty = orig_module.dispatch_rows_never_empty
        # The combine cache: BackendConfig.dispatcher_recompute_cache.
        self.dispatcher_recompute_cache = orig_module.dispatcher_recompute_cache

    def init_token_dispatcher(self, ep_mesh: DeviceMesh, max_num_local_experts: int | None = None) -> None:
        self.ep_size = ep_mesh.size()
        self.ep_rank = ep_mesh.get_local_rank()
        ep_group = ep_mesh.get_group()

        config = TokenDispatcherConfig(
            moe_router_topk=self.config.n_activated_experts,
            num_moe_experts=self.config.n_routed_experts,
            moe_permute_fusion=True,
            moe_enable_deepep=True,
            moe_flex_dispatcher_backend=self.dispatcher_backend,
            nccl_ep=self.nccl_ep,
            moe_deepep_num_sms=self.dispatcher_num_sms,
            moe_hybridep_num_sms=self.dispatcher_num_sms,
            moe_share_token_dispatcher=self.dispatcher_share_token_dispatcher,
            moe_deepep_async_dispatch=self.dispatcher_async_dispatch,
            moe_hybridep_permute_fusion=self.dispatcher_hybridep_permute_fusion,
            moe_hybridep_compact_routing=self.dispatcher_hybridep_compact_routing,
            moe_hybridep_num_sms_preprocessing=self.dispatcher_hybridep_num_sms_preprocessing,
            moe_hybridep_num_blocks_permute=self.dispatcher_hybridep_num_blocks_permute,
            moe_hybridep_num_blocks_unpermute=self.dispatcher_hybridep_num_blocks_unpermute,
            moe_hybridep_max_tokens_per_rank=self.dispatcher_hybridep_max_tokens_per_rank,
            moe_hybridep_capacity_factor=self.dispatcher_capacity_factor,
            moe_hybridep_equal_token_counts=self.dispatcher_equal_token_counts,
            moe_hybridep_recompute_cache=self.dispatcher_recompute_cache,
            moe_benchmark_static_routing=self.static_routing,
        )

        self.n_routed_experts = self.config.n_routed_experts

        num_local_experts = self.config.n_routed_experts // self.ep_size

        local_expert_indices_offset = self.ep_rank * num_local_experts
        local_expert_indices = [local_expert_indices_offset + i for i in range(num_local_experts)]

        self.token_dispatcher = MoEFlexTokenDispatcher(
            num_local_experts=num_local_experts,
            local_expert_indices=local_expert_indices,
            config=config,
            ep_group=ep_group,
            hidden_dim=self.config.expert_dim,
            max_num_local_experts=max_num_local_experts,
        )
        if self.dispatcher_backend == "deepep":
            self._init_deepep_buffer(ep_group)

    def _init_deepep_buffer(self, ep_group: dist.ProcessGroup) -> None:
        """Initialize DeepEP communication buffers before activation checkpointing."""
        from nemo_automodel.components.moe.megatron.fused_a2a import get_buffer

        dtype_size = max(torch.empty((), dtype=self.config.dtype).element_size(), 2)
        get_buffer(ep_group, self.config.expert_dim * dtype_size)

    def _dispatch_tokens(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dispatch valid tokens and stabilize empty probabilities for recomputation.

        Args:
            x: Tensor of shape [local_tokens, hidden], containing local activations.
            token_mask: Tensor of shape [local_tokens], marking valid tokens.
            weights: Tensor of shape [local_tokens, topk], containing routing probabilities.
            indices: Tensor of shape [local_tokens, topk], containing global expert IDs.

        Returns:
            Expert-sorted activations [dispatched_tokens, hidden], counts [local_experts],
            and probabilities [dispatched_tokens, 1]. Nonempty probabilities retain the
            dispatcher's dtype and require gradients only when ``weights`` does;
            empty probabilities use the configured compute dtype.
        """
        indices = indices.masked_fill(~token_mask.unsqueeze(-1), -1)
        if self.token_dispatcher is None:
            raise RuntimeError("token_dispatcher is not initialized. Call init_token_dispatcher first.")
        (permuted_local_hidden_states, tokens_per_expert, permuted_probs) = self.token_dispatcher.token_permutation2(
            hidden_states=x,
            num_local_tokens=x.size(0),
            token_probs=weights,
            token_indices=indices,
        )
        permuted_probs = _stabilize_empty_routing_probs_dtype(permuted_probs, self.config.dtype)
        # Multi-output dispatcher autograd functions can attach gradients to probabilities
        # merely because the hidden states require them. Routing probabilities depend only
        # on the original weights, so preserve frozen routers through dispatch/permutation.
        if not weights.requires_grad:
            permuted_probs = permuted_probs.detach()
        permuted_probs = permuted_probs.unsqueeze(-1)
        return permuted_local_hidden_states, tokens_per_expert, permuted_probs

    def _has_dispatched_rows(self, hidden_states: torch.Tensor, tokens_per_expert: torch.Tensor) -> bool:
        """Return whether this rank received routed rows, reading the device only when needed.

        Static routing and capacity buffers always dispatch rows. NCCL-EP sizes its receive
        buffer to the routed rows, so the buffer's leading extent already answers on the
        host. Other dispatchers need a device-to-host read of the per-expert counts.

        Args:
            hidden_states: Dispatched activations of shape [received_rows, hidden].
            tokens_per_expert: Integer tensor of shape [local_experts] with the routed rows
                of each local expert.

        Returns:
            True when the grouped expert GEMMs have routed rows to process.
        """
        if self.dispatch_rows_never_empty:
            return True
        if self.dispatcher_backend == "nccl_ep":
            return hidden_states.shape[0] > 0
        return bool(torch.count_nonzero(tokens_per_expert) > 0)

    def get_pipeline_runtime_initializers(self) -> tuple[HybridEPPipelineRuntimeInitializer, ...]:
        """Return dispatcher-owned resources that must be ready before a PP step.

        Returns:
            HybridEP runtime initializers supplied by this expert module's token dispatcher.
        """
        if self.token_dispatcher is None:
            return ()
        return self.token_dispatcher.get_pipeline_runtime_initializers(
            hidden_dim=self.config.expert_dim,
            dtype=_HYBRID_EP_WARMUP_DTYPE,
        )

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        post_expert_output: Callable[[torch.Tensor], torch.Tensor] | None = None,
        per_expert_output: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Forward pass for the grouped experts.

        Args:
            x (torch.Tensor): Input tensor. Shape is [num_tokens, model_dim].
            token_mask (torch.Tensor): Boolean mask indicating valid tokens.
                Shape is [num_tokens].
            weights (torch.Tensor): Routing weights for the selected experts.
                Shape is [num_tokens, num_activated_experts].
            indices (torch.Tensor): Indices of the selected experts.
                Shape is [num_tokens, num_activated_experts].
            post_expert_output: Optional operation applied to dispatched expert
                outputs with shape ``[routed_tokens, expert_dim]`` after the
                down projection and before token combine.
            per_expert_output: Optional operation that differs per expert, applied at the same
                point. It receives the dispatched expert outputs ``[routed_tokens, expert_dim]``,
                grouped by local expert, and the row counts of those groups ``[local_experts]``.
                Packed NVFP4 experts do not support it.

        Returns:
            torch.Tensor: Output tensor after expert computation.
                Shape is [num_tokens, model_dim]
        """
        if per_expert_output is not None and not self._accepts_per_expert_output:
            raise NotImplementedError("per_expert_output is not supported with packed expert weights")
        if self.token_dispatcher is None:
            raise RuntimeError("token_dispatcher is not initialized. Call init_token_dispatcher first.")

        assert not isinstance(x, DTensor)

        assert self.n_routed_experts % self.ep_size == 0, (
            f"Number of experts must be divisible by ep_size (ep_size={self.ep_size})"
        )

        rows, tokens_per_expert, probs = self._dispatch_tokens(x, token_mask, weights, indices)
        after_down = self.config.apply_router_weight_after_down
        has_output_callback = post_expert_output is not None or per_expert_output is not None
        out, router_weight_applied = self._mlp_on_dispatched_rows(
            x, rows, tokens_per_expert, torch.ones_like(probs) if after_down else probs, probs, has_output_callback
        )

        if post_expert_output is not None:
            out = post_expert_output(out)
        if per_expert_output is not None:
            out = _apply_per_expert_output(per_expert_output, out, tokens_per_expert)

        if after_down and not router_weight_applied:
            # HybridEP/DeepEP combine expects the expert activation dtype. Keep
            # the multiply in fp32, then cast each routed expert output back.
            # Chunked custom-autograd path: saves the raw inputs only, instead
            # of the full-size fp32 intermediates autograd would keep alive.
            out = _apply_router_weight_fp32(out, probs, rows.dtype)

        return self.token_dispatcher.token_unpermutation(out)

    def _mlp_on_dispatched_rows(
        self,
        x: torch.Tensor,
        rows: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        activation_probs: torch.Tensor,
        probs: torch.Tensor,
        has_output_callback: bool,
    ) -> tuple[torch.Tensor, bool]:
        """Run the dispatched rows through unquantized experts that have no adapter.

        Bias-free experts use whole grouped GEMMs (small row chunks introduce expensive gradient copies and
        redundant activation recomputation); biased experts above ``_EXPERT_MLP_CHUNK_BYTES`` keep the bounded
        MLP recomputation of ``_checkpointed_chunked_expert_mlp``.

        Args:
            x: Tensor of shape [local_tokens, hidden], the activations before dispatch.
            rows: Tensor of shape [routed_tokens, hidden], the dispatched activations grouped contiguously by
                local expert.
            tokens_per_expert: Integer tensor of shape [local_experts] with the row count of each group.
            activation_probs: Tensor of shape [routed_tokens, 1] that the activation multiplies in: the routing
                probabilities, or ones when the router weight is applied after the down projection.
            probs: Tensor of shape [routed_tokens, 1] with the routing probabilities.
            has_output_callback: Whether a callback reads the expert outputs before the router weight.

        Returns:
            Expert outputs of shape [routed_tokens, hidden], and whether the after-down router weight is already
            applied to them.
        """
        # Cast expert weights to the activation dtype so that fp32-stored parameters (e.g. under fp32 master
        # weights) still work with torch._grouped_mm, which requires matching dtypes.
        gate_and_up_projs = self.gate_and_up_projs.to_local().to(rows.dtype)
        down_projs = self.down_projs.to_local().to(rows.dtype)
        bias_probs = None if self.config.apply_router_weight_after_down else probs

        if not self._has_dispatched_rows(rows, tokens_per_expert):
            # Preserve the dispatch autograd edge even when this rank receives no
            # tokens: its backward must still participate in EP communication.
            out = torch.matmul(rows, gate_and_up_projs[0])
            if self.expert_bias:
                out = _apply_bias(out, self.gate_up_proj_bias.to_local(), tokens_per_expert)
            out = torch.matmul(self.expert_activation(out, activation_probs), down_projs[0])
            if self.expert_bias:
                out = _apply_bias(out, self.down_proj_bias.to_local(), tokens_per_expert, bias_probs)
            return out, False

        tokens_per_expert_gpu = tokens_per_expert.to(device=rows.device, non_blocking=True)
        if not self.expert_bias:
            # moe_tail skips the down projection's GEMM in a recompute whose combine is cached — sound
            # only while nothing reads that output. A post-expert callback does, and would save an
            # uninitialised tensor for its own backward, so it keeps the GEMM (review of #4395).
            out = _torch_mm_experts_fwd(
                rows,
                gate_and_up_projs,
                down_projs,
                tokens_per_expert_gpu,
                activation_probs,
                self.expert_activation,
                use_mxfp8=self.use_mxfp8,
                defer_down_proj=self.dispatcher_recompute_cache == "moe_tail" and not has_output_callback,
            )
            return out, False

        gate_up_output_bytes = rows.shape[0] * gate_and_up_projs.shape[-1] * rows.element_size()
        if not self.use_mxfp8 and gate_up_output_bytes > _EXPERT_MLP_CHUNK_BYTES:
            applies_router_weight = self.config.apply_router_weight_after_down and not has_output_callback
            out = _checkpointed_chunked_expert_mlp(
                rows,
                gate_and_up_projs,
                down_projs,
                self.gate_up_proj_bias.to_local(),
                self.down_proj_bias.to_local(),
                tokens_per_expert_gpu,
                activation_probs if has_output_callback else probs,
                self.expert_activation,
                applies_router_weight,
            )
            return out, applies_router_weight

        # torch._grouped_mm has no bias argument: add the biases after each grouped GEMM. With MXFP8 the
        # wrapper clamps its quantizer input (see select_grouped_mm), so a bias-shifted value cannot overflow
        # the e8m0 block scale. Selective checkpointing can cache the GEMM outputs: the adds do not mutate them.
        offs = tokens_per_expert_gpu.cumsum(dim=0).to(torch.int32)
        grouped_mm = select_grouped_mm(self.use_mxfp8)
        out = grouped_mm(rows, gate_and_up_projs, offs)
        out = _apply_bias(out, self.gate_up_proj_bias.to_local(), tokens_per_expert)
        out = grouped_mm(self.expert_activation(out, activation_probs), down_projs, offs)
        return _apply_bias(out, self.down_proj_bias.to_local(), tokens_per_expert, bias_probs), False

    def _generic_mlp_on_dispatched_rows(
        self,
        x: torch.Tensor,
        rows: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        activation_probs: torch.Tensor,
        probs: torch.Tensor,
        has_output_callback: bool,
    ) -> tuple[torch.Tensor, bool]:
        """Run the dispatched rows through the projection hooks: the ``_mlp_on_dispatched_rows`` of every other class.

        The arguments and the result are those of ``_mlp_on_dispatched_rows``; the router weight is never applied
        here.
        """
        if self._has_dispatched_rows(rows, tokens_per_expert):
            offs = tokens_per_expert.to(device=rows.device, non_blocking=True).cumsum(dim=0).to(torch.int32)
            out = self._mlp_on_grouped_rows(
                rows, tokens_per_expert, offs, activation_probs, probs, self.expert_activation
            )
        else:
            # Preserve the dispatch backward edge on empty receiving ranks.
            placeholder = rows if self._empty_rank_runs_dispatched_rows else x[0] * 0
            out = self._apply_projection_on_empty_rank(placeholder, "gate_and_up_projs")
            out = self._apply_projection_on_empty_rank(self.expert_activation(out, activation_probs), "down_projs")
        return out, False

    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02) -> None:
        self.apply(partial(_init_weights, buffer_device=buffer_device, init_std=init_std))


class _DownProjGroupedMM(torch.autograd.Function):
    """``torch._grouped_mm`` for the expert down projection whose forward is skipped in a checkpoint recompute.

    Under ``BackendConfig.dispatcher_recompute_cache="moe_tail"`` the HybridEP combine that consumes this output
    is served from the forward's cache during the backward recompute, so no op reads the recomputed
    down-projection values: the forward then only allocates the output and records the node. The backward is
    the grouped-GEMM derivative PyTorch applies itself (dgrad = grad x W^T, wgrad = X^T x grad, both grouped by
    ``offs``), so the gradients match the plain path bit for bit, and the saved tensors are the same three as
    the native node, which keeps the checkpoint's saved-tensor stream identical in forward and recompute.
    ``torch._grouped_mm`` has no autocast rule, and neither has this node: dtypes are used as given and a mix is
    rejected by the op, under autocast or not. The recompute-only allocation is kept out of selective
    checkpointing's op-stream accounting (``apply_ac`` registers ``aten.new_empty.default`` in
    ``SAC_IGNORED_OPS`` when the cache is in use); the caller keeps the GEMM when a post-expert callback reads
    the output.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, w, offs)
        if hybridep_combine_output_cached():
            return x.new_empty((x.shape[0], w.shape[-1]))
        return torch._grouped_mm(x, w, offs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        x, w, offs = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        grad_x = torch._grouped_mm(grad_output, w.transpose(-2, -1), offs) if ctx.needs_input_grad[0] else None
        grad_w = torch._grouped_mm(x.t(), grad_output, offs) if ctx.needs_input_grad[1] else None
        return grad_x, grad_w, None


def _torch_mm_experts_fwd(
    hidden_states,
    gate_and_up_projs,
    down_projs,
    tokens_per_expert,
    permuted_probs,
    activation_fn,
    use_mxfp8=False,
    defer_down_proj=False,
):
    # torchao's MXFP8 quantizer (mx_tensor.to_mx) strictly asserts is_contiguous() on each
    # operand it quantizes, unlike torch._grouped_mm. select_grouped_mm returns a wrapper
    # that makes A contiguous and relays out B (so its transpose is contiguous, the layout
    # torchao wants); when mxfp8 is off it returns plain torch._grouped_mm (byte-identical).
    offs = tokens_per_expert.cumsum(dim=0).to(torch.int32)
    grouped_mm = select_grouped_mm(use_mxfp8)
    output1 = grouped_mm(hidden_states, gate_and_up_projs, offs)
    output1 = activation_fn(output1, permuted_probs)
    if defer_down_proj and not use_mxfp8:
        # dispatcher_recompute_cache="moe_tail": the GEMM is skipped in a recompute whose combine is cached.
        output2 = _DownProjGroupedMM.apply(output1, down_projs, offs)
    else:
        output2 = grouped_mm(output1, down_projs, offs)
    return output2


_TE_EXPERT_PARAMETER = re.compile(r"(weight|bias)(\d+)")


def _global_expert_name(name: str, first_expert: int) -> str:
    """Shift the expert index in a ``GroupedLinear`` parameter name from local to global.

    Args:
        name: An attribute name. ``weight{i}`` and ``bias{i}`` with ``i < first_expert`` are TE's names for the
            parameters of local expert ``i``.
        first_expert: Global index of the module's first expert.

    Returns:
        ``weight{first_expert + i}`` or ``bias{first_expert + i}`` for such a name; any other name unchanged.
    """
    match = _TE_EXPERT_PARAMETER.fullmatch(name)
    if match is None or int(match[2]) >= first_expert:
        return name
    return f"{match[1]}{first_expert + int(match[2])}"


class _ExpertGroupedLinear(GroupedLinear):
    """``GroupedLinear`` whose expert parameters are named by their global expert index.

    TE registers the parameters of GEMM ``i`` as ``weight{i}`` and ``bias{i}`` and reads them back under those
    names. With expert parallelism every rank would hold a ``weight0``, each for a different expert, and state
    that is kept per parameter name, such as the optimizer state in a checkpoint, would collide between ranks.
    Here they are registered as ``weight{first_expert + i}``, so their names are unique across expert-parallel
    ranks, and the names TE uses resolve to them.
    """

    def __init__(self, *args: Any, first_expert: int, **kwargs: Any) -> None:
        """
        Args:
            *args: ``GroupedLinear`` arguments.
            first_expert: Global index of the expert computed by GEMM 0: 0, or at least the number of GEMMs, so
                that the registered names of this module never read as TE's local names.
            **kwargs: ``GroupedLinear`` arguments.
        """
        self.first_expert = first_expert  # TE registers the parameters in its __init__.
        super().__init__(*args, **kwargs)

    def register_parameter(self, name: str, param: nn.Parameter | None, **kwargs: Any) -> None:
        super().register_parameter(_global_expert_name(name, self.first_expert), param, **kwargs)

    def __getattr__(self, name: str) -> torch.Tensor | nn.Module:
        return super().__getattr__(_global_expert_name(name, self.first_expert))


class GroupedExpertsTE(nn.Module):
    """
    MoE experts using TE's GroupedLinear module directly.

    Uses TE's native GroupedLinear for computation, providing:
    - Optimized grouped GEMM kernels from TE

    For expert parallelism, each rank creates GroupedLinear with
    num_local_experts = n_routed_experts / ep_size.

    Attributes:
        n_routed_experts (int): Total number of experts in the model.
        gate_up_linear (GroupedLinear): Combined gate and up projection.
        down_linear (GroupedLinear): Down projection.
    """

    def __init__(
        self,
        config: MoEConfig,
        backend: Optional["BackendConfig"] = None,
        dispatcher_backend: str = "deepep",
        dispatcher_num_sms: int = 20,
        dispatcher_share_token_dispatcher: bool = True,
        dispatcher_async_dispatch: bool = False,
    ):
        """
        Initialize the GroupedExpertsTEGroupedLinear module.

        Args:
            config: MoE configuration containing expert parameters.
            backend: Backend configuration; reads ``benchmark_static_routing``
                (cache the per-microbatch split list under forced-balanced routing),
                ``te_grouped_tensor`` (prefer TE native grouped-tensor GEMMs) and
                ``dispatcher_equal_token_counts`` (passed to the HybridEP dispatcher).
            dispatcher_backend: Backend for the flex token dispatcher ("deepep" or "hybridep").
            dispatcher_num_sms: Number of SMs to use for the dispatcher backend.
            dispatcher_share_token_dispatcher: Whether to share a flex dispatcher communication manager across layers.
            dispatcher_async_dispatch: Whether DeepEP/UCCL-EP dispatch should run asynchronously.

        Raises:
            ValueError: If ``te_grouped_tensor`` is requested with Transformer Engine older than 2.19.0, or if
                ``dispatcher_capacity_factor`` is set, which these experts cannot use.
        """
        from nemo_automodel.components.models.common.utils import _patch_te_modules

        _patch_te_modules()

        super().__init__()

        # TE grouped experts are never DTensor-wrapped on the EP axis, so their
        # grads differ per EP rank without their mesh saying so. Grad clipping
        # and EP grad scaling identify these params structurally through this
        # marker (see training/utils.py) instead of matching parameter names.
        self._nemo_ep_local_expert_params = True

        self.config = config
        self.num_local_experts = config.n_routed_experts
        self.expert_bias = config.expert_bias
        self.dim = config.dim
        self.moe_inter_dim = config.moe_inter_dim
        self.is_gated = is_gated_activation(config.expert_activation)
        # Benchmark-only (BackendConfig.benchmark_static_routing, validated there): the
        # per-microbatch tokens_per_expert.tolist() host sync is replaced by a cached
        # first-microbatch copy, since forced-balanced routing makes it constant.
        self.static_routing = backend is not None and backend.benchmark_static_routing
        self._static_m_splits: list | None = None
        if backend is not None and backend.compile_router_weight:
            _compile_router_weight_cores()
        self.nccl_ep = backend.nccl_ep if backend is not None else NcclEpConfig()
        self.use_grouped_tensor = backend is not None and backend.te_grouped_tensor
        if self.use_grouped_tensor and not is_te_min_version("2.19.0"):
            raise ValueError("te_grouped_tensor=True requires Transformer Engine 2.19.0 or newer.")
        # Set when NVFP4 is enabled; caps the experts per rank.
        self.te_nvfp4 = backend.te_nvfp4 if backend is not None else None
        self.dispatcher_backend = dispatcher_backend
        self.dispatcher_num_sms = dispatcher_num_sms
        self.dispatcher_share_token_dispatcher = dispatcher_share_token_dispatcher
        self.dispatcher_async_dispatch = dispatcher_async_dispatch
        self.dispatcher_hybridep_permute_fusion = (
            backend.dispatcher_hybridep_permute_fusion if backend is not None else False
        )
        self.dispatcher_hybridep_compact_routing = (
            backend.dispatcher_hybridep_compact_routing if backend is not None else False
        )
        self.dispatcher_hybridep_num_sms_preprocessing = (
            backend.dispatcher_hybridep_num_sms_preprocessing if backend is not None else None
        )
        self.dispatcher_hybridep_num_blocks_permute = (
            backend.dispatcher_hybridep_num_blocks_permute if backend is not None else None
        )
        self.dispatcher_hybridep_num_blocks_unpermute = (
            backend.dispatcher_hybridep_num_blocks_unpermute if backend is not None else None
        )
        # BackendConfig.dispatcher_equal_token_counts (HybridEP only): every EP rank dispatches the same row
        # count, so the dispatcher derives its pad size locally instead of all-reducing it on every dispatch.
        self.dispatcher_equal_token_counts = backend.dispatcher_equal_token_counts if backend is not None else False
        if backend is not None and backend.dispatcher_capacity_factor is not None:
            # Capacity mode pads the dispatched buffer past the routed rows while tokens_per_expert counts only
            # those rows. TE's GroupedLinear needs split sizes that cover every input row and reads them on the
            # host, so the factor would neither run nor remove a sync here.
            raise ValueError(
                "dispatcher_capacity_factor is not supported by the TE grouped experts "
                f"(experts={backend.experts!r} with dispatcher={backend.dispatcher!r}); use experts='torch_mm' "
                "or leave it at None."
            )
        self.dispatcher_hybridep_max_tokens_per_rank = (
            backend.dispatcher_hybridep_max_tokens_per_rank if backend is not None else None
        )

        # BackendConfig.dispatcher_recompute_cache: the HybridEP combine output of a checkpoint forward is served
        # in the recompute ("combine"); "moe_tail" is refused by BackendConfig for this backend (no deferred GEMM
        # here). The dispatcher config below carries it, so the requested mode survives this constructor.
        self.dispatcher_recompute_cache = (
            str(getattr(backend, "dispatcher_recompute_cache", "none")) if backend is not None else "none"
        )

        self._init_grouped_layers(self.num_local_experts, first_expert=0)
        self.expert_activation = get_expert_activation_for_deepep(config)
        self._grouped_tensor_signature: tuple["Recipe | None", torch.dtype] | None = None

        self.token_dispatcher = None
        self.ep_mesh = None
        self.moe_mesh = None
        self.ep_rank = 0

    def _init_grouped_layers(self, num_local_experts: int, first_expert: int) -> None:
        """Construct both TE projections and their padding for this EP partition.

        Args:
            num_local_experts: Number of experts held by this rank.
            first_expert: Global index of this rank's first expert; the parameters of local expert ``i`` are
                named ``weight{first_expert + i}`` and ``bias{first_expert + i}``.
        """
        grouped_linear_kwargs = {"use_grouped_tensor": True} if self.use_grouped_tensor else {}
        gate_up_out_features = self.config.moe_inter_dim * 2 if self.is_gated else self.config.moe_inter_dim

        # Create both projections on meta for the current local expert count.
        self.gate_up_linear = _ExpertGroupedLinear(
            first_expert=first_expert,
            num_gemms=num_local_experts,
            in_features=self.config.expert_dim,
            out_features=gate_up_out_features,
            bias=self.expert_bias,
            params_dtype=self.config.dtype,
            device="meta",
            **grouped_linear_kwargs,
        )
        # down_linear: [moe_inter_dim] -> [dim]
        self.down_linear = _ExpertGroupedLinear(
            first_expert=first_expert,
            num_gemms=num_local_experts,
            in_features=self.config.moe_inter_dim,
            out_features=self.config.expert_dim,
            bias=self.expert_bias,
            params_dtype=self.config.dtype,
            device="meta",
            **grouped_linear_kwargs,
        )

        # Recreate padding with the same local expert count after EP repartitioning.
        from transformer_engine.pytorch import Fp8Padding, Fp8Unpadding

        self.fp8_padding = Fp8Padding(num_local_experts)
        self.fp8_unpadding = Fp8Unpadding(num_local_experts)
        self.native_fp8_padding = Fp8Padding(num_local_experts, align_size=128) if self.use_grouped_tensor else None
        self.native_fp8_unpadding = Fp8Unpadding(num_local_experts, align_size=128) if self.use_grouped_tensor else None

    def _get_stacked_weight(self, linear: "GroupedLinear", transpose: bool = False) -> torch.Tensor:
        weights = []
        for i in range(linear.num_gemms):
            w = getattr(linear, f"weight{i}")
            if isinstance(w, DTensor):
                w = w.to_local()
            weights.append(w)
        stacked = torch.stack(weights, dim=0)  # [num_experts, out, in]
        if transpose:
            stacked = stacked.transpose(-1, -2)  # [num_experts, in, out]
        return stacked

    def _get_stacked_bias(self, linear: "GroupedLinear") -> torch.Tensor | None:
        if not linear.use_bias:
            return None
        biases = []
        for i in range(linear.num_gemms):
            b = getattr(linear, f"bias{i}")
            if isinstance(b, DTensor):
                b = b.to_local()
            biases.append(b)
        return torch.stack(biases, dim=0)  # [num_experts, out_features]

    def _set_stacked_weight(self, linear: "GroupedLinear", stacked: torch.Tensor, transpose: bool = False):
        if transpose:
            stacked = stacked.transpose(-1, -2)  # [num_experts, out, in]
        for i in range(linear.num_gemms):
            weight_param = getattr(linear, f"weight{i}")
            if isinstance(weight_param, DTensor):
                weight_param = weight_param.to_local()
            weight_param.data.copy_(stacked[i])

    def _set_stacked_bias(self, linear: "GroupedLinear", stacked: torch.Tensor):
        if not linear.use_bias or stacked is None:
            return
        for i in range(linear.num_gemms):
            bias_param = getattr(linear, f"bias{i}")
            if isinstance(bias_param, DTensor):
                bias_param = bias_param.to_local()
            bias_param.data.copy_(stacked[i])

    def _to_ep_dtensor(self, tensor: torch.Tensor) -> torch.Tensor:
        device_mesh = self.moe_mesh or self.ep_mesh
        dtensor = create_dtensor_from_local(tensor, device_mesh, self.ep_rank if device_mesh is not None else None)
        return dtensor

    def _normalize_moe_mesh(self, moe_mesh: DeviceMesh | None) -> DeviceMesh | None:
        if moe_mesh is None:
            return None
        allowed_dims = ("ep", "ep_shard", "ep_replicate")
        dims = tuple(dim for dim in moe_mesh.mesh_dim_names if dim in allowed_dims)
        if not dims:
            return None
        if dims == tuple(moe_mesh.mesh_dim_names):
            return moe_mesh
        return moe_mesh[dims]

    def set_moe_mesh(self, moe_mesh: DeviceMesh | None) -> None:
        self.moe_mesh = self._normalize_moe_mesh(moe_mesh)

    @property
    def gate_and_up_projs(self) -> torch.Tensor:
        tensor = self._to_ep_dtensor(self._get_stacked_weight(self.gate_up_linear, transpose=True))
        return tensor

    @gate_and_up_projs.setter
    def gate_and_up_projs(self, value: torch.Tensor | None) -> None:
        if value is None:
            return
        if isinstance(value, DTensor):
            value = value.to_local()
        self._set_stacked_weight(self.gate_up_linear, value, transpose=True)
        self._weights_loaded_from_checkpoint = True

    @property
    def down_projs(self) -> torch.Tensor:
        return self._to_ep_dtensor(self._get_stacked_weight(self.down_linear, transpose=True))

    @down_projs.setter
    def down_projs(self, value: torch.Tensor | None) -> None:
        if value is None:
            return
        if isinstance(value, DTensor):
            value = value.to_local()
        self._set_stacked_weight(self.down_linear, value, transpose=True)
        self._weights_loaded_from_checkpoint = True

    @property
    def gate_up_proj_bias(self) -> torch.Tensor | None:
        if not self.expert_bias:
            return None
        bias = self._get_stacked_bias(self.gate_up_linear)
        if bias is None:
            return None
        return self._to_ep_dtensor(bias)

    @gate_up_proj_bias.setter
    def gate_up_proj_bias(self, value: torch.Tensor | None) -> None:
        if not self.expert_bias or value is None:
            return
        if isinstance(value, DTensor):
            value = value.to_local()
        self._set_stacked_bias(self.gate_up_linear, value)

    @property
    def down_proj_bias(self) -> torch.Tensor | None:
        if not self.expert_bias:
            return None
        bias = self._get_stacked_bias(self.down_linear)
        if bias is None:
            return None
        return self._to_ep_dtensor(bias)

    @down_proj_bias.setter
    def down_proj_bias(self, value: torch.Tensor | None) -> None:
        if not self.expert_bias or value is None:
            return
        if isinstance(value, DTensor):
            value = value.to_local()
        self._set_stacked_bias(self.down_linear, value)

    def state_dict(self, *args, destination=None, prefix="", keep_vars=False, **kwargs) -> Dict[str, Any]:
        """
        Return state dict with stacked tensors in DeepEP format.

        Converts TE GroupedLinear's weight{i} parameters to stacked format:
        - gate_and_up_projs: [num_local_experts, dim, moe_inter_dim * 2]
        - down_projs: [num_local_experts, moe_inter_dim, dim]

        When EP is enabled, returns DTensors sharded on dimension 0.
        """
        gate_and_up_weight = self.gate_and_up_projs
        down_weight = self.down_projs

        def _maybe_detach(t: torch.Tensor) -> torch.Tensor:
            if keep_vars:
                return t
            return t.detach()

        state = {
            f"{prefix}gate_and_up_projs": _maybe_detach(gate_and_up_weight),
            f"{prefix}down_projs": _maybe_detach(down_weight),
        }

        if self.expert_bias:
            gate_up_bias = self.gate_up_proj_bias
            down_bias = self.down_proj_bias
            state[f"{prefix}gate_up_proj_bias"] = _maybe_detach(gate_up_bias)
            state[f"{prefix}down_proj_bias"] = _maybe_detach(down_bias)

        if destination is not None:
            if hasattr(destination, "_metadata"):
                destination._metadata[prefix[:-1]] = dict(version=self._version)
            destination.update(state)
            return destination

        return state

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """
        Load state dict with stacked tensors in DeepEP format.

        Converts stacked format to TE GroupedLinear's weight{i} parameters:
        - gate_and_up_projs: [num_local_experts, dim, moe_inter_dim * 2]
        - down_projs: [num_local_experts, moe_inter_dim, dim]
        """
        gate_up_key = f"{prefix}gate_and_up_projs"
        down_key = f"{prefix}down_projs"

        if gate_up_key in state_dict:
            gate_up_weight = state_dict[gate_up_key]
            if isinstance(gate_up_weight, DTensor):
                gate_up_weight = gate_up_weight.to_local()
            self._set_stacked_weight(self.gate_up_linear, gate_up_weight, transpose=True)
            self._weights_loaded_from_checkpoint = True
        else:
            missing_keys.append(gate_up_key)

        if down_key in state_dict:
            down_weight = state_dict[down_key]
            if isinstance(down_weight, DTensor):
                down_weight = down_weight.to_local()
            self._set_stacked_weight(self.down_linear, down_weight, transpose=True)
            self._weights_loaded_from_checkpoint = True
        else:
            missing_keys.append(down_key)

        if self.expert_bias:
            gate_up_bias_key = f"{prefix}gate_up_proj_bias"
            down_bias_key = f"{prefix}down_proj_bias"

            if gate_up_bias_key in state_dict:
                gate_up_bias = state_dict[gate_up_bias_key]
                if isinstance(gate_up_bias, DTensor):
                    gate_up_bias = gate_up_bias.to_local()
                self._set_stacked_bias(self.gate_up_linear, gate_up_bias)
            else:
                missing_keys.append(gate_up_bias_key)

            if down_bias_key in state_dict:
                down_bias = state_dict[down_bias_key]
                if isinstance(down_bias, DTensor):
                    down_bias = down_bias.to_local()
                self._set_stacked_bias(self.down_linear, down_bias)
            else:
                missing_keys.append(down_bias_key)

    def init_token_dispatcher(
        self, ep_mesh: DeviceMesh, moe_mesh: DeviceMesh | None = None, max_num_local_experts: int | None = None
    ) -> None:
        """
        Initialize the token dispatcher for expert parallelism.

        Called by the parallelizer after model initialization.

        Args:
            ep_mesh: Device mesh for expert parallelism.
            moe_mesh: Full MoE mesh, when it differs from ``ep_mesh``.
            max_num_local_experts: Largest per-rank expert count over the MoE layers of this process.
        """
        from nemo_automodel.components.models.common.utils import _patch_te_modules

        _patch_te_modules()

        self.ep_mesh = ep_mesh
        self.ep_rank = ep_mesh.get_local_rank()
        self.ep_size = ep_mesh.size()
        self.set_moe_mesh(moe_mesh if moe_mesh is not None else ep_mesh)

        assert self.config.n_routed_experts % self.ep_size == 0, (
            f"n_routed_experts ({self.config.n_routed_experts}) must be divisible by ep_size ({self.ep_size})"
        )
        self.num_local_experts = self.config.n_routed_experts // self.ep_size
        if self.te_nvfp4 is not None and self.num_local_experts > self.te_nvfp4.max_grouped_tensors:
            raise ValueError(
                f"te_nvfp4 supports at most {self.te_nvfp4.max_grouped_tensors} experts per rank (the limit of "
                f"Transformer Engine's NVFP4 grouped quantization), got {self.num_local_experts}; "
                "use a larger ep_size."
            )
        local_expert_indices_offset = self.ep_rank * self.num_local_experts

        self._init_grouped_layers(self.num_local_experts, first_expert=local_expert_indices_offset)

        token_dispatcher_config = TokenDispatcherConfig(
            moe_router_topk=self.config.n_activated_experts,
            num_moe_experts=self.config.n_routed_experts,
            moe_permute_fusion=True,
            moe_enable_deepep=True,
            moe_flex_dispatcher_backend=self.dispatcher_backend,
            nccl_ep=self.nccl_ep,
            moe_deepep_num_sms=self.dispatcher_num_sms,
            moe_hybridep_num_sms=self.dispatcher_num_sms,
            moe_share_token_dispatcher=self.dispatcher_share_token_dispatcher,
            moe_deepep_async_dispatch=self.dispatcher_async_dispatch,
            moe_hybridep_permute_fusion=self.dispatcher_hybridep_permute_fusion,
            moe_hybridep_compact_routing=self.dispatcher_hybridep_compact_routing,
            moe_hybridep_num_sms_preprocessing=self.dispatcher_hybridep_num_sms_preprocessing,
            moe_hybridep_num_blocks_permute=self.dispatcher_hybridep_num_blocks_permute,
            moe_hybridep_num_blocks_unpermute=self.dispatcher_hybridep_num_blocks_unpermute,
            moe_hybridep_equal_token_counts=self.dispatcher_equal_token_counts,
            moe_hybridep_max_tokens_per_rank=self.dispatcher_hybridep_max_tokens_per_rank,
            moe_hybridep_recompute_cache=self.dispatcher_recompute_cache,
            moe_benchmark_static_routing=self.static_routing,
        )

        local_expert_indices = [local_expert_indices_offset + i for i in range(self.num_local_experts)]

        self.token_dispatcher = MoEFlexTokenDispatcher(
            num_local_experts=self.num_local_experts,
            local_expert_indices=local_expert_indices,
            config=token_dispatcher_config,
            ep_group=ep_mesh.get_group(),
            hidden_dim=self.config.expert_dim,
            max_num_local_experts=max_num_local_experts,
        )

    def get_pipeline_runtime_initializers(self) -> tuple[HybridEPPipelineRuntimeInitializer, ...]:
        """Return dispatcher-owned resources that must be ready before a PP step.

        Returns:
            HybridEP runtime initializers supplied by this expert module's token dispatcher.
        """
        if self.token_dispatcher is None:
            return ()
        return self.token_dispatcher.get_pipeline_runtime_initializers(
            hidden_dim=self.config.expert_dim,
            dtype=_HYBRID_EP_WARMUP_DTYPE,
        )

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        post_expert_output: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Forward pass using TE's GroupedLinear with native FP8 support.

        Args:
            x: CUDA tensor of shape [tokens, hidden], local to this EP rank.
            token_mask: Boolean tensor of shape [tokens] marking valid tokens.
            weights: Tensor of shape [tokens, top_k] with routing probabilities.
            indices: Integer tensor of shape [tokens, top_k] with global expert IDs.
            post_expert_output: Optional operation applied to dispatched expert
                outputs with shape ``[routed_tokens, expert_dim]`` after the
                down projection and before token combine.

        Returns:
            Tensor of shape [tokens, hidden], local to this EP rank.
        """
        assert not isinstance(x, DTensor), "Input should not be a DTensor"
        assert self.config.n_routed_experts % self.ep_size == 0, (
            f"Number of experts must be divisible by ep_size (ep_size={self.ep_size})"
        )

        indices = indices.masked_fill(~token_mask.unsqueeze(-1), -1)

        (permuted_local_hidden_states, tokens_per_expert, permuted_probs) = self.token_dispatcher.token_permutation2(
            hidden_states=x,
            num_local_tokens=x.size(0),
            token_probs=weights,
            token_indices=indices,
        )
        # Dispatcher autograd couples its outputs even when routing weights are frozen.
        # Preserve the router's gradient requirement before the expert activation.
        if not weights.requires_grad:
            permuted_probs = permuted_probs.detach()
        permuted_probs = permuted_probs.unsqueeze(-1)
        # With apply_router_weight_after_down the expert MLP runs unweighted and the
        # router weight scales its output after the down projection and
        # post_expert_output, in fp32, as GroupedExpertsDeepEP does. router_probs keeps
        # the unpadded [routed_tokens, 1] weights for that multiply.
        router_probs = permuted_probs
        compute_dtype = permuted_local_hidden_states.dtype
        if self.config.apply_router_weight_after_down:
            permuted_probs = torch.ones_like(permuted_probs)

        m_splits = _resolve_m_splits(tokens_per_expert, self.static_routing, self._static_m_splits)
        if self.static_routing and self._static_m_splits is None:
            self._static_m_splits = m_splits

        from transformer_engine.pytorch.quantization import FP8GlobalStateManager

        fp8_active = FP8GlobalStateManager.is_fp8_enabled()
        recipe = FP8GlobalStateManager.get_fp8_recipe() if fp8_active else None
        if self.use_grouped_tensor:
            from transformer_engine.pytorch.module.grouped_linear import is_module_grouped_tensor_path_supported

            dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
            signature = (recipe, dtype)
            if signature != self._grouped_tensor_signature:
                if not is_module_grouped_tensor_path_supported(recipe, dtype):
                    raise ValueError(
                        f"te_grouped_tensor=True does not support {recipe!r} with {dtype} on this device. "
                        "Set te_grouped_tensor=False to use the legacy TE path."
                    )
                self._grouped_tensor_signature = signature
        actual_m_splits = None
        unpadding = self.fp8_unpadding
        if recipe is not None:
            actual_m_splits = m_splits
            padding = self.fp8_padding
            if self.use_grouped_tensor and (recipe.mxfp8() or recipe.float8_block_scaling()):
                # Native MXFP8 and FP8 block scaling require 128-row segments;
                # the legacy MXFP8 padding defaults to 32. Keep separate modules
                # so external autocast recipe changes do not cache this alignment
                # into the legacy/current-scaling path.
                assert self.native_fp8_padding is not None and self.native_fp8_unpadding is not None
                padding = self.native_fp8_padding
                unpadding = self.native_fp8_unpadding
            permuted_local_hidden_states, m_splits = padding(permuted_local_hidden_states, m_splits)
            permuted_probs, _ = padding(permuted_probs, actual_m_splits)

        if sum(m_splits) > 0:
            # The native grouped-tensor API consumes device-side int64 split sizes.
            # Keep the host list for padding, unpadding, and the legacy TE path.
            grouped_m_splits = (
                torch.tensor(m_splits, device=permuted_local_hidden_states.device, dtype=torch.int64)
                if self.use_grouped_tensor
                else m_splits
            )
            # No FSDP mixed-precision wrapper casts EP-local experts when ep_shard is 1, so
            # FP32 master weights meet BF16 dispatched tokens here. TE accepts parameters
            # in another dtype only under torch.autocast, which casts them per GEMM like
            # GroupedExpertsDeepEP's ``.to(compute_dtype)``. An outer autocast already does.
            cast_weights = (
                torch.autocast("cuda", dtype=compute_dtype)
                if next(self.gate_up_linear.parameters()).dtype != compute_dtype
                and not torch.is_autocast_enabled("cuda")
                else nullcontext()
            )
            with cast_weights:
                output1 = self.gate_up_linear(permuted_local_hidden_states, grouped_m_splits)
            output1 = self.expert_activation(output1, permuted_probs)
            with cast_weights:
                output2 = self.down_linear(output1, grouped_m_splits)
            # The down-projection bias must be weighted by the per-token routing probability
            # (permuted_probs), matching GroupedExperts ("expert_out + down_bias * w") and
            # GroupedExpertsDeepEP ("_apply_bias(output2, down_bias, ..., permuted_probs)").
            # TE's GroupedLinear adds the down bias UNWEIGHTED inside the GEMM, so each of the
            # top-k expert contributions carries a full prob-independent bias that is then
            # summed in the combine step, producing a large systematic offset (e.g. gpt-oss-20b
            # step-0 loss ~8.2 vs the correct ~4.5). Add the missing (prob - 1) * down_bias term
            # so the net down-bias contribution becomes prob * down_bias. After-down weighting
            # scales the biased output below, giving (expert_out + down_bias) * prob.
            if self.expert_bias and not self.config.apply_router_weight_after_down:
                down_bias = self._get_stacked_bias(self.down_linear)
                if down_bias is not None:
                    splits_t = torch.as_tensor(m_splits, device=output2.device)
                    output2 = _apply_bias(output2, down_bias, splits_t, permuted_probs - 1.0)
        else:
            # Handle edge case: no tokens routed to local experts
            # Perform dummy computation for gradient flow.  Touching only
            # ``weight0`` leaves every other local expert with ``grad=None``;
            # that skips momentum decay, decoupled weight decay, and its
            # optimizer step.  Grouped GEMM instead produces explicit zero
            # gradients for all experts, so attach a zero-valued dependency to
            # every local GroupedLinear parameter.  Indexing one element is
            # sufficient for autograd to materialize the full zero gradient
            # without reducing over the (potentially very large) weight.
            def to_local(tensor):
                if isinstance(tensor, DTensor):
                    return tensor.to_local()
                else:
                    return tensor

            # Empty dispatched rows retain the collective backward edge and also
            # work when the local input itself has zero rows. Cast like the TE path
            # above: FP32 master weights meet BF16 tokens here too.
            output1 = torch.matmul(permuted_local_hidden_states, to_local(self.gate_up_linear.weight0).to(x.dtype).T)
            output1_ = self.expert_activation(output1, permuted_probs)
            output2 = torch.matmul(output1_, to_local(self.down_linear.weight0).to(x.dtype).T)
            all_expert_dependency = output2.new_zeros(())
            for grouped_linear in (self.gate_up_linear, self.down_linear):
                for parameter in grouped_linear.parameters():
                    local_parameter = to_local(parameter)
                    if local_parameter.numel() > 0:
                        all_expert_dependency = (
                            all_expert_dependency + local_parameter.reshape(-1)[0].to(output2.dtype) * 0
                        )
            output2 = output2 + all_expert_dependency

        if fp8_active and actual_m_splits is not None:
            output2 = unpadding(output2, actual_m_splits)

        if post_expert_output is not None:
            output2 = post_expert_output(output2)
        if self.config.apply_router_weight_after_down:
            output2 = _apply_router_weight_fp32(output2, router_probs, compute_dtype)

        y = self.token_dispatcher.token_unpermutation(output2)
        return y

    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02) -> None:
        """Initialize weights using reset_parameters()"""
        self.gate_up_linear.reset_parameters()
        self.down_linear.reset_parameters()


@dataclass(frozen=True)
class ExpertClasses:
    """The classes ``MoE`` builds the routed experts of one layer from, one per backend.

    The default set, ``UNQUANTIZED_EXPERTS``, holds the weights as parameters in the model dtype (for example
    BF16).
    """

    local: type[GroupedExperts]
    """Torch experts without DeepEP-style dispatch."""
    deepep: type[GroupedExpertsDeepEP]
    """Torch experts dispatched by DeepEP, HybridEP, UCCL-EP or NCCL-EP."""
    te: type[GroupedExpertsTE]
    """Transformer Engine experts."""


UNQUANTIZED_EXPERTS = ExpertClasses(local=GroupedExperts, deepep=GroupedExpertsDeepEP, te=GroupedExpertsTE)


def _init_weights(module, buffer_device: torch.device, init_std: float = 0.02):
    # mxfp4- / nvfp4-resident experts hold packed base weights (no gate_and_up_projs /
    # down_projs); those are filled from the checkpoint, nothing to init here.
    if getattr(module, "_mxfp4_resident", False) or getattr(module, "_nvfp4_resident", False):
        return

    with torch.device(buffer_device):
        if isinstance(module, (GroupedExperts, GroupedExpertsDeepEP)):
            _to_local(module.gate_and_up_projs).normal_(mean=0.0, std=init_std)
            _to_local(module.down_projs).normal_(mean=0.0, std=init_std)
            if module.expert_bias:
                _to_local(module.gate_up_proj_bias).zero_()
                _to_local(module.down_proj_bias).zero_()
        elif isinstance(module, GroupedExpertsTE):
            module.init_weights(buffer_device, init_std)
