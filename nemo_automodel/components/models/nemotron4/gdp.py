# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gated delta product (GDP) sequence mixer of Nemotron 4.

Each head keeps a state matrix ``S`` of shape [key_dim, value_dim]. Every token decays the state once by
``exp(g)``, applies ``num_householder`` delta-rule updates ``S += k (beta * (v - S^T k))^T`` with its own keys and
values, and then reads ``S^T q``. Keys and queries are L2-normalized and the query is scaled by ``key_dim ** -0.5``.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from nemo_automodel.components.models.common import BackendConfig, initialize_linear_module
from nemo_automodel.components.models.nemotron4.config import Nemotron4TextConfig
from nemo_automodel.components.models.nemotron4.cp import (
    Nemotron4CPContext,
    heads_to_sequence,
    left_halo,
    sequence_to_heads,
)
from nemo_automodel.components.models.nemotron4.regions import causal_taps_silu_region, gated_group_norm_region
from nemo_automodel.shared.import_utils import safe_import_from

_L2_EPS = 1e-6
# Largest amount of state the token loop may keep for a backward pass, per GDP layer.
_LOOP_AUTOGRAD_LIMIT_BYTES = 8 * 2**30


@dataclass(frozen=True)
class Nemotron4PackedRows:
    """Layout of rows that pack several documents, built once per forward and shared by every block.

    Attributes:
        offsets: Int32 tensor of shape [segments + 1]: the boundaries of the documents and of the padding runs
            between and after them, over the flattened [batch * sequence] tokens. A segment may be empty.
        position: Int64 tensor of shape [batch, sequence]: the index of every token inside its segment.
        cp: Place of this process in the context-parallel group, or None on one device. With it ``offsets`` and
            ``position`` describe the whole rows, of which this rank holds one contiguous slice of tokens.
    """

    offsets: torch.Tensor
    position: torch.Tensor
    cp: Nemotron4CPContext | None = None

    def local_position(self, history: int) -> torch.Tensor:
        """Return the index inside its segment of this rank's tokens and of the tokens just before them.

        Args:
            history: Number of tokens before this rank's first token to include.

        Returns:
            Int64 tensor of shape [batch, history + local_sequence]; zeros where a row has no token before.
        """
        local = self.position.shape[1] // self.cp.size
        start = self.cp.rank * local
        return F.pad(self.position, (history, 0))[:, start : start + history + local]

    @classmethod
    def from_lengths(
        cls, seq_lens: torch.Tensor, seq_lens_padded: torch.Tensor | None, sequence: int
    ) -> tuple[Nemotron4PackedRows, torch.Tensor]:
        """Lay out the rows described by the length metadata of the THD loader.

        Document ``j`` of a row starts where the spans of the documents before it end and holds ``seq_lens[j]``
        tokens; the rest of its span and the row after the last span are padding. The layout has two segments
        per length slot whatever the slot holds, so it is built on the device without a host synchronization.

        Args:
            seq_lens: Integer tensor of shape [batch, max_documents] with the document lengths; negative values
                fill the unused slots of a row.
            seq_lens_padded: Optional integer tensor of the same shape with the span of every document in its
                row, at least the document's length; None means the documents follow each other directly.
            sequence: Tokens per row.

        Returns:
            The layout, and a boolean tensor of shape [batch, sequence] that is true for document tokens.
        """
        lengths = seq_lens.clamp_min(0)
        spans = lengths if seq_lens_padded is None else seq_lens_padded.clamp_min(0)
        # Checked on the device, without a host synchronization.
        torch._assert_async(
            # Every span is bounded on its own as well: a sum of huge spans wraps around.
            (spans >= lengths).all() & (spans <= sequence).all() & (spans.sum(dim=-1) <= sequence).all(),
            "Nemotron 4 packed rows need seq_lens <= seq_lens_padded and spans that fit the row",
        )
        starts = spans.cumsum(dim=-1) - spans
        row_starts = torch.arange(seq_lens.shape[0], device=seq_lens.device).unsqueeze(-1) * sequence
        # Start and end of every document, row after row; the gaps between them are the padding runs.
        bounds = torch.stack((starts, starts + lengths), dim=-1).flatten(1) + row_starts
        total = seq_lens.shape[0] * sequence
        offsets = F.pad(bounds.flatten(), (0, 1), value=total)
        token = torch.arange(total, device=seq_lens.device)
        # Number of boundaries at or before each token, at least one; the last of them starts the token's segment.
        segment = torch.bucketize(token, offsets[:-1], right=True)
        position = (token - offsets[segment - 1]).view(-1, sequence)
        # Boundaries alternate between a document's start and its end: an odd count is inside a document.
        valid = (segment % 2 == 1).view(-1, sequence)
        return cls(offsets.to(torch.int32), position), valid


def _l2_normalize(x: torch.Tensor) -> torch.Tensor:
    """Scale the vectors along the last axis to unit length.

    Args:
        x: Tensor of shape [..., channels], with arbitrary leading dimensions.

    Returns:
        Tensor with the shape and dtype of ``x``.
    """
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + _L2_EPS)


def gated_delta_product_loop(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the GDP recurrence one token at a time in FP32.

    This is the numerical reference of the kernel backends and the only backend that runs in FP32 or on CPU.
    Autograd keeps every intermediate state, ``(num_householder + 1) * batch * sequence * heads * key_dim *
    value_dim`` FP32 values, so with gradients enabled it is limited to ``_LOOP_AUTOGRAD_LIMIT_BYTES``.

    Args:
        query: Tensor of shape [batch, sequence, heads, key_dim].
        key: Tensor of shape [batch, sequence * num_householder, heads, key_dim]; the updates of one token are
            consecutive along axis 1.
        value: Tensor of shape [batch, sequence * num_householder, heads, value_dim], laid out like ``key``.
        log_decay: Tensor of shape [batch, sequence, heads]; the log of each token's state decay (``g <= 0``).
        beta: Tensor of shape [batch, sequence * num_householder, heads]; the update gates, laid out like ``key``.
        offsets: Optional integer tensor of shape [segments + 1] with the segment boundaries of packed rows over
            the flattened [batch * sequence] tokens; the state starts from zero at every boundary.

    Returns:
        Tensor of shape [batch, sequence, heads, value_dim] in the dtype of ``query``.

    Raises:
        RuntimeError: If gradients are enabled and the retained states would exceed the limit.
    """
    batch, sequence, heads, key_dim = query.shape
    num_householder = key.shape[1] // sequence
    retained = 4 * (num_householder + 1) * batch * sequence * heads * key_dim * value.shape[-1]
    if torch.is_grad_enabled() and query.requires_grad and retained > _LOOP_AUTOGRAD_LIMIT_BYTES:
        raise RuntimeError(
            f"gated_delta_product='torch' would keep {retained / 2**30:.1f} GiB of FP32 states per GDP layer for "
            f"the backward pass of {batch} x {sequence} tokens; train with gated_delta_product='cudnn' or 'fla'"
        )
    query_fp32 = _l2_normalize(query.transpose(1, 2).float()) / (key_dim**0.5)
    key_fp32 = _l2_normalize(key.transpose(1, 2).float())
    value_fp32 = value.transpose(1, 2).float()
    beta_fp32 = beta.transpose(1, 2).float()
    decay = log_decay.transpose(1, 2).float().exp()
    starts = None
    if offsets is not None:
        starts = torch.zeros(batch * sequence + 1, dtype=torch.bool, device=query.device)
        starts = starts.index_fill(0, offsets.long(), True)[:-1].view(batch, sequence)
    state = value_fp32.new_zeros(batch, heads, key_dim, value.shape[-1])
    outputs = []
    for token in range(sequence):
        if starts is not None:
            # The first token of a segment starts from an empty state, whatever the state before it holds
            # (a product with zero would carry a non-finite state over).
            state = state.masked_fill(starts[:, token, None, None, None], 0.0)
        state = state * decay[:, :, token, None, None]
        for update in range(token * num_householder, (token + 1) * num_householder):
            key_t = key_fp32[:, :, update]
            delta = (value_fp32[:, :, update] - (state * key_t.unsqueeze(-1)).sum(dim=-2)) * beta_fp32[
                :, :, update
            ].unsqueeze(-1)
            state = state + key_t.unsqueeze(-1) * delta.unsqueeze(-2)
        outputs.append((state * query_fp32[:, :, token].unsqueeze(-1)).sum(dim=-2))
    return torch.stack(outputs, dim=1).to(query.dtype)


def _require_bf16(backend: str, query: torch.Tensor) -> None:
    """Reject a compute dtype the BF16-only GDP kernels do not take.

    Args:
        backend: Name of the kernel backend, for the message.
        query: Tensor of shape [batch, sequence, heads, key_dim].

    Raises:
        TypeError: If ``query`` is not BF16.
    """
    if query.dtype != torch.bfloat16:
        raise TypeError(
            f"gated_delta_product={backend!r} runs in bfloat16 only, got {query.dtype}; use "
            "gated_delta_product='torch' for another compute dtype"
        )


def _gated_delta_product_fla(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the GDP recurrence through the chunked Triton kernel of flash-linear-attention.

    Args:
        query: BF16 CUDA tensor of shape [batch, sequence, heads, key_dim].
        key: BF16 CUDA tensor of shape [batch, sequence * num_householder, heads, key_dim].
        value: BF16 CUDA tensor of shape [batch, sequence * num_householder, heads, value_dim].
        log_decay: FP32 CUDA tensor of shape [batch, sequence, heads].
        beta: BF16 CUDA tensor of shape [batch, sequence * num_householder, heads].
        offsets: Optional integer tensor of shape [segments + 1] with the segment boundaries of packed rows over
            the flattened [batch * sequence] tokens. The kernel reads them on the host.

    Returns:
        Tensor of shape [batch, sequence, heads, value_dim] in the dtype of ``query``.

    Raises:
        ImportError: If flash-linear-attention does not provide ``chunk_gated_delta_product``.
        TypeError: If ``query`` is not BF16.
    """
    available, chunk_gated_delta_product = safe_import_from("fla.ops.gated_delta_product", "chunk_gated_delta_product")
    if not available:
        raise ImportError("gated_delta_product='fla' requires flash-linear-attention with chunk_gated_delta_product")
    _require_bf16("fla", query)
    num_householder = key.shape[1] // query.shape[1]
    if offsets is None:
        return chunk_gated_delta_product(
            query, key, value, log_decay, beta, num_householder=num_householder, use_qk_l2norm_in_kernel=True
        )[0]
    # The kernel takes sequence offsets only for one row, so the rows are passed end to end.
    flat = [tensor.flatten(0, 1).unsqueeze(0) for tensor in (query, key, value, log_decay, beta)]
    output = chunk_gated_delta_product(
        *flat, num_householder=num_householder, use_qk_l2norm_in_kernel=True, cu_seqlens=offsets.long()
    )[0]
    return output.view(*query.shape[:3], -1)


@functools.cache
def _warm_up_cudnn_gdp(
    device: torch.device, heads: int, key_dim: int, value_dim: int, num_householder: int, with_backward: bool
) -> None:
    """Build both cuDNN GDP kernels of this head count before the first real call; runs once per argument set.

    The kernel has two strategies per direction, each compiled at its first use in the process for a head count
    (4 to 12 seconds each). It cuts the segments into pieces when ``SMs // (segments * heads)`` is at least 3
    (forward) or 2 (backward) and runs one item per segment and head otherwise, so which one a packed row takes
    depends on its number of documents. Without this the builds land in whichever training steps first meet each
    kind of row. Two calls of one token per segment reach both: one segment, and more segments than the device
    has SMs per head.

    Args:
        device: CUDA device of the real call.
        heads: Number of heads.
        key_dim: Head dimension of the query and key.
        value_dim: Head dimension of the value.
        num_householder: Number of Householder updates per token.
        with_backward: Whether to build the backward kernels as well.
    """
    scale = key_dim**-0.5
    many = torch.cuda.get_device_properties(device).multi_processor_count // heads + 1
    # The operators are called directly, without autograd: a backward pass here would run inside the
    # recomputation of a checkpointed block.
    with torch.no_grad(), torch.cuda.device(device):
        for segments in (1, many):
            inputs = (
                torch.zeros(segments, heads, key_dim, dtype=torch.bfloat16, device=device),
                torch.zeros(segments * num_householder, heads, key_dim, dtype=torch.bfloat16, device=device),
                torch.zeros(segments * num_householder, heads, value_dim, dtype=torch.bfloat16, device=device),
                torch.zeros(segments, heads, dtype=torch.float32, device=device),
                torch.zeros(segments * num_householder, heads, dtype=torch.bfloat16, device=device),
            )
            offsets = torch.arange(segments + 1, dtype=torch.int32, device=device)
            arguments = (*inputs, offsets, num_householder, scale)
            output = torch.ops.cudnn.gated_delta_product_fwd(*arguments, use_qk_l2norm_in_kernel=True)[0]
            if with_backward:
                torch.ops.cudnn.gated_delta_product_bwd(
                    torch.zeros_like(output), *arguments, use_qk_l2norm_in_kernel=True
                )


class _CudnnGatedDeltaProduct(torch.autograd.Function):
    """The cuDNN GDP operators with a backward that reads its saved tensors once.

    The autograd formula the cuDNN Frontend registers for ``gated_delta_product`` reads ``ctx.saved_tensors``
    twice, which ``torch.utils.checkpoint`` rejects during the recomputation of a checkpointed block
    ("Unpack is being triggered for a tensor that was already unpacked once"). This calls the same forward and
    backward operators with the same arguments.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        log_decay: torch.Tensor,
        beta: torch.Tensor,
        offsets: torch.Tensor,
        num_householder: int,
    ) -> torch.Tensor:
        """Run the forward operator on token-major tensors.

        Args:
            ctx: Autograd context.
            query: BF16 tensor of shape [tokens, heads, key_dim].
            key: BF16 tensor of shape [tokens * num_householder, heads, key_dim].
            value: BF16 tensor of shape [tokens * num_householder, heads, value_dim].
            log_decay: FP32 tensor of shape [tokens, heads].
            beta: BF16 tensor of shape [tokens * num_householder, heads].
            offsets: int32 tensor of shape [segments + 1].
            num_householder: Updates per token.

        Returns:
            Tensor of shape [tokens, heads, value_dim].
        """
        ctx.num_householder = num_householder
        ctx.scale = query.shape[-1] ** -0.5
        ctx.save_for_backward(query, key, value, log_decay, beta, offsets)
        return torch.ops.cudnn.gated_delta_product_fwd(
            query, key, value, log_decay, beta, offsets, num_householder, ctx.scale, use_qk_l2norm_in_kernel=True
        )[0]

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None, None]:
        """Run the backward operator.

        Args:
            ctx: Autograd context of the forward call.
            grad_output: Tensor of shape [tokens, heads, value_dim].

        Returns:
            Gradients of query, key, value, log_decay and beta in their shapes; none for the last two inputs.
        """
        query, key, value, log_decay, beta, offsets = ctx.saved_tensors
        gradients = torch.ops.cudnn.gated_delta_product_bwd(
            grad_output,
            query,
            key,
            value,
            log_decay,
            beta,
            offsets,
            ctx.num_householder,
            ctx.scale,
            use_qk_l2norm_in_kernel=True,
        )
        return (*gradients[:5], None, None)


def _gated_delta_product_cudnn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the GDP recurrence through the cuDNN Frontend kernel.

    The kernel takes token-major (THD) tensors with sequence offsets; a batch of equal-length rows is passed as
    ``batch`` sequences of ``sequence`` tokens, and packed rows as their segments.

    Args:
        query: BF16 CUDA tensor of shape [batch, sequence, heads, key_dim].
        key: BF16 CUDA tensor of shape [batch, sequence * num_householder, heads, key_dim].
        value: BF16 CUDA tensor of shape [batch, sequence * num_householder, heads, value_dim].
        log_decay: FP32 CUDA tensor of shape [batch, sequence, heads].
        beta: BF16 CUDA tensor of shape [batch, sequence * num_householder, heads].
        offsets: Optional int32 tensor of shape [segments + 1] with the segment boundaries of packed rows over
            the flattened [batch * sequence] tokens.

    Returns:
        Tensor of shape [batch, sequence, heads, value_dim] in the dtype of ``query``.

    Raises:
        ImportError: If the cuDNN Frontend does not provide ``gated_delta_product``.
        TypeError: If ``query`` is not BF16.
    """
    # Importing the public function registers the ``cudnn::gated_delta_product_*`` operators.
    available, _ = safe_import_from("cudnn.linear_attention.ops", "gated_delta_product")
    if not available:
        raise ImportError("gated_delta_product='cudnn' requires nvidia-cudnn-frontend with linear_attention ops")
    _require_bf16("cudnn", query)
    batch, sequence, heads, _ = query.shape
    num_householder = key.shape[1] // sequence
    if offsets is None:
        offsets = torch.arange(0, (batch + 1) * sequence, sequence, device=query.device, dtype=torch.int32)
    with_backward = torch.is_grad_enabled()
    _warm_up_cudnn_gdp(query.device, heads, query.shape[-1], value.shape[-1], num_householder, with_backward)
    # cuDNN compiles its plan for the CUDA device that is current when the plan is built and launches it on the
    # tensors' device. Making the tensors' device current for the call keeps the two equal when the module is not
    # on the process's current device; it is a thread-local device switch, not a stream synchronization.
    with torch.cuda.device(query.device):
        output = _CudnnGatedDeltaProduct.apply(
            query.reshape(batch * sequence, heads, -1),
            key.reshape(batch * sequence * num_householder, heads, -1),
            value.reshape(batch * sequence * num_householder, heads, -1),
            log_decay.reshape(batch * sequence, heads),
            beta.reshape(batch * sequence * num_householder, heads),
            offsets,
            num_householder,
        )
    return output.reshape(batch, sequence, heads, -1)


_GDP_BACKENDS = {
    "torch": gated_delta_product_loop,
    "fla": _gated_delta_product_fla,
    "cudnn": _gated_delta_product_cudnn,
}


class Nemotron4GatedRMSNorm(nn.Module):
    """Group RMSNorm of the GDP output after a SiLU gate, computed in FP32."""

    def __init__(
        self, hidden_size: int, group_size: int, eps: float, dtype: torch.dtype, compiled: bool = False
    ) -> None:
        super().__init__()
        self.group_size = group_size
        self.eps = eps
        self.region = gated_group_norm_region(eps) if compiled else None
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Gate, then normalize each group of ``group_size`` channels.

        Args:
            hidden_states: Tensor of shape [..., hidden], with arbitrary leading dimensions.
            gate: Tensor with the shape of ``hidden_states``.

        Returns:
            Tensor with the shape and dtype of ``hidden_states``.
        """
        if self.region is not None:
            groups = (-1, self.group_size)
            normed = self.region(
                hidden_states.unflatten(-1, groups), gate.unflatten(-1, groups), self.weight.unflatten(-1, groups)
            )
            return normed.flatten(-2)
        gated = hidden_states.float() * F.silu(gate.float())
        grouped = gated.reshape(*gated.shape[:-1], -1, self.group_size)
        grouped = grouped * torch.rsqrt(grouped.square().mean(dim=-1, keepdim=True) + self.eps)
        return (grouped.reshape_as(gated) * self.weight.float()).to(hidden_states.dtype)


class Nemotron4GDPDecay(nn.Module):
    """FP32 decay parameters of the GDP recurrence, in their own module so that FSDP gathers them in FP32.

    The decay is ``g = -exp(A_log) * softplus(decay + dt_bias)``, which the recurrence compounds along the
    sequence; ``A_log`` and ``dt_bias`` stay FP32 at every model dtype.
    """

    def __init__(self, num_heads: int, g_clamp_value: float | None) -> None:
        super().__init__()
        self.g_clamp_value = g_clamp_value
        self.dt_bias = nn.Parameter(torch.ones(num_heads, dtype=torch.float32))
        self.A_log = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))

    def forward(self, decay: torch.Tensor) -> torch.Tensor:
        """Compute the log decay of every token and head.

        Args:
            decay: Tensor of shape [batch, sequence, heads]; the decay channels of the input projection.

        Returns:
            FP32 tensor of shape [batch, sequence, heads], not below ``-g_clamp_value`` when that is set.
        """
        log_decay = -self.A_log.float().exp() * F.softplus(decay.float() + self.dt_bias.float())
        if self.g_clamp_value is not None:
            log_decay = log_decay.clamp_min(-self.g_clamp_value)
        return log_decay


class Nemotron4GDPMixer(nn.Module):
    """GDP mixer: one input projection, a causal depthwise convolution over the keys, values and queries, the
    recurrence, a gated group norm and the output projection.

    The checkpoint's ``A_log`` and ``dt_bias`` are held by ``_fp32_params``. In packed rows the convolution and
    the recurrence start anew at every document.
    """

    def __init__(self, config: Nemotron4TextConfig, backend: BackendConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.kernel = _GDP_BACKENDS[backend.gated_delta_product]
        # Convolution: the kernel backends use causal_conv1d's fused convolution and SiLU when the package is
        # installed, with its sequence ids in packed rows; the "torch" backend multiplies the taps.
        available, causal_conv1d_fn = safe_import_from("causal_conv1d", "causal_conv1d_fn")
        self.document_conv = causal_conv1d_fn if available and backend.gated_delta_product != "torch" else None
        self.compile_conv = backend.compile_norm
        self.num_heads = config.gdp_num_heads
        self.num_groups = config.gdp_num_groups
        self.head_dim = config.gdp_head_dim
        self.key_head_dim = config.gdp_key_head_dim
        self.num_householder = config.gdp_num_householder
        self.value_dim = self.num_heads * self.head_dim
        self.key_dim = self.num_groups * self.key_head_dim
        # Convolved channels: the values and keys of every Householder step, then the queries.
        self.conv_blocks = (self.num_householder * self.value_dim, self.num_householder * self.key_dim, self.key_dim)
        self.conv_dim = sum(self.conv_blocks)
        # Split of the input projection: output gate, convolved values/keys/queries, update gates, decay.
        self.widths = (self.value_dim, self.conv_dim, self.num_householder * self.num_heads, self.num_heads)
        self.in_proj = initialize_linear_module(backend.linear, config.hidden_size, sum(self.widths), dtype=dtype)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=config.gdp_conv_kernel,
            padding=config.gdp_conv_kernel - 1,
            groups=self.conv_dim,
            bias=False,
            dtype=dtype,
        )
        self._fp32_params = Nemotron4GDPDecay(self.num_heads, config.gdp_g_clamp_value)
        self.norm = Nemotron4GatedRMSNorm(
            self.value_dim, self.value_dim // self.num_groups, config.gdp_norm_eps, dtype, backend.compile_norm
        )
        self.out_proj = initialize_linear_module(backend.linear, self.value_dim, config.hidden_size, dtype=dtype)

    def _fused_convolve(self, mixed: torch.Tensor, segment: torch.Tensor | None) -> tuple[torch.Tensor, ...]:
        """Run causal_conv1d's fused convolution and SiLU once per block of ``conv_blocks``.

        Each block comes out contiguous, so splitting it into heads is a view; one call over all channels
        would have every block copied for that.

        Args:
            mixed: Tensor of shape [batch, sequence, conv_dim].
            segment: Optional int32 tensor of shape [batch, sequence]; the kernel restarts where it changes.

        Returns:
            One tensor of shape [batch, sequence, block] per block, in the dtype of ``mixed``.
        """
        weight = self.conv1d.weight.squeeze(1)
        return tuple(
            self.document_conv(block.transpose(1, 2), block_weight, None, seq_idx=segment, activation="silu").transpose(
                1, 2
            )
            for block, block_weight in zip(mixed.split(self.conv_blocks, dim=-1), weight.split(self.conv_blocks))
        )

    def _convolve(self, mixed: torch.Tensor, rows: Nemotron4PackedRows | None) -> tuple[torch.Tensor, ...]:
        """Convolve every channel over each token and the tokens before it in its document, then apply SiLU.

        Args:
            mixed: Tensor of shape [batch, sequence, conv_dim].
            rows: Optional layout of packed rows; without it every row is one document.

        Returns:
            The convolved values, keys and queries: one tensor of shape [batch, sequence, block] per block of
            ``conv_blocks``, in the dtype of ``mixed``.
        """
        sequence = mixed.shape[1]
        if rows is None:
            if self.document_conv is not None:
                return self._fused_convolve(mixed, None)
            if self.compile_conv:
                convolved = causal_taps_silu_region(mixed, self.conv1d.weight)
            else:
                convolved = F.silu(self.conv1d(mixed.transpose(1, 2))[..., :sequence]).transpose(1, 2)
            return convolved.split(self.conv_blocks, dim=-1)
        weight = self.conv1d.weight
        if rows.cp is not None:
            # The taps of this rank's first tokens reach into the rank before it.
            history = weight.shape[-1] - 1
            extended = torch.cat((left_halo(mixed, rows.cp, history), mixed), dim=1)
            window = Nemotron4PackedRows(rows.offsets, rows.local_position(history))
            return tuple(block[:, history:] for block in self._convolve(extended, window))
        if self.document_conv is not None:
            # The kernel restarts where the sequence id changes and misreads negative ids: the id counts the
            # segment starts up to the token.
            return self._fused_convolve(mixed, (rows.position == 0).cumsum(dim=-1).to(torch.int32))
        # One product per tap: a tap reaches ``lag`` tokens back and is zero where that leaves the document.
        taps = mixed.to(torch.promote_types(mixed.dtype, torch.float32))
        weight = weight.to(taps.dtype)
        width = weight.shape[-1]
        convolved = taps * weight[:, 0, width - 1]
        for lag in range(1, width):
            outside = (rows.position < lag).unsqueeze(-1)
            earlier = F.pad(taps, (0, 0, lag, 0))[:, :sequence].masked_fill(outside, 0.0)
            convolved = convolved + earlier * weight[:, 0, width - 1 - lag]
        return F.silu(convolved).to(mixed.dtype).split(self.conv_blocks, dim=-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        rows: Nemotron4PackedRows | None = None,
    ) -> torch.Tensor:
        """Mix each token with the tokens before it in its document.

        Args:
            hidden_states: Tensor of shape [batch, sequence, hidden].
            attention_mask: Optional boolean tensor of shape [batch, sequence], true for valid tokens. A padded
                token leaves the state unchanged (no decay, no update) and gives a zero output.
            rows: Optional layout of packed rows; without it every row is one document.

        Returns:
            Tensor with the shape and dtype of ``hidden_states``.
        """
        batch, sequence, _ = hidden_states.shape
        valid = None if attention_mask is None else attention_mask.to(hidden_states.dtype)
        if valid is not None:
            hidden_states = hidden_states * valid.unsqueeze(-1)
        gate, mixed, beta, decay = self.in_proj(hidden_states).split(self.widths, dim=-1)
        value, key, query = self._convolve(mixed, rows)
        heads_per_group = self.num_heads // self.num_groups
        value = value.reshape(batch, sequence * self.num_householder, self.num_heads, self.head_dim)
        key = key.reshape(batch, sequence * self.num_householder, self.num_groups, self.key_head_dim)
        key = key.repeat_interleave(heads_per_group, dim=-2)
        query = query.reshape(batch, sequence, self.num_groups, self.key_head_dim)
        query = query.repeat_interleave(heads_per_group, dim=-2)
        # The sigmoid runs in FP32 and the gate goes back to the compute dtype: the value is the one a sigmoid in the
        # compute dtype gives, and the gradient is the FP32 derivative. A BF16 sigmoid has no gradient where the
        # gate rounds to 1.
        beta = beta.float().sigmoid().to(beta.dtype)
        beta = beta.reshape(batch, sequence, self.num_householder, self.num_heads)
        log_decay = self._fp32_params(decay)
        if valid is not None:
            beta = beta * valid[:, :, None, None]
            log_decay = log_decay * valid.unsqueeze(-1).to(log_decay.dtype)
        beta = beta.flatten(1, 2)
        if rows is None or rows.cp is None:
            output = self.kernel(query, key, value, log_decay, beta, None if rows is None else rows.offsets)
        else:
            # Every rank runs the recurrence over the whole rows for its share of the heads.
            query, key, value = (sequence_to_heads(tensor, rows.cp) for tensor in (query, key, value))
            log_decay = sequence_to_heads(log_decay.unsqueeze(-1), rows.cp).squeeze(-1)
            beta = sequence_to_heads(beta.unsqueeze(-1), rows.cp).squeeze(-1)
            output = heads_to_sequence(self.kernel(query, key, value, log_decay, beta, rows.offsets), rows.cp)
        hidden_states = self.out_proj(self.norm(output.reshape(batch, sequence, self.value_dim), gate))
        if valid is not None:
            hidden_states = hidden_states * valid.unsqueeze(-1)
        return hidden_states
