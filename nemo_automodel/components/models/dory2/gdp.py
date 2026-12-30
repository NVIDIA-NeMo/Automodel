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

"""Kernels of the Dory2 gated delta product (GDP) mixer on packed (flattened) token streams.

Each value head keeps a state matrix ``S`` of shape [key_dim, value_dim]. Every token decays the state once by
``exp(g)``, applies ``m = linear_num_householder`` delta-rule updates ``S += k (beta * (v - S^T k))^T`` with its own
keys and values, and then reads ``S^T q * key_dim ** -0.5``. Keys and queries are L2-normalized. Keys and queries have
``linear_num_key_heads`` heads that each serve a group of value heads, and they are never repeated to the value heads.

All functions take token-major tensors without a batch axis: the tokens of several sequences follow each other and
``cu_seqlens`` marks where each sequence starts. The ``m`` updates of a token are consecutive along the axis of ``key``,
``value`` and ``beta``.

Kernels (``BackendConfig.gated_delta_product``):

* ``"fla"``: flash-linear-attention's chunked gated delta rule over the virtual sequence of ``m`` steps per token
  (the decay acts on a token's first step, the query reads its last step). It keeps the key heads grouped, takes an
  initial state and returns the final state, and supports context parallelism through ``FLACPContext``.
* ``"torch"``: a token-by-token FP32 loop; the numerical reference, and the only kernel on CPU.
"""

from __future__ import annotations

import functools
import importlib.metadata
import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

import torch
import torch.nn.functional as F
from packaging.version import Version

from nemo_automodel.shared.import_utils import safe_import_from

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext

logger = logging.getLogger(__name__)


class ChunkGatedDeltaRule(Protocol):
    """The call signature of fla's ``chunk_gated_delta_rule`` that Dory2 uses."""

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        scale: float,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool,
        cu_seqlens: torch.Tensor | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
        cp_context: FLACPContext | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the chunked gated delta rule; returns the output and the final state (None unless requested)."""
        ...


class CausalConv1d(Protocol):
    """The call signature of fla's packed ``causal_conv1d`` that Dory2 uses."""

    def __call__(
        self,
        x: torch.Tensor,
        *,
        weight: torch.Tensor,
        activation: str,
        cu_seqlens: torch.Tensor | None = None,
        cp_context: FLACPContext | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the convolution; returns the output and the final convolution state (None unless requested)."""
        ...


GdpGates = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
GatedGroupRmsNorm = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, int, float], torch.Tensor]

__all__ = [
    "causal_conv1d",
    "causal_conv1d_step",
    "gated_delta_product",
    "gated_delta_product_step",
    "gated_group_rms_norm",
    "gdp_gates",
]

# Epsilon of fla's L2 normalization (``x / sqrt(sum(x^2) + eps)``), shared by the reference kernel.
_L2_EPS = 1e-6
# Largest amount of FP32 state the reference loop may keep for a backward pass.
_LOOP_AUTOGRAD_LIMIT_BYTES = 8 * 2**30


def gated_delta_product(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    kernel: str,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cp_context: FLACPContext | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the GDP recurrence over packed sequences.

    Args:
        query: Tensor of shape [tokens, key_heads, key_dim]; not normalized.
        key: Tensor of shape [tokens * m, key_heads, key_dim]; not normalized.
        value: Tensor of shape [tokens * m, value_heads, value_dim]; ``value_heads`` is a multiple of ``key_heads``.
        log_decay: FP32 tensor of shape [tokens, value_heads]; the log of each token's decay (``<= 0``).
        beta: Tensor of shape [tokens * m, value_heads]; the write strength of every update, in ``[0, 1]``.
        cu_seqlens: Int32 tensor of shape [sequences + 1]; the start of every sequence over ``tokens`` and the end
            of the last one. Under context parallelism, the boundaries of this rank's tokens.
        kernel: ``"fla"`` or ``"torch"``.
        initial_state: Optional FP32 tensor of shape [sequences, value_heads, key_dim, value_dim]; zero if None.
        output_final_state: Also return the state after every sequence's last token.
        cp_context: fla context-parallel context of the virtual sequence (``m`` steps per token); only with
            ``kernel="fla"``. The state then flows across the ranks of its group.
        cu_seqlens_cpu: Optional int64 CPU tensor of shape [sequences + 1] with the same physical boundaries.
            For local FLA partitions, use these host offsets to build chunk indices and return a contiguous readout.

    Returns:
        The output, a tensor of shape [tokens, value_heads, value_dim] in the dtype of ``value``, and the final
        FP32 states of shape [sequences, value_heads, key_dim, value_dim] when requested, else None.

    Raises:
        ValueError: For an unknown kernel, or a ``cp_context`` with a kernel other than ``"fla"``.
    """
    if kernel not in _KERNELS:
        raise ValueError(f"Dory2 gated_delta_product kernel must be one of {sorted(_KERNELS)}, got {kernel!r}")
    if cp_context is not None and kernel != "fla":
        raise ValueError("Dory2 context parallelism runs the GDP recurrence with gated_delta_product='fla'")
    metadata = {"cu_seqlens_cpu": cu_seqlens_cpu} if kernel == "fla" and cu_seqlens_cpu is not None else {}
    return _KERNELS[kernel](
        query, key, value, log_decay, beta, cu_seqlens, initial_state, output_final_state, cp_context, **metadata
    )


def gated_delta_product_step(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance the recurrence by one token per sequence (generation).

    Args:
        query: Tensor of shape [sequences, key_heads, key_dim].
        key: Tensor of shape [sequences, m, key_heads, key_dim].
        value: Tensor of shape [sequences, m, value_heads, value_dim].
        log_decay: FP32 tensor of shape [sequences, value_heads].
        beta: Tensor of shape [sequences, m, value_heads].
        state: FP32 tensor of shape [sequences, value_heads, key_dim, value_dim].

    Returns:
        The output of shape [sequences, value_heads, value_dim] in the dtype of ``value``, and the new FP32 state.
    """
    groups = value.shape[-2] // key.shape[-2]
    query = _l2_normalize(query.float()).repeat_interleave(groups, dim=-2)
    key = _l2_normalize(key.float()).repeat_interleave(groups, dim=-2)
    state = state * log_decay.float().exp()[..., None, None]
    for step in range(key.shape[1]):
        state = _delta_update(state, key[:, step], value[:, step].float(), beta[:, step].float())
    output = torch.einsum("shk,shkv->shv", query * query.shape[-1] ** -0.5, state)
    return output.to(value.dtype), state


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    kernel: str,
    cp_context: FLACPContext | None = None,
) -> torch.Tensor:
    """Depthwise causal convolution and SiLU over each packed sequence.

    Args:
        x: Tensor of shape [tokens, channels].
        weight: Tensor of shape [channels, width]; tap ``width - 1`` multiplies the current token.
        cu_seqlens: Int32 tensor of shape [sequences + 1] with the sequence boundaries over ``tokens``.
        kernel: ``"fla"`` (Triton kernel) or ``"torch"`` (one product per tap).
        cp_context: fla context-parallel context of the token stream; only with ``kernel="fla"``. The first tokens
            of a rank then read the last tokens of the rank before it.

    Returns:
        Tensor of shape [tokens, channels] in the dtype of ``x``.
    """
    if kernel == "fla":
        fla_conv = _fla_causal_conv1d()
        if cp_context is not None:
            output, _ = fla_conv(x.unsqueeze(0), weight=weight, activation="silu", cp_context=cp_context)
        else:
            output, _ = fla_conv(x.unsqueeze(0), weight=weight, activation="silu", cu_seqlens=cu_seqlens.long())
        return output.squeeze(0)
    if cp_context is not None:
        raise ValueError("Dory2 context parallelism runs the convolution with gated_delta_product='fla'")
    # Index of every token inside its sequence: a tap that reaches before the sequence start reads zero.
    position = _positions(cu_seqlens, x.shape[0])
    taps = x.float()
    width = weight.shape[-1]
    output = taps * weight[:, width - 1].float()
    for lag in range(1, width):
        earlier = F.pad(taps, (0, 0, lag, 0))[: x.shape[0]].masked_fill((position < lag).unsqueeze(-1), 0.0)
        output = output + earlier * weight[:, width - 1 - lag].float()
    return F.silu(output).to(x.dtype)


def causal_conv1d_step(x: torch.Tensor, weight: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance the convolution by one token per sequence (generation).

    Args:
        x: Tensor of shape [sequences, channels]; the new token.
        weight: Tensor of shape [channels, width].
        state: Tensor of shape [sequences, channels, width - 1]; the previous ``width - 1`` inputs, oldest first.

    Returns:
        The output of shape [sequences, channels] in the dtype of ``x``, and the new state.
    """
    window = torch.cat((state, x.unsqueeze(-1)), dim=-1)
    output = F.silu((window.float() * weight.float()).sum(-1)).to(x.dtype)
    return output, window[..., 1:]


def gdp_gates(
    a: torch.Tensor, b: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor, compiled: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decay ``g = -exp(A_log) * softplus(a + dt_bias)`` (FP32) and write strengths ``beta = sigmoid(b)``.

    Args:
        a: Tensor of shape [tokens, value_heads]; the decay channels of the input projection.
        b: Tensor of shape [tokens, m * value_heads]; the write-strength channels.
        A_log: Tensor of shape [value_heads].
        dt_bias: Tensor of shape [value_heads].
        compiled: Fuse the element-wise math with torch.compile (CUDA only).

    Returns:
        FP32 ``g`` of the shape of ``a`` and ``beta`` of the shape and dtype of ``b``.
    """
    fn = _gdp_gates_compiled() if compiled and a.is_cuda else _gdp_gates_eager
    return fn(a, b, A_log, dt_bias)


def gated_group_rms_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group: int, eps: float, compiled: bool
) -> torch.Tensor:
    """``rms_norm(x * silu(gate)) * weight`` over groups of ``group`` channels, computed in FP32.

    Args:
        x: Tensor of shape [tokens, channels].
        gate: Tensor of the shape of ``x``.
        weight: Tensor of shape [channels].
        group: Channels per normalization group.
        eps: RMSNorm epsilon.
        compiled: Fuse the element-wise math with torch.compile (CUDA only).

    Returns:
        Tensor with the shape and dtype of ``x``.
    """
    fn = _gated_group_rms_norm_compiled() if compiled and x.is_cuda else _gated_group_rms_norm_eager
    return fn(x, gate, weight, group, eps)


def _l2_normalize(x: torch.Tensor) -> torch.Tensor:
    """Scale the vectors along the last axis to unit length with fla's epsilon.

    Args:
        x: Floating-point tensor of shape [..., channels].

    Returns:
        Tensor with the shape and dtype of ``x``.
    """
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + _L2_EPS)


def _delta_update(state: torch.Tensor, key: torch.Tensor, value: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """One delta-rule update ``S + k (beta * (v - S^T k))^T`` for every head.

    Args:
        state: FP32 tensor of shape [..., heads, key_dim, value_dim].
        key: FP32 tensor of shape [..., heads, key_dim], unit length.
        value: FP32 tensor of shape [..., heads, value_dim].
        beta: FP32 tensor of shape [..., heads].

    Returns:
        The updated state.
    """
    error = value - torch.einsum("...hk,...hkv->...hv", key, state)
    return state + torch.einsum("...hk,...hv->...hkv", key, beta.unsqueeze(-1) * error)


def _positions(cu_seqlens: torch.Tensor, tokens: int) -> torch.Tensor:
    """Index of every token inside its packed sequence.

    Args:
        cu_seqlens: Integer tensor of shape [sequences + 1].
        tokens: Number of tokens.

    Returns:
        Int64 tensor of shape [tokens].
    """
    token = torch.arange(tokens, device=cu_seqlens.device)
    starts = cu_seqlens[:-1].long()
    sequence = torch.bucketize(token, starts, right=True) - 1
    return token - starts[sequence]


def _gdp_loop(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cp_context: FLACPContext | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Token-by-token FP32 reference of :func:`gated_delta_product` (arguments and results as there).

    Raises:
        RuntimeError: If gradients are enabled and the states autograd keeps would exceed the limit.
    """
    tokens, key_heads, key_dim = query.shape
    num_householder = key.shape[0] // max(tokens, 1)
    value_heads, value_dim = value.shape[1:]
    retained = 4 * (num_householder + 1) * tokens * value_heads * key_dim * value_dim
    if torch.is_grad_enabled() and query.requires_grad and retained > _LOOP_AUTOGRAD_LIMIT_BYTES:
        raise RuntimeError(
            f"gated_delta_product='torch' would keep {retained / 2**30:.1f} GiB of FP32 states for the backward pass "
            f"of {tokens} tokens; train with gated_delta_product='fla'"
        )
    groups = value_heads // key_heads
    q = _l2_normalize(query.float()).repeat_interleave(groups, dim=1) * key_dim**-0.5
    k = _l2_normalize(key.float()).repeat_interleave(groups, dim=1).view(tokens, num_householder, value_heads, -1)
    v = value.float().view(tokens, num_householder, value_heads, value_dim)
    b = beta.float().view(tokens, num_householder, value_heads)
    decay = log_decay.float().exp()
    outputs, finals = [], []
    bounds = cu_seqlens.tolist()
    for index, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        if initial_state is None:
            state = q.new_zeros(value_heads, key_dim, value_dim)
        else:
            state = initial_state[index].float()
        for t in range(start, end):
            state = state * decay[t][:, None, None]
            for step in range(num_householder):
                state = _delta_update(state, k[t, step], v[t, step], b[t, step])
            outputs.append(torch.einsum("hk,hkv->hv", q[t], state))
        finals.append(state)
    output = torch.stack(outputs) if outputs else value.new_zeros(0, value_heads, value_dim, dtype=torch.float32)
    final = torch.stack(finals) if output_final_state else None
    return output.to(value.dtype), final


def _gdp_fla(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cp_context: FLACPContext | None,
    *,
    cu_seqlens_cpu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """:func:`gated_delta_product` through fla's chunked gated delta rule (arguments and results as there).

    The GDP is the gated delta rule over a virtual sequence of ``m`` steps per token: step ``j`` of token ``t`` sits
    at ``t * m + j``, the token's decay acts on its first step and its query reads its last step. The queries of the
    other steps are zero, which stays zero under the in-kernel L2 normalization.

    Raises:
        ImportError: If flash-linear-attention does not provide the grouped-key (GVA) chunked gated delta rule.
    """
    chunk_gated_delta_rule = _fla_gated_delta_rule()
    tokens, key_heads, key_dim = query.shape
    num_householder = key.shape[0] // max(tokens, 1)
    value_heads = value.shape[1]
    # The chunked kernel takes 16-bit q/k/v/beta and accumulates in FP32.
    dtype = value.dtype if value.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    virtual_query = query.new_zeros(tokens, num_householder, key_heads, key_dim, dtype=dtype)
    virtual_query[:, -1] = query
    virtual_decay = log_decay.new_zeros(tokens, num_householder, value_heads, dtype=torch.float32)
    virtual_decay[:, 0] = log_decay
    output, final = chunk_gated_delta_rule(
        virtual_query.view(1, tokens * num_householder, key_heads, key_dim),
        key.unsqueeze(0).to(dtype),
        value.unsqueeze(0).to(dtype),
        virtual_decay.view(1, tokens * num_householder, value_heads),
        beta.unsqueeze(0).to(dtype),
        scale=key_dim**-0.5,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens.long() * num_householder if cp_context is None else None,
        cu_seqlens_cpu=cu_seqlens_cpu * num_householder if cu_seqlens_cpu is not None and cp_context is None else None,
        cp_context=cp_context,
    )
    output = output.view(tokens, num_householder, value_heads, -1)[:, -1].to(value.dtype)
    if cu_seqlens_cpu is not None:
        # A view would retain the output buffer for every virtual row until the partitions are concatenated.
        output = output.contiguous()
    return output, final


_KERNELS: dict[str, Callable[..., tuple[torch.Tensor, torch.Tensor | None]]] = {"torch": _gdp_loop, "fla": _gdp_fla}


# Match the FLA extra. FLA 0.5.2 can overflow 32-bit offsets in Dory2's expanded GDP sequence.
_FLA_MIN_VERSION = Version("0.6.2")


def _fla_version() -> Version | None:
    """The installed flash-linear-attention version, read from the ``fla-core`` distribution metadata.

    Returns:
        The version, or None if ``fla-core`` is not installed.
    """
    try:
        return Version(importlib.metadata.version("fla-core"))
    except importlib.metadata.PackageNotFoundError:
        return None


@functools.cache
def _fla_gated_delta_rule() -> ChunkGatedDeltaRule:
    """fla's chunked gated delta rule, which supports grouped keys (GVA) from 0.5 on.

    Returns:
        ``fla.ops.gated_delta_rule.chunk_gated_delta_rule``.

    Raises:
        ImportError: If flash-linear-attention is missing or older than 0.6.2.
    """
    version = _fla_version()
    available, fn = safe_import_from("fla.ops.gated_delta_rule", "chunk_gated_delta_rule")
    if not available or version is None or version < _FLA_MIN_VERSION:
        raise ImportError(
            f"gated_delta_product='fla' requires flash-linear-attention >= {_FLA_MIN_VERSION} (long-context grouped-key "
            f"gated delta rule), found {version or 'none'}; install nemo-automodel[fla]"
        )
    _prefer_fla_triton_backward()
    return fn


def _prefer_fla_triton_backward() -> None:
    """Make fla run its Triton backward kernel on Hopper GPUs when that kernel is correct (Triton >= 3.7.1).

    On Hopper, fla replaces the gated ``chunk_bwd_dqkwg`` backward kernel with a TileLang one by default, because
    Triton 3.4 to 3.7.0 miscompiles the Triton kernel there. With Dory2's shapes on H100, the TileLang kernel
    sometimes never finishes: one rank stops in the backward pass and the job hangs (2 of 3 runs of 200 steps, while
    the Triton kernel ran 3 of 3 clean). fla reads ``FLA_TILELANG`` on every call, so setting it to ``"0"`` before the
    first backward pass is enough. An explicit ``FLA_TILELANG`` from the user is kept.
    """
    if "FLA_TILELANG" in os.environ:
        return
    _, is_hopper = safe_import_from("fla.utils", "IS_NVIDIA_HOPPER", alt=False)
    _, triton_fixed = safe_import_from("fla.utils", "TRITON_ABOVE_3_7_1", alt=False)
    if not is_hopper:
        return
    if triton_fixed:
        os.environ["FLA_TILELANG"] = "0"
        logger.info("Dory2 GDP: set FLA_TILELANG=0 so fla runs its Triton backward kernel on Hopper")
    else:
        logger.warning(
            "Dory2 GDP on Hopper with Triton < 3.7.1 uses fla's TileLang backward kernel, which can hang multi-GPU "
            "training; upgrade Triton to >= 3.7.1"
        )


@functools.cache
def _fla_causal_conv1d() -> CausalConv1d:
    """fla's packed causal convolution.

    Returns:
        ``fla.modules.causal_conv1d.causal_conv1d``.

    Raises:
        ImportError: If flash-linear-attention is missing.
    """
    available, fn = safe_import_from("fla.modules.causal_conv1d", "causal_conv1d")
    if not available:
        raise ImportError(
            f"gated_delta_product='fla' requires flash-linear-attention >= {_FLA_MIN_VERSION} for causal_conv1d. "
            "Install nemo-automodel[fla]."
        )
    return fn


def _gdp_gates_eager(
    a: torch.Tensor, b: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager :func:`gdp_gates` (arguments and results as there)."""
    log_decay = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    return log_decay, torch.sigmoid(b)


def _gated_group_rms_norm_eager(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group: int, eps: float
) -> torch.Tensor:
    """Eager :func:`gated_group_rms_norm` (arguments and results as there)."""
    gated = x.float() * F.silu(gate.float())
    grouped = gated.view(*gated.shape[:-1], -1, group)
    grouped = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + eps)
    return (grouped.view_as(gated) * weight.float()).to(x.dtype)


@functools.cache
def _gdp_gates_compiled() -> GdpGates:
    """Compiled :func:`_gdp_gates_eager`, built at the first use."""
    return torch.compile(_gdp_gates_eager, dynamic=True)


@functools.cache
def _gated_group_rms_norm_compiled() -> GatedGroupRmsNorm:
    """Compiled :func:`_gated_group_rms_norm_eager`, built at the first use."""
    return torch.compile(_gated_group_rms_norm_eager, dynamic=True)
