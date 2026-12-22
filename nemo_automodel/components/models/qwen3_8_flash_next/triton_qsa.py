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

"""Indexed BF16 QSA for Hopper. The route list is the only attention mask."""

from __future__ import annotations

import math

import torch
from torch.autograd.function import once_differentiable

from nemo_automodel.shared.import_utils import safe_import

_have_triton, triton = safe_import("triton")
_have_language, tl = safe_import("triton.language")

_HEAD_DIM = 256
_HEAD_TILE = 16
_ROUTE_TILE = 32

if _have_triton and _have_language:

    @triton.jit(do_not_specialize=["nq", "nk", "width"])
    def _indexed_attention(
        Q,
        K,
        V,
        Routes,
        Out,
        LogZ,
        DOut,
        DQ,
        DK,
        DV,
        nq,
        nk,
        width,
        scale,
        KV_HEADS: tl.constexpr,
        GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HEAD_TILE: tl.constexpr,
        BLOCK: tl.constexpr,
        BACKWARD: tl.constexpr,
    ):  # pragma: no cover - Triton JIT executes on the GPU, outside Python tracing.
        """One program owns a query and all its heads sharing one KV head.

        Route slots, not physical KV ranges, form the reduction axis. The
        backward specialization revisits the same slots with the saved log
        normalizer and reduces contributions to shared keys in FP32.
        """
        row = tl.program_id(0).to(tl.int64)
        kv = tl.program_id(1)
        h = tl.arange(0, HEAD_TILE)
        d = tl.arange(0, HEAD_DIM)
        live = h < GROUP
        head = (row * KV_HEADS + kv) * GROUP + h
        offsets = head[:, None] * HEAD_DIM + d[None, :]
        q = tl.load(Q + offsets, live[:, None], 0.0)
        acc = tl.full((HEAD_TILE, HEAD_DIM), 0.0, tl.float32)
        if BACKWARD:
            normalizer = tl.load(LogZ + head, live, 0.0)
            upstream = tl.load(DOut + offsets, live[:, None], 0.0)
            output = tl.load(Out + offsets, live[:, None], 0.0)
            delta = tl.sum(output.to(tl.float32) * upstream.to(tl.float32), 1)
        else:
            peak = tl.full((HEAD_TILE,), -float("inf"), tl.float32)
            mass = tl.full((HEAD_TILE,), 0.0, tl.float32)

        for start in range(0, width, BLOCK):
            slot = start + tl.arange(0, BLOCK)
            ids = tl.load(Routes + row * width + slot, slot < width, -1)
            keep = (ids >= 0) & (ids < nk)
            # Promote before multiplying by strides, including for packed batches.
            token = (row // nq) * nk + tl.where(keep, ids, 0).to(tl.int64)
            address = ((token * KV_HEADS + kv) * HEAD_DIM)[:, None] + d[None, :]
            keys = tl.load(K + address, keep[:, None], 0.0)
            values = tl.load(V + address, keep[:, None], 0.0)
            logits = tl.dot(q, tl.trans(keys)) * scale
            logits = tl.where(keep[None, :], logits, -float("inf"))
            if BACKWARD:
                prob = tl.exp(logits - normalizer[:, None])
                prob = tl.where(live[:, None], prob, 0.0)
                dp = tl.dot(upstream, tl.trans(values))
                ds = prob * (dp - delta[:, None]) * scale
                # Two BF16 products approximate one FP32 multiplication by a BF16 matrix.
                hi = ds.to(tl.bfloat16)
                lo = (ds - hi.to(tl.float32)).to(tl.bfloat16)
                acc = tl.dot(hi, keys, acc)
                acc = tl.dot(lo, keys, acc)
                dk = tl.dot(tl.trans(hi), q)
                dk = tl.dot(tl.trans(lo), q, dk)
                tl.atomic_add(DK + address, dk, keep[:, None], sem="relaxed")
                ph = prob.to(tl.bfloat16)
                pl = (prob - ph.to(tl.float32)).to(tl.bfloat16)
                dv = tl.dot(tl.trans(ph), upstream)
                dv = tl.dot(tl.trans(pl), upstream, dv)
                tl.atomic_add(DV + address, dv, keep[:, None], sem="relaxed")
            else:
                next_peak = tl.maximum(peak, tl.max(logits, 1))
                # Keep peak=-inf through leading empty tiles, even for negative scores.
                origin = tl.where(next_peak == -float("inf"), 0.0, next_peak)
                carry = tl.exp(peak - origin)
                weights = tl.exp(logits - origin[:, None])
                mass = carry * mass + tl.sum(weights, 1)
                high = weights.to(tl.bfloat16)
                low = (weights - high.to(tl.float32)).to(tl.bfloat16)
                acc = tl.dot(high, values, carry[:, None] * acc)
                acc = tl.dot(low, values, acc)
                peak = next_peak

        if BACKWARD:
            tl.store(DQ + offsets, acc, live[:, None])
        else:
            divisor = tl.where(mass > 0, mass, 1.0)
            tl.store(Out + offsets, acc / divisor[:, None], live[:, None])
            # A zero log normalizer gives exp(-inf - 0) == 0 for an empty row in backward.
            tl.store(LogZ + head, tl.where(mass > 0, peak + tl.log(divisor), 0.0), live)


def _launch(
    saved: tuple[torch.Tensor, ...],
    scale: float,
    grads: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Launch one program per local query and KV head.

    Args:
        saved: Contiguous BF16 Q [batch, local queries, query heads, head dim], K/V
            [batch, global keys, KV heads, head dim], and route IDs [batch, local queries, slots],
            followed by the FP32 buffers written in forward and read in backward for the
            Q-shaped output and log normalizers [batch, local queries, query heads].
        scale: QK score multiplier.
        grads: Backward only. Contiguous BF16 upstream gradient and dQ shaped like Q,
            then zero-initialized FP32 dK and dV shaped like K and V.
    """
    q, k, _, routes, _, _ = saved
    batch, nq, heads, _ = q.shape
    _, nk, kv_heads, _ = k.shape
    params = (nq, nk, routes.shape[-1], scale, kv_heads, heads // kv_heads)
    with torch.cuda.device(q.device):
        _indexed_attention[(batch * nq, kv_heads)](
            *saved,
            *(grads or (None, None, None, None)),
            *params,
            HEAD_DIM=_HEAD_DIM,
            HEAD_TILE=_HEAD_TILE,
            BLOCK=_ROUTE_TILE,
            BACKWARD=grads is not None,
            num_stages=1,
        )


class _IndexedQSA(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, routes: torch.Tensor, scale: float
    ) -> torch.Tensor:
        """Map contiguous BSHD Q/K/V and [batch, local queries, slots] routes to Q-shaped output."""
        output = torch.empty_like(q, dtype=torch.float32)
        log_z = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
        saved = (q, k, v, routes, output, log_z)
        _launch(saved, scale)
        ctx.scale = scale
        ctx.save_for_backward(*saved)
        # Preserve the unrounded output for the softmax derivative.
        return output.to(q.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None]:
        """Map a local BSHD gradient to local dQ and global-length dK/dV in the input layouts."""
        if torch.are_deterministic_algorithms_enabled():
            raise RuntimeError("Triton QSA backward uses non-deterministic FP32 atomic additions")
        saved = ctx.saved_tensors
        q, k, v = saved[:3]
        dq = torch.empty_like(q)
        dk = torch.zeros_like(k, dtype=torch.float32)
        dv = torch.zeros_like(v, dtype=torch.float32)
        _launch(saved, ctx.scale, (grad_output.contiguous(), dq, dk, dv))
        return dq, dk.to(k.dtype), dv.to(v.dtype), None, None


def triton_sparse_gqa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    selected_token_ids: torch.Tensor,
    *,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Gather selected KV rows inside the CUDA kernel. No causal mask is added.

    Args:
        query: BF16 [batch, local queries, query heads, 256].
        key: BF16 [batch, global keys, KV heads, 256].
        value: Same layout as key.
        selected_token_ids: Signed [batch, local queries, slots] global KV indices.
            Invalid slots contribute zero. Repeated valid slots count separately,
            as in the gathered oracle. The model indexer emits distinct valid IDs.
        softmax_scale: Positive score multiplier, default 1/16.

    Returns:
        BF16 output shaped like query. Fully masked queries yield zero.
        First-order gradients use FP32 atomic additions for shared KV rows.
    """
    if query.ndim != 4 or key.ndim != 4 or key.shape != value.shape or key.shape[0] != query.shape[0]:
        raise ValueError("Triton QSA requires BSHD inputs with matching batches and identical K/V shapes")
    if min(*query.shape, *key.shape) <= 0 or query.shape[-1] != _HEAD_DIM or key.shape[-1] != _HEAD_DIM:
        raise ValueError(f"Triton QSA requires positive dimensions and head_dim={_HEAD_DIM}")
    if query.shape[2] % key.shape[2] or query.shape[2] // key.shape[2] > _HEAD_TILE:
        raise ValueError(f"Triton QSA requires 1 to {_HEAD_TILE} query heads per KV head in equal groups")
    if (
        selected_token_ids.ndim != 3
        or selected_token_ids.shape[:2] != query.shape[:2]
        or not selected_token_ids.shape[2]
    ):
        raise ValueError("Triton QSA requires routes [batch, local queries, positive width]")
    if selected_token_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("Triton QSA requires int32 or int64 routes")
    if any(t.dtype != torch.bfloat16 for t in (query, key, value)):
        raise TypeError("Triton QSA requires BF16 Q/K/V")
    scale = _HEAD_DIM**-0.5 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Triton QSA requires a finite positive scale")
    if not query.is_cuda or any(t.device != query.device for t in (key, value, selected_token_ids)):
        raise ValueError("Triton QSA requires tensors on the same CUDA device")
    if not (_have_triton and _have_language):
        raise ImportError("backend.attn='triton' requires Triton for CUDA QSA")
    if torch.cuda.get_device_capability(query.device)[0] < 9:
        raise RuntimeError("Triton QSA requires SM90 or newer")
    return _IndexedQSA.apply(
        query.contiguous(), key.contiguous(), value.contiguous(), selected_token_ids.contiguous(), scale
    )
