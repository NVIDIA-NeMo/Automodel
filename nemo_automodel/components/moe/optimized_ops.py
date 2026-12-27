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

"""Memory-optimized MoE elementwise ops extracted from ``experts.py``.

Chunked custom-autograd router-weight fp32 multiply: computes the identical
fp32 math in row chunks and saves only low-precision inputs, removing the
full-size fp32 intermediates that otherwise pin ~7 GiB blocks per MoE layer
under activation checkpointing.

With ``BackendConfig.compile_router_weight`` the cores operate on the full
tensor instead of the eager chunk loop (see ``_compile_router_weight_cores``).
"""

from __future__ import annotations

import torch

_RW_CHUNK_ROWS = 8192
# Engage the chunked path only for large dispatch tensors, where the memory
# saving matters; below this the backward recompute is a net compute tax.
_RW_CHUNK_THRESHOLD = 12288


def _rw_fwd_core(x: torch.Tensor, probs: torch.Tensor, out: torch.Tensor) -> None:
    """Multiply in fp32 and round once into the destination dtype."""
    torch.mul(x.float(), probs.float(), out=out)


def _rw_bwd_x_core(grad_out: torch.Tensor, probs: torch.Tensor, x_dtype: torch.dtype) -> torch.Tensor:
    """Gradient w.r.t. ``x``: ``(grad_out * probs)`` in fp32, cast to ``x_dtype``."""
    return (grad_out.float() * probs.float()).to(x_dtype)


def _rw_bwd_probs_core(grad_out: torch.Tensor, x: torch.Tensor, probs_dtype: torch.dtype) -> torch.Tensor:
    """Gradient w.r.t. ``probs``: ``(grad_out * x).sum(-1)`` in fp32, cast to ``probs_dtype``."""
    return (grad_out.float() * x.float()).sum(dim=-1, keepdim=True).to(probs_dtype)


# Module-level dispatch targets. ``_compile_router_weight_cores`` swaps them for
# ``torch.compile`` wrappers once per process (``BackendConfig.compile_router_weight``);
# the Function below then runs each pass as one fused kernel over the whole tensor
# instead of the eager row-chunk loop (cast, multiply, cast, slice-assign per chunk).
_rw_fwd_dispatch = _rw_fwd_core
_rw_bwd_x_dispatch = _rw_bwd_x_core
_rw_bwd_probs_dispatch = _rw_bwd_probs_core
_RW_CORES_COMPILED = False


def _compile_router_weight_cores() -> None:
    """Wrap the router-weight multiply cores with ``torch.compile``.

    Runs once per process, same lazy pattern as Kimi K3's ``compile_situ``: the
    compiled functions replace the module-level dispatch targets, so every
    expert module shares one compiled kernel per pass and repeated model
    construction does not recompile. Fused kernels keep no fp32 intermediates,
    so the chunk loop (which only exists to bound eager fp32 transients) is
    skipped on this path. Numerics are allclose to eager (same fp32 math, one
    rounding to the output dtype), not guaranteed bitwise-identical.
    """
    global _rw_fwd_dispatch, _rw_bwd_x_dispatch, _rw_bwd_probs_dispatch, _RW_CORES_COMPILED
    if _RW_CORES_COMPILED:
        return
    # Specialize the hidden width while allowing the routed row count to vary.
    _rw_fwd_dispatch = torch.compile(_rw_fwd_core)
    _rw_bwd_x_dispatch = torch.compile(_rw_bwd_x_core, dynamic=True)
    _rw_bwd_probs_dispatch = torch.compile(_rw_bwd_probs_core, dynamic=True)
    _RW_CORES_COMPILED = True


class _RouterWeightMulFunction(torch.autograd.Function):
    """Register the backward edge before the multiply in _router_weight_mul.

    The returned buffer is fresh and owned by the caller until it has been
    filled. Only the two inputs can be needed by backward.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        x: torch.Tensor,
        probs: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Save the inputs needed for backward and allocate the product buffer.

        Args:
            ctx: Autograd context for the saved inputs and the dtype of ``x``.
            x: Local floating-point expert outputs of shape [tokens, hidden].
            probs: Floating-point routing probabilities of shape [tokens, 1],
                one per row of ``x`` on the same device.
            out_dtype: Floating-point dtype for the product.

        Returns:
            A fresh, uninitialized tensor of shape [tokens, hidden] with dtype
            ``out_dtype`` on the device of ``x``. ``_router_weight_mul`` fills it.
        """
        # Constant routing probabilities need no gradient, so avoid pinning x for backward.
        ctx.save_for_backward(x if ctx.needs_input_grad[1] else None, probs)
        ctx.x_dtype = x.dtype
        return x.new_empty(x.shape, dtype=out_dtype)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        """Compute router-weight gradients in fp32, reducing over the hidden axis for ``probs``.

        Args:
            ctx: Autograd context holding ``probs``, the dtype of ``x``, and ``x``
                when ``probs`` requires a gradient.
            grad_out: Local upstream gradient of shape [tokens, hidden] with
                the product's dtype and device.

        Returns:
            A tuple ``(grad_x, grad_probs, None)``. ``grad_x`` has shape [tokens, hidden]
            and ``grad_probs`` has shape [tokens, 1]. Each gradient matches its
            input's dtype and device, or is ``None`` if that input needs no gradient.
            The final ``None`` corresponds to ``out_dtype``.
        """
        x, probs = ctx.saved_tensors
        grad_x = None
        grad_p = None
        if _RW_CORES_COMPILED and grad_out.shape[0] > 0:
            if x is not None:
                grad_p = _rw_bwd_probs_dispatch(grad_out, x, probs.dtype)
                # The gate gradient is the last reader of the expert output. Release
                # its storage before allocating the equally large input gradient.
                # Autograd preserves the saved tensors when the graph is retained.
                del x
                if not torch.compiler.is_compiling():
                    ctx.maybe_clear_saved_tensors()
            if ctx.needs_input_grad[0]:
                grad_x = _rw_bwd_x_dispatch(grad_out, probs, ctx.x_dtype)
            return grad_x, grad_p, None
        if ctx.needs_input_grad[0]:
            grad_x = torch.empty(grad_out.shape, dtype=ctx.x_dtype, device=grad_out.device)
        if x is not None:
            grad_p = torch.empty_like(probs)
        for s in range(0, grad_out.shape[0], _RW_CHUNK_ROWS):
            e = min(s + _RW_CHUNK_ROWS, grad_out.shape[0])
            g = grad_out[s:e].float()
            if grad_x is not None:
                grad_x[s:e] = (g * probs[s:e].float()).to(grad_x.dtype)
            if grad_p is not None:
                grad_p[s:e] = (g * x[s:e].float()).sum(dim=-1, keepdim=True).to(probs.dtype)
        return grad_x, grad_p, None


def _router_weight_mul(x: torch.Tensor, probs: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Multiply each local expert output by its routing probability in fp32.

    PyTorch runs saved-tensor hooks when ``Function.apply`` returns. If these are
    the last tensors needed by a non-reentrant checkpoint, early stop skips the
    multiply during replay. If a later op saves another tensor, replay fills
    the product just like the original forward.

    Args:
        x: Local floating-point expert outputs of shape [tokens, hidden].
        probs: Floating-point routing probabilities of shape [tokens, 1],
            one per row of ``x`` on the same device.
        out_dtype: Floating-point dtype for the product.

    Returns:
        A new tensor of shape [tokens, hidden] on the device of ``x``, with
        the fp32 product cast to ``out_dtype``.
    """
    out = _RouterWeightMulFunction.apply(x, probs, out_dtype)
    with torch.no_grad():
        if _RW_CORES_COMPILED and x.shape[0] > 0:
            _rw_fwd_dispatch(x, probs, out)
        else:
            for start in range(0, x.shape[0], _RW_CHUNK_ROWS):
                rows = slice(start, start + _RW_CHUNK_ROWS)
                _rw_fwd_core(x[rows], probs[rows], out[rows])
    return out


def _apply_router_weight_fp32(
    output2: torch.Tensor,
    permuted_probs: torch.Tensor,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Apply routing probabilities to expert outputs with fp32 arithmetic.

    Large 2-D row-aligned inputs go through the chunked custom Function so
    autograd does not retain full-size fp32 intermediates; every other shape
    keeps the plain eager multiply (bitwise-identical result).

    Args:
        output2: Expert down-projection outputs of shape [tokens, hidden].
        permuted_probs: Routing probabilities broadcastable against
            ``output2``, typically of shape [tokens, 1].
        compute_dtype: Output dtype.

    Returns:
        ``(output2 * permuted_probs)`` computed in fp32 and cast to
        ``compute_dtype``, with ``output2``'s broadcast shape.
    """
    if (
        output2.dim() == 2
        and permuted_probs.dim() == 2
        and permuted_probs.shape[0] == output2.shape[0]
        and permuted_probs.shape[1] == 1
        and output2.shape[0] > _RW_CHUNK_THRESHOLD
    ):
        return _router_weight_mul(output2, permuted_probs, compute_dtype)
    return (output2.float() * permuted_probs.float()).to(compute_dtype)
