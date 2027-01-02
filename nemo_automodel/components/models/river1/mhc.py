# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""River-1 bindings to DeepSeek TileKernels mHC operations.

The projection and gate equations stay in River1MHC. The post operation
returns ordinary PyTorch gradients instead of exchanging gradient buffers
through storage attributes across autograd nodes.
"""

import torch
from torch import Tensor

from nemo_automodel.components.models.common.sinkhorn import is_tile_kernels_sinkhorn_available
from nemo_automodel.shared.import_utils import safe_import_from

_HAS_PRE, _pre = safe_import_from("tile_kernels.modeling.mhc.ops", "mhc_pre_apply_mix")
_HAS_POST, _post = safe_import_from("tile_kernels.mhc.post_kernel", "mhc_post_fwd")
_HAS_POST_BWD, _post_bwd = safe_import_from("tile_kernels.mhc.post_kernel", "mhc_post_bwd")


def tile_mhc_available() -> bool:
    """Check for both directions of the TileKernels operations used by River."""
    return _HAS_PRE and _HAS_POST and _HAS_POST_BWD and is_tile_kernels_sinkhorn_available()


def tile_read(x: Tensor, weights: Tensor) -> Tensor:
    """Reduce BF16 streams [B,S,4,H] with FP32 weights [B,S,4] to [B,S,H]."""
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.size(-2) != 4:
        raise ValueError("River-1 TileKernels mHC requires four BF16 streams on CUDA")
    output = _pre(x.contiguous(), weights.unsqueeze(-1).contiguous())
    if output.requires_grad:
        # The TileKernels pre-mix backward views d_read as a dense [B*S,H] matrix.
        output.register_hook(Tensor.contiguous)
    return output


class TilePost(torch.autograd.Function):
    """Mix four streams without sharing a gradient buffer with the pre-mix operation."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        x: Tensor,
        branch: Tensor,
        post: Tensor,
        comb: Tensor,
    ) -> Tensor:
        """Apply comb[source,destination] and the gated branch to BF16 residual streams."""
        args = (branch.contiguous(), x.contiguous(), post.unsqueeze(-1).contiguous(), comb.contiguous())
        ctx.save_for_backward(*args)
        return _post(*args)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return all gradients to autograd, including the independent residual path."""
        dbranch, dx, dpost, dcomb = _post_bwd(*ctx.saved_tensors, grad, fuse_grad_acc=False)
        return dx, dbranch, dpost.squeeze(-1), dcomb
