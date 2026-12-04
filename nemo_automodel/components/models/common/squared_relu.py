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

"""ReLU squared for non-gated MLPs, through Transformer Engine's kernels where they apply."""

from __future__ import annotations

from functools import lru_cache
from types import ModuleType

import torch
import torch.nn.functional as F

from nemo_automodel.shared.import_utils import safe_import, safe_import_te

_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@lru_cache(maxsize=1)
def _transformer_engine() -> ModuleType | None:
    """Return Transformer Engine's kernel module, or None when Transformer Engine does not load."""
    if not safe_import_te()[0]:
        return None
    available, module = safe_import("transformer_engine_torch")
    return module if available else None


class _SquaredReLU(torch.autograd.Function):
    """ReLU squared through Transformer Engine's ``srelu`` and ``dsrelu`` kernels."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: torch.Tensor) -> torch.Tensor:
        """Return ``relu(x) ** 2`` and save ``x`` for the backward.

        Args:
            ctx: Autograd context; saves ``x``.
            x: Contiguous CUDA tensor of shape [rows, width] in BF16, FP16 or FP32.

        Returns:
            A new tensor with the shape and dtype of ``x``.
        """
        ctx.save_for_backward(x)
        return _transformer_engine().srelu(x, None)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor) -> torch.Tensor:
        """Return the gradient of ``x``: ``2 * relu(x) * grad_output``.

        Args:
            ctx: Autograd context of the forward.
            grad_output: Gradient of the output, shape [rows, width], any strides.

        Returns:
            A new tensor with the shape and dtype of ``x``.
        """
        (x,) = ctx.saved_tensors
        return _transformer_engine().dsrelu(grad_output.contiguous(), x, None)


def squared_relu(x: torch.Tensor) -> torch.Tensor:
    """Return ``relu(x) ** 2`` in the dtype of ``x``.

    A CUDA tensor in BF16, FP16 or FP32 runs through Transformer Engine's kernels, one per direction, which
    keep ``x`` alone for the backward. The values and the gradient are those of the eager chain
    ``F.relu(x).pow(2)`` bit for bit. Every other tensor, and every tensor where Transformer Engine does not
    load, takes the eager chain.

    Args:
        x: Tensor of shape [..., width], any strides.

    Returns:
        A new tensor with the shape and dtype of ``x``.
    """
    if x.is_cuda and x.numel() and x.dtype in _KERNEL_DTYPES and _transformer_engine() is not None:
        # The kernels read rows of consecutive elements; a reshape can leave a strided view.
        return _SquaredReLU.apply(x.reshape(-1, x.shape[-1]).contiguous()).view(x.shape)
    return F.relu(x).pow(2)
