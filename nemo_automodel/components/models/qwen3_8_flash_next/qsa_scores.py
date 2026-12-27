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

"""Score reduction for the frozen QSA indexer."""

from __future__ import annotations

import math

import torch

from nemo_automodel.shared.import_utils import safe_import

_have_triton, triton = safe_import("triton")
_have_language, tl = safe_import("triton.language")
_HAVE_TRITON = _have_triton and _have_language

if _HAVE_TRITON:

    @triton.jit(do_not_specialize=["width"])
    def _reduce_mask_kernel(
        Scores, Visible, Output, width, INV_SCALE: tl.constexpr, BLOCK: tl.constexpr
    ):  # pragma: no cover - Triton JIT executes outside Python tracing.
        """Reduce four contiguous head planes without materializing a block mask."""
        row = tl.program_id(1)
        col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = col < width
        limit = tl.load(Visible + row)
        total = tl.full([BLOCK], 0.0, tl.float32)
        # Preserve the four-head FP32 addition order. A tree reduction can change top-k ties.
        for head in tl.static_range(4):
            value = tl.load(Scores + (row * 4 + head) * width + col, mask=valid, other=0.0)
            total = total + tl.where(value < 0.0, 0.0, value)
        scaled = total * INV_SCALE
        tl.store(Output + row * width + col, tl.where(col < limit, scaled, -float("inf")), mask=valid)


def _reduce_qsa_scores(scores: torch.Tensor, visible: torch.Tensor, scale: float) -> torch.Tensor:
    """Consume a private [queries, heads, blocks] scratch tensor and mask incomplete or future blocks."""
    rows, heads, width = scores.shape
    if (
        _HAVE_TRITON
        and scores.is_cuda
        and torch.version.hip is None
        and not torch.compiler.is_compiling()
        and heads == 4
        and scale == math.sqrt(128)
        and scores.dtype == torch.float32
        and scores.is_contiguous()
        and visible.device == scores.device
        and visible.dtype == torch.int64
        and visible.shape == (rows,)
        and visible.is_contiguous()
        # Keep short documents on PyTorch and bound the grid and int32 element offsets.
        and width >= 1024
        and 2**20 <= scores.numel() < 2**31
        and rows <= 65535
    ):
        result = scores.new_empty((rows, width))
        block = 1024
        with torch.cuda.device(scores.device):
            _reduce_mask_kernel[(triton.cdiv(width, block), rows)](
                scores, visible, result, width, 1.0 / scale, block, num_warps=4, enable_fp_fusion=False
            )
        return result

    reduced = scores.relu_().sum(dim=1).div_(scale)
    blocks = torch.arange(width, device=scores.device)
    return reduced.masked_fill_(blocks.unsqueeze(0) >= visible.unsqueeze(1), -torch.inf)
