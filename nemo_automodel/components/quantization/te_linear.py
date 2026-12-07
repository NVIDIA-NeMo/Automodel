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

"""Row alignment for Transformer Engine FP8 linear layers."""

import torch
from torch import nn

_FP8_ROW_MULTIPLE = 16


def row_padded_te_linear_cls(te_linear_cls: type[nn.Module]) -> type[nn.Module]:
    """Return ``te_linear_cls`` extended to pad its input rows to a multiple of 16.

    FP8 GEMMs need the product of all leading input dimensions to be divisible by 8 (16 for the block-scaling recipes).
    Zero-padding the input rows preserves the linear projection and its gradients for the original rows.
    The extra rows are sliced off the output.

    Args:
        te_linear_cls: The Transformer Engine ``Linear`` class.

    Returns:
        A subclass of the supplied linear class that pads and unpads the rows.
    """

    # The caller supplies the runtime base so Transformer Engine remains optional.
    class RowPaddedTELinear(te_linear_cls):  # ty: ignore[unsupported-base]
        def forward(
            self,
            inp: torch.Tensor,
            is_first_microbatch: bool | None = None,
            fp8_output: bool | None = False,
            fp8_grad: bool | None = False,
        ) -> torch.Tensor:
            """Run the linear on ``inp`` padded to a multiple of 16 rows.

            Args:
                inp: Input of shape ``[..., in_features]``; all leading dimensions are flattened into rows.
                is_first_microbatch: Passed to Transformer Engine's ``Linear.forward``.
                fp8_output: Passed to Transformer Engine's ``Linear.forward``.
                fp8_grad: Passed to Transformer Engine's ``Linear.forward``.

            Returns:
                Output of shape ``[..., out_features]``, without the padding rows.
            """
            rows = inp.numel() // inp.shape[-1]
            pad = -rows % _FP8_ROW_MULTIPLE
            if pad == 0 or inp.ndim < 2:
                return super().forward(
                    inp, is_first_microbatch=is_first_microbatch, fp8_output=fp8_output, fp8_grad=fp8_grad
                )
            padded = torch.nn.functional.pad(inp.reshape(rows, inp.shape[-1]), (0, 0, 0, pad))
            out = super().forward(
                padded, is_first_microbatch=is_first_microbatch, fp8_output=fp8_output, fp8_grad=fp8_grad
            )[:rows]
            return out.reshape(*inp.shape[:-1], out.shape[-1])

    return RowPaddedTELinear
