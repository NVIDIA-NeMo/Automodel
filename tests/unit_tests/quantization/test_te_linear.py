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

import pytest
import torch

from nemo_automodel.components.quantization.te_linear import row_padded_te_linear_cls


class _StrictRowsLinear(torch.nn.Linear):
    """Stand-in for a Transformer Engine linear that, like FP8 GEMMs, rejects row counts not divisible by 16."""

    def forward(self, inp, is_first_microbatch=None, fp8_output=False, fp8_grad=False):
        rows = inp.numel() // inp.shape[-1]
        if rows % 16:
            raise ValueError(f"rows ({rows}) must be divisible by 16")
        return super().forward(inp)


@pytest.mark.parametrize("shape", [(1, 21, 8), (2, 21, 8), (3, 16, 8)])
def test_row_padded_te_linear_matches_the_plain_linear_in_output_and_gradients(shape):
    torch.manual_seed(0)
    padded = row_padded_te_linear_cls(_StrictRowsLinear)(8, 4)
    reference = torch.nn.Linear(8, 4)
    reference.load_state_dict(padded.state_dict())
    x = torch.randn(*shape)
    x_ref = x.clone().requires_grad_(True)
    x_padded = x.clone().requires_grad_(True)

    out_padded = padded(x_padded)
    out_ref = reference(x_ref)
    out_padded.sum().backward()
    out_ref.sum().backward()

    assert out_padded.shape == out_ref.shape
    assert torch.allclose(out_padded, out_ref, atol=1e-6)
    assert torch.allclose(padded.weight.grad, reference.weight.grad, atol=1e-5)
    assert torch.allclose(x_padded.grad, x_ref.grad, atol=1e-6)
