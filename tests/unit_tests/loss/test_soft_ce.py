# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Test the position-mask contract at the soft cross-entropy entry points."""

from collections.abc import Callable

import pytest
import torch

from nemo_automodel.components.loss.soft_ce import masked_soft_cross_entropy
from nemo_automodel.components.loss.triton.soft_cross_entropy import HAVE_TRITON, fused_soft_cross_entropy

_CUDA_ONLY = pytest.mark.skipif(not (HAVE_TRITON and torch.cuda.is_available()), reason="requires CUDA and Triton")


@pytest.mark.parametrize(
    "device,loss_fn",
    [
        ("cpu", masked_soft_cross_entropy),
        pytest.param("cuda", masked_soft_cross_entropy, marks=_CUDA_ONLY),
        pytest.param("cuda", fused_soft_cross_entropy, marks=_CUDA_ONLY),
    ],
    ids=["pytorch", "cuda-wrapper", "cuda-direct"],
)
@pytest.mark.parametrize("seq_len", [1, 3])
def test_aligned_mask_ranks_match(
    device: str, loss_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor], seq_len: int
) -> None:
    """An aligned 2D mask selects the same positions and gradients as the 3D form."""
    logits = torch.arange(2 * seq_len * 3, dtype=torch.float32, device=device).remainder(7).view(2, seq_len, 3)
    target_probs = torch.tensor([0.1, 0.3, 0.6], device=device).expand_as(logits)
    mask = torch.arange(2 * seq_len, device=device).view(2, seq_len) % 2 == 0
    logits.requires_grad_()
    loss = loss_fn(logits, target_probs, mask)
    (grad,) = torch.autograd.grad(loss, logits)
    canonical_loss = loss_fn(logits, target_probs, mask.unsqueeze(-1))
    (canonical_grad,) = torch.autograd.grad(canonical_loss, logits)

    torch.testing.assert_close(loss, canonical_loss)
    torch.testing.assert_close(grad, canonical_grad)
    assert torch.count_nonzero(grad[~mask]) == 0
    assert torch.count_nonzero(grad[mask]) > 0


def test_rejects_broadcast_mask_on_cpu() -> None:
    logits = torch.zeros(2, 3, 4)
    target_probs = torch.full_like(logits, 0.25)
    with pytest.raises(ValueError, match="position_mask must have shape"):
        masked_soft_cross_entropy(logits, target_probs, torch.ones(1, 3))
