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

"""CPU checks for QSA score reduction and fallback dispatch."""

import math

import pytest
import torch

from nemo_automodel.components.models.qwen3_8_flash_next import qsa_scores


@pytest.mark.parametrize("heads,dim,width", [(1, 64, 7), (4, 128, 1025), (8, 256, 63)])
def test_reduce_scores_masks_complete_blocks(heads: int, dim: int, width: int) -> None:
    """Only completed blocks are visible, including empty prefixes and a partial final tile."""
    storage = torch.randn(5, heads, width * 2, generator=torch.Generator().manual_seed(7))
    scores = storage[..., ::2]
    visible = torch.tensor([0, 1, 2, width - 1, width])
    # Preserve the original strides through ReLU. A contiguous copy can change the reduction order.
    expected = storage.clone()[..., ::2].relu_().sum(1) / math.sqrt(dim)
    for row, end in zip(expected, visible):
        row[end:] = -torch.inf

    actual = qsa_scores._reduce_qsa_scores(scores, visible, math.sqrt(dim))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_reduce_scores_without_triton(monkeypatch: pytest.MonkeyPatch) -> None:
    """Removing the optional dependency leaves the PyTorch selector usable."""
    monkeypatch.setattr(qsa_scores, "_HAVE_TRITON", False)
    scores = torch.tensor([[[3.0, -1.0], [-2.0, 1.0], [4.0, 2.0], [0.0, 3.0]]])
    actual = qsa_scores._reduce_qsa_scores(scores, torch.tensor([1]), math.sqrt(128))
    torch.testing.assert_close(actual, torch.tensor([[7.0, -torch.inf]]) / math.sqrt(128), rtol=0, atol=0)


def test_reduce_scores_launch_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the launch grid, output layout and stream device without a GPU."""
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    from torch._subclasses.fake_tensor import FakeTensorMode

    kernel = MagicMock()
    monkeypatch.setattr(qsa_scores, "_HAVE_TRITON", True)
    monkeypatch.setattr(qsa_scores, "_reduce_mask_kernel", kernel, raising=False)
    monkeypatch.setattr(qsa_scores, "triton", MagicMock(cdiv=lambda n, block: (n + block - 1) // block))
    monkeypatch.setattr(torch.version, "hip", None)
    with FakeTensorMode():
        scores = torch.empty(256, 4, 1025, device="cuda:0")
        visible = torch.empty(256, device="cuda:0", dtype=torch.long)
        device = MagicMock(return_value=nullcontext())
        monkeypatch.setattr(torch.cuda, "device", device)
        out = qsa_scores._reduce_qsa_scores(scores, visible, math.sqrt(128))
        assert out.shape == (256, 1025) and out.device == scores.device and out.dtype == scores.dtype
        device.assert_called_once_with(scores.device)
        kernel.__getitem__.assert_called_once_with((2, 256))
        kernel.__getitem__.return_value.assert_called_once_with(
            scores, visible, out, 1025, 1.0 / math.sqrt(128), 1024, num_warps=4, enable_fp_fusion=False
        )
