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

"""Exact score and route parity for the four-head CUDA indexer."""

import math

import pytest
import torch

from nemo_automodel.components.models.qwen3_8_flash_next import qsa_scores
from nemo_automodel.components.models.qwen3_8_flash_next.qsa import select_qsa_token_ids

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or not qsa_scores._HAVE_TRITON,
    reason="Requires CUDA and Triton",
)


@pytest.mark.parametrize("width", [1024, 1025, 8192])
def test_fused_scores_and_ordered_topk(width: int) -> None:
    """Exercise uneven tiles, ties at the cutoff, and near-equal scores."""
    rows = 256
    scores = torch.randn(rows, 4, width, device="cuda", generator=torch.Generator(device="cuda").manual_seed(13))
    scores[0].zero_()
    scores[1, :, :511] = 2
    scores[1, :, 511:] = 1
    scores[2].fill_(1)
    scores[2, 0] += torch.arange(width, device="cuda") * 2**-22
    visible = torch.arange(rows, device="cuda") + 513
    visible[:3] = width
    visible[-3:] = torch.tensor([0, 1, width - 1], device="cuda")
    scale = math.sqrt(128)
    expected = scores.relu().sum(1).div_(scale)
    expected.masked_fill_(torch.arange(width, device="cuda")[None, :] >= visible[:, None], -torch.inf)
    actual = qsa_scores._reduce_qsa_scores(scores, visible, scale)
    # The fallback consumes the input via relu_ while the fused path only reads it.
    assert (scores < 0).any()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(actual.topk(512).indices, expected.topk(512).indices)


def test_fused_cp_offset_matches_unfused_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare expanded block IDs and causal tails with nonzero global offsets."""
    generator = torch.Generator(device="cuda").manual_seed(15)
    queries = torch.randn(1, 257, 4, 128, device="cuda", generator=generator)
    keys = torch.randn(1, 1025, 1, 128, device="cuda", generator=generator)
    lengths = torch.tensor([4100], device="cuda")

    def select() -> torch.Tensor:
        return select_qsa_token_ids(
            queries,
            keys,
            lengths,
            token_budget=2048,
            compress_ratio=4,
            query_position_offset=3843,
            global_sequence_length=4100,
        )

    actual = select()
    monkeypatch.setattr(qsa_scores, "_HAVE_TRITON", False)
    assert torch.equal(actual, select())
