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
"""Gradient checks for the dim-0 all-gather helpers, single process and two gloo ranks."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nemo_automodel.components.loss.dist_utils import all_gather_no_grad, all_gather_with_grad

pytestmark = pytest.mark.cpu_only

_WORLD_SIZE = 2
_ROWS = 3
_HIDDEN = 4


def _rank_input(rank: int) -> torch.Tensor:
    return torch.arange(_ROWS * _HIDDEN, dtype=torch.float32).reshape(_ROWS, _HIDDEN) + 100 * rank


def _gather_step(rank: int, init_file: str, output_prefix: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=_WORLD_SIZE, timeout=timedelta(seconds=30)
    )
    try:
        x = _rank_input(rank).requires_grad_()
        gathered = all_gather_with_grad(x)
        # Rank r weighs every gathered element by r + 1, so the gather's backward must sum those weights across ranks.
        (gathered * (rank + 1)).sum().backward()
        torch.save(
            {"gathered": gathered.detach(), "grad": x.grad, "no_grad": all_gather_no_grad(x.detach())},
            f"{output_prefix}.{rank}",
        )
    finally:
        dist.destroy_process_group()


def test_all_gather_single_process_is_identity_and_passes_gradient_through():
    x = torch.randn(_ROWS, _HIDDEN, requires_grad=True)
    weights = torch.randn(_ROWS, _HIDDEN)

    gathered = all_gather_with_grad(x)
    (gathered * weights).sum().backward()

    assert gathered is x
    torch.testing.assert_close(x.grad, weights)
    assert all_gather_no_grad(x) is x


def test_all_gather_with_grad_sums_gradients_across_ranks(tmp_path):
    mp.spawn(_gather_step, args=(str(tmp_path / "rendezvous"), str(tmp_path / "result")), nprocs=_WORLD_SIZE, join=True)

    expected = torch.cat([_rank_input(rank) for rank in range(_WORLD_SIZE)])
    for rank in range(_WORLD_SIZE):
        result = torch.load(tmp_path / f"result.{rank}", weights_only=True)
        torch.testing.assert_close(result["gathered"], expected)
        torch.testing.assert_close(result["no_grad"], expected)
        # Each rank's rows receive weight 1 from rank 0 and weight 2 from rank 1.
        torch.testing.assert_close(result["grad"], torch.full((_ROWS, _HIDDEN), float(sum(range(1, _WORLD_SIZE + 1)))))
