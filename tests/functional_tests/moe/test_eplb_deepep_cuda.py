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


"""Exercise replica routing and grouped projections on CUDA."""

import pytest
import torch

from tests.unit_tests.moe.test_eplb_deepep import _check_multiple_replicas, _check_single_replica


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="requires grouped BF16 GEMM on SM90 or newer",
)
@pytest.mark.parametrize("rows", [(0, 0, 1), (0, 1, 7), (127, 1, 3), (1, 0, 129)])
def test_single_replica_native_grouped_mm(rows: tuple[int, int, int]) -> None:
    """Ensure CUDA GEMM retains the full row extent even when the final owner offset is smaller."""
    _check_single_replica(rows, "both", True, True, torch.device("cuda"))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="requires grouped BF16 GEMM on SM90 or newer",
)
@pytest.mark.parametrize("rows", [(0, 0, 3, 0, 7), (128, 1, 1, 0, 5), (0, 127, 2, 3, 129)])
@pytest.mark.parametrize("recompute", [False, True])
def test_multiple_replicas_native_grouped_mm(rows: tuple[int, ...], recompute: bool) -> None:
    """Cover empty owners, repeated offsets and distinct replica gradients on CUDA."""
    _check_multiple_replicas(rows, recompute, torch.device("cuda"))
