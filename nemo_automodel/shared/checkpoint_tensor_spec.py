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

"""Stored form of a checkpoint tensor, stated by model code and checked by the checkpoint component."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CheckpointTensorSpec:
    """What one tensor must look like in a checkpoint.

    Attributes:
        dtypes: Accepted stored dtypes.
        shape: Required shape, or ``None`` when only the element count is fixed.
        num_values: Required element count when ``shape`` is ``None`` (a scale stored 0-dim or as ``[1]``).
    """

    dtypes: tuple[torch.dtype, ...]
    shape: tuple[int, ...] | None = None
    num_values: int | None = None
