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

"""Interfaces for modules that retain checkpoint-format weights during training."""

from abc import ABC, abstractmethod


class PackedParameterProvider(ABC):
    """Identify registered parameters that must keep their checkpoint dtypes."""

    @abstractmethod
    def packed_parameter_names(self) -> tuple[str, ...]:
        """Return the names of the packed weights and their scales."""


class MixedNVFP4Checkpoint:
    """Declare routed projections after validating a mixed-precision checkpoint."""

    mixed_nvfp4_experts: set[str] | None = None
