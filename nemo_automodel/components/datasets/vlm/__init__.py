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

"""Load native VLM factories on demand so tensor-only packing workers stay lightweight."""

from importlib import import_module
from types import FunctionType, ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .datasets import (
        PreTokenizedDatasetWrapper,
        RobustDatasetWrapper,
        make_cord_v2_dataset,
        make_meta_dataset,
        make_rdr_dataset,
        make_unimm_chat_dataset,
    )
    from .mock import build_mock_vlm_dataset
    from .samplers import LengthGroupedSampler

__all__ = [
    "make_rdr_dataset",
    "make_cord_v2_dataset",
    "make_unimm_chat_dataset",
    "make_meta_dataset",
    "build_mock_vlm_dataset",
    "PreTokenizedDatasetWrapper",
    "RobustDatasetWrapper",
    "LengthGroupedSampler",
]

# These submodules were also available as package attributes before lazy loading.
_SUBMODULES = {"datasets", "mock", "samplers"}


def __getattr__(name: str) -> type | FunctionType | ModuleType:
    """Resolve each public export from its owning module on first access."""
    if name in _SUBMODULES:
        return import_module(f".{name}", __name__)
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = {"build_mock_vlm_dataset": ".mock", "LengthGroupedSampler": ".samplers"}.get(name, ".datasets")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include public factories, classes and submodules before they are loaded."""
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)
