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

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .distill_bi_encoder import EmbeddingDistillRecipe
    from .mine_hard_negatives import MineHardNegativesRecipe
    from .train_bi_encoder import TrainBiEncoderRecipe
    from .train_cross_encoder import TrainCrossEncoderRecipe

_RECIPE_MODULES = {
    "MineHardNegativesRecipe": "mine_hard_negatives",
    "TrainBiEncoderRecipe": "train_bi_encoder",
    "TrainCrossEncoderRecipe": "train_cross_encoder",
    "EmbeddingDistillRecipe": "distill_bi_encoder",
}

__all__ = list(_RECIPE_MODULES)


def __getattr__(name: str):
    if name in _RECIPE_MODULES:
        attr = getattr(import_module(f".{_RECIPE_MODULES[name]}", __name__), name)
        globals()[name] = attr
        return attr
    if name in _RECIPE_MODULES.values():
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__, _RECIPE_MODULES.values()))
