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

"""Compatibility patches for legacy v4-style transformer models."""

from importlib import import_module
from typing import TYPE_CHECKING

from nemo_automodel._transformers.v4_patches.kv_sharing import (
    install_kv_sharing_holder,
    should_install_kv_sharing_holder,
)
from nemo_automodel._transformers.v4_patches.layer_types import (
    install_layer_types_patch_hook,
    patch_allowed_layer_types,
)

if TYPE_CHECKING:
    from .rotary import fix_rotary_embeddings, should_fix_rotary_embeddings

__all__ = [
    "fix_rotary_embeddings",
    "install_kv_sharing_holder",
    "install_layer_types_patch_hook",
    "patch_allowed_layer_types",
    "should_fix_rotary_embeddings",
    "should_install_kv_sharing_holder",
]


def __getattr__(name: str):
    # The layer-type hook runs at package startup. Only the rotary patches need torch.
    if name == "rotary":
        return import_module(".rotary", __name__)
    if name in ("fix_rotary_embeddings", "should_fix_rotary_embeddings"):
        attr = getattr(import_module(".rotary", __name__), name)
        globals()[name] = attr
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*__all__, "kv_sharing", "layer_types", "rotary"])
