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

"""Refresh of optimizer state that is copied from the model weights.

Some optimizers copy weights into their own state at construction (float32 masters, row norms) and write that state
back in ``step``. Loading weights afterwards makes the copy stale. The builder of such an optimizer registers the
operation that copies the weights again; the checkpointer runs it after a load that restores no optimizer state.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TypeVar
from weakref import WeakKeyDictionary

import torch

__all__ = ["refresh_from_weights", "register_weight_refresh"]

_OptimizerT = TypeVar("_OptimizerT", bound=torch.optim.Optimizer)

# Each entry belongs to one optimizer and is dropped with it. Values are unbound operations, so they hold no reference.
_REFRESHES: WeakKeyDictionary[torch.optim.Optimizer, Callable[..., None]] = WeakKeyDictionary()


def register_weight_refresh(optimizer: _OptimizerT, refresh: Callable[[_OptimizerT], None]) -> _OptimizerT:
    """Register how ``optimizer`` copies the current model weights into its state again.

    Args:
        optimizer: Optimizer whose state holds values copied from the model weights.
        refresh: Operation that takes the optimizer, normally its unbound method (``Muown.reset_master_weights``).

    Returns:
        ``optimizer`` itself.
    """
    _REFRESHES[optimizer] = refresh
    return optimizer


def refresh_from_weights(optimizers: Iterable[torch.optim.Optimizer]) -> None:
    """Run the registered refresh of each optimizer; optimizers without one are left unchanged."""
    for optimizer in optimizers:
        refresh = _REFRESHES.get(optimizer)
        if refresh is not None:
            refresh(optimizer)
