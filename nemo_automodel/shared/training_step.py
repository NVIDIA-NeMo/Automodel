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


"""Batched callbacks for runtime state tied to an optimizer-step boundary."""

from collections.abc import Callable, Sequence
from weakref import ReferenceType, WeakKeyDictionary, ref

from torch import nn

_StepHook = Callable[[list[nn.Module], bool], None]
_hooks: WeakKeyDictionary[nn.Module, _StepHook] = WeakKeyDictionary()
_participants: WeakKeyDictionary[nn.Module, tuple[ReferenceType[nn.Module], ...]] = WeakKeyDictionary()


def register_step_hook(module: nn.Module, hook: _StepHook) -> None:
    """Register a module with a shared callback that does not retain the module."""
    _hooks[module] = hook
    _participants.clear()


def _notify(model_parts: Sequence[nn.Module], reset: bool) -> None:
    if not _hooks:
        return
    groups: dict[_StepHook, list[nn.Module]] = {}
    seen: set[nn.Module] = set()
    for part in model_parts:
        participants = _participants.get(part)
        if participants is None:
            participants = tuple(ref(module) for module in part.modules() if module in _hooks)
            _participants[part] = participants
        for participant in participants:
            module = participant()
            if module is not None and module not in seen:
                seen.add(module)
                groups.setdefault(_hooks[module], []).append(module)
    for hook, modules in groups.items():
        hook(modules, reset)


def begin_step(model_parts: Sequence[nn.Module]) -> None:
    """Commit the previous completed step's observations and freeze the next step's runtime state.

    Call once on all participating ranks before the first microbatch. The initial call starts cold.
    """
    _notify(model_parts, reset=False)


def reset_step_history(model_parts: Sequence[nn.Module]) -> None:
    """Discard pending observations and frozen plans when restoring or abandoning a step."""
    _participants.clear()
    _notify(model_parts, reset=True)
