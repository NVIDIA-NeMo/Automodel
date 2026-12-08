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

"""Per-step loop counts of looped language models (mixed-depth training), drawn by the trainer.

A looped LM runs its recurrent block a variable number of times. A model with a loop schedule keeps no per-step
state: the trainer draws the loop count of every training step and passes it to the step's training forwards as
``num_loops``.
"""

from typing import Protocol

__all__ = ["LoopCountSchedule", "LoopScheduled"]


class LoopCountSchedule(Protocol):
    """Loop count of a data-parallel rank at a training step."""

    def __call__(self, step: int, dp_rank: int, dp_size: int) -> int:
        """Return the loop count.

        Args:
            step: Training step (the trainer's step counter, which a resumed run restores).
            dp_rank: This rank's index in the data-parallel group without context parallelism.
            dp_size: Size of that group.

        Returns:
            The number of recurrent loops this rank runs at ``step``.
        """
        ...


class LoopScheduled:
    """A looped LM whose trainer draws the recurrent loop count of every training step.

    Once per step the trainer calls ``loop_schedule(step, dp_rank, dp_size)``, passes the result as ``num_loops`` to
    every training forward of the step and logs it as ``num_loops``. With ``loop_schedule`` ``None`` the trainer
    passes no ``num_loops`` and the model runs its default loop count.
    """

    loop_schedule: LoopCountSchedule | None
