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


"""Training EPLB extension points, independent of model classes and token dispatch.

Register a factory on every rank before building BackendConfig. Names select factories,
never import paths supplied by a recipe. No communication library is imported here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import torch
import torch.distributed as dist

WeightPair = tuple[torch.Tensor, torch.Tensor]
ProjectionShape = tuple[int, int]


class EPLBPlanner(Protocol):
    """Produce a physical placement on the current stream, once per routed forward."""

    def route(self, logical: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Place a private int64 [tokens, top_k] tensor of current expert IDs.

        Return physical IDs of the same shape and an int32 [group_size, slots]
        mapping of replica slots to global logical experts. On rank r, physical
        IDs start at r * (local + slots). The first local entries are the
        original experts. Preserve -1 padding in IDs and use -1 for unused slots.
        All ranks must agree on the map. The caller snapshots reusable outputs.
        """
        ...

    def close(self) -> None:
        """Release collective resources before the process group is destroyed."""
        ...


class EPLBEvent(Protocol):
    """Completion of a transfer, ordered on the caller's current CUDA stream."""

    def wait(self) -> None:
        """Order subsequent work on this stream after the transfer."""
        ...


class EPLBTransport(Protocol):
    """Transfer replicas within one EP group using a reusable pair of staging areas.

    Each weights tensor is BF16 [slots, *projection_shape]. Each grads tensor
    is FP32 [slots, product(projection_shape)]. Both are on the local device.
    Keep tensor storage and outstanding operations alive through the matching wait.
    """

    weights: WeightPair
    grads: WeightPair
    index_dtype: torch.dtype

    def prefetch_weights(self, owners: WeightPair, mapping: torch.Tensor) -> EPLBEvent:
        """Fill self.weights using the two supplied owner banks.

        For each nonnegative mapping[r, slot], divmod by owners[0].size(0)
        gives the source rank and row in both banks. Skip -1 entries.
        Torch supplies all local experts. TE packs only requested experts,
        so the bank width and row numbers may change on every visit.
        """
        ...

    def reduce_grads(self, staging: torch.Tensor, scratch: torch.Tensor, mapping: torch.Tensor) -> EPLBEvent:
        """Add FP32 replica gradients to the compact owner accumulator in place.

        mapping[r, slot] is -1 or owner_rank * scratch.size(0) + compact_row.
        scratch is pre-seeded with the local gradients of touched experts.
        Add every mapped slot, including repeated destinations. All ranks
        participate even when their own slots are empty.
        """
        ...

    def close(self) -> None:
        """Release collective resources before the process group is destroyed."""
        ...


PlannerFactory = Callable[[dist.ProcessGroup, int, int], EPLBPlanner]
TransportFactory = Callable[[dist.ProcessGroup, int, ProjectionShape, ProjectionShape], EPLBTransport]
_PLANNERS: dict[str, PlannerFactory] = {}
_TRANSPORTS: dict[str, TransportFactory] = {}
_BUILTINS = ("ultraep", "deepep")


def _check_name(name: str, taken: bool) -> None:
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError("An EPLB backend name must be a nonempty identifier")
    if name in _BUILTINS or taken:
        raise ValueError(f"EPLB backend {name!r} is already registered")


def register_eplb_planner(name: str, factory: PlannerFactory) -> None:
    """Register a planner factory accepting (group, local_expert_count, replica_slots)."""
    _check_name(name, name in _PLANNERS)
    if not callable(factory):
        raise TypeError("An EPLB planner factory must be callable")
    _PLANNERS[name] = factory


def register_eplb_transport(name: str, factory: TransportFactory) -> None:
    """Register a transport factory accepting (group, replica_slots, up_shape, down_shape)."""
    _check_name(name, name in _TRANSPORTS)
    if not callable(factory):
        raise TypeError("An EPLB transport factory must be callable")
    _TRANSPORTS[name] = factory


def validate_eplb_backends(planner: str, transport: str) -> None:
    """Reject unsupported combinations before allocating distributed buffers."""
    if not isinstance(planner, str) or (planner not in _BUILTINS and planner not in _PLANNERS):
        raise ValueError(f"Unknown eplb_planner {planner!r}. Register it before creating BackendConfig.")
    if not isinstance(transport, str) or (transport not in _BUILTINS and transport not in _TRANSPORTS):
        raise ValueError(f"Unknown eplb_transport {transport!r}. Register it before creating BackendConfig.")
    if transport == "ultraep" and planner != "ultraep":
        raise ValueError("UltraEP transfer requires the UltraEP planner and its unmodified placement")
    if planner == "deepep" and transport != "deepep":
        raise ValueError("The DeepEP planner needs the DeepEP transport's shared buffer")
