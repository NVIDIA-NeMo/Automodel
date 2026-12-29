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


"""Step-level changes to router weights and fixed-input expert selections."""

import hashlib
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from nemo_automodel.components.moe.layers import Gate


def _local(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.detach()
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _sum(values: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(values, group=group)
    return values


class RouterUpdate:
    """Snapshot local router shards immediately before one optimizer update."""

    def __init__(self, gates: Sequence[Gate], group: dist.ProcessGroup | None):
        self.group = group
        self.gates = gates
        self.before = [weight.clone() for weight in self._parameters()]

    def _parameters(self) -> Iterator[torch.Tensor]:
        # Resolve parameters again after the step because FSDP can replace views.
        for gate in self.gates:
            yield _local(gate.weight)
            if gate.bias is not None:
                yield _local(gate.bias)

    def ratio(self) -> float:
        """Return the global L2 norm of the update relative to the old parameters."""
        totals = self.before[0].new_zeros(2, dtype=torch.float32)
        for old, new in zip(self.before, self._parameters(), strict=True):
            old = old.float()
            totals[0] += (new.float() - old).square().sum()
            totals[1] += old.square().sum()
        delta, initial = _sum(totals, self.group).unbind()
        return (delta.sqrt() / initial.sqrt().clamp_min(1e-12)).item()


class RoutingReference:
    """Rank-local expert IDs for a deterministic probe, persisted with recipe state."""

    checkpoint_per_rank = True

    def __init__(self) -> None:
        self.routes: list[torch.Tensor] = []
        self.input_digest: bytes | None = None

    def state_dict(self) -> dict[str, Any]:
        """Save a fingerprint instead of the raw probe tokens."""
        return {"routes": self.routes, "input_digest": self.input_digest}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore the initial routes, never rebase on resumed weights."""
        self.routes = state["routes"]
        self.input_digest = state["input_digest"]

    @torch.no_grad()
    def measure(
        self,
        gates: Sequence[Gate],
        input_ids: torch.Tensor,
        forward: Callable[[], None],
        group: dist.ProcessGroup | None,
    ) -> float | None:
        """Record the initial probe or return the assignment-weighted top-k overlap."""
        initial = self.input_digest is None
        ids = hashlib.sha256(input_ids.detach().cpu().contiguous().numpy().tobytes()).digest()
        current = []
        totals = _local(gates[0].weight).new_zeros(3, dtype=torch.long)
        if not initial and ids != self.input_digest:
            totals[2] += 1

        def capture(gate, args, kwargs, output):
            # Only active during the no-grad probe, never during backward recomputation.
            selected = output[1].int()
            mask = args[1] if len(args) > 1 else kwargs["token_mask"]
            if mask is not None:
                selected = selected.masked_fill(~mask.bool().reshape(-1, 1), -1)
            current.append(selected)

        with ExitStack() as stack:
            for gate in gates:
                stack.callback(gate.register_forward_hook(capture, with_kwargs=True).remove)
                # Keep the training batch's native load metrics intact.
                stack.callback(setattr, gate, "_track_load_balance", gate._track_load_balance)
                gate._track_load_balance = False
            forward()

        if not current or (not initial and len(current) != len(self.routes)):
            totals[2] += 1
        for i, selected in enumerate(current):
            valid = selected >= 0
            totals[1] += valid.sum()
            if initial or i >= len(self.routes):
                continue
            ref = self.routes[i].to(selected.device)
            if ref.shape != selected.shape:
                totals[2] += 1
                continue
            totals[2] += (valid != (ref >= 0)).sum()
            # Search sorted IDs without materializing a tokens x k x k matrix.
            ordered = ref.sort(dim=-1).values
            positions = torch.searchsorted(ordered, selected.contiguous()).clamp_max_(selected.size(-1) - 1)
            totals[0] += ((ordered.gather(-1, positions) == selected) & valid).sum()
        matches, count, mismatch = _sum(totals, group).tolist()
        if mismatch or count == 0:
            raise ValueError("Router probe changed inputs, masks or routing shape, or has no valid assignments")
        if initial:
            self.input_digest = ids
            self.routes = [route.cpu() for route in current]
            return None
        return matches / count
