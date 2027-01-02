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
from typing import TypedDict

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.distributed.tensor_utils import to_local_if_dtensor
from nemo_automodel.components.moe.layers import Gate

_GateArgs = (
    tuple[()]
    | tuple[torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor | None]
    | tuple[torch.Tensor, torch.Tensor | None, DeviceMesh | None]
)
_GateOutput = tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]


class _RoutingState(TypedDict):
    """Rank-local reference data stored alongside the recipe checkpoint."""

    routes: list[torch.Tensor]
    input_digest: bytes | None


def _sum(values: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
    """Sum device-local FP32 [2] norm totals or int64 [3] counts in place across data and context ranks."""
    if dist.is_initialized():
        dist.all_reduce(values, group=group)
    return values


class RouterUpdate:
    """Snapshot local router shards immediately before one optimizer update."""

    def __init__(self, gates: Sequence[Gate], group: dist.ProcessGroup | None) -> None:
        self.group = group
        self.gates = gates
        self.before = [weight.clone() for weight in self._parameters()]

    def _parameters(self) -> Iterator[torch.Tensor]:
        """Yield each gate's direct parameters in storage dtype on the local device.

        Matrices have shape [local_experts, hidden] and biases or learned scales
        have shape [local_experts]. Replicated tensors retain all experts.
        Resolve views again after the step because FSDP may replace them.
        """
        for gate in self.gates:
            for parameter in gate.parameters(recurse=False):
                yield to_local_if_dtensor(parameter.detach())

    def ratio(self, *, device: torch.device) -> float:
        """Return the global L2 norm of the update relative to the old parameters.

        Keep local FP32 sums on the parameter device (CPU under FSDP offload).
        Transfer only the two scalars to the process group's communication device.
        """
        totals = self.before[0].new_zeros(2, dtype=torch.float32)
        for old, new in zip(self.before, self._parameters(), strict=True):
            old = old.float()
            totals[0] += (new.float() - old).square().sum()
            totals[1] += old.square().sum()
        delta, initial = _sum(totals.to(device=device), self.group).unbind()
        return (delta.sqrt() / initial.sqrt().clamp_min(1e-12)).item()


class RoutingReference:
    """Rank-local expert IDs for a deterministic probe, persisted with recipe state."""

    def __init__(self) -> None:
        self.routes: list[torch.Tensor] = []
        self.input_digest: bytes | None = None

    def state_dict(self) -> _RoutingState:
        """Save one CPU int32 [tokens, k] ID tensor per local gate invocation and a token digest."""
        return {"routes": self.routes, "input_digest": self.input_digest}

    def load_state_dict(self, state: _RoutingState) -> None:
        """Restore rank-local CPU int32 [tokens, k] IDs and the original token digest."""
        self.routes = state["routes"]
        self.input_digest = state["input_digest"]

    @torch.no_grad()
    def measure(
        self,
        gates: Sequence[Gate],
        input_ids: torch.Tensor,
        forward: Callable[[], None],
        group: dist.ProcessGroup | None,
        *,
        device: torch.device,
    ) -> float | None:
        """Record the initial probe or return the assignment-weighted top-k overlap.

        Fingerprint integer input_ids of shape [batch, sequence] or [tokens]
        before context sharding. The forward callback runs the same example
        on each data replica. Each context rank records only its local tokens.
        Count on the forward compute device, even when the sharded gate
        parameters reside on CPU. Keep reference IDs on CPU between probes.
        Reduce matches, valid assignments and mismatches over the supplied
        data/context group. The initial call stores a reference and returns None.
        """
        initial = self.input_digest is None
        ids = hashlib.sha256(input_ids.detach().cpu().contiguous().numpy().tobytes()).digest()
        current: list[torch.Tensor] = []
        totals = torch.zeros(3, dtype=torch.long, device=device)
        if not initial and ids != self.input_digest:
            totals[2] += 1

        def capture(
            gate: Gate,
            args: _GateArgs,
            kwargs: dict[str, torch.Tensor | DeviceMesh | torch.nn.Module | None],
            output: _GateOutput,
        ) -> None:
            """Collect local expert IDs during the no-grad probe.

            Inputs are floating [tokens, hidden] states, a [tokens] validity
            mask and an optional context mesh. An omitted mask means all tokens
            are valid. Outputs are floating weights
            and integer IDs, both [tokens, k] on the local device, plus an
            optional scalar auxiliary loss. Mark padding with the ID -1.
            """
            selected = output[1].int()
            mask = args[1] if len(args) > 1 else kwargs.get("token_mask")
            if isinstance(mask, torch.Tensor):
                selected = selected.masked_fill(~mask.bool().reshape(-1, 1), -1)
            current.append(selected)

        tracking = [gate._track_load_balance for gate in gates]
        try:
            with ExitStack() as stack:
                for gate in gates:
                    stack.callback(gate.register_forward_hook(capture, with_kwargs=True).remove)
                    gate._track_load_balance = False
                forward()
        finally:
            for gate, enabled in zip(gates, tracking, strict=True):
                gate._track_load_balance = enabled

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
