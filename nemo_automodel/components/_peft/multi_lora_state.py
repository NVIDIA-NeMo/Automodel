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

"""Slot table of a multi-LoRA model: what each slot holds and how the current batch is routed."""

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class SlotSpec:
    """Shape of one claimed adapter slot.

    Attributes:
        rank: LoRA rank of the adapter, at most the model's maximum rank.
        alpha: LoRA alpha; the adapter's update is scaled by ``alpha / rank``.
    """

    rank: int
    alpha: float


@dataclass(frozen=True)
class SlotRouting:
    """Assignment of one batch's token rows to adapter slots on this rank.

    Every adapted layer sees this rank's tokens flattened row-major to ``[tokens, features]``: a
    linear flattens its input (``input.reshape(-1, in_features)``), and an MoE layer hands its
    experts the same rows. Those rows are consecutive spans, one per listed slot in the listed
    order: span ``i`` holds ``token_counts[i]`` rows and uses slot ``slots[i]``. The code that
    builds the batch orders its tokens this way; layers never gather or scatter rows to find
    their slot.

    A slot listed with zero tokens stays in the autograd graph and receives a zero gradient, while
    an unlisted slot receives none. Under FSDP2 and expert parallelism every rank lists the same
    slots in a step, whether or not it holds tokens for them: all ranks then reduce the same
    gradients, and an expert that receives another rank's tokens has their slot in its graph.

    Attributes:
        slots: Distinct slot indices in stream order.
        token_counts: Number of token rows of each span on this rank; zero is allowed.
    """

    slots: tuple[int, ...]
    token_counts: tuple[int, ...]


@dataclass
class SlotTable:
    """Slot table of one model, shared by all of its multi-LoRA layers.

    ``AdapterSlots`` is the only writer; layers read it during forward.

    Attributes:
        max_rank: Rank every slot is allocated with.
        lora_A_init: Initialization method of the A matrices (``MultiLoRAConfig.lora_A_init``).
        specs: Adapter shape of each slot; ``None`` marks an unclaimed slot.
        routing: Routing of the batch being processed; ``None`` outside ``AdapterSlots.route``.
    """

    max_rank: int
    lora_A_init: str
    specs: list[SlotSpec | None]
    routing: SlotRouting | None = None
    # Device tensors of the installed routing, built on first use so that the layers of one step share
    # them instead of each copying the counts from the host; ``AdapterSlots.route`` empties them on exit.
    _span_offsets: dict[torch.device, torch.Tensor] = field(default_factory=dict, repr=False)
    _row_slots: dict[torch.device, torch.Tensor] = field(default_factory=dict, repr=False)

    def span_offsets(self, device: torch.device) -> torch.Tensor:
        """Return the end row of every span of the installed routing.

        Args:
            device: Device of the rows.

        Returns:
            int32 tensor of shape [routed_slots] on ``device``: the cumulative ``token_counts``, the
            group offsets ``torch._grouped_mm`` takes.

        Raises:
            RuntimeError: If no routing is installed.
        """
        if device not in self._span_offsets:
            if self.routing is None:
                raise RuntimeError("No slot routing is installed.")
            counts = torch.tensor(self.routing.token_counts, dtype=torch.int32, device=device)
            self._span_offsets[device] = counts.cumsum(dim=0, dtype=torch.int32)
        return self._span_offsets[device]

    def row_slots(self, device: torch.device) -> torch.Tensor:
        """Return the slot of every token row of the installed routing.

        Args:
            device: Device of the rows.

        Returns:
            int64 tensor of shape [tokens] on ``device``, ``tokens`` being the sum of ``token_counts``.

        Raises:
            RuntimeError: If no routing is installed.
        """
        if device not in self._row_slots:
            if self.routing is None:
                raise RuntimeError("No slot routing is installed.")
            slots = torch.tensor(self.routing.slots, device=device)
            counts = torch.tensor(self.routing.token_counts, device=device)
            self._row_slots[device] = torch.repeat_interleave(slots, counts, output_size=sum(self.routing.token_counts))
        return self._row_slots[device]

    def remove_routing(self) -> None:
        """Remove the installed routing and its device tensors."""
        self.routing = None
        self._span_offsets.clear()
        self._row_slots.clear()

    def routing_for(self, layer_name: str, num_rows: int) -> tuple[SlotRouting, list[SlotSpec]]:
        """Return the installed routing for a layer that is about to process ``num_rows`` token rows.

        Args:
            layer_name: Module path of the calling layer, used in error messages.
            num_rows: Number of token rows the layer received on this rank.

        Returns:
            The routing and the specs of its slots, in the routing's order.

        Raises:
            RuntimeError: If no routing is installed or a routed slot is not claimed.
            ValueError: If the routing's token total differs from ``num_rows``.
        """
        routing = self.routing
        if routing is None:
            raise RuntimeError(
                f"Multi-LoRA layer {layer_name!r} ran without a slot routing; run the forward and backward "
                "inside `with AdapterSlots(model).route(routing):`."
            )
        if sum(routing.token_counts) != num_rows:
            raise ValueError(
                f"Multi-LoRA layer {layer_name!r} received {num_rows} token rows on this rank, but the routing covers "
                f"{sum(routing.token_counts)} (token_counts={routing.token_counts}); the counts must sum to them."
            )
        specs = []
        for slot in routing.slots:
            spec = self.specs[slot]
            if spec is None:
                raise RuntimeError(
                    f"Multi-LoRA layer {layer_name!r} was routed to slot {slot}, which is not claimed; "
                    "do not clear a slot while a routing that lists it is installed."
                )
            specs.append(spec)
        return routing, specs
