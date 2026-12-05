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

"""Read the MoE routing traces that training writes with ``moe_metrics.routing_trace``.

Every rank writes ``routing_trace_rank<rank>.jsonl`` with one JSON record per line and
``routing_trace_rank<rank>.bin`` holding the float32 tensors the records point to:

- ``{"kind": "routing", "step", "layer", "module", "rank", "microbatch", "num_tokens",
  "num_experts", "topk", "token_mask", "top_indices"[, "logits"][, "hidden_states"]}``
  for the leading tokens of one microbatch of one layer;
- ``{"kind": "router_weight", "step", "layer", "module", "rank", "weight"}`` for the router
  weight of a traced layer, written by one rank per traced step.

Tensor fields are ``{"offset": bytes, "shape": [...], "dtype": "float32"}`` into the sidecar.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TensorLocation = Mapping[str, int | str | list[int]]


@dataclass(frozen=True, kw_only=True)
class RoutingRecord:
    """Routing decisions of the leading tokens of one microbatch of one layer on one rank.

    Attributes:
        step: Optimizer step.
        layer: Layer label (the backbone layer index, or for example ``mtp_0``).
        module: Qualified module name of the gate.
        rank: Global rank that wrote the record.
        microbatch: Index of the gate's training forward within the step on that rank.
        num_tokens: Tokens of the microbatch on that rank; the record holds the leading ``n`` of them.
        num_experts: Routed experts of the layer (``E``).
        token_mask: Bool array [n]; true for tokens that are not padding.
        top_indices: Int64 array [n, K] of the routed experts.
        logits: Float32 array [n, E] of router logits, or ``None`` when not traced.
        hidden_states: Float32 array [n, hidden] of router inputs, or ``None`` when not traced.
    """

    step: int
    layer: str
    module: str
    rank: int
    microbatch: int
    num_tokens: int
    num_experts: int
    token_mask: np.ndarray
    top_indices: np.ndarray
    logits: np.ndarray | None
    hidden_states: np.ndarray | None


@dataclass(frozen=True, kw_only=True)
class RouterWeight:
    """Router weight of one layer at one traced step.

    Attributes:
        step: Optimizer step.
        layer: Layer label.
        module: Qualified module name of the gate.
        weight: Float32 array [E, hidden]; router logits are ``hidden_states @ weight.T``.
    """

    step: int
    layer: str
    module: str
    weight: np.ndarray


@dataclass(frozen=True, kw_only=True)
class RoutingTrace:
    """Every record of a trace directory.

    Attributes:
        routing: Routing records of every rank, ordered by rank and then as written.
        router_weights: Router weights keyed by ``(step, layer)``.
    """

    routing: tuple[RoutingRecord, ...]
    router_weights: Mapping[tuple[int, str], RouterWeight]


def _tensor(sidecar: np.ndarray, location: TensorLocation) -> np.ndarray:
    """Return the float32 array a record's tensor field points to (a view of the memory-mapped sidecar)."""
    if location["dtype"] != "float32":
        raise ValueError(f"Unsupported routing-trace tensor dtype {location['dtype']!r}")
    shape = [int(size) for size in location["shape"]]
    start = int(location["offset"]) // 4
    return sidecar[start : start + math.prod(shape)].reshape(shape)


def read_routing_trace(directory: Path) -> RoutingTrace:
    """Read the routing traces of every rank in ``directory``.

    Args:
        directory: Directory holding ``routing_trace_rank*.jsonl`` and their ``.bin`` sidecars.

    Returns:
        The trace; tensors are read-only views of the memory-mapped sidecars.

    Raises:
        FileNotFoundError: If the directory holds no routing trace.
    """
    logs = sorted(directory.glob("routing_trace_rank*.jsonl"))
    if not logs:
        raise FileNotFoundError(f"No routing_trace_rank*.jsonl files in {directory}")
    routing: list[RoutingRecord] = []
    weights: dict[tuple[int, str], RouterWeight] = {}
    for log in logs:
        sidecar_path = log.with_suffix(".bin")
        sidecar = (
            np.memmap(sidecar_path, dtype=np.float32, mode="r")
            if sidecar_path.exists() and sidecar_path.stat().st_size
            else np.empty(0, dtype=np.float32)
        )
        for line in log.read_text().splitlines():
            record = json.loads(line)
            if record["kind"] == "router_weight":
                weights[(record["step"], record["layer"])] = RouterWeight(
                    step=record["step"],
                    layer=record["layer"],
                    module=record["module"],
                    weight=_tensor(sidecar, record["weight"]),
                )
                continue
            routing.append(
                RoutingRecord(
                    step=record["step"],
                    layer=record["layer"],
                    module=record["module"],
                    rank=record["rank"],
                    microbatch=record["microbatch"],
                    num_tokens=record["num_tokens"],
                    num_experts=record["num_experts"],
                    token_mask=np.asarray(record["token_mask"], dtype=bool),
                    top_indices=np.asarray(record["top_indices"], dtype=np.int64).reshape(-1, record["topk"]),
                    logits=_tensor(sidecar, record["logits"]) if "logits" in record else None,
                    hidden_states=_tensor(sidecar, record["hidden_states"]) if "hidden_states" in record else None,
                )
            )
    return RoutingTrace(routing=tuple(routing), router_weights=weights)
