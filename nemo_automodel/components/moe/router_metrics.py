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

"""Per-step router metrics, expert-load dumps and routing traces of MoE training.

:class:`MoEMetricsConfig` is the ``moe_metrics`` recipe section; its ``build`` returns the
:class:`MoERouterMetrics` collector, which drives the per-step lifecycle of the gates' router
statistics (see :mod:`nemo_automodel.components.moe.router_stats`). Before the microbatches of an
optimizer step, :meth:`MoERouterMetrics.start_step` tells every gate what to record;
after them, :meth:`MoERouterMetrics.finish_step` reduces the records and returns the
step's metrics on every rank:

- reductions sum the records of every training microbatch, every data-parallel and
  context-parallel rank (``dp_cp_group``) and every pipeline stage (``pp_group``);
- layers are labeled by their backbone layer index (``3``), or by their stack and index
  (``mtp_0``) for other layer stacks, and ordered like the model;
- router loss values are means weighted by valid tokens, so a microbatch that holds
  only padding does not dilute them.

Each statistic is logged once, as the mean over layers and, when it has a direction in which
it gets worse, the value of the worst layer. Detailed mode adds every layer's value under a
separate ``*_layers`` prefix, statistic first and then the layer, whose backbone index is
zero-padded so layers sort in model order (``layer_07``). Metric keys:

- ``moe/{loss}_mean`` and ``moe/{loss}_max`` (worst layer) for the enabled router losses
  (``aux_loss``, ``seq_aux_loss``, ``global_aux_loss``, ``z_loss``), weighted by valid
  tokens over the step, and ``moe_layers/{loss}/layer_{label}`` in detailed mode;
- the expert-load metrics of :mod:`nemo_automodel.components.moe.load_balance_metrics`;
- ``moe_router/{family}/{statistic}`` (mean) and ``moe_router/{family}/{statistic}_worst``
  for the configured router diagnostic families, and
  ``moe_router_layers/{family}/{statistic}/layer_{label}`` in detailed mode;
- in detailed mode, the image ``moe/expert_load``: a heatmap of every layer's expert load.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import BinaryIO, Literal

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor

from nemo_automodel.components.moe.layers import Gate
from nemo_automodel.components.moe.load_balance_metrics import (
    ExpertLoadRecord,
    compute_brief_metrics,
    compute_detailed_metrics,
    expert_load_heatmap,
)
from nemo_automodel.components.moe.router_stats import (
    DIAGNOSTIC_MAX_CHANNELS,
    DIAGNOSTIC_MIN_CHANNELS,
    DIAGNOSTIC_SUM_CHANNELS,
    EXPERT_TOTAL_ROWS,
    ROUTER_LOSS_NAMES,
    RouterRecording,
    RouterStepState,
    RoutingTraceRequest,
    diagnostic_statistics,
)

RouterDiagnosticFamily = Literal[
    "seq_aux_decomposition",
    "routing_balance",
    "expert_bias",
    "logits",
    "decision_entropy",
]
ROUTER_DIAGNOSTIC_FAMILIES: tuple[RouterDiagnosticFamily, ...] = (
    "seq_aux_decomposition",
    "routing_balance",
    "expert_bias",
    "logits",
    "decision_entropy",
)


@dataclass(kw_only=True, frozen=True)
class TokensPerExpertDumpConfig:
    """Periodic dump of each rank's per-microbatch expert loads.

    Every rank appends one JSON line per MoE layer and dumped step to
    ``<output_dir>/tokens_per_expert_rank<rank>.jsonl``.

    Attributes:
        every_steps: Dump interval in optimizer steps; 0 disables the dump.
        output_dir: Directory of the dump files. ``None`` uses the directory the
            recipe passes to :meth:`MoEMetricsConfig.build`.
    """

    every_steps: int = 0
    output_dir: str | None = None

    def __post_init__(self) -> None:
        """Reject a negative interval."""
        if self.every_steps < 0:
            raise ValueError(f"moe_metrics.tokens_per_expert.every_steps must be >= 0, got {self.every_steps}")


@dataclass(kw_only=True, frozen=True)
class RoutingTraceConfig:
    """Periodic trace of per-token routing decisions for offline analysis.

    Every rank appends JSON lines to ``<output_dir>/routing_trace_rank<rank>.jsonl`` and the
    optional tensors to the ``.bin`` file of the same name. Traces hold tensors of every traced
    layer and microbatch until the end of the step, so restrict ``layers`` and ``max_tokens``
    when saving hidden states.

    Attributes:
        every_steps: Trace interval in optimizer steps; 0 disables tracing.
        layers: Layer labels to trace (the backbone layer index, or for example ``"mtp_0"``);
            ``None`` traces every MoE layer.
        max_tokens: Number of leading tokens of each microbatch traced on each rank.
        save_logits: Also save the router logits of the traced tokens.
        save_hidden_states: Also save the router inputs of the traced tokens.
        save_router_weights: Also save each traced layer's router weight once per traced step.
        output_dir: Directory of the trace files. ``None`` uses the directory the recipe passes
            to :meth:`MoEMetricsConfig.build`.
    """

    every_steps: int = 0
    layers: tuple[int | str, ...] | None = None
    max_tokens: int = 4096
    save_logits: bool = False
    save_hidden_states: bool = False
    save_router_weights: bool = False
    output_dir: str | None = None

    def __post_init__(self) -> None:
        """Reject a negative interval or a non-positive token budget."""
        if self.every_steps < 0:
            raise ValueError(f"moe_metrics.routing_trace.every_steps must be >= 0, got {self.every_steps}")
        if self.max_tokens <= 0:
            raise ValueError(f"moe_metrics.routing_trace.max_tokens must be positive, got {self.max_tokens}")


@dataclass(kw_only=True, frozen=True)
class MoEMetricsConfig:
    """Router metrics, expert-load dumps and routing traces of MoE training.

    Attributes:
        enabled: Log expert-load metrics and the router loss values every step.
        mode: ``"brief"`` logs aggregates over layers; ``"detailed"`` adds per-layer keys.
        detailed_every_steps: Interval of the per-layer keys and the expert-load heatmap in
            detailed mode; ``None`` logs them every step.
        router_diagnostics: Router diagnostic families to log (requires ``enabled``).
        diagnostics_every_steps: Interval, in optimizer steps, of the diagnostic families. Gates
            compute the per-sequence statistics only on these steps.
        logits_sample_stride: Every this many router-logit elements of valid tokens feed the
            sampled median of the ``logits`` family.
        tokens_per_expert: Optional per-microbatch expert-load dump.
        routing_trace: Optional per-token routing trace.
    """

    enabled: bool = False
    mode: Literal["brief", "detailed"] = "brief"
    detailed_every_steps: int | None = None
    router_diagnostics: tuple[RouterDiagnosticFamily, ...] = ()
    diagnostics_every_steps: int = 1
    logits_sample_stride: int = 100
    tokens_per_expert: TokensPerExpertDumpConfig = field(default_factory=TokensPerExpertDumpConfig)
    routing_trace: RoutingTraceConfig = field(default_factory=RoutingTraceConfig)

    def __post_init__(self) -> None:
        """Validate the logging mode, the intervals and the diagnostic families."""
        if self.mode not in ("brief", "detailed"):
            raise ValueError(f"moe_metrics.mode must be 'brief' or 'detailed', got {self.mode!r}")
        if self.detailed_every_steps is not None and self.detailed_every_steps <= 0:
            raise ValueError(f"moe_metrics.detailed_every_steps must be positive, got {self.detailed_every_steps}")
        if self.diagnostics_every_steps <= 0:
            raise ValueError(
                f"moe_metrics.diagnostics_every_steps must be positive, got {self.diagnostics_every_steps}"
            )
        if self.logits_sample_stride <= 0:
            raise ValueError(f"moe_metrics.logits_sample_stride must be positive, got {self.logits_sample_stride}")
        unknown = [family for family in self.router_diagnostics if family not in ROUTER_DIAGNOSTIC_FAMILIES]
        if unknown:
            raise ValueError(
                f"Unknown moe_metrics.router_diagnostics {unknown}; choose from {list(ROUTER_DIAGNOSTIC_FAMILIES)}"
            )
        if self.router_diagnostics and not self.enabled:
            raise ValueError("moe_metrics.router_diagnostics requires moe_metrics.enabled: true")

    def build(
        self,
        model_parts: Sequence[nn.Module],
        *,
        dp_cp_group: dist.ProcessGroup | None,
        pp_group: dist.ProcessGroup | None,
        output_dir: str,
    ) -> MoERouterMetrics:
        """Build the per-step router metrics collector of the local model parts.

        Must run on every rank, after the model is parallelized: with pipeline parallelism and
        metrics, dumps or traces enabled it exchanges the gate names of all stages over ``pp_group``.

        Args:
            model_parts: Local model parts (one per pipeline stage chunk) whose gates to track.
            dp_cp_group: Data-parallel x context-parallel group, or ``None`` when that group has
                one rank.
            pp_group: Pipeline-parallel group, or ``None`` without pipeline parallelism.
            output_dir: Default directory of the expert-load dumps and routing traces.

        Returns:
            The collector; call its ``start_step`` before and ``finish_step`` after the
            microbatches of every optimizer step.
        """
        return MoERouterMetrics(self, model_parts, dp_cp_group=dp_cp_group, pp_group=pp_group, output_dir=output_dir)


FAMILY_STATISTICS: dict[RouterDiagnosticFamily, tuple[str, ...]] = {
    "seq_aux_decomposition": (
        "loss_mean",
        "loss_max",
        "assignment_imbalance_mean",
        "score_imbalance_mean",
        "imbalance_alignment_mean",
    ),
    "routing_balance": (
        "actual_imbalance_mean",
        "actual_imbalance_max",
        "aux_actual_tv_mean",
        "topk_overlap_mean",
        "topk_overlap_min",
        "aux_max_over_mean",
        "actual_max_over_mean",
        "actual_inactive_fraction",
        "global_aux_actual_tv",
        "global_aux_max_over_mean",
        "global_batch_loss",
        "topk_boundary_relative_margin",
    ),
    "expert_bias": (
        "mean",
        "std",
        "range",
        "abs_max",
        "score_correlation",
        "aux_load_correlation",
        "actual_load_correlation",
    ),
    "logits": ("l2", "max", "sampled_median"),
    "decision_entropy": ("mean",),
}
# How to pick the worst layer of each statistic that has a direction in which it gets worse:
# imbalance, the bias's departure from the unbiased top-k, bias size and logit size grow, and
# top-k agreement and margin shrink. The others (alignment, bias mean and correlations, the
# logit median, entropy) have no worse direction and are logged as the mean only.
_WORST_LAYER: dict[str, Callable[[Iterable[float]], float]] = {
    "seq_aux_decomposition/loss_mean": max,
    "seq_aux_decomposition/loss_max": max,
    "seq_aux_decomposition/assignment_imbalance_mean": max,
    "seq_aux_decomposition/score_imbalance_mean": max,
    "routing_balance/actual_imbalance_mean": max,
    "routing_balance/actual_imbalance_max": max,
    "routing_balance/aux_actual_tv_mean": max,
    "routing_balance/topk_overlap_mean": min,
    "routing_balance/topk_overlap_min": min,
    "routing_balance/aux_max_over_mean": max,
    "routing_balance/actual_max_over_mean": max,
    "routing_balance/actual_inactive_fraction": max,
    "routing_balance/global_aux_actual_tv": max,
    "routing_balance/global_aux_max_over_mean": max,
    "routing_balance/global_batch_loss": max,
    "routing_balance/topk_boundary_relative_margin": min,
    "expert_bias/std": max,
    "expert_bias/range": max,
    "expert_bias/abs_max": max,
    "logits/l2": max,
    "logits/max": max,
}
# Router-logit samples each rank contributes per layer to the sampled median.
LOGITS_SAMPLES_PER_RANK = 1024
_LAYER_INDEX = re.compile(r"(?:^|\.)layers\.(\d+)(?=\.|$)")


def layer_labels(gate_names: Sequence[str]) -> dict[str, str]:
    """Label MoE gates by layer and return them in model order.

    The layer stack holding the most gates is the backbone: its gates are labeled by
    their layer index. Gates of other stacks (multi-token prediction, vision towers)
    are labeled ``<stack>_<index>``, and gates outside a ``layers.<index>`` container
    by their module name.

    Args:
        gate_names: Qualified module names of the gates.

    Returns:
        Mapping from gate name to a unique label; backbone layers first by index, then
        other stacks by stack name and index, then the remaining gates by name.
    """
    parsed: dict[str, tuple[str, int] | None] = {}
    for name in gate_names:
        matches = list(_LAYER_INDEX.finditer(name))
        parsed[name] = (name[: matches[-1].start()], int(matches[-1].group(1))) if matches else None
    stacks = Counter(entry[0] for entry in parsed.values() if entry is not None)
    backbone = min(stacks, key=lambda stack: (-stacks[stack], stack)) if stacks else None

    def sanitize(text: str) -> str:
        return text.removeprefix("model.").replace(".", "_")

    def order(name: str) -> tuple[int, str, int, str]:
        entry = parsed[name]
        if entry is None:
            return (2, "", 0, name)
        stack, index = entry
        return (0 if stack == backbone else 1, stack, index, name)

    labels: dict[str, str] = {}
    for name in sorted(gate_names, key=order):
        entry = parsed[name]
        if entry is None:
            labels[name] = sanitize(name)
        else:
            stack, index = entry
            labels[name] = str(index) if stack == backbone else f"{sanitize(stack)}_{index}"
    duplicated = {label for label, count in Counter(labels.values()).items() if count > 1}
    return {name: sanitize(name) if label in duplicated else label for name, label in labels.items()}


@dataclass(frozen=True)
class _Layer:
    """An MoE layer of the whole model (every pipeline stage).

    Attributes:
        name: Qualified module name of the layer's gate.
        label: Layer label (see :func:`layer_labels`).
        key: The label in metric keys: backbone indices zero-padded to a common width, so keys
            sort in model order.
        n_experts: Number of routed experts.
    """

    name: str
    label: str
    key: str
    n_experts: int


@dataclass(frozen=True, kw_only=True)
class MoEStepMetrics:
    """Metrics of one optimizer step, identical on every rank.

    Attributes:
        scalars: Scalar metrics keyed by name; empty when metrics are disabled.
        images: Images keyed by name, each a uint8 array of shape [height, width, 3] holding
            RGB pixels: the expert-load heatmap ``moe/expert_load`` on detailed steps.
    """

    scalars: dict[str, float] = field(default_factory=dict)
    images: dict[str, np.ndarray] = field(default_factory=dict)


class MoERouterMetrics:
    """Router statistics of the MoE gates of the local model parts, one optimizer step at a time.

    Call :meth:`start_step` before the microbatches of every optimizer step and
    :meth:`finish_step` after the last backward, on every rank. Both are required even
    when metrics are disabled whenever a gate uses the global aux loss, whose expert-load
    counts span one step.
    """

    def __init__(
        self,
        config: MoEMetricsConfig,
        model_parts: Sequence[nn.Module],
        *,
        dp_cp_group: dist.ProcessGroup | None,
        pp_group: dist.ProcessGroup | None,
        output_dir: str,
    ) -> None:
        """Find the gates and agree on the layer order with the other pipeline stages.

        Collective over ``pp_group`` when the config enables metrics, dumps or traces.

        Args:
            config: Metrics, dump and trace settings.
            model_parts: Local model parts, after parallelization.
            dp_cp_group: Data-parallel x context-parallel group, or ``None`` for one rank.
            pp_group: Pipeline-parallel group, or ``None`` without pipeline parallelism.
            output_dir: Directory of dumps and traces whose config leaves it unset.

        Raises:
            ValueError: If a gate uses the global aux loss without a data-parallel mesh while
                the data-parallel group has several ranks, or if the trace names an unknown layer.
        """
        self._config = config
        self._dp_cp_group = dp_cp_group
        self._pp_group = pp_group
        self._rank = dist.get_rank() if dist.is_initialized() else 0
        self._gates: list[tuple[str, Gate]] = [
            (name, module) for part in model_parts for name, module in part.named_modules() if isinstance(module, Gate)
        ]
        dp_cp_size = dist.get_world_size(dp_cp_group) if dp_cp_group is not None else 1
        for name, gate in self._gates:
            if gate.global_aux_loss_coeff > 0 and gate.dp_cp_mesh is None and dp_cp_size > 1:
                raise ValueError(
                    f"{name} uses global_aux_loss_coeff > 0, but its model was not parallelized by the MoE "
                    "parallelizer, which gives each gate the data-parallel mesh the global expert load needs"
                )

        # Layer labels name the records of metrics, dumps and traces. Without any of them only the
        # global aux loss uses the collector, so skip the exchange between pipeline stages.
        records = config.enabled or config.tokens_per_expert.every_steps > 0 or config.routing_trace.every_steps > 0
        local_layers = [(name, gate.n_experts) for name, gate in self._gates] if records else []
        if pp_group is not None and records:
            gathered: list[list[tuple[str, int]] | None] = [None] * dist.get_world_size(pp_group)
            dist.all_gather_object(gathered, local_layers, group=pp_group)
            experts_by_name = {name: count for stage in gathered if stage is not None for name, count in stage}
        else:
            experts_by_name = dict(local_layers)
        labels = layer_labels(list(experts_by_name))
        width = max((len(label) for label in labels.values() if label.isdigit()), default=0)
        self._layers = [
            _Layer(name, label, label.zfill(width) if label.isdigit() else label, experts_by_name[name])
            for name, label in labels.items()
        ]
        self._row = {layer.name: row for row, layer in enumerate(self._layers)}
        self._label = {layer.name: layer.label for layer in self._layers}
        self._max_experts = max((layer.n_experts for layer in self._layers), default=0)
        self._final_names = (
            ["present", "tokens"]
            + [f"loss/{name}" for name in ROUTER_LOSS_NAMES]
            + [
                f"{family}/{statistic}"
                for family in config.router_diagnostics
                for statistic in FAMILY_STATISTICS[family]
            ]
        )

        traced = config.routing_trace.layers
        self._traced_labels = None if traced is None else {str(label) for label in traced}
        if self._traced_labels is not None:
            unknown = self._traced_labels - set(self._label.values())
            if unknown:
                raise ValueError(
                    f"moe_metrics.routing_trace.layers names unknown layers {sorted(unknown)}; "
                    f"MoE layers are {[layer.label for layer in self._layers]}"
                )
        self._tokens_per_expert_dir = config.tokens_per_expert.output_dir or output_dir
        self._trace_dir = config.routing_trace.output_dir or output_dir
        self._diagnostic_step = False
        self._dump_step = False
        self._trace_step = False

    @property
    def layer_labels(self) -> list[str]:
        """Labels of every MoE layer of the model, in model order; empty when nothing is recorded."""
        return [layer.label for layer in self._layers]

    def start_step(self, step: int) -> None:
        """Tell every local gate what its training forwards of ``step`` record.

        Args:
            step: The optimizer step whose microbatches follow.
        """
        config = self._config
        trace = config.routing_trace
        self._diagnostic_step = (
            config.enabled and bool(config.router_diagnostics) and step % config.diagnostics_every_steps == 0
        )
        self._dump_step = config.tokens_per_expert.every_steps > 0 and step % config.tokens_per_expert.every_steps == 0
        self._trace_step = trace.every_steps > 0 and step % trace.every_steps == 0
        for name, gate in self._gates:
            traced = self._trace_step and (self._traced_labels is None or self._label[name] in self._traced_labels)
            gate.start_router_step(
                RouterRecording(
                    loads=config.enabled,
                    diagnostics=self._diagnostic_step and gate.exposes_router_logits,
                    microbatch_loads=self._dump_step,
                    trace=(
                        RoutingTraceRequest(
                            max_tokens=trace.max_tokens,
                            save_logits=trace.save_logits and gate.exposes_router_logits,
                            save_hidden_states=trace.save_hidden_states,
                        )
                        if traced
                        else None
                    ),
                    logits_sample_stride=config.logits_sample_stride,
                )
            )

    def finish_step(self, step: int) -> MoEStepMetrics:
        """Reduce the step's records, write dumps and traces, and clear the gates' step state.

        Collective over ``dp_cp_group`` and ``pp_group`` when metrics are enabled, and over
        each traced gate's mesh when router weights are traced.

        Args:
            step: The optimizer step passed to :meth:`start_step`.

        Returns:
            The step's metrics, identical on every rank; empty when metrics are disabled.
        """
        states = [gate.router_step_state for _, gate in self._gates]
        for _, gate in self._gates:
            gate.router_step_state = None
        metrics = self._reduce_metrics(states, step) if self._config.enabled and self._layers else MoEStepMetrics()
        if self._dump_step:
            self._write_tokens_per_expert(states, step)
        if self._trace_step:
            self._write_routing_traces(states, step)
        return metrics

    def _device(self) -> torch.device:
        if self._gates:
            return self._gates[0][1].weight.device
        return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    def _reduce_metrics(self, states: list[RouterStepState | None], step: int) -> MoEStepMetrics:
        """All-reduce the records and turn them into the step's metrics."""
        config = self._config
        device = self._device()
        num_experts = self._max_experts
        num_losses = len(ROUTER_LOSS_NAMES)
        diagnostics = self._diagnostic_step
        num_sum_channels = len(DIAGNOSTIC_SUM_CHANNELS)
        num_totals = len(EXPERT_TOTAL_ROWS) * num_experts
        # Sum columns: tokens, loss sums, loss presence, expert load, then the diagnostic sums and expert totals.
        load_start = 1 + 2 * num_losses
        diagnostics_start = load_start + num_experts
        width = diagnostics_start + (num_sum_channels + num_totals if diagnostics else 0)
        num_local = len(self._gates)
        sums = torch.zeros(num_local, width, dtype=torch.float64, device=device)
        maxima = torch.full((num_local, len(DIAGNOSTIC_MAX_CHANNELS)), -math.inf, device=device)
        minima = torch.full((num_local, len(DIAGNOSTIC_MIN_CHANNELS)), math.inf, device=device)
        samples = torch.full((num_local, LOGITS_SAMPLES_PER_RANK), math.nan, device=device)
        for row, ((_, gate), state) in enumerate(zip(self._gates, states, strict=True)):
            if state is None:
                continue
            if state.valid_tokens is not None:
                sums[row, 0] = state.valid_tokens
            for index, loss_name in enumerate(ROUTER_LOSS_NAMES):
                if loss_name in state.loss_sums:
                    sums[row, 1 + index] = state.loss_sums[loss_name]
                    sums[row, 1 + num_losses + index] = 1.0
            if state.expert_load is not None:
                sums[row, load_start : load_start + gate.n_experts] = state.expert_load
            if diagnostics and state.diagnostics is not None:
                record = state.diagnostics
                sums[row, diagnostics_start : diagnostics_start + num_sum_channels] = record.sums
                totals = sums[row, diagnostics_start + num_sum_channels :].view(len(EXPERT_TOTAL_ROWS), num_experts)
                totals[:, : gate.n_experts] = record.expert_totals
                maxima[row] = record.maxima
                minima[row] = record.minima
                samples[row] = _even_sample(torch.cat(record.logits_samples), LOGITS_SAMPLES_PER_RANK)

        if num_local and self._dp_cp_group is not None:
            dist.all_reduce(sums, group=self._dp_cp_group)
            if diagnostics:
                dist.all_reduce(maxima, op=dist.ReduceOp.MAX, group=self._dp_cp_group)
                dist.all_reduce(minima, op=dist.ReduceOp.MIN, group=self._dp_cp_group)
        medians = torch.full((num_local,), math.nan, device=device)
        if num_local and diagnostics and "logits" in config.router_diagnostics:
            if self._dp_cp_group is not None:
                gathered = torch.empty(
                    dist.get_world_size(self._dp_cp_group) * num_local, LOGITS_SAMPLES_PER_RANK, device=device
                )
                dist.all_gather_into_tensor(gathered, samples, group=self._dp_cp_group)
                samples = gathered.view(-1, num_local, LOGITS_SAMPLES_PER_RANK).transpose(0, 1).reshape(num_local, -1)
            medians = samples.nanmedian(dim=1).values

        final = torch.zeros(len(self._layers), len(self._final_names) + num_experts, dtype=torch.float64, device=device)
        for row, ((name, gate), state) in enumerate(zip(self._gates, states, strict=True)):
            if state is None:
                continue
            tokens = sums[row, 0]
            values = [torch.ones_like(tokens), tokens]
            for index in range(num_losses):
                present = sums[row, 1 + num_losses + index] > 0
                loss = sums[row, 1 + index] / tokens.clamp(min=1)
                values.append(torch.where(present & (tokens > 0), loss, torch.full_like(loss, math.nan)))
            if config.router_diagnostics:
                if diagnostics and state.diagnostics is not None:
                    per_family = diagnostic_statistics(
                        sums=sums[row, diagnostics_start : diagnostics_start + num_sum_channels].float(),
                        maxima=maxima[row],
                        minima=minima[row],
                        expert_totals=sums[row, diagnostics_start + num_sum_channels :]
                        .view(len(EXPERT_TOTAL_ROWS), num_experts)[:, : gate.n_experts]
                        .float(),
                        bias=gate.correction_bias(),
                        logits_median=medians[row],
                        topk=gate.topk,
                    )
                else:
                    per_family = {}
                for family in config.router_diagnostics:
                    for statistic in FAMILY_STATISTICS[family]:
                        key = f"{family}/{statistic}"
                        values.append(per_family.get(key, torch.tensor(math.nan, device=device)).double())
            final[self._row[name], : len(self._final_names)] = torch.stack([value.double() for value in values])
            final[self._row[name], len(self._final_names) : len(self._final_names) + gate.n_experts] = sums[
                row, load_start : load_start + gate.n_experts
            ]
        if self._pp_group is not None:
            dist.all_reduce(final, group=self._pp_group)

        detailed = config.mode == "detailed" and (
            config.detailed_every_steps is None or step % config.detailed_every_steps == 0
        )
        return self._metrics_from_rows(final.cpu().tolist(), detailed=detailed, diagnostics=diagnostics)

    def _metrics_from_rows(self, rows: list[list[float]], *, detailed: bool, diagnostics: bool) -> MoEStepMetrics:
        """Build the step's metrics from the reduced per-layer rows."""
        column = {name: index for index, name in enumerate(self._final_names)}
        present = [(layer, rows[index]) for index, layer in enumerate(self._layers) if rows[index][column["present"]]]
        if not present:
            return MoEStepMetrics()
        loads: dict[str, ExpertLoadRecord] = {}
        for layer, row in present:
            start = len(self._final_names)
            loads[layer.key] = ExpertLoadRecord(
                expert_load=torch.tensor(row[start : start + layer.n_experts]), n_experts=layer.n_experts
            )
        metrics = compute_detailed_metrics(loads) if detailed else compute_brief_metrics(loads)

        for loss_name in ROUTER_LOSS_NAMES:
            per_layer = _finite_values(present, column[f"loss/{loss_name}"])
            if per_layer:
                metrics[f"moe/{loss_name}_mean"] = sum(per_layer.values()) / len(per_layer)
                metrics[f"moe/{loss_name}_max"] = max(per_layer.values())
                if detailed:
                    metrics.update({f"moe_layers/{loss_name}/layer_{key}": value for key, value in per_layer.items()})
        if diagnostics:
            for family in self._config.router_diagnostics:
                for statistic in FAMILY_STATISTICS[family]:
                    name = f"{family}/{statistic}"
                    per_layer = _finite_values(present, column[name])
                    if not per_layer:
                        continue
                    metrics[f"moe_router/{name}"] = sum(per_layer.values()) / len(per_layer)
                    worst = _WORST_LAYER.get(name)
                    if worst is not None:
                        metrics[f"moe_router/{name}_worst"] = worst(per_layer.values())
                    if detailed:
                        metrics.update(
                            {f"moe_router_layers/{name}/layer_{key}": value for key, value in per_layer.items()}
                        )
        images = {"moe/expert_load": expert_load_heatmap(loads)} if detailed else {}
        return MoEStepMetrics(scalars=metrics, images=images)

    def _write_tokens_per_expert(self, states: list[RouterStepState | None], step: int) -> None:
        """Append each local gate's per-microbatch expert loads to this rank's dump file."""
        lines = []
        for (name, _), state in zip(self._gates, states, strict=True):
            if state is None or not state.microbatch_loads:
                continue
            record = {
                "step": step,
                "layer": self._label[name],
                "module": name,
                "rank": self._rank,
                "tokens_per_expert": torch.stack(state.microbatch_loads).cpu().tolist(),
            }
            lines.append(json.dumps(record) + "\n")
        if lines:
            os.makedirs(self._tokens_per_expert_dir, exist_ok=True)
            path = os.path.join(self._tokens_per_expert_dir, f"tokens_per_expert_rank{self._rank:05d}.jsonl")
            with open(path, "a") as dump:
                dump.writelines(lines)

    def _write_routing_traces(self, states: list[RouterStepState | None], step: int) -> None:
        """Append this rank's routing captures (and traced router weights) to its trace files."""
        trace = self._config.routing_trace
        writes_weights = self._dp_cp_group is None or dist.get_rank(self._dp_cp_group) == 0
        os.makedirs(self._trace_dir, exist_ok=True)
        stem = os.path.join(self._trace_dir, f"routing_trace_rank{self._rank:05d}")
        records = []
        with open(stem + ".bin", "ab") as sidecar:
            for (name, gate), state in zip(self._gates, states, strict=True):
                label = self._label[name]
                if self._traced_labels is not None and label not in self._traced_labels:
                    continue
                common = {"step": step, "layer": label, "module": name, "rank": self._rank}
                for microbatch, capture in enumerate(state.captures if state is not None else ()):
                    record = {
                        "kind": "routing",
                        **common,
                        "microbatch": microbatch,
                        "num_tokens": capture.num_tokens,
                        "num_experts": gate.n_experts,
                        "topk": capture.indices.shape[1],
                        "token_mask": capture.token_mask.int().tolist(),
                        "top_indices": capture.indices.tolist(),
                    }
                    if capture.logits is not None:
                        record["logits"] = _append_tensor(sidecar, capture.logits)
                    if capture.hidden_states is not None:
                        record["hidden_states"] = _append_tensor(sidecar, capture.hidden_states)
                    records.append(record)
                if trace.save_router_weights:
                    # Gathering a sharded weight is collective over its mesh: every rank takes part.
                    weight = gate.weight.full_tensor() if isinstance(gate.weight, DTensor) else gate.weight
                    if writes_weights:
                        tensor = weight.detach().to("cpu", torch.float32)
                        records.append({"kind": "router_weight", **common, "weight": _append_tensor(sidecar, tensor)})
        if records:
            with open(stem + ".jsonl", "a") as log:
                log.writelines(json.dumps(record) + "\n" for record in records)


def _even_sample(values: torch.Tensor, count: int) -> torch.Tensor:
    """Return ``count`` evenly spaced entries of ``values`` [n], padded with NaN when n < count."""
    sample = torch.full((count,), math.nan, dtype=torch.float32, device=values.device)
    if values.numel():
        taken = min(count, values.numel())
        positions = torch.linspace(0, values.numel() - 1, taken, device=values.device).round().long()
        sample[:taken] = values[positions]
    return sample


def _finite_values(present: list[tuple[_Layer, list[float]]], column: int) -> dict[str, float]:
    """Map each layer's key label to its value in ``column``, skipping unavailable (non-finite) values."""
    return {layer.key: row[column] for layer, row in present if math.isfinite(row[column])}


def _append_tensor(sidecar: BinaryIO, tensor: torch.Tensor) -> dict[str, int | str | list[int]]:
    """Append a tensor to the sidecar file and return where to find it.

    Args:
        sidecar: The trace's ``.bin`` file, opened for binary appending.
        tensor: CPU float32 tensor of any shape; written in row-major order.

    Returns:
        The record's tensor field: byte offset, shape and dtype.
    """
    sidecar.seek(0, os.SEEK_END)
    offset = sidecar.tell()
    sidecar.write(tensor.contiguous().numpy().tobytes())
    return {"offset": offset, "shape": list(tensor.shape), "dtype": "float32"}


def moe_console_summary(metrics: Mapping[str, float]) -> str | None:
    """Return a one-line console summary of a step's MoE metrics, or ``None`` when there are none."""
    parts = [f"{name} {metrics[f'moe/{name}_mean']:.4f}" for name in ROUTER_LOSS_NAMES if f"moe/{name}_mean" in metrics]
    for key, label in (
        ("moe/cv_mean", "cv_mean"),
        ("moe/expert_utilization_max", "utilization_max"),
        ("moe/dead_expert_frac_mean", "dead_expert_frac"),
    ):
        if key in metrics:
            parts.append(f"{label} {metrics[key]:.4f}")
    return "moe | " + " | ".join(parts) if parts else None


__all__ = [
    "FAMILY_STATISTICS",
    "LOGITS_SAMPLES_PER_RANK",
    "ROUTER_DIAGNOSTIC_FAMILIES",
    "MoEMetricsConfig",
    "MoERouterMetrics",
    "MoEStepMetrics",
    "RouterDiagnosticFamily",
    "RoutingTraceConfig",
    "TokensPerExpertDumpConfig",
    "layer_labels",
    "moe_console_summary",
]
