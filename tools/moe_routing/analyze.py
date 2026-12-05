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

"""Expert concentration and routing predictability from MoE routing traces.

Usage::

    python -m tools.moe_routing.analyze <trace_dir> --output-dir <dir> [--top-n 1 2 4 8]

``<trace_dir>`` is a ``moe_metrics.routing_trace`` output directory (by default
``<checkpoint_dir>/moe_routing``). The command writes three CSV files to ``<dir>``:

- ``expert_frequency.csv`` (step, layer, expert, count, share): routed slots of the valid
  traced tokens per expert, summed over ranks and microbatches.
- ``concentration.csv`` (step, layer, top_n, coverage, uniform_coverage): the share of routed
  slots taken by the ``top_n`` most used experts, next to ``top_n / E`` for balanced routing.
- ``predictability.csv`` (step, layer, previous_layer, tokens, cosine, pearson, spearman,
  hot_overlap): how well the router of backbone layer ``L``, applied to the router input of the
  previous backbone MoE layer, predicts the routing of ``L`` on the same tokens. ``cosine``,
  ``pearson`` and ``spearman`` compare predicted and actual router logits per token (Spearman
  uses ordinal ranks); ``hot_overlap`` is the share of the top-k experts of the actual logits
  that are among the top-k of the predicted logits. It needs the traced hidden states of both
  layers and the router weight of ``L`` (``save_hidden_states`` and ``save_router_weights``);
  pairs on different pipeline stages are skipped.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nemo_automodel.components.moe.router_metrics import layer_labels
from tools.moe_routing.trace import RoutingRecord, RoutingTrace, read_routing_trace


@dataclass(frozen=True, kw_only=True)
class ExpertFrequency:
    """Routed slots per expert of one layer at one step, over ranks and microbatches.

    Attributes:
        step: Optimizer step.
        layer: Layer label.
        counts: Int64 array [E] of routed slots of valid traced tokens per expert.
    """

    step: int
    layer: str
    counts: np.ndarray

    def coverage(self, top_n: int) -> float:
        """Share of routed slots taken by the ``top_n`` most used experts; NaN without slots."""
        slots = int(self.counts.sum())
        if slots == 0:
            return float("nan")
        return float(np.sort(self.counts)[::-1][:top_n].sum() / slots)


@dataclass(frozen=True, kw_only=True)
class Predictability:
    """How well a layer's router predicts its routing from the previous MoE layer's router input.

    Attributes:
        step: Optimizer step.
        layer: Label of the predicted layer ``L``.
        previous_layer: Label of the previous backbone MoE layer, whose router input is used.
        tokens: Valid tokens compared.
        cosine: Mean cosine similarity of predicted and actual router logits.
        pearson: Mean Pearson correlation of predicted and actual router logits.
        spearman: Mean Spearman (ordinal) rank correlation of predicted and actual router logits.
        hot_overlap: Mean share of the top-k experts of the actual router logits among the top-k of
            the predicted ones.
    """

    step: int
    layer: str
    previous_layer: str
    tokens: int
    cosine: float
    pearson: float
    spearman: float
    hot_overlap: float


def layer_order(trace: RoutingTrace) -> list[str]:
    """Return the layer labels of the trace in model order."""
    label_of_module = {record.module: record.layer for record in trace.routing}
    return [label_of_module[module] for module in layer_labels(list(label_of_module))]


def expert_frequencies(trace: RoutingTrace) -> list[ExpertFrequency]:
    """Count routed slots per expert for every step and layer, ordered by step and model order."""
    counts: dict[tuple[int, str], np.ndarray] = {}
    for record in trace.routing:
        selected = record.top_indices[record.token_mask].ravel()
        load = np.bincount(selected, minlength=record.num_experts)
        key = (record.step, record.layer)
        counts[key] = counts[key] + load if key in counts else load
    position = {label: index for index, label in enumerate(layer_order(trace))}
    return [
        ExpertFrequency(step=step, layer=layer, counts=load)
        for (step, layer), load in sorted(counts.items(), key=lambda item: (item[0][0], position[item[0][1]]))
    ]


def _row_correlation(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Pearson correlation of every row pair of two [n, E] arrays; 0 for constant rows."""
    left = left - left.mean(axis=1, keepdims=True)
    right = right - right.mean(axis=1, keepdims=True)
    return _row_cosine(left, right)


def _row_cosine(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Cosine similarity of every row pair of two [n, E] arrays; 0 for zero rows."""
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    numerator = (left * right).sum(axis=1)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def _ordinal_ranks(values: np.ndarray) -> np.ndarray:
    """Rank of every entry within its row of a [n, E] array (0 = smallest)."""
    return np.argsort(np.argsort(values, axis=1), axis=1).astype(np.float64)


def _top_indicator(indices: np.ndarray, num_experts: int) -> np.ndarray:
    """Float64 [n, E] indicator of the experts in each row of ``indices`` [n, k]."""
    indicator = np.zeros((indices.shape[0], num_experts))
    np.put_along_axis(indicator, indices, 1.0, axis=1)
    return indicator


def _top_overlap(predicted: np.ndarray, actual: np.ndarray, *, topk: int) -> np.ndarray:
    """Float64 [n] share of the top-``topk`` experts of ``actual`` [n, E] among those of ``predicted`` [n, E]."""
    num_experts = actual.shape[1]
    predicted_hot, actual_hot = (
        _top_indicator(np.argsort(-logits, axis=1)[:, :topk], num_experts) for logits in (predicted, actual)
    )
    return (predicted_hot * actual_hot).sum(axis=1) / topk


def predictability(trace: RoutingTrace) -> list[Predictability]:
    """Predict each backbone MoE layer's routing from the previous one's router input.

    Records of the two layers must come from the same rank and microbatch (same tokens); the
    actual logits are the traced ones, or the layer's router applied to its own traced input.
    ``hot_overlap`` ranks the actual logits rather than taking the routed experts: a gate with an
    expert bias or group-limited routing selects experts away from the logits' top-k, which would
    lower the score of even an exact prediction as the bias grows during training.
    """
    backbone = [label for label in layer_order(trace) if label.isdigit()]
    records: dict[tuple[int, int, int, str], RoutingRecord] = {
        (record.step, record.rank, record.microbatch, record.layer): record for record in trace.routing
    }
    results = []
    for step in sorted({record.step for record in trace.routing}):
        for previous_layer, layer in zip(backbone, backbone[1:]):
            router = trace.router_weights.get((step, layer))
            if router is None:
                continue
            weight = np.asarray(router.weight, dtype=np.float64)
            predicted_rows, actual_rows, overlap_rows = [], [], []
            for (record_step, rank, microbatch, label), record in records.items():
                previous = records.get((step, rank, microbatch, previous_layer))
                if record_step != step or label != layer or previous is None or previous.hidden_states is None:
                    continue
                if record.logits is not None:
                    actual = np.asarray(record.logits, dtype=np.float64)
                elif record.hidden_states is not None:
                    actual = np.asarray(record.hidden_states, dtype=np.float64) @ weight.T
                else:
                    continue
                count = min(len(record.token_mask), len(previous.token_mask))
                valid = record.token_mask[:count] & previous.token_mask[:count]
                predicted = np.asarray(previous.hidden_states[:count][valid], dtype=np.float64) @ weight.T
                actual = actual[:count][valid]
                predicted_rows.append(predicted)
                actual_rows.append(actual)
                overlap_rows.append(_top_overlap(predicted, actual, topk=record.top_indices.shape[1]))
            if not predicted_rows:
                continue
            predicted = np.concatenate(predicted_rows)
            actual = np.concatenate(actual_rows)
            if predicted.shape[0] == 0:
                continue
            results.append(
                Predictability(
                    step=step,
                    layer=layer,
                    previous_layer=previous_layer,
                    tokens=int(predicted.shape[0]),
                    cosine=float(_row_cosine(predicted, actual).mean()),
                    pearson=float(_row_correlation(predicted, actual).mean()),
                    spearman=float(_row_correlation(_ordinal_ranks(predicted), _ordinal_ranks(actual)).mean()),
                    hot_overlap=float(np.concatenate(overlap_rows).mean()),
                )
            )
    return results


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[int | float | str]]) -> None:
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the expert-frequency, concentration and predictability CSV files of a trace directory."""
    parser = argparse.ArgumentParser(description="Analyze MoE routing traces written during training.")
    parser.add_argument("trace_dir", type=Path, help="Directory of routing_trace_rank*.jsonl and .bin files.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory of the CSV files.")
    parser.add_argument(
        "--top-n", type=int, nargs="+", default=[1, 2, 4, 8], help="Expert counts of the coverage rows."
    )
    args = parser.parse_args(argv)
    if any(top_n <= 0 for top_n in args.top_n):
        parser.error("--top-n values must be positive")

    trace = read_routing_trace(args.trace_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frequencies = expert_frequencies(trace)
    _write_csv(
        args.output_dir / "expert_frequency.csv",
        ["step", "layer", "expert", "count", "share"],
        [
            [frequency.step, frequency.layer, expert, int(count), count / max(int(frequency.counts.sum()), 1)]
            for frequency in frequencies
            for expert, count in enumerate(frequency.counts.tolist())
        ],
    )
    _write_csv(
        args.output_dir / "concentration.csv",
        ["step", "layer", "top_n", "coverage", "uniform_coverage"],
        [
            [frequency.step, frequency.layer, top_n, frequency.coverage(top_n), top_n / len(frequency.counts)]
            for frequency in frequencies
            for top_n in args.top_n
            if top_n <= len(frequency.counts)
        ],
    )
    _write_csv(
        args.output_dir / "predictability.csv",
        ["step", "layer", "previous_layer", "tokens", "cosine", "pearson", "spearman", "hot_overlap"],
        [
            [
                result.step,
                result.layer,
                result.previous_layer,
                result.tokens,
                result.cosine,
                result.pearson,
                result.spearman,
                result.hot_overlap,
            ]
            for result in predictability(trace)
        ],
    )
    print(f"Wrote expert_frequency.csv, concentration.csv and predictability.csv to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
