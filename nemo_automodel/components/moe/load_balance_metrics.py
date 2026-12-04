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

"""MoE expert-load metrics.

Computes brief and detailed expert-load metrics from per-layer expert loads.
:class:`~nemo_automodel.components.moe.router_metrics.MoERouterMetrics` collects
the loads: each sums a gate's routed tokens over all training microbatches of an
optimizer step and over every data-, context- and pipeline-parallel rank, and is
keyed by the layer label (the backbone layer index, or for example ``mtp_0``) in
model order.

Expert utilization is a ratio of ``current_load / ideal_load`` where
``ideal_load = total_tokens / n_experts``.  A value of 1.0 means the
expert receives exactly its fair share; >1 = overloaded, <1 = underloaded,
0 = dead expert.

Expert diversity measures how many experts are meaningfully used:
- ``dead_expert_frac``: fraction of experts receiving zero tokens.
- ``expert_diversity``: ``exp(H) / N`` where ``H`` is Shannon entropy of the
  routing distribution (1.0 = all experts equally used, 0 = collapsed).

Modes:
- **brief**: Aggregated scalars (mean/median/min/max of cv and expert
  utilization, diversity metrics) plus top-K/bottom-K individual expert
  utilization ratios.
- **detailed**: Everything in brief, plus per-layer breakdowns
  (``moe/layer_{label}/cv``, ``moe/layer_{label}/utilization_mean``,
  ``moe/layer_{label}/expert_diversity``, etc.).
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from typing import TypedDict

import torch


class ExpertLoadRecord(TypedDict):
    """Expert load of one MoE layer over an optimizer step.

    Attributes:
        expert_load: Tensor of shape [n_experts], indexed by routed-expert ID,
            holding the number of tokens routed to each expert. Integer or
            float counts; consumers convert with ``.float()``.
        n_experts: Number of routed experts of the layer.
    """

    expert_load: torch.Tensor
    n_experts: int


class _DiversityStats(TypedDict):
    """Per-layer expert diversity metrics.

    Attributes:
        dead_expert_frac: Fraction of experts with zero load, in ``[0, 1]``.
        expert_diversity: ``exp(H) / n_experts`` of the routing distribution,
            in ``[0, 1]``.
    """

    dead_expert_frac: float
    expert_diversity: float


def _compute_per_layer_stats(
    layer_loads: Mapping[str, ExpertLoadRecord],
) -> tuple[list[float], list[torch.Tensor]]:
    """Compute the per-layer CV and per-layer utilization ratios.

    Args:
        layer_loads: Mapping from layer label to :class:`ExpertLoadRecord`, in
            model order; each ``expert_load`` is a Tensor of shape [n_experts].
            Not mutated.

    Returns:
        (per_layer_cv, per_layer_utilizations) in the mapping's order, where:
        - per_layer_cv: coefficient of variation (sample std / mean) of each
          layer's expert load; 0.0 when the mean load is 0.
        - per_layer_utilizations: float32 Tensors of shape [n_experts] on the
          load's device, holding each expert's utilization ratio (1.0 = ideal,
          >1 = overloaded, <1 = underloaded). New tensors; the input loads are
          not aliased.
    """
    per_layer_cv: list[float] = []
    per_layer_utilizations: list[torch.Tensor] = []

    for data in layer_loads.values():
        load = data["expert_load"].float()
        mean = load.mean()
        std = load.std()
        total = load.sum()

        per_layer_cv.append((std / mean).item() if mean > 0 else 0.0)

        # Utilization ratio: current / ideal (1.0 = perfect balance)
        n_experts = load.shape[0]
        ideal = total / n_experts if n_experts > 0 else total
        utilization_ratio = (load / ideal) if ideal > 0 else torch.zeros_like(load)
        per_layer_utilizations.append(utilization_ratio)

    return per_layer_cv, per_layer_utilizations


def _aggregate_stats(values: list[float], prefix: str) -> dict[str, float]:
    """Compute mean, median, min, max for a list of per-layer values.

    Args:
        values: List of per-layer scalar values.
        prefix: Key prefix, e.g. ``"moe/cv"``.

    Returns:
        Dict like ``{"moe/cv_mean": .., "moe/cv_median": .., "moe/cv_min": .., "moe/cv_max": ..}``.
    """
    return {
        f"{prefix}_mean": sum(values) / len(values),
        f"{prefix}_median": statistics.median(values),
        f"{prefix}_min": min(values),
        f"{prefix}_max": max(values),
    }


def _compute_expert_utilization(
    labels: list[str],
    per_layer_utilizations: list[torch.Tensor],
    top_k: int = 5,
) -> dict[str, float]:
    """Compute top-K and bottom-K expert utilization ratios globally.

    Flattens utilization across all layers and experts, then emits only the
    ``top_k`` highest and ``top_k`` lowest entries.  This keeps the total
    number of wandb keys to at most ``2 * top_k`` regardless of model size.

    Values are ratios relative to ideal load: 1.0 = perfect balance,
    >1 = overloaded, <1 = underloaded, 0 = dead expert.

    All keys share the ``moe_expert_utilization/`` prefix so wandb
    renders them on a single chart.

    Args:
        labels: Layer labels, in the order of ``per_layer_utilizations``.
        per_layer_utilizations: List of Tensor[n_experts] utilization ratio per layer.
        top_k: Number of top (highest) and bottom (lowest) experts to emit.

    Returns:
        Dict like ``{"moe_expert_utilization/layer_3_expert_5": 1.23, ...}``.
    """
    if not per_layer_utilizations or top_k <= 0:
        return {}

    # Build flat list of (utilization, layer_label, expert_idx)
    all_entries: list[tuple[float, str, int]] = []
    for label, util in zip(labels, per_layer_utilizations, strict=True):
        for expert_idx, value in enumerate(util.tolist()):
            all_entries.append((value, label, expert_idx))

    all_entries.sort(key=lambda x: x[0])
    k = min(top_k, len(all_entries))

    metrics: dict[str, float] = {}
    # Bottom-K (lowest utilization)
    for val, label, expert_idx in all_entries[:k]:
        metrics[f"moe_expert_utilization/layer_{label}_expert_{expert_idx}"] = val
    # Top-K (highest utilization)
    for val, label, expert_idx in all_entries[-k:]:
        metrics[f"moe_expert_utilization/layer_{label}_expert_{expert_idx}"] = val

    return metrics


def _compute_utilization_aggregates(
    labels: list[str],
    per_layer_utilizations: list[torch.Tensor],
    per_layer: bool = False,
) -> dict[str, float]:
    """Compute aggregate utilization stats across all experts globally.

    Args:
        labels: Layer labels, in the order of ``per_layer_utilizations``.
        per_layer_utilizations: List of Tensor[n_experts] utilization ratio per layer.
        per_layer: If True, also emit per-layer utilization means.

    Returns:
        Dict with ``moe/expert_utilization_{p25,median,p75,min,max}`` and optionally
        ``moe/layer_{label}/utilization_mean`` when ``per_layer=True``.
    """
    metrics: dict[str, float] = {}
    if not per_layer_utilizations:
        return metrics

    all_ratios: list[float] = []
    for label, util in zip(labels, per_layer_utilizations, strict=True):
        ratios = util.tolist()
        all_ratios.extend(ratios)
        if per_layer:
            metrics[f"moe/layer_{label}/utilization_mean"] = util.mean().item()

    # Global aggregates (skip mean — it's always 1.0 by construction)
    sorted_ratios = sorted(all_ratios)
    n = len(sorted_ratios)
    metrics["moe/expert_utilization_p25"] = sorted_ratios[n // 4] if n >= 4 else sorted_ratios[0]
    metrics["moe/expert_utilization_median"] = statistics.median(all_ratios)
    metrics["moe/expert_utilization_p75"] = sorted_ratios[3 * n // 4] if n >= 4 else sorted_ratios[-1]
    metrics["moe/expert_utilization_min"] = sorted_ratios[0]
    metrics["moe/expert_utilization_max"] = sorted_ratios[-1]
    return metrics


def _compute_diversity_per_layer(
    per_layer_utilizations: list[torch.Tensor],
) -> list[_DiversityStats]:
    """Compute per-layer expert diversity metrics from utilization ratios.

    For each layer, computes:
    - ``dead_expert_frac``: fraction of experts with zero load.
    - ``expert_diversity``: ``exp(H) / N`` where ``H`` is Shannon entropy of
      the token routing distribution.  1.0 = perfectly uniform, 1/N = all
      tokens routed to a single expert, 0 = all-zero load.

    Args:
        per_layer_utilizations: List of ``Tensor[n_experts]`` with utilization
            ratios (1.0 = ideal load).

    Returns:
        List of :class:`_DiversityStats`, one per layer.
    """
    results: list[_DiversityStats] = []
    for util in per_layer_utilizations:
        n_experts = util.shape[0]
        total = util.sum()

        if total == 0:
            results.append(_DiversityStats(dead_expert_frac=1.0, expert_diversity=0.0))
            continue

        dead_expert_frac = (util == 0).float().mean().item()

        # Probability distribution: p_i = util_i / sum(util)
        p = util / total
        p_nonzero = p[p > 0]
        H = -(p_nonzero * p_nonzero.log()).sum().item()
        effective_frac = math.exp(H) / n_experts if n_experts > 0 else 0.0

        results.append(_DiversityStats(dead_expert_frac=dead_expert_frac, expert_diversity=effective_frac))
    return results


def _aggregate_diversity_metrics(
    labels: list[str],
    per_layer_diversity: list[_DiversityStats],
    per_layer: bool = False,
) -> dict[str, float]:
    """Aggregate per-layer diversity metrics into model-level summaries.

    Args:
        labels: Layer labels, in the order of ``per_layer_diversity``.
        per_layer_diversity: Output of :func:`_compute_diversity_per_layer`.
        per_layer: If ``True``, also emit per-layer keys (for detailed mode).

    Returns:
        Dict with ``moe/dead_expert_frac_mean``, ``moe/expert_diversity_mean``,
        ``moe/expert_diversity_min``, and optionally per-layer keys.
    """
    if not per_layer_diversity:
        return {}

    metrics: dict[str, float] = {}

    dead_fracs = [m["dead_expert_frac"] for m in per_layer_diversity]
    diversities = [m["expert_diversity"] for m in per_layer_diversity]

    metrics["moe/dead_expert_frac_mean"] = sum(dead_fracs) / len(dead_fracs)
    metrics["moe/expert_diversity_mean"] = sum(diversities) / len(diversities)
    metrics["moe/expert_diversity_min"] = min(diversities)

    if per_layer:
        for label, m in zip(labels, per_layer_diversity, strict=True):
            metrics[f"moe/layer_{label}/dead_expert_frac"] = m["dead_expert_frac"]
            metrics[f"moe/layer_{label}/expert_diversity"] = m["expert_diversity"]

    return metrics


def compute_brief_metrics(
    layer_loads: Mapping[str, ExpertLoadRecord],
    top_k: int = 5,
) -> dict[str, float]:
    """Compute brief load-balance metrics: aggregated scalars + top-K/bottom-K utilization.

    Metrics produced:
    - ``moe/cv_{mean,median,min,max}`` — CV aggregated across all MoE layers.
    - ``moe/expert_utilization_{p25,median,p75,min,max}`` — utilization ratio stats
      across all experts globally (1.0 = ideal).
    - ``moe_expert_utilization/layer_{label}_expert_{j}`` — top-K highest and bottom-K
      lowest utilization experts globally.
    - ``moe/dead_expert_frac_mean`` and ``moe/expert_diversity_{mean,min}``.

    Args:
        layer_loads: Mapping from layer label to :class:`ExpertLoadRecord`, in
            model order. Not mutated.
        top_k: Number of top/bottom experts to emit globally.

    Returns:
        Flat dictionary of metric name to value.
    """
    per_layer_cv, per_layer_utils = _compute_per_layer_stats(layer_loads)
    if not per_layer_cv:
        return {}

    labels = list(layer_loads)
    metrics: dict[str, float] = {}
    metrics.update(_aggregate_stats(per_layer_cv, "moe/cv"))
    metrics.update(_compute_expert_utilization(labels, per_layer_utils, top_k=top_k))
    metrics.update(_compute_utilization_aggregates(labels, per_layer_utils, per_layer=False))
    metrics.update(_aggregate_diversity_metrics(labels, _compute_diversity_per_layer(per_layer_utils), per_layer=False))
    return metrics


def compute_detailed_metrics(
    layer_loads: Mapping[str, ExpertLoadRecord],
    top_k: int = 5,
) -> dict[str, float]:
    """Compute detailed load-balance metrics: per-layer scalars + aggregates + utilization.

    Includes everything from :func:`compute_brief_metrics` plus per-layer
    breakdowns: ``moe/layer_{label}/cv``, ``moe/layer_{label}/utilization_mean``,
    ``moe/layer_{label}/dead_expert_frac`` and ``moe/layer_{label}/expert_diversity``.

    Args:
        layer_loads: Mapping from layer label to :class:`ExpertLoadRecord`, in
            model order. Not mutated.
        top_k: Number of top/bottom experts to emit globally.

    Returns:
        Flat dictionary of metric name to value.
    """
    per_layer_cv, per_layer_utils = _compute_per_layer_stats(layer_loads)
    if not per_layer_cv:
        return {}

    labels = list(layer_loads)
    metrics: dict[str, float] = {f"moe/layer_{label}/cv": cv for label, cv in zip(labels, per_layer_cv, strict=True)}
    metrics.update(_aggregate_stats(per_layer_cv, "moe/cv"))
    metrics.update(_compute_expert_utilization(labels, per_layer_utils, top_k=top_k))
    metrics.update(_compute_utilization_aggregates(labels, per_layer_utils, per_layer=True))
    metrics.update(_aggregate_diversity_metrics(labels, _compute_diversity_per_layer(per_layer_utils), per_layer=True))
    return metrics
