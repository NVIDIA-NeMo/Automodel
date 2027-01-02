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

"""MoE load balance metrics utilities.

Provides functions to enable load balance tracking on Gate modules,
collect per-layer expert load data, and compute brief/detailed metrics
suitable for wandb logging.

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
  (``moe/layer_{i}/cv``, ``moe/layer_{i}/utilization_mean``,
  ``moe/layer_{i}/expert_diversity``, etc.).
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from typing import TypedDict

import torch
import torch.nn as nn


class ExpertLoadRecord(TypedDict):
    """Most recent routing statistics of one MoE ``Gate``.

    Attributes:
        expert_load: Tensor of shape [n_experts], indexed by routed-expert ID,
            holding the number of tokens routed to each expert in the Gate's
            last forward. The Gate produces int64 counts on the routing device;
            float counts are also accepted because consumers convert with
            ``.float()``. Detached from autograd. When collected with a
            ``dp_group`` it is a new tensor summed over that group (global
            counts); otherwise it is the rank-local tensor stored on the Gate
            (aliased, not copied).
        aux_loss: Tensor of shape [] (a detached scalar) holding the
            load-balancing loss most recently computed by the Gate, or ``None``
            if it has never computed one (``aux_loss_coeff == 0`` or no
            training-mode forward yet). It is not reset by forwards that skip
            the aux loss, so it can be older than ``expert_load``.
        n_experts: Number of routed experts of the Gate (``n_routed_experts``).
    """

    expert_load: torch.Tensor
    aux_loss: torch.Tensor | None
    n_experts: int


class _LayerStats(TypedDict):
    """Per-layer load-balance scalars.

    Attributes:
        cv: Coefficient of variation (std / mean) of the expert load; 0.0 when
            the mean load is 0.
        aux_loss: Python value of the layer's aux loss, or ``None`` when absent.
    """

    cv: float
    aux_loss: float | None


class _DiversityStats(TypedDict):
    """Per-layer expert diversity metrics.

    Attributes:
        dead_expert_frac: Fraction of experts with zero load, in ``[0, 1]``.
        expert_diversity: ``exp(H) / n_experts`` of the routing distribution,
            in ``[0, 1]``.
    """

    dead_expert_frac: float
    expert_diversity: float


def enable_load_balance_tracking(model: nn.Module) -> None:
    """Enable load balance tracking on all Gate modules in the model.

    Sets ``_track_load_balance = True`` on every Gate instance found via
    ``model.modules()``.  This causes each Gate to store its most recent
    ``expert_load`` tensor after every forward pass with negligible overhead
    (one ``.detach()`` copy per layer).

    Args:
        model: The model (or model part) to enable tracking on.
    """
    from nemo_automodel.components.moe.layers import Gate

    for module in model.modules():
        if isinstance(module, Gate):
            module._track_load_balance = True


def collect_expert_loads(
    model: nn.Module,
    dp_group: torch.distributed.ProcessGroup | None = None,
) -> dict[str, ExpertLoadRecord]:
    """Collect the most recent expert load data from all Gate modules.

    When ``dp_group`` is provided, expert loads are all-reduced across the
    data-parallel group so the metrics reflect global token routing rather
    than a single rank's view.  This is important when DP > 1 or EP > 1
    because each rank only routes its local shard of tokens through the
    (replicated) gate. Gates on the same device with the same count dtype
    share one reduction per model part. All ranks must visit the same tracked
    gates in the same order.

    Args:
        model: The model (or model part) to collect from.
        dp_group: Optional DP (or DP+CP) process group for all-reducing
            expert loads.  Pass ``None`` to skip reduction (rank-local view).

    Returns:
        Dictionary mapping the Gate's qualified module name to its
        :class:`ExpertLoadRecord`. Gates that have not stored a load since
        tracking was enabled are omitted.

        With ``dp_group=None``, each record's ``expert_load`` is the gate's
        original local count tensor. With a process group, gates in the same
        model part with the same device and count dtype receive disjoint
        ``expert_load`` views into a new buffer. The views are independent of
        the local counts. Keeping any one view alive retains the entire buffer.
    """
    from nemo_automodel.components.moe.layers import Gate

    loads: dict[str, ExpertLoadRecord] = {}
    for name, module in model.named_modules():
        if isinstance(module, Gate) and module._last_expert_load is not None:
            loads[name] = {
                "expert_load": module._last_expert_load,
                "aux_loss": module._last_aux_loss,
                "n_experts": module.n_experts,
            }

    if dp_group is not None:
        buckets: dict[tuple[torch.device, torch.dtype], list[ExpertLoadRecord]] = {}
        for record in loads.values():
            counts = record["expert_load"]
            buckets.setdefault((counts.device, counts.dtype), []).append(record)

        for records in buckets.values():
            # Concatenation keeps local counts intact and supports different expert widths.
            tensors = [record["expert_load"] for record in records]
            packed = torch.cat(tensors)
            torch.distributed.all_reduce(packed, group=dp_group)
            widths = [tensor.numel() for tensor in tensors]
            for record, reduced in zip(records, packed.split(widths), strict=True):
                record["expert_load"] = reduced
    return loads


def _compute_per_layer_stats(
    layer_loads: Mapping[str, ExpertLoadRecord],
) -> tuple[list[_LayerStats], list[torch.Tensor]]:
    """Compute per-layer CV, aux_loss and per-layer utilization ratios.

    Args:
        layer_loads: Mapping from layer name to :class:`ExpertLoadRecord`;
            each ``expert_load`` is a Tensor of shape [n_experts] and each
            ``aux_loss`` a Tensor of shape [] or ``None``. Not mutated.

    Returns:
        (per_layer_metrics, per_layer_utilizations) where:
        - per_layer_metrics: list of :class:`_LayerStats`, one per layer in
          sorted layer-name order.
        - per_layer_utilizations: list, in the same order, of float32 Tensors
          of shape [n_experts] on the load's device, holding each expert's
          utilization ratio (1.0 = ideal, >1 = overloaded, <1 = underloaded).
          New tensors; the input loads are not aliased.
    """
    per_layer_metrics: list[_LayerStats] = []
    per_layer_utilizations: list[torch.Tensor] = []

    for _name, data in sorted(layer_loads.items()):
        load = data["expert_load"].float()
        mean = load.mean()
        std = load.std()
        total = load.sum()

        cv = (std / mean).item() if mean > 0 else 0.0
        aux_loss = data["aux_loss"].item() if data["aux_loss"] is not None else None

        per_layer_metrics.append(_LayerStats(cv=cv, aux_loss=aux_loss))

        # Utilization ratio: current / ideal (1.0 = perfect balance)
        n_experts = load.shape[0]
        ideal = total / n_experts if n_experts > 0 else total
        utilization_ratio = (load / ideal) if ideal > 0 else torch.zeros_like(load)
        per_layer_utilizations.append(utilization_ratio)

    return per_layer_metrics, per_layer_utilizations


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
        per_layer_utilizations: List of Tensor[n_experts] utilization ratio per layer.
        top_k: Number of top (highest) and bottom (lowest) experts to emit.

    Returns:
        Dict like ``{"moe_expert_utilization/layer_0_expert_5": 1.23, ...}``.
    """
    if not per_layer_utilizations or top_k <= 0:
        return {}

    # Build flat list of (utilization, layer_idx, expert_idx)
    all_entries: list[tuple[float, int, int]] = []
    for layer_idx, util in enumerate(per_layer_utilizations):
        for expert_idx in range(util.shape[0]):
            all_entries.append((util[expert_idx].item(), layer_idx, expert_idx))

    all_entries.sort(key=lambda x: x[0])
    k = min(top_k, len(all_entries))

    metrics: dict[str, float] = {}
    # Bottom-K (lowest utilization)
    for val, layer_idx, expert_idx in all_entries[:k]:
        metrics[f"moe_expert_utilization/layer_{layer_idx}_expert_{expert_idx}"] = val
    # Top-K (highest utilization)
    for val, layer_idx, expert_idx in all_entries[-k:]:
        metrics[f"moe_expert_utilization/layer_{layer_idx}_expert_{expert_idx}"] = val

    return metrics


def _compute_utilization_aggregates(
    per_layer_utilizations: list[torch.Tensor],
    per_layer: bool = False,
) -> dict[str, float]:
    """Compute aggregate utilization stats across all experts globally.

    Args:
        per_layer_utilizations: List of Tensor[n_experts] utilization ratio per layer.
        per_layer: If True, also emit per-layer utilization means.

    Returns:
        Dict with ``moe/expert_utilization_{p25,median,p75,min,max}`` and optionally
        ``moe/layer_{i}/utilization_mean`` when ``per_layer=True``.
    """
    metrics: dict[str, float] = {}
    if not per_layer_utilizations:
        return metrics

    all_ratios: list[float] = []
    for layer_idx, util in enumerate(per_layer_utilizations):
        ratios = util.tolist()
        all_ratios.extend(ratios)
        if per_layer:
            metrics[f"moe/layer_{layer_idx}/utilization_mean"] = util.mean().item()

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
    per_layer_diversity: list[_DiversityStats],
    per_layer: bool = False,
) -> dict[str, float]:
    """Aggregate per-layer diversity metrics into model-level summaries.

    Args:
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
        for i, m in enumerate(per_layer_diversity):
            metrics[f"moe/layer_{i}/dead_expert_frac"] = m["dead_expert_frac"]
            metrics[f"moe/layer_{i}/expert_diversity"] = m["expert_diversity"]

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
    - ``moe/aux_loss_mean`` — aux loss averaged across layers (when available).
    - ``moe_expert_utilization/layer_{i}_expert_{j}`` — top-K highest and bottom-K
      lowest utilization experts globally.

    Args:
        layer_loads: Output of :func:`collect_expert_loads`: a mapping from
            layer name to :class:`ExpertLoadRecord`, whose ``expert_load`` is a
            Tensor of shape [n_experts] and ``aux_loss`` a Tensor of shape []
            or ``None``. Layers are ordered by name. Not mutated.
        top_k: Number of top/bottom experts to emit globally.

    Returns:
        Flat dictionary suitable for ``wandb.log()``.
    """
    per_layer, per_layer_utils = _compute_per_layer_stats(layer_loads)
    if not per_layer:
        return {}

    metrics: dict[str, float] = {}

    cvs = [m["cv"] for m in per_layer]
    aux_losses = [m["aux_loss"] for m in per_layer if m["aux_loss"] is not None]

    metrics.update(_aggregate_stats(cvs, "moe/cv"))
    if aux_losses:
        metrics["moe/aux_loss_mean"] = sum(aux_losses) / len(aux_losses)

    metrics.update(_compute_expert_utilization(per_layer_utils, top_k=top_k))
    metrics.update(_compute_utilization_aggregates(per_layer_utils, per_layer=False))
    metrics.update(_aggregate_diversity_metrics(_compute_diversity_per_layer(per_layer_utils), per_layer=False))
    return metrics


def compute_detailed_metrics(
    layer_loads: Mapping[str, ExpertLoadRecord],
    top_k: int = 5,
) -> dict[str, float]:
    """Compute detailed load-balance metrics: per-layer scalars + aggregates + utilization.

    Includes everything from :func:`compute_brief_metrics` plus per-layer
    breakdowns:
    - ``moe/layer_{i}/cv``, ``moe/layer_{i}/aux_loss``
    - ``moe/layer_{i}/utilization_mean`` — per-layer mean utilization.

    Args:
        layer_loads: Output of :func:`collect_expert_loads`: a mapping from
            layer name to :class:`ExpertLoadRecord`, whose ``expert_load`` is a
            Tensor of shape [n_experts] and ``aux_loss`` a Tensor of shape []
            or ``None``. Layers are ordered by name. Not mutated.
        top_k: Number of top/bottom experts to emit globally.

    Returns:
        Flat dictionary suitable for ``wandb.log()``.
    """
    per_layer, per_layer_utils = _compute_per_layer_stats(layer_loads)
    if not per_layer:
        return {}

    metrics: dict[str, float] = {}

    cvs: list[float] = []
    aux_losses: list[float] = []
    for i, m in enumerate(per_layer):
        metrics[f"moe/layer_{i}/cv"] = m["cv"]
        cvs.append(m["cv"])
        if m["aux_loss"] is not None:
            metrics[f"moe/layer_{i}/aux_loss"] = m["aux_loss"]
            aux_losses.append(m["aux_loss"])

    metrics.update(_aggregate_stats(cvs, "moe/cv"))
    if aux_losses:
        metrics["moe/aux_loss_mean"] = sum(aux_losses) / len(aux_losses)

    metrics.update(_compute_expert_utilization(per_layer_utils, top_k=top_k))
    metrics.update(_compute_utilization_aggregates(per_layer_utils, per_layer=True))
    metrics.update(_aggregate_diversity_metrics(_compute_diversity_per_layer(per_layer_utils), per_layer=True))
    return metrics
