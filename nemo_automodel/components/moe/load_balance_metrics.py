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

Computes brief and detailed expert-load metrics, and a heatmap of the expert loads, from
per-layer expert loads. :class:`~nemo_automodel.components.moe.router_metrics.MoERouterMetrics`
collects the loads: each sums a gate's routed tokens over all training microbatches of an
optimizer step and over every data-, context- and pipeline-parallel rank, and is keyed by
the layer label in model order.

Expert utilization is a ratio of ``current_load / ideal_load`` where
``ideal_load = total_tokens / n_experts``.  A value of 1.0 means the
expert receives exactly its fair share; >1 = overloaded, <1 = underloaded,
0 = dead expert.

Expert diversity measures how many experts are meaningfully used:
- ``dead_expert_frac``: fraction of experts receiving zero tokens.
- ``expert_diversity``: ``exp(H) / N`` where ``H`` is Shannon entropy of the
  routing distribution (1.0 = all experts equally used, 0 = collapsed).

Modes:
- **brief**: aggregates over layers: ``moe/cv_{mean,median,min,max}``,
  ``moe/expert_utilization_{p25,median,p75,min,max}`` over every expert of every
  layer, ``moe/dead_expert_frac_{mean,max}`` and ``moe/expert_diversity_{mean,min}``.
- **detailed**: everything in brief, plus ``moe_layers/{metric}/layer_{label}`` for
  ``cv``, ``utilization_max`` (the layer's busiest expert), ``dead_expert_frac`` and
  ``expert_diversity``.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from typing import TypedDict

import numpy as np
import torch

# Pillow is a dependency of the core dependency mistral-common.
from PIL import Image, ImageDraw, ImageFont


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


def _compute_utilization_aggregates(
    labels: list[str],
    per_layer_utilizations: list[torch.Tensor],
    per_layer: bool = False,
) -> dict[str, float]:
    """Compute aggregate utilization stats across all experts globally.

    Args:
        labels: Layer labels, in the order of ``per_layer_utilizations``.
        per_layer_utilizations: List of Tensor[n_experts] utilization ratio per layer.
        per_layer: If True, also emit each layer's busiest expert.

    Returns:
        Dict with ``moe/expert_utilization_{p25,median,p75,min,max}`` and optionally
        ``moe_layers/utilization_max/layer_{label}`` when ``per_layer=True``.
    """
    metrics: dict[str, float] = {}
    if not per_layer_utilizations:
        return metrics

    all_ratios: list[float] = []
    for label, util in zip(labels, per_layer_utilizations, strict=True):
        ratios = util.tolist()
        all_ratios.extend(ratios)
        if per_layer:
            # The layer mean is 1.0 by construction; its busiest expert carries the information.
            metrics[f"moe_layers/utilization_max/layer_{label}"] = max(ratios)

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
        Dict with ``moe/dead_expert_frac_{mean,max}``, ``moe/expert_diversity_{mean,min}``
        and optionally ``moe_layers/{metric}/layer_{label}`` keys.
    """
    if not per_layer_diversity:
        return {}

    metrics: dict[str, float] = {}

    dead_fracs = [m["dead_expert_frac"] for m in per_layer_diversity]
    diversities = [m["expert_diversity"] for m in per_layer_diversity]

    metrics["moe/dead_expert_frac_mean"] = sum(dead_fracs) / len(dead_fracs)
    metrics["moe/dead_expert_frac_max"] = max(dead_fracs)
    metrics["moe/expert_diversity_mean"] = sum(diversities) / len(diversities)
    metrics["moe/expert_diversity_min"] = min(diversities)

    if per_layer:
        for label, m in zip(labels, per_layer_diversity, strict=True):
            metrics[f"moe_layers/dead_expert_frac/layer_{label}"] = m["dead_expert_frac"]
            metrics[f"moe_layers/expert_diversity/layer_{label}"] = m["expert_diversity"]

    return metrics


def compute_brief_metrics(layer_loads: Mapping[str, ExpertLoadRecord]) -> dict[str, float]:
    """Compute brief load-balance metrics: aggregates over layers and experts.

    Metrics produced:
    - ``moe/cv_{mean,median,min,max}`` — CV aggregated across all MoE layers.
    - ``moe/expert_utilization_{p25,median,p75,min,max}`` — utilization ratio stats
      across all experts globally (1.0 = ideal).
    - ``moe/dead_expert_frac_{mean,max}`` and ``moe/expert_diversity_{mean,min}``.

    Args:
        layer_loads: Mapping from layer label to :class:`ExpertLoadRecord`, in
            model order. Not mutated.

    Returns:
        Flat dictionary of metric name to value.
    """
    per_layer_cv, per_layer_utils = _compute_per_layer_stats(layer_loads)
    if not per_layer_cv:
        return {}

    labels = list(layer_loads)
    metrics: dict[str, float] = {}
    metrics.update(_aggregate_stats(per_layer_cv, "moe/cv"))
    metrics.update(_compute_utilization_aggregates(labels, per_layer_utils, per_layer=False))
    metrics.update(_aggregate_diversity_metrics(labels, _compute_diversity_per_layer(per_layer_utils), per_layer=False))
    return metrics


def compute_detailed_metrics(layer_loads: Mapping[str, ExpertLoadRecord]) -> dict[str, float]:
    """Compute detailed load-balance metrics: the brief metrics plus per-layer values.

    Includes everything from :func:`compute_brief_metrics` plus
    ``moe_layers/{metric}/layer_{label}`` for ``cv``, ``utilization_max``,
    ``dead_expert_frac`` and ``expert_diversity``.

    Args:
        layer_loads: Mapping from layer label to :class:`ExpertLoadRecord`, in
            model order. Not mutated.

    Returns:
        Flat dictionary of metric name to value.
    """
    per_layer_cv, per_layer_utils = _compute_per_layer_stats(layer_loads)
    if not per_layer_cv:
        return {}

    labels = list(layer_loads)
    metrics: dict[str, float] = {
        f"moe_layers/cv/layer_{label}": cv for label, cv in zip(labels, per_layer_cv, strict=True)
    }
    metrics.update(_aggregate_stats(per_layer_cv, "moe/cv"))
    metrics.update(_compute_utilization_aggregates(labels, per_layer_utils, per_layer=True))
    metrics.update(_aggregate_diversity_metrics(labels, _compute_diversity_per_layer(per_layer_utils), per_layer=True))
    return metrics


# Diverging color scale of the heatmap over log2(utilization), clipped to +-3 (8x and 1/8x):
# equal steps, interpolated in OKLab, from a gray midpoint (balanced) to a blue (underloaded)
# and a red (overloaded) pole of equal lightness. Rows run from -3 to +3.
_HEATMAP_LOG2_LIMIT = 3.0
_HEATMAP_SCALE = np.array(
    [
        (0x17, 0x57, 0xAC),
        (0x50, 0x7E, 0xBF),
        (0x84, 0xA3, 0xD1),
        (0xB9, 0xC9, 0xE1),
        (0xEF, 0xEF, 0xEF),
        (0xDF, 0xBF, 0xBC),
        (0xCC, 0x8F, 0x8A),
        (0xB6, 0x60, 0x5B),
        (0x9D, 0x2B, 0x2C),
    ],
    dtype=np.float64,
)
# Experts that received no token; darker than both poles, so it stays apart from them.
_HEATMAP_NO_TOKENS = (0x19, 0x19, 0x19)
_HEATMAP_TEXT = (0x19, 0x19, 0x19)
_HEATMAP_SURFACE = (0xFF, 0xFF, 0xFF)
_HEATMAP_CELL_HEIGHT = 12
_HEATMAP_LEGEND_HEIGHT = 120


def _heatmap_colors(utilization: np.ndarray) -> np.ndarray:
    """Map utilization ratios to heatmap colors.

    Args:
        utilization: Float array of shape [...] of utilization ratios, with arbitrary dimensions.

    Returns:
        Uint8 array of shape [..., 3] of RGB colors.
    """
    with np.errstate(divide="ignore"):
        position = np.clip(np.log2(utilization), -_HEATMAP_LOG2_LIMIT, _HEATMAP_LOG2_LIMIT)
    anchors = np.linspace(-_HEATMAP_LOG2_LIMIT, _HEATMAP_LOG2_LIMIT, len(_HEATMAP_SCALE))
    rgb = np.stack([np.interp(position, anchors, _HEATMAP_SCALE[:, channel]) for channel in range(3)], axis=-1)
    rgb[utilization == 0] = _HEATMAP_NO_TOKENS
    return rgb.round().astype(np.uint8)


def expert_load_heatmap(layer_loads: Mapping[str, ExpertLoadRecord]) -> np.ndarray:
    """Render every layer's expert load as a labeled heatmap.

    Rows are the layers in the mapping's order, labeled on the left; columns are the routed
    experts by ID, with ID ticks above. A cell's color is the expert's utilization ratio on
    a log2 scale: gray when balanced, red when overloaded and blue when underloaded,
    saturating at 8x and 1/8x; near-black marks an expert that received no token. Layers
    with fewer experts than the widest leave the remaining cells blank. A legend on the
    right shows the scale.

    Args:
        layer_loads: Mapping from layer label to :class:`ExpertLoadRecord`, in model order;
            each ``expert_load`` is a Tensor of shape [n_experts]. Not mutated.

    Returns:
        Uint8 array of shape [height, width, 3] holding the RGB image.
    """
    labels = list(layer_loads)
    _, utilizations = _compute_per_layer_stats(layer_loads)
    num_experts = max(len(utilization) for utilization in utilizations)
    cell_width = max(2, min(12, 768 // num_experts))
    cell_height = _HEATMAP_CELL_HEIGHT

    grid = np.full((len(labels), num_experts, 3), _HEATMAP_SURFACE, dtype=np.uint8)
    for row, utilization in enumerate(utilizations):
        grid[row, : len(utilization)] = _heatmap_colors(utilization.double().cpu().numpy())
    cells = np.repeat(np.repeat(grid, cell_height, axis=0), cell_width, axis=1)
    # A one-pixel surface gap between rows, and between columns when cells are wide enough.
    cells[cell_height - 1 :: cell_height] = _HEATMAP_SURFACE
    if cell_width >= 6:
        cells[:, cell_width - 1 :: cell_width] = _HEATMAP_SURFACE

    font = ImageFont.load_default()
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    def bounds(label: str) -> tuple[float, float, float, float]:
        return measure.textbbox((0, 0), label, font=font)

    legend_labels = ("8x", "1x", "1/8x", "none")
    margin_left = math.ceil(max(bounds(label)[2] for label in labels)) + 8
    margin_top = 18
    grid_width, grid_height = cells.shape[1], cells.shape[0]
    legend_x = margin_left + grid_width + 12
    text_x = legend_x + 12 + 6
    width = text_x + math.ceil(max(bounds(label)[2] for label in legend_labels)) + 6
    swatch_y = margin_top + _HEATMAP_LEGEND_HEIGHT + 8
    height = max(margin_top + grid_height, swatch_y + cell_height) + 6

    image = Image.new("RGB", (width, height), _HEATMAP_SURFACE)
    image.paste(Image.fromarray(cells), (margin_left, margin_top))
    draw = ImageDraw.Draw(image)

    def draw_label(label: str, *, x: float, y_center: float, align: str) -> None:
        left, top, right, bottom = bounds(label)
        offset = {"left": left, "center": (left + right) / 2, "right": right}[align]
        draw.text((round(x - offset), round(y_center - (top + bottom) / 2)), label, fill=_HEATMAP_TEXT, font=font)

    for row, label in enumerate(labels):
        draw_label(
            label, x=margin_left - 6, y_center=margin_top + row * cell_height + (cell_height - 1) / 2, align="right"
        )
    # Expert ID ticks at a spacing that keeps the labels apart.
    tick_every = next(step for step in (8, 16, 32, 64, 128, 256, 512) if step * cell_width >= 32)
    for expert in range(0, num_experts, tick_every):
        draw_label(str(expert), x=margin_left + (expert + 0.5) * cell_width, y_center=margin_top / 2, align="center")

    # Legend: the scale from 8x (top) to 1/8x (bottom), then the no-token swatch.
    ramp = np.linspace(_HEATMAP_LOG2_LIMIT, -_HEATMAP_LOG2_LIMIT, _HEATMAP_LEGEND_HEIGHT)
    bar = np.repeat(_heatmap_colors(np.exp2(ramp))[:, None, :], 12, axis=1)
    image.paste(Image.fromarray(bar), (legend_x, margin_top))
    draw.rectangle((legend_x, swatch_y, legend_x + 11, swatch_y + cell_height - 2), fill=_HEATMAP_NO_TOKENS)
    legend_rows = (
        margin_top,
        margin_top + (_HEATMAP_LEGEND_HEIGHT - 1) / 2,
        margin_top + _HEATMAP_LEGEND_HEIGHT - 1,
        swatch_y + (cell_height - 2) / 2,
    )
    for label, y_center in zip(legend_labels, legend_rows, strict=True):
        draw_label(label, x=text_x, y_center=y_center, align="left")
    return np.asarray(image)
