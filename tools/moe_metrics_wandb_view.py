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

# /// script
# requires-python = ">=3.10"
# dependencies = ["wandb-workspaces>=0.4.14"]
# ///

"""Create a W&B saved view that lays out the MoE metrics of a training run.

The view groups the ``moe_metrics`` keys of a run into one open overview section and
collapsed sections that hold every other MoE metric:

- **MoE overview**: the router losses, the spread and range of the expert load, dead
  experts, expert diversity, the size of the expert bias and of the router logits, how many
  routed experts the unbiased top-k would also pick, and the expert-load heatmap. Lines
  that average over layers are solid; lines of the worst layer are dashed.
- **MoE router: <family>**: one panel per router diagnostic, with its mean over layers and,
  when it has one, its worst layer.
- **MoE per layer: <group>**: one panel per per-layer statistic with a line per layer,
  colored light to dark from the first to the last backbone layer; other layer stacks (for
  example ``mtp_0``) are orange.

The panels come from the metric keys of the run given with ``--run``, which must have logged
at least one detailed step, and line titles, colors and dashes apply to that run; other runs
of the project appear in the same panels with W&B's default styles.

Usage::

    uv run --script tools/moe_metrics_wandb_view.py --entity <entity> --project <project> --run <run_id>
"""

from __future__ import annotations

import argparse
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

MEAN_COLOR = "#257de0"
WORST_COLOR = "#f47230"
# Further lines of a panel, after the mean and the worst layer.
EXTRA_COLORS = ("#00b894", "#f2a600")
# Light and dark end of the single-hue ramp of the backbone layers, and the color of the other stacks.
LAYER_RAMP = ("#84b9f3", "#0e3d7e")
OTHER_STACK_COLOR = "#f47230"
MOE_PREFIXES = ("moe/", "moe_layers/", "moe_router/", "moe_router_layers/")
HEATMAP_KEY = "moe/expert_load"
_LAYER_KEY = re.compile(r"^(moe_layers|moe_router_layers)/(.+)/layer_([^/]+)$")


@dataclass(frozen=True)
class Line:
    """One series of a line panel.

    Attributes:
        key: Metric key.
        title: Legend title.
        color: Hex color.
        dashed: Whether the line is dashed.
    """

    key: str
    title: str
    color: str
    dashed: bool = False


@dataclass(frozen=True)
class Panel:
    """A line panel, or a media panel of an image key.

    Attributes:
        title: Panel title.
        lines: Series of a line panel; empty for a media panel.
        media_key: Image key of a media panel, or ``None`` for a line panel.
    """

    title: str
    lines: tuple[Line, ...] = ()
    media_key: str | None = None


@dataclass(frozen=True)
class Section:
    """A section of the view.

    Attributes:
        name: Section name.
        panels: Panels in display order.
        is_open: Whether the section starts expanded.
        columns: Panels per row.
    """

    name: str
    panels: tuple[Panel, ...]
    is_open: bool = False
    columns: int = 3


def _mean_and_worst(mean: str, worst: str) -> list[tuple[str, str, str, bool]]:
    return [(mean, "mean over layers", MEAN_COLOR, False), (worst, "worst layer", WORST_COLOR, True)]


# Overview panels: (title, [(key, legend title, color, dashed)]); keys the run lacks are left out.
OVERVIEW: tuple[tuple[str, list[tuple[str, str, str, bool]]], ...] = tuple(
    [
        (title, _mean_and_worst(f"moe/{loss}_mean", f"moe/{loss}_max"))
        for title, loss in (
            ("Aux loss", "aux_loss"),
            ("Sequence aux loss", "seq_aux_loss"),
            ("Global aux loss", "global_aux_loss"),
            ("Z-loss", "z_loss"),
        )
    ]
    + [
        (
            "Expert load spread (CV)",
            _mean_and_worst("moe/cv_mean", "moe/cv_max")
            + [
                ("moe/cv_median", "median layer", EXTRA_COLORS[0], False),
                ("moe/cv_min", "best layer", EXTRA_COLORS[1], False),
            ],
        ),
        (
            "Expert load / balanced share, all experts",
            [
                ("moe/expert_utilization_max", "max", LAYER_RAMP[0], True),
                ("moe/expert_utilization_p75", "p75", "#338ced", False),
                ("moe/expert_utilization_median", "median", LAYER_RAMP[1], False),
                ("moe/expert_utilization_p25", "p25", "#338ced", False),
                ("moe/expert_utilization_min", "min", LAYER_RAMP[0], True),
            ],
        ),
        ("Dead expert fraction", _mean_and_worst("moe/dead_expert_frac_mean", "moe/dead_expert_frac_max")),
        ("Expert diversity", _mean_and_worst("moe/expert_diversity_mean", "moe/expert_diversity_min")),
        (
            "Expert bias size (abs max)",
            _mean_and_worst("moe_router/expert_bias/abs_max", "moe_router/expert_bias/abs_max_worst"),
        ),
        ("Router logit RMS", _mean_and_worst("moe_router/logits/l2", "moe_router/logits/l2_worst")),
        (
            "Routed experts in the unbiased top-k",
            _mean_and_worst(
                "moe_router/routing_balance/topk_overlap_mean", "moe_router/routing_balance/topk_overlap_mean_worst"
            ),
        ),
    ]
)


def _hex_mix(start: str, end: str, weight: float) -> str:
    """Return the sRGB mix of two hex colors, ``weight`` of the way from ``start`` to ``end``."""
    channels = [
        round(int(start[i : i + 2], 16) + (int(end[i : i + 2], 16) - int(start[i : i + 2], 16)) * weight)
        for i in (1, 3, 5)
    ]
    return "#" + "".join(f"{channel:02x}" for channel in channels)


def _layer_lines(layers: Sequence[tuple[str, str]]) -> tuple[Line, ...]:
    """Lines of one per-layer panel from its ``(label, key)`` pairs.

    Lines follow key order, which is model order since backbone indices are zero-padded;
    backbone layers take the light-to-dark ramp and other stacks are orange.
    """
    ordered = sorted(layers, key=lambda layer: layer[1])
    backbone = [label for label, _ in ordered if label.isdigit()]
    lines = []
    for label, key in ordered:
        if label.isdigit():
            color = _hex_mix(LAYER_RAMP[0], LAYER_RAMP[1], backbone.index(label) / max(len(backbone) - 1, 1))
        else:
            color = OTHER_STACK_COLOR
        lines.append(Line(key=key, title=f"layer {label}", color=color))
    return tuple(lines)


def plan_view(keys: Iterable[str]) -> list[Section]:
    """Lay out the MoE metric keys of a run as view sections.

    Every key under ``moe/``, ``moe_layers/``, ``moe_router/`` or ``moe_router_layers/`` lands
    in at least one panel; keys that match no known layout go to a final "MoE other" section.
    Other keys are ignored.

    Args:
        keys: Metric keys of the run.

    Returns:
        The sections in display order; sections without panels are left out.
    """
    available = {key for key in keys if key.startswith(MOE_PREFIXES)}
    placed: set[str] = set()

    overview = []
    for title, specs in OVERVIEW:
        lines = tuple(
            Line(key=key, title=line_title, color=color, dashed=dashed)
            for key, line_title, color, dashed in specs
            if key in available
        )
        if lines:
            overview.append(Panel(title=title, lines=lines))
            placed.update(line.key for line in lines)
    if HEATMAP_KEY in available:
        overview.append(Panel(title="Expert load heatmap", media_key=HEATMAP_KEY))
        placed.add(HEATMAP_KEY)
    sections = [Section(name="MoE overview", panels=tuple(overview), is_open=True)]

    families: dict[str, list[Panel]] = {}
    for key in sorted(available):
        parts = key.split("/")
        if parts[0] != "moe_router" or len(parts) != 3 or key.endswith("_worst"):
            continue
        family, statistic = parts[1], parts[2]
        lines = [Line(key=key, title="mean over layers", color=MEAN_COLOR)]
        if f"{key}_worst" in available:
            lines.append(Line(key=f"{key}_worst", title="worst layer", color=WORST_COLOR, dashed=True))
        families.setdefault(family, []).append(Panel(title=statistic, lines=tuple(lines)))
        placed.update(line.key for line in lines)
    sections += [Section(name=f"MoE router: {family}", panels=tuple(panels)) for family, panels in families.items()]

    per_layer: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for key in sorted(available):
        match = _LAYER_KEY.match(key)
        if match is not None:
            per_layer.setdefault((match.group(1), match.group(2)), []).append((match.group(3), key))
            placed.add(key)
    groups: dict[str, list[Panel]] = {}
    for (prefix, statistic), layer_keys in per_layer.items():
        if prefix == "moe_layers":
            group, title = "load and losses", statistic
        else:
            group, _, title = statistic.partition("/")
        groups.setdefault(group, []).append(Panel(title=title, lines=_layer_lines(layer_keys)))
    sections += [
        Section(name=f"MoE per layer: {group}", panels=tuple(panels), columns=2) for group, panels in groups.items()
    ]

    other = sorted(available - placed)
    sections.append(
        Section(
            name="MoE other",
            panels=tuple(Panel(title=key, lines=(Line(key=key, title=key, color=MEAN_COLOR),)) for key in other),
        )
    )
    return [section for section in sections if section.panels]


def main(argv: Sequence[str] | None = None) -> int:
    """Create the view from a run's metric keys and print its URL."""
    parser = argparse.ArgumentParser(description="Create a W&B saved view of a run's MoE metrics.")
    parser.add_argument("--entity", required=True, help="W&B entity (team or user) of the project.")
    parser.add_argument("--project", required=True, help="W&B project of the run.")
    parser.add_argument(
        "--run", required=True, help="ID of the run whose metric keys define the panels and whose lines are styled."
    )
    parser.add_argument("--name", default="MoE metrics", help="Name of the view.")
    args = parser.parse_args(argv)

    # The script's own dependencies (see the header); the layout above needs none of them.
    import wandb
    import wandb_workspaces.reports.v2 as wr
    import wandb_workspaces.workspaces as ws

    run = wandb.Api().run(f"{args.entity}/{args.project}/{args.run}")
    sections = plan_view(run.summary.keys())

    def series(lines: Sequence[Line]) -> dict[str, dict[str, str]]:
        return {
            "line_titles": {f"{run.id}:{line.key}": line.title for line in lines},
            "line_colors": {f"{run.id}:{line.key}": line.color for line in lines},
            "line_marks": {f"{run.id}:{line.key}": "dashed" if line.dashed else "solid" for line in lines},
        }

    def panel(spec: Panel) -> wr.LinePlot | wr.MediaBrowser:
        if spec.media_key is not None:
            return wr.MediaBrowser(title=spec.title, media_keys=[spec.media_key], num_columns=1)
        return wr.LinePlot(title=spec.title, y=[line.key for line in spec.lines], **series(spec.lines))

    workspace = ws.Workspace(
        entity=args.entity,
        project=args.project,
        name=args.name,
        sections=[
            ws.Section(
                name=section.name,
                panels=[panel(spec) for spec in section.panels],
                is_open=section.is_open,
                # Show every panel of a section on one page.
                layout_settings=ws.SectionLayoutSettings(
                    columns=section.columns, rows=max(1, math.ceil(len(section.panels) / section.columns))
                ),
            )
            for section in sections
        ],
    )
    workspace.save()
    print(workspace.url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
