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

"""Laying out the MoE metrics of a run as the sections and panels of a W&B view."""

from __future__ import annotations

import pytest

from tools.moe_metrics_wandb_view import (
    HEATMAP_KEY,
    LAYER_RAMP,
    MEAN_COLOR,
    OTHER_STACK_COLOR,
    WORST_COLOR,
    Line,
    Panel,
    Section,
    plan_view,
)

pytestmark = pytest.mark.cpu_only

# Zero-padded backbone layers sort in model order; mtp_0 is another stack.
LAYERS = ("00", "01", "10", "mtp_0")
KEYS = (
    "loss",
    "moe/aux_loss_mean",
    "moe/aux_loss_max",
    "moe/cv_mean",
    "moe/cv_max",
    "moe/cv_median",
    "moe/cv_min",
    HEATMAP_KEY,
    "moe_router/logits/l2",
    "moe_router/logits/l2_worst",
    "moe_router/logits/sampled_median",
    "moe/unknown_new_metric",
    *(f"moe_layers/cv/layer_{layer}" for layer in reversed(LAYERS)),
    *(f"moe_router_layers/logits/l2/layer_{layer}" for layer in LAYERS),
)


def _sections() -> dict[str, Section]:
    return {section.name: section for section in plan_view(KEYS)}


def _panel(section: Section, title: str) -> Panel:
    (panel,) = [panel for panel in section.panels if panel.title == title]
    return panel


def test_every_moe_key_lands_in_a_panel_and_other_keys_do_not() -> None:
    placed = [
        key
        for section in plan_view(KEYS)
        for panel in section.panels
        for key in (*(line.key for line in panel.lines), *([panel.media_key] if panel.media_key else []))
    ]

    assert sorted(set(placed)) == sorted(key for key in KEYS if key != "loss")


def test_overview_opens_first_and_pairs_the_mean_with_the_worst_layer() -> None:
    sections = plan_view(KEYS)

    assert [section.name for section in sections] == [
        "MoE overview",
        "MoE router: logits",
        "MoE per layer: load and losses",
        "MoE per layer: logits",
        "MoE other",
    ]
    assert [section.is_open for section in sections] == [True, False, False, False, False]
    overview = sections[0]
    assert _panel(overview, "Aux loss").lines == (
        Line(key="moe/aux_loss_mean", title="mean over layers", color=MEAN_COLOR),
        Line(key="moe/aux_loss_max", title="worst layer", color=WORST_COLOR, dashed=True),
    )
    assert [line.key for line in _panel(overview, "Expert load spread (CV)").lines] == [
        "moe/cv_mean",
        "moe/cv_max",
        "moe/cv_median",
        "moe/cv_min",
    ]
    assert _panel(overview, "Router logit RMS").lines[1].key == "moe_router/logits/l2_worst"
    # Panels whose keys the run did not log are left out.
    assert not any(panel.title == "Z-loss" for panel in overview.panels)
    assert _panel(overview, "Expert load heatmap").media_key == HEATMAP_KEY


def test_router_statistics_show_the_worst_layer_only_when_they_have_one() -> None:
    family = _sections()["MoE router: logits"]

    assert [line.key for line in _panel(family, "l2").lines] == ["moe_router/logits/l2", "moe_router/logits/l2_worst"]
    assert [line.key for line in _panel(family, "sampled_median").lines] == ["moe_router/logits/sampled_median"]


def test_per_layer_lines_run_light_to_dark_in_model_order_with_other_stacks_apart() -> None:
    sections = _sections()

    for section_name, title, prefix in (
        ("MoE per layer: load and losses", "cv", "moe_layers/cv"),
        ("MoE per layer: logits", "l2", "moe_router_layers/logits/l2"),
    ):
        lines = _panel(sections[section_name], title).lines
        assert [line.key for line in lines] == [f"{prefix}/layer_{layer}" for layer in LAYERS]
        assert [line.title for line in lines] == [f"layer {layer}" for layer in LAYERS]
        assert [line.color for line in lines] == [LAYER_RAMP[0], "#497bb8", LAYER_RAMP[1], OTHER_STACK_COLOR]
    assert sections["MoE per layer: logits"].columns == 2


def test_unknown_moe_keys_go_to_the_last_section() -> None:
    (panel,) = _sections()["MoE other"].panels

    assert panel.lines == (Line(key="moe/unknown_new_metric", title="moe/unknown_new_metric", color=MEAN_COLOR),)
