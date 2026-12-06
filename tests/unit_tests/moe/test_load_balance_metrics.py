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

"""Unit tests for MoE load balance metrics."""

import numpy as np
import pytest
import torch

from nemo_automodel.components.moe.load_balance_metrics import (
    ExpertLoadRecord,
    compute_brief_metrics,
    compute_detailed_metrics,
    expert_load_heatmap,
)


def _make_layer_loads(loads_list: list[list[float]], labels: list[str] | None = None) -> dict[str, ExpertLoadRecord]:
    """Build label-keyed expert-load records in model order; labels default to "0", "1", ..."""
    labels = labels if labels is not None else [str(index) for index in range(len(loads_list))]
    return {
        label: ExpertLoadRecord(expert_load=torch.tensor(load, dtype=torch.float32), n_experts=len(load))
        for label, load in zip(labels, loads_list, strict=True)
    }


class TestComputeBriefMetrics:
    def test_uniform_load(self):
        """Uniform load should give CV=0, utilization=1.0 for all experts."""
        layer_loads = _make_layer_loads([[100.0, 100.0, 100.0, 100.0]])
        metrics = compute_brief_metrics(layer_loads)

        assert metrics["moe/cv_mean"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["moe/expert_utilization_p25"] == pytest.approx(1.0, abs=1e-4)
        assert metrics["moe/expert_utilization_median"] == pytest.approx(1.0, abs=1e-4)
        assert metrics["moe/expert_utilization_p75"] == pytest.approx(1.0, abs=1e-4)
        assert metrics["moe/expert_utilization_min"] == pytest.approx(1.0, abs=1e-4)
        assert metrics["moe/expert_utilization_max"] == pytest.approx(1.0, abs=1e-4)

    def test_skewed_load(self):
        """Skewed load should give CV > 0, utilization_max > 1."""
        layer_loads = _make_layer_loads([[400.0, 100.0, 100.0, 100.0]])
        metrics = compute_brief_metrics(layer_loads)

        assert metrics["moe/cv_mean"] > 0.5
        # expert_utilization_max = max(load) / mean(load) = 400 / 175
        assert metrics["moe/expert_utilization_max"] == pytest.approx(400.0 / 175.0, abs=1e-4)
        # expert_utilization_min = min(load) / mean(load) = 100 / 175
        assert metrics["moe/expert_utilization_min"] == pytest.approx(100.0 / 175.0, abs=1e-4)

    def test_only_aggregates_no_per_layer(self):
        """Brief mode should NOT produce per-layer keys."""
        layer_loads = _make_layer_loads([[100.0, 200.0], [150.0, 150.0]])
        metrics = compute_brief_metrics(layer_loads)

        assert "moe/cv_mean" in metrics
        assert not any(key.startswith("moe_layers/") for key in metrics)

    def test_cv_aggregate_stats(self):
        """Brief mode should produce mean, median, min, max for CV."""
        # Layer 0: skewed, Layer 1: uniform
        layer_loads = _make_layer_loads([[400.0, 100.0], [150.0, 150.0]])
        metrics = compute_brief_metrics(layer_loads)

        for suffix in ["_mean", "_median", "_min", "_max"]:
            assert f"moe/cv{suffix}" in metrics

        # Layer 1 is uniform -> cv=0, Layer 0 is skewed -> cv>0
        assert metrics["moe/cv_min"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["moe/cv_max"] > 0.0

    def test_no_imbalance_or_entropy_keys(self):
        """Brief mode should NOT have imbalance or entropy keys."""
        layer_loads = _make_layer_loads([[100.0, 200.0]])
        metrics = compute_brief_metrics(layer_loads)

        assert not any("imbalance" in k for k in metrics)
        assert not any("entropy" in k for k in metrics)

    def test_no_utilization_mean(self):
        """expert_utilization_mean should NOT be present (always 1.0)."""
        layer_loads = _make_layer_loads([[100.0, 200.0, 300.0]])
        metrics = compute_brief_metrics(layer_loads)

        assert "moe/expert_utilization_mean" not in metrics

    def test_key_count_does_not_grow_with_experts(self):
        """Per-expert loads are drawn in the heatmap, so the scalar keys depend only on the layers."""
        few = _make_layer_loads([[100.0, 300.0], [200.0, 200.0]])
        many = _make_layer_loads([[float(expert) for expert in range(64)], [100.0] * 64])

        assert compute_brief_metrics(few).keys() == compute_brief_metrics(many).keys()
        assert compute_detailed_metrics(few).keys() == compute_detailed_metrics(many).keys()

    def test_emits_no_router_loss_keys(self):
        """Router loss values are reported by the router metrics, not by the expert-load metrics."""
        metrics = compute_brief_metrics(_make_layer_loads([[100.0, 100.0]]))

        assert not any("aux_loss" in key for key in metrics)

    def test_zero_load_expert(self):
        """Zero-load expert should give utilization_min=0."""
        layer_loads = _make_layer_loads([[100.0, 0.0, 100.0, 100.0]])
        metrics = compute_brief_metrics(layer_loads)

        assert metrics["moe/expert_utilization_min"] == pytest.approx(0.0, abs=1e-6)
        # max = 100 / 75 (ideal = 300/4 = 75)
        assert metrics["moe/expert_utilization_max"] == pytest.approx(100.0 / 75.0, abs=1e-4)

    def test_percentiles(self):
        """p25 and p75 should reflect the utilization distribution."""
        # 8 experts: loads [0, 100, 200, 300, 400, 500, 600, 700]
        # total=2800, ideal=350, ratios sorted: [0, 2/7, 4/7, 6/7, 8/7, 10/7, 12/7, 14/7]
        # p25 = sorted[2] = 4/7, p75 = sorted[6] = 12/7
        layer_loads = _make_layer_loads([[0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0]])
        metrics = compute_brief_metrics(layer_loads)

        assert metrics["moe/expert_utilization_p25"] == pytest.approx(200.0 / 350.0, abs=1e-4)
        assert metrics["moe/expert_utilization_p75"] == pytest.approx(600.0 / 350.0, abs=1e-4)


class TestComputeDetailedMetrics:
    def test_includes_per_layer_keys(self):
        """Detailed mode should include per-layer CV breakdowns."""
        layer_loads = _make_layer_loads([[100.0, 200.0], [150.0, 150.0]])
        metrics = compute_detailed_metrics(layer_loads)

        assert {key for key in metrics if key.startswith("moe_layers/")} == {
            f"moe_layers/{metric}/layer_{label}"
            for metric in ("cv", "utilization_max", "dead_expert_frac", "expert_diversity")
            for label in ("0", "1")
        }

    def test_no_per_layer_imbalance_or_entropy(self):
        """Detailed mode should NOT have imbalance or entropy keys."""
        layer_loads = _make_layer_loads([[100.0, 200.0]])
        metrics = compute_detailed_metrics(layer_loads)

        assert not any("imbalance" in k for k in metrics)
        assert not any("entropy" in k for k in metrics)

    def test_includes_cv_aggregates(self):
        """Detailed mode should include mean, median, min, max for CV."""
        layer_loads = _make_layer_loads([[100.0, 200.0]])
        metrics = compute_detailed_metrics(layer_loads)

        for suffix in ["_mean", "_median", "_min", "_max"]:
            assert f"moe/cv{suffix}" in metrics

    def test_includes_utilization_aggregates(self):
        """Detailed mode should include utilization p25, median, p75, min, max."""
        layer_loads = _make_layer_loads([[100.0, 200.0]])
        metrics = compute_detailed_metrics(layer_loads)

        assert "moe/expert_utilization_p25" in metrics
        assert "moe/expert_utilization_median" in metrics
        assert "moe/expert_utilization_p75" in metrics
        assert "moe/expert_utilization_min" in metrics
        assert "moe/expert_utilization_max" in metrics
        assert "moe/expert_utilization_mean" not in metrics

    def test_per_layer_values_correct(self):
        """Per-layer CV should match expected values."""
        layer_loads = _make_layer_loads([[100.0, 100.0, 100.0, 100.0]])
        metrics = compute_detailed_metrics(layer_loads)

        assert metrics["moe_layers/cv/layer_0"] == pytest.approx(0.0, abs=1e-6)
        assert not any("aux_loss" in key for key in metrics)

    def test_keys_use_layer_labels_not_positions(self):
        """Layer 10 must not be reported as the second layer of a lexicographic name sort."""
        layer_loads = _make_layer_loads([[100.0, 100.0], [300.0, 100.0], [100.0, 400.0]], labels=["2", "10", "mtp_0"])
        metrics = compute_detailed_metrics(layer_loads)

        assert metrics["moe_layers/cv/layer_2"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["moe_layers/cv/layer_mtp_0"] > metrics["moe_layers/cv/layer_10"] > 0.0
        assert not any(key.endswith(("/layer_0", "/layer_1")) for key in metrics)
        # The busiest expert of each layer, relative to the layer's balanced share.
        assert metrics["moe_layers/utilization_max/layer_10"] == pytest.approx(1.5)
        assert metrics["moe_layers/utilization_max/layer_mtp_0"] == pytest.approx(1.6)

    def test_per_layer_utilization_max_is_the_busiest_expert(self):
        """A layer's mean utilization is 1 by construction; its busiest expert shows the imbalance."""
        layer_loads = _make_layer_loads([[100.0, 300.0], [200.0, 200.0]])
        metrics = compute_detailed_metrics(layer_loads)

        # Balanced share 200 in both layers.
        assert metrics["moe_layers/utilization_max/layer_0"] == pytest.approx(1.5)
        assert metrics["moe_layers/utilization_max/layer_1"] == pytest.approx(1.0)


class TestDiversityMetrics:
    def test_uniform_load(self):
        """Uniform load: no dead experts, diversity=1.0."""
        layer_loads = _make_layer_loads([[100.0, 100.0, 100.0, 100.0]])
        metrics = compute_brief_metrics(layer_loads)

        assert metrics["moe/dead_expert_frac_mean"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["moe/expert_diversity_mean"] == pytest.approx(1.0, abs=1e-4)
        assert metrics["moe/expert_diversity_min"] == pytest.approx(1.0, abs=1e-4)

    def test_single_expert_receives_all(self):
        """All tokens to one expert: dead_frac=0.75, diversity=0.25."""
        layer_loads = _make_layer_loads([[400.0, 0.0, 0.0, 0.0]])
        metrics = compute_brief_metrics(layer_loads)

        assert metrics["moe/dead_expert_frac_mean"] == pytest.approx(0.75, abs=1e-4)
        # exp(0) / 4 = 1/4 = 0.25
        assert metrics["moe/expert_diversity_mean"] == pytest.approx(0.25, abs=1e-4)

    def test_two_of_four_experts_used(self):
        """Two equally loaded experts out of 4: diversity=0.5."""
        layer_loads = _make_layer_loads([[200.0, 200.0, 0.0, 0.0]])
        metrics = compute_brief_metrics(layer_loads)

        assert metrics["moe/dead_expert_frac_mean"] == pytest.approx(0.5, abs=1e-4)
        # exp(log(2)) / 4 = 2/4 = 0.5
        assert metrics["moe/expert_diversity_mean"] == pytest.approx(0.5, abs=1e-4)

    def test_all_zero_load(self):
        """All experts receive 0 tokens: dead_frac=1.0, diversity=0."""
        layer_loads = _make_layer_loads([[0.0, 0.0, 0.0, 0.0]])
        metrics = compute_brief_metrics(layer_loads)

        assert metrics["moe/dead_expert_frac_mean"] == pytest.approx(1.0, abs=1e-4)
        assert metrics["moe/expert_diversity_mean"] == pytest.approx(0.0, abs=1e-4)

    def test_diversity_min_across_layers(self):
        """Min should reflect the worst layer."""
        # Layer 0: uniform (diversity=1.0), Layer 1: single expert (diversity=0.5)
        layer_loads = _make_layer_loads([[100.0, 100.0], [200.0, 0.0]])
        metrics = compute_brief_metrics(layer_loads)

        assert metrics["moe/expert_diversity_min"] == pytest.approx(0.5, abs=1e-4)
        assert metrics["moe/expert_diversity_mean"] == pytest.approx(0.75, abs=1e-4)

    def test_dead_expert_frac_max_across_layers(self):
        """Max should reflect the layer with the most dead experts."""
        layer_loads = _make_layer_loads([[100.0, 100.0, 100.0, 100.0], [400.0, 0.0, 0.0, 0.0]])
        metrics = compute_brief_metrics(layer_loads)

        assert metrics["moe/dead_expert_frac_mean"] == pytest.approx(0.375, abs=1e-4)
        assert metrics["moe/dead_expert_frac_max"] == pytest.approx(0.75, abs=1e-4)

    def test_detailed_includes_per_layer(self):
        """Detailed mode should include per-layer diversity keys."""
        layer_loads = _make_layer_loads([[100.0, 200.0], [150.0, 150.0]])
        metrics = compute_detailed_metrics(layer_loads)

        assert "moe_layers/dead_expert_frac/layer_0" in metrics
        assert "moe_layers/expert_diversity/layer_0" in metrics
        assert "moe_layers/dead_expert_frac/layer_1" in metrics
        assert "moe_layers/expert_diversity/layer_1" in metrics

    def test_brief_no_per_layer(self):
        """Brief mode should NOT include per-layer diversity keys."""
        layer_loads = _make_layer_loads([[100.0, 200.0], [150.0, 150.0]])
        metrics = compute_brief_metrics(layer_loads)

        assert "moe_layers/dead_expert_frac/layer_0" not in metrics
        assert "moe_layers/expert_diversity/layer_0" not in metrics

    def test_empty_input(self):
        """Empty input should produce empty metrics."""
        metrics = compute_brief_metrics({})
        assert "moe/dead_expert_frac_mean" not in metrics
        assert "moe/expert_diversity_mean" not in metrics


class TestExpertLoadHeatmap:
    def test_cells_show_each_experts_share_of_its_layer_in_model_order(self):
        """Rows are layers and columns are experts; a cell's color encodes load over the balanced share."""
        labels = ["2", "mtp_0"]
        balanced = expert_load_heatmap(_make_layer_loads([[100.0] * 16, [100.0] * 16], labels=labels))
        # A balanced share of 100 in both layers. Layer 2: 7 experts without tokens and expert 7 at 8x;
        # layer mtp_0: 8 experts at 1/8x and expert 15 at 8x. The other experts stay balanced.
        image = expert_load_heatmap(
            _make_layer_loads([[0.0] * 7 + [800.0] + [100.0] * 8, [12.5] * 8 + [100.0] * 7 + [800.0]], labels=labels)
        )

        assert image.dtype == np.uint8 and image.ndim == 3 and image.shape == balanced.shape
        # Labels, expert ticks and legend do not depend on the loads: only cells change.
        changed = (image != balanced).any(axis=-1)
        balanced_gray = balanced[changed]
        assert (balanced_gray == balanced_gray[0]).all() and len(set(balanced_gray[0].tolist())) == 1
        colors, counts = np.unique(image[changed], axis=0, return_counts=True)
        cell = counts.min() // 2
        assert sorted(counts.tolist()) == [2 * cell, 7 * cell, 8 * cell]
        overloaded, no_tokens, underloaded = (colors[counts == cells * cell][0].astype(int) for cells in (2, 7, 8))
        assert overloaded[0] > overloaded[2] and underloaded[2] > underloaded[0]
        assert no_tokens.sum() < min(overloaded.sum(), underloaded.sum())

        def pixels(color: np.ndarray) -> np.ndarray:
            """Coordinates (y, x) of the changed pixels of ``color``, an int array of shape [3]."""
            return np.argwhere(changed & (image == color).all(axis=-1))

        overloaded_pixels = pixels(overloaded)
        middle = overloaded_pixels[:, 0].mean()
        layer_2, layer_mtp = (
            overloaded_pixels[overloaded_pixels[:, 0] < middle],
            overloaded_pixels[overloaded_pixels[:, 0] > middle],
        )
        assert layer_2[:, 1].max() < layer_mtp[:, 1].min()
        for color, overloaded_cell in ((no_tokens, layer_2), (underloaded, layer_mtp)):
            row_pixels = pixels(color)
            assert set(row_pixels[:, 0].tolist()) == set(overloaded_cell[:, 0].tolist())
            assert row_pixels[:, 1].max() < overloaded_cell[:, 1].min()

    def test_layers_with_fewer_experts_leave_blank_cells(self):
        """Columns run to the widest layer's expert count; a narrower layer's missing experts are blank."""
        uniform = expert_load_heatmap(_make_layer_loads([[100.0] * 16, [100.0] * 16]))
        image = expert_load_heatmap(_make_layer_loads([[100.0] * 8, [100.0] * 16]))

        changed = (image != uniform).any(axis=-1)
        assert changed.any()
        assert (image[changed] == 255).all()
