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

import pytest
import torch

from nemo_automodel.components.moe.load_balance_metrics import (
    ExpertLoadRecord,
    compute_brief_metrics,
    compute_detailed_metrics,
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
        metrics = compute_brief_metrics(layer_loads, top_k=4)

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
        assert "moe/layer_0/cv" not in metrics
        assert "moe/layer_1/cv" not in metrics
        assert "moe/layer_0/utilization_mean" not in metrics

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

    def test_expert_utilization_top_k_global(self):
        """Top-K filtering should emit top/bottom K experts globally across all layers."""
        layer_loads = _make_layer_loads(
            [
                [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 900.0],
                [50.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0],
            ]
        )
        metrics = compute_brief_metrics(layer_loads, top_k=2)

        util_keys = [k for k in metrics if k.startswith("moe_expert_utilization/layer_")]
        assert len(util_keys) <= 4

        # Global top and bottom should be present
        assert "moe_expert_utilization/layer_0_expert_7" in metrics
        assert "moe_expert_utilization/layer_1_expert_0" in metrics

    def test_top_k_caps_total_keys(self):
        """With many layers, total expert utilization keys should be at most 2*top_k."""
        layer_loads = _make_layer_loads(
            [
                [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0],
                [110.0, 210.0, 310.0, 410.0, 510.0, 610.0, 710.0, 810.0],
                [120.0, 220.0, 320.0, 420.0, 520.0, 620.0, 720.0, 820.0],
                [130.0, 230.0, 330.0, 430.0, 530.0, 630.0, 730.0, 830.0],
            ]
        )
        metrics = compute_brief_metrics(layer_loads, top_k=3)

        util_keys = [k for k in metrics if k.startswith("moe_expert_utilization/layer_")]
        assert len(util_keys) <= 6

    def test_top_k_zero_disables_expert_utilization(self):
        """top_k=0 should produce no moe_expert_utilization/ keys."""
        layer_loads = _make_layer_loads([[100.0, 200.0, 300.0, 400.0]])
        metrics = compute_brief_metrics(layer_loads, top_k=0)

        util_keys = [k for k in metrics if k.startswith("moe_expert_utilization/")]
        assert len(util_keys) == 0
        # Aggregate metrics should still be present
        assert "moe/cv_mean" in metrics
        assert "moe/expert_utilization_median" in metrics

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

        assert "moe/layer_0/cv" in metrics
        assert "moe/layer_1/cv" in metrics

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

    def test_includes_expert_utilization(self):
        """Detailed mode should include top-K/bottom-K expert utilization."""
        layer_loads = _make_layer_loads([[100.0, 200.0, 300.0, 800.0]])
        metrics = compute_detailed_metrics(layer_loads, top_k=2)

        util_keys = [k for k in metrics if k.startswith("moe_expert_utilization/layer_")]
        assert len(util_keys) <= 4
        assert "moe_expert_utilization/layer_0_expert_3" in metrics
        assert "moe_expert_utilization/layer_0_expert_0" in metrics

    def test_top_k_zero_disables_expert_utilization(self):
        """top_k=0 should produce no moe_expert_utilization/ keys in detailed mode."""
        layer_loads = _make_layer_loads([[100.0, 200.0, 300.0, 400.0]])
        metrics = compute_detailed_metrics(layer_loads, top_k=0)

        util_keys = [k for k in metrics if k.startswith("moe_expert_utilization/")]
        assert len(util_keys) == 0
        # Per-layer and aggregate metrics should still be present
        assert "moe/layer_0/cv" in metrics
        assert "moe/cv_mean" in metrics
        assert "moe/expert_utilization_median" in metrics

    def test_per_layer_values_correct(self):
        """Per-layer CV should match expected values."""
        layer_loads = _make_layer_loads([[100.0, 100.0, 100.0, 100.0]])
        metrics = compute_detailed_metrics(layer_loads)

        assert metrics["moe/layer_0/cv"] == pytest.approx(0.0, abs=1e-6)
        assert "moe/layer_0/aux_loss" not in metrics

    def test_keys_use_layer_labels_not_positions(self):
        """Layer 10 must not be reported as the second layer of a lexicographic name sort."""
        layer_loads = _make_layer_loads([[100.0, 100.0], [300.0, 100.0], [100.0, 400.0]], labels=["2", "10", "mtp_0"])
        metrics = compute_detailed_metrics(layer_loads, top_k=2)

        assert metrics["moe/layer_2/cv"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["moe/layer_mtp_0/cv"] > metrics["moe/layer_10/cv"] > 0.0
        assert not any(key.startswith(("moe/layer_0/", "moe/layer_1/")) for key in metrics)
        # The globally most and least utilized experts keep their layer's label.
        assert metrics["moe_expert_utilization/layer_10_expert_0"] == pytest.approx(1.5)
        assert metrics["moe_expert_utilization/layer_10_expert_1"] == pytest.approx(0.5)
        assert metrics["moe_expert_utilization/layer_mtp_0_expert_0"] == pytest.approx(0.4)
        assert metrics["moe_expert_utilization/layer_mtp_0_expert_1"] == pytest.approx(1.6)

    def test_includes_per_layer_utilization_mean(self):
        """Detailed mode should include per-layer utilization means."""
        layer_loads = _make_layer_loads([[100.0, 300.0], [200.0, 200.0]])
        metrics = compute_detailed_metrics(layer_loads)

        # Layer 0: ideal=200, ratios=[0.5, 1.5] -> mean=1.0
        assert "moe/layer_0/utilization_mean" in metrics
        assert metrics["moe/layer_0/utilization_mean"] == pytest.approx(1.0, abs=1e-4)
        # Layer 1: ideal=200, ratios=[1.0, 1.0] -> mean=1.0
        assert "moe/layer_1/utilization_mean" in metrics
        assert metrics["moe/layer_1/utilization_mean"] == pytest.approx(1.0, abs=1e-4)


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

    def test_detailed_includes_per_layer(self):
        """Detailed mode should include per-layer diversity keys."""
        layer_loads = _make_layer_loads([[100.0, 200.0], [150.0, 150.0]])
        metrics = compute_detailed_metrics(layer_loads)

        assert "moe/layer_0/dead_expert_frac" in metrics
        assert "moe/layer_0/expert_diversity" in metrics
        assert "moe/layer_1/dead_expert_frac" in metrics
        assert "moe/layer_1/expert_diversity" in metrics

    def test_brief_no_per_layer(self):
        """Brief mode should NOT include per-layer diversity keys."""
        layer_loads = _make_layer_loads([[100.0, 200.0], [150.0, 150.0]])
        metrics = compute_brief_metrics(layer_loads)

        assert "moe/layer_0/dead_expert_frac" not in metrics
        assert "moe/layer_0/expert_diversity" not in metrics

    def test_empty_input(self):
        """Empty input should produce empty metrics."""
        metrics = compute_brief_metrics({})
        assert "moe/dead_expert_frac_mean" not in metrics
        assert "moe/expert_diversity_mean" not in metrics
