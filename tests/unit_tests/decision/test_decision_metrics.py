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

"""Regression tests for decision evaluation metrics."""

import json
from pathlib import Path

import pytest

from nemo_automodel.components.eval.decision.metrics import DecisionEvaluator, save_summary


def test_mixed_optional_rewards() -> None:
    """Average rewards only across predictions with reward values."""
    evaluator = DecisionEvaluator()

    evaluator.add("r1", "q", ["a", "b"], [0.75, 0.25], 0, [2.0, -2.0])
    evaluator.add("r2", "q", ["a", "b"], [0.6, 0.4], 1)

    overall = evaluator.summary()["overall"]

    assert overall["n"] == 2.0
    assert overall["accuracy"] == 0.5
    assert overall["reward"] == pytest.approx(2.0)
    assert overall["expected_reward"] == pytest.approx(1.0)
    assert evaluator.predictions()[1]["rewards"] is None


def test_unlabelled_prediction_with_rewards() -> None:
    """Include unlabelled decisions in reward metrics only."""
    evaluator = DecisionEvaluator()

    evaluator.add("r1", "q", ["a", "b"], [0.25, 0.75], -100, [-1.0, 1.0])

    overall = evaluator.summary()["overall"]

    assert overall["n"] == 1.0
    assert overall["exact_match"] == 0.0

    for metric in ("accuracy", "nll", "brier", "ece"):
        assert metric not in overall

    assert overall["reward"] == pytest.approx(1.0)
    assert overall["expected_reward"] == pytest.approx(0.5)


def test_summary_and_predictions_json_round_trip(tmp_path: Path) -> None:
    """Preserve nested metadata and optional run information."""
    evaluator = DecisionEvaluator(slice_keys=["domain"])

    evaluator.add(
        "r1",
        "q",
        ["a", "b"],
        [0.8, 0.2],
        0,
        meta={
            "domain": "telecom",
            "priority": 2,
            "nested": {"scores": [1.0, None]},
        },
    )

    summary = evaluator.summary()

    assert summary["slices"]["domain"]["telecom"]["accuracy"] == 1.0

    summary["run"] = {
        "mode": "eval",
        "split": "test",
        "skipped_questions": 2,
    }

    destination = tmp_path / "nested" / "metrics.json"

    save_summary(summary, destination)

    assert json.loads(destination.read_text(encoding="utf-8")) == summary

    predictions = evaluator.predictions()

    assert predictions[0]["meta"] == {
        "domain": "telecom",
        "priority": 2,
        "nested": {"scores": [1.0, None]},
    }
    assert json.loads(json.dumps(predictions)) == predictions
