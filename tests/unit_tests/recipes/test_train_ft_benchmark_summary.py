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

"""The end-of-run summary of a benchmark run of the fine-tune recipe."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.loggers.metric_logger import MetricsSample
from nemo_automodel.components.training.benchmark_summary import BenchmarkSummary
from nemo_automodel.recipes.llm.train_ft import TrainFinetuneRecipeForNextTokenPrediction

pytestmark = pytest.mark.cpu_only


def _bare_recipe(cfg: dict, *, is_main: bool = True) -> TrainFinetuneRecipeForNextTokenPrediction:
    recipe = TrainFinetuneRecipeForNextTokenPrediction.__new__(TrainFinetuneRecipeForNextTokenPrediction)
    recipe.cfg = ConfigNode(cfg)
    recipe.dist_env = SimpleNamespace(is_main=is_main, world_size=8)
    return recipe


@pytest.mark.parametrize(
    "cfg, warmup_steps",
    [
        ({}, None),
        ({"benchmark": True}, 0),
        ({"benchmark": True, "ci": {"perf_testing": {"schedule": "nightly", "warmup_steps": 3}}}, 3),
    ],
)
def test_only_a_benchmark_run_builds_a_summary(cfg, warmup_steps):
    summary = _bare_recipe(cfg)._build_benchmark_summary()
    if warmup_steps is None:
        assert summary is None
    else:
        assert summary.warmup_steps == warmup_steps


def test_an_ordinary_run_has_no_summary_without_setup():
    # Bare recipes in other tests skip setup(); the class default keeps their loop free of the summary.
    assert (
        TrainFinetuneRecipeForNextTokenPrediction.__new__(TrainFinetuneRecipeForNextTokenPrediction)._benchmark_summary
        is None
    )


def test_the_loop_records_every_step_and_reports_once():
    class _ThreeSteps:
        stream_exhausted = False

        def __init__(self):
            self.step = 0
            self.epoch = 0
            self.epochs = [0]
            self.is_val_step = False
            self.is_ckpt_step = False
            self.sigterm_flag = False

        def set_epoch(self, epoch):
            self.epoch = epoch

        def __iter__(self):
            for step in (1, 2, 3):
                self.step = step
                yield ["batch"]

    recipe = TrainFinetuneRecipeForNextTokenPrediction.__new__(TrainFinetuneRecipeForNextTokenPrediction)
    recipe.model_parts = [MagicMock()]
    recipe.step_scheduler = _ThreeSteps()
    recipe.dataloader = []
    recipe.max_grad_norm = 1.0
    recipe.partial_cuda_graph_manager = None
    recipe._partial_cuda_graph_capture_pending = False
    recipe._enable_qat_if_delayed = MagicMock()
    recipe._run_train_optim_step = MagicMock(
        side_effect=[
            MetricsSample(
                step=step, epoch=0, metrics={"loss": 1.0, "tps": tps, "num_tokens_per_step": 8192, "mfu": 40.0}
            )
            for step, tps in ((1, 1024.0), (2, 8192.0), (3, 4096.0))
        ]
    )
    recipe._maybe_collect_garbage = MagicMock()
    recipe._collect_moe_load_balance = MagicMock()
    recipe.log_train_metrics = MagicMock()
    recipe.save_checkpoint = MagicMock()
    recipe.val_dataloaders = {}
    recipe.metric_logger_train = SimpleNamespace(close=MagicMock())
    recipe.metric_logger_valid = {}
    recipe.checkpointer = SimpleNamespace(finalize=MagicMock())
    recipe.best_metric_key = "default"
    recipe._benchmark_summary = BenchmarkSummary(warmup_steps=1)
    recipe._report_benchmark_summary = MagicMock()

    recipe.run_train_validation_loop()

    recipe._report_benchmark_summary.assert_called_once_with(recipe._benchmark_summary)
    result = recipe._benchmark_summary.summarize(world_size=8)
    assert result["total_steps"] == 3
    assert result["first_training_step"] == 2
    # Steps 2 and 3 take 1 and 2 seconds.
    assert result["tokens_per_second"] == pytest.approx(2 * 8192 / 3.0)


def _two_steps() -> BenchmarkSummary:
    summary = BenchmarkSummary(warmup_steps=1)
    summary.record(1, 81920, 1000.0, 41.5)
    summary.record(2, 81920, 8192.0, 41.5)
    return summary


def test_the_report_logs_the_summary_and_writes_the_json(tmp_path, caplog):
    path = tmp_path / "out" / "summary.json"
    recipe = _bare_recipe(
        {
            "benchmark": True,
            "step_scheduler": {"global_batch_size": 64, "local_batch_size": 2},
            "ci": {"perf_testing": {"schedule": "nightly", "json_output_path": str(path)}},
        }
    )
    with caplog.at_level(logging.INFO):
        recipe._report_benchmark_summary(_two_steps())
    assert (
        "benchmark summary: 1 steps after 1 warmup steps | avg step time 10.000 s | tps 8192.00(1024.00/gpu)"
        " | mfu 41.500000" in caplog.text
    )
    data = json.loads(path.read_text())
    assert data["training_steps"] == 1
    assert data["avg_iter_time_seconds"] == pytest.approx(10.0)
    assert data["avg_mfu_percent"] == pytest.approx(41.5)
    assert data["global_batch_size"] == 64
    assert data["local_batch_size"] == 2
    assert data["world_size"] == 8


def test_the_report_writes_no_json_without_a_path(tmp_path, caplog, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recipe = _bare_recipe({"benchmark": True, "step_scheduler": {"global_batch_size": 64}})
    with caplog.at_level(logging.INFO):
        recipe._report_benchmark_summary(_two_steps())
    assert "benchmark summary: 1 steps after 1 warmup steps" in caplog.text
    assert list(tmp_path.iterdir()) == []


def test_only_the_main_rank_reports(tmp_path, caplog):
    path = tmp_path / "summary.json"
    recipe = _bare_recipe(
        {"benchmark": True, "ci": {"perf_testing": {"schedule": "nightly", "json_output_path": str(path)}}},
        is_main=False,
    )
    with caplog.at_level(logging.INFO):
        recipe._report_benchmark_summary(_two_steps())
    assert "benchmark summary" not in caplog.text
    assert not path.exists()
