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
from nemo_automodel.components.training.benchmark_summary import BenchmarkSummaryConfig
from nemo_automodel.recipes._typed_config import RecipeConfig
from nemo_automodel.recipes.llm.train_ft import TrainFinetuneRecipeForNextTokenPrediction

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "raw, expected",
    [
        ({}, None),
        ({"benchmark": True}, BenchmarkSummaryConfig()),
        # The deprecated benchmarking recipe's own section is not the switch.
        ({"benchmark": {"warmup_steps": 3}}, None),
        (
            {
                "benchmark": True,
                "step_scheduler": {"global_batch_size": 64, "local_batch_size": 2},
                "ci": {"perf_testing": {"schedule": "nightly", "warmup_steps": 3, "json_output_path": "out.json"}},
            },
            BenchmarkSummaryConfig(
                warmup_steps=3, json_output_path="out.json", global_batch_size=64, local_batch_size=2
            ),
        ),
    ],
)
def test_the_config_boundary_types_the_benchmark_summary(raw, expected):
    assert RecipeConfig(ConfigNode(raw)).benchmark_summary == expected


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


def _recipe_with_summary(config: BenchmarkSummaryConfig, *, is_main: bool) -> TrainFinetuneRecipeForNextTokenPrediction:
    """A recipe whose loop runs three steps at 1024, 8192 and 4096 tokens/s, with no model."""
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
    recipe.dist_env = SimpleNamespace(is_main=is_main, world_size=8)
    recipe._benchmark_summary = config.build()
    return recipe


def test_the_loop_records_every_step_and_reports_at_the_end(tmp_path, caplog):
    path = tmp_path / "out" / "summary.json"
    recipe = _recipe_with_summary(BenchmarkSummaryConfig(warmup_steps=1, json_output_path=str(path)), is_main=True)

    with caplog.at_level(logging.INFO):
        recipe.run_train_validation_loop()

    # Steps 2 and 3 take 1 and 2 seconds; step 1 is the warmup.
    assert "benchmark summary: 2 steps after 1 warmup steps | avg step time 1.500 s" in caplog.text
    data = json.loads(path.read_text())
    assert data["total_steps"] == 3
    assert data["first_training_step"] == 2
    assert data["tokens_per_second"] == pytest.approx(2 * 8192 / 3.0)
    assert data["avg_mfu_percent"] == pytest.approx(40.0)


def test_only_the_main_rank_reports(tmp_path, caplog):
    path = tmp_path / "summary.json"
    recipe = _recipe_with_summary(BenchmarkSummaryConfig(json_output_path=str(path)), is_main=False)

    with caplog.at_level(logging.INFO):
        recipe.run_train_validation_loop()

    assert "benchmark summary" not in caplog.text
    assert not path.exists()


def test_an_ordinary_run_has_no_summary():
    # setup() builds one only for a benchmark run; bare recipes in other tests skip setup().
    recipe = TrainFinetuneRecipeForNextTokenPrediction.__new__(TrainFinetuneRecipeForNextTokenPrediction)
    assert recipe._benchmark_summary is None
