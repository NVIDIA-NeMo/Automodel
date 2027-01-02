# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import types
from unittest.mock import Mock, call

import pytest

from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.loggers.metric_logger import MetricsSample


@pytest.fixture
def recipe():
    from nemo_automodel.recipes.llm.train_ft import TrainFinetuneRecipeForNextTokenPrediction

    recipe = TrainFinetuneRecipeForNextTokenPrediction(cfg=ConfigNode({}))
    recipe.dist_env = types.SimpleNamespace(is_main=True)
    recipe.wandb_run = None
    recipe.comet_logger = None
    return recipe


def test_log_train_metrics_calls_mlflow(monkeypatch, recipe):
    import mlflow

    # Recipe now calls module-level mlflow.log_metrics directly, gated by mlflow.active_run()
    log_metrics_mock = Mock()
    monkeypatch.setattr(mlflow, "active_run", lambda: object())
    monkeypatch.setattr(mlflow, "log_metrics", log_metrics_mock)

    recipe.step_scheduler = types.SimpleNamespace(step=7, is_remote_logging_step=True)
    recipe.metric_logger_train = types.SimpleNamespace(log=lambda x: None)

    # Avoid cuda calls on environments without GPUs
    import torch.cuda

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None, raising=False)

    log_data = MetricsSample(
        step=7,
        epoch=1,
        metrics={
            "loss": 1.23,
            "grad_norm": 0.5,
            "lr": 1e-3,
            "mem": 0.1,
            "tps": 10.0,
            "tps_per_gpu": 5.0,
            "num_label_tokens": 42,
            "num_tokens_per_step": 64,
            "mfu": 0.35,
        },
    )
    recipe.log_train_metrics(log_data)

    log_metrics_mock.assert_called_once()
    args, kwargs = log_metrics_mock.call_args
    # First arg is a flat dict of metrics + step/epoch/timestamp
    assert isinstance(args[0], dict) and kwargs.get("step") == log_data.step
    assert args[0]["num_tokens_per_step"] == 64
    assert args[0]["mfu"] == pytest.approx(0.35)


def test_log_val_metrics_calls_mlflow(monkeypatch, recipe):
    import mlflow

    log_metrics_mock = Mock()
    monkeypatch.setattr(mlflow, "active_run", lambda: object())
    monkeypatch.setattr(mlflow, "log_metrics", log_metrics_mock)

    # No JSONL logger passed (None) to keep test minimal

    log_data = MetricsSample(
        step=3, epoch=0, metrics={"val_loss": 0.99, "lr": 5e-4, "num_label_tokens": 100, "mem": 0.2}
    )
    recipe.log_val_metrics("default", log_data, metric_logger=None)

    log_metrics_mock.assert_called_once()
    args, kwargs = log_metrics_mock.call_args
    assert isinstance(args[0], dict) and kwargs.get("step") == log_data.step


def _kd_recipe(modality):
    if modality == "llm":
        from nemo_automodel.recipes.llm.kd import KnowledgeDistillationRecipeForNextTokenPrediction as recipe_cls
    else:
        from nemo_automodel.recipes.vlm.kd import KnowledgeDistillationRecipeForVLM as recipe_cls

    recipe = recipe_cls(cfg=ConfigNode({}))
    recipe.dist_env = types.SimpleNamespace(is_main=True)
    recipe.step_scheduler = types.SimpleNamespace(step=7, is_remote_logging_step=True)
    recipe.metric_logger_train = Mock()
    recipe.metric_logger_valid = Mock()
    recipe.wandb_run = None
    recipe.comet_logger = Mock()
    recipe.kd_ratio = 0.5
    return recipe


@pytest.fixture
def mlflow_log_metrics(monkeypatch):
    import mlflow
    import torch

    log_metrics_mock = Mock()
    monkeypatch.setattr(mlflow, "active_run", lambda: object())
    monkeypatch.setattr(mlflow, "log_metrics", log_metrics_mock)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None, raising=False)
    return log_metrics_mock


@pytest.mark.parametrize("modality", ["llm", "vlm"])
def test_kd_log_train_metrics_calls_mlflow(mlflow_log_metrics, modality):
    recipe = _kd_recipe(modality)
    metrics = {"loss": 1.5, "ce_loss": 2.0, "kd_loss": 1.0, "lr": 1e-3, "mem": 0.1, "tps": 10.0}
    log_data = MetricsSample(step=7, epoch=1, metrics=metrics | {"kd_ratio": 0.5, "temperature": 2.0})

    recipe.log_train_metrics(log_data)

    mlflow_log_metrics.assert_called_once()
    (logged,), kwargs = mlflow_log_metrics.call_args
    assert kwargs == {"step": 7}
    assert logged.items() >= metrics.items()
    if modality == "llm":
        recipe.comet_logger.log_metrics.assert_called_once()

    recipe.step_scheduler.is_remote_logging_step = False
    recipe.log_train_metrics(log_data)
    mlflow_log_metrics.assert_called_once()


def test_kd_log_val_metrics_names_each_validation_set(mlflow_log_metrics):
    recipe = _kd_recipe("llm")
    metrics = {"val_loss": 1.5, "ce_loss": 2.0, "kd_loss": 1.0, "lr": 1e-3, "num_label_tokens": 3}
    log_data = MetricsSample(step=3, epoch=0, metrics=metrics)

    recipe.log_val_metrics("default", log_data)
    recipe.log_val_metrics("squad", log_data)

    default = {
        "val_loss": 1.5,
        "val/ce_loss": 2.0,
        "val/kd_loss": 1.0,
        "val/lr": 1e-3,
        "val/num_label_tokens": 3,
    }
    expected = [call(default, step=3), call({f"val_squad/{k}": v for k, v in metrics.items()}, step=3)]
    assert mlflow_log_metrics.call_args_list == expected
    assert recipe.comet_logger.log_metrics.call_args_list == expected


@pytest.mark.parametrize("modality", ["llm", "vlm"])
def test_kd_validation_leaves_training_metrics_alone(mlflow_log_metrics, modality):
    recipe = _kd_recipe(modality)
    shared = {"lr": 1e-3, "mem": 0.1}
    training = {"loss": 1.5, "ce_loss": 2.0, "kd_loss": 1.0, "num_label_tokens": 8, "tps": 10.0} | shared
    validation = {"val_loss": 5.5, "ce_loss": 6.0, "kd_loss": 5.0, "num_label_tokens": 3} | shared
    val_name = ("default",) if modality == "llm" else ()

    # Training skips the remote loggers at step 5; validation doesn't.
    for step, is_remote_logging_step in ((3, True), (5, False)):
        recipe.step_scheduler.is_remote_logging_step = is_remote_logging_step
        extra = {"kd_ratio": 0.5, "temperature": 2.0}
        recipe.log_train_metrics(MetricsSample(step=step, epoch=0, metrics=training | extra))
        recipe.log_val_metrics(*val_name, MetricsSample(step=step, epoch=0, metrics=validation))

    trackers = [mlflow_log_metrics] + ([recipe.comet_logger.log_metrics] if modality == "llm" else [])
    for log_metrics in trackers:
        series = {}
        for (logged,), kwargs in log_metrics.call_args_list:
            for name, value in logged.items():
                series.setdefault(name, []).append((kwargs["step"], value))

        assert {name: series[name] for name in training} == {k: [(3, v)] for k, v in training.items()}
        assert series["step"] == [(3, 3)]
        assert series["val_loss"] == [(3, 5.5), (5, 5.5)]
        assert series["val/ce_loss"] == [(3, 6.0), (5, 6.0)]
        assert series["val/kd_loss"] == [(3, 5.0), (5, 5.0)]
