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

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from types import BuiltinFunctionType, FunctionType, MethodType, TracebackType
from typing import TYPE_CHECKING, Self, TypeAlias

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from comet_ml import Experiment

    from nemo_automodel.components.config.loader import ConfigNode
    from nemo_automodel.components.loggers.mlflow_utils import MetricValue

logger = logging.getLogger(__name__)

# A class or function that ConfigNode resolved from a dotted path (_target_, *_fn).
ResolvedTarget: TypeAlias = type | FunctionType | BuiltinFunctionType | MethodType
# A value of a resolved config tree (ConfigNode.to_dict), which keeps those objects instead of their paths.
ConfigValue: TypeAlias = (
    "str | int | float | bool | None | ResolvedTarget | Sequence[ConfigValue] | Mapping[str, ConfigValue]"
)


class CometLogger:
    """
    Comet ML logger for experiment tracking.
    """

    def __init__(
        self,
        project_name: str,
        workspace: str | None = None,
        api_key: str | None = None,
        experiment_name: str | None = None,
        tags: list[str] | None = None,
        auto_metric_logging: bool = False,
        **kwargs: object,
    ) -> None:
        """
        Initialize Comet ML logger.

        Args:
            project_name: Name of the Comet project
            workspace: Comet workspace (optional, uses default from config/env)
            api_key: Comet API key (optional, uses COMET_API_KEY env var)
            experiment_name: Name for this experiment run (optional)
            tags: List of tags to add to the experiment
            auto_metric_logging: Whether to enable Comet's auto metric logging
            **kwargs: Additional arguments passed to comet_ml.Experiment()
        """
        try:
            import comet_ml
        except ImportError:
            raise ImportError("comet_ml is not installed. Please install it with: uv add comet_ml")

        self.comet_ml = comet_ml
        self.experiment: Experiment | None = None

        if dist.is_initialized() and dist.get_rank() == 0:
            init_kwargs = {"project_name": project_name, "auto_metric_logging": auto_metric_logging, **kwargs}
            if api_key:
                init_kwargs["api_key"] = api_key
            if workspace:
                init_kwargs["workspace"] = workspace

            self.experiment = comet_ml.Experiment(**init_kwargs)

            if experiment_name:
                self.experiment.set_name(experiment_name)
            if tags:
                self.experiment.add_tags(tags)

            logger.info(f"Comet experiment: {self.experiment.url}")

    def log_params(self, params: dict[str, ConfigValue]) -> None:
        """Log parameters to Comet.

        Args:
            params: Dictionary of parameters to log
        """
        if not dist.get_rank() == 0 or self.experiment is None:
            return

        self.experiment.log_parameters(params)

    def log_metrics(self, metrics: Mapping[str, MetricValue], step: int | None = None) -> None:
        """Log metrics to Comet.

        Args:
            metrics: Metric name to value. A tensor may have any shape ``[...]``; one with several
                elements must have a floating-point dtype and is logged as its mean. Values that are
                not numbers or tensors are skipped.
            step: Step number for the metrics (optional)
        """
        if not dist.get_rank() == 0 or self.experiment is None:
            return

        try:
            float_metrics: dict[str, float] = {}
            for key, value in metrics.items():
                if isinstance(value, torch.Tensor):
                    float_metrics[key] = value.item() if value.numel() == 1 else float(value.mean().item())
                elif isinstance(value, (int, float)):
                    float_metrics[key] = float(value)
                else:
                    logger.warning(f"Skipping metric {key} with unsupported type: {type(value)}")

            self.experiment.log_metrics(float_metrics, step=step)
        except Exception as e:
            logger.warning(f"Failed to log metrics: {e}")

    def end(self) -> None:
        """End the Comet experiment."""
        if self.experiment is not None:
            self.experiment.end()
            logger.info("Comet experiment ended successfully")

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> None:
        self.end()


def build_comet(cfg: ConfigNode) -> CometLogger:
    """Build a Comet logger from a raw config object.

    Back-compat shim. The logger-construction logic lives in
    :meth:`nemo_automodel.components.loggers.loggers.CometConfig.build` (the
    single implementation); recipes construct ``CometConfig`` via
    ``RecipeConfig.comet`` and call ``build`` directly. This wrapper maps a raw
    cfg's ``comet:`` block onto the typed config so existing callers keep working.

    Args:
        cfg: Configuration object containing Comet settings.

    Returns:
        CometLogger instance.
    """
    from nemo_automodel.components.loggers.loggers import CometConfig

    comet_config = cfg.get("comet", {})
    if not comet_config:
        raise ValueError("Comet configuration not found in config")

    project_name = comet_config.get("project_name", None)
    if not project_name:
        raise ValueError("comet.project_name is required")

    model_name = None
    if hasattr(cfg, "model") and hasattr(cfg.model, "pretrained_model_name_or_path"):
        model_name = cfg.model.pretrained_model_name_or_path

    config = CometConfig(
        project_name=project_name,
        workspace=comet_config.get("workspace", None),
        api_key=comet_config.get("api_key", None),
        experiment_name=comet_config.get("experiment_name", None),
        tags=list(comet_config.get("tags", [])),
        auto_metric_logging=comet_config.get("auto_metric_logging", False),
    )
    return config.build(model_name=model_name)
