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

"""Typed configs for remote loggers (WandB, Trackio, MLflow, Comet, SwanLab).

Each logger config is a plain dataclass exposing its YAML-configurable fields
plus a ``build(...)`` method that initialises and returns the logger / run
object.  Loggers are a closed, section-named set (no ``_target_`` dispatch), so
there is no free builder function — ``config.build(...)`` is the entry point.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from nemo_automodel.components.loggers.wandb_utils import WandbLogger
from nemo_automodel.shared.import_utils import safe_import, safe_import_from

if TYPE_CHECKING:
    from mlflow.entities import Run as MlflowRun
    from wandb.sdk.wandb_run import Run

    from nemo_automodel.components.loggers.comet_utils import CometLogger
    from nemo_automodel.components.loggers.mlflow_utils import ParamValue
    from nemo_automodel.components.loggers.trackio_utils import TrackioLogger

logger = logging.getLogger(__name__)

_EMPTY_RUN_CONFIG: Mapping[str, Any] = MappingProxyType({})

# The SwanLabConfig whose mirror is installed in this process (it cannot be undone).
_SWANLAB_MIRROR_INSTALLED: "SwanLabConfig | None" = None


def _builtin_scalar(value: Any) -> Any:
    """Return a 0-d numpy / torch value as the equivalent Python scalar; anything else unchanged."""
    if getattr(value, "ndim", None) == 0 and hasattr(value, "item"):
        return value.item()
    return value


def _patch_mirror_values(swanlab: Any) -> None:
    """Make ``swanlab.sync_wandb`` forward every value W&B logs.

    The mirror (swanlab 0.10) forwards only Python ``int``/``float``/``bool``/``str``
    values and SwanLab rejects strings as scalars, so a 0-d numpy or torch value
    (e.g. ``grad_norm``) is dropped and a string (e.g. the per-step ``timestamp``)
    fails to log. Unwrap 0-d values in ``Run.log`` before the mirror filters them
    (the same hook ``sync_wandb`` patches; W&B stores the same number either way)
    and log strings to SwanLab as text.
    """
    _, run_cls = safe_import_from("wandb.sdk.wandb_run", "Run")
    log_mirrored = run_cls.log

    def log_builtin_scalars(
        run: Run, data: Mapping[str, object] | None = None, *args: object, **kwargs: object
    ) -> None:
        if isinstance(data, Mapping):
            data = {k: _builtin_scalar(v) for k, v in data.items()}
        return log_mirrored(run, data, *args, **kwargs)

    run_cls.log = log_builtin_scalars
    log_scalars = swanlab.log

    def log_strings_as_text(data: Mapping[str, object], step: int | None = None) -> None:
        return log_scalars({k: swanlab.Text(v) if isinstance(v, str) else v for k, v in data.items()}, step=step)

    swanlab.log = log_strings_as_text


@dataclass
class SwanLabConfig:
    """Also log the W&B run to SwanLab (maps to the YAML ``wandb.swanlab:`` block).

    SwanLab is an additional experiment tracker next to W&B; it is also useful
    where Weights & Biases is not reachable. Instead of a parallel set of
    logging calls in every recipe, it patches
    ``wandb`` through ``swanlab.sync_wandb`` so every ``wandb.init`` /
    ``wandb.log`` / ``wandb.config.update`` / ``finish`` a recipe makes is
    forwarded to SwanLab. SwanLab therefore records the items W&B records: the
    run name, project, tags, group, notes, the full run config, and every logged
    number, string, and image at the same step. See the SwanLab logging guide
    for the differences (e.g. W&B tables and histograms are not mirrored).

    The SwanLab API key is read by the SDK from ``SWANLAB_API_KEY`` (or a prior
    ``swanlab login``); it is never part of the YAML.

    Attributes:
        mode: SwanLab mode: ``online``, ``local``, ``offline``, or ``disabled``.
        workspace: SwanLab workspace (user or organization). ``None`` uses the
            account's default workspace.
        log_dir: Local directory for SwanLab run files. ``None`` uses the SDK default.
        upload_to_wandb: Keep uploading to W&B as usual (default). Set it to
            ``False`` where W&B is not reachable: W&B then runs in offline mode
            and only SwanLab receives the run.
    """

    mode: str = "online"
    workspace: str | None = None
    log_dir: str | None = None
    upload_to_wandb: bool = True

    def mirror_wandb(self) -> None:
        """Patch ``wandb`` so the next ``wandb.init`` and all its logging also go to SwanLab.

        Must run before ``wandb.init``. The patch is process-wide and cannot be
        undone, so it is installed once: patching twice would forward every call to
        SwanLab twice, and a later call with different settings is ignored with a
        warning.
        """
        global _SWANLAB_MIRROR_INSTALLED
        if _SWANLAB_MIRROR_INSTALLED is not None:
            if _SWANLAB_MIRROR_INSTALLED != self:
                logger.warning(
                    "The SwanLab mirror is already installed with %s; ignoring the new settings %s.",
                    _SWANLAB_MIRROR_INSTALLED,
                    self,
                )
            return
        _, swanlab = safe_import(
            "swanlab",
            msg="swanlab is not installed. To enable SwanLab experiment tracking, run: uv add nemo-automodel[swanlab]",
        )
        swanlab.sync_wandb(
            mode=self.mode,
            wandb_run=self.upload_to_wandb,
            workspace=self.workspace,
            log_dir=self.log_dir,
        )
        _patch_mirror_values(swanlab)
        _SWANLAB_MIRROR_INSTALLED = self


@dataclass
class WandbConfig:
    """User-facing WandB configuration (maps to the YAML ``wandb:`` block).

    The named fields are the common ones; any other key under the YAML
    ``wandb:`` block (e.g. ``mode``, ``dir``, ``resume``) is a valid
    ``wandb.init()`` kwarg and is preserved verbatim in ``extra`` and
    forwarded to ``wandb.init()``.

    Attributes:
        project: WandB project name.
        entity: WandB team / entity.  ``None`` uses the default from
            the wandb config or ``WANDB_ENTITY`` env var.
        name: Display name for the run.  When empty, ``build`` derives
            one from the model name.
        group: Group name for related runs.
        tags: List of string tags attached to the run.
        notes: Free-text notes shown in the WandB UI.
        swanlab: Optional :class:`SwanLabConfig` that mirrors this run to
            SwanLab (the ``wandb.swanlab:`` sub-block).
        extra: Any additional ``wandb.init()`` kwargs (``mode``, ``dir``,
            ...) carried through unfiltered.
    """

    project: str = "automodel"
    entity: str | None = None
    name: str = ""
    group: str | None = None
    tags: list[str] = field(default_factory=list)
    notes: str | None = None
    swanlab: SwanLabConfig | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_kwargs(cls, **kwargs: Any) -> "WandbConfig":
        """Build from a flat kwargs dict, routing unknown keys to ``extra``.

        Keys matching a named field are assigned directly; everything else
        (valid ``wandb.init`` params such as ``mode``/``dir`` that are not
        first-class fields here) is preserved in ``extra``.
        """
        known = {f.name for f in fields(cls) if f.name != "extra"}
        direct = {k: v for k, v in kwargs.items() if k in known}
        extra = {k: v for k, v in kwargs.items() if k not in known}
        if "extra" in kwargs:  # caller passed an explicit extra mapping
            extra = {**extra, **(kwargs["extra"] or {})}
            extra.pop("extra", None)
        swanlab = direct.get("swanlab")
        if isinstance(swanlab, Mapping):
            direct["swanlab"] = SwanLabConfig(**swanlab)
        elif swanlab is not None and not isinstance(swanlab, SwanLabConfig):
            raise TypeError(f"wandb.swanlab must be a mapping of SwanLab options, got {swanlab!r}")
        return cls(**direct, extra=extra)

    def build(
        self, run_config: Mapping[str, Any] = _EMPTY_RUN_CONFIG, model_name: str | None = None
    ) -> WandbLogger | None:
        """Initialise WandB and return the logger for the run.

        Args:
            run_config: Training config mapping logged to the WandB run. Defaults to an empty mapping.
            model_name: Optional model name used to derive the run name
                when ``name`` is empty.

        Returns:
            A :class:`~nemo_automodel.components.loggers.wandb_utils.WandbLogger` for the run, or ``None`` when wandb
            cannot be imported or W&B reports a communication error while starting the run.
        """
        if not isinstance(run_config, Mapping):
            raise TypeError("run_config must be a mapping")
        has_wandb, wandb = safe_import("wandb")
        if not has_wandb:
            logger.warning(
                "wandb is not installed. Continuing without W&B. "
                "To enable W&B experiment tracking, run: uv add nemo-automodel[wandb]"
            )
            return None

        if self.swanlab is not None:
            self.swanlab.mirror_wandb()

        named = {}
        for config_field in fields(self):
            if config_field.name in ("extra", "swanlab"):
                continue
            value = getattr(self, config_field.name)
            if value is not None:
                named[config_field.name] = value
        # ``extra`` (e.g. mode/dir) is forwarded verbatim; named fields win on collision.
        kwargs = {**self.extra, **named}
        if kwargs.get("name", "") == "" and model_name:
            kwargs["name"] = "_".join(model_name.split("/")[-2:])
        # A previously installed mirror also wraps this init, even without a swanlab config.
        swanlab = None
        if _SWANLAB_MIRROR_INSTALLED is not None:
            _, swanlab = safe_import("swanlab")
        had_swanlab_run = swanlab is not None and swanlab.has_run()
        try:
            run = wandb.init(
                **kwargs,
                config=dict(run_config),
                settings=wandb.Settings(silent=True),
            )
        except wandb.errors.CommError as exc:
            if swanlab is not None and not had_swanlab_run and swanlab.has_run():
                swanlab.finish(state="crashed", error=str(exc))
            logger.warning(
                "W&B could not start run %r in project %r (entity %r). Continuing without W&B. %s",
                kwargs.get("name"),
                self.project,
                self.entity,
                exc,
            )
            return None
        if url := run.url:
            logger.info("🚀 View run at %s", url)
        return WandbLogger(run)


@dataclass
class TrackioConfig:
    """User-facing Trackio configuration (maps to the YAML ``trackio:`` block).

    `Trackio <https://github.com/gradio-app/trackio>`_ is a local-first experiment tracker with a ``wandb``-style
    API. Runs are stored locally (``TRACKIO_DIR``) unless ``space_id`` syncs them to a Hugging Face Space. Any other
    key under the YAML ``trackio:`` block (e.g. ``resume``, ``private``, ``server_url``, ``bucket_id``,
    ``auto_log_gpu``) is a valid ``trackio.init()`` kwarg and is preserved verbatim in ``extra``.

    Attributes:
        project: Trackio project name.
        name: Display name for the run. When empty, ``build`` derives one from the model name.
        group: Group name for related runs.
        space_id: Hugging Face Space (``"user/space"`` or ``"space"``) to sync the project to. ``None`` keeps the
            run local (or uses ``TRACKIO_SPACE_ID``).
        extra: Any additional ``trackio.init()`` kwargs carried through unfiltered.
    """

    project: str = "automodel"
    name: str = ""
    group: str | None = None
    space_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_kwargs(cls, **kwargs: Any) -> "TrackioConfig":
        """Build from a flat kwargs dict, routing unknown keys to ``extra``."""
        known = {f.name for f in fields(cls) if f.name != "extra"}
        direct = {k: v for k, v in kwargs.items() if k in known}
        extra = {k: v for k, v in kwargs.items() if k not in known}
        if "extra" in kwargs:  # caller passed an explicit extra mapping
            extra = {**extra, **(kwargs["extra"] or {})}
            extra.pop("extra", None)
        return cls(**direct, extra=extra)

    def build(
        self, run_config: Mapping[str, Any] | None = None, model_name: str | None = None
    ) -> "TrackioLogger | None":
        """Initialise a Trackio run on rank 0 and return its logger.

        Args:
            run_config: JSON-compatible run config, already serialized at the recipe boundary (e.g.
                ``RecipeConfig.to_yaml_dict(use_orig_values=True)``).
            model_name: Optional model name used to derive the run name when ``name`` is empty.

        Returns:
            A :class:`~nemo_automodel.components.loggers.trackio_utils.TrackioLogger` on rank 0, ``None`` on other
            ranks so only one process writes the run.
        """
        import torch.distributed as dist

        from nemo_automodel.components.loggers.trackio_utils import TrackioLogger

        if dist.is_initialized() and dist.get_rank() != 0:
            return None
        _, trackio = safe_import(
            "trackio",
            msg="trackio is not installed. To enable Trackio experiment tracking, run: uv add nemo-automodel[trackio]",
        )
        named = {}
        for config_field in fields(self):
            if config_field.name == "extra":
                continue
            value = getattr(self, config_field.name)
            if value is not None:
                named[config_field.name] = value
        # ``extra`` (e.g. resume/private) is forwarded verbatim; named fields win on collision.
        kwargs = {**self.extra, **named}
        if kwargs.get("name", "") == "":
            kwargs["name"] = "_".join(model_name.split("/")[-2:]) if model_name else None
        config = None
        if run_config is not None:
            # ``trackio.init`` raises on top-level config keys starting with "_" (reserved for its own
            # ``_Username``/``_Created``/``_Group``); YAML anchor-only sections such as ``_validation_dataset`` are
            # not part of the run, so they are left out.
            config = {k: v for k, v in run_config.items() if not str(k).startswith("_")}
        run = trackio.init(**kwargs, config=config)
        return TrackioLogger(run)


@dataclass
class MLflowConfig:
    """User-facing MLflow configuration (maps to the YAML ``mlflow:`` block).

    Attributes:
        experiment_name: MLflow experiment name.
        run_name: Display name for the run.
        tracking_uri: MLflow tracking server URI. ``None`` delegates to
            ``MLFLOW_TRACKING_URI`` and then MLflow's local default
            (``sqlite:///mlflow.db`` in current releases).
        artifact_location: Root artifact store URI for the experiment.
        tags: Dictionary of string tags attached to the run.
        resume: When ``True`` (default), look for a ``mlflow_run_id``
            sidecar in the checkpoint dir and resume that run.
        description: Free-text description shown in the MLflow UI
            (sets the ``mlflow.note.content`` tag).
        flatten_depth: Nesting depth for ``mlflow.log_params``.
            ``1`` (default) splits one level; ``None`` is fully recursive.
    """

    experiment_name: str = "automodel-experiment"
    run_name: str = ""
    tracking_uri: str | None = None
    artifact_location: str | None = None
    tags: dict[str, str] = field(default_factory=dict)
    resume: bool = True
    description: str | None = None
    flatten_depth: int | None = 1

    def build(
        self, checkpoint_dir: str | None = None, run_config: Mapping[str, ParamValue] | None = None
    ) -> MlflowRun | None:
        """Initialise MLflow on rank 0 and start (or resume) a run.

        Installs a ``sys.excepthook`` so crashed jobs report as FAILED rather
        than FINISHED.  On non-rank-0 processes returns ``None``.

        Args:
            checkpoint_dir: Checkpoint directory used to persist / read the
                ``mlflow_run_id`` sidecar for run resumption.
            run_config: Full training config dict logged as MLflow params
                and as a ``config.yaml`` artifact.

        Returns:
            Active ``mlflow.entities.Run`` on rank 0, or ``None``.
        """
        import logging as _logging
        import os
        from pathlib import Path

        import torch.distributed as dist

        _logger = _logging.getLogger(__name__)

        if not (dist.is_initialized() and dist.get_rank() == 0):
            return None

        _, mlflow = safe_import(
            "mlflow",
            msg=(
                "mlflow is not installed. To enable MLflow experiment tracking, run: uv add nemo-automodel[mlflow]. "
                "For the full MLflow stack (server, UI): uv add nemo-automodel[mlflow-full]"
            ),
        )

        if self.tracking_uri is not None:
            mlflow.set_tracking_uri(self.tracking_uri)

        try:
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            experiment_id = (
                experiment.experiment_id
                if experiment is not None
                else mlflow.create_experiment(name=self.experiment_name, artifact_location=self.artifact_location)
            )
        except Exception as e:
            _logger.warning(f"Failed to create/get experiment: {e}")
            experiment_id = "0"

        tags = dict(self.tags)

        # Resume logic: env var always honoured; sidecar lookup gated by resume.
        sidecar = Path(checkpoint_dir) / "mlflow_run_id" if checkpoint_dir else None
        existing_run_id = os.environ.get("MLFLOW_RUN_ID") or (
            sidecar.read_text().strip() if self.resume and sidecar and sidecar.exists() else None
        )

        if self.description is not None:
            tags["mlflow.note.content"] = self.description

        run = mlflow.start_run(
            experiment_id=experiment_id,
            run_id=existing_run_id,
            run_name=self.run_name,
            tags=tags,
        )

        # Persist run_id for future resume.
        if existing_run_id is None and sidecar is not None:
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            sidecar.write_text(run.info.run_id)

        # Install failure hook so crashed runs show as FAILED.
        from nemo_automodel.components.loggers.mlflow_utils import _install_mlflow_failure_hook

        _install_mlflow_failure_hook()

        # Log config as params + artifact.
        if run_config is not None:
            config_dict = dict(run_config)
            if existing_run_id is None:
                from nemo_automodel.components.loggers.mlflow_utils import flatten_params_for_mlflow

                mlflow.log_params(flatten_params_for_mlflow(config_dict, max_depth=self.flatten_depth))
                mlflow.log_dict(config_dict, "config.yaml")
            else:
                from datetime import datetime, timezone

                ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                mlflow.log_dict(config_dict, f"config.resumed-{ts}.yaml")

        _logger.info(f"MLflow run started: {run.info.run_id}")
        _logger.info(f"View run at: {mlflow.get_tracking_uri()}/#/experiments/{experiment_id}/runs/{run.info.run_id}")

        return run


@dataclass
class CometConfig:
    """User-facing Comet ML configuration.

    Attributes:
        project_name: Comet project name.
        workspace: Comet workspace.  ``None`` uses the default.
        api_key: Comet API key.  ``None`` reads from ``COMET_API_KEY`` env var.
        experiment_name: Display name for this experiment run.
        tags: List of string tags attached to the experiment.
        auto_metric_logging: Enable Comet's automatic metric logging.
    """

    project_name: str = "automodel"
    workspace: str | None = None
    api_key: str | None = None
    experiment_name: str | None = None
    tags: list[str] = field(default_factory=list)
    auto_metric_logging: bool = False

    def build(self, model_name: str | None = None) -> CometLogger:
        """Initialise Comet ML and return the logger (active on rank 0).

        When ``model_name`` is provided a ``model:<name>`` tag is appended and,
        if ``experiment_name`` is empty, one is derived from the model name.

        Args:
            model_name: Optional model name used to tag the run and derive an
                experiment name when none is set.

        Returns:
            A ``CometLogger`` instance.
        """
        from nemo_automodel.components.loggers.comet_utils import CometLogger

        tags = list(self.tags)
        experiment_name = self.experiment_name or ""
        if model_name:
            tags.append(f"model:{model_name}")
            if not experiment_name:
                experiment_name = "_".join(model_name.split("/")[-2:])
        return CometLogger(
            project_name=self.project_name,
            workspace=self.workspace,
            api_key=self.api_key,
            experiment_name=experiment_name,
            tags=tags,
            auto_metric_logging=self.auto_metric_logging,
        )


__all__ = ["CometConfig", "MLflowConfig", "SwanLabConfig", "TrackioConfig", "WandbConfig"]
