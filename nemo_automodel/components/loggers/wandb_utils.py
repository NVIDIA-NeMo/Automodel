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
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from wandb.sdk.wandb_run import Run

logger = logging.getLogger(__name__)


def init_wandb_run(wandb_cfg: dict[str, Any], full_config: dict[str, Any], default_name: str = "") -> Run | None:
    """Initialize a W&B run from a config dict.

    A recipe-agnostic counterpart to recipe-local ``build_wandb`` helpers: it
    takes the already-resolved ``wandb`` kwargs (project, entity, name, ...) and
    the full run config to record, and falls back to ``default_name`` when no
    run name is given.

    Args:
        wandb_cfg: Keyword args forwarded to ``wandb.init`` (e.g. project, entity, name).
        full_config: The full resolved config to store as the run's ``config``.
        default_name: Run name to use when ``wandb_cfg`` does not set one.

    Returns:
        The initialized ``wandb.Run``.
    """
    try:
        import wandb
        from wandb import Settings
    except ImportError as e:
        raise ImportError(
            "wandb is not installed. To enable W&B experiment tracking, run:\n"
            "  uv add nemo-automodel[wandb]\n"
            "or to install all tracking backends:\n"
            "  uv add nemo-automodel[tracking]"
        ) from e

    from nemo_automodel.components.loggers.loggers import WandbConfig

    kwargs = dict(wandb_cfg)
    swanlab = WandbConfig.from_kwargs(swanlab=kwargs.pop("swanlab", None)).swanlab
    if swanlab is not None:
        swanlab.mirror_wandb()
    if not kwargs.get("name"):
        kwargs["name"] = default_name
    return wandb.init(**kwargs, config=full_config, settings=Settings(silent=True))


class WandbLogger:
    """Log to a W&B run; losing the W&B service process does not stop training.

    ``Run.log`` hands the data to the local W&B service, which retries network errors itself. When that process is
    gone, ``Run.log`` raises ``ConnectionError``; the write is then reported and dropped so the recipe's other loggers
    still run. Built by :meth:`nemo_automodel.components.loggers.loggers.WandbConfig.build`.

    Args:
        run: The ``wandb.Run`` to log to.
    """

    def __init__(self, run: Run) -> None:
        self.run = run

    def log(self, data: dict[str, Any], step: int | None) -> None:
        """Log at the supplied step, or at the current W&B history step when it is None."""
        try:
            self.run.log(data, step=step)
        except ConnectionError as exc:
            logger.warning("W&B could not log metrics for step %s. %s", step, exc)

    def finish(self) -> None:
        """Finish the run and flush pending data."""
        try:
            self.run.finish()
        except ConnectionError as exc:
            logger.warning("W&B could not finish the run. %s", exc)


def suppress_wandb_log_messages() -> None:
    """
    Patches wandb logger to suppress upload messages.

    These occur usually on KeyboardInterrupt or program crash.

    To print the log url:
    run = wandb.init(...)
    print(run.url)
    """
    # (1) kill off all wandb logger output below CRITICAL
    logging.getLogger("wandb").setLevel(logging.CRITICAL)

    # (2) monkey‐patch any of the internal "_footer…" functions to no‐ops
    def _suppress_footer(*_args: Any, **_kwargs: Any) -> None:
        return None

    # Depending on your wandb version these lives under sdk.internal.file_pusher
    try:
        import wandb.sdk.internal.file_pusher as _fp

        for name in dir(_fp):
            if name.startswith("_footer"):
                setattr(_fp, name, _suppress_footer)
    except ImportError:
        pass

    # There is also a per‐run footer in
    # wandb.sdk.internal.run._footer_single_run_status_info
    try:
        import wandb.sdk.internal.run as _run

        if hasattr(_run, "_footer_single_run_status_info"):
            _run._footer_single_run_status_info = _suppress_footer
    except ImportError:
        pass
