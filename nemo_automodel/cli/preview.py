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
"""Static launch preview. User targets and environment references stay unresolved."""

import logging
import re
from pathlib import Path
from typing import Any

from nemo_automodel.cli.utils import load_yaml
from nemo_automodel.components.config._arg_parser import apply_config_overrides, parse_cli_argv
from nemo_automodel.components.config.loader import SENSITIVE_KEY_SUBSTRINGS, ConfigNode

logger = logging.getLogger(__name__)


class _PreviewConfig(ConfigNode):
    def _wrap(self, k: str, v: Any) -> Any:
        if isinstance(v, str) and (k == "_target_" or k.endswith("_fn") or "$" in v):
            return v
        return super()._wrap(k, v)


def _display(key: str, value: Any) -> Any:
    # Preserve a plain environment reference, but redact literal credentials
    # (including references with a potentially secret fallback).
    if isinstance(value, str) and re.fullmatch(r"\$[\w.]+|\$\{(?:oc.env:)?[\w.]+\}", value):
        return value
    if any(part in key.lower() for part in (*SENSITIVE_KEY_SUBSTRINGS, "wandb_key")):
        return "******"
    if isinstance(value, ConfigNode):
        value = value.to_dict()
    if isinstance(value, dict):
        return {k: _display(str(k), v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_display(key, item) for item in value]
    return value


def _planned_dp(cfg: ConfigNode, world_size: int | None) -> int | None:
    # Infer the requested FSDP2 DP size from configured mesh dimensions.
    if cfg.get("distributed.strategy") != "fsdp2":
        return None
    dp_size = cfg.get("distributed.dp_size")
    if type(dp_size) is int and dp_size > 0:
        return dp_size
    if dp_size not in (None, -1):
        return None
    degrees = [cfg.get("distributed." + axis, 1) for axis in ("tp_size", "cp_size", "pp_size")]
    if world_size is None or any(type(degree) is not int or degree < 1 for degree in degrees):
        return None
    tp, cp, pp = degrees
    divisor = tp * cp * pp
    if world_size % divisor:
        return None
    return world_size // divisor


def preview_launch(
    config: dict[str, Any],
    config_path: Path,
    recipe_target: str,
    launcher: str,
    launcher_config: dict[str, Any] | None,
    extra: list[str],
) -> int:
    """Report the CLI launch route, override ownership and static scheduler settings.

    Args:
        config: Training YAML after launcher selection.
        config_path: Original YAML path.
        recipe_target: Resolved recipe target from the CLI.
        launcher: Selected launcher name.
        launcher_config: Selected launcher YAML section, if present.
        extra: CLI arguments forwarded to the recipe.

    Returns:
        Zero on successful static preview, one on invalid configuration.
    """
    logger.info("Launcher: %s", launcher)
    logger.info("Recipe entry: %s (target import deferred to runtime)", recipe_target)
    if launcher_config is not None:
        logger.info("Worker module: %s", recipe_target.rsplit(".", 1)[0])
    world_size = None
    if launcher == "skypilot":
        from nemo_automodel.components.launcher.skypilot.launcher import _parse_gpus_per_node

        section = launcher_config or {}
        nodes = section.get("num_nodes", 1)
        accelerators = section.get("accelerators", "T4:1")
        gpus = section.get("gpus_per_node") or (
            _parse_gpus_per_node(accelerators) if isinstance(accelerators, str) and "$" not in accelerators else None
        )
        logger.info("Launcher num_nodes: %s; gpus_per_node: %s", nodes, gpus)
        for key in ("hf_token", "wandb_key"):
            if key in section:
                logger.info("Launcher %s: %s", key, _display(key, section[key]))
        if type(nodes) is int and type(gpus) is int and nodes > 0 and gpus > 0:
            world_size = nodes * gpus

    try:
        if launcher == "nemo_run":
            from nemo_automodel.components.launcher.nemo_run.config import NemoRunConfig

            executor = NemoRunConfig.from_dict(launcher_config or {}).executor
            logger.info("Launcher executor: %s (resources require runtime)", executor)
        worker_path, overrides = parse_cli_argv(str(config_path), extra)
        if worker_path != str(config_path):
            if launcher != "interactive":
                logger.info("Worker config path override: %s (requires runtime)", worker_path)
                return 0
            config = load_yaml(worker_path)
        cfg = _PreviewConfig(config)
        benchmark_deferred = apply_config_overrides(cfg, overrides, defer_env=True)
        for override in overrides:
            key = override.split("=", 1)[0]
            value = cfg.get(key)
            logger.info("Training override %s = %s", key, _display(key, value))
            if launcher_config is not None and key.split(".", 1)[0] == launcher:
                logger.warning("%s is forwarded to training; launcher resources come from YAML.", key)

        if "step_scheduler" in cfg:
            from nemo_automodel.recipes._typed_config import RecipeConfig

            try:
                scheduler = RecipeConfig(cfg).step_scheduler
            except TypeError as exc:
                raise ValueError(f"step_scheduler: {exc}") from exc
            local_batch = cfg.get("step_scheduler.local_batch_size", 1)
            logger.info("global_batch_size: %s; local_batch_size: %s", scheduler.global_batch_size, local_batch)
            if benchmark_deferred:
                logger.info("Schedule limits and cadence: benchmark settings require runtime resolution")
            else:
                logger.info(
                    "num_epochs: %s; max_steps: %s; val_every_steps: %s; ckpt_every_steps: %s",
                    scheduler.num_epochs,
                    scheduler.max_steps,
                    scheduler.val_every_steps,
                    scheduler.ckpt_every_steps,
                )
            for size in (local_batch, scheduler.global_batch_size):
                if type(size) is int and size <= 0:
                    raise ValueError("step_scheduler batch sizes must be positive")
            dp_size = _planned_dp(cfg, world_size)
            if dp_size is None or type(local_batch) is not int or type(scheduler.global_batch_size) is not int:
                logger.info("Gradient accumulation: runtime resolution required (DP size or batch size unknown)")
            else:
                steps, remainder = divmod(scheduler.global_batch_size, local_batch * dp_size)
                if remainder:
                    raise ValueError("step_scheduler.global_batch_size must be divisible by local_batch_size * DP size")
                logger.info("Planned DP size: %s; gradient accumulation steps: %s", dp_size, steps)
    except (ValueError, TypeError, OSError, IndexError) as exc:
        logger.error("Preview failed: %s", exc)
        return 1

    logger.info(
        "Runtime resolution required for model/data targets, actual topology and dataset-dependent step counts."
    )
    return 0
