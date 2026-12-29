#!/usr/bin/env python3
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

"""Unified CLI entry-point for NeMo AutoModel.

Usage
-----
::

    # Recommended — the CLI handles torchrun internally:
    automodel <config.yaml> [--nproc-per-node N] [--key.subkey=override ...]

    # Preview routing, overrides and schedule before submitting:
    automodel <config.yaml> --preview [--key.subkey=override ...]

    # Also supported — external torchrun launch:
    torchrun --nproc-per-node N -m nemo_automodel.cli.app <config.yaml> [--key.subkey=override ...]

    # Convenience wrapper for development (not installed):
    python app.py <config.yaml> [--nproc-per-node N] [--key.subkey=override ...]

The YAML config must specify which recipe class to instantiate.  All three
forms are accepted::

    recipe: TrainFinetuneRecipeForNextTokenPrediction        # bare class name
    recipe: nemo_automodel.recipes.llm.train_ft.TrainFin...  # fully-qualified
    recipe:
      _target_: nemo_automodel.recipes.llm.train_ft.Trai...  # Hydra-style

For SLURM clusters, use ``sbatch slurm.sub`` directly (see the reference
script at the repo root).  Add a ``skypilot:`` or ``nemo_run:`` section
in the YAML for those launchers.

When launched via ``torchrun``, the CLI detects the existing distributed
environment and runs the recipe in-process on each worker instead of
re-spawning torchrun.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from nemo_automodel.cli.utils import load_yaml, resolve_recipe_name
from nemo_automodel.components.config.loader import resolve_yaml_env_vars

# When launched via external torchrun each worker imports this module.
# Suppress non-rank-0 CLI output before setup_logging installs RankFilter.
if int(os.environ.get("RANK", "0")) > 0:
    logging.disable(logging.CRITICAL)
else:
    logging.getLogger().setLevel(logging.INFO)
logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser.

    Returns:
        argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(
        prog="automodel",
        description=("CLI for NeMo AutoModel recipes. The YAML config specifies both the recipe and the launcher."),
        # --benchmark is not an option of this parser: like any other --dotted.key it reaches the workers unchanged,
        # where it overrides the YAML's `benchmark` switch, so `--benchmark false` and `--benchmark=true` work too.
        epilog=(
            "Other --dotted.key value arguments override the YAML. --benchmark (or `benchmark: true` in the YAML) "
            "applies ci.perf_testing runtime controls to the canonical training recipe (50 steps by default); "
            "--benchmark false turns it off. Use --preview to show launch routing, recipe overrides "
            "and the static schedule without starting a job."
        ),
    )
    parser.add_argument(
        "config",
        metavar="<config.yaml>",
        type=Path,
        help="Path to YAML configuration file (must specify a recipe target)",
    )
    parser.add_argument(
        "--nproc-per-node",
        "--nproc_per_node",
        type=int,
        default=None,
        help=(
            "Number of workers per node for local/interactive jobs. "
            "Ignored when a skypilot/nemo_run section is present."
        ),
    )
    return parser


def main():
    """CLI for running recipes with NeMo-AutoModel.

    Supports interactive (local), SkyPilot, and NeMo-Run launchers.
    For SLURM, use ``sbatch slurm.sub`` directly.

    Returns:
        int: Job's exit code.
    """
    args, extra = build_parser().parse_known_args()
    # Match the option exactly: argparse abbreviations must not consume
    # existing arbitrary recipe overrides such as --prev.
    preview = "--preview" in extra
    if preview:
        extra = [arg for arg in extra if arg != "--preview"]
        logging.basicConfig(level=logging.INFO, format="%(message)s")
    config_path = args.config.resolve()
    logger.info("Config: %s", config_path)
    try:
        config = load_yaml(config_path)
    except OSError:
        if preview:
            return 1
        raise

    recipe_section = config.get("recipe")
    if isinstance(recipe_section, str) and recipe_section.strip():
        raw_target = recipe_section.strip()
    elif isinstance(recipe_section, dict) and "_target_" in recipe_section:
        raw_target = recipe_section["_target_"]
    else:
        logger.error(
            "YAML config must specify a recipe target.\n"
            "Examples:\n"
            "  recipe: TrainFinetuneRecipeForNextTokenPrediction\n"
            "  recipe: nemo_automodel.recipes.llm.train_ft."
            "TrainFinetuneRecipeForNextTokenPrediction\n"
            "  recipe:\n"
            "    _target_: nemo_automodel.recipes.llm.train_ft."
            "TrainFinetuneRecipeForNextTokenPrediction\n\n"
            "See docs/BREAKING_CHANGES.md for the full list of available recipe targets."
        )
        sys.exit(1)

    try:
        recipe_target = resolve_recipe_name(raw_target)
    except ValueError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    logger.info("Recipe: %s", recipe_target)

    # Use the same launcher selection for preview and actual execution.
    skypilot_config = config.pop("skypilot", None)
    nemo_run_config = None if skypilot_config else config.pop("nemo_run", None)
    if preview:
        from nemo_automodel.cli.preview import preview_launch

        if skypilot_config:
            launcher, launcher_config = "skypilot", skypilot_config
        elif nemo_run_config:
            launcher, launcher_config = "nemo_run", nemo_run_config
        else:
            launcher, launcher_config = "interactive", None
            # The interactive launcher reloads the original YAML.
            config = load_yaml(config_path)
        if args.nproc_per_node is not None:
            logger.info(
                "CLI nproc_per_node: %s (%s)",
                args.nproc_per_node,
                "effective device count requires runtime" if launcher_config is None else "ignored by launcher",
            )
        return preview_launch(config, config_path, recipe_target, launcher, launcher_config, extra)

    if skypilot_config:
        logger.info("Launching job via SkyPilot")
        from nemo_automodel.components.launcher.skypilot.launcher import SkyPilotLauncher

        return SkyPilotLauncher().launch(
            config,
            config_path,
            recipe_target,
            resolve_yaml_env_vars(skypilot_config),
            extra,
        )

    elif nemo_run_config:
        logger.info("Launching job via NeMo-Run")
        from nemo_automodel.components.launcher.nemo_run.launcher import NemoRunLauncher

        return NemoRunLauncher().launch(config, config_path, recipe_target, nemo_run_config, extra)

    else:
        logger.info("Launching job interactively (local)")
        from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
        from nemo_automodel.components.launcher.interactive import InteractiveLauncher

        cfg = parse_args_and_load_config(str(config_path), argv=extra)
        return InteractiveLauncher().launch(cfg, config_path, recipe_target, args.nproc_per_node, extra)


if __name__ == "__main__":
    sys.exit(main())
