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

"""Export a checkpoint of ``LafaSFTRecipe`` in the layout of the released models.

It reads the run's settings from the checkpoint's ``config.yaml``;
:func:`~nemo_automodel.components.models.lafa.export.export_lafa` writes the package and describes its contents.

Usage::

    python -m nemo_automodel.recipes.dllm.export_lafa --checkpoint <ckpt_dir> --output <export_dir>
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import torch
import yaml

from nemo_automodel.components.models.lafa.config import LafaConfig
from nemo_automodel.components.models.lafa.export import consolidated_weights_dir, export_lafa
from nemo_automodel.components.utils.model_utils import parse_freeze_config
from nemo_automodel.recipes.dllm.lafa_settings import read_step_settings, read_training_settings

logger = logging.getLogger(__name__)

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def export_lafa_checkpoint(
    checkpoint_dir: str | Path, output_dir: str | Path, *, dtype: torch.dtype = torch.bfloat16
) -> Path:
    """Export a recipe checkpoint with the settings its run used.

    Args:
        checkpoint_dir: A recipe checkpoint holding ``config.yaml`` and what :func:`export_lafa` reads.
        output_dir: The directory to write, which must be empty or not exist.
        dtype: Dtype of the written floating-point tensors.

    Returns:
        ``output_dir``.

    Raises:
        FileNotFoundError: If the checkpoint has no ``config.yaml`` or lacks a file :func:`export_lafa` needs.
        FileExistsError: If ``output_dir`` already holds files.
        ValueError: If the checkpoint's contents are not valid; see :func:`export_lafa`.
    """
    checkpoint_dir, output_dir = Path(checkpoint_dir), Path(output_dir)
    flow = LafaConfig.from_pretrained(consolidated_weights_dir(checkpoint_dir)).flow_settings
    run_config_file = checkpoint_dir / "config.yaml"
    if not run_config_file.is_file():
        raise FileNotFoundError(f"{run_config_file} not found.")
    run_config = yaml.safe_load(run_config_file.read_text()) or {}
    dllm_cfg = run_config.get("dllm") or {}
    return export_lafa(
        checkpoint_dir,
        output_dir,
        training=read_training_settings(dllm_cfg, flow),
        step=read_step_settings(dllm_cfg, flow),
        freeze_config=parse_freeze_config(run_config.get("freeze_config")),
        dtype=dtype,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Run the export from the command line.

    Args:
        argv: The arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, type=Path, help="Recipe checkpoint directory to export.")
    parser.add_argument("--output", required=True, type=Path, help="Empty or new directory to write.")
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="bfloat16", help="Dtype of the written weights.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    export_lafa_checkpoint(args.checkpoint, args.output, dtype=_DTYPES[args.dtype])
    logger.info("Exported %s to %s.", args.checkpoint, args.output)


if __name__ == "__main__":
    main()
