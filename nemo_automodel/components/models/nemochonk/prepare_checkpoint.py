# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Make a released NemoChonk checkpoint loadable: write ``config.json`` next to links to its files.

    python -m nemo_automodel.components.models.nemochonk.prepare_checkpoint <released_dir> <output_dir>

The released directory holds ``params.json`` and the weights and no ``config.json``. The output directory
gets the translated ``config.json`` and one symbolic link per released file; no weight is copied or changed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nemo_automodel.components.models.nemochonk.config import config_dict_from_params


def prepare_checkpoint(released_dir: Path, output_dir: Path) -> None:
    """Write the translated ``config.json`` and links to the released files into ``output_dir``.

    Args:
        released_dir: Directory with the released ``params.json`` and ``*.safetensors`` files.
        output_dir: Directory to create; an existing ``config.json`` or link in it is an error.

    Raises:
        FileNotFoundError: If ``released_dir`` has no ``params.json`` or no weights.
    """
    released_dir = released_dir.resolve()
    config = config_dict_from_params(json.loads((released_dir / "params.json").read_text()))
    if not any(released_dir.glob("*.safetensors")):
        raise FileNotFoundError(f"No *.safetensors files in {released_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(released_dir.iterdir()):
        (output_dir / path.name).symlink_to(path)
    with (output_dir / "config.json").open("x") as file:
        json.dump(config, file, indent=2)
        file.write("\n")


def main() -> None:
    """Parse the two directories from the command line and prepare the checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("released_dir", type=Path, help="Directory with params.json and the weights")
    parser.add_argument("output_dir", type=Path, help="Directory to write config.json and the links to")
    arguments = parser.parse_args()
    prepare_checkpoint(arguments.released_dir, arguments.output_dir)


if __name__ == "__main__":
    main()
