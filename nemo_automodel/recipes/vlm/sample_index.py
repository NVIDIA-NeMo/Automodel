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

"""Build the sample index that a VLM recipe names in ``dataset.index_dir``.

    python -m nemo_automodel.recipes.vlm.sample_index recipe.yaml

See ``nemo_automodel.components.datasets.vlm.sample_index`` for what an index is, and how to build one
on several nodes.
"""

import argparse
import logging
import os
from collections.abc import Sequence

from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.datasets.vlm.datasets import MetaDatasetConfig, read_meta_sources
from nemo_automodel.components.datasets.vlm.neat_packing_vlm import LengthEstimator
from nemo_automodel.components.datasets.vlm.sample_index import SampleIndexBuilder, check_replaceable
from nemo_automodel.recipes._typed_config import RecipeConfig
from nemo_automodel.recipes.vlm.finetune import _get_model_name


def load_recipe(recipe: str, overrides: Sequence[str] = ()) -> ConfigNode:
    """Load a recipe YAML with command-line overrides, as the training command does."""
    return parse_args_and_load_config(argv=["--config", recipe, *overrides])


def builder_from_recipe(recipe: str, overrides: Sequence[str] = ()) -> SampleIndexBuilder:
    """Plan the index that a VLM recipe's ``dataset.index_dir`` names.

    Args:
        recipe: Path to the recipe YAML.
        overrides: Command-line overrides, as the training command takes them.
    """
    cfg = RecipeConfig(load_recipe(recipe, overrides))
    loader = cfg.vlm_dataloader
    dataset = loader.dataset_config if loader is not None else None
    if not isinstance(dataset, MetaDatasetConfig) or dataset.index_dir is None:
        raise ValueError(f"'{recipe}' needs a make_meta_dataset dataset section with index_dir")
    if loader.packing is None or loader.pretokenization is None:
        raise ValueError(f"'{recipe}' does not pack its samples, so it has no use for a sample index")
    processor = loader.build_processor(pretrained_model_name_or_path=_get_model_name(cfg.model))
    estimator = LengthEstimator.for_processor(
        processor,
        inject_fake_images=loader.pretokenization.inject_fake_images,
        raw_image_token_budget=loader.packing.raw_image_token_budget,
    )
    return SampleIndexBuilder(
        dataset.index_dir, read_meta_sources(dataset.path_or_dataset, dataset.dataset_names), estimator
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Build a sample index from the command line."""
    parser = argparse.ArgumentParser(
        prog="python -m nemo_automodel.recipes.vlm.sample_index",
        description="Index a VLM recipe's meta dataset, so that training starts without counting tokens.",
        allow_abbrev=False,
        epilog="Other arguments override recipe settings, as in the training command.",
    )
    parser.add_argument("recipe", help="the training recipe; its dataset section names the index_dir")
    parser.add_argument("--part", type=int, help="build only this part, from 0, and do not merge")
    parser.add_argument("--parts", type=int, default=1, help="number of parts (default 1)")
    parser.add_argument("--merge", action="store_true", help="join parts built before")
    parser.add_argument("--workers", type=int, default=0, help="processes; 0 uses every available CPU")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing index; a directory with other files is refused"
    )
    args, overrides = parser.parse_known_args(argv)
    if args.merge and args.part is not None:
        parser.error("--part and --merge are separate steps")
    if args.parts < 1:
        parser.error(f"--parts must be at least 1, got {args.parts}")
    if args.part is not None and not 0 <= args.part < args.parts:
        parser.error(f"--part must be from 0 to {args.parts - 1}, got {args.part}")
    if args.workers < 0:
        parser.error(f"--workers must not be negative, got {args.workers}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    builder = builder_from_recipe(args.recipe, overrides)
    if builder.index_dir.exists() and not args.overwrite:
        parser.error(f"'{builder.index_dir}' already exists; pass --overwrite to replace it")
    check_replaceable(builder.index_dir)  # Before counting, which can take hours.
    if not args.merge:
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        workers = args.workers or available
        for part in range(args.parts) if args.part is None else [args.part]:
            builder.build_part(part, args.parts, workers)
    if args.part is None:
        builder.merge(args.parts, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
