# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

# Single-node usage:
# uv run torchrun --standalone --nproc_per_node=8 ./examples/retrieval/data_utils/mine_hard_negatives.py \
#     --config examples/retrieval/data_utils/mining_config.yaml \
#     --mining.model_name_or_path ./output/llama3_2_1b_encoder/checkpoints/epoch_0_step_499/model/consolidated \
#     --mining.train_qa_file_path /path/to/input.json \
#     --mining.train_file_output_path /path/to/output.json \
#     --mining.cache_embeddings_dir /shared/path/to/cache/RUN_ID \
#     --mining.query_prefix "query: " \
#     --mining.passage_prefix "passage: " \
#     --mining.query_max_length 512 \
#     --mining.passage_max_length 512 \
#     --mining.add_eos_token false
#
# For multi-node torchrun, use explicit rendezvous flags as shown in the
# retrieval fine-tuning guide.
#
# The model is loaded directly from --mining.model_name_or_path. Use a HF-loadable
# encoder export such as checkpoints/epoch_0_step_499/model/consolidated from a
# full fine-tuning run.
# Match tokenizer, prefix, and max-length settings to the training config.
#
# The mining_config.yaml contains only mining parameters and dist_env settings,
# not the model architecture. All mining parameters can also be overridden via
# command line arguments.

from __future__ import annotations

import sys

from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
from nemo_automodel.recipes.retrieval import MineHardNegativesRecipe


def main(default_config_path: str = "examples/retrieval/data_utils/mining_config.yaml") -> None:
    """Main entry point for hard negative mining.

    Loads the configuration, sets up the recipe, and runs the mining pipeline.

    The model is loaded directly from --mining.model_name_or_path, so a full
    model architecture config is not required. The default config file only
    contains mining parameters and dist_env settings.

    Args:
        default_config_path: Path to config file with mining parameters.
                            The model architecture is not specified here -
                            it's loaded directly from model_name_or_path.
    """
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        print(
            "Usage: mine_hard_negatives.py [--config FILE] --mining.model_name_or_path MODEL "
            "--mining.train_qa_file_path INPUT --mining.train_file_output_path OUTPUT "
            "[--mining.cache_embeddings_dir DIR]\n"
            f"See {default_config_path} for mining options. Distributed runs require a shared cache directory."
        )
        return
    cfg = parse_args_and_load_config(default_config_path)
    recipe = MineHardNegativesRecipe(cfg)
    recipe.setup()
    recipe.run()


if __name__ == "__main__":
    main()
