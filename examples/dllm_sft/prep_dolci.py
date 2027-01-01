# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Prepare Dolci-Instruct-SFT for ``ChatDataset``.

Some tool results in the raw ``allenai/Dolci-Instruct-SFT`` have the role ``environment``, which ``ChatDataset``
refuses. This script leaves out every conversation with such a message, and every conversation with a message that has
no content (mostly function calls without text), and writes the rest once, as Parquet.

Usage (from the repo root):

    python examples/dllm_sft/prep_dolci.py            # writes ./dolci_sft/train.parquet

Then run the recipe (the YAML's ``path_or_dataset_id`` points at the output folder):

    torchrun --standalone --nproc-per-node=8 \
        examples/dllm_sft/finetune.py -c examples/dllm_sft/lafa_0.5b_finetune.yaml
"""

import argparse
import os

from datasets import load_dataset


def _is_loadable(messages: list[dict]) -> bool:
    """Whether no message has the role ``environment`` or lacks content."""
    return all(message["role"] != "environment" and message.get("content") is not None for message in messages)


def main() -> None:
    """Filter the train split and write it as Parquet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="allenai/Dolci-Instruct-SFT", help="Hub ID or local folder to read")
    parser.add_argument("--output", default="dolci_sft", help="output folder")
    parser.add_argument("--num-proc", type=int, default=min(os.cpu_count() or 1, 8), help="filtering processes")
    args = parser.parse_args()

    dataset = load_dataset(args.dataset, split="train")
    kept = dataset.filter(_is_loadable, input_columns="messages", num_proc=args.num_proc)
    os.makedirs(args.output, exist_ok=True)
    path = os.path.join(args.output, "train.parquet")
    kept.to_parquet(path)
    print(f"Wrote {len(kept)} of {len(dataset)} conversations -> {path}")


if __name__ == "__main__":
    main()
