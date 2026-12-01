# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Freeze Ergo-tokenized Tulu3 THD packs once, on node-local storage.

Reuse ChatDatasetConfig and pack_dataset; no model weights or CUDA are needed.
Shuffle document indices before packing and packed rows afterward with seed 1234.
Conversations longer than a pack are dropped whole instead of truncated.
"""

import argparse
import json
import logging
import random
from pathlib import Path

from torch.utils.data import Subset

from nemo_automodel import NeMoAutoTokenizer
from nemo_automodel.components.datasets.llm.chat_dataset import ChatDatasetConfig
from nemo_automodel.components.datasets.llm.packed_sequence import pack_dataset


def main() -> None:
    """Prepare a bounded number of assistant-supervised packs for the Tulu recipe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="Ergo checkpoint directory containing tokenizer assets")
    parser.add_argument(
        "--dataset", default="allenai/tulu-3-sft-mixture", help="Hub ID or local messages JSONL/Parquet"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/ergo_tulu3_packed128k/train"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--pack-length", type=int, default=131072)
    parser.add_argument("--max-packs", type=int, default=416, help="50 updates x 8 packs, plus 16 spare packs")
    args = parser.parse_args()
    if args.max_packs < 1 or args.pack_length < 64 or args.pack_length % 64:
        parser.error("max-packs must be positive and pack-length must be a positive multiple of 64")
    if args.output_dir.exists():
        parser.error(f"Output already exists: {args.output_dir}; reuse it or choose a new directory")

    tokenizer = NeMoAutoTokenizer.from_pretrained(args.model_path)
    dataset = ChatDatasetConfig(
        path_or_dataset_id=args.dataset,
        split=args.split,
        padding=False,
        truncation=False,
        unshifted=False,
    ).build(tokenizer=tokenizer)
    indices = list(range(len(dataset)))
    random.Random(args.seed).shuffle(indices)
    packs = pack_dataset(
        Subset(dataset, indices),
        split=None,
        packed_sequence_size=args.pack_length,
        max_packs=args.max_packs,
        padding_idx=tokenizer.pad_token_id,
        drop_long_samples=True,
        cp_size=1,
        pad_to_multiple_of=64,
    ).shuffle(seed=args.seed)
    if len(packs) < args.max_packs:
        raise ValueError(
            f"Only {len(packs)} packs produced; need {args.max_packs}. Supply more eligible conversations."
        )
    packs.save_to_disk(str(args.output_dir))
    manifest = {
        "dataset": args.dataset,
        "split": args.split,
        "tokenizer": args.model_path,
        "seed": args.seed,
        "source_rows": len(dataset),
        "pack_length": args.pack_length,
        "pack_count": len(packs),
        "pad_to_multiple_of": 64,
        "labels": "shifted once; assistant turns only; document and pack padding masked",
        "ordering": "seeded document permutation, then seeded packed-row shuffle",
    }
    (args.output_dir / "ergo_preparation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logging.getLogger(__name__).info("Prepared Tulu packs: %s", json.dumps(manifest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
