# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Freeze independent GPT mock documents as Beam pretraining packs."""

import argparse
import random
from pathlib import Path

from datasets import Dataset

from nemo_automodel.components.datasets.llm.megatron.gpt_dataset import GPTDataset
from nemo_automodel.components.datasets.mockable import MockSamples
from nemo_automodel.components.datasets.utils import pack_features_for_thd

# Each length maps to the global batch and document lengths before shuffling.
PACK_LAYOUTS = {
    4096: (64, (2304, 1024, 512, 256)),
    8192: (32, (4608, 2048, 1024, 512)),
    16384: (16, (9216, 4096, 2048, 1024)),
    7168: (128, (4096, 1792, 768, 512)),
    14336: (64, (8192, 3584, 1536, 1024)),
}


def prepare_packs(length: int, output: Path, seed: int = 1234) -> None:
    """Prepare 23 global steps of filled THD packs for the selected schedule.

    Each pack has four independently indexed GPT samples. Lengths are multiples of
    256 so TE's CP1/2/4 partitions preserve the 32-token balanced routing period.
    The collater consumes already shifted labels. Ignore the last target in every
    document and let the native packer restart positions.
    """
    batch_size, lengths = PACK_LAYOUTS[length]
    count = 23 * batch_size
    rng = random.Random(seed)
    documents = [GPTDataset.mocked(MockSamples(151936, size + 1, num_samples=4 * count)) for size in lengths]
    order = list(range(4 * count))
    rng.shuffle(order)
    rows = []
    for index in range(count):
        rng.shuffle(documents)
        samples = []
        for offset, dataset in enumerate(documents):
            document = dataset[order[4 * index + offset]]
            labels = document["labels"].tolist()
            labels[-1] = -100
            samples.append({"input_ids": document["input_ids"].tolist(), "labels": labels})
        rows.append(pack_features_for_thd(samples))
    Dataset.from_list(rows).save_to_disk(str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ga4", action="store_true", help="Prepare 7K and 14K packs for four microbatches per step.")
    args = parser.parse_args()
    sizes = (7168, 14336) if args.ga4 else (8192, 16384, 4096)
    for size in sizes:
        prepare_packs(size, Path(f"data/beam_mock_{size}"))
