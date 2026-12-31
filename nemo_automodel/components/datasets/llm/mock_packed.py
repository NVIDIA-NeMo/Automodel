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

import random
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

from datasets import Dataset, Features, Sequence, Value

from nemo_automodel.components.datasets.utils import pack_features_for_thd, packed_sequence_thd_collater

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedTokenizerBase


def mock_packed_thd_collater(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor | str]:
    """Split each synthetic GPT mock row into two to eight unpadded THD documents.

    Args:
        batch: CPU rows of equal length with input_ids and shifted labels. The
            first token of each indexed mock row seeds its document boundaries,
            independent of rank, batch size and iteration order.

    Returns:
        THD batch with document-relative positions and masked final targets.
    """
    packs = []
    for row in batch:
        tokens = row["input_ids"].tolist()
        labels = row["labels"].tolist()
        size = len(tokens)
        if size < 3:
            raise ValueError("Packed GPT mock rows need at least three tokens")
        rng = random.Random(tokens[0])
        # Leave at least one supervised target in each row, even with one-token documents.
        count = rng.randint(2, min(8, size - 1))
        boundaries = [0, *sorted(rng.sample(range(1, size), count - 1)), size]
        docs = [{"input_ids": tokens[a:b], "labels": labels[a : b - 1] + [-100]} for a, b in pairwise(boundaries)]
        packs.append(pack_features_for_thd(docs))
    return packed_sequence_thd_collater(packs)


def make_vocab(vocab_size: int = 100):
    """
    Build a trivial vocab; index 0=<pad>, 1=<eos>, rest = word_i.
    """
    vocab = {"<pad>": 0, "<eos>": 1}
    for i in range(2, vocab_size):
        vocab[f"tok_{i}"] = i
    return vocab


def gen_sentence_ids(
    vocab: dict[str, int], mean_len: float, std_len: float, max_len: int, rng: random.Random | None = None
) -> list[int]:
    """
    Sentence generator with Gaussian length control. Draws from the global RNG if ``rng`` is None.
    """
    source = random if rng is None else rng
    words = list(vocab.values())[2:]  # exclude <pad>, <eos>
    # truncated Gaussian
    L = max(1, min(max_len, int(source.gauss(mean_len, std_len))))
    return source.choices(words, k=L) + [vocab["<eos>"]]


def flush_block(block, block_size):
    """
    Flush helper (build position_ids that reset after <eos>).
    """
    pos, pos_ids = 0, []
    for tid in block:
        pos_ids.append(pos)
        pos = 0 if tid == 1 else pos + 1  # 1 == <eos>
    return {
        "input_ids": block,
        "attention_mask": [1] * block_size,
        "labels": block.copy(),
        "position_ids": pos_ids,
    }


def build_packed_dataset(
    *,
    num_blocks: int = 10,
    block_size: int = 128,
    mean_len: float = 20.0,
    std_len: float = 6.0,
    vocab_size: int = 100,
    max_sentence_len: int = 64,
    seed: int = 0,
    tokenizer=None,
):
    """
    Dataset builder.
    """
    rng = random.Random(seed)
    vocab = make_vocab(vocab_size)
    current, examples = [], []

    while len(examples) < num_blocks:
        sent = gen_sentence_ids(vocab, mean_len, std_len, max_sentence_len, rng)

        # overflow? -> save current block if full
        if len(current) + len(sent) > block_size:
            if len(current) == block_size:
                examples.append(flush_block(current, block_size))
            current = []

        current.extend(sent)

    # Optional: emit last block if exactly full
    if len(current) == block_size and len(examples) < num_blocks:
        examples.append(flush_block(current, block_size))

    features = Features(
        {
            "input_ids": Sequence(Value("int64")),
            "attention_mask": Sequence(Value("int8")),
            "labels": Sequence(Value("int64")),
            "position_ids": Sequence(Value("int64")),
        }
    )
    return Dataset.from_list(examples[:num_blocks], features=features)


@dataclass
class MockPackedDatasetConfig:
    """Construction-time configuration for the mock packed dataset (tokenizer is a build arg)."""

    num_blocks: int = 10
    """Number of packed blocks to generate."""
    block_size: int = 128
    """Token length of each packed block."""
    mean_len: float = 20.0
    """Mean sentence length (Gaussian)."""
    std_len: float = 6.0
    """Standard deviation of sentence length (Gaussian)."""
    vocab_size: int = 100
    """Vocabulary size for the synthetic tokens."""
    max_sentence_len: int = 64
    """Maximum sentence length."""
    seed: int = 0
    """Seed for the random generator."""

    def build(self, *, tokenizer: "PreTrainedTokenizerBase | None" = None) -> Dataset:
        """Build the mock packed :class:`~datasets.Dataset` from this :class:`MockPackedDatasetConfig`."""
        return build_packed_dataset(
            num_blocks=self.num_blocks,
            block_size=self.block_size,
            mean_len=self.mean_len,
            std_len=self.std_len,
            vocab_size=self.vocab_size,
            max_sentence_len=self.max_sentence_len,
            seed=self.seed,
            tokenizer=tokenizer,
        )


if __name__ == "__main__":
    ds = build_packed_dataset(
        num_blocks=3,
        block_size=32,
        mean_len=10,
        std_len=3,
        vocab_size=50,
    )
    print(ds)
    print("Row-0 lengths:", {k: len(v) for k, v in ds[0].items()})
    print("Row-0 position_ids:", ds[0]["position_ids"])
