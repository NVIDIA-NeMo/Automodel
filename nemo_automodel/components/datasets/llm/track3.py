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

# Track 3 protocol, MIT, Copyright (c) 2024 Keller Jordan.
# https://github.com/KellerJordan/modded-nanogpt/tree/5b957bb4bc594be249c50a70e350e659b32075fb
# records/track_3_optimization/results/{20260430_adamh,20260430_muonh}/*.txt and
# {a63a68d1-24aa-4a22-af9a-224e43209ea4,1bd8db7a-f3a3-4195-856d-cab7e0816443}.txt.
# See examples/llm_pretrain/track3 for the source manifest and MIT notice.

"""Contiguous, unshuffled FineWeb batches for Track 3."""

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import torch

from nemo_automodel.components.datasets.llm.nanogpt_dataset import load_bin_shard


class Track3Loader:
    """Iterate the exact shifted token windows used by the Track 3 benchmark.

    Training partitions one global batch at a time. Validation partitions the
    entire validation window across ranks first, then takes local microbatches.
    Both drop the unused shard tail instead of joining two files in one batch.

    Args:
        data_dir: Directory containing the numbered fineweb_train/val binary shards.
        split: Select the training stream or the fixed validation window.
        rank: Zero-based data-parallel rank.
        world_size: Number of data-parallel replicas, a divisor of eight.
        steps: Global training updates. Validation always reads 20 global batches.
    """

    batch_size = 64
    sequence_length = 1024
    _replicas = 8
    _validation_batches = 20

    def __init__(
        self, *, data_dir: str, split: Literal["train", "val"], rank: int, world_size: int, steps: int
    ) -> None:
        if world_size <= 0 or self._replicas % world_size or not 0 <= rank < world_size:
            raise ValueError("Track 3 needs a valid rank and a world size of 1, 2, 4 or 8")
        if split not in ("train", "val") or (split == "train" and steps <= 0):
            raise ValueError("Track 3 needs split='train' with positive steps or split='val'")
        self._files = sorted(Path(data_dir).glob(f"fineweb_{split}_*.bin"))
        if not self._files:
            raise FileNotFoundError(f"No fineweb_{split}_*.bin shards in {data_dir}")
        self._rank = rank
        self._windows = steps if split == "train" else 1
        self._chunks = (self._replicas // world_size) * (1 if split == "train" else self._validation_batches)
        self._chunk_size = self.batch_size * self.sequence_length
        self._local_tokens = self._chunks * self._chunk_size
        self._global_tokens = world_size * self._local_tokens

    def __len__(self) -> int:
        return self._windows * self._chunks

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        """Yield local input/label pairs without crossing a shard boundary.

        Yields:
            ``input_ids``: int32 ``[64, 1024]`` (``batch_size`` rows of ``sequence_length`` tokens) and ``labels``:
            int64 ``[64, 1024]``, the same window shifted by one token. Both are CPU tensors, pinned when CUDA is
            available, and hold this rank's slice of the global batch.

        Raises:
            ValueError: If a shard is not uint16 or holds no complete window.
            RuntimeError: If the shards end before the requested number of windows.
        """
        remaining = self._windows
        pinned = torch.cuda.is_available()
        for path in self._files:
            tokens = load_bin_shard(path)
            # The benchmark advances to the next shard when start + size + 1 >= N.
            windows = (len(tokens) - 2) // self._global_tokens
            if tokens.dtype != torch.uint16 or windows < 1:
                raise ValueError(f"{path} must contain at least one complete Track 3 uint16 window")
            for window in range(min(remaining, windows)):
                start = window * self._global_tokens + self._rank * self._local_tokens
                for offset in range(start, start + self._local_tokens, self._chunk_size):
                    span = tokens.narrow(0, offset, self._chunk_size + 1)
                    ids = torch.empty(self._chunk_size, dtype=torch.int32, pin_memory=pinned)
                    labels = torch.empty(self._chunk_size, dtype=torch.int64, pin_memory=pinned)
                    yield {
                        "input_ids": ids.copy_(span[:-1]).view(self.batch_size, self.sequence_length),
                        "labels": labels.copy_(span[1:]).view(self.batch_size, self.sequence_length),
                    }
                remaining -= 1
            if remaining == 0:
                return
        raise RuntimeError(f"Missing FineWeb shards for {remaining} more Track 3 windows")
