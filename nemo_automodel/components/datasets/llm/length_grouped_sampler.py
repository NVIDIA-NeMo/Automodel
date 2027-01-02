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

"""Length-grouped sampler for LLM training.

Groups samples by token count so that batches contain similar-length
sequences, minimizing padding waste.  Adapted from the VLM
``LengthGroupedSampler`` but simplified for text-only datasets.

Usage::

    sampler = LengthGroupedSampler(
        dataset=ds,
        batch_size=4,
        seed=42,
        num_replicas=world_size,
        rank=rank,
    )
    dataloader = DataLoader(dataset, sampler=sampler, batch_size=4)
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Iterator

import torch
import torch.distributed as dist
from torch.utils.data import Dataset, Sampler

logger = logging.getLogger(__name__)


class LengthGroupedSampler(Sampler[int]):
    """Sampler that groups samples by sequence length for balanced batches.

    Sorts samples by length, chunks into groups of ``batch_size``, then
    shuffles at the chunk level each epoch.  This preserves intra-batch
    length similarity (less padding) while adding per-epoch randomness.

    For distributed training, each rank gets an interleaved shard of the
    sorted indices.  All ranks use the same ``seed + epoch`` so chunk *K*
    on every rank corresponds to similar-length samples, keeping
    cross-rank padding minimal.

    Args:
        dataset: The dataset to sample from.  Samples must have an
            ``input_ids`` key (list or tensor) whose length is used
            for sorting.
        batch_size: Local batch size per rank.
        seed: Base random seed (must be the same on all ranks).
        num_replicas: Number of distributed ranks (default: world size).
        rank: This rank's index (default: current rank).
        drop_last: Drop the tail indices that don't fill a full batch
            across all ranks.
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 1,
        seed: int = 42,
        num_replicas: int | None = None,
        rank: int | None = None,
        drop_last: bool = True,
    ) -> None:
        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else 0

        self.dataset = dataset
        self.batch_size = max(1, batch_size)
        self.seed = seed
        self.num_replicas = num_replicas
        self.rank = rank
        self.drop_last = drop_last
        self.epoch = 0
        self.yielded = 0
        self._next_yielded: int | None = None

        # Compute lengths
        self.lengths = self._compute_lengths(dataset)

        # Sort by length (descending) and shard across ranks
        sorted_all = sorted(range(len(dataset)), key=lambda i: self.lengths[i], reverse=True)

        # Interleaved sharding: rank 0 gets [0, N, 2N, ...], rank 1 gets [1, N+1, 2N+1, ...]
        # This ensures each rank gets a balanced mix from the sorted order.
        shard = sorted_all[self.rank :: self.num_replicas]

        # Drop tail so all ranks have the same length
        if self.drop_last:
            total = len(shard)
            usable = (total // self.batch_size) * self.batch_size
            if usable < total:
                shard = shard[:usable]

        # Cross-rank alignment
        if dist.is_initialized() and self.num_replicas > 1:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            count = torch.tensor(len(shard), dtype=torch.long, device=device)
            dist.all_reduce(count, op=dist.ReduceOp.MIN)
            min_count = count.item()
            if min_count < len(shard):
                logger.info(
                    "LengthGroupedSampler: truncating from %d to %d samples to align across ranks.",
                    len(shard),
                    min_count,
                )
                shard = shard[:min_count]

        # Keep one packed copy on the host and gather rows from it each epoch.
        self._sorted_indices = torch.tensor(shard, dtype=torch.long, device="cpu")
        logger.info(
            "LengthGroupedSampler: rank=%d, %d samples, batch_size=%d, %d chunks",
            self.rank,
            len(shard),
            self.batch_size,
            len(shard) // max(self.batch_size, 1),
        )

    @property
    def sorted_indices(self) -> list[int]:
        """Return the rank's sorted sample IDs as a list for inspection."""
        return self._sorted_indices.tolist()

    @staticmethod
    def _compute_lengths(dataset: Dataset) -> list[int]:
        """Compute token lengths for all samples.

        Lengths always come from ``dataset[i]``.  An inner ``dataset`` attribute
        is never indexed in its place: a wrapper may tokenize inside
        ``__getitem__`` (``ChatDataset`` keeps untokenized rows in
        ``self.dataset``), remap or repeat indices
        (``torch.utils.data.Subset``), or rewrite ``input_ids`` altogether, and
        none of that is observable from the inner object.  A matching length
        does not make the two interchangeable.

        Args:
            dataset: The dataset to measure.  Samples are expected to expose an
                ``input_ids`` key.

        Returns:
            The token length of each sample, ``0`` where ``input_ids`` is absent.
        """
        n = len(dataset)
        logger.info("Computing token lengths for %d samples...", n)
        t0 = time.monotonic()
        lengths = [0] * n

        for i in range(n):
            sample = dataset[i]
            ids = sample.get("input_ids")
            if ids is not None:
                lengths[i] = len(ids) if isinstance(ids, list) else ids.numel()
            if (i + 1) % 100_000 == 0 or i == n - 1:
                elapsed = time.monotonic() - t0
                logger.info(
                    "  %d/%d samples (%.1fs, %.0f samples/s)",
                    i + 1,
                    n,
                    elapsed,
                    (i + 1) / max(elapsed, 1e-6),
                )

        if n > 0 and not any(lengths):
            logger.warning(
                "LengthGroupedSampler could not determine a token length for any of the %d samples: "
                "no sample exposes a non-empty `input_ids`. Length grouping will have no effect.",
                n,
            )

        logger.info("Length computation done in %.1fs", time.monotonic() - t0)
        return lengths

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch for deterministic per-epoch shuffling."""
        self.epoch = epoch

    @property
    def yielded(self) -> int:
        """Checkpoint the exact cursor even in the middle of a gathered block."""
        return self._block_end - len(self._pending)

    @yielded.setter
    def yielded(self, value: int) -> None:
        self._block_end = value
        self._pending: list[int] = []

    def state_dict(self) -> Dict[str, Any]:
        return {"yielded": self.yielded, "epoch": self.epoch}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self._next_yielded = state_dict["yielded"]
        self.epoch = state_dict["epoch"]

    def __iter__(self) -> Iterator[int]:
        self.yielded = 0
        if self._next_yielded is not None:
            self.yielded = self._next_yielded
            self._next_yielded = None

        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        # One row per full chunk. A short final chunk can land anywhere in
        # the permutation, so keep its position when skipping resumed samples.
        bs = self.batch_size
        full, tail = divmod(len(self), bs)
        perm = torch.randperm(full + int(tail > 0), generator=g)
        chunks = self._sorted_indices[: full * bs].view(full, bs)
        if tail:
            split = int((perm == full).nonzero().item())
            runs = (perm[:split], perm[split + 1 :])
        else:
            runs = (perm,)

        skip = self.yielded
        if skip < 0:
            raise ValueError(f"yielded must be non-negative, got {skip}")
        first_batch_end = skip + bs
        for i, run in enumerate(runs):
            if i == 1:
                # The partial chunk separates the two runs of full chunks.
                for idx in self._sorted_indices[full * bs + skip :].tolist():
                    self._block_end += 1
                    yield idx
                skip = max(0, skip - tail)

            if skip >= len(run) * bs:
                skip -= len(run) * bs
                continue
            start, offset = divmod(skip, bs)
            skip = 0
            # Gather just the first chunk, then amortize the tensor and
            # Python conversions over bounded blocks of sample indices.
            block = max(1, 4096 // bs)
            while start < len(run):
                end = start + (1 if self.yielded < first_batch_end else block)
                indices = torch.index_select(chunks, 0, run[start:end]).flatten()
                # Pop in sample order without updating a Python counter for each ID.
                pending = indices[offset:].tolist()
                pending.reverse()
                self._pending = pending
                self._block_end += len(pending)
                while pending:
                    yield pending.pop()
                start = end
                offset = 0

    def __len__(self) -> int:
        return self._sorted_indices.numel()
