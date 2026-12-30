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

"""Compute-balanced distributed sampler for packed sequence datasets.

Packed sequences with identical total token budgets can still differ by an order
of magnitude in quadratic attention work (e.g. one 16K document vs. thirty-two
512-token documents). Sharding packs randomly across data-parallel ranks leaves
faster ranks waiting at FSDP2/DDP synchronization barriers.

:class:`PackedBalancedSampler` estimates each pack's quadratic attention cost
``sum(L_i^2)`` from ``seq_lens`` (THD packs) or 1-based document IDs in
``attention_mask`` (NEAT packs), then assigns packs within each epoch window to
data-parallel ranks using wave-aligned load balancing:

- Every rank computes the same deterministic schedule from ``(seed, epoch)``
  with no extra collective communication.
- Every rank receives the exact same number of packs, and packs across ranks
  are strictly disjoint when ``drop_last=True``.
- Within each window of ``num_replicas * window_steps`` packs, each wave of
  ``num_replicas`` similar-cost packs is paired across ranks in ascending order
  of cumulative rank cost, reducing both per-microstep straggler skew and
  cumulative rank imbalance.
"""

from __future__ import annotations

import itertools
from typing import Any, Iterator

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, Sampler


def _mask_attention_cost(mask: Any) -> int | None:
    """Compute ``sum(L_i^2)`` from a 1D indexed or binary ``attention_mask``; ``None`` if non-1D."""
    arr = np.asarray(mask.detach().cpu() if isinstance(mask, torch.Tensor) else mask)
    if arr.ndim != 1:
        return None
    pos = arr[arr > 0]
    if pos.size == 0:
        return 0
    counts = np.bincount(pos.astype(np.int64, copy=False))
    return int((counts * counts).sum())


def _seq_lens_attention_cost(seq_lens: Any) -> int:
    """Compute ``sum(L_i^2)`` from 1D/nested ``seq_lens``, ignoring ``<= 0`` sentinels."""
    arr = np.asarray(seq_lens.detach().cpu() if isinstance(seq_lens, torch.Tensor) else seq_lens).reshape(-1)
    pos = arr[arr > 0].astype(np.int64, copy=False)
    return int((pos * pos).sum())


def _pack_attention_cost(sample: Any) -> int:
    """Return an integer proxy proportional to ``sum(L_i^2)`` for one packed or unpacked sample."""
    if not isinstance(sample, dict):
        return 0
    seq_lens = sample.get("seq_lens")
    if seq_lens is not None:
        return _seq_lens_attention_cost(seq_lens)

    mask = sample.get("attention_mask")
    if mask is not None:
        cost = _mask_attention_cost(mask)
        if cost is not None:
            return cost

    ids = sample.get("input_ids")
    if ids is not None:
        n = ids.numel() if isinstance(ids, torch.Tensor) else len(ids)
        return n * n
    return 0


def _compute_pack_costs(dataset: Dataset[Any]) -> list[int]:
    """Compute per-sample quadratic attention costs, using columnar access when available."""
    column_names = getattr(dataset, "column_names", None)
    if column_names:
        if "seq_lens" in column_names:
            return [_seq_lens_attention_cost(row) for row in dataset["seq_lens"]]
        if "attention_mask" in column_names:
            costs: list[int] = []
            for i, row in enumerate(dataset["attention_mask"]):
                cost = _mask_attention_cost(row)
                costs.append(_pack_attention_cost(dataset[i]) if cost is None else cost)
            return costs
    n = len(dataset)
    return [_pack_attention_cost(dataset[i]) for i in range(n)]


class PackedBalancedSampler(Sampler[int]):
    """Stateful distributed sampler balancing packed-sequence ``sum(L_i^2)`` work across DP ranks.

    Args:
        dataset: Sized packed (or unpacked) map-style dataset.
        batch_size: Per-rank local batch size used to reserve any trailing incomplete
            batch from the epoch order before sorting complete batches by cost.
        seed: Base random seed shared across all data-parallel ranks.
        num_replicas: Data-parallel world size (defaults to ``dist.get_world_size()`` or ``1``).
        rank: Data-parallel rank (defaults to ``dist.get_rank()`` or ``0``).
        window_steps: Number of per-rank packs grouped into each balancing window.
            Each window contains ``num_replicas * window_steps`` packs.
        shuffle: Whether to permute pack order deterministically per epoch. When ``False``,
            preserves source dataset order (and breaks equal-cost ties in source order).
        drop_last: Drop the incomplete trailing remainder so every rank yields the same
            number of packs without duplicating samples.
    """

    def __init__(
        self,
        dataset: Dataset[Any],
        *,
        batch_size: int = 1,
        seed: int = 42,
        num_replicas: int | None = None,
        rank: int | None = None,
        window_steps: int = 4,
        shuffle: bool = True,
        drop_last: bool = True,
    ) -> None:
        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else 0
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if num_replicas < 1:
            raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
        if not 0 <= rank < num_replicas:
            raise ValueError(f"rank must be in [0, {num_replicas}), got {rank}")
        if window_steps < 1:
            raise ValueError(f"window_steps must be >= 1, got {window_steps}")

        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.num_replicas = num_replicas
        self.rank = rank
        self.window_steps = window_steps
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.epoch = 0
        self.yielded = 0
        self._next_yielded: int | None = None

        self.costs = _compute_pack_costs(dataset)
        n = len(self.costs)
        self._usable = (n // num_replicas) * num_replicas if drop_last else n
        self._num_samples = self._usable // num_replicas if drop_last else (n + num_replicas - 1) // num_replicas

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch for deterministic per-epoch reshuffling."""
        if epoch != self.epoch:
            self.yielded = 0
            self._next_yielded = None
        self.epoch = epoch

    def state_dict(self) -> dict[str, int]:
        """Return checkpointable iteration progress matching ``LengthGroupedSampler``."""
        yielded = self._next_yielded if self._next_yielded is not None else self.yielded
        return {"yielded": yielded, "epoch": self.epoch}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore checkpointed iteration progress for mid-epoch resume."""
        self._next_yielded = int(state_dict["yielded"])
        self.epoch = int(state_dict["epoch"])

    def _plan_rank_indices(self) -> list[int]:
        """Deterministically partition packs across ranks via wave-aligned load balancing."""
        n = len(self.costs)
        if n == 0 or self._usable == 0:
            return []

        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            order = torch.randperm(n, generator=g).tolist()
        else:
            order = list(range(n))

        if self.drop_last:
            indices = order[: self._usable]
        else:
            total = self._num_samples * self.num_replicas
            indices = list(itertools.islice(itertools.cycle(order), total))

        world = self.num_replicas
        if world == 1:
            return indices

        # Reserve any trailing partial local batch from the epoch order before sorting by cost
        # so DataLoader(drop_last=True) does not systematically drop the lowest-cost packs.
        complete_per_rank = (self._num_samples // self.batch_size) * self.batch_size
        complete_total = complete_per_rank * world
        body = indices[:complete_total]
        tail = indices[complete_total:]

        win_size = world * self.window_steps
        rank_slots: list[int] = []
        costs = self.costs
        for start in range(0, len(body), win_size):
            # Stable sort preserves incoming (shuffled or source) order among equal-cost ties.
            window = sorted(body[start : start + win_size], key=lambda idx: -costs[idx])
            totals = [0] * world
            for offset in range(0, len(window), world):
                wave = window[offset : offset + world]
                rank_order = sorted(range(world), key=lambda r: (totals[r], r))
                for r, sample_idx in zip(rank_order, wave, strict=True):
                    if r == self.rank:
                        rank_slots.append(sample_idx)
                    totals[r] += costs[sample_idx]

        if tail:
            rank_slots.extend(tail[self.rank :: world])
        return rank_slots

    def __iter__(self) -> Iterator[int]:
        self.yielded = 0
        if self._next_yielded is not None:
            self.yielded = self._next_yielded
            self._next_yielded = None

        indices = self._plan_rank_indices()
        for idx in itertools.islice(indices, self.yielded, None):
            self.yielded += 1
            yield idx

    def __len__(self) -> int:
        return self._num_samples
