# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, equal-row groups of whole documents for packed Dory output layers."""

from dataclasses import dataclass
from itertools import accumulate, pairwise
from random import Random

import numpy as np
import torch


@dataclass(frozen=True)
class _OutputGroup:
    """One group's indices into the packed prefix and its packed attention metadata."""

    indices: torch.Tensor  # [rows], prefix row index for each group row
    offsets: torch.Tensor  # [documents + 1], group-relative int32 boundaries
    longest: int

    def to(self, device: torch.device) -> "_OutputGroup":
        return _OutputGroup(
            self.indices.to(device, non_blocking=True),
            self.offsets.to(device, non_blocking=True),
            self.longest,
        )


def _take_subset(indices: list[int], lengths: tuple[int, ...], goal: int) -> list[int] | None:
    if goal == 0:
        return []
    reachable = 1
    mask = (1 << (goal + 1)) - 1
    history = []
    for index in indices:
        history.append(reachable)
        reachable |= (reachable << lengths[index]) & mask
        if reachable >> goal:
            break
    else:
        return None
    chosen = []
    for slot in reversed(range(len(history))):
        if (history[slot] >> goal) & 1:
            continue
        chosen.append(slot)
        goal -= lengths[indices[slot]]
    assert goal == 0
    return chosen


def _partition(lengths: tuple[int, ...], group_rows: int, group_count: int) -> tuple[tuple[int, ...], ...] | None:
    if not lengths or min(lengths) <= 0 or max(lengths) > group_rows or sum(lengths) != group_rows * group_count:
        return None
    rng = Random(0)
    order = sorted(range(len(lengths)), key=lambda index: -lengths[index])
    for attempt in range(8):
        groups: list[list[int]] = [[] for _ in range(group_count)]
        fill = [0] * group_count
        reserve: list[int] = []
        goal = min(group_rows - 1, max(group_rows // 48, group_rows // (5 + attempt)))
        # Greedily place large documents and use the small-document reserve for exact fills.
        for index in order:
            group = min(range(group_count), key=fill.__getitem__)
            length = lengths[index]
            if fill[group] + length <= group_rows - goal or not groups[group]:
                groups[group].append(index)
                fill[group] += length
            else:
                reserve.append(index)
        rng.shuffle(reserve)
        for group in sorted(range(group_count), key=fill.__getitem__, reverse=True)[:-1]:
            chosen = _take_subset(reserve, lengths, group_rows - fill[group])
            if chosen is None:
                break
            # Reconstruction returns decreasing list indices, so removal preserves the rest.
            groups[group].extend(reserve.pop(slot) for slot in chosen)
            fill[group] = group_rows
        else:
            for group in range(group_count):
                if fill[group] != group_rows:
                    groups[group].extend(reserve)
                    break
            assert all(sum(lengths[index] for index in group) == group_rows for group in groups)
            return tuple(tuple(sorted(group)) for group in groups)
    # A greedy seed can put two large documents in different groups when they
    # need to share a group. Try exact greedy subsets without those seeds.
    groups = []
    remaining = order.copy()
    for _ in range(group_count - 1):
        chosen = _take_subset(remaining, lengths, group_rows)
        if chosen is None:
            return None
        groups.append(tuple(sorted(remaining.pop(slot) for slot in chosen)))
    groups.append(tuple(sorted(remaining)))
    return tuple(groups)


def _build_output_groups(
    offsets: tuple[int, ...], group_rows: int, group_count: int
) -> tuple[_OutputGroup, ...] | None:
    if not offsets or offsets[0] != 0:
        return None
    lengths = tuple(end - start for start, end in pairwise(offsets))
    groups = _partition(lengths, group_rows, group_count)
    if groups is None:
        return None
    result = []
    for group in groups:
        local = tuple(lengths[index] for index in group)
        indices = np.concatenate([np.arange(offsets[index], offsets[index + 1], dtype=np.int64) for index in group])
        result.append(
            _OutputGroup(
                torch.from_numpy(indices),
                torch.tensor(tuple(accumulate(local, initial=0)), dtype=torch.int32, device="cpu"),
                max(local),
            )
        )
    return tuple(result)
