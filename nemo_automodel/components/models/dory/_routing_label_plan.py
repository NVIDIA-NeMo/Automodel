# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Refine equal-size document swaps using decoder and vocabulary loss costs."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np

from . import _routing_phase_plan as phase

# Cost coefficients use milliseconds and account for padding to the vocabulary loss tile size.
TILE_MS = 11.975
FW_SCALE = 2.17441052
BW_SCALE = 1.39548264
FW_RANK = (-4.9, 15.6, -2.1, -4.0, -4.1, -4.1, 2.8, 1.0)
BW_RANK = (-16.4, 30.1, 6.5, -12.6, -12.2, -8.9, 14.7, -1.3)


def _document_cost(n, depth):
    f, b = phase._document_cost_ms(n, 1, phase.TOKENS)
    full = n * (n + 1) // 2
    win = full - max(0, n - 1025) * max(0, n - 1024) // 2
    det = (depth - 1) * (391.52078847 * n / phase.TOKENS + (137.11299872 * full + 104.86806185 * win) * 1e-9)
    return FW_SCALE * f + det, BW_SCALE * b


def _network_ms(peak_rows):
    return 0.815 + peak_rows * 5120 / 140e6 if peak_rows else 0.0


def _score(lengths, depths, counts, targets, *, on_owner):
    fw, bw = list(FW_RANK), list(BW_RANK)
    pack = [[] for _ in lengths]
    answers, sent, received = [0] * 8, [0] * 8, [0] * 8
    for s, (ns, d, cs, ts) in enumerate(zip(lengths, depths, counts, targets, strict=True)):
        for n, c, t in zip(ns, cs, ts, strict=True):
            f, b = _document_cost(n, d)
            fw[t] += f
            bw[t] += b
            pack[t].append(n)
            answers[t if on_owner else s] += c
            if t != s:
                sent[s] += n
                received[t] += n
    for t, ns in enumerate(pack):
        bw[t] -= BW_SCALE * phase._suffix_saved_ms(ns)
    wire = _network_ms(max(sent + received))
    return (
        max(fw)
        + max(bw)
        + max((c + 4095) // 4096 for c in answers) * TILE_MS
        + (2 * wire + 0.15 if on_owner else 4 * wire)
    )


def _search(lengths, depths, counts, incumbent):
    docs = [(s, i, n) for s, ns in enumerate(lengths) for i, n in enumerate(ns)]
    rows = [n for _, _, n in docs]
    depth = np.asarray([depths[s] for s, _, _ in docs])
    owners = np.asarray([incumbent[s][i] for s, i, _ in docs])
    values = []
    for s, i, n in docs:
        fw, _ = _document_cost(n, depths[s])
        bw = BW_SCALE * phase._cache_aware_doc_cost(n, 1, phase.TOKENS)[1]
        values.append((fw, bw, counts[s][i] * TILE_MS / 4096))
    values = np.asarray(values)
    density = values.sum(axis=1) / rows
    loads = np.array([values[owners == r].sum(0) for r in range(8)]) + np.c_[FW_RANK, BW_RANK, np.zeros(8)]
    goals = sorted(set(phase.SIZES) | {n for n in rows if n >= 4096 and n % 16 == 0})
    cached = {}

    def bundles(rank):
        if rank in cached:
            return cached[rank]
        choices = defaultdict(set)
        for d in sorted(set(depths)):
            group = np.flatnonzero((owners == rank) & (depth == d)).tolist()
            for i in group:
                if rows[i] in goals:
                    choices[rows[i]].add((i,))
            orders = (
                sorted(group, key=rows.__getitem__),
                sorted(group, key=rows.__getitem__, reverse=True),
                sorted(group, key=density.__getitem__, reverse=True),
            )
            for order in orders:
                options = phase._bundles_for_sizes([(0, i, rows[i]) for i in order], goals)
                for n, items in options.items():
                    choices[n].add(tuple(sorted(i for _, i, _ in items)))
        result = {}
        for n, options in choices.items():
            items = sorted(options)
            if len(items) > 24:
                by_cost = sorted(items, key=lambda ids: values[list(ids)].sum())
                items = by_cost[:12] + by_cost[-12:]
            result[n] = [(ids, values[list(ids)].sum(0)) for ids in items]
        cached[rank] = result
        return result

    swaps = 0
    for _ in range(14):
        best = loads.max(0).sum()
        move = None
        for a in sorted(set(loads.argmax(0))):
            outgoing = bundles(a)
            for b in range(8):
                if a == b:
                    continue
                incoming = bundles(b)
                delta, possibilities = [], []
                for size in sorted(outgoing.keys() & incoming.keys()):
                    for (give, v), (take, w) in product(outgoing[size], incoming[size]):
                        delta.append(v - w)
                        possibilities.append((give, take))
                if not delta:
                    continue
                delta = np.stack(delta)
                other = loads[[r for r in range(8) if r not in (a, b)]].max(0)
                costs = np.maximum(np.maximum(loads[a] - delta, loads[b] + delta), other).sum(1)
                j = int(costs.argmin())
                if costs[j] < best - 0.01:
                    best = costs[j]
                    move = a, b, *possibilities[j], delta[j]
        if move is None:
            break
        a, b, give, take, delta = move
        owners[list(give)], owners[list(take)] = b, a
        loads[a] -= delta
        loads[b] += delta
        cached.pop(a)
        cached.pop(b)
        swaps += 1
    dest = [row.copy() for row in incumbent]
    for (s, i, _), t in zip(docs, owners, strict=True):
        dest[s][i] = int(t)
    return dest, swaps


@dataclass(frozen=True)
class _Placement:
    destinations: tuple[tuple[int, ...], ...]
    destination_loss: bool


def _solve(lengths: Sequence[Sequence[int]], depths: Sequence[int], counts: Sequence[Sequence[int]]) -> _Placement:
    """Choose the calibrated placement and CE ownership for one full node.

    Args:
        lengths: Packed rows per source document, indexed by node rank.
        depths: Recurrence count at each source rank.
        counts: Supervised rows for every source document, in the order of lengths.

    Returns:
        A placement indexed by source node rank and document, and its CE ownership.
    """
    min_gain_ms = 0.0
    incumbent, _, _, _ = phase._solve_phase_plan(lengths, depths, min_gain_ms)
    if len(counts) != len(lengths) or any(
        len(cs) != len(ns) or any(type(c) is not int or not 0 <= c <= n for c, n in zip(cs, ns, strict=True))
        for cs, ns in zip(counts, lengths, strict=True)
    ):
        raise ValueError("Packed supervised counts must match every source document")
    before = _score(lengths, depths, counts, incumbent, on_owner=False)
    candidate, _ = _search(lengths, depths, counts, incumbent)
    choices = [
        (_score(lengths, depths, counts, plan, on_owner=on_owner), on_owner, plan)
        for plan in (incumbent, candidate)
        for on_owner in (False, True)
    ]
    cost, on_owner, plan = min(choices, key=lambda v: v[0])
    if before - cost <= min_gain_ms:
        plan, on_owner = incumbent, False
    return _Placement(tuple(tuple(rank) for rank in plan), on_owner)
