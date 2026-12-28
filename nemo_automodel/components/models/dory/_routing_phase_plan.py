# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank candidate placements and refine them using the attention replay cost."""

from collections import defaultdict
from functools import reduce
from math import gcd

TOKENS = 98304  # Retain the calibration denominator.
# Additional cost for another decoder loop.
DEPTH_INTERCEPT = 0.4153014773192893
RANK_OFFSETS = (
    0.015038689658741266,
    -0.009269713183657057,
    0.012178607325818273,
    -0.016289614250229366,
    -0.01681549368920103,
    -0.00207918908108658,
    0.03787553752573449,
    -0.02063882430611997,
)
SIZES = (1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768)


def _bundles_for_sizes(items, targets):
    if not items or not targets:
        return {}
    unit = reduce(gcd, (item[2] for item in items))
    pending = {target // unit: target for target in targets if target % unit == 0}
    if not pending:
        return {}
    bound = max(pending)
    mask = (1 << (bound + 1)) - 1
    needed = sum(1 << key for key in pending)
    bits = 1
    history = []
    answers = {}
    for item in items:
        width = item[2] // unit
        if width > bound:
            continue
        extended = ((bits << width) & mask) | bits
        if extended == bits:
            continue
        history.append((bits, width, item))
        bits = extended
        reached = bits & needed
        while reached:
            target_bit = reached & -reached
            remaining = target_bit.bit_length() - 1
            target = pending[remaining]
            selected = []
            for previous, length, selected_item in reversed(history):
                if not (previous >> remaining) & 1:
                    remaining -= length
                    selected.append(selected_item)
                    if remaining == 0:
                        break
            assert remaining == 0
            answers[target] = sorted(selected)
            needed ^= target_bit
            reached ^= target_bit
        if not needed:
            break
    return answers


def _coefficients(depth):
    full_f = 17 + 5 * (depth - 1)
    sliding_f = 53 + 15 * (depth - 1)
    full = (22.084716717779887 * full_f + 90.86413784693163 * 9) * 1e-12
    sliding = (20.18911417734242 * sliding_f + 74.88701369969596 * 27) * 1e-12
    constant = (
        -0.08500792146543396 * full_f + 4.973877003709904 * 9 + 0.645694554008964 * sliding_f + 6.768537325694362 * 27
    ) * 1e-3
    return full, sliding, constant


def _assign_documents(lengths, depths, rank_offsets=RANK_OFFSETS, depth_intercept=DEPTH_INTERCEPT):
    """Eight equal-token whole-document swaps, minimizing predicted busiest-rank compute."""
    if len(lengths) != 8 or len(depths) != 8 or any(not seq or sum(seq) != TOKENS or min(seq) <= 0 for seq in lengths):
        raise ValueError("The online H100 planner requires eight full 98,304-position Dory packs")
    distinct = list(dict.fromkeys(depths))
    if min(depths) != 1 or max(depths) > 4 or len(distinct) > 2 or (len(distinct) > 1 and depths.count(1) != 1):
        raise ValueError("Expected one shallow rank and seven equal deeper ranks, or eight one-loop ranks")
    docs = [[(r, i, n) for i, n in enumerate(seq)] for r, seq in enumerate(lengths)]
    packs = [list(group) for group in docs]
    costs = {}
    loads = []
    for r, group in enumerate(docs):
        depth = depths[r]
        full, sliding, constant = _coefficients(depth)
        att = []
        for doc in group:
            n = doc[2]
            f = n * (n + 1) // 2
            w = f - max(0, n - 1025) * max(0, n - 1024) // 2
            cost = full * f + sliding * w
            costs[doc] = cost + (depth - 1) * 0.38 * n / TOKENS
            att.append(cost)
        loads.append((constant + sum(att)) + (depth_intercept * (depth - 1) + rank_offsets[r]))
    deep = max(depths)
    shallow = depths.index(1) if deep > 1 else -1
    overhead = _coefficients(deep)[2] - _coefficients(1)[2]
    cache = {}

    def options(rank):
        if rank in cache:
            return cache[rank]
        choices = defaultdict(list)
        for k in distinct:
            items = [d for d in packs[rank] if depths[d[0]] == k]
            total = sum(item[2] for item in items)
            targets = [s for s in SIZES if s <= total]
            for descending in (False, True):
                by_length = sorted(items, key=lambda d: d[2], reverse=descending)
                for n, bundle in sorted(_bundles_for_sizes(by_length, targets).items()):
                    choices[n].append((sum(costs[d] for d in bundle), bundle, k))
        cache[rank] = choices
        return choices

    for _ in range(8):
        donor = max(range(8), key=loads.__getitem__)
        best_order = tuple(sorted(loads, reverse=True))
        winner = None
        shallow_has_deep = shallow >= 0 and any(depths[d[0]] > 1 for d in packs[shallow])
        provides = options(donor)
        for receiver in range(8):
            if loads[receiver] >= loads[donor]:
                continue
            accepts = options(receiver)
            for size in provides.keys() & accepts.keys():
                for high, send, k in provides[size]:
                    for low, take, _ in accepts[size]:
                        gain = high - low
                        if gain <= 0:
                            continue
                        new_loads = loads.copy()
                        new_loads[donor] -= gain
                        new_loads[receiver] += gain
                        if receiver == shallow and k > 1 and not shallow_has_deep:
                            new_loads[receiver] += overhead
                        score = tuple(sorted(new_loads, reverse=True))
                        if score < best_order:
                            best_order = score
                            winner = (receiver, send, take, new_loads)
        if winner is None:
            break
        recv, send, take, loads = winner
        sent, taken = set(send), set(take)
        packs[donor] = [d for d in packs[donor] if d not in sent] + take
        packs[recv] = [d for d in packs[recv] if d not in taken] + send
        cache.pop(donor, None)
        cache.pop(recv, None)
    dest = [[r] * len(seq) for r, seq in enumerate(lengths)]
    for rank, group in enumerate(packs):
        for source, i, n in group:
            dest[source][i] = rank
    return dest


# Rank-specific forward and backward cost corrections, in milliseconds.
FORWARD_OFFSETS = (1.511, 3.859, 6.804, -6.786, -4.985, -2.459, 12.601, -10.544)
BACKWARD_OFFSETS = (-3.787, 16.478, 10.122, -8.159, -3.087, -9.025, 14.084, -16.626)


def _document_cost_ms(length, depth, tokens):
    full = length * (length + 1) // 2
    window = full - max(0, length - 1025) * max(0, length - 1024) // 2
    # Single-visit and rematerialized full/window attention counts are from the qualified decoder.
    fw_full = 22.0847167178e-9 * full
    fw_window = 20.1891141773e-9 * window
    base = 9 * fw_full + 27 * fw_window
    detached = (5 * fw_full + 15 * fw_window) * (depth - 1)
    backward = 8 * fw_full + 26 * fw_window + (9 * 90.8641378469 * full + 27 * 74.8870136997 * window) * 1e-9
    # Ridge calibration on per-update, rank-centered decoder forward/backward activity in milliseconds.
    forward = (
        0.5236563859 * base
        + 0.8595405997 * detached
        + 0.8665112851 * 380 * (depth - 1) * length / tokens
        + 0.0169842059
        - 0.0052057102 * (depth - 1)
    )
    return forward, 0.7459531489 * backward - 0.0002180561


def _refine_phase_plan(lengths, depths, incumbent, min_gain_ms, *, cost=_document_cost_ms, allow_single_loop=False):
    """Minimize max-rank forward + max-rank backward; retain eight equal, aligned packs."""
    if max(depths) == 1 and not allow_single_loop:
        return incumbent, 0, 0.0, "one_loop"
    packs = [[] for _ in lengths]
    for src, group in enumerate(lengths):
        for index, length in enumerate(group):
            packs[incumbent[src][index]].append((src, index, length))
    costs = {(src, index, length): cost(length, depths[src], TOKENS) for group in packs for src, index, length in group}
    forward = [off + sum(costs[doc][0] for doc in group) for group, off in zip(packs, FORWARD_OFFSETS)]
    backward = [off + sum(costs[doc][1] for doc in group) for group, off in zip(packs, BACKWARD_OFFSETS)]
    initial = max(forward) + max(backward)
    cache = {}

    def options(rank):
        if rank in cache:
            return cache[rank]
        out = defaultdict(dict)
        for depth in sorted(set(depths)):
            items = [doc for doc in packs[rank] if depths[doc[0]] == depth]
            total = sum(doc[2] for doc in items)
            targets = [size for size in SIZES if size <= total]
            for desc in (False, True):
                ordered = sorted(items, key=lambda doc: doc[2], reverse=desc)
                for size, group in _bundles_for_sizes(ordered, targets).items():
                    bundle = tuple(group)
                    out[size][bundle] = (sum(costs[d][0] for d in bundle), sum(costs[d][1] for d in bundle))
        cache[rank] = out
        return out

    swaps = 0
    for _ in range(8):
        leaders = sorted({max(range(8), key=forward.__getitem__), max(range(8), key=backward.__getitem__)})
        best = (max(forward) + max(backward), tuple(sorted(forward + backward, reverse=True)))
        winner = None
        for donor in leaders:
            provides = options(donor)
            for recv in range(8):
                if donor == recv:
                    continue
                accepts = options(recv)
                for size in SIZES:
                    if size not in provides or size not in accepts:
                        continue
                    for give, (give_f, give_b) in provides[size].items():
                        for take, (take_f, take_b) in accepts[size].items():
                            f, b = forward.copy(), backward.copy()
                            df, db = give_f - take_f, give_b - take_b
                            f[donor] -= df
                            f[recv] += df
                            b[donor] -= db
                            b[recv] += db
                            score = max(f) + max(b)
                            if score > best[0]:
                                continue
                            key = score, tuple(sorted(f + b, reverse=True))
                            if key < best:
                                best = key
                                winner = donor, recv, give, take, f, b
        if winner is None:
            break
        donor, recv, give, take, forward, backward = winner
        giving, taking = set(give), set(take)
        packs[donor] = [doc for doc in packs[donor] if doc not in giving] + list(take)
        packs[recv] = [doc for doc in packs[recv] if doc not in taking] + list(give)
        cache.pop(donor)
        cache.pop(recv)
        swaps += 1
    gain = initial - (max(forward) + max(backward))
    if gain <= min_gain_ms:
        return incumbent, 0, gain, "below_threshold"
    destination = [row.copy() for row in incumbent]
    for owner, docs in enumerate(packs):
        for src, index, _ in docs:
            destination[src][index] = owner
    return destination, swaps, gain, "refined"


# Timings are from the qualified 2 GiB, eight-layer Hopper attention replay cache.
_FULL_CAUSAL_REPLAY_ROWS = (2 * 2**30) // (8 * 16 * (2 * 256 + 4))
_REPLAY_PAIRS_MS = 24.13203569216526 / 1e9
_FULL_CACHE_TAX_MS = -0.990945349904666


def _suffix_saved_ms(lengths):
    low, high = 0, (max(lengths) + 31) // 32
    while low < high:
        midpoint = (low + high) // 2
        if sum(max(0, n - 32 * midpoint) for n in lengths) > _FULL_CAUSAL_REPLAY_ROWS:
            low = midpoint + 1
        else:
            high = midpoint
    retained = [max(0, n - 32 * low) for n in lengths]
    pairs = sum(r * (2 * n + 1 - r) // 2 for n, r in zip(lengths, retained, strict=True))
    return 8 * (_REPLAY_PAIRS_MS * pairs + _FULL_CACHE_TAX_MS * sum(retained) / _FULL_CAUSAL_REPLAY_ROWS)


def _cache_aware_doc_cost(length, depth, tokens):
    forward, backward = _document_cost_ms(length, depth, tokens)
    # Use conservative cutoff to help the existing exact-size swap search find useful moves.
    retained = min(max(0, length - 8000), _FULL_CAUSAL_REPLAY_ROWS)
    pairs = retained * (2 * length + 1 - retained) // 2
    return forward, backward - 8 * (_REPLAY_PAIRS_MS * pairs + _FULL_CACHE_TAX_MS * retained / _FULL_CAUSAL_REPLAY_ROWS)


def _cache_aware_time(lengths, depths, placement):
    forward, backward = list(FORWARD_OFFSETS), list(BACKWARD_OFFSETS)
    packs = [[] for _ in lengths]
    for depth, seq, targets in zip(depths, lengths, placement, strict=True):
        for length, rank in zip(seq, targets, strict=True):
            fw, bw = _document_cost_ms(length, depth, TOKENS)
            forward[rank] += fw
            backward[rank] += bw
            packs[rank].append(length)
    for rank, lens in enumerate(packs):
        backward[rank] -= _suffix_saved_ms(lens)
    return max(forward) + max(backward)


def _solve_phase_plan(lengths, depths, min_gain_ms):
    incumbent = _assign_documents(lengths, depths)
    standard = _refine_phase_plan(lengths, depths, incumbent, min_gain_ms)
    plan, swaps, gain, status = standard
    refined, extra_swaps, _, _ = _refine_phase_plan(
        lengths, depths, plan, 0, cost=_cache_aware_doc_cost, allow_single_loop=True
    )
    if extra_swaps:
        saved = _cache_aware_time(lengths, depths, plan) - _cache_aware_time(lengths, depths, refined)
        if saved > min_gain_ms:
            return refined, swaps + extra_swaps, gain + saved, "cache_aware"
    return plan, swaps, gain, status
