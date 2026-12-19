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

"""Data corruption utilities for diffusion LLM (dLLM) training.

Provides masking strategies for dLLM SFT:
- ``corrupt_uniform``: uniform per-sequence corruption
- ``corrupt_blockwise``: per-block weighted corruption with exponential position bias
- ``corrupt_uniform_random``: per-block random-token (D3PM-uniform) corruption
- ``corrupt_all_masked``: deterministic all-masked corruption (I-DLM)
- ``corrupt_mix``: two-channel absorbing + uniform-transition corruption (SCDD)
"""

from __future__ import annotations

import math

import torch


def gumbel_topk(log_w: torch.Tensor, k: int) -> torch.Tensor:
    """Return a bool mask of length ``len(log_w)`` with exactly *k* ``True`` entries.

    Uses the Gumbel-max trick for stochastic top-k selection.
    """
    g = -torch.log(-torch.log(torch.rand_like(log_w) + 1e-9) + 1e-9)
    topk = torch.topk(log_w + g, k).indices
    mask = torch.zeros_like(log_w, dtype=torch.bool)
    mask[topk] = True
    return mask


def _batched_gumbel_topk(
    log_w: torch.Tensor, k: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Batched variable-*k* Gumbel top-k selection.

    Vectorised replacement for calling :func:`gumbel_topk` in a Python loop.
    Each row ``i`` of *log_w* gets exactly ``k[i]`` ``True`` entries selected
    via the Gumbel-max trick.

    Algebraically identical to per-row ``gumbel_topk``: both select the *k*
    indices with the highest ``log_w + Gumbel`` score.  ``torch.sort`` gives
    a full ranking; ``positions < k`` picks the top-k in sorted order;
    ``scatter_`` maps them back to original positions.

    Args:
        log_w: Log-weights, shape ``[N, D]``.  Positions that should never
            be selected must be set to ``-inf``.
        k: Number of positions to select per row, shape ``[N]``.
            Rows with ``k=0`` produce an all-False mask.
        generator: Optional ``torch.Generator`` used for the Gumbel draws;
            ``None`` falls back to the global RNG.

    Returns:
        Boolean mask of shape ``[N, D]``.
    """
    u = torch.rand(log_w.shape, device=log_w.device, dtype=log_w.dtype, generator=generator)
    g = -torch.log(-torch.log(u + 1e-9) + 1e-9)
    _, sorted_indices = torch.sort(log_w + g, dim=1, descending=True)
    # positions[i, j] = j  →  "is this the j-th largest in row i?"
    positions = torch.arange(log_w.shape[1], device=log_w.device).expand_as(log_w)
    selected = positions < k.unsqueeze(1)  # top-k mask in sorted order
    mask = torch.zeros_like(log_w, dtype=torch.bool)
    mask.scatter_(1, sorted_indices, selected)
    return mask


def corrupt_uniform(
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    mask_token_id: int,
    eps: float = 1e-3,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-sequence uniform corruption for MDLM training.

    For each sequence, sample ``t ~ U[0, 1]`` and derive a masking probability
    ``p = (1 - eps) * t + eps``.  Each token at a supervised position (where
    ``loss_mask == 1``) is independently replaced with ``mask_token_id`` with
    probability *p*.

    Args:
        input_ids: Token IDs, shape ``[B, L]``.
        loss_mask: Binary mask indicating supervised positions, shape ``[B, L]``.
        mask_token_id: The token ID used for masking.
        eps: Minimum corruption ratio.
        generator: Optional ``torch.Generator`` (on ``input_ids.device``) used for
            ALL random draws. Pass a step-seeded generator so corruption is a
            deterministic function of the training step (resume-reproducible) and
            identical across ranks that share a batch (TP peers); ``None`` falls
            back to the global RNG (not resume-safe, rank-divergent).

    Returns:
        Tuple of ``(noisy_input_ids, noise_mask, p_mask)`` each of shape ``[B, L]``.
        - ``noisy_input_ids``: input_ids with masked positions replaced.
        - ``noise_mask``: bool mask of which positions were corrupted.
        - ``p_mask``: per-position masking probability (float32).
    """
    B, L = input_ids.shape
    device = input_ids.device

    # t ~ U[0, 1] per sequence
    t = torch.rand((B,), device=device, generator=generator)
    p_mask = (1 - eps) * t + eps
    p_mask = p_mask[:, None].expand(B, L)  # (B, L)

    # Sample noise mask: each position independently masked with probability p
    noise_mask = torch.rand((B, L), device=device, generator=generator) < p_mask
    noise_mask = noise_mask & loss_mask.bool()

    noisy_input_ids = torch.where(noise_mask, mask_token_id, input_ids)

    return noisy_input_ids, noise_mask, p_mask.float()


def corrupt_all_masked(
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    mask_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """All-masked corruption for I-DLM training (Yu et al., 2026).

    Every supervised position (``loss_mask == 1``) is replaced with
    ``mask_token_id`` deterministically — the all-masked objective that gives
    dense supervision in a single forward pass. Non-supervised positions (the
    prompt) are left clean to serve as the introspective verify signal.

    Args:
        input_ids: Token IDs, shape ``[B, L]``.
        loss_mask: Binary mask indicating supervised positions, shape ``[B, L]``.
        mask_token_id: The token ID used for masking.

    Returns:
        Tuple of ``(noisy_input_ids, noise_mask, p_mask)`` each of shape ``[B, L]``.
        ``p_mask`` is all-ones (every supervised token is masked with probability 1).
    """
    noise_mask = loss_mask.bool()
    noisy_input_ids = torch.where(noise_mask, mask_token_id, input_ids)
    p_mask = torch.ones_like(input_ids, dtype=torch.float32)
    return noisy_input_ids, noise_mask, p_mask


def corrupt_mix(
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    mask_token_id: int,
    vocab_size: int,
    *,
    mask_prob: torch.Tensor,
    uniform_prob: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-channel absorbing + uniform-transition corruption.

    Each supervised position independently lands in exactly one of three states,
    drawn from a single uniform variate so the two channels are mutually
    exclusive:

    * ``[MASK]`` with probability ``mask_prob`` (the absorbing channel),
    * a **different** non-``[MASK]`` token with probability ``uniform_prob``
      (the uniform-transition channel), drawn uniformly over the
      ``vocab_size - 2`` tokens that are neither ``[MASK]`` nor the clean token,
    * unchanged otherwise.

    This is the forward kernel that gives a diffusion LM corrupted-but-plausible
    context to correct, as opposed to the pure absorbing kernel of
    :func:`corrupt_uniform` where every corrupted position is visibly ``[MASK]``.
    Callers own the schedule that turns a diffusion time into the two
    probabilities; this function applies whatever it is given.

    The replacement token is drawn by sampling an index over ``vocab_size - 2``
    and shifting it past the two excluded ids, so peak memory stays
    ``O(batch * sequence)`` rather than materialising a ``[batch, sequence,
    vocab]`` probability table.

    Args:
        input_ids: Clean token IDs, shape ``[batch, sequence]``.
        loss_mask: Binary mask of supervised positions, shape
            ``[batch, sequence]``. Only supervised positions are ever corrupted.
        mask_token_id: Token ID of the absorbing ``[MASK]`` state.
        vocab_size: Vocabulary size, including ``[MASK]``. Must be at least 3.
        mask_prob: Per-sequence absorbing probability, shape ``[batch]`` or
            ``[batch, 1]`` (broadcast over positions).
        uniform_prob: Per-sequence uniform-transition probability, same shape as
            *mask_prob*. ``mask_prob + uniform_prob`` must not exceed 1.
        generator: Optional ``torch.Generator`` (on ``input_ids.device``) used for
            ALL random draws (the channel variate and the replacement tokens).
            Pass a step-seeded generator so the corruption is a deterministic
            function of the training step and reproduces exactly on checkpoint
            resume; ``None`` falls back to the global RNG (not resume-safe).

    Returns:
        Tuple of ``(noisy_input_ids, noise_mask)``, each of shape
        ``[batch, sequence]``.

        * ``noisy_input_ids`` — ``input_ids`` with absorbed positions replaced by
          ``mask_token_id`` and transitioned positions replaced by a different
          non-``[MASK]`` token.
        * ``noise_mask`` — bool mask of positions changed by either channel.

        No ``p_mask`` is returned: the two probabilities alone do not determine
        the loss weight for a mixed kernel, so the caller supplies whatever
        per-position quantity its loss needs.

    Raises:
        ValueError: If ``vocab_size < 3``, or if any ``mask_prob + uniform_prob``
            exceeds 1.

    Note:
        Supervised positions whose clean token already **is** ``mask_token_id``
        are never routed to the uniform channel (there would be no well-defined
        "different non-``[MASK]``" replacement); they may still be absorbed,
        which leaves them unchanged and hence out of ``noise_mask``.
    """
    if vocab_size < 3:
        raise ValueError(f"corrupt_mix requires vocab_size >= 3 (got {vocab_size})")

    B, L = input_ids.shape
    device = input_ids.device

    mask_prob = mask_prob.reshape(B, 1).to(torch.float32)
    uniform_prob = uniform_prob.reshape(B, 1).to(torch.float32)
    # The two channels are carved out of a single [0, 1) variate, so anything
    # past 1 is unrepresentable: the uniform channel would be silently truncated
    # and the realised noise would no longer match the schedule the loss weights
    # assume. Costs one host sync per call, which is worth an explicit error.
    channel_split = mask_prob + uniform_prob
    if bool((channel_split > 1.0 + 1e-5).any()):
        raise ValueError(
            f"corrupt_mix requires mask_prob + uniform_prob <= 1 (got up to {channel_split.max().item():.6f})"
        )

    # One variate per position splits the two channels without double-drawing.
    u = torch.rand((B, L), device=device, generator=generator)
    supervised = loss_mask.bool()
    absorbed = (u < mask_prob) & supervised
    absorbed &= input_ids != mask_token_id
    transitioned = (u >= mask_prob) & (u < channel_split) & supervised
    transitioned &= input_ids != mask_token_id

    # Uniform over the vocabulary minus {mask_token_id, input_ids}: draw over
    # vocab_size - 2 slots, then shift past each excluded id in sorted order.
    draw = torch.randint(0, vocab_size - 2, (B, L), device=device, dtype=input_ids.dtype, generator=generator)
    mask_id_t = torch.full_like(input_ids, mask_token_id)
    lo = torch.minimum(input_ids, mask_id_t)
    hi = torch.maximum(input_ids, mask_id_t)
    draw = draw + (draw >= lo).to(draw.dtype)
    draw = draw + (draw >= hi).to(draw.dtype)
    # A clean token that already is [MASK] gives lo == hi, so both shifts fire on
    # the same draw and the result can reach vocab_size. Those positions are
    # excluded from `transitioned` above and are never selected below, but clamp
    # so the tensor cannot carry an out-of-range id regardless.
    draw = draw.clamp_(max=vocab_size - 1)

    noisy_input_ids = torch.where(absorbed, mask_id_t, input_ids)
    noisy_input_ids = torch.where(transitioned, draw, noisy_input_ids)

    return noisy_input_ids, absorbed | transitioned


def corrupt_blockwise(
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    mask_token_id: int,
    block_size: int | None = None,
    eps: float = 1e-3,
    half_life_ratio: float = 0.25,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-stage corruption with optional per-block sampling.

    This function combines three independent concerns that could be separated
    if a future model needs a different mix (e.g., blocks without position
    bias, or sequence-level with bias):

    1. **Sampling scope** — per-sequence vs per-block ``m`` sampling
       (controlled by ``block_size``).
    2. **Selection method** — Gumbel-max top-k for exact-``k`` masking.
    3. **Position bias** — exponential weighting via ``half_life_ratio``.

    Stage 1: Sample ``m ~ U(eps, 1)`` per sequence (or per block), compute
    ``k = round(m * length)`` positions to mask.

    Stage 2: Sample exactly *k* positions using exponentially weighted
    probabilities ``w_i(m) = exp[lambda * (1-m) * i]`` which bias toward
    later positions when ``m`` is small (few masks → mask later tokens) and
    become uniform when ``m`` is large (many masks).

    If ``block_size`` is given, stages 1 and 2 operate independently within
    each contiguous block of that length.

    All operations are fully vectorised (no Python loops over batch or
    blocks) via :func:`_batched_gumbel_topk`.

    Args:
        input_ids: Token IDs, shape ``[B, L]``.
        loss_mask: Binary mask indicating supervised positions, shape ``[B, L]``.
        mask_token_id: The token ID used for masking.
        block_size: If not None, operate block-wise with per-block *m* sampling.
        eps: Minimum corruption ratio.
        half_life_ratio: Controls steepness of positional bias when ``m → 0``.
        generator: Optional ``torch.Generator`` used for ALL random draws (the
            ``m`` levels and the Gumbel top-k selection). Pass a step-seeded
            generator for resume-reproducible, TP-consistent corruption; ``None``
            falls back to the global RNG.

    Returns:
        Tuple of ``(noisy_input_ids, noise_mask, p_mask)`` each of shape ``[B, L]``.
    """
    B, L = input_ids.shape
    device = input_ids.device
    dtype = torch.float32

    if block_size is None:
        # --- Vectorised per-sequence path ---
        lam_base = math.log(2.0) / (half_life_ratio * L)

        m = eps + (1.0 - eps) * torch.rand(B, device=device, generator=generator)  # [B]
        k = torch.round(m * L).long().clamp(1, L)  # [B]

        p_mask = m.unsqueeze(1).expand(B, L)  # [B, L]
        slope = 1.0 - m  # [B]

        pos = torch.arange(L, device=device, dtype=dtype)  # [L]
        log_w = lam_base * slope.unsqueeze(1) * pos.unsqueeze(0)  # [B, L]

        masked_indices = _batched_gumbel_topk(log_w, k, generator=generator)
    else:
        # --- Vectorised per-block path ---
        num_blocks = math.ceil(L / block_size)
        N = B * num_blocks  # total number of blocks
        padded_L = num_blocks * block_size

        lam_base = math.log(2.0) / (half_life_ratio * block_size)

        # Effective length of each block (last block per sequence may be shorter)
        block_lens = torch.full((N,), block_size, dtype=torch.long, device=device)
        if L % block_size != 0:
            last_len = L % block_size
            last_indices = torch.arange(num_blocks - 1, N, num_blocks, device=device)
            block_lens[last_indices] = last_len

        m = eps + (1.0 - eps) * torch.rand(N, device=device, generator=generator)  # [N]
        k = torch.round(m * block_lens.float()).long()  # [N]
        k = torch.min(k.clamp(min=0), block_lens)  # [N]

        slope = 1.0 - m  # [N]
        pos = torch.arange(block_size, device=device, dtype=dtype)  # [block_size]
        log_w = lam_base * slope.unsqueeze(1) * pos.unsqueeze(0)  # [N, block_size]

        # Invalidate padding positions in partial last blocks so they
        # are never selected by _batched_gumbel_topk.
        valid = pos.unsqueeze(0).expand(N, block_size) < block_lens.unsqueeze(1)
        log_w[~valid] = -float("inf")

        block_masked = _batched_gumbel_topk(log_w, k, generator=generator)

        # Reshape [N, block_size] → [B, padded_L] and trim to [B, L]
        masked_indices = block_masked.view(B, padded_L)[:, :L]

        # Expand per-block m to full sequence length
        p_mask = m.view(B, num_blocks, 1).expand(B, num_blocks, block_size)
        p_mask = p_mask.reshape(B, padded_L)[:, :L]

    # Only mask at supervised positions
    if loss_mask is not None:
        masked_indices[loss_mask == 0] = False

    noisy_input_ids = torch.where(masked_indices, mask_token_id, input_ids)

    return noisy_input_ids, masked_indices, p_mask.float()


def corrupt_uniform_random(
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    vocab_size: int,
    block_size: int | None = None,
    eps: float = 1e-3,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-block uniform random-token (D3PM-uniform) corruption for block diffusion.

    This is the ``diffusion_gemma`` corruption kernel. Unlike MDLM/LLaDA
    absorbing-``[MASK]`` corruption (:func:`corrupt_uniform`), corrupted
    positions are replaced with a **random token sampled uniformly over the full
    vocabulary** — there is no ``mask_token_id``. This matches the checkpoint's
    own canvas initialisation / renoising (``torch.randint`` over the vocab).

    For each block (or the whole sequence when ``block_size is None``) a single
    corruption level ``t ~ U(eps, 1)`` is sampled; every supervised position in
    that block is then independently replaced with probability ``t``. No noise
    schedule and no positional bias are applied ("everything is uniform").

    The returned ``p_mask`` is **all ones**: the uniform kernel uses a flat loss
    (plain mean cross-entropy over corrupted tokens, no ``1/t`` reweighting), so
    there is no per-position probability to divide by. ``p_mask`` is kept in the
    return signature only for plumbing compatibility with the MDLM loss path.

    Args:
        input_ids: Clean token IDs, shape ``[B, L]``.
        loss_mask: Binary mask of supervised positions, shape ``[B, L]``. Only
            supervised positions are ever corrupted.
        vocab_size: Vocabulary size; replacement tokens are drawn from
            ``[0, vocab_size)``.
        block_size: If given, sample ``t`` per contiguous block of this length;
            otherwise sample one ``t`` per sequence.
        eps: Minimum corruption level (lower bound of ``t``). ``eps=1.0`` corrupts
            every supervised position (Uno's full uniform noise).
        generator: Optional ``torch.Generator`` (on ``input_ids.device``) used for
            ALL random draws (``t``, the corruption mask, the replacement tokens).
            Pass a step-seeded generator so the corruption is a deterministic
            function of the training step and reproduces exactly on checkpoint
            resume; ``None`` falls back to the global RNG (not resume-safe).

    Returns:
        Tuple of ``(noisy_input_ids, noise_mask, p_mask)``, each shape ``[B, L]``.

        * ``noisy_input_ids`` — ``input_ids`` with corrupted positions replaced
          by uniform random tokens.
        * ``noise_mask`` — bool mask of corrupted (supervised) positions.
        * ``p_mask`` — all ones (float32); flat loss has no per-token weight.
    """
    B, L = input_ids.shape
    device = input_ids.device

    if block_size is None:
        t = eps + (1.0 - eps) * torch.rand((B, 1), device=device, generator=generator)  # [B, 1]
        p_corrupt = t.expand(B, L)
    else:
        num_blocks = math.ceil(L / block_size)
        padded_L = num_blocks * block_size
        t = eps + (1.0 - eps) * torch.rand((B, num_blocks, 1), device=device, generator=generator)  # [B, nb, 1]
        p_corrupt = t.expand(B, num_blocks, block_size).reshape(B, padded_L)[:, :L]

    noise_mask = torch.rand((B, L), device=device, generator=generator) < p_corrupt
    noise_mask = noise_mask & loss_mask.bool()

    # Replace corrupted positions with uniform random tokens (no mask token).
    random_tokens = torch.randint(0, vocab_size, (B, L), device=device, dtype=input_ids.dtype, generator=generator)
    noisy_input_ids = torch.where(noise_mask, random_tokens, input_ids)

    # Flat loss: no 1/p weighting. p_mask is all ones (plumbing compatibility).
    p_mask = torch.ones((B, L), device=device, dtype=torch.float32)

    return noisy_input_ids, noise_mask, p_mask
