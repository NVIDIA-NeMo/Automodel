# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Router balancing losses and per-sequence router statistics, against loop references."""

from __future__ import annotations

import math
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

from nemo_automodel.components.moe.router_stats import (
    DIAGNOSTIC_MAX_CHANNELS,
    DIAGNOSTIC_MIN_CHANNELS,
    DIAGNOSTIC_SUM_CHANNELS,
    SEQUENCE_STATISTICS,
    RouterDiagnostics,
    global_aux_loss,
    normalized_router_probs,
    router_z_loss,
    routing_diagnostics,
    sequence_aux_loss,
    topk_indicator,
    topk_relative_margin,
)

pytestmark = pytest.mark.cpu_only

NUM_EXPERTS = 6
TOPK = 2


def _routing_inputs(
    num_sequences: int, tokens_per_sequence: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random logits [T, E], probabilities [T, E], unbiased top-k map [T, E] and validity [T].

    The last two tokens of the first sequence are padding.
    """
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(num_sequences * tokens_per_sequence, NUM_EXPERTS, generator=generator)
    valid = torch.ones(num_sequences * tokens_per_sequence)
    valid[tokens_per_sequence - 2 : tokens_per_sequence] = 0
    probs = normalized_router_probs(logits, "softmax")
    aux_map = topk_indicator(probs.topk(TOPK, dim=-1).indices, NUM_EXPERTS, valid)
    return logits, probs, aux_map, valid


def _reference_sequence_aux_loss(
    probs: torch.Tensor, aux_map: torch.Tensor, valid: torch.Tensor, num_sequences: int
) -> torch.Tensor:
    """Loop over sequences: E * sum_e (top-k share) * (mean probability), averaged over non-empty sequences.

    Args:
        probs: Float32 tensor of shape [tokens, E] of routing probabilities.
        aux_map: Float32 tensor of shape [tokens, E]; 1 where the expert is in the token's top-k.
        valid: Float32 tensor of shape [tokens]; 1 for valid tokens.
        num_sequences: Sequences of equal length in the tokens.

    Returns:
        Float32 tensor of shape [].
    """
    losses = []
    for sequence_probs, sequence_map, sequence_valid in zip(
        probs.chunk(num_sequences), aux_map.chunk(num_sequences), valid.chunk(num_sequences), strict=True
    ):
        tokens = sequence_valid.sum()
        if tokens == 0:
            continue
        mean_probs = (sequence_probs * sequence_valid[:, None]).sum(dim=0) / tokens
        assignment = sequence_map.sum(dim=0) / (TOPK * tokens)
        losses.append(NUM_EXPERTS * (assignment * mean_probs).sum())
    return torch.stack(losses).mean()


@pytest.mark.parametrize("score_func", ["softmax", "softmax_with_bias", "sigmoid", "sqrtsoftplus"])
def test_routing_probabilities_are_distributions(score_func: str) -> None:
    logits = torch.randn(5, NUM_EXPERTS, dtype=torch.bfloat16)
    probs = normalized_router_probs(logits, score_func)
    assert probs.dtype == torch.float32
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(5))
    assert (probs > 0).all()


def test_balanced_router_scores_one_on_both_aux_losses() -> None:
    """Uniform routing probabilities give 1.0 whichever experts the top-k picks."""
    logits = torch.zeros(8, NUM_EXPERTS)
    valid = torch.ones(8)
    probs = normalized_router_probs(logits, "softmax")
    aux_map = topk_indicator(probs.topk(TOPK, dim=-1).indices, NUM_EXPERTS, valid)
    fraction = aux_map.sum(dim=0) / (TOPK * valid.sum())

    assert sequence_aux_loss(probs, aux_map, valid, 2, TOPK, None).item() == pytest.approx(1.0)
    assert global_aux_loss(probs, valid, fraction, None).item() == pytest.approx(1.0)


def test_sequence_aux_loss_matches_per_sequence_reference_in_value_and_gradient() -> None:
    logits, _, _, valid = _routing_inputs(num_sequences=3, tokens_per_sequence=5)
    # The first sequence holds only padding: it is skipped, not counted as a zero loss.
    valid[:5] = 0
    logits = logits.requires_grad_(True)
    probs = normalized_router_probs(logits, "softmax")
    aux_map = topk_indicator(probs.detach().topk(TOPK, dim=-1).indices, NUM_EXPERTS, valid)

    loss = sequence_aux_loss(probs, aux_map, valid, 3, TOPK, None)
    (gradient,) = torch.autograd.grad(loss, logits)
    reference_logits = logits.detach().clone().requires_grad_(True)
    reference = _reference_sequence_aux_loss(normalized_router_probs(reference_logits, "softmax"), aux_map, valid, 3)
    (reference_gradient,) = torch.autograd.grad(reference, reference_logits)

    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(gradient, reference_gradient)
    # Padding tokens receive no gradient.
    assert gradient[:5].abs().max() == 0


def test_sequence_aux_loss_differs_from_one_sequence_per_microbatch() -> None:
    """Splitting the microbatch into its rows changes the loss: num_sequences is not cosmetic."""
    _, probs, aux_map, valid = _routing_inputs(num_sequences=2, tokens_per_sequence=6)

    per_row = sequence_aux_loss(probs, aux_map, valid, 2, TOPK, None)
    whole = sequence_aux_loss(probs, aux_map, valid, 1, TOPK, None)

    torch.testing.assert_close(per_row, _reference_sequence_aux_loss(probs, aux_map, valid, 2))
    torch.testing.assert_close(whole, _reference_sequence_aux_loss(probs, aux_map, valid, 1))
    assert not torch.allclose(per_row, whole)


def test_global_aux_loss_token_weighted_over_ranks_is_the_global_batch_loss() -> None:
    """Each rank's loss uses the global top-k share; the token-weighted mean equals the global batch loss."""
    _, probs, aux_map, valid = _routing_inputs(num_sequences=4, tokens_per_sequence=5)
    halves = [slice(0, 10), slice(10, 20)]
    fraction = aux_map.sum(dim=0) / (TOPK * valid.sum())

    per_rank = [global_aux_loss(probs[half], valid[half], fraction, None) for half in halves]
    weighted = sum(loss * valid[half].sum() for loss, half in zip(per_rank, halves, strict=True)) / valid.sum()
    mean_probs = (probs * valid[:, None]).sum(dim=0) / valid.sum()

    torch.testing.assert_close(weighted, NUM_EXPERTS * (fraction * mean_probs).sum())
    torch.testing.assert_close(global_aux_loss(probs, valid, fraction, None), weighted)


def test_losses_ignore_padding_tokens() -> None:
    logits, probs, aux_map, valid = _routing_inputs(num_sequences=1, tokens_per_sequence=8)
    kept = valid.bool()
    fraction = aux_map.sum(dim=0) / (TOPK * valid.sum())
    garbage = logits.clone()
    garbage[~kept] = 1e4
    garbage_probs = normalized_router_probs(garbage, "softmax")

    torch.testing.assert_close(
        router_z_loss(garbage, valid, None), router_z_loss(logits[kept], torch.ones(int(kept.sum())), None)
    )
    torch.testing.assert_close(
        sequence_aux_loss(garbage_probs, aux_map, valid, 1, TOPK, None),
        sequence_aux_loss(probs[kept], aux_map[kept], torch.ones(int(kept.sum())), 1, TOPK, None),
    )
    torch.testing.assert_close(
        global_aux_loss(garbage_probs, valid, fraction, None),
        global_aux_loss(probs[kept], torch.ones(int(kept.sum())), fraction, None),
    )


def test_z_loss_is_mean_squared_logsumexp_over_valid_tokens() -> None:
    logits, _, _, valid = _routing_inputs(num_sequences=2, tokens_per_sequence=4)
    expected = torch.stack([torch.logsumexp(row, dim=0) ** 2 for row, keep in zip(logits, valid) if keep]).mean()
    torch.testing.assert_close(router_z_loss(logits.bfloat16(), valid, None), expected, rtol=2e-2, atol=0)
    torch.testing.assert_close(router_z_loss(logits, valid, None), expected)
    assert router_z_loss(logits, torch.zeros_like(valid), None).item() == 0.0


def test_topk_indicator_counts_each_selected_expert_once_and_zeroes_padding() -> None:
    indices = torch.tensor([[0, 2], [1, 1], [3, 0]])
    indicator = topk_indicator(indices, 4, torch.tensor([1.0, 1.0, 0.0]))
    expected = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    torch.testing.assert_close(indicator, expected)


def test_topk_relative_margin() -> None:
    sorted_probs = torch.tensor([[0.5, 0.4, 0.1], [0.3, 0.3, 0.3]])
    torch.testing.assert_close(topk_relative_margin(sorted_probs, 2), torch.tensor([0.75, 0.0]))
    # Every expert selected: no competitor, full margin.
    torch.testing.assert_close(topk_relative_margin(sorted_probs[:, :2], 2), torch.ones(2))


def _diagnostics(
    num_sequences: int, tokens_per_sequence: int, *, actual_matches_aux: bool, stride: int = 1
) -> tuple[RouterDiagnostics, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    logits, probs, aux_map, valid = _routing_inputs(num_sequences, tokens_per_sequence, seed=3)
    sorted_probs, aux_indices = probs.topk(TOPK + 1, dim=-1)
    actual = aux_indices[:, :TOPK] if actual_matches_aux else aux_indices[:, 1:]
    diagnostics = routing_diagnostics(
        probs,
        aux_map,
        topk_relative_margin(sorted_probs, TOPK),
        actual,
        logits,
        valid,
        num_sequences,
        None,
        stride,
    )
    return diagnostics, logits, probs, aux_map, valid


def _channel(diagnostics: RouterDiagnostics, name: str) -> float:
    return diagnostics.sums[DIAGNOSTIC_SUM_CHANNELS.index(name)].item()


def test_diagnostic_seq_loss_is_the_sequence_aux_loss_and_decomposes() -> None:
    diagnostics, _, probs, aux_map, valid = _diagnostics(3, 5, actual_matches_aux=True)
    sequences = _channel(diagnostics, "sequences")
    assert sequences == 3

    seq_loss = _channel(diagnostics, "seq_loss") / sequences
    assert seq_loss == pytest.approx(sequence_aux_loss(probs, aux_map, valid, 3, TOPK, None).item(), rel=1e-6)
    # Per sequence, seq_loss - 1 is the coupling E * <A - u, P - u>, which the recorded statistics
    # determine: imbalance_alignment * sqrt(assignment_imbalance * score_imbalance).
    single, *_ = _diagnostics(1, 5, actual_matches_aux=True)
    assert _channel(single, "seq_loss") - 1 == pytest.approx(
        _channel(single, "imbalance_alignment")
        * math.sqrt(_channel(single, "assignment_imbalance") * _channel(single, "score_imbalance")),
        abs=1e-6,
    )
    # Routed experts are the unbiased top-k: full overlap, identical shares.
    assert _channel(diagnostics, "topk_overlap") / sequences == pytest.approx(1.0)
    assert _channel(diagnostics, "aux_actual_tv") == pytest.approx(0.0, abs=1e-6)
    assert _channel(diagnostics, "actual_imbalance") == pytest.approx(_channel(diagnostics, "assignment_imbalance"))
    assert diagnostics.minima[DIAGNOSTIC_MIN_CHANNELS.index("topk_overlap")].item() == pytest.approx(1.0)
    assert _channel(diagnostics, "tokens") == valid.sum().item()
    torch.testing.assert_close(diagnostics.expert_totals[1], aux_map.sum(dim=0))
    torch.testing.assert_close(diagnostics.expert_totals[2], aux_map.sum(dim=0))


def test_diagnostics_measure_routing_that_departs_from_the_unbiased_top_k() -> None:
    diagnostics, logits, probs, _, valid = _diagnostics(2, 6, actual_matches_aux=False)
    sequences = _channel(diagnostics, "sequences")

    # Routed experts are ranks 2..K+1 of the unbiased order: half of each token's slots overlap.
    assert _channel(diagnostics, "topk_overlap") / sequences == pytest.approx(0.5)
    assert _channel(diagnostics, "aux_actual_tv") > 0
    entropy = -(probs * probs.log()).sum(dim=1) / math.log(NUM_EXPERTS)
    assert _channel(diagnostics, "decision_entropy") == pytest.approx((entropy * valid).sum().item(), rel=1e-6)
    assert _channel(diagnostics, "logits_square") == pytest.approx(
        (logits.square().sum(dim=1) * valid).sum().item(), rel=1e-6
    )
    valid_logits = logits[valid.bool()]
    assert diagnostics.maxima[DIAGNOSTIC_MAX_CHANNELS.index("logits")].item() == pytest.approx(
        valid_logits.max().item()
    )
    (samples,) = diagnostics.logits_samples
    torch.testing.assert_close(samples.isnan(), (valid[:, None].expand_as(logits) == 0).flatten())


def test_uniform_routing_has_no_imbalance_and_full_entropy() -> None:
    num_tokens = NUM_EXPERTS * 2
    probs = torch.full((num_tokens, NUM_EXPERTS), 1.0 / NUM_EXPERTS)
    # Each expert is routed equally often.
    indices = torch.arange(num_tokens * TOPK).remainder(NUM_EXPERTS).view(num_tokens, TOPK)
    valid = torch.ones(num_tokens)
    aux_map = topk_indicator(indices, NUM_EXPERTS, valid)
    diagnostics = routing_diagnostics(
        probs, aux_map, torch.zeros(num_tokens), indices, torch.zeros(num_tokens, NUM_EXPERTS), valid, 1, None, 7
    )

    for statistic in ("assignment_imbalance", "score_imbalance", "actual_imbalance"):
        assert _channel(diagnostics, statistic) == pytest.approx(0.0, abs=1e-6), statistic
    for statistic in ("seq_loss", "aux_max_over_mean", "actual_max_over_mean"):
        assert _channel(diagnostics, statistic) == pytest.approx(1.0), statistic
    assert _channel(diagnostics, "imbalance_alignment") == 0.0
    assert _channel(diagnostics, "actual_inactive_fraction") == 0.0
    assert _channel(diagnostics, "decision_entropy") / num_tokens == pytest.approx(1.0)
    (samples,) = diagnostics.logits_samples
    assert samples.numel() == math.ceil(num_tokens * NUM_EXPERTS / 7)


def test_a_sequence_of_padding_is_invisible_to_the_diagnostics() -> None:
    logits, probs, _, valid = _routing_inputs(num_sequences=2, tokens_per_sequence=5)
    valid[:5] = 0
    sorted_probs, indices = probs.topk(TOPK + 1, dim=-1)
    aux_map = topk_indicator(indices[:, :TOPK], NUM_EXPERTS, valid)
    margin = topk_relative_margin(sorted_probs, TOPK)

    padded = routing_diagnostics(probs, aux_map, margin, indices[:, :TOPK], logits, valid, 2, None, 1)
    alone = routing_diagnostics(
        probs[5:], aux_map[5:], margin[5:], indices[5:, :TOPK], logits[5:], valid[5:], 1, None, 1
    )

    assert _channel(padded, "sequences") == 1 and _channel(padded, "tokens") == 5
    torch.testing.assert_close(padded.sums, alone.sums)
    torch.testing.assert_close(padded.maxima, alone.maxima)
    torch.testing.assert_close(padded.minima, alone.minima)
    torch.testing.assert_close(padded.expert_totals, alone.expert_totals)


def test_diagnostics_merge_returns_new_accumulators() -> None:
    first, *_ = _diagnostics(2, 4, actual_matches_aux=True)
    second, *_ = _diagnostics(2, 4, actual_matches_aux=False)
    first_sums = first.sums.clone()

    merged = first.merge(second)

    torch.testing.assert_close(merged.sums, first.sums + second.sums)
    torch.testing.assert_close(merged.maxima, torch.maximum(first.maxima, second.maxima))
    torch.testing.assert_close(merged.minima, torch.minimum(first.minima, second.minima))
    torch.testing.assert_close(merged.expert_totals, first.expert_totals + second.expert_totals)
    assert merged.logits_samples == first.logits_samples + second.logits_samples
    torch.testing.assert_close(first.sums, first_sums)


def _check_context_parallel(rank: int, rendezvous: str) -> None:
    """Two context-parallel ranks hold the two halves of every sequence: results match one rank's full view."""
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        cp_mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("cp",))
        num_sequences, tokens_per_sequence = 3, 8
        logits, _, _, valid = _routing_inputs(num_sequences, tokens_per_sequence, seed=11)
        full_logits = logits.clone().requires_grad_(True)
        full_probs = normalized_router_probs(full_logits, "softmax")
        full_map = topk_indicator(full_probs.detach().topk(TOPK, dim=-1).indices, NUM_EXPERTS, valid)
        fraction = full_map.sum(dim=0) / (TOPK * valid.sum())
        full_total = (
            sequence_aux_loss(full_probs, full_map, valid, num_sequences, TOPK, None)
            + global_aux_loss(full_probs, valid, fraction, None)
            + router_z_loss(full_logits, valid, None)
        )
        (full_gradient,) = torch.autograd.grad(full_total, full_logits)

        # This rank's half of every sequence, tokens of a sequence contiguous.
        half = tokens_per_sequence // 2
        local = torch.cat(
            [
                torch.arange(start + rank * half, start + (rank + 1) * half)
                for start in range(0, 24, tokens_per_sequence)
            ]
        )
        local_logits = logits[local].clone().requires_grad_(True)
        local_probs = normalized_router_probs(local_logits, "softmax")
        local_map = full_map[local]
        local_valid = valid[local]
        sequence = sequence_aux_loss(local_probs, local_map, local_valid, num_sequences, TOPK, cp_mesh)
        global_loss = global_aux_loss(local_probs, local_valid, fraction, cp_mesh)
        z_loss = router_z_loss(local_logits, local_valid, cp_mesh)
        (local_gradient,) = torch.autograd.grad(sequence + global_loss + z_loss, local_logits)

        torch.testing.assert_close(sequence + global_loss + z_loss, full_total.detach())
        # Each rank receives the gradient of the shared loss with respect to its own tokens.
        torch.testing.assert_close(local_gradient, full_gradient[local])

        sorted_probs, indices = full_probs.detach().topk(TOPK + 1, dim=-1)
        margin = topk_relative_margin(sorted_probs, TOPK)
        full = routing_diagnostics(
            full_probs.detach(), full_map, margin, indices[:, :TOPK], logits, valid, num_sequences, None, 1
        )
        sharded = routing_diagnostics(
            local_probs.detach(),
            local_map,
            margin[local],
            indices[local, :TOPK],
            logits[local],
            local_valid,
            num_sequences,
            cp_mesh,
            1,
        )
        # Per-sequence statistics are identical on both ranks and equal the unsharded ones; the
        # "sequences" channel counts each sequence once per context-parallel rank.
        for name in SEQUENCE_STATISTICS:
            index = DIAGNOSTIC_SUM_CHANNELS.index(name)
            torch.testing.assert_close(sharded.sums[index], full.sums[index], msg=name)
        assert sharded.sums[DIAGNOSTIC_SUM_CHANNELS.index("sequences")].item() == num_sequences
    finally:
        dist.destroy_process_group()


def test_context_parallel_losses_and_statistics_match_the_unsharded_sequence(tmp_path: Path) -> None:
    mp.spawn(_check_context_parallel, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True)
