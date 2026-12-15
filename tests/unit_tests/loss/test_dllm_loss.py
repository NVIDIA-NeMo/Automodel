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

"""Tests for dLLM loss functions (MDLMCrossEntropyLoss, DFlashDecayLoss, SCDDLoss)."""

import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components.loss.dllm_loss import (
    BlockDiffusionCrossEntropyLoss,
    DFlashDecayLoss,
    DLLMLossOutput,
    HybridDiffusionLLMLoss,
    MDLMCrossEntropyLoss,
    SCDDLoss,
    _compute_per_token_nll,
    scdd_schedule,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

B, L, V = 2, 8, 32  # batch, seq_len, vocab


@pytest.fixture
def dummy_inputs():
    """Create minimal inputs shared across tests."""
    torch.manual_seed(42)
    logits = torch.randn(B, L, V)
    target_ids = torch.randint(0, V, (B, L))
    # Supervised positions: first 6 of 8
    loss_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]] * B)
    # Corrupted positions: subset of supervised
    noise_mask = torch.tensor([[0, 1, 0, 1, 1, 0, 0, 0]] * B).bool()
    p_mask = torch.full((B, L), 0.5)
    return logits, target_ids, noise_mask, p_mask, loss_mask


# ---------------------------------------------------------------------------
# MDLMCrossEntropyLoss
# ---------------------------------------------------------------------------


class TestMDLMCrossEntropyLoss:
    def test_zero_loss_when_no_noise(self, dummy_inputs):
        """If nothing is corrupted, loss should be zero."""
        logits, target_ids, _, p_mask, loss_mask = dummy_inputs
        noise_mask = torch.zeros(B, L, dtype=torch.bool)
        loss_fn = MDLMCrossEntropyLoss()
        result = loss_fn(logits, target_ids, noise_mask, p_mask, loss_mask)
        assert result.total_loss.item() == 0.0

    def test_normalization_by_num_diffusion_tokens(self, dummy_inputs):
        logits, target_ids, noise_mask, p_mask, loss_mask = dummy_inputs
        loss_fn = MDLMCrossEntropyLoss()
        result_unnorm = loss_fn(logits, target_ids, noise_mask, p_mask, loss_mask)
        result_norm = loss_fn(logits, target_ids, noise_mask, p_mask, loss_mask, num_diffusion_tokens=10)
        # Normalized loss should be unnormalized / 10
        assert torch.allclose(result_norm.total_loss, result_unnorm.total_loss / 10, atol=1e-5)

    def test_numerical_correctness_against_reference(self):
        """Verify loss matches hand-computed reference: sum(CE * mask * 1/p_mask) / N.

        Reference formula (from dllm/core/trainers/mdlm.py):
            loss = sum_{i in masked} CE_i * (1/t) / sum(maskable)
        where t = p_mask (the corruption probability).
        """
        torch.manual_seed(123)
        B_test, L_test, V_test = 2, 4, 8
        logits = torch.randn(B_test, L_test, V_test)
        target_ids = torch.randint(0, V_test, (B_test, L_test))
        loss_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
        noise_mask = torch.tensor([[True, False, True, False], [False, True, False, False]])
        p_mask = torch.tensor([[0.4, 0.4, 0.4, 0.4], [0.6, 0.6, 0.6, 0.6]])

        # Hand-compute reference
        ce = F.cross_entropy(logits.reshape(-1, V_test), target_ids.reshape(-1), reduction="none").reshape(
            B_test, L_test
        )
        mask = noise_mask & loss_mask.bool()
        weighted = ce * mask.float() * (1.0 / p_mask)
        num_supervised = loss_mask.sum().item()
        expected = weighted.sum() / num_supervised

        loss_fn = MDLMCrossEntropyLoss()
        result = loss_fn(logits, target_ids, noise_mask, p_mask, loss_mask, num_diffusion_tokens=int(num_supervised))
        assert torch.allclose(result.total_loss, expected, atol=1e-5)

    def test_loss_only_at_corrupted_supervised_positions(self):
        """Loss should be zero for positions that are corrupted but NOT supervised,
        and for positions that are supervised but NOT corrupted."""
        torch.manual_seed(99)
        logits = torch.randn(1, 6, 16)
        target_ids = torch.randint(0, 16, (1, 6))
        # Only position 2 is both corrupted AND supervised
        loss_mask = torch.tensor([[1, 1, 1, 0, 0, 0]])
        noise_mask = torch.tensor([[False, False, True, True, False, False]])
        p_mask = torch.full((1, 6), 0.5)

        loss_fn = MDLMCrossEntropyLoss()
        result = loss_fn(logits, target_ids, noise_mask, p_mask, loss_mask)

        # Compute expected: only position 2 contributes
        ce = F.cross_entropy(logits.reshape(-1, 16), target_ids.reshape(-1), reduction="none").reshape(1, 6)
        expected = ce[0, 2] * (1.0 / 0.5)
        assert torch.allclose(result.total_loss, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# HybridDiffusionLLMLoss
# ---------------------------------------------------------------------------


class TestHybridDiffusionLLMLoss:
    def test_diffusion_only_when_no_causal_logits(self, dummy_inputs):
        """Without causal logits, total_loss == alpha * dllm_loss (no AR term)."""
        logits, target_ids, noise_mask, p_mask, loss_mask = dummy_inputs
        loss_fn = HybridDiffusionLLMLoss(alpha=0.3)
        result = loss_fn(logits, target_ids, noise_mask, p_mask, loss_mask)
        assert torch.allclose(result.total_loss, result.dllm_loss, atol=1e-6)

    def test_ar_component_increases_total_loss(self, dummy_inputs):
        """When causal logits are present, total_loss > alpha * dllm_loss."""
        logits, target_ids, noise_mask, p_mask, loss_mask = dummy_inputs
        causal_logits = torch.randn(B, L, V)
        combined_logits = torch.cat([logits, causal_logits], dim=1)  # [B, 2L, V]
        loss_fn = HybridDiffusionLLMLoss(alpha=0.3)
        result = loss_fn(
            combined_logits,
            target_ids,
            noise_mask,
            p_mask,
            loss_mask,
            loss_mask_ar=loss_mask,
        )
        assert result.total_loss.item() > result.dllm_loss.item()

    def test_alpha_scales_diffusion_loss(self, dummy_inputs):
        logits, target_ids, noise_mask, p_mask, loss_mask = dummy_inputs
        result_a03 = HybridDiffusionLLMLoss(alpha=0.3)(logits, target_ids, noise_mask, p_mask, loss_mask)
        result_a10 = HybridDiffusionLLMLoss(alpha=1.0)(logits, target_ids, noise_mask, p_mask, loss_mask)
        ratio = result_a03.total_loss.item() / result_a10.total_loss.item()
        assert abs(ratio - 0.3) < 1e-5

    def test_zero_dllm_loss_when_no_noise(self, dummy_inputs):
        logits, target_ids, _, p_mask, loss_mask = dummy_inputs
        noise_mask = torch.zeros(B, L, dtype=torch.bool)
        loss_fn = HybridDiffusionLLMLoss(alpha=0.3)
        result = loss_fn(logits, target_ids, noise_mask, p_mask, loss_mask)
        assert result.dllm_loss.item() == 0.0

    def test_normalization_by_num_diffusion_tokens(self, dummy_inputs):
        logits, target_ids, noise_mask, p_mask, loss_mask = dummy_inputs
        loss_fn = HybridDiffusionLLMLoss(alpha=1.0)
        result_unnorm = loss_fn(logits, target_ids, noise_mask, p_mask, loss_mask)
        result_norm = loss_fn(logits, target_ids, noise_mask, p_mask, loss_mask, num_diffusion_tokens=10)
        assert torch.allclose(result_norm.total_loss, result_unnorm.total_loss / 10, atol=1e-5)

    def test_ar_normalization(self, dummy_inputs):
        """AR loss should be normalized by num_ar_tokens."""
        logits, target_ids, noise_mask, p_mask, loss_mask = dummy_inputs
        causal_logits = torch.randn(B, L, V)
        combined_logits = torch.cat([logits, causal_logits], dim=1)
        loss_fn = HybridDiffusionLLMLoss(alpha=0.3)
        result_unnorm = loss_fn(
            combined_logits,
            target_ids,
            noise_mask,
            p_mask,
            loss_mask,
            loss_mask_ar=loss_mask,
        )
        result_norm = loss_fn(
            combined_logits,
            target_ids,
            noise_mask,
            p_mask,
            loss_mask,
            loss_mask_ar=loss_mask,
            num_diffusion_tokens=10,
            num_ar_tokens=10,
        )
        assert torch.allclose(result_norm.total_loss, result_unnorm.total_loss / 10, atol=1e-5)

    def test_separate_causal_logits_path_matches_concat(self, dummy_inputs):
        """Passing causal_logits separately should produce the same result as the concat layout."""
        logits, target_ids, noise_mask, p_mask, loss_mask = dummy_inputs
        causal_logits = torch.randn(B, L, V)
        combined_logits = torch.cat([logits, causal_logits], dim=1)
        loss_fn = HybridDiffusionLLMLoss(alpha=0.3)
        result_concat = loss_fn(
            combined_logits,
            target_ids,
            noise_mask,
            p_mask,
            loss_mask,
            loss_mask_ar=loss_mask,
        )
        result_separate = loss_fn(
            logits,
            target_ids,
            noise_mask,
            p_mask,
            loss_mask,
            loss_mask_ar=loss_mask,
            causal_logits=causal_logits,
        )
        assert torch.allclose(result_concat.total_loss, result_separate.total_loss, atol=1e-5)


# ---------------------------------------------------------------------------
# _compute_per_token_nll helper
# ---------------------------------------------------------------------------


class TestComputePerTokenNLL:
    def test_plain_tensor_matches_ce(self):
        """Plain tensor path should match F.cross_entropy(reduction='none')."""
        torch.manual_seed(42)
        logits = torch.randn(2, 8, 32)
        targets = torch.randint(0, 32, (2, 8))
        nll = _compute_per_token_nll(logits, targets)
        ref = F.cross_entropy(logits.reshape(-1, 32), targets.reshape(-1), reduction="none").reshape(2, 8)
        assert torch.allclose(nll, ref)


# ---------------------------------------------------------------------------
# DFlashDecayLoss
# ---------------------------------------------------------------------------

B_D, N_D, K_D, V_D = 2, 5, 3, 32  # batch, blocks, block_size-1 (predicted per block), vocab


@pytest.fixture
def dflash_inputs():
    torch.manual_seed(7)
    logits = torch.randn(B_D, N_D, K_D, V_D)
    target_ids = torch.randint(0, V_D, (B_D, N_D, K_D))
    block_mask = torch.ones(B_D, N_D, K_D)
    return logits, target_ids, block_mask


class TestDFlashDecayLoss:
    def test_zero_loss_when_mask_all_zero(self, dflash_inputs):
        logits, target_ids, _ = dflash_inputs
        block_mask = torch.zeros(B_D, N_D, K_D)
        loss_fn = DFlashDecayLoss(loss_gamma=7.0)
        result = loss_fn(logits, target_ids, block_mask)
        assert result.total_loss.item() == 0.0

    def test_normalization_by_num_tokens(self, dflash_inputs):
        logits, target_ids, block_mask = dflash_inputs
        loss_fn = DFlashDecayLoss(loss_gamma=7.0)
        result_unnorm = loss_fn(logits, target_ids, block_mask)
        result_norm = loss_fn(logits, target_ids, block_mask, num_tokens=10)
        assert torch.allclose(result_norm.total_loss, result_unnorm.total_loss / 10, atol=1e-5)

    def test_decay_weights_decrease_monotonically(self):
        """Within a block, the first predicted position weighs more than the last."""
        torch.manual_seed(0)
        B, N, K, V = 1, 1, 8, 16
        logits = torch.zeros(B, N, K, V)  # uniform CE so only weights differ
        target_ids = torch.zeros(B, N, K, dtype=torch.long)
        loss_fn = DFlashDecayLoss(loss_gamma=2.0)

        mask_first = torch.zeros(B, N, K)
        mask_first[:, :, 0] = 1.0
        loss_first = loss_fn(logits, target_ids, mask_first).total_loss

        mask_last = torch.zeros(B, N, K)
        mask_last[:, :, -1] = 1.0
        loss_last = loss_fn(logits, target_ids, mask_last).total_loss

        assert loss_first > loss_last

    def test_decay_resets_per_block(self):
        """The [B, n, k] contract makes the reset structural: offset 0 of every
        block gets weight 1, and the same decay curve repeats in each block."""
        B, N, K, V, gamma = 1, 2, 3, 8, 2.0
        logits = torch.zeros(B, N, K, V)  # uniform CE -> only weights differ
        target_ids = torch.zeros(B, N, K, dtype=torch.long)
        loss_fn = DFlashDecayLoss(loss_gamma=gamma)

        def masked_loss(block_idx, offset):
            m = torch.zeros(B, N, K)
            m[0, block_idx, offset] = 1.0
            return loss_fn(logits, target_ids, m).total_loss

        # Offset 0 resets to weight 1 in every block -> identical loss across blocks.
        assert torch.isclose(masked_loss(0, 0), masked_loss(1, 0))
        # The decay curve is identical in each block (same offset -> same weight).
        assert torch.isclose(masked_loss(0, K - 1), masked_loss(1, K - 1))
        # Within a block, weight decays with offset.
        assert masked_loss(1, 0) > masked_loss(1, K - 1)

    def test_gamma_controls_decay_rate(self):
        """Larger gamma -> slower decay -> different total loss than small gamma."""
        torch.manual_seed(2)
        N, K, V = 1, 10, 16
        logits = torch.randn(1, N, K, V)
        target_ids = torch.randint(0, V, (1, N, K))
        block_mask = torch.ones(1, N, K)

        loss_fast = DFlashDecayLoss(loss_gamma=1.0)(logits, target_ids, block_mask).total_loss
        loss_slow = DFlashDecayLoss(loss_gamma=100.0)(logits, target_ids, block_mask).total_loss

        assert not torch.allclose(loss_fast, loss_slow, atol=1e-3)

    def test_invalid_loss_type_raises(self):
        with pytest.raises(ValueError, match="loss_type must be"):
            DFlashDecayLoss(loss_type="bogus")

    def test_invalid_dpace_alpha_raises(self):
        with pytest.raises(ValueError, match="dpace_alpha must be"):
            DFlashDecayLoss(loss_type="dpace", dpace_alpha=1.5)

    @pytest.mark.parametrize(
        "loss_type",
        ["dpace", "dpace-cumulative-confidence-only", "dpace-continuation-value-only"],
    )
    def test_dpace_matches_reference_with_block_reset(self, loss_type):
        torch.manual_seed(13)
        bsz, n, k, vocab = 2, 3, 4, 17
        logits = torch.randn(bsz, n, k, vocab)
        target_ids = torch.randint(0, vocab, (bsz, n, k))
        mask = (torch.rand(bsz, n, k) > 0.25).float()
        alpha = 0.35

        token_nll = F.cross_entropy(
            logits.reshape(-1, vocab),
            target_ids.reshape(-1),
            reduction="none",
        ).view(bsz, n, k)
        prob = torch.exp(-token_nll)
        smooth = torch.where(mask > 0, (1.0 - alpha) * prob + alpha, torch.ones_like(prob))
        prefix = torch.cumprod(smooth, dim=-1)  # resets per block: cumprod over k
        suffix = torch.flip(torch.cumsum(torch.flip(prefix * mask, dims=[-1]), dim=-1), dims=[-1])
        if loss_type == "dpace-cumulative-confidence-only":
            ref_weight = prefix
        elif loss_type == "dpace-continuation-value-only":
            ref_weight = suffix / prefix
        else:
            ref_weight = suffix
        # normalize="mean" => a per-sequence weighted sum over a data-independent
        # denominator: the batch size times the (config-fixed) block count. Dividing
        # by the D-PACE weight sum instead would cancel the weight magnitudes the
        # objective encodes (and bias the DP gradient average).
        expected = (token_nll * mask * ref_weight).sum() / float(bsz * n)

        details = DFlashDecayLoss(loss_type=loss_type, dpace_alpha=alpha, normalize="mean").forward_with_token_nll(
            logits, target_ids, mask
        )
        out = details.output

        assert torch.isclose(expected, out.total_loss, atol=1e-6)
        assert details.denominator.item() == float(bsz * n)

    def test_dpace_mean_divides_by_batch_and_blocks_not_weight_sum(self):
        """``normalize="mean"`` normalizes D-PACE over a data-independent denominator.

        The D-PACE weights carry the objective's signal, so a weight-sum denominator
        would cancel it; it is also data-dependent, hence different on every DP rank,
        which would bias the gradient average (that stays exact only when every rank
        divides by the same constant). ``batch * blocks`` is constant across ranks and
        keeps the loss on the same scale as the ``"dflash"`` weighted mean, so the two
        ``loss_type`` values train at the same learning rate.
        """
        torch.manual_seed(21)
        bsz, n, k, vocab = 2, 3, 4, 17
        logits = torch.randn(bsz, n, k, vocab)
        target_ids = torch.randint(0, vocab, (bsz, n, k))
        mask = (torch.rand(bsz, n, k) > 0.25).float()
        alpha = 0.35

        token_nll = F.cross_entropy(logits.reshape(-1, vocab), target_ids.reshape(-1), reduction="none").view(bsz, n, k)
        prob = torch.exp(-token_nll)
        smooth = torch.where(mask > 0, (1.0 - alpha) * prob + alpha, torch.ones_like(prob))
        prefix = torch.cumprod(smooth, dim=-1)
        weight = torch.flip(torch.cumsum(torch.flip(prefix * mask, dims=[-1]), dim=-1), dims=[-1])

        weighted_sum = (token_nll * mask * weight).sum()
        batch_block_loss = weighted_sum / float(bsz * n)
        weight_sum_loss = weighted_sum / ((mask * weight).sum() + 1e-6)

        details = DFlashDecayLoss(loss_type="dpace", dpace_alpha=alpha, normalize="mean").forward_with_token_nll(
            logits, target_ids, mask
        )
        out = details.output

        assert torch.isclose(out.total_loss, batch_block_loss, atol=1e-6)
        assert not torch.isclose(out.total_loss, weight_sum_loss, atol=1e-6)
        assert details.denominator.item() == float(bsz * n)

    def test_dpace_continuation_ratio_survives_alpha_zero(self):
        """At ``dpace_alpha=0`` the prefix is a bare confidence product that underflows.

        Over a 16-token block that is 15 factors, so a low-confidence draft drives the
        float32 product to zero well before the block ends. The suffix/prefix ratio is
        still perfectly well defined there, so it is taken in log space; computing it
        as a division loses it entirely once both operands flush to zero.
        """
        bsz, n, k = 1, 1, 15
        token_nll = torch.full((bsz, n, k), 14.0)  # ~8e-7 confidence per position
        mask = torch.ones(bsz, n, k)

        weights = DFlashDecayLoss(loss_type="dpace-continuation-value-only", dpace_alpha=0.0)._dpace_weight(
            token_nll, mask, mask > 0
        )

        prob64 = torch.exp(-token_nll.double())
        prefix64 = torch.cumprod(prob64, dim=-1)
        suffix64 = torch.flip(torch.cumsum(torch.flip(prefix64, dims=[-1]), dim=-1), dims=[-1])
        expected = (suffix64 / prefix64).float()

        # The float32 product is gone, so the naive division cannot recover the ratio.
        assert torch.cumprod(prob64.float(), dim=-1)[0, 0, -1].item() == 0.0
        assert torch.isfinite(weights).all()
        assert (weights > 0.5).all()  # the collapsed 0/tiny path would return zeros
        assert torch.allclose(weights, expected, rtol=1e-5)

    @pytest.mark.parametrize("alpha", [0.0, 1.0])
    def test_dpace_alpha_bounds_produce_finite_loss(self, alpha):
        """Both ends of the validated ``dpace_alpha`` range must stay finite."""
        torch.manual_seed(25)
        bsz, n, k, vocab = 2, 3, 15, 17
        logits = torch.randn(bsz, n, k, vocab) * 8.0  # confident and often wrong
        target_ids = torch.randint(0, vocab, (bsz, n, k))
        mask = (torch.rand(bsz, n, k) > 0.25).float()

        for loss_type in ("dpace", "dpace-cumulative-confidence-only", "dpace-continuation-value-only"):
            out = DFlashDecayLoss(loss_type=loss_type, dpace_alpha=alpha, normalize="mean")(logits, target_ids, mask)
            assert torch.isfinite(out.total_loss), f"{loss_type} at alpha={alpha}"

    def test_dpace_mean_denominator_is_independent_of_the_data(self):
        """The denominator must not move with the mask, or DP ranks disagree on it.

        ``batch * blocks`` comes from the tensor shape, which is fixed by
        ``num_anchors`` in the config -- identical on every rank and every step,
        unlike the number of unmasked positions.
        """
        torch.manual_seed(22)
        bsz, n, k, vocab = 2, 3, 4, 17
        logits = torch.randn(bsz, n, k, vocab)
        target_ids = torch.randint(0, vocab, (bsz, n, k))
        loss_fn = DFlashDecayLoss(loss_type="dpace", dpace_alpha=0.35, normalize="mean")

        full = loss_fn.forward_with_token_nll(logits, target_ids, torch.ones(bsz, n, k))
        sparse = loss_fn.forward_with_token_nll(logits, target_ids, (torch.rand(bsz, n, k) > 0.5).float())

        assert full.denominator.item() == sparse.denominator.item() == float(bsz * n)

    def test_dpace_scale_is_comparable_to_dflash(self):
        """Flipping ``loss_type`` must not move the loss by orders of magnitude.

        Both variants weight the same per-token NLLs by O(1) weights over the same
        denominator, so the ratio stays within a small factor -- the property that
        lets one config and one ``optimizer.lr`` cover both.
        """
        torch.manual_seed(23)
        bsz, n, k, vocab = 2, 8, 15, 17
        logits = torch.randn(bsz, n, k, vocab)
        target_ids = torch.randint(0, vocab, (bsz, n, k))
        block_mask = torch.ones(bsz, n, k)

        dflash = DFlashDecayLoss(loss_gamma=7.0, normalize="mean")(logits, target_ids, block_mask).total_loss
        dpace = DFlashDecayLoss(loss_type="dpace", dpace_alpha=0.5, normalize="mean")(
            logits, target_ids, block_mask
        ).total_loss

        assert 0.1 < (dpace / dflash).item() < 100.0

    def test_dpace_honors_num_tokens_not_batch_size(self):
        """D-PACE must normalize by the global ``num_tokens`` (the default
        ``normalize="tokens"``), like dflash — not the local batch size — so
        ``loss_type`` stays orthogonal to the normalization denominator."""
        torch.manual_seed(7)
        bsz, n, k, vocab = 2, 3, 4, 17
        logits = torch.randn(bsz, n, k, vocab)
        target_ids = torch.randint(0, vocab, (bsz, n, k))
        block_mask = torch.ones(bsz, n, k)
        loss_fn = DFlashDecayLoss(loss_type="dpace", dpace_alpha=0.5)  # normalize="tokens"

        num_tokens = 37
        scaled = loss_fn.forward_with_token_nll(logits, target_ids, block_mask, num_tokens=num_tokens)
        raw = loss_fn(logits, target_ids, block_mask, num_tokens=None).total_loss
        # Dividing by num_tokens (not bsz=2) scales the summed loss by 1/num_tokens.
        assert torch.isclose(scaled.output.total_loss * num_tokens, raw, atol=1e-5)
        assert scaled.denominator.item() == float(num_tokens)

    def test_dpace_alpha_changes_loss(self, dflash_inputs):
        logits, target_ids, block_mask = dflash_inputs

        low_alpha = DFlashDecayLoss(loss_type="dpace", dpace_alpha=0.1)(logits, target_ids, block_mask).total_loss
        high_alpha = DFlashDecayLoss(loss_type="dpace", dpace_alpha=0.9)(logits, target_ids, block_mask).total_loss

        assert not torch.allclose(low_alpha, high_alpha, atol=1e-4)

    def test_output_keeps_four_field_contract(self, dflash_inputs):
        logits, target_ids, block_mask = dflash_inputs

        output = DFlashDecayLoss()(logits, target_ids, block_mask)

        assert len(output) == 4

    @pytest.mark.parametrize("loss_type", ["dflash", "dpace"])
    def test_flattened_forward_matches_block_layout(self, dflash_inputs, loss_type):
        logits, target_ids, block_mask = dflash_inputs
        loss_fn = DFlashDecayLoss(loss_type=loss_type, dpace_alpha=0.35, normalize="mean")

        block_output = loss_fn(logits, target_ids, block_mask)
        flat_output = loss_fn(
            logits.flatten(1, 2),
            target_ids.flatten(1, 2),
            block_mask.flatten(1, 2),
            None,
            K_D + 1,
        )

        torch.testing.assert_close(flat_output.total_loss, block_output.total_loss)
        torch.testing.assert_close(flat_output.draft_correct_per_pos, block_output.draft_correct_per_pos)
        torch.testing.assert_close(flat_output.draft_count_per_pos, block_output.draft_count_per_pos)

    @pytest.mark.parametrize("loss_type", ["dflash", "dpace"])
    def test_flattened_fused_matches_block_layout(self, loss_type):
        torch.manual_seed(31)
        hidden = torch.randn(B_D, N_D, K_D, 7)
        weight = torch.randn(V_D, 7)
        target_ids = torch.randint(0, V_D, (B_D, N_D, K_D))
        block_mask = (torch.rand(B_D, N_D, K_D) > 0.25).float()
        loss_fn = DFlashDecayLoss(loss_type=loss_type, dpace_alpha=0.35, normalize="mean", chunk_size=5)

        block_output = loss_fn.forward_fused(hidden, weight, target_ids, block_mask)
        flat_output = loss_fn.forward_fused(
            hidden.flatten(1, 2),
            weight,
            target_ids.flatten(1, 2),
            block_mask.flatten(1, 2),
            None,
            K_D + 1,
        )

        torch.testing.assert_close(flat_output.total_loss, block_output.total_loss)

    def test_details_report_dflash_denominators(self, dflash_inputs):
        """Details expose the exact scalar used by either normalization mode."""
        logits, target_ids, block_mask = dflash_inputs
        tokens = DFlashDecayLoss(loss_gamma=7.0).forward_with_token_nll(logits, target_ids, block_mask, num_tokens=13)
        assert tokens.denominator.item() == 13.0

        mean = DFlashDecayLoss(loss_gamma=7.0, normalize="mean").forward_with_token_nll(logits, target_ids, block_mask)
        expected_denom = (torch.exp(-torch.arange(K_D, dtype=torch.float) / 7.0).view(1, 1, K_D) * block_mask).sum()
        assert torch.isclose(mean.denominator, expected_denom + 1e-6, atol=1e-4)


class TestDFlashDecayLossWeightedMean:
    """``position_weights`` / ``weighted_mean`` let a second objective over the same
    fixed-anchor block layout (DFlash 2's candidate-selector CE) share this loss's
    exact position weighting instead of re-deriving it."""

    def test_position_weights_matches_the_dflash_decay_curve(self, dflash_inputs):
        logits, target_ids, block_mask = dflash_inputs
        token_nll = F.cross_entropy(logits.reshape(-1, V_D), target_ids.reshape(-1), reduction="none").view(
            B_D, N_D, K_D
        )

        weights = DFlashDecayLoss(loss_gamma=7.0).position_weights(token_nll, block_mask)

        expected = torch.exp(-torch.arange(K_D, dtype=torch.float) / 7.0).view(1, 1, K_D) * block_mask
        assert torch.allclose(weights, expected)

    def test_position_weights_matches_dpace(self, dflash_inputs):
        logits, target_ids, block_mask = dflash_inputs
        token_nll = F.cross_entropy(logits.reshape(-1, V_D), target_ids.reshape(-1), reduction="none").view(
            B_D, N_D, K_D
        )
        loss_fn = DFlashDecayLoss(loss_type="dpace", dpace_alpha=0.35)

        weights = loss_fn.position_weights(token_nll, block_mask)

        expected = block_mask * loss_fn._dpace_weight(token_nll, block_mask, block_mask > 0)
        assert torch.allclose(weights, expected)

    @pytest.mark.parametrize("loss_type", ["dflash", "dpace"])
    def test_weighted_mean_reproduces_forward_for_the_same_values(self, dflash_inputs, loss_type):
        """Feeding ``forward``'s own ``token_nll`` back through ``weighted_mean`` as
        both the weighted value and the weight source must reproduce ``forward``'s
        ``total_loss`` exactly: this is exactly how a caller with its own per-position
        loss (DFlash 2's selector CE) is meant to reuse the schedule."""
        logits, target_ids, block_mask = dflash_inputs
        loss_fn = DFlashDecayLoss(loss_type=loss_type, loss_gamma=7.0, dpace_alpha=0.35, normalize="mean")
        token_nll = F.cross_entropy(logits.reshape(-1, V_D), target_ids.reshape(-1), reduction="none").view(
            B_D, N_D, K_D
        )

        expected = loss_fn(logits, target_ids, block_mask).total_loss
        actual = loss_fn.weighted_mean(token_nll, token_nll, block_mask)[0]

        assert torch.isclose(actual, expected, atol=1e-6)

    def test_weighted_mean_weights_by_one_tensor_and_reduces_another(self, dflash_inputs):
        """The weight source and the reduced value are independent tensors -- DFlash
        2 weights the selector CE by the *backbone's* confidence, not its own."""
        _, _, block_mask = dflash_inputs
        torch.manual_seed(7)
        weight_source = torch.rand(B_D, N_D, K_D)  # stands in for the backbone's NLL
        values = torch.rand(B_D, N_D, K_D)  # stands in for the selector's own CE
        loss_fn = DFlashDecayLoss(loss_type="dpace", dpace_alpha=0.35, normalize="mean")

        actual = loss_fn.weighted_mean(values, weight_source, block_mask)[0]

        weights = loss_fn.position_weights(weight_source, block_mask)
        expected = (values * weights).sum() / float(B_D * N_D)
        assert torch.isclose(actual, expected, atol=1e-6)

    def test_weighted_mean_dpace_denominator_is_batch_times_blocks(self, dflash_inputs):
        """Matches ``forward``'s D-PACE ``normalize="mean"`` denominator (batch *
        blocks, not the weight sum) so a caller sharing the schedule also shares the
        learning-rate scale across ``loss_type`` values."""
        logits, target_ids, block_mask = dflash_inputs
        loss_fn = DFlashDecayLoss(loss_type="dpace", dpace_alpha=0.35, normalize="mean")
        token_nll = F.cross_entropy(logits.reshape(-1, V_D), target_ids.reshape(-1), reduction="none").view(
            B_D, N_D, K_D
        )

        weights = loss_fn.position_weights(token_nll, block_mask)
        expected = (token_nll * weights).sum() / float(B_D * N_D)
        actual = loss_fn.weighted_mean(token_nll, token_nll, block_mask)[0]

        assert torch.isclose(actual, expected, atol=1e-6)
        assert not torch.isclose(actual, (token_nll * weights).sum() / (weights.sum() + 1e-6), atol=1e-6)

    def test_total_blocks_fixes_the_dpace_mean_denominators_rank_dependence(self):
        """Reproduces the reported DDP-partition-dependence and its fix in one place:
        two batches with the same batch size but a different sampled-block count
        (``n_blocks`` -- e.g. one rank's micro-batch had fewer valid anchors than
        another's) get different D-PACE ``normalize="mean"`` denominators when
        ``total_blocks`` (the trainer's *configured* sampling budget, e.g.
        ``num_anchors``) is not supplied, and the same denominator once it is."""
        loss_fn = DFlashDecayLoss(loss_type="dpace", dpace_alpha=0.35, normalize="mean")
        weights_few = loss_fn.position_weights(torch.rand(2, 1, K_D), torch.ones(2, 1, K_D))  # n_blocks=1
        weights_many = loss_fn.position_weights(torch.rand(2, 4, K_D), torch.ones(2, 4, K_D))  # n_blocks=4

        assert not torch.isclose(
            loss_fn._mean_denominator(weights_few, bsz=2, n_blocks=1),
            loss_fn._mean_denominator(weights_many, bsz=2, n_blocks=4),
        )

        denom_few = loss_fn._mean_denominator(weights_few, bsz=2, n_blocks=1, total_blocks=4)
        denom_many = loss_fn._mean_denominator(weights_many, bsz=2, n_blocks=4, total_blocks=4)
        assert torch.isclose(denom_few, denom_many)
        assert denom_few.item() == float(2 * 4)

    def test_mean_denominator_is_fp32_even_under_bf16_weights(self):
        """``weights`` carries ``token_nll``'s dtype and the unfused path does not
        upcast it, so building this integer-valued denominator from a bf16 tensor
        would round it (1022 -> 1024.0 in bf16), disagreeing with the fp32 fused
        path for identical inputs and skewing the whole D-PACE loss and gradient."""
        loss_fn = DFlashDecayLoss(loss_type="dpace", dpace_alpha=0.35, normalize="mean")
        weights = torch.ones(2, 1, K_D, dtype=torch.bfloat16)

        denom = loss_fn._mean_denominator(weights, bsz=2, n_blocks=1, total_blocks=511)

        assert denom.dtype == torch.float32
        assert denom.item() == 1022.0

    def test_total_blocks_does_not_change_the_dflash_denominator(self, dflash_inputs):
        """``total_blocks`` is a D-PACE-only knob: fixed decay's denominator is
        already the (data-dependent, but not partition-sensitive in the reported
        way) weight sum, and must ignore it."""
        logits, target_ids, block_mask = dflash_inputs
        loss_fn = DFlashDecayLoss(loss_gamma=7.0, normalize="mean")

        without = loss_fn.forward_with_token_nll(logits, target_ids, block_mask, total_blocks=None)
        with_it = loss_fn.forward_with_token_nll(logits, target_ids, block_mask, total_blocks=999)

        torch.testing.assert_close(without.output.total_loss, with_it.output.total_loss)
        torch.testing.assert_close(without.denominator, with_it.denominator)

    def test_value_mask_narrows_the_reduction_without_perturbing_the_schedule(self):
        """Reproduces the reported selector-masking bug and its fix.

        For per-position confidences ``[0.5, 0.5, 0.5]`` and ``dpace_alpha=0.5``,
        the D-PACE weights built from a fully-valid mask are
        ``[1.734375, 0.984375, 0.421875]`` (hand-derived from Eq. in
        ``_dpace_weight``: ``smooth=0.75`` everywhere, ``prefix`` the running
        product, ``suffix`` its reversed cumulative sum). Narrowing the schedule
        mask itself to ``has_target=[0, 1, 1]`` (i.e. feeding it as ``block_mask``)
        corrupts positions 1 and 2's weights too, not only position 0's --
        ``value_mask`` must instead reproduce the *unperturbed* schedule with only
        position 0 zeroed: ``[0, 0.984375, 0.421875]``.
        """
        bsz, n_blocks = 2, 3
        nll = -torch.log(torch.tensor([0.5, 0.5, 0.5])).expand(bsz, n_blocks, 3)
        full_mask = torch.ones(bsz, n_blocks, 3)
        has_target = torch.tensor([0.0, 1.0, 1.0]).expand(bsz, n_blocks, 3)
        loss_fn = DFlashDecayLoss(loss_type="dpace", dpace_alpha=0.5)

        corrupted = loss_fn.position_weights(nll, full_mask * has_target)
        fixed = loss_fn.position_weights(nll, full_mask) * has_target

        torch.testing.assert_close(corrupted, torch.tensor([0.0, 1.3125, 0.5625]).expand(bsz, n_blocks, 3))
        torch.testing.assert_close(fixed, torch.tensor([0.0, 0.984375, 0.421875]).expand(bsz, n_blocks, 3))

        values = torch.ones(bsz, n_blocks, 3)
        via_weighted_mean = loss_fn.weighted_mean(values, nll, full_mask, value_mask=full_mask * has_target)[0]
        torch.testing.assert_close(via_weighted_mean, (values * fixed).sum() / float(bsz * n_blocks))


class TestDFlashDraftAccuracy:
    """Per-position draft top-1 accuracy (correct, count) sums.

    The loss returns per-rank raw (correct, count) sums per block offset;
    the recipe SUM-allreduces both and divides post-reduction, so the
    reduction works for arbitrary per-rank token distributions without
    smuggling a per-rank denominator into the numerator.
    """

    def test_returns_per_offset_counts(self, dflash_inputs):
        """The [B, n, k] contract always yields per-offset counts of shape [k]."""
        logits, target_ids, block_mask = dflash_inputs
        result = DFlashDecayLoss(loss_gamma=7.0)(logits, target_ids, block_mask)
        assert result.draft_correct_per_pos.shape == (K_D,)
        assert result.draft_count_per_pos.shape == (K_D,)

    def test_perfect_predictions_give_full_counts(self):
        """argmax == target everywhere -> per-pos correct equals per-pos count."""
        B, N, K, V = 2, 3, 4, 8
        target_ids = torch.randint(0, V, (B, N, K))
        logits = torch.full((B, N, K, V), -10.0)
        logits.scatter_(3, target_ids.unsqueeze(-1), 10.0)  # peak at the target
        block_mask = torch.ones(B, N, K)
        result = DFlashDecayLoss(loss_gamma=7.0)(logits, target_ids, block_mask)
        assert result.draft_correct_per_pos.shape == (K,)
        assert torch.equal(result.draft_correct_per_pos, result.draft_count_per_pos)
        # Each of the K offsets has B * N valid positions.
        assert torch.all(result.draft_count_per_pos == B * N)

    def test_counts_exclude_masked_positions(self):
        """Positions with block_mask=0 must not contribute to correct OR count."""
        B, N, K, V = 1, 1, 4, 8
        target_ids = torch.zeros(B, N, K, dtype=torch.long)
        logits = torch.full((B, N, K, V), -10.0)
        logits[..., 0] = 10.0  # always predicts class 0 == target
        logits[0, 0, 3] = 0.0
        logits[0, 0, 3, 1] = 10.0  # last offset predicts wrong
        block_mask = torch.tensor([[[1.0, 1.0, 1.0, 0.0]]])
        result = DFlashDecayLoss(loss_gamma=7.0)(logits, target_ids, block_mask)
        # offsets 0,1,2 are correct + counted; offset 3 is masked -> zero count, zero correct
        assert result.draft_correct_per_pos.tolist() == [1.0, 1.0, 1.0, 0.0]
        assert result.draft_count_per_pos.tolist() == [1.0, 1.0, 1.0, 0.0]

    def test_draft_acc_per_pos_sums_over_batch_and_blocks(self):
        """(correct, count) sum over (batch, blocks) to per-offset [k] vectors."""
        correct = torch.tensor([[[True, False], [True, True]]])  # [B=1, n=2, k=2]
        block_mask = torch.ones(1, 2, 2)
        correct_per_pos, count_per_pos = DFlashDecayLoss._draft_acc_per_pos(correct, block_mask)
        assert correct_per_pos.tolist() == [2.0, 1.0]  # offset 0: both blocks; offset 1: one block
        assert count_per_pos.tolist() == [2.0, 2.0]

    @pytest.mark.parametrize(
        "loss_type",
        ["dflash", "dpace", "dpace-cumulative-confidence-only", "dpace-continuation-value-only"],
    )
    def test_fused_matches_nonfused(self, loss_type):
        """forward_fused and forward must agree on loss and per-position sums."""
        torch.manual_seed(3)
        B, N, K, D, V = 2, 2, 3, 16, 32
        hidden = torch.randn(B, N, K, D)
        weight = torch.randn(V, D)
        bias = torch.randn(V)
        target_ids = torch.randint(0, V, (B, N, K))
        block_mask = torch.ones(B, N, K)
        loss_fn = DFlashDecayLoss(
            loss_gamma=7.0,
            use_fused_linear_ce=True,
            chunk_size=4,
            loss_type=loss_type,
        )

        logits = torch.nn.functional.linear(hidden, weight, bias)
        ref = loss_fn(logits, target_ids, block_mask, num_tokens=B * N * K)
        fused = loss_fn.forward_fused(
            hidden,
            weight,
            target_ids,
            block_mask,
            num_tokens=B * N * K,
            lm_head_bias=bias,
        )

        assert torch.allclose(ref.total_loss, fused.total_loss, atol=1e-4)
        assert torch.equal(ref.draft_correct_per_pos, fused.draft_correct_per_pos)
        assert torch.equal(ref.draft_count_per_pos, fused.draft_count_per_pos)

    def test_paper_default_first_offset_weight_is_one(self):
        """The first predicted position of a block must have decay weight 1.0 for the
        paper's (block_size, gamma) defaults. This locks Eq. 4 and the published
        triples (16/7, 10/5, 8/4) — the per-block [k] curve is applied to every
        block by construction, so if anyone retunes _decay_weights and shifts the
        start point, every block's first supervision gets the wrong weight."""
        for block_size, gamma in [(16, 7.0), (10, 5.0), (8, 4.0)]:
            loss_fn = DFlashDecayLoss(loss_gamma=gamma)
            k = block_size - 1
            w = loss_fn._decay_weights(k, torch.device("cpu"), torch.float32)
            assert w.shape == (k,), f"block_size={block_size}: weights shape mismatch"
            assert torch.isclose(w[0], torch.tensor(1.0)), f"block_size={block_size}: first weight {w[0].item()} != 1.0"
            assert w[0] > w[-1], f"block_size={block_size}: weights do not decay within block"

    def test_recipe_per_pos_metrics_dict_construction(self):
        """Lock the recipe-side contract: given the loss's per-rank
        ``(draft_correct_per_pos, draft_count_per_pos)`` tensors and the
        post-reduction divide it performs, the metrics dict must contain
        ``draft_acc`` plus one ``draft_acc_k{k}`` key per offset with the
        correct value. Mirrors train_ft.py:_run_train_optim_step verbatim
        so it catches drift in the recipe's reduction shape."""
        B, N, bs, V = 2, 2, 5, 8
        K = bs - 1
        torch.manual_seed(11)
        target_ids = torch.randint(0, V, (B, N, K))
        logits = torch.randn(B, N, K, V)
        block_mask = torch.ones(B, N, K)
        loss_fn = DFlashDecayLoss(loss_gamma=7.0)
        result = loss_fn(logits, target_ids, block_mask)

        # Simulate the recipe's post-reduction divide + key construction.
        correct_per_pos = result.draft_correct_per_pos
        count_per_pos = result.draft_count_per_pos
        total_correct = correct_per_pos.sum().item()
        total_count = count_per_pos.sum().item()
        draft_acc = total_correct / total_count
        draft_acc_per_pos = (correct_per_pos / count_per_pos.clamp_min(1.0)).tolist()

        metrics = {"loss": 0.0, "draft_acc": draft_acc}
        for k, v in enumerate(draft_acc_per_pos, start=1):
            metrics[f"draft_acc_k{k}"] = v

        # One key per block offset; values match the per-pos quotient.
        assert set(metrics) == {"loss", "draft_acc"} | {f"draft_acc_k{k}" for k in range(1, bs)}
        for k in range(1, bs):
            expected = (correct_per_pos[k - 1] / count_per_pos[k - 1].clamp_min(1.0)).item()
            assert metrics[f"draft_acc_k{k}"] == pytest.approx(expected, abs=1e-6)
        # Overall acc derives consistently from the per-pos sums.
        assert metrics["draft_acc"] == pytest.approx(total_correct / total_count, abs=1e-6)

    def test_dp_sum_reduction_yields_global_accuracy(self):
        """SUM-allreduce of per-rank (correct, count) per position, then divide
        post-reduction, yields the correct global per-position accuracy and
        overall accuracy. This is the property the recipe relies on for
        distributed-correct logging under FSDP2.
        """
        torch.manual_seed(5)
        B, N, K, V = 1, 2, 3, 8  # 3 offsets x 2 blocks
        # Two uneven "shards" with the same shape but different content.
        t0 = torch.randint(0, V, (B, N, K))
        t1 = torch.randint(0, V, (B, N, K))
        l0 = torch.randn(B, N, K, V)
        l1 = torch.randn(B, N, K, V)
        m0 = torch.ones(B, N, K)
        m1 = torch.tensor([[[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]]])  # one position masked

        loss_fn = DFlashDecayLoss(loss_gamma=7.0)
        r0 = loss_fn(l0, t0, m0)
        r1 = loss_fn(l1, t1, m1)

        # Recipe pattern: SUM-allreduce across shards, then divide.
        correct_global = r0.draft_correct_per_pos + r1.draft_correct_per_pos
        count_global = r0.draft_count_per_pos + r1.draft_count_per_pos
        per_pos_acc = correct_global / count_global.clamp_min(1.0)
        overall_acc = correct_global.sum() / count_global.sum()

        # Hand-computed reference
        c0 = ((l0.argmax(-1) == t0).float() * m0).sum(dim=(0, 1))
        c1 = ((l1.argmax(-1) == t1).float() * m1).sum(dim=(0, 1))
        n0 = m0.sum(dim=(0, 1))
        n1 = m1.sum(dim=(0, 1))
        expected_per_pos = (c0 + c1) / (n0 + n1).clamp_min(1.0)
        expected_overall = (c0 + c1).sum() / (n0 + n1).sum()
        assert torch.allclose(per_pos_acc, expected_per_pos, atol=1e-6)
        assert torch.isclose(overall_acc, expected_overall, atol=1e-6)


class TestIDLMLoss:
    """I-DLM block-diffusion loss: two CEs over the ``[x_t | x_0]`` halves.

    The reference is the official combined-loss math (``train/sft/trainer.py``):
    a decode CE on the noisy half and a verify CE on the clean half, both over
    the Dream-shifted response (answer) positions.
    """

    def _reference(self, logits, target, answer_mask, valid_mask, alpha, L):
        noisy, clean = logits[:, :L, :], logits[:, L : 2 * L, :]
        shift_target = target[:, 1:]
        supervise = (answer_mask[:, 1:].bool() & valid_mask[:, 1:].bool()).float()
        denom = supervise.sum().clamp_min(1)

        def ce(lg):
            pt = F.cross_entropy(
                lg[:, :-1, :].reshape(-1, lg.size(-1)).float(),
                shift_target.reshape(-1),
                reduction="none",
            ).view(shift_target.shape)
            return (pt * supervise).sum() / denom

        ce_noisy, ce_clean = ce(noisy), ce(clean)
        return ce_noisy + alpha * ce_clean, ce_noisy, ce_clean

    def _inputs(self):
        torch.manual_seed(0)
        B, L, V = 2, 12, 32
        logits = torch.randn(B, 2 * L, V)  # [x_t | x_0]
        target = torch.randint(0, V, (B, L))
        valid_mask = torch.ones(B, L, dtype=torch.long)
        valid_mask[1, 10:] = 0  # pad the tail of sample 1
        # All-masked: supervised region (after a 4-token prompt) is the response.
        answer_mask = torch.zeros(B, L, dtype=torch.bool)
        answer_mask[:, 4:] = True
        answer_mask = answer_mask & valid_mask.bool()
        return logits, target, answer_mask, valid_mask, L

    def test_matches_reference_fixed_alpha(self):
        from nemo_automodel.components.loss.dllm_loss import IDLMLoss

        logits, target, answer_mask, valid_mask, L = self._inputs()
        out = IDLMLoss(clean_loss_weight=0.2)(logits, target, answer_mask, valid_mask, seq_len=L)
        ref_total, ref_noisy, _ = self._reference(logits, target, answer_mask, valid_mask, 0.2, L)
        assert torch.isclose(out.total_loss, ref_total, atol=1e-5)
        assert torch.isclose(out.dllm_loss, ref_noisy, atol=1e-5)

    def test_auto_balance_scales_clean_to_noisy(self):
        from nemo_automodel.components.loss.dllm_loss import IDLMLoss

        logits, target, answer_mask, valid_mask, L = self._inputs()
        out = IDLMLoss(auto_balance=True)(logits, target, answer_mask, valid_mask, seq_len=L)
        _, ce_noisy, ce_clean = self._reference(logits, target, answer_mask, valid_mask, 0.0, L)
        alpha = (ce_noisy / ce_clean.clamp_min(1e-6)).detach()
        expected = ce_noisy + alpha * ce_clean
        assert torch.isclose(out.total_loss, expected, atol=1e-5)

    def test_excludes_padding_and_finite(self):
        """Both CEs ignore padded positions and never produce NaN/inf."""
        from nemo_automodel.components.loss.dllm_loss import IDLMLoss

        logits, target, answer_mask, valid_mask, L = self._inputs()
        out = IDLMLoss(clean_loss_weight=1.0)(logits, target, answer_mask, valid_mask, seq_len=L)
        assert torch.isfinite(out.total_loss)
        assert out.total_loss.item() > 0

    def test_normalization_by_num_diffusion_tokens(self):
        """A global denominator rescales the loss vs the local supervised count.

        The recipe passes an all-reduced ``num_diffusion_tokens`` so the loss is a
        DP/grad-accum-invariant token-mean; here we assert the denominator swap is
        exact (local sum-of-CE divided by the supplied global count).
        """
        from nemo_automodel.components.loss.dllm_loss import IDLMLoss

        logits, target, answer_mask, valid_mask, L = self._inputs()
        loss_fn = IDLMLoss(clean_loss_weight=0.2)
        local = loss_fn(logits, target, answer_mask, valid_mask, seq_len=L)

        # Recover the un-normalised (summed) loss from the local-denominator run.
        local_denom = (answer_mask[:, 1:].bool() & valid_mask[:, 1:].bool()).sum().clamp_min(1)
        global_denom = 97
        summed = local.total_loss * local_denom
        out = loss_fn(logits, target, answer_mask, valid_mask, seq_len=L, num_diffusion_tokens=global_denom)
        assert torch.isclose(out.total_loss, summed / global_denom, atol=1e-5)


def _init_single_process_group(rendezvous):
    """Trivial single-process gloo group for DTensor tests (mirrors test_kd_loss)."""
    if not torch.distributed.is_available():
        return None
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="gloo", init_method=f"file://{rendezvous}", rank=0, world_size=1)
    return torch.distributed.group.WORLD


@pytest.fixture(scope="module")
def trivial_pg(tmp_path_factory):
    process_group_already_initialized = torch.distributed.is_initialized()
    pg = _init_single_process_group(str(tmp_path_factory.mktemp("trivial_pg") / "rendezvous"))
    if pg is None:
        pytest.skip("torch.distributed not available")
    try:
        yield pg
    finally:
        if not process_group_already_initialized and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


class TestIDLMLossDTensor:
    """IDLMLoss on a vocab-sharded DTensor must match the plain-tensor result.

    Single-process (world_size=1) gloo group: the shard is trivial, but this
    exercises the DTensor code path (the ``full_tensor()`` materialisation in
    ``_compute_per_token_nll`` plus the logit-shift slice on a DTensor) that the
    FSDP2/TP training path hits, deterministically and without a GPU.
    """

    def test_vocab_sharded_dtensor_matches_plain(self, trivial_pg):
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        from nemo_automodel.components.loss.dllm_loss import IDLMLoss

        torch.manual_seed(0)
        B, L, V = 2, 12, 32
        logits = torch.randn(B, 2 * L, V)  # [x_t | x_0]
        target = torch.randint(0, V, (B, L))
        valid_mask = torch.ones(B, L, dtype=torch.long)
        answer_mask = torch.zeros(B, L, dtype=torch.bool)
        answer_mask[:, 4:] = True

        loss_fn = IDLMLoss(clean_loss_weight=0.2)
        plain = loss_fn(logits, target, answer_mask, valid_mask, seq_len=L).total_loss

        mesh = init_device_mesh("cpu", (1,))
        dlogits = distribute_tensor(logits, mesh, [Shard(-1)])  # vocab-sharded
        sharded = loss_fn(dlogits, target, answer_mask, valid_mask, seq_len=L).total_loss

        assert torch.allclose(plain, sharded, atol=1e-5), f"plain {plain.item():.6f} != DTensor {sharded.item():.6f}"


class TestUnoDistillLoss:
    """Uno TV / reverse-KL loss over the ``[x_t | x_0]`` halves.

    The reference is the Uno objective written out directly: the full L1 distance
    ``sum |p_student - p_teacher|`` and ``F.kl_div(teacher_log_probs, student_log_probs,
    log_target=True, reduction="sum")``, both divided by the supervised-token count, with the clean
    half as the detached teacher and both halves compared at the same (unshifted) answer positions.
    """

    @staticmethod
    def _inputs():
        """Return logits [2, 2 * 12, 32] ordered [x_t | x_0], answer/valid masks [2, 12], and L."""
        torch.manual_seed(0)
        B, L, V = 2, 12, 32
        logits = torch.randn(B, 2 * L, V)
        valid_mask = torch.ones(B, L, dtype=torch.long)
        valid_mask[1, 10:] = 0
        answer_mask = torch.zeros(B, L, dtype=torch.bool)
        answer_mask[:, 4:] = True
        return logits, answer_mask, valid_mask, L

    @staticmethod
    def _reference(logits, answer_mask, valid_mask, L, tv_weight, kl_weight):
        supervise = answer_mask & valid_mask.bool()
        student = logits[:, :L][supervise]
        teacher = logits[:, L:][supervise].detach()
        n = int(supervise.sum())
        tv = (F.softmax(student, dim=-1) - F.softmax(teacher, dim=-1)).abs().sum() / n
        kl = (
            F.kl_div(F.log_softmax(teacher, dim=-1), F.log_softmax(student, dim=-1), log_target=True, reduction="sum")
            / n
        )
        return tv_weight * tv + kl_weight * kl, tv

    @pytest.mark.parametrize(("tv_weight", "kl_weight"), [(1.0, 0.0), (0.0, 1.0), (1.0, 0.5)])
    def test_matches_reference_loss_and_gradient(self, tv_weight, kl_weight):
        from nemo_automodel.components.loss.dllm_loss import UnoDistillLoss

        logits, answer_mask, valid_mask, L = self._inputs()
        ref_logits = logits.clone().requires_grad_(True)
        ref_total, ref_tv = self._reference(ref_logits, answer_mask, valid_mask, L, tv_weight, kl_weight)
        ref_total.backward()

        logits = logits.clone().requires_grad_(True)
        out = UnoDistillLoss(tv_weight=tv_weight, kl_weight=kl_weight, chunk_size=5)(
            logits, answer_mask, valid_mask, seq_len=L
        )
        out.total_loss.backward()
        torch.testing.assert_close(out.total_loss, ref_total)
        torch.testing.assert_close(out.dllm_loss, ref_tv.detach())
        torch.testing.assert_close(logits.grad, ref_logits.grad)

    @pytest.mark.parametrize("chunk_size", [1, 7, 1024])
    def test_chunking_matches_the_unchunked_result(self, chunk_size):
        from nemo_automodel.components.loss.dllm_loss import UnoDistillLoss

        logits, answer_mask, valid_mask, L = self._inputs()
        results = []
        for size in (None, chunk_size):
            run_logits = logits.clone().requires_grad_(True)
            out = UnoDistillLoss(tv_weight=1.0, kl_weight=0.5, chunk_size=size)(
                run_logits, answer_mask, valid_mask, seq_len=L
            )
            out.total_loss.backward()
            results.append((out.total_loss.detach(), run_logits.grad))
        torch.testing.assert_close(results[1][0], results[0][0], rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(results[1][1], results[0][1], rtol=1e-5, atol=1e-7)

    def test_gradient_reaches_only_supervised_student_positions(self):
        """The clean teacher half is detached, and only supervised x_t positions get gradient."""
        from nemo_automodel.components.loss.dllm_loss import UnoDistillLoss

        logits, answer_mask, valid_mask, L = self._inputs()
        logits = logits.clone().requires_grad_(True)
        UnoDistillLoss(chunk_size=7)(logits, answer_mask, valid_mask, seq_len=L).total_loss.backward()
        per_position = logits.grad.abs().sum(dim=-1)  # [batch, 2 * sequence]
        supervise = answer_mask & valid_mask.bool()
        assert (per_position[:, :L][supervise] > 0).all()
        assert (per_position[:, :L][~supervise] == 0).all()
        assert (per_position[:, L:] == 0).all()

    def test_identical_halves_give_zero_loss(self):
        from nemo_automodel.components.loss.dllm_loss import UnoDistillLoss

        logits, answer_mask, valid_mask, L = self._inputs()
        logits[:, L:] = logits[:, :L]
        out = UnoDistillLoss(tv_weight=1.0, kl_weight=1.0)(logits, answer_mask, valid_mask, seq_len=L)
        torch.testing.assert_close(out.total_loss, torch.tensor(0.0), atol=1e-6, rtol=0)

    def test_global_denominator_scales_the_loss(self):
        """``num_diffusion_tokens`` (the DP/grad-accum global count) replaces the local count."""
        from nemo_automodel.components.loss.dllm_loss import UnoDistillLoss

        logits, answer_mask, valid_mask, L = self._inputs()
        loss_fn = UnoDistillLoss()
        local = loss_fn(logits, answer_mask, valid_mask, seq_len=L).total_loss
        n = int((answer_mask & valid_mask.bool()).sum())
        global_ = loss_fn(logits, answer_mask, valid_mask, seq_len=L, num_diffusion_tokens=4 * n).total_loss
        torch.testing.assert_close(global_, local / 4)

    def test_empty_supervision_is_zero_and_backpropagates(self):
        from nemo_automodel.components.loss.dllm_loss import UnoDistillLoss

        logits, _, valid_mask, L = self._inputs()
        logits = logits.clone().requires_grad_(True)
        out = UnoDistillLoss(kl_weight=1.0)(
            logits, torch.zeros_like(valid_mask, dtype=torch.bool), valid_mask, seq_len=L
        )
        out.total_loss.backward()
        assert out.total_loss.item() == 0.0
        assert torch.count_nonzero(logits.grad) == 0

    def test_hand_computed_value_is_the_full_l1_distance(self):
        """Student [1/3, 1/3, 1/3] vs teacher [1/2, 1/4, 1/4] is L1 = 1/3 (half-L1 TV would be 1/6)."""
        from nemo_automodel.components.loss.dllm_loss import UnoDistillLoss

        L = 2
        logits = torch.zeros(1, 2 * L, 3)  # [x_t | x_0]; position 1 has identical halves (L1 = 0)
        logits[0, L] = torch.tensor([2.0, 1.0, 1.0]).log()
        answer_mask = torch.ones(1, L, dtype=torch.bool)
        valid_mask = torch.ones(1, L, dtype=torch.long)
        out = UnoDistillLoss()(logits, answer_mask, valid_mask, seq_len=L)
        torch.testing.assert_close(out.total_loss, torch.tensor((1 / 3) / 2))

    def test_bf16_logits_give_fp32_loss_close_to_fp64_reference(self):
        from nemo_automodel.components.loss.dllm_loss import UnoDistillLoss

        logits, answer_mask, valid_mask, L = self._inputs()
        logits = logits.to(torch.bfloat16)
        ref, _ = self._reference(logits.double(), answer_mask, valid_mask, L, tv_weight=1.0, kl_weight=0.0)

        bf16_logits = logits.clone().requires_grad_(True)
        out = UnoDistillLoss(chunk_size=5)(bf16_logits, answer_mask, valid_mask, seq_len=L)
        out.total_loss.backward()
        assert out.total_loss.dtype == torch.float32
        assert bf16_logits.grad.dtype == torch.bfloat16
        torch.testing.assert_close(out.total_loss.double(), ref, rtol=1e-5, atol=1e-6)


class TestUnoDistillLossDTensor:
    """UnoDistillLoss on a DTensor must match the plain-tensor result.

    Single-process (world_size=1) gloo group, as in ``TestIDLMLossDTensor``: the shard is trivial,
    but this exercises the DTensor path that FSDP2/TP training hits.
    """

    @pytest.mark.parametrize("placement", ["shard", "replicate"])
    def test_dtensor_matches_plain(self, trivial_pg, placement):
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Replicate, Shard, distribute_tensor

        from nemo_automodel.components.loss.dllm_loss import UnoDistillLoss

        logits, answer_mask, valid_mask, L = TestUnoDistillLoss._inputs()
        loss_fn = UnoDistillLoss(tv_weight=1.0, kl_weight=0.5, chunk_size=5)
        plain = loss_fn(logits, answer_mask, valid_mask, seq_len=L).total_loss

        mesh = init_device_mesh("cpu", (1,))
        dlogits = distribute_tensor(logits, mesh, [Shard(-1) if placement == "shard" else Replicate()])
        sharded = loss_fn(dlogits, answer_mask, valid_mask, seq_len=L).total_loss

        torch.testing.assert_close(sharded, plain)


class TestUnoDistillLossFromHidden:
    """Selective chunked hidden-state projection, rectifier, confidence head, and acceptance diagnostics."""

    @staticmethod
    def _hidden_inputs(batch: int = 2, seq_len: int = 8, hidden_dim: int = 16, vocab: int = 32):
        torch.manual_seed(7)
        hidden = torch.randn(batch, 2 * seq_len, hidden_dim)
        lm_weight = torch.randn(vocab, hidden_dim)
        lm_bias = torch.randn(vocab)
        clean_ids = torch.randint(0, vocab, (batch, seq_len))
        answer_mask = torch.zeros(batch, seq_len, dtype=torch.bool)
        answer_mask[:, 2:] = True
        valid_mask = torch.ones(batch, seq_len, dtype=torch.long)
        valid_mask[1, -1] = 0
        return hidden, lm_weight, lm_bias, clean_ids, answer_mask, valid_mask

    @pytest.mark.parametrize(("tv_weight", "kl_weight", "chunk_size"), [(1.0, 0.0, 3), (1.0, 0.5, 4), (0.7, 0.3, None)])
    def test_matches_full_logits_forward_and_backward(self, tv_weight, kl_weight, chunk_size):
        """Selective chunked projection from hidden states matches full-logits forward and gradients."""
        from nemo_automodel.components.loss.dllm_loss import UnoDistillLoss

        hidden, lm_weight, lm_bias, clean_ids, answer_mask, valid_mask = self._hidden_inputs()
        seq_len = clean_ids.size(1)
        loss_fn = UnoDistillLoss(tv_weight=tv_weight, kl_weight=kl_weight, chunk_size=chunk_size)

        h_full = hidden.clone().requires_grad_(True)
        full_logits = F.linear(h_full, lm_weight, lm_bias)
        ref_out = loss_fn(full_logits, answer_mask, valid_mask, seq_len=seq_len)
        ref_out.total_loss.backward()

        h_sel = hidden.clone().requires_grad_(True)
        sel_out = loss_fn.forward_from_hidden(
            h_sel,
            lm_weight=lm_weight,
            lm_bias=lm_bias,
            clean_input_ids=clean_ids,
            answer_mask=answer_mask,
            valid_mask=valid_mask,
            seq_len=seq_len,
            block_size=4,
        )
        sel_out.loss_output.total_loss.backward()

        torch.testing.assert_close(sel_out.loss_output.total_loss, ref_out.total_loss, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(sel_out.loss_output.dllm_loss, ref_out.dllm_loss, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(h_sel.grad, h_full.grad, rtol=1e-5, atol=1e-6)
        # Clean half receives zero gradient.
        assert torch.all(h_sel.grad[:, seq_len:] == 0)

        # Acceptance proxy per slot sums to the supervised count and matches clamp(1 - 0.5 * L1, 0, 1).
        supervise = answer_mask & valid_mask.bool()
        assert int(sel_out.accept_count_per_pos.sum().item()) == int(supervise.sum().item())
        assert (
            (sel_out.accept_sum_per_pos >= 0) & (sel_out.accept_sum_per_pos <= sel_out.accept_count_per_pos + 1e-6)
        ).all()

    @pytest.mark.parametrize("head_type", ["vanilla", "gated"])
    def test_rectifier_masks_last_block_slot_and_trains_parameters(self, head_type):
        """Rectifier applies only for block_pos < block_size - 1 with a valid next token and yields finite grads."""
        from types import SimpleNamespace

        from nemo_automodel.components.loss.dllm_loss import UnoDistillLoss
        from nemo_automodel.components.speculative.dspark.markov_head import build_markov_head

        hidden, lm_weight, lm_bias, clean_ids, answer_mask, valid_mask = self._hidden_inputs()
        seq_len, vocab, hidden_dim = clean_ids.size(1), lm_weight.size(0), lm_weight.size(1)
        rectifier = build_markov_head(
            SimpleNamespace(vocab_size=vocab, hidden_size=hidden_dim, markov_rank=8, markov_head_type=head_type)
        )
        loss_fn = UnoDistillLoss(tv_weight=1.0, kl_weight=0.0, chunk_size=3)

        # With block_size=1, block_pos < 0 is always False -> rectifier has zero effect and zero grad.
        h_bs1 = hidden.clone().requires_grad_(True)
        out_bs1 = loss_fn.forward_from_hidden(
            h_bs1,
            lm_weight=lm_weight,
            lm_bias=lm_bias,
            clean_input_ids=clean_ids,
            answer_mask=answer_mask,
            valid_mask=valid_mask,
            seq_len=seq_len,
            block_size=1,
            rectifier=rectifier,
        )
        out_no_rect = loss_fn.forward_from_hidden(
            hidden.clone().requires_grad_(True),
            lm_weight=lm_weight,
            lm_bias=lm_bias,
            clean_input_ids=clean_ids,
            answer_mask=answer_mask,
            valid_mask=valid_mask,
            seq_len=seq_len,
            block_size=1,
        )
        torch.testing.assert_close(out_bs1.loss_output.total_loss, out_no_rect.loss_output.total_loss)
        out_bs1.loss_output.total_loss.backward()
        for param in rectifier.parameters():
            assert param.grad is not None and torch.all(param.grad == 0)

        # With block_size=4, slots 0, 1, 2 are rectified -> non-zero finite gradients on all rectifier params.
        rectifier.zero_grad()
        h_bs4 = hidden.clone().requires_grad_(True)
        out_bs4 = loss_fn.forward_from_hidden(
            h_bs4,
            lm_weight=lm_weight,
            lm_bias=lm_bias,
            clean_input_ids=clean_ids,
            answer_mask=answer_mask,
            valid_mask=valid_mask,
            seq_len=seq_len,
            block_size=4,
            rectifier=rectifier,
        )
        out_bs4.loss_output.total_loss.backward()
        for name, param in rectifier.named_parameters():
            assert param.grad is not None, f"Missing grad on {name}"
            assert torch.isfinite(param.grad).all()
            assert param.grad.abs().sum().item() > 0

    def test_recall_at_16_weights_each_answer_equally(self):
        from nemo_automodel.components.loss.dllm_loss import UnoDistillLoss

        # Token zero always ranks last. The first answer has two hits in three pairs,
        # the second has one miss, and the final answer has no eligible pairs.
        hidden = torch.ones(3, 8, 1)
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]])
        out = UnoDistillLoss(chunk_size=2).forward_from_hidden(
            hidden,
            lm_weight=torch.arange(17.0)[:, None],
            clean_input_ids=torch.tensor([[0, 1, 0, 16], [1, 0, 2, 3], [2, 3, 4, 5]]),
            answer_mask=mask,
            valid_mask=torch.ones_like(mask),
            seq_len=4,
            block_size=2,
        )
        assert out.metric_sums["sample_count"] == 2
        assert out.metric_sums["recall_sum"].item() == pytest.approx(2 / 3)

    @pytest.mark.parametrize(("global_pairs", "expected_fraction"), [(None, 1.0), (4, 0.5)])
    def test_confidence_uses_supervised_pairs(self, global_pairs, expected_fraction):
        from nemo_automodel.components.loss.dllm_loss import UnoDistillLoss
        from nemo_automodel.components.speculative.dspark.common import AcceptRatePredictor

        head = AcceptRatePredictor(2)
        torch.nn.init.zeros_(head.proj.weight)
        torch.nn.init.zeros_(head.proj.bias)
        # Two adjacent answer pairs, separated by a prompt and followed by padding.
        out = UnoDistillLoss(chunk_size=2).forward_from_hidden(
            torch.zeros(1, 12, 2),
            lm_weight=torch.eye(2),
            clean_input_ids=torch.zeros(1, 6, dtype=torch.long),
            answer_mask=torch.tensor([[1, 1, 0, 1, 1, 0]]),
            valid_mask=torch.tensor([[1, 1, 1, 1, 1, 0]]),
            seq_len=6,
            block_size=2,
            confidence_head=head,
            confidence_with_rectifier=False,
            confidence_alpha=1.0,
            num_confidence_tokens=global_pairs,
        )
        torch.testing.assert_close(out.confidence_loss, torch.tensor(2.0).log() * expected_fraction)
        # Identical distributions give acceptance 1. Zero logits predict 0.5.
        assert out.metric_sums["pair_count"] == 2
        assert out.metric_sums["confidence_abs_error"] == 1
        assert out.metric_sums["confidence_bias"] == -1
        assert out.metric_sums["confidence_pred_mean"] == 1
        assert out.metric_sums["confidence_target_mean"] == 2
        assert all(not value.requires_grad for value in out.metric_sums.values())
        out.loss_output.total_loss.backward()
        torch.testing.assert_close(head.proj.bias.grad, torch.tensor([-0.5 * expected_fraction]))

    @pytest.mark.parametrize("detach_features", [True, False])
    def test_confidence_head_detach_contract_and_gradients(self, detach_features):
        """Detached confidence features must not leak gradients into backbone or rectifier."""
        from types import SimpleNamespace

        from nemo_automodel.components.loss.dllm_loss import UnoDistillLoss
        from nemo_automodel.components.speculative.dspark.common import AcceptRatePredictor
        from nemo_automodel.components.speculative.dspark.markov_head import build_markov_head

        hidden, lm_weight, lm_bias, clean_ids, answer_mask, valid_mask = self._hidden_inputs()
        seq_len, vocab, hidden_dim, rank = clean_ids.size(1), lm_weight.size(0), lm_weight.size(1), 8
        rectifier = build_markov_head(
            SimpleNamespace(vocab_size=vocab, hidden_size=hidden_dim, markov_rank=rank, markov_head_type="vanilla")
        )
        conf_head = AcceptRatePredictor(hidden_dim + rank)

        # tv_weight=0 isolates gradients coming solely from confidence_head.
        loss_fn = UnoDistillLoss(tv_weight=0.0, kl_weight=0.0, chunk_size=4)
        h = hidden.clone().requires_grad_(True)
        out = loss_fn.forward_from_hidden(
            h,
            lm_weight=lm_weight,
            lm_bias=lm_bias,
            clean_input_ids=clean_ids,
            answer_mask=answer_mask,
            valid_mask=valid_mask,
            seq_len=seq_len,
            block_size=4,
            rectifier=rectifier,
            confidence_head=conf_head,
            confidence_alpha=1.0,
            confidence_with_rectifier=True,
            confidence_detach_features=detach_features,
        )
        assert out.confidence_loss is not None and out.confidence_loss.item() > 0
        out.loss_output.total_loss.backward()
        assert conf_head.proj.weight.grad is not None and conf_head.proj.weight.grad.abs().sum().item() > 0
        if detach_features:
            assert h.grad is None or torch.all(h.grad == 0)
            assert rectifier.markov_w1.weight.grad is None or torch.all(rectifier.markov_w1.weight.grad == 0)
        else:
            assert h.grad is not None and h.grad.abs().sum().item() > 0
            assert (
                rectifier.markov_w1.weight.grad is not None and rectifier.markov_w1.weight.grad.abs().sum().item() > 0
            )

    def test_zero_supervised_tokens_keeps_graph_connected(self):
        from types import SimpleNamespace

        from nemo_automodel.components.loss.dllm_loss import UnoDistillLoss
        from nemo_automodel.components.speculative.dspark.common import AcceptRatePredictor
        from nemo_automodel.components.speculative.dspark.markov_head import build_markov_head

        hidden, lm_weight, lm_bias, clean_ids, _, valid_mask = self._hidden_inputs()
        empty_mask = torch.zeros_like(clean_ids, dtype=torch.bool)
        rectifier = build_markov_head(
            SimpleNamespace(
                vocab_size=lm_weight.size(0),
                hidden_size=lm_weight.size(1),
                markov_rank=8,
                markov_head_type="vanilla",
            )
        )
        conf_head = AcceptRatePredictor(lm_weight.size(1) + 8)
        h = hidden.clone().requires_grad_(True)
        out = UnoDistillLoss(chunk_size=4).forward_from_hidden(
            h,
            lm_weight=lm_weight,
            lm_bias=lm_bias,
            clean_input_ids=clean_ids,
            answer_mask=empty_mask,
            valid_mask=valid_mask,
            seq_len=clean_ids.size(1),
            block_size=4,
            rectifier=rectifier,
            confidence_head=conf_head,
            confidence_alpha=0.1,
        )
        out.loss_output.total_loss.backward()
        assert out.loss_output.total_loss.item() == 0.0
        assert h.grad is not None and torch.all(h.grad == 0)
        assert rectifier.markov_w1.weight.grad is not None
        assert conf_head.proj.weight.grad is not None
        assert out.accept_sum_per_pos.shape == (4,) and out.accept_count_per_pos.sum().item() == 0.0
        assert all(value.item() == 0 for value in out.metric_sums.values())


class TestDFlashNormalizeMean:
    """``normalize="mean"`` divides by the effective weight sum (decay-weighted mean)."""

    def _weighted_mean(self, logits_full, target_full, block_mask_full, gamma):
        bsz, n, bs, _ = logits_full.shape
        offsets = torch.arange(bs).view(1, 1, -1)
        weight = block_mask_full * (offsets > 0).float()
        if gamma is not None:
            decay = torch.exp(-(torch.arange(bs).float() - 1).clamp(min=0) / gamma).view(1, 1, -1)
            weight = weight * decay
        nll = F.cross_entropy(logits_full.reshape(-1, logits_full.size(-1)), target_full.reshape(-1), reduction="none")
        flat_w = weight.reshape(-1)
        return (nll * flat_w).sum() / (flat_w.sum() + 1e-6)

    @pytest.mark.parametrize("gamma", [7.0, None])
    def test_mean_matches_reference(self, gamma):
        torch.manual_seed(0)
        bsz, n, bs, V = 2, 3, 5, 16
        logits_full = torch.randn(bsz, n, bs, V)
        target_full = torch.randint(0, V, (bsz, n, bs))
        block_mask_full = (torch.rand(bsz, n, bs) > 0.3).float()

        expected = self._weighted_mean(logits_full, target_full, block_mask_full, gamma)

        loss_fn = DFlashDecayLoss(loss_gamma=gamma, normalize="mean")
        pred_logits = logits_full[:, :, 1:, :]  # [bsz, n, bs-1, V]
        pred_targets = target_full[:, :, 1:]
        pred_mask = block_mask_full[:, :, 1:]
        got = loss_fn(pred_logits, pred_targets, pred_mask, num_tokens=None).total_loss

        assert torch.isclose(expected, got, atol=1e-6)

    def test_default_normalize_is_tokens(self):
        assert DFlashDecayLoss().normalize == "tokens"

    def test_invalid_normalize_raises(self):
        with pytest.raises(ValueError, match="normalize must be"):
            DFlashDecayLoss(normalize="bogus")


class TestBlockDiffusionCrossEntropyLoss:
    def test_returns_dllm_loss_output(self, dummy_inputs):
        logits, target_ids, noise_mask, p_mask, loss_mask = dummy_inputs
        result = BlockDiffusionCrossEntropyLoss()(logits, target_ids, noise_mask, p_mask, loss_mask)
        assert isinstance(result, DLLMLossOutput)

    def test_total_loss_equals_dllm_loss(self, dummy_inputs):
        """No AR component: total_loss == dllm_loss."""
        logits, target_ids, noise_mask, p_mask, loss_mask = dummy_inputs
        result = BlockDiffusionCrossEntropyLoss()(logits, target_ids, noise_mask, p_mask, loss_mask)
        assert torch.allclose(result.total_loss, result.dllm_loss, atol=1e-6)

    def test_scores_all_supervised_canvas_even_without_noise(self, dummy_inputs):
        """Loss support is ALL supervised canvas positions (matches Google's
        canvas_mask, NOT noise-gated), so zero corruption still yields a nonzero
        loss whenever supervised canvas tokens exist."""
        logits, target_ids, _, p_mask, loss_mask = dummy_inputs
        noise_mask = torch.zeros(B, L, dtype=torch.bool)
        result = BlockDiffusionCrossEntropyLoss()(logits, target_ids, noise_mask, p_mask, loss_mask)
        assert result.total_loss.item() > 0.0

    def test_flat_loss_ignores_p_mask(self, dummy_inputs):
        """Loss must NOT depend on p_mask (flat: no 1/p weighting)."""
        logits, target_ids, noise_mask, _, loss_mask = dummy_inputs
        loss_fn = BlockDiffusionCrossEntropyLoss()
        r_half = loss_fn(logits, target_ids, noise_mask, torch.full((B, L), 0.5), loss_mask)
        r_ones = loss_fn(logits, target_ids, noise_mask, torch.ones(B, L), loss_mask)
        r_tenth = loss_fn(logits, target_ids, noise_mask, torch.full((B, L), 0.1), loss_mask)
        assert torch.allclose(r_half.total_loss, r_ones.total_loss, atol=1e-6)
        assert torch.allclose(r_half.total_loss, r_tenth.total_loss, atol=1e-6)

    def test_differs_from_mdlm_when_p_not_one(self, dummy_inputs):
        """Sanity: with p_mask != 1, flat loss differs from MDLM's 1/p-weighted loss."""
        logits, target_ids, noise_mask, _, loss_mask = dummy_inputs
        p_mask = torch.full((B, L), 0.5)
        flat = BlockDiffusionCrossEntropyLoss()(logits, target_ids, noise_mask, p_mask, loss_mask)
        mdlm = MDLMCrossEntropyLoss()(logits, target_ids, noise_mask, p_mask, loss_mask)
        # MDLM scores corrupted positions only, multiplies by 1/0.5 = 2, and
        # normalizes by supervised count; the flat block-diffusion loss scores ALL
        # supervised canvas positions with no weight. They must differ.
        assert not torch.allclose(flat.total_loss, mdlm.total_loss, atol=1e-4)

    def test_numerical_correctness_against_reference(self):
        """loss = sum(CE over ALL supervised canvas) / num_supervised, no weighting,
        NOT noise-gated (matches Google's canvas-mask loss support)."""
        torch.manual_seed(123)
        B_t, L_t, V_t = 2, 4, 8
        logits = torch.randn(B_t, L_t, V_t)
        target_ids = torch.randint(0, V_t, (B_t, L_t))
        loss_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
        noise_mask = torch.tensor([[True, False, True, False], [False, True, False, False]])
        p_mask = torch.ones(B_t, L_t)

        ce = F.cross_entropy(logits.reshape(-1, V_t), target_ids.reshape(-1), reduction="none").reshape(B_t, L_t)
        mask = loss_mask.bool()  # ALL supervised positions, regardless of noise
        num_supervised = int(mask.sum().item())  # 5
        expected = (ce * mask.float()).sum() / num_supervised

        result = BlockDiffusionCrossEntropyLoss()(logits, target_ids, noise_mask, p_mask, loss_mask)
        assert torch.allclose(result.total_loss, expected, atol=1e-6)

    def test_all_supervised_canvas_contribute_corruption_agnostic(self):
        """ALL supervised positions contribute regardless of corruption; a
        corrupted-but-NOT-supervised position is still excluded (loss support =
        supervised canvas, matching Google — not the noise mask)."""
        torch.manual_seed(99)
        logits = torch.randn(1, 6, 16)
        target_ids = torch.randint(0, 16, (1, 6))
        loss_mask = torch.tensor([[1, 1, 1, 0, 0, 0]])
        # pos 0,1,2: supervised -> ALL included (corrupted or not)
        # pos 3: corrupted but NOT supervised -> excluded
        noise_mask = torch.tensor([[False, False, True, True, False, False]])
        p_mask = torch.ones(1, 6)

        ce = F.cross_entropy(logits.reshape(-1, 16), target_ids.reshape(-1), reduction="none").reshape(1, 6)
        mask = loss_mask.bool()
        expected = (ce * mask.float()).sum() / int(mask.sum().item())  # pos 0,1,2 / 3
        result = BlockDiffusionCrossEntropyLoss()(logits, target_ids, noise_mask, p_mask, loss_mask)
        assert torch.allclose(result.total_loss, expected, atol=1e-6)

    def test_global_normalization_denominator(self):
        """num_diffusion_tokens overrides the local supervised-canvas count as denominator."""
        torch.manual_seed(1)
        logits = torch.randn(1, 4, 8)
        target_ids = torch.randint(0, 8, (1, 4))
        loss_mask = torch.ones(1, 4, dtype=torch.long)
        noise_mask = torch.tensor([[True, True, False, False]])
        p_mask = torch.ones(1, 4)

        ce = F.cross_entropy(logits.reshape(-1, 8), target_ids.reshape(-1), reduction="none").reshape(1, 4)
        summed = (ce * loss_mask.float()).sum()  # ALL supervised positions

        loss_fn = BlockDiffusionCrossEntropyLoss()
        # local denominator = 4 supervised
        r_local = loss_fn(logits, target_ids, noise_mask, p_mask, loss_mask)
        assert torch.allclose(r_local.total_loss, summed / 4, atol=1e-6)
        # global denominator = 10
        r_global = loss_fn(logits, target_ids, noise_mask, p_mask, loss_mask, num_diffusion_tokens=10)
        assert torch.allclose(r_global.total_loss, summed / 10, atol=1e-6)


# ---------------------------------------------------------------------------
# SCDD schedule + loss
# ---------------------------------------------------------------------------


class TestSCDDSchedule:
    """Closed-form properties the SCDD derivation depends on."""

    def test_boundaries_are_clean_and_fully_absorbed(self):
        t = torch.tensor([0.0, 1.0])
        s = scdd_schedule(t, max_ratio=0.3, gamma_shape=1.0, t_peak=0.5)
        assert torch.allclose(s.clean_mass, torch.tensor([1.0, 0.0]))
        assert torch.allclose(s.uniform_mass, torch.tensor([0.0, 0.0]))
        assert torch.allclose(s.absorbed_mass, torch.tensor([0.0, 1.0]))
        assert torch.allclose(s.gamma, torch.tensor([1.0, 0.0]))

    def test_masses_form_a_distribution(self):
        s = scdd_schedule(torch.linspace(0, 1, 51), max_ratio=0.25, gamma_shape=2.0, t_peak=0.4)
        total = s.clean_mass + s.uniform_mass + s.absorbed_mass
        assert torch.allclose(total, torch.ones_like(total), atol=1e-6)
        assert (s.clean_mass >= 0).all() and (s.uniform_mass >= 0).all() and (s.absorbed_mass >= 0).all()

    def test_uniform_mass_peaks_at_t_peak_with_the_configured_ratio(self):
        # The normalisation is chosen so uniform_mass(t_peak) == max_ratio exactly.
        for t_peak, ratio in [(0.5, 0.1), (0.3, 0.25)]:
            s = scdd_schedule(torch.tensor([t_peak]), max_ratio=ratio, gamma_shape=2.0, t_peak=t_peak)
            assert torch.allclose(s.uniform_mass, torch.tensor([ratio]), atol=1e-6)

    def test_rho_and_gamma_are_monotonically_decreasing(self):
        # Monotonicity is what makes [MASK] absorbing (no remasking at sampling).
        s = scdd_schedule(torch.linspace(0, 1, 201), max_ratio=0.2, gamma_shape=1.0, t_peak=0.5)
        assert (s.gamma.diff() <= 1e-6).all()
        assert (s.rho.diff() <= 1e-6).all()

    def test_zero_ratio_degenerates_to_absorbing_masking(self):
        t = torch.linspace(0, 0.9, 10)
        s = scdd_schedule(t, max_ratio=0.0, gamma_shape=1.0, t_peak=0.5)
        assert torch.allclose(s.uniform_mass, torch.zeros_like(t))
        assert torch.allclose(s.absorbed_mass, t)
        # rho is a conditional given "not [MASK]", so it is 1 everywhere the
        # conditioning event has mass (i.e. everywhere except t = 1).
        assert torch.allclose(s.rho, torch.ones_like(t))

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            (dict(max_ratio=1.0, gamma_shape=1.0, t_peak=0.5), "max_ratio"),
            (dict(max_ratio=0.1, gamma_shape=1.0, t_peak=0.0), "t_peak"),
        ],
    )
    def test_rejects_out_of_range_hyperparameters(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            scdd_schedule(torch.tensor([0.5]), **kwargs)


SCDD_MASK_ID = V - 1


def _scdd_batch(seed=0, t=0.5):
    """Build (logits, x0, z_t, loss_mask, p_mask) for the SCDD loss.

    Returns tensors of shape ``[B, L, V]``, ``[B, L]``, ``[B, L]``, ``[B, L]``
    and ``[B, L]`` respectively; ``p_mask`` carries the diffusion time.
    """
    torch.manual_seed(seed)
    logits = torch.randn(B, L, V)
    x0 = torch.randint(0, V - 1, (B, L))  # never the mask id
    z_t = x0.clone()
    loss_mask = torch.ones(B, L, dtype=torch.long)
    p_mask = torch.full((B, L), t)
    return logits, x0, z_t, loss_mask, p_mask


class TestSCDDLoss:
    @pytest.mark.parametrize("num_timesteps", [0, 1])
    def test_rejects_grids_without_a_usable_point(self, num_timesteps):
        """T = 1 leaves only t = 1, where the forward process is fully absorbed."""
        with pytest.raises(ValueError, match="num_timesteps >= 2"):
            SCDDLoss(mask_token_id=SCDD_MASK_ID, num_timesteps=num_timesteps)

    def test_reduces_to_mdlm_when_the_uniform_channel_is_off(self):
        """With max_ratio=0 the NELBO collapses to -log p(x0)/t at masked
        positions and exactly zero elsewhere — the MDLM objective."""
        logits, x0, z_t, loss_mask, p_mask = _scdd_batch(seed=1, t=0.4)
        z_t[:, ::2] = SCDD_MASK_ID  # every other position absorbed

        loss = SCDDLoss(mask_token_id=SCDD_MASK_ID, num_timesteps=1000, max_ratio=0.0)(
            logits=logits,
            target_ids=x0,
            noise_mask=z_t == SCDD_MASK_ID,
            p_mask=p_mask,
            loss_mask=loss_mask,
            noisy_input_ids=z_t,
        )

        ref_logits = logits.clone()
        ref_logits[:, :, SCDD_MASK_ID] = float("-inf")
        log_p = torch.log_softmax(ref_logits, dim=-1)
        nll = -log_p.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
        expected = (nll * (z_t == SCDD_MASK_ID) / 0.4).sum() / loss_mask.sum()
        torch.testing.assert_close(loss.total_loss, expected, rtol=1e-4, atol=1e-5)

    def test_visible_wrong_token_drives_the_correction_term(self):
        """At a visible position that disagrees with x0, putting mass on x0
        must cost less than doubling down on the corrupted token."""
        logits, x0, z_t, loss_mask, p_mask = _scdd_batch(seed=2, t=0.5)
        z_t = (x0 + 1) % (V - 1)  # every visible token is wrong

        loss_fn = SCDDLoss(mask_token_id=SCDD_MASK_ID, num_timesteps=1000, max_ratio=0.2)
        confident_x0 = torch.full_like(logits, -10.0).scatter(-1, x0.unsqueeze(-1), 10.0)
        confident_zt = torch.full_like(logits, -10.0).scatter(-1, z_t.unsqueeze(-1), 10.0)

        common = dict(
            target_ids=x0,
            noise_mask=torch.ones_like(x0, dtype=torch.bool),
            p_mask=p_mask,
            loss_mask=loss_mask,
            noisy_input_ids=z_t,
        )
        good = loss_fn(logits=confident_x0, **common).total_loss
        bad = loss_fn(logits=confident_zt, **common).total_loss
        assert good < bad

    def test_correction_term_decreases_with_confidence_in_x0(self):
        """At an uncorrupted visible position the correction term is still live
        (it is a cross-entropy against the true posterior, so it is negative at
        the optimum rather than zero) and must fall monotonically as the model
        concentrates on x0."""
        logits, x0, z_t, loss_mask, p_mask = _scdd_batch(seed=3, t=0.5)
        loss_fn = SCDDLoss(mask_token_id=SCDD_MASK_ID, num_timesteps=1000, max_ratio=0.2)
        common = dict(
            target_ids=x0,
            noise_mask=torch.zeros_like(x0, dtype=torch.bool),
            p_mask=p_mask,
            loss_mask=loss_mask,
            noisy_input_ids=z_t,
        )
        losses = [
            loss_fn(
                logits=torch.zeros_like(logits).scatter(-1, x0.unsqueeze(-1), peak),
                **common,
            ).total_loss.item()
            for peak in (0.0, 2.0, 10.0)
        ]
        assert losses[0] > losses[1] > losses[2]

    @pytest.mark.parametrize("t", [0.001, 0.5, 0.9999])
    def test_finite_forward_and_backward_across_the_schedule(self, t):
        """t=1/T puts rho_s at 1 (zero uniform base) and t~1 empties the
        retained mass; both boundaries must stay clear of inf/NaN."""
        logits, x0, z_t, loss_mask, _ = _scdd_batch(seed=4, t=t)
        logits = logits.requires_grad_(True)
        z_t[:, ::3] = SCDD_MASK_ID
        z_t[:, 1::3] = (x0[:, 1::3] + 5) % (V - 1)

        loss = SCDDLoss(mask_token_id=SCDD_MASK_ID, num_timesteps=1000, max_ratio=0.1)(
            logits=logits,
            target_ids=x0,
            noise_mask=z_t != x0,
            p_mask=torch.full((B, L), t),
            loss_mask=loss_mask,
            noisy_input_ids=z_t,
        )
        assert torch.isfinite(loss.total_loss)
        loss.total_loss.backward()
        assert torch.isfinite(logits.grad).all()

    def test_unsupervised_positions_are_excluded(self):
        logits, x0, z_t, loss_mask, p_mask = _scdd_batch(seed=5, t=0.6)
        z_t[:, ::2] = SCDD_MASK_ID
        loss_mask[:, L // 2 :] = 0
        loss_fn = SCDDLoss(mask_token_id=SCDD_MASK_ID, num_timesteps=1000, max_ratio=0.1)
        common = dict(
            target_ids=x0,
            noise_mask=z_t == SCDD_MASK_ID,
            p_mask=p_mask,
            loss_mask=loss_mask,
            noisy_input_ids=z_t,
            num_diffusion_tokens=int(loss_mask.sum()),
        )
        base = loss_fn(logits=logits, **common).total_loss
        perturbed = logits.clone()
        perturbed[:, L // 2 :] += 5.0
        assert torch.equal(loss_fn(logits=perturbed, **common).total_loss, base)

    def test_global_denominator_is_honoured(self):
        logits, x0, z_t, loss_mask, p_mask = _scdd_batch(seed=6, t=0.5)
        z_t[:, ::2] = SCDD_MASK_ID
        loss_fn = SCDDLoss(mask_token_id=SCDD_MASK_ID, num_timesteps=1000, max_ratio=0.1)
        common = dict(
            target_ids=x0,
            noise_mask=z_t == SCDD_MASK_ID,
            p_mask=p_mask,
            loss_mask=loss_mask,
            noisy_input_ids=z_t,
        )
        local = loss_fn(logits=logits, **common).total_loss
        halved = loss_fn(logits=logits, num_diffusion_tokens=2 * int(loss_mask.sum()), **common).total_loss
        torch.testing.assert_close(halved, local / 2, rtol=1e-5, atol=1e-7)

    def test_never_predicts_the_mask_token(self):
        """The SCDD parameterisation removes [MASK] from the denoiser domain, so
        the mask logit must not influence the loss at all."""
        logits, x0, z_t, loss_mask, p_mask = _scdd_batch(seed=7, t=0.5)
        z_t[:, ::2] = SCDD_MASK_ID
        loss_fn = SCDDLoss(mask_token_id=SCDD_MASK_ID, num_timesteps=1000, max_ratio=0.1)
        common = dict(
            target_ids=x0,
            noise_mask=z_t == SCDD_MASK_ID,
            p_mask=p_mask,
            loss_mask=loss_mask,
            noisy_input_ids=z_t,
        )
        base = loss_fn(logits=logits, **common).total_loss
        shifted = logits.clone()
        shifted[:, :, SCDD_MASK_ID] += 50.0
        torch.testing.assert_close(loss_fn(logits=shifted, **common).total_loss, base, rtol=1e-5, atol=1e-6)

    def test_caller_logits_are_not_mutated(self):
        logits, x0, z_t, loss_mask, p_mask = _scdd_batch(seed=8, t=0.5)
        snapshot = logits.clone()
        SCDDLoss(mask_token_id=SCDD_MASK_ID, num_timesteps=1000, max_ratio=0.1)(
            logits=logits,
            target_ids=x0,
            noise_mask=torch.zeros_like(x0, dtype=torch.bool),
            p_mask=p_mask,
            loss_mask=loss_mask,
            noisy_input_ids=z_t,
        )
        assert torch.equal(logits, snapshot)

    def test_requires_noisy_input_ids(self):
        logits, x0, z_t, loss_mask, p_mask = _scdd_batch(seed=9, t=0.5)
        with pytest.raises(ValueError, match="noisy_input_ids"):
            SCDDLoss(mask_token_id=SCDD_MASK_ID)(
                logits=logits,
                target_ids=x0,
                noise_mask=torch.zeros_like(x0, dtype=torch.bool),
                p_mask=p_mask,
                loss_mask=loss_mask,
            )

    def test_rejects_zero_timesteps(self):
        with pytest.raises(ValueError, match="num_timesteps"):
            SCDDLoss(mask_token_id=SCDD_MASK_ID, num_timesteps=0)

    def test_returns_dllm_loss_output(self):
        logits, x0, z_t, loss_mask, p_mask = _scdd_batch(seed=10, t=0.5)
        z_t[:, ::2] = SCDD_MASK_ID
        out = SCDDLoss(mask_token_id=SCDD_MASK_ID, max_ratio=0.1)(
            logits=logits,
            target_ids=x0,
            noise_mask=z_t == SCDD_MASK_ID,
            p_mask=p_mask,
            loss_mask=loss_mask,
            noisy_input_ids=z_t,
        )
        assert isinstance(out, DLLMLossOutput)
        torch.testing.assert_close(out.dllm_loss, out.total_loss.detach())
        assert out.draft_correct_per_pos is None and out.draft_count_per_pos is None


class TestSCDDLossDistributed:
    """Properties SCDD needs to hold under FSDP2/TP + gradient accumulation."""

    def test_grad_accumulation_matches_the_full_batch(self):
        """DP + grad-accum splits the global batch and sums per-microbatch
        losses. With the global supervised-token denominator, that sum must
        equal the single-batch loss, otherwise the gradient is mis-scaled by
        the number of microbatches."""
        torch.manual_seed(11)
        big = 6
        logits = torch.randn(big, L, V)
        x0 = torch.randint(0, V - 1, (big, L))
        z_t = x0.clone()
        z_t[:, ::2] = SCDD_MASK_ID
        z_t[:, 1::4] = (x0[:, 1::4] + 3) % (V - 1)
        loss_mask = torch.ones(big, L, dtype=torch.long)
        p_mask = torch.rand(big, 1).clamp(0.05, 0.95).expand(big, L).contiguous()
        global_denom = int(loss_mask.sum())

        loss_fn = SCDDLoss(mask_token_id=SCDD_MASK_ID, num_timesteps=1000, max_ratio=0.15)

        def _call(sl):
            return loss_fn(
                logits=logits[sl],
                target_ids=x0[sl],
                noise_mask=(z_t != x0)[sl],
                p_mask=p_mask[sl],
                loss_mask=loss_mask[sl],
                noisy_input_ids=z_t[sl],
                num_diffusion_tokens=global_denom,
            ).total_loss

        whole = _call(slice(None))
        accumulated = sum(_call(slice(i, i + 2)) for i in range(0, big, 2))
        torch.testing.assert_close(accumulated, whole, rtol=1e-5, atol=1e-6)

    def test_per_sequence_times_are_read_independently(self):
        """Each sequence carries its own diffusion time; batching sequences at
        different times must not couple them (a DP rank sees a mixed batch)."""
        torch.manual_seed(12)
        logits = torch.randn(2, L, V)
        x0 = torch.randint(0, V - 1, (2, L))
        z_t = x0.clone()
        z_t[:, ::2] = SCDD_MASK_ID
        loss_mask = torch.ones(2, L, dtype=torch.long)
        times = torch.tensor([0.2, 0.8])
        loss_fn = SCDDLoss(mask_token_id=SCDD_MASK_ID, num_timesteps=1000, max_ratio=0.15)

        def _call(sl, t):
            return loss_fn(
                logits=logits[sl],
                target_ids=x0[sl],
                noise_mask=(z_t == SCDD_MASK_ID)[sl],
                p_mask=t[:, None].expand(-1, L),
                loss_mask=loss_mask[sl],
                noisy_input_ids=z_t[sl],
                num_diffusion_tokens=int(loss_mask.sum()),
            ).total_loss

        together = _call(slice(None), times)
        apart = _call(slice(0, 1), times[:1]) + _call(slice(1, 2), times[1:])
        torch.testing.assert_close(together, apart, rtol=1e-5, atol=1e-6)

    def test_vocab_sharded_dtensor_matches_plain(self, trivial_pg):
        """TP shards logits over the vocab axis; the SCDD parameterisation and
        the sum over the non-[MASK] domain must survive the materialisation."""
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        logits, x0, z_t, loss_mask, p_mask = _scdd_batch(seed=13, t=0.5)
        z_t[:, ::2] = SCDD_MASK_ID
        loss_fn = SCDDLoss(mask_token_id=SCDD_MASK_ID, num_timesteps=1000, max_ratio=0.15)
        common = dict(
            target_ids=x0,
            noise_mask=z_t == SCDD_MASK_ID,
            p_mask=p_mask,
            loss_mask=loss_mask,
            noisy_input_ids=z_t,
        )

        plain = loss_fn(logits=logits, **common).total_loss
        mesh = init_device_mesh("cpu", (1,))
        sharded = loss_fn(logits=distribute_tensor(logits, mesh, [Shard(-1)]), **common).total_loss
        torch.testing.assert_close(sharded, plain, rtol=1e-5, atol=1e-6)


class TestSCDDLossChunking:
    """The chunked vocabulary reduction must be numerically transparent.

    The ELBO needs the model's probability of every non-[MASK] token, so it
    cannot use a fused cross-entropy kernel; the vocab-sized work is instead
    checkpointed in position chunks. Chunking changes peak memory, never the
    result — each position is independent.
    """

    @staticmethod
    def _inputs(seed=20):
        """Build a batch big enough that a small chunk size spans the batch axis.

        Returns tensors of shape ``[4, 16, V]``, ``[4, 16]`` x 3 and ``[4, 16]``.
        """
        torch.manual_seed(seed)
        big_b, big_l = 4, 16
        logits = torch.randn(big_b, big_l, V)
        x0 = torch.randint(0, V - 1, (big_b, big_l))
        z_t = x0.clone()
        z_t[:, ::3] = SCDD_MASK_ID
        z_t[:, 1::3] = (x0[:, 1::3] + 7) % (V - 1)
        loss_mask = torch.ones(big_b, big_l, dtype=torch.long)
        p_mask = torch.rand(big_b, 1).clamp(0.05, 0.95).expand(big_b, big_l).contiguous()
        return logits, x0, z_t, loss_mask, p_mask

    def _run(self, chunk_size, logits, x0, z_t, loss_mask, p_mask):
        logits = logits.clone().requires_grad_(True)
        loss_fn = SCDDLoss(mask_token_id=SCDD_MASK_ID, num_timesteps=1000, max_ratio=0.15, chunk_size=chunk_size)
        out = loss_fn(
            logits=logits,
            target_ids=x0,
            noise_mask=z_t != x0,
            p_mask=p_mask,
            loss_mask=loss_mask,
            noisy_input_ids=z_t,
            num_diffusion_tokens=int(loss_mask.sum()),
        )
        out.total_loss.backward()
        return out.total_loss.detach(), logits.grad

    @pytest.mark.parametrize("chunk_size", [1, 7, 32, 1024])
    def test_matches_the_unchunked_result(self, chunk_size):
        """Chunk boundaries that split a sequence, align with it, and exceed the
        whole batch must all give the same loss and the same gradient."""
        args = self._inputs()
        ref_loss, ref_grad = self._run(None, *args)
        loss, grad = self._run(chunk_size, *args)
        torch.testing.assert_close(loss, ref_loss, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(grad, ref_grad, rtol=1e-5, atol=1e-7)

    def test_gradient_reaches_every_supervised_position(self):
        """Checkpoint recompute must not drop gradient for chunks after the
        first — a stale-boundary bug would leave later positions at zero."""
        logits, x0, z_t, loss_mask, p_mask = self._inputs(seed=21)
        _, grad = self._run(7, logits, x0, z_t, loss_mask, p_mask)
        per_position = grad.abs().sum(dim=-1)
        assert (per_position > 0).all(), f"zero-gradient positions: {(per_position == 0).nonzero().tolist()}"

    def test_rejects_nonpositive_chunk_size(self):
        with pytest.raises(ValueError, match="chunk_len"):
            SCDDLoss(mask_token_id=SCDD_MASK_ID, chunk_size=0)

    def test_defaults_to_chunking(self):
        assert SCDDLoss(mask_token_id=SCDD_MASK_ID).chunk_size == 1024
        assert SCDDLoss(mask_token_id=SCDD_MASK_ID, chunk_size=None).chunk_size is None
