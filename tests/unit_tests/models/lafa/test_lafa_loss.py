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

"""Tests for Lafa's losses and flow mask."""

import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components.models.lafa.loss import LafaLoss, lafa_flow_mask

pytestmark = pytest.mark.cpu_only

V = 32  # vocabulary size


# ---------------------------------------------------------------------------
# LafaLoss
# ---------------------------------------------------------------------------

LAFA_LENGTH, LAFA_BLOCK, LAFA_HIDDEN = 12, 4, 6


def _lafa_batch(prompt_lengths, *, seed=0):
    """LafaLoss inputs for one row per prompt length: packed logits ``[B, 2 * 12, V]``, answers after the prompt."""
    generator = torch.Generator().manual_seed(seed)
    rows = len(prompt_lengths)
    answer_mask = torch.arange(LAFA_LENGTH).expand(rows, -1) >= torch.tensor(prompt_lengths).unsqueeze(1)
    return {
        "logits": torch.randn(rows, 2 * LAFA_LENGTH, V, generator=generator),
        "target_ids": torch.randint(0, V, (rows, LAFA_LENGTH), generator=generator),
        "answer_mask": answer_mask,
        "flow_mask": lafa_flow_mask(answer_mask, LAFA_BLOCK),
        "clean_embeddings": torch.randn(rows, LAFA_LENGTH, LAFA_HIDDEN, generator=generator),
        "expected_embeddings": torch.randn(rows, LAFA_LENGTH, LAFA_HIDDEN, generator=generator),
    }


class TestLafaFlowMask:
    def test_keeps_answer_positions_of_whole_answer_blocks(self):
        answer = torch.tensor(
            [[0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool
        )
        expected = torch.tensor(
            [[0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.bool
        )

        assert torch.equal(lafa_flow_mask(answer, LAFA_BLOCK), expected)

    @pytest.mark.parametrize(
        ("answer_mask", "match"),
        [
            pytest.param(torch.ones(1, 8, dtype=torch.long), "must be bool", id="not-bool"),
            pytest.param(torch.ones(1, 6, dtype=torch.bool), "multiple of block_size", id="misaligned"),
            pytest.param(torch.ones(1, 2, dtype=torch.bool), "multiple of block_size", id="short"),
        ],
    )
    def test_rejects_invalid_masks(self, answer_mask, match):
        with pytest.raises(ValueError, match=match):
            lafa_flow_mask(answer_mask, LAFA_BLOCK)


class TestLafaLoss:
    def test_losses_follow_their_definitions(self):
        inputs = _lafa_batch([2, 5], seed=1)
        inputs["logits"].requires_grad_(True)
        inputs["expected_embeddings"].requires_grad_(True)
        loss_fn = LafaLoss(flow_ce_weight=0.7, ar_loss=True, ar_loss_weight=0.3, denoise_mse_weight=0.2)

        out = loss_fn(**inputs)

        logits, targets, flow_mask = inputs["logits"].detach(), inputs["target_ids"], inputs["flow_mask"]
        clean_logits, noisy_logits = logits[:, :LAFA_LENGTH], logits[:, LAFA_LENGTH:]
        token_ce = F.cross_entropy(noisy_logits.transpose(1, 2), targets, reduction="none")
        flow_ce = token_ce[flow_mask].mean()
        # The clean half predicts the next token, at answer positions.
        ar_targets = targets[:, 1:].masked_fill(~inputs["answer_mask"][:, 1:], -100)
        ar = F.cross_entropy(clean_logits[:, :-1].transpose(1, 2), ar_targets, ignore_index=-100)
        squared_error = ((inputs["expected_embeddings"].detach() - inputs["clean_embeddings"]) ** 2).sum(dim=-1)
        mse = squared_error[flow_mask].mean()
        torch.testing.assert_close(out.flow_ce_loss, flow_ce)
        torch.testing.assert_close(out.ar_loss, ar)
        torch.testing.assert_close(out.denoise_mse_loss, mse)
        torch.testing.assert_close(out.total_loss.detach(), 0.7 * flow_ce + 0.3 * ar + 0.2 * mse)
        torch.testing.assert_close(out.dllm_loss, 0.7 * flow_ce + 0.2 * mse)
        torch.testing.assert_close(out.flow_token_loss[flow_mask], (0.7 * token_ce + 0.2 * squared_error)[flow_mask])
        reported = (out.dllm_loss, out.flow_ce_loss, out.ar_loss, out.denoise_mse_loss, out.flow_token_loss)
        assert not any(value.requires_grad for value in reported)
        out.total_loss.backward()
        assert inputs["logits"].grad[:, :LAFA_LENGTH].any() and inputs["logits"].grad[:, LAFA_LENGTH:].any()
        assert inputs["expected_embeddings"].grad.any()

    def test_global_counts_make_micro_batches_sum_to_the_whole_batch(self):
        """NeMo divides each micro-batch's token sums by the step's counts, so the micro-batch losses add up to the
        whole batch's. The original divides by each micro-batch's own counts and averages the micro-batches, which
        differs when they hold different numbers of answer tokens (here 8 and 4 flow tokens, 10 and 7 AR tokens)."""
        loss_fn = LafaLoss(ar_loss=True, ar_loss_weight=0.5, denoise_mse_weight=0.25)
        whole = _lafa_batch([2, 5], seed=3)
        micro_batches = [{key: value[row : row + 1] for key, value in whole.items()} for row in range(2)]
        num_flow_tokens = int(whole["flow_mask"].sum())
        num_ar_tokens = int(whole["answer_mask"][:, 1:].sum())

        accumulated = sum(
            loss_fn(**batch, num_flow_tokens=num_flow_tokens, num_ar_tokens=num_ar_tokens).total_loss
            for batch in micro_batches
        )
        original = sum(loss_fn(**batch).total_loss for batch in micro_batches) / len(micro_batches)
        expected = loss_fn(**whole).total_loss

        assert [int(batch["flow_mask"].sum()) for batch in micro_batches] == [8, 4]
        torch.testing.assert_close(accumulated, expected, rtol=1e-6, atol=1e-6)
        assert not torch.allclose(original, expected, rtol=1e-3, atol=0.0)

    def test_disabled_flow_cross_entropy_is_reported_but_not_trained(self):
        inputs = _lafa_batch([2, 5], seed=2)
        inputs["logits"].requires_grad_(True)

        out = LafaLoss(flow_ce_enable=False, ar_loss=True)(**inputs)
        out.total_loss.backward()

        assert out.flow_ce_loss > 0
        torch.testing.assert_close(out.total_loss.detach(), out.ar_loss)
        assert not out.flow_token_loss.any()
        assert not inputs["logits"].grad[:, LAFA_LENGTH:].any()

    def test_optional_losses_are_left_out(self):
        inputs = {**_lafa_batch([2, 5], seed=4), "expected_embeddings": None}

        out = LafaLoss(flow_ce_weight=0.5)(**inputs)

        assert out.ar_loss is None and out.denoise_mse_loss is None
        torch.testing.assert_close(out.total_loss, 0.5 * out.flow_ce_loss)
        torch.testing.assert_close(out.dllm_loss, out.total_loss)

    def test_answers_without_a_whole_block_train_only_the_ar_loss(self):
        inputs = _lafa_batch([9, 10], seed=5)
        assert not inputs["flow_mask"].any()

        out = LafaLoss(ar_loss=True, denoise_mse_weight=1.0)(**inputs)

        assert out.flow_ce_loss == 0 and out.denoise_mse_loss == 0
        assert out.ar_loss > 0
        torch.testing.assert_close(out.total_loss, out.ar_loss)

    def test_denoising_needs_expected_embeddings(self):
        inputs = {**_lafa_batch([2, 5]), "expected_embeddings": None}

        with pytest.raises(ValueError, match="expected_embeddings"):
            LafaLoss(denoise_mse_weight=1.0)(**inputs)

    @pytest.mark.parametrize(
        ("change", "match"),
        [
            pytest.param({"logits": torch.zeros(2, LAFA_LENGTH, V)}, "logits must have shape", id="unpacked-logits"),
            pytest.param(
                {"answer_mask": torch.ones(2, LAFA_LENGTH, dtype=torch.long)}, "answer_mask must be", id="answer-dtype"
            ),
            pytest.param(
                {"flow_mask": torch.ones(2, LAFA_LENGTH - 1, dtype=torch.bool)}, "flow_mask must be", id="flow-shape"
            ),
        ],
    )
    def test_rejects_mismatched_inputs(self, change, match):
        with pytest.raises(ValueError, match=match):
            LafaLoss()(**{**_lafa_batch([2, 5]), **change})


class TestLafaFlowTokenLoss:
    def test_equals_the_forward_pass_per_token_loss_without_gradient(self):
        inputs = _lafa_batch([2, 5], seed=7)
        loss_fn = LafaLoss(flow_ce_weight=0.7, ar_loss=True, denoise_mse_weight=0.2)
        inputs["logits"].requires_grad_(True)

        token_loss = loss_fn.flow_token_loss(
            inputs["logits"],
            target_ids=inputs["target_ids"],
            clean_embeddings=inputs["clean_embeddings"],
            expected_embeddings=inputs["expected_embeddings"],
        )

        assert not token_loss.requires_grad and token_loss.dtype == torch.float32
        torch.testing.assert_close(token_loss, loss_fn(**inputs).flow_token_loss)

    def test_disabled_cross_entropy_and_zero_denoising_leave_zero(self):
        inputs = _lafa_batch([2, 5], seed=8)

        token_loss = LafaLoss(flow_ce_enable=False).flow_token_loss(
            inputs["logits"],
            target_ids=inputs["target_ids"],
            clean_embeddings=inputs["clean_embeddings"],
            expected_embeddings=None,
        )

        assert not token_loss.any()

    def test_rejects_unpacked_logits_and_missing_expected_embeddings(self):
        inputs = _lafa_batch([2, 5])
        common = dict(
            target_ids=inputs["target_ids"], clean_embeddings=inputs["clean_embeddings"], expected_embeddings=None
        )

        with pytest.raises(ValueError, match="logits must have shape"):
            LafaLoss().flow_token_loss(inputs["logits"][:, :LAFA_LENGTH], **common)
        with pytest.raises(ValueError, match="expected_embeddings"):
            LafaLoss(denoise_mse_weight=1.0).flow_token_loss(inputs["logits"], **common)
