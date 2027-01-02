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
"""Unit tests for :mod:`nemo_automodel.components.loss.infonce`."""

import pytest
import torch

from nemo_automodel.components.loss.infonce import (
    InfoNCEDistillLoss,
    InfoNCELoss,
    infonce_distill_loss,
    infonce_loss,
)

# Relaxed tolerance: these tests target code coverage / finiteness, not exact numerics.
ATOL = 1e-3


def _grads_finite(*tensors: torch.Tensor) -> bool:
    return all(t.grad is not None and torch.isfinite(t.grad).all() for t in tensors)


# ---------------------------------------------------------------------------
# infonce_loss
# ---------------------------------------------------------------------------
def test_infonce_loss_basic_in_batch():
    torch.manual_seed(0)
    q = torch.randn(4, 8, requires_grad=True)
    d = torch.randn(4, 8, requires_grad=True)

    loss = infonce_loss(q, d)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert _grads_finite(q, d)


def test_infonce_loss_with_hard_negatives():
    torch.manual_seed(0)
    q = torch.randn(3, 8, requires_grad=True)
    d = torch.randn(3, 8, requires_grad=True)
    n = torch.randn(3, 4, 8, requires_grad=True)

    loss = infonce_loss(q, d, hard_negatives=n)

    assert torch.isfinite(loss)
    loss.backward()
    assert _grads_finite(q, d, n)


@pytest.mark.parametrize("direction", ["q2d", "d2q", "symmetric"])
def test_infonce_loss_directions(direction):
    torch.manual_seed(0)
    q = torch.randn(4, 8)
    d = torch.randn(4, 8)
    n = torch.randn(4, 2, 8)

    loss = infonce_loss(q, d, hard_negatives=n, direction=direction)

    assert torch.isfinite(loss)


def test_infonce_loss_no_in_batch_requires_negatives():
    q = torch.randn(4, 8)
    d = torch.randn(4, 8)

    with pytest.raises(ValueError, match="no negatives provided"):
        infonce_loss(q, d, use_in_batch_negatives=False)


def test_infonce_loss_no_in_batch_with_hard_negatives():
    torch.manual_seed(0)
    q = torch.randn(4, 8)
    d = torch.randn(4, 8)
    n = torch.randn(4, 3, 8)

    loss = infonce_loss(q, d, hard_negatives=n, use_in_batch_negatives=False)

    assert torch.isfinite(loss)


@pytest.mark.parametrize("direction", ["d2q", "symmetric"])
def test_infonce_loss_no_in_batch_rejects_document_side_direction(direction):
    """``d2q`` can only draw candidates from the batch, so dropping them is not a valid config."""
    torch.manual_seed(0)
    q = torch.randn(4, 8)
    d = torch.randn(4, 8)
    n = torch.randn(4, 3, 8)

    with pytest.raises(ValueError, match="no candidates at all"):
        infonce_loss(q, d, hard_negatives=n, direction=direction, use_in_batch_negatives=False)


@pytest.mark.parametrize(
    "direction, use_in_batch_negatives",
    [("q2d", True), ("q2d", False), ("d2q", True), ("symmetric", True)],
)
def test_infonce_loss_accepted_configs_score_real_candidates(direction, use_in_batch_negatives):
    """Every accepted config must score >1 candidate: a 1-class CE is 0 with no gradient."""
    torch.manual_seed(0)
    q = torch.randn(4, 8, requires_grad=True)
    d = torch.randn(4, 8, requires_grad=True)
    n = torch.randn(4, 3, 8, requires_grad=True)

    loss = infonce_loss(
        q,
        d,
        hard_negatives=n,
        direction=direction,
        use_in_batch_negatives=use_in_batch_negatives,
    )
    loss.backward()

    assert loss.item() > 0.0
    assert q.grad.abs().sum().item() > 0.0
    assert d.grad.abs().sum().item() > 0.0


def test_infonce_loss_without_normalize():
    torch.manual_seed(0)
    q = torch.randn(4, 8)
    d = torch.randn(4, 8)

    loss = infonce_loss(q, d, normalize=False)

    assert torch.isfinite(loss)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"queries": torch.randn(2, 3, 4), "documents": torch.randn(2, 3, 4)}, "must be 2-D"),
        ({"queries": torch.randn(4, 8), "documents": torch.randn(4, 16)}, "must equal"),
        ({"queries": torch.randn(4, 8), "documents": torch.randn(4, 8), "direction": "bogus"}, "unknown direction"),
    ],
)
def test_infonce_loss_validation_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        infonce_loss(**kwargs)


def test_infonce_loss_hard_negatives_shape_error():
    q = torch.randn(4, 8)
    d = torch.randn(4, 8)
    n = torch.randn(4, 2, 16)  # wrong hidden dim

    with pytest.raises(ValueError, match="hard_negatives must be"):
        infonce_loss(q, d, hard_negatives=n)


def test_infonce_loss_hard_negatives_mask_shape_error():
    q = torch.randn(4, 8)
    d = torch.randn(4, 8)
    n = torch.randn(4, 2, 8)
    mask = torch.ones(4, 3, dtype=torch.long)  # K mismatch

    with pytest.raises(ValueError, match="hard_negatives_mask must be"):
        infonce_loss(q, d, hard_negatives=n, hard_negatives_mask=mask)


def test_infonce_loss_ragged_mask_ignores_padding():
    """Padded hard negatives (mask == 0) must not change the loss value."""
    torch.manual_seed(0)
    q = torch.randn(1, 8)
    d = torch.randn(1, 8)
    real = torch.randn(1, 2, 8)
    pad = torch.randn(1, 2, 8)  # arbitrary junk in padded slots

    full = torch.cat([real, pad], dim=1)
    mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.long)

    loss_full = infonce_loss(q, d, hard_negatives=full, hard_negatives_mask=mask)
    loss_real = infonce_loss(q, d, hard_negatives=real)

    assert torch.isfinite(loss_full)
    assert torch.allclose(loss_full, loss_real, atol=ATOL)


def test_infonce_loss_ragged_mask_finite_gradients():
    torch.manual_seed(0)
    q = torch.randn(3, 8, requires_grad=True)
    d = torch.randn(3, 8, requires_grad=True)
    n = torch.randn(3, 4, 8, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.long)

    loss = infonce_loss(q, d, hard_negatives=n, hard_negatives_mask=mask)

    assert torch.isfinite(loss)
    loss.backward()
    assert _grads_finite(q, d, n)


# ---------------------------------------------------------------------------
# infonce_distill_loss
# ---------------------------------------------------------------------------
def _distill_inputs(seed=0, batch=4, ds=8, dt=8, k=3, requires_grad=False):
    torch.manual_seed(seed)
    s_q = torch.randn(batch, ds, requires_grad=requires_grad)
    s_d = torch.randn(batch, ds, requires_grad=requires_grad)
    t_q = torch.randn(batch, dt)
    t_d = torch.randn(batch, dt)
    s_n = torch.randn(batch, k, ds, requires_grad=requires_grad)
    t_n = torch.randn(batch, k, dt)
    return s_q, s_d, t_q, t_d, s_n, t_n


@pytest.mark.parametrize("divergence", ["kl", "ce", "mse"])
def test_distill_loss_basic(divergence):
    s_q, s_d, t_q, t_d, s_n, t_n = _distill_inputs(requires_grad=True)

    loss = infonce_distill_loss(
        s_q,
        s_d,
        t_q,
        t_d,
        student_hard_negatives=s_n,
        teacher_hard_negatives=t_n,
        divergence=divergence,
    )

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert _grads_finite(s_q, s_d, s_n)


@pytest.mark.parametrize("divergence", ["kl", "ce", "mse"])
def test_distill_loss_different_student_teacher_dims(divergence):
    s_q, s_d, t_q, t_d, s_n, t_n = _distill_inputs(ds=8, dt=16, requires_grad=True)

    loss = infonce_distill_loss(
        s_q,
        s_d,
        t_q,
        t_d,
        student_hard_negatives=s_n,
        teacher_hard_negatives=t_n,
        divergence=divergence,
    )

    assert torch.isfinite(loss)


@pytest.mark.parametrize("direction", ["q2d", "d2q", "symmetric"])
def test_distill_loss_directions(direction):
    s_q, s_d, t_q, t_d, s_n, t_n = _distill_inputs()

    loss = infonce_distill_loss(
        s_q,
        s_d,
        t_q,
        t_d,
        student_hard_negatives=s_n,
        teacher_hard_negatives=t_n,
        direction=direction,
    )

    assert torch.isfinite(loss)


@pytest.mark.parametrize("divergence", ["kl", "mse"])
def test_distill_loss_zero_when_student_matches_teacher(divergence):
    """KL(p||p) and MSE(p,p) vanish when student logits equal teacher logits."""
    torch.manual_seed(0)
    emb_q = torch.randn(4, 8)
    emb_d = torch.randn(4, 8)
    neg = torch.randn(4, 3, 8)

    loss = infonce_distill_loss(
        emb_q.clone(),
        emb_d.clone(),
        emb_q.clone(),
        emb_d.clone(),
        student_hard_negatives=neg.clone(),
        teacher_hard_negatives=neg.clone(),
        divergence=divergence,
    )

    assert torch.allclose(loss, torch.zeros(()), atol=ATOL)


def test_distill_loss_teacher_gets_no_gradient():
    s_q, s_d, _, _, s_n, _ = _distill_inputs(requires_grad=True)
    t_q = torch.randn(4, 8, requires_grad=True)
    t_d = torch.randn(4, 8, requires_grad=True)
    t_n = torch.randn(4, 3, 8, requires_grad=True)

    loss = infonce_distill_loss(
        s_q,
        s_d,
        t_q,
        t_d,
        student_hard_negatives=s_n,
        teacher_hard_negatives=t_n,
        divergence="kl",
    )
    loss.backward()

    assert t_q.grad is None
    assert t_d.grad is None
    assert t_n.grad is None


@pytest.mark.parametrize("divergence", ["kl", "ce", "mse"])
def test_distill_loss_ragged_mask_ignores_padding(divergence):
    """Padded negatives must contribute nothing for every divergence."""
    torch.manual_seed(1)
    s_q = torch.randn(1, 8)
    s_d = torch.randn(1, 8)
    t_q = torch.randn(1, 8)
    t_d = torch.randn(1, 8)
    s_real = torch.randn(1, 2, 8)
    t_real = torch.randn(1, 2, 8)
    s_pad = torch.randn(1, 2, 8)
    t_pad = torch.randn(1, 2, 8)

    s_full = torch.cat([s_real, s_pad], dim=1)
    t_full = torch.cat([t_real, t_pad], dim=1)
    mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.long)

    loss_full = infonce_distill_loss(
        s_q,
        s_d,
        t_q,
        t_d,
        student_hard_negatives=s_full,
        teacher_hard_negatives=t_full,
        hard_negatives_mask=mask,
        divergence=divergence,
    )
    loss_real = infonce_distill_loss(
        s_q,
        s_d,
        t_q,
        t_d,
        student_hard_negatives=s_real,
        teacher_hard_negatives=t_real,
        divergence=divergence,
    )

    assert torch.isfinite(loss_full)
    assert torch.allclose(loss_full, loss_real, atol=ATOL)


@pytest.mark.parametrize("divergence", ["kl", "ce", "mse"])
def test_distill_loss_ragged_mask_finite_loss_and_gradients(divergence):
    """Regression: ragged batches must not produce NaN loss or NaN gradients."""
    s_q, s_d, t_q, t_d, s_n, t_n = _distill_inputs(batch=3, k=4, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.long)

    loss = infonce_distill_loss(
        s_q,
        s_d,
        t_q,
        t_d,
        student_hard_negatives=s_n,
        teacher_hard_negatives=t_n,
        hard_negatives_mask=mask,
        divergence=divergence,
    )

    assert torch.isfinite(loss)
    loss.backward()
    assert _grads_finite(s_q, s_d, s_n)


def test_distill_loss_ragged_all_padded_row_is_finite():
    """A row whose hard negatives are all padded still yields a finite loss."""
    s_q, s_d, t_q, t_d, s_n, t_n = _distill_inputs(batch=2, k=3, requires_grad=True)
    mask = torch.tensor([[1, 1, 1], [0, 0, 0]], dtype=torch.long)

    loss = infonce_distill_loss(
        s_q,
        s_d,
        t_q,
        t_d,
        student_hard_negatives=s_n,
        teacher_hard_negatives=t_n,
        hard_negatives_mask=mask,
        divergence="kl",
    )

    assert torch.isfinite(loss)
    loss.backward()
    assert _grads_finite(s_q, s_d, s_n)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"student_queries": torch.randn(2, 3, 4)}, "student embeddings must be 2-D"),
        ({"teacher_queries": torch.randn(2, 3, 4)}, "teacher embeddings must be 2-D"),
        ({"student_documents": torch.randn(4, 16)}, "student query/doc shapes must match"),
        ({"teacher_documents": torch.randn(4, 16)}, "teacher query/doc shapes must match"),
        ({"teacher_queries": torch.randn(3, 8), "teacher_documents": torch.randn(3, 8)}, "batch sizes must match"),
        ({"direction": "bogus"}, "unknown direction"),
        ({"divergence": "bogus"}, "unknown divergence"),
    ],
)
def test_distill_loss_validation_errors(overrides, match):
    base = dict(
        student_queries=torch.randn(4, 8),
        student_documents=torch.randn(4, 8),
        teacher_queries=torch.randn(4, 8),
        teacher_documents=torch.randn(4, 8),
    )
    base.update(overrides)
    with pytest.raises(ValueError, match=match):
        infonce_distill_loss(**base)


def test_distill_loss_requires_teacher_hard_negatives():
    s_q, s_d, t_q, t_d, s_n, _ = _distill_inputs()

    with pytest.raises(ValueError, match="teacher_hard_negatives required"):
        infonce_distill_loss(s_q, s_d, t_q, t_d, student_hard_negatives=s_n)


def test_distill_loss_no_negatives_error():
    s_q, s_d, t_q, t_d, _, _ = _distill_inputs()

    with pytest.raises(ValueError, match="no negatives available"):
        infonce_distill_loss(s_q, s_d, t_q, t_d, use_in_batch_negatives=False)


@pytest.mark.parametrize("direction", ["d2q", "symmetric"])
def test_distill_loss_no_in_batch_rejects_document_side_direction(direction):
    """The document-to-query candidate set is the batch; without it the divergence is 0."""
    s_q, s_d, t_q, t_d, s_n, t_n = _distill_inputs()

    with pytest.raises(ValueError, match="a single candidate"):
        infonce_distill_loss(
            s_q,
            s_d,
            t_q,
            t_d,
            student_hard_negatives=s_n,
            teacher_hard_negatives=t_n,
            direction=direction,
            use_in_batch_negatives=False,
        )


@pytest.mark.parametrize(
    "direction, use_in_batch_negatives",
    [("q2d", True), ("q2d", False), ("d2q", True), ("symmetric", True)],
)
def test_distill_loss_accepted_configs_score_real_candidates(direction, use_in_batch_negatives):
    """A degenerate 1-candidate set makes both distributions one-hot and the divergence 0."""
    s_q, s_d, t_q, t_d, s_n, t_n = _distill_inputs(requires_grad=True)

    loss = infonce_distill_loss(
        s_q,
        s_d,
        t_q,
        t_d,
        student_hard_negatives=s_n,
        teacher_hard_negatives=t_n,
        direction=direction,
        use_in_batch_negatives=use_in_batch_negatives,
    )
    loss.backward()

    assert loss.item() > 0.0
    assert s_q.grad.abs().sum().item() > 0.0
    assert s_d.grad.abs().sum().item() > 0.0


# ---------------------------------------------------------------------------
# InfoNCELoss module
# ---------------------------------------------------------------------------
def test_infonce_module_forward():
    torch.manual_seed(0)
    loss_fn = InfoNCELoss()
    q = torch.randn(4, 8)
    d = torch.randn(4, 8)

    loss = loss_fn(q, d)

    assert torch.isfinite(loss)


def test_infonce_module_surfaces_document_side_direction_conflict():
    """The recipe builds this module straight from YAML, so the config path must fail loudly."""
    torch.manual_seed(0)
    loss_fn = InfoNCELoss(direction="symmetric", use_in_batch_negatives=False)
    q = torch.randn(4, 8)
    d = torch.randn(4, 8)
    n = torch.randn(4, 3, 8)

    with pytest.raises(ValueError, match="no candidates at all"):
        loss_fn(q, d, hard_negatives=n)


def test_infonce_module_rejects_nonpositive_temperature():
    with pytest.raises(ValueError, match="temperature must be > 0"):
        InfoNCELoss(temperature=0.0)


def test_infonce_module_fixed_temperature_buffer():
    loss_fn = InfoNCELoss(temperature=0.07)

    assert loss_fn.log_inv_tau is None
    assert torch.allclose(loss_fn.current_temperature(), torch.tensor(0.07), atol=ATOL)


def test_infonce_module_learnable_temperature():
    loss_fn = InfoNCELoss(temperature=0.05, learnable_temperature=True)

    assert isinstance(loss_fn.log_inv_tau, torch.nn.Parameter)
    assert torch.allclose(loss_fn.current_temperature(), torch.tensor(0.05), atol=ATOL)


@pytest.mark.parametrize("direction, in_batch", [("q2d", False), ("q2d", True), ("symmetric", True)])
@pytest.mark.parametrize("mask_kind", ["all_valid", "ragged", "all_padding"])
def test_infonce_learnable_temperature_with_masked_negatives(direction, in_batch, mask_kind):
    torch.manual_seed(42)
    inputs = [torch.randn(*shape, requires_grad=True) for shape in [(3, 8), (3, 8), (3, 2, 8)]]
    mask = torch.tensor([[1, 0], [0, 0], [1, 1]], dtype=torch.bool)
    if mask_kind == "all_valid":
        mask.fill_(True)
    elif mask_kind == "all_padding":
        mask.fill_(False)
    loss_fn = InfoNCELoss(
        temperature=0.2,
        learnable_temperature=True,
        direction=direction,
        use_in_batch_negatives=in_batch,
        cross_device_negatives=False,
    )
    reference_inputs = [x.detach().clone().requires_grad_() for x in inputs]
    log_inv_tau = loss_fn.log_inv_tau.detach().clone().requires_grad_()
    q, d, negatives = [torch.nn.functional.normalize(x, dim=-1) for x in reference_inputs]

    def reference_side(query, docs, include_negatives):
        losses = []
        for i in range(len(query)):
            candidates = docs if in_batch else docs[i : i + 1]
            if include_negatives:
                candidates = torch.cat([candidates, negatives[i, mask[i]]])
            scores = (candidates @ query[i]) * log_inv_tau.exp()
            positive = i if in_batch else 0
            losses.append(torch.logsumexp(scores, dim=0) - scores[positive])
        return torch.stack(losses).mean()

    expected = reference_side(q, d, True)
    if direction == "symmetric":
        expected = (expected + reference_side(d, q, False)) / 2
    expected.backward()
    actual = loss_fn(*inputs, hard_negatives_mask=mask)
    actual.backward()

    torch.testing.assert_close(actual, expected)
    assert torch.isfinite(loss_fn.log_inv_tau.grad)
    torch.testing.assert_close(loss_fn.log_inv_tau.grad, log_inv_tau.grad)
    for actual_input, reference_input in zip(inputs, reference_inputs):
        torch.testing.assert_close(actual_input.grad, reference_input.grad)


# ---------------------------------------------------------------------------
# InfoNCEDistillLoss module
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("divergence", ["kl", "ce", "mse"])
@pytest.mark.parametrize("direction, in_batch", [("q2d", False), ("q2d", True), ("symmetric", True)])
@pytest.mark.parametrize("mask_kind", ["all_valid", "ragged", "all_padding"])
def test_distill_learnable_temperature_with_masked_negatives(divergence, direction, in_batch, mask_kind):
    s_q, s_d, t_q, t_d, s_n, t_n = _distill_inputs(seed=42, batch=3, k=2, requires_grad=True)
    temperature = torch.tensor(0.2, requires_grad=True)
    mask = torch.tensor([[1, 0], [0, 0], [1, 1]], dtype=torch.bool)
    if mask_kind == "all_valid":
        mask.fill_(True)
    elif mask_kind == "all_padding":
        mask.fill_(False)

    reference_inputs = [x.detach().clone().requires_grad_() for x in (s_q, s_d, s_n)]
    reference_temperature = temperature.detach().clone().requires_grad_()
    sq, sd, sn = [torch.nn.functional.normalize(x, dim=-1) for x in reference_inputs]
    tq, td, tn = [torch.nn.functional.normalize(x, dim=-1) for x in (t_q, t_d, t_n)]

    def reference_side(s_query, s_docs, t_query, t_docs, include_negatives):
        """Compare distributions after physically removing padded candidates.

        Args:
            s_query: Tensor of shape [batch, student_hidden].
            s_docs: Tensor of shape [batch, student_hidden].
            t_query: Tensor of shape [batch, teacher_hidden].
            t_docs: Tensor of shape [batch, teacher_hidden].
            include_negatives: Whether to include per-query document negatives.

        Returns:
            Scalar Tensor: mean divergence over the batch.
        """
        losses = []
        for i in range(len(s_query)):
            s_candidates = s_docs if in_batch else s_docs[i : i + 1]
            t_candidates = t_docs if in_batch else t_docs[i : i + 1]
            if include_negatives:
                s_candidates = torch.cat([s_candidates, sn[i, mask[i]]])
                t_candidates = torch.cat([t_candidates, tn[i, mask[i]]])
            log_s = torch.log_softmax((s_candidates @ s_query[i]) / reference_temperature, dim=0)
            with torch.no_grad():
                log_t = torch.log_softmax((t_candidates @ t_query[i]) / reference_temperature, dim=0)
            if divergence == "kl":
                value = torch.nn.functional.kl_div(log_s, log_t, log_target=True, reduction="sum")
            elif divergence == "ce":
                value = -(log_t.exp() * log_s).sum()
            else:
                value = torch.nn.functional.mse_loss(log_s.exp(), log_t.exp(), reduction="sum")
            losses.append(value)
        return torch.stack(losses).mean()

    expected = reference_side(sq, sd, tq, td, True)
    if direction == "symmetric":
        expected = (expected + reference_side(sd, sq, td, tq, False)) / 2
    expected.backward()
    actual = infonce_distill_loss(
        s_q,
        s_d,
        t_q,
        t_d,
        s_n,
        t_n,
        hard_negatives_mask=mask,
        temperature=temperature,
        direction=direction,
        use_in_batch_negatives=in_batch,
        divergence=divergence,
    )
    actual.backward()

    assert torch.isfinite(actual)
    assert torch.isfinite(temperature.grad)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(temperature.grad, reference_temperature.grad)
    for actual_input, reference_input in zip((s_q, s_d, s_n), reference_inputs):
        torch.testing.assert_close(actual_input.grad, reference_input.grad)


def test_infonce_distill_module_forward():
    s_q, s_d, t_q, t_d, s_n, t_n = _distill_inputs()
    loss_fn = InfoNCEDistillLoss(divergence="kl")

    loss = loss_fn(
        s_q,
        s_d,
        t_q,
        t_d,
        student_hard_negatives=s_n,
        teacher_hard_negatives=t_n,
    )

    assert torch.isfinite(loss)


def test_infonce_distill_module_rejects_nonpositive_temperature():
    with pytest.raises(ValueError, match="temperature must be > 0"):
        InfoNCEDistillLoss(temperature=-1.0)


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("direction", ["q2d", "symmetric"])
@pytest.mark.parametrize("all_padding", [False, True])
@pytest.mark.parametrize("learnable_temperature", [False, True])
def test_infonce_zero_padding_gradient_parity(
    dtype: torch.dtype,
    direction: str,
    all_padding: bool,
    learnable_temperature: bool,
) -> None:
    """Masked zero padding must preserve loss and gradients."""
    queries = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=dtype)
    documents = torch.tensor([[0.8, 0.6], [0.6, 0.8]], dtype=dtype)
    real_negatives = torch.tensor([[[0.0, 1.0]], [[1.0, 0.0]]], dtype=dtype)

    criterion = InfoNCELoss(
        temperature=0.5,
        learnable_temperature=learnable_temperature,
        direction=direction,
        normalize=True,
        use_in_batch_negatives=True,
        cross_device_negatives=False,
    )

    q_ref = queries.clone().requires_grad_()
    d_ref = documents.clone().requires_grad_()
    n_ref = None if all_padding else real_negatives.clone().requires_grad_()

    loss_ref = criterion(q_ref, d_ref, hard_negatives=n_ref)
    loss_ref.backward()

    assert _grads_finite(q_ref, d_ref)
    if n_ref is not None:
        assert _grads_finite(n_ref)

    tau_ref_grad = None
    if learnable_temperature:
        assert criterion.log_inv_tau is not None
        assert _grads_finite(criterion.log_inv_tau)
        tau_ref_grad = criterion.log_inv_tau.grad.clone()

    criterion.zero_grad(set_to_none=True)

    q = queries.clone().requires_grad_()
    d = documents.clone().requires_grad_()

    if all_padding:
        n = torch.zeros(2, 2, 2, dtype=dtype).requires_grad_()
        mask = torch.zeros(2, 2, dtype=torch.long)
    else:
        n = torch.cat(
            [real_negatives, torch.zeros_like(real_negatives)],
            dim=1,
        ).requires_grad_()
        mask = torch.tensor([[1, 0], [1, 0]])

    loss = criterion(q, d, hard_negatives=n, hard_negatives_mask=mask)
    loss.backward()

    assert torch.isfinite(loss)
    assert _grads_finite(q, d, n)
    torch.testing.assert_close(loss, loss_ref)
    torch.testing.assert_close(q.grad, q_ref.grad)
    torch.testing.assert_close(d.grad, d_ref.grad)

    if all_padding:
        torch.testing.assert_close(n.grad, torch.zeros_like(n.grad), atol=0, rtol=0)
    else:
        torch.testing.assert_close(n.grad[:, :1], n_ref.grad)
        torch.testing.assert_close(
            n.grad[:, 1:],
            torch.zeros_like(n.grad[:, 1:]),
            atol=0,
            rtol=0,
        )

    if learnable_temperature:
        assert criterion.log_inv_tau is not None
        assert _grads_finite(criterion.log_inv_tau)
        tolerance = torch.finfo(dtype).eps
        torch.testing.assert_close(
            criterion.log_inv_tau.grad,
            tau_ref_grad,
            atol=tolerance,
            rtol=2 * tolerance,
        )
