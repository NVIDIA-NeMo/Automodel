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
"""
Unit tests for :pyclass:`nemo_automodel.components.loss.kd_loss.KDLoss` and its
tensor-parallel helpers.
"""

import sys

import pytest
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from nemo_automodel.components.loss.kd_loss import (
    KDLoss,
    _AllReduceForwardPassThroughBackward,
    _infer_tp_group_from_dtensor,
    _kl_forward_chunked,
    _kl_forward_tp,
)
from nemo_automodel.components.loss.utils import _normalize_kd_labels

# Over the default 5s budget on purpose: this module spawns worker processes; every child re-imports torch from scratch.
# Shrink the work or the process count before raising this further.
pytestmark = [pytest.mark.timeout(70), pytest.mark.cpu_only]

# ---------------------------------------------------------------------------
# Reference implementation
# ---------------------------------------------------------------------------


def _reference_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    temperature: float = 1.0,
    num_batch_labels: int | None = None,
) -> torch.Tensor:
    """Compute a trusted forward-KL reference.

    Args:
        student_logits: Tensor of shape ``[..., vocab]`` containing student
            logits with arbitrary leading dimensions.
        teacher_logits: Tensor of shape ``[..., vocab]`` containing teacher
            logits with the same shape, dtype, and device.
        labels: Tensor of shape ``[...]`` matching the logits' leading
            dimensions.
        ignore_index: Label value excluded from the loss.
        temperature: Softmax temperature.
        num_batch_labels: Optional denominator for valid-token accumulation.

    Returns:
        Scalar tensor containing zero-based forward KL.
    """
    valid_mask = (labels != ignore_index).view(-1)
    s_logits = student_logits.view(-1, student_logits.size(-1))[valid_mask]
    t_logits = teacher_logits.view(-1, teacher_logits.size(-1))[valid_mask]

    if temperature != 1.0:
        s_logits = s_logits / temperature
        t_logits = t_logits / temperature

    teacher_logprob = F.log_softmax(t_logits, dim=-1, dtype=torch.float32)
    student_logprob = F.log_softmax(s_logits, dim=-1, dtype=torch.float32)

    # T² scaling (Hinton et al., 2015)
    scale = temperature**2
    kl_per_token = F.kl_div(student_logprob, teacher_logprob, reduction="none", log_target=True).sum(-1) * scale

    if num_batch_labels is not None:
        return kl_per_token.sum() / num_batch_labels
    return kl_per_token.mean()


# ---------------------------------------------------------------------------
# KDLoss – basic correctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("temperature,upcast,unsqueeze", [(1.0, True, False), (2.0, False, True)])
def test_kd_loss_basic(temperature, upcast, unsqueeze):
    """Loss matches reference implementation for a simple example."""
    student_logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 0.2, 0.3]])
    teacher_logits = torch.tensor([[1.5, 0.0, -0.5], [0.2, -0.1, 0.0]])
    labels = torch.tensor([0, 1])
    if unsqueeze:
        student_logits = student_logits.unsqueeze(0)
        teacher_logits = teacher_logits.unsqueeze(0)
        labels = labels.unsqueeze(0)

    loss = KDLoss(temperature=temperature, fp32_upcast=upcast)(student_logits, teacher_logits, labels)
    ref = _reference_kd_loss(student_logits, teacher_logits, labels, temperature=temperature)

    assert torch.allclose(loss, ref, atol=1e-6), f"Expected {ref}, got {loss}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("chunk_size", [0, 2])
def test_kd_loss_basic_no_labels(dtype, chunk_size):
    """An ignored microbatch contributes zero loss and zero student gradients."""
    student_logits = torch.full((2, 3, 8), 2000.0, dtype=dtype, requires_grad=True)
    teacher_logits = torch.zeros_like(student_logits)
    labels = torch.full((2, 3), -100)

    loss = KDLoss(chunk_size=chunk_size)(student_logits, teacher_logits, labels)
    assert loss == 0.0
    assert loss.dtype == torch.float32
    loss.backward()
    torch.testing.assert_close(student_logits.grad, torch.zeros_like(student_logits))


@pytest.mark.parametrize("chunk_size", [0, 2])
def test_kd_loss_accumulation_with_ignored_microbatch(chunk_size):
    """Ignoring one microbatch must preserve the supervised batch's update."""
    torch.manual_seed(61)
    student = torch.nn.Linear(4, 8)
    reference = torch.nn.Linear(4, 8)
    reference.load_state_dict(student.state_dict())
    inputs = torch.randn(2, 3, 4)
    teacher_logits = torch.randn(2, 3, 8)
    labels = torch.tensor([[-100, -100, -100], [0, -100, 1]])
    count = (labels != -100).sum().item()
    loss_fn = KDLoss(chunk_size=chunk_size)
    for i in range(2):
        loss_fn(student(inputs[i]), teacher_logits[i], labels[i], num_batch_labels=count).backward()

    ref_logits = reference(inputs[1])
    valid = labels[1] != -100
    ref_loss = F.kl_div(
        F.log_softmax(ref_logits[valid], dim=-1),
        F.log_softmax(teacher_logits[1][valid], dim=-1),
        reduction="batchmean",
        log_target=True,
    )
    ref_loss.backward()
    for actual, expected in zip(student.parameters(), reference.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad)
    torch.optim.SGD(student.parameters(), lr=0.1).step()
    torch.optim.SGD(reference.parameters(), lr=0.1).step()
    for actual, expected in zip(student.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, expected)


def test_kd_loss_ignore_index():
    """Tokens with ``ignore_index`` are excluded from the loss computation."""
    student_logits = torch.tensor([[1.0, 0.0], [0.5, -0.5], [2.0, -1.0]], dtype=torch.float32)
    teacher_logits = torch.tensor([[0.8, -0.2], [0.4, -0.4], [1.5, -0.5]], dtype=torch.float32)
    labels = torch.tensor([0, -100, 1])  # middle element ignored

    loss = KDLoss(ignore_index=-100)(student_logits, teacher_logits, labels)
    ref = _reference_kd_loss(student_logits, teacher_logits, labels, ignore_index=-100)

    assert torch.allclose(loss, ref, atol=1e-6), f"Expected {ref}, got {loss}"


def test_normalize_kd_labels_preserves_valid_labels_equal_to_kd_sentinel():
    labels = torch.tensor([0, 1, -100])

    normalized = _normalize_kd_labels(labels, loss_ignore_index=-100, kd_ignore_index=0)

    torch.testing.assert_close(normalized, torch.tensor([-100, 1, 0]))


def test_kd_loss_num_labels():
    """When ``num_batch_labels`` is provided, denominator equals the given count."""
    student_logits = torch.tensor([[0.3, 0.7], [1.0, -1.0]])
    teacher_logits = torch.tensor([[0.2, 0.8], [0.9, -0.9]])
    labels = torch.tensor([1, 0])
    num_labels = 10

    loss = KDLoss()(student_logits, teacher_logits, labels, num_batch_labels=num_labels)
    ref = _reference_kd_loss(student_logits, teacher_logits, labels, num_batch_labels=num_labels)

    assert torch.allclose(loss, ref, atol=1e-6), f"Expected {ref}, got {loss}"


def test_kd_loss_identical_logits_is_zero():
    logits = torch.randn(4, 16)
    labels = torch.arange(4)

    loss = KDLoss()(logits, logits, labels)

    torch.testing.assert_close(loss, torch.tensor(0.0), atol=1e-7, rtol=0.0)


@pytest.mark.parametrize("temperature", [1.0, 2.5])
def test_kd_loss_removes_teacher_entropy_without_changing_student_gradient(temperature):
    torch.manual_seed(17)
    teacher_logits = torch.randn(5, 11)
    labels = torch.arange(5)
    student_for_kl = torch.randn(5, 11, requires_grad=True)
    student_for_ce = student_for_kl.detach().clone().requires_grad_(True)

    kl_loss = KDLoss(temperature=temperature)(student_for_kl, teacher_logits, labels)
    scaled_teacher = teacher_logits / temperature
    scaled_student = student_for_ce / temperature
    teacher_prob = F.softmax(scaled_teacher, dim=-1)
    teacher_entropy = -(teacher_prob * F.log_softmax(scaled_teacher, dim=-1)).sum(-1).mean() * temperature**2
    soft_target_ce = -(teacher_prob * F.log_softmax(scaled_student, dim=-1)).sum(-1).mean() * temperature**2

    torch.testing.assert_close(soft_target_ce, kl_loss.detach() + teacher_entropy)
    kl_loss.backward()
    soft_target_ce.backward()
    torch.testing.assert_close(student_for_kl.grad, student_for_ce.grad)


# ---------------------------------------------------------------------------
# Tests for the PP-specific KD wrapper logic
# ---------------------------------------------------------------------------

# Standalone re-implementation of the capture closure and the pp_kd_loss_fn
# wrapper used in KnowledgeDistillationRecipeForNextTokenPrediction, so these
# tests have no dependency on the recipe's distributed infrastructure. Keep
# the PP wrapper in sync with kd.py's normalization contract.


def _make_capture_fn(capture_list):
    """Reproduce _teacher_capture_loss_fn from kd.py."""

    def _teacher_capture_loss_fn(logits, target, **kwargs):
        capture_list[0] = logits.detach().clone()
        return logits.new_tensor(0.0, dtype=logits.dtype)

    return _teacher_capture_loss_fn


class _SimpleRecipe:
    """Minimal stand-in for KnowledgeDistillationRecipeForNextTokenPrediction.

    Only carries the attributes that pp_kd_loss_fn reads, so it can be
    constructed without any distributed setup.
    """

    def __init__(self, kd_ratio, ce_fn, kd_loss_fn):
        self.kd_ratio = kd_ratio
        self._ce_fn = ce_fn  # replaces calculate_loss(self.loss_fn, ...)
        self.kd_loss_fn = kd_loss_fn
        self._ce_loss_buffer = []
        self._kd_loss_buffer = []
        self._current_teacher_logits = None
        self._current_num_label_tokens = None


def _make_pp_kd_loss_fn(recipe):
    """Reproduce _make_pp_kd_loss_wrapper from kd.py, using recipe._ce_fn
    instead of calculate_loss so the test needs no recipe/model import."""

    def pp_kd_loss_fn(logits, target, **kwargs):
        teacher_logits = getattr(recipe, "_current_teacher_logits", None)
        if teacher_logits is None:
            raise RuntimeError(
                "KD loss wrapper: _current_teacher_logits not set. Teacher pipeline eval must run before student step."
            )
        if recipe.kd_ratio >= 1.0:
            ce_loss = logits.new_tensor(0.0, dtype=logits.dtype)
        else:
            ce_loss = recipe._ce_fn(logits=logits, labels=target, num_label_tokens=None)
        kd_loss = recipe.kd_loss_fn(logits, teacher_logits, target, num_batch_labels=1)
        recipe._ce_loss_buffer.append(ce_loss.detach().clone())
        recipe._kd_loss_buffer.append(kd_loss.detach().clone())
        return (1.0 - recipe.kd_ratio) * ce_loss + recipe.kd_ratio * kd_loss

    return pp_kd_loss_fn


def _simple_ce(logits, labels, num_label_tokens=None):
    """Simple cross-entropy summed over valid tokens, divided by num_label_tokens."""
    valid = (labels != -100).view(-1)
    loss_sum = F.cross_entropy(
        logits.view(-1, logits.size(-1))[valid],
        labels.view(-1)[valid],
        reduction="sum",
    )
    if num_label_tokens is not None:
        return loss_sum / num_label_tokens
    return loss_sum


def test_teacher_capture_fn_stores_logits_and_returns_zero():
    """_teacher_capture_loss_fn stores logits in the capture list and returns 0."""
    capture = [None]
    capture_fn = _make_capture_fn(capture)

    logits = torch.randn(3, 8)
    target = torch.zeros(3, dtype=torch.long)

    result = capture_fn(logits, target)

    assert capture[0] is not None, "capture list should be populated"
    assert torch.allclose(capture[0], logits), "captured logits must match input logits"
    assert result.item() == pytest.approx(0.0), "capture fn must return 0.0"
    assert not result.requires_grad, "returned tensor must not require grad"


def test_teacher_capture_fn_overwrites_on_repeated_calls():
    """Each call to the capture fn replaces the previous logits (last-microbatch semantics)."""
    capture = [None]
    capture_fn = _make_capture_fn(capture)

    logits_first = torch.randn(3, 8)
    logits_second = torch.randn(3, 8)
    target = torch.zeros(3, dtype=torch.long)

    capture_fn(logits_first, target)
    capture_fn(logits_second, target)

    assert torch.allclose(capture[0], logits_second), "only last microbatch logits should be retained"


def test_pp_kd_loss_fn_raises_when_teacher_logits_missing():
    """pp_kd_loss_fn raises RuntimeError when _current_teacher_logits is None."""
    recipe = _SimpleRecipe(kd_ratio=0.5, ce_fn=_simple_ce, kd_loss_fn=KDLoss())
    loss_fn = _make_pp_kd_loss_fn(recipe)

    logits = torch.randn(4, 6)
    labels = torch.randint(0, 6, (4,))
    with pytest.raises(RuntimeError, match="_current_teacher_logits not set"):
        loss_fn(logits, labels)


def test_pp_kd_loss_fn_correct_combination():
    """Combined PP loss mixes raw CE and KD sums before outer normalization."""
    torch.manual_seed(0)
    kd_ratio = 0.7
    num_label_tokens = 8

    student_logits = torch.randn(4, 6)
    teacher_logits = torch.randn(4, 6)
    labels = torch.tensor([0, 1, -100, 2])

    kd_fn = KDLoss()
    recipe = _SimpleRecipe(kd_ratio=kd_ratio, ce_fn=_simple_ce, kd_loss_fn=kd_fn)
    recipe._current_teacher_logits = teacher_logits.clone()
    recipe._current_num_label_tokens = num_label_tokens
    loss_fn = _make_pp_kd_loss_fn(recipe)

    combined = loss_fn(student_logits, labels)

    expected_ce = _simple_ce(logits=student_logits, labels=labels, num_label_tokens=None)
    expected_kd = kd_fn(student_logits, teacher_logits, labels, num_batch_labels=1)
    expected = (1.0 - kd_ratio) * expected_ce + kd_ratio * expected_kd

    assert torch.allclose(combined, expected, atol=1e-6), f"Expected {expected.item()}, got {combined.item()}"


def test_pp_kd_loss_fn_requests_unreduced_inner_losses():
    """PP wrapper should keep CE unreduced and request KD as a raw sum."""
    torch.manual_seed(11)
    recorded_kwargs = {"ce": [], "kd": []}

    def ce_fn(*, logits, labels, num_label_tokens=None):
        recorded_kwargs["ce"].append(num_label_tokens)
        return logits.new_tensor(1.5)

    def kd_fn(student_logits, teacher_logits, labels, num_batch_labels=None):
        recorded_kwargs["kd"].append(num_batch_labels)
        return student_logits.new_tensor(2.5)

    recipe = _SimpleRecipe(kd_ratio=0.25, ce_fn=ce_fn, kd_loss_fn=kd_fn)
    recipe._current_teacher_logits = torch.randn(4, 6)
    recipe._current_num_label_tokens = 99
    loss_fn = _make_pp_kd_loss_fn(recipe)

    combined = loss_fn(torch.randn(4, 6), torch.tensor([0, 1, -100, 2]))

    assert recorded_kwargs["ce"] == [None]
    assert recorded_kwargs["kd"] == [1]
    assert torch.allclose(combined, torch.tensor(1.75))


def test_pp_kd_loss_fn_kd_ratio_one_zeros_ce():
    """When kd_ratio=1.0, ce_loss is zeroed and combined loss equals kd_loss."""
    torch.manual_seed(1)
    num_label_tokens = 6

    student_logits = torch.randn(3, 5)
    teacher_logits = torch.randn(3, 5)
    labels = torch.tensor([0, 2, 1])

    kd_fn = KDLoss()
    recipe = _SimpleRecipe(kd_ratio=1.0, ce_fn=_simple_ce, kd_loss_fn=kd_fn)
    recipe._current_teacher_logits = teacher_logits.clone()
    recipe._current_num_label_tokens = num_label_tokens
    loss_fn = _make_pp_kd_loss_fn(recipe)

    combined = loss_fn(student_logits, labels)
    expected_kd = kd_fn(student_logits, teacher_logits, labels, num_batch_labels=1)

    assert torch.allclose(combined, expected_kd, atol=1e-6)
    # CE buffer must be zero (CE was skipped).
    assert recipe._ce_loss_buffer[-1].item() == pytest.approx(0.0)


def test_pp_kd_loss_fn_kd_ratio_zero_zeros_kd_contribution():
    """When kd_ratio=0.0, the kd term has zero weight; combined loss equals ce_loss."""
    torch.manual_seed(2)
    num_label_tokens = 4

    student_logits = torch.randn(4, 5)
    teacher_logits = torch.randn(4, 5)
    labels = torch.tensor([0, 1, 2, 3])

    kd_fn = KDLoss()
    recipe = _SimpleRecipe(kd_ratio=0.0, ce_fn=_simple_ce, kd_loss_fn=kd_fn)
    recipe._current_teacher_logits = teacher_logits.clone()
    recipe._current_num_label_tokens = num_label_tokens
    loss_fn = _make_pp_kd_loss_fn(recipe)

    combined = loss_fn(student_logits, labels)
    expected_ce = _simple_ce(logits=student_logits, labels=labels, num_label_tokens=None)

    assert torch.allclose(combined, expected_ce, atol=1e-6)


def test_pp_kd_loss_fn_fills_loss_buffers():
    """After each call pp_kd_loss_fn appends to _ce_loss_buffer and _kd_loss_buffer."""
    torch.manual_seed(3)
    num_label_tokens = 5

    student_logits = torch.randn(3, 4)
    teacher_logits = torch.randn(3, 4)
    labels = torch.tensor([0, 1, 2])

    recipe = _SimpleRecipe(kd_ratio=0.5, ce_fn=_simple_ce, kd_loss_fn=KDLoss())
    recipe._current_teacher_logits = teacher_logits.clone()
    recipe._current_num_label_tokens = num_label_tokens
    loss_fn = _make_pp_kd_loss_fn(recipe)

    assert len(recipe._ce_loss_buffer) == 0
    assert len(recipe._kd_loss_buffer) == 0

    loss_fn(student_logits, labels)

    assert len(recipe._ce_loss_buffer) == 1
    assert len(recipe._kd_loss_buffer) == 1
    assert recipe._ce_loss_buffer[0].numel() == 1
    assert recipe._kd_loss_buffer[0].numel() == 1

    # Second call accumulates another entry (simulates grad-accumulation microbatches).
    recipe._current_teacher_logits = teacher_logits.clone()
    loss_fn(student_logits, labels)
    assert len(recipe._ce_loss_buffer) == 2
    assert len(recipe._kd_loss_buffer) == 2


def test_pp_metric_buffers_normalize_like_non_pp_metrics():
    """Summed PP buffers reproduce per-token CE/KD metrics after outer normalization."""
    torch.manual_seed(5)

    kd_fn = KDLoss()
    recipe = _SimpleRecipe(kd_ratio=0.4, ce_fn=_simple_ce, kd_loss_fn=kd_fn)
    loss_fn = _make_pp_kd_loss_fn(recipe)

    student_logits_1 = torch.randn(4, 6)
    teacher_logits_1 = torch.randn(4, 6)
    labels_1 = torch.tensor([0, 1, -100, 2])
    recipe._current_teacher_logits = teacher_logits_1
    loss_fn(student_logits_1, labels_1)

    student_logits_2 = torch.randn(3, 6)
    teacher_logits_2 = torch.randn(3, 6)
    labels_2 = torch.tensor([2, -100, 4])
    recipe._current_teacher_logits = teacher_logits_2
    loss_fn(student_logits_2, labels_2)

    num_label_tokens = int((labels_1 != -100).sum() + (labels_2 != -100).sum())
    ce_metric = torch.stack(recipe._ce_loss_buffer).sum() / num_label_tokens
    kd_metric = torch.stack(recipe._kd_loss_buffer).sum() / num_label_tokens

    expected_ce = (_simple_ce(student_logits_1, labels_1) + _simple_ce(student_logits_2, labels_2)) / num_label_tokens
    expected_kd = (
        kd_fn(student_logits_1, teacher_logits_1, labels_1, num_batch_labels=1)
        + kd_fn(student_logits_2, teacher_logits_2, labels_2, num_batch_labels=1)
    ) / num_label_tokens

    assert torch.allclose(ce_metric, expected_ce, atol=1e-6)
    assert torch.allclose(kd_metric, expected_kd, atol=1e-6)


# ---------------------------------------------------------------------------
# Chunked KD loss
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 128])
def test_kd_loss_chunked_matches_unchunked(chunk_size):
    """Chunked computation produces the same loss as the non-chunked path."""
    torch.manual_seed(42)
    student_logits = torch.randn(5, 20, dtype=torch.float32)
    teacher_logits = torch.randn(5, 20, dtype=torch.float32)
    labels = torch.tensor([0, 1, -100, 3, 4])

    loss_unchunked = KDLoss()(student_logits, teacher_logits, labels)
    loss_chunked = KDLoss(chunk_size=chunk_size)(student_logits, teacher_logits, labels)

    assert torch.allclose(loss_unchunked, loss_chunked, atol=1e-6), (
        f"Unchunked {loss_unchunked.item():.6f} != chunked (size={chunk_size}) {loss_chunked.item():.6f}"
    )


def test_kl_forward_chunked_matches_full():
    """_kl_forward_chunked matches the non-chunked softmax computation."""
    torch.manual_seed(7)
    t_logits = torch.randn(8, 16, dtype=torch.float32)
    s_logits = torch.randn(8, 16, dtype=torch.float32)

    teacher_logprob = F.log_softmax(t_logits, dim=-1)
    student_logprob = F.log_softmax(s_logits, dim=-1)
    ref = F.kl_div(student_logprob, teacher_logprob, reduction="none", log_target=True).sum(-1)

    chunked = _kl_forward_chunked(t_logits, s_logits, chunk_size=3)

    assert torch.allclose(chunked, ref, atol=1e-6), f"max diff: {(chunked - ref).abs().max().item()}"


def test_kd_loss_chunked_with_temperature():
    """Chunked path with temperature scaling matches unchunked."""
    torch.manual_seed(99)
    student_logits = torch.randn(6, 10, dtype=torch.float32)
    teacher_logits = torch.randn(6, 10, dtype=torch.float32)
    labels = torch.tensor([0, 1, -100, 3, 4, 5])
    temperature = 2.5

    loss_unchunked = KDLoss(temperature=temperature)(student_logits, teacher_logits, labels)
    loss_chunked = KDLoss(temperature=temperature, chunk_size=2)(student_logits, teacher_logits, labels)

    assert torch.allclose(loss_unchunked, loss_chunked, atol=1e-5), (
        f"Unchunked {loss_unchunked.item():.6f} != chunked {loss_chunked.item():.6f}"
    )


def test_kd_loss_chunked_with_num_batch_labels():
    """Chunked path with num_batch_labels matches unchunked."""
    torch.manual_seed(11)
    student_logits = torch.randn(4, 8, dtype=torch.float32)
    teacher_logits = torch.randn(4, 8, dtype=torch.float32)
    labels = torch.tensor([0, 1, 2, 3])

    loss_unchunked = KDLoss()(student_logits, teacher_logits, labels, num_batch_labels=10)
    loss_chunked = KDLoss(chunk_size=2)(student_logits, teacher_logits, labels, num_batch_labels=10)

    assert torch.allclose(loss_unchunked, loss_chunked, atol=1e-6)


# ---------------------------------------------------------------------------
# T² scaling
# ---------------------------------------------------------------------------


def test_kd_loss_temperature_scaling():
    """T² scaling keeps gradient magnitudes consistent across temperatures.

    For any temperature T, ``KDLoss(temperature=T)`` should equal
    ``KDLoss(temperature=1)`` only when the distributions are flat (uniform teacher
    and uniform student), because in that case temperature does not change the
    probabilities and the T² factor is the only difference.

    Here we verify the more directly testable property: the loss computed by
    KDLoss(temperature=T) matches _reference_kd_loss(temperature=T), which
    applies the T² scaling explicitly.
    """
    torch.manual_seed(42)
    student_logits = torch.randn(4, 8)
    teacher_logits = torch.randn(4, 8)
    labels = torch.tensor([0, 1, 2, 3])
    temperature = 3.0

    loss = KDLoss(temperature=temperature)(student_logits, teacher_logits, labels)
    ref = _reference_kd_loss(student_logits, teacher_logits, labels, temperature=temperature)

    assert torch.allclose(loss, ref, atol=1e-5), f"Expected {ref.item():.6f}, got {loss.item():.6f}"


def test_kd_loss_temperature_1_no_scaling():
    """With temperature=1 the T² factor is 1 and has no effect."""
    torch.manual_seed(0)
    student_logits = torch.randn(3, 5)
    teacher_logits = torch.randn(3, 5)
    labels = torch.tensor([0, 1, -100])

    loss_t1 = KDLoss(temperature=1.0)(student_logits, teacher_logits, labels)
    ref = _reference_kd_loss(student_logits, teacher_logits, labels, temperature=1.0)

    assert torch.allclose(loss_t1, ref, atol=1e-6)


# ---------------------------------------------------------------------------
# _infer_tp_group_from_dtensor
# ---------------------------------------------------------------------------


def test_infer_tp_group_plain_tensor_returns_none():
    """Plain tensors are not vocab-sharded DTensors; group must be None."""
    t = torch.randn(4, 32)
    assert _infer_tp_group_from_dtensor(t) is None


# ---------------------------------------------------------------------------
# TP path: _kl_forward_tp on a trivial single-process group
#
# With world_size=1 all collectives are identity operations, so _kl_forward_tp
# must produce the same result as the standard non-TP softmax / log-softmax.
# ---------------------------------------------------------------------------


def _init_single_process_group(rendezvous: str) -> torch.distributed.ProcessGroup | None:
    """Initialise (or reuse) a trivial gloo group for single-process TP tests."""
    if not torch.distributed.is_available():
        return None
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(
            backend="gloo",
            init_method=f"file://{rendezvous}",
            rank=0,
            world_size=1,
        )
    return torch.distributed.group.WORLD


@pytest.fixture(scope="module")
def trivial_pg(tmp_path_factory):
    """Module-scoped fixture that returns a single-process gloo ProcessGroup."""
    process_group_already_initialized = torch.distributed.is_initialized()
    pg = _init_single_process_group(str(tmp_path_factory.mktemp("trivial_pg") / "rendezvous"))
    if pg is None:
        pytest.skip("torch.distributed not available")
    try:
        yield pg
    finally:
        if not process_group_already_initialized and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def test_kl_forward_tp_matches_non_tp(trivial_pg):
    """_kl_forward_tp with world_size=1 equals standard log-softmax computation."""
    torch.manual_seed(7)
    t_logits = torch.randn(6, 16, dtype=torch.float32)
    s_logits = torch.randn(6, 16, dtype=torch.float32)

    # Non-TP reference
    teacher_logprob = F.log_softmax(t_logits, dim=-1)
    student_logprob = F.log_softmax(s_logits, dim=-1)
    ref = F.kl_div(student_logprob, teacher_logprob, reduction="none", log_target=True).sum(-1)

    tp_out = _kl_forward_tp(t_logits, s_logits, trivial_pg)

    assert torch.allclose(tp_out, ref, atol=1e-5), f"max diff: {(tp_out - ref).abs().max().item()}"


def test_kd_loss_tp_path_matches_non_tp(trivial_pg):
    """KDLoss with an explicit tp_group (world_size=1) produces the same loss as without TP."""
    torch.manual_seed(13)
    student_logits = torch.randn(5, 20, dtype=torch.float32)
    teacher_logits = torch.randn(5, 20, dtype=torch.float32)
    labels = torch.tensor([0, 1, 2, -100, 4])

    loss_no_tp = KDLoss()(student_logits, teacher_logits, labels)
    loss_tp = KDLoss(tp_group=trivial_pg)(student_logits, teacher_logits, labels)

    assert torch.allclose(loss_no_tp, loss_tp, atol=1e-5), (
        f"Non-TP loss {loss_no_tp.item():.6f} != TP loss {loss_tp.item():.6f}"
    )


def test_kd_loss_tp_path_with_temperature(trivial_pg):
    """TP path with temperature applies T² scaling consistently with the non-TP path."""
    torch.manual_seed(99)
    student_logits = torch.randn(4, 10, dtype=torch.float32)
    teacher_logits = torch.randn(4, 10, dtype=torch.float32)
    labels = torch.tensor([0, 1, -100, 3])
    temperature = 2.0

    loss_no_tp = KDLoss(temperature=temperature)(student_logits, teacher_logits, labels)
    loss_tp = KDLoss(temperature=temperature, tp_group=trivial_pg)(student_logits, teacher_logits, labels)

    assert torch.allclose(loss_no_tp, loss_tp, atol=1e-5), (
        f"Non-TP loss {loss_no_tp.item():.6f} != TP loss {loss_tp.item():.6f}"
    )


def test_tp_kl_reduction_does_not_mutate_saved_autograd_value(trivial_pg):
    """The TP reduction must not mutate a tensor saved by an upstream autograd op."""
    source = torch.randn(6, requires_grad=True)
    local_kl = source.exp()

    reduced_kl = _AllReduceForwardPassThroughBackward.apply(local_kl, trivial_pg)
    reduced_kl.sum().backward()

    torch.testing.assert_close(source.grad, local_kl.detach())


def _run_two_process_tp_kl(rank: int, init_file: str) -> None:
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
    )
    try:
        torch.manual_seed(29)
        teacher_logits = torch.randn(6, 16)
        student_logits = torch.randn(6, 16)
        local_teacher = teacher_logits.chunk(2, dim=-1)[rank].contiguous()
        local_student = student_logits.chunk(2, dim=-1)[rank].contiguous()

        actual = _kl_forward_tp(local_teacher, local_student, torch.distributed.group.WORLD)
        teacher_logprob = F.log_softmax(teacher_logits, dim=-1)
        student_logprob = F.log_softmax(student_logits, dim=-1)
        expected = F.kl_div(student_logprob, teacher_logprob, reduction="none", log_target=True).sum(-1)

        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    finally:
        torch.distributed.destroy_process_group()


def test_kl_forward_tp_two_process_matches_full_vocab(tmp_path):
    mp.spawn(_run_two_process_tp_kl, args=(str(tmp_path / "tp_kl"),), nprocs=2, join=True)


def _run_two_process_tp_kd_gradient(rank: int, init_file: str) -> None:
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
    )
    try:
        torch.manual_seed(29)
        teacher_logits = torch.randn(6, 16)
        student_logits = torch.randn(6, 16)
        local_teacher = teacher_logits.chunk(2, dim=-1)[rank].contiguous()
        local_student = student_logits.chunk(2, dim=-1)[rank].contiguous().requires_grad_()
        labels = torch.tensor([0, 1, -100, 3, 4, 5])

        actual = KDLoss(tp_group=torch.distributed.group.WORLD)(local_student, local_teacher, labels)
        actual.backward()

        full_student = student_logits.detach().requires_grad_()
        teacher_logprob = F.log_softmax(teacher_logits, dim=-1)
        student_logprob = F.log_softmax(full_student, dim=-1)
        expected = F.kl_div(student_logprob, teacher_logprob, reduction="none", log_target=True).sum(-1)
        expected = expected[labels != -100].mean()
        expected.backward()

        torch.testing.assert_close(
            local_student.grad,
            full_student.grad.chunk(2, dim=-1)[rank],
            atol=1e-6,
            rtol=1e-5,
        )

        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Shard

        mesh = init_device_mesh("cpu", (2,))
        sharded_student = DTensor.from_local(local_student.detach(), mesh, [Shard(-1)]).requires_grad_()
        sharded_teacher = DTensor.from_local(local_teacher, mesh, [Shard(-1)])
        ignored_labels = torch.full_like(labels, -100)
        ignored_loss = KDLoss()(sharded_student, sharded_teacher, ignored_labels)
        assert ignored_loss.item() == 0.0
        ignored_loss.backward()
        assert sharded_student.grad.placements == sharded_student.placements
        torch.testing.assert_close(sharded_student.grad.to_local(), torch.zeros_like(local_student))
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    sys.platform == "win32", reason="the CPU Gloo backend does not support multi-process tests on Windows"
)
def test_kd_loss_tp_two_process_matches_full_vocab_gradient(tmp_path):
    mp.spawn(_run_two_process_tp_kd_gradient, args=(str(tmp_path / "tp_kd_gradient"),), nprocs=2, join=True)


def _run_two_process_empty_shard_kd_loss(rank: int, init_file: str) -> None:
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
    )
    try:
        torch.manual_seed(29)
        student_logits = torch.randn(2, 8).to(torch.bfloat16)
        teacher_logits = torch.randn(2, 8).to(torch.bfloat16)
        # Rank 0 keeps only ignored positions, as a context-parallel rank can for a partly masked sequence.
        labels = torch.tensor([-100, -100]) if rank == 0 else torch.tensor([1, 2])

        local_loss = KDLoss()(student_logits, teacher_logits, labels, num_batch_labels=2)
        assert local_loss.dtype == torch.float32

        reduced = torch.stack([local_loss.detach()]).sum()
        torch.distributed.all_reduce(reduced)

        expected = _reference_kd_loss(
            student_logits.float(), teacher_logits.float(), torch.tensor([1, 2]), num_batch_labels=2
        )
        if rank == 1:
            torch.testing.assert_close(local_loss, expected)
        torch.testing.assert_close(reduced, expected)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    sys.platform == "win32", reason="the CPU Gloo backend does not support multi-process tests on Windows"
)
def test_kd_loss_empty_shard_two_process_reduces_with_supervised_shard(tmp_path):
    mp.spawn(_run_two_process_empty_shard_kd_loss, args=(str(tmp_path / "empty_shard"),), nprocs=2, join=True)
