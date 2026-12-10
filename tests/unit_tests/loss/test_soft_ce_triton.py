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

"""Tests for the fused Triton soft cross-entropy kernel."""

import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components.loss.soft_ce import masked_soft_cross_entropy
from nemo_automodel.components.loss.triton.soft_cross_entropy import HAVE_TRITON, fused_soft_cross_entropy
from nemo_automodel.components.loss.triton.te_cross_entropy import MAX_FUSED_SIZE

pytestmark = [
    pytest.mark.skipif(not HAVE_TRITON, reason="Triton not installed"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
]

# (batch, seq_len, vocab) shapes exercised by the forward/backward parity tests.
_PARITY_SHAPES = [
    (1, 128, 1024),
    (1, 256, 8192),
    (1, 1024, 32000),
    (1, 2048, 32000),
    (1, 4096, 32000),
    (1, 8192, 32000),
    (1, 16384, 32000),
    (1, 32768, 32000),
    # vocab > MAX_FUSED_SIZE: the kernels walk each row in several vocab blocks.
    (2, 128, 151936),
]


def _pytorch_reference(logits, target_probs, position_mask):
    """Reference PyTorch implementation."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    per_token_loss = -(target_probs.float() * log_probs).sum(dim=-1)
    valid_mask = position_mask.squeeze(-1).float()
    valid_count = valid_mask.sum().clamp_min(1.0)
    return (per_token_loss * valid_mask).sum() / valid_count


def _make_inputs(batch, seq_len, vocab, dtype=torch.bfloat16, mask_ratio=0.8, device="cuda"):
    """Generate random test inputs."""
    logits = torch.randn(batch, seq_len, vocab, dtype=dtype, device=device)
    target_logits = torch.randn(batch, seq_len, vocab, dtype=torch.float32, device=device)
    target_probs = torch.softmax(target_logits, dim=-1).to(dtype)
    mask = (torch.rand(batch, seq_len, device=device) < mask_ratio).unsqueeze(-1).float()
    return logits, target_probs, mask


@pytest.mark.parametrize("batch,seq_len,vocab", _PARITY_SHAPES)
def test_forward_matches_pytorch(batch, seq_len, vocab):
    """Triton forward output matches PyTorch reference within tolerance."""
    logits, target_probs, mask = _make_inputs(batch, seq_len, vocab)

    ref_loss = _pytorch_reference(logits, target_probs, mask)
    triton_loss = fused_soft_cross_entropy(logits, target_probs, mask)

    torch.testing.assert_close(triton_loss, ref_loss, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("batch,seq_len,vocab", _PARITY_SHAPES)
def test_backward_matches_pytorch(batch, seq_len, vocab):
    """Triton backward gradients match PyTorch autograd."""
    logits_ref, target_probs, mask = _make_inputs(batch, seq_len, vocab)
    logits_ref.requires_grad_(True)

    logits_tri = logits_ref.detach().clone().requires_grad_(True)

    ref_loss = _pytorch_reference(logits_ref, target_probs, mask)
    ref_loss.backward()

    triton_loss = fused_soft_cross_entropy(logits_tri, target_probs, mask)
    triton_loss.backward()

    torch.testing.assert_close(logits_tri.grad, logits_ref.grad, rtol=1e-3, atol=1e-3)


def test_all_masked():
    """All positions masked produces zero loss and zero gradients."""
    logits, target_probs, _ = _make_inputs(1, 64, 1024)
    mask = torch.zeros(1, 64, 1, device="cuda")
    logits.requires_grad_(True)

    loss = fused_soft_cross_entropy(logits, target_probs, mask)
    loss.backward()

    assert loss.item() == 0.0
    assert logits.grad.abs().max().item() == 0.0


def test_single_valid_position():
    """Single valid position produces correct loss."""
    logits, target_probs, _ = _make_inputs(1, 64, 1024)
    mask = torch.zeros(1, 64, 1, device="cuda")
    mask[0, 7, 0] = 1.0

    ref_loss = _pytorch_reference(logits, target_probs, mask)
    triton_loss = fused_soft_cross_entropy(logits, target_probs, mask)

    torch.testing.assert_close(triton_loss, ref_loss, rtol=1e-4, atol=1e-4)


def test_fp32_target_probs():
    """Works with fp32 target_probs (live training path)."""
    logits = torch.randn(1, 256, 8192, dtype=torch.bfloat16, device="cuda")
    target_probs = torch.softmax(torch.randn(1, 256, 8192, device="cuda"), dim=-1)  # fp32
    mask = torch.ones(1, 256, 1, device="cuda")

    ref_loss = _pytorch_reference(logits, target_probs, mask)
    triton_loss = fused_soft_cross_entropy(logits, target_probs, mask)

    torch.testing.assert_close(triton_loss, ref_loss, rtol=1e-4, atol=1e-4)


def test_one_hot_target():
    """One-hot targets (degenerate case) match standard CE."""
    B, S, V = 1, 128, 1024
    logits = torch.randn(B, S, V, dtype=torch.bfloat16, device="cuda")
    labels = torch.randint(0, V, (B, S), device="cuda")
    target_probs = F.one_hot(labels, V).float()
    mask = torch.ones(B, S, 1, device="cuda")

    ref_loss = _pytorch_reference(logits, target_probs, mask)
    triton_loss = fused_soft_cross_entropy(logits, target_probs, mask)

    torch.testing.assert_close(triton_loss, ref_loss, rtol=1e-4, atol=1e-4)


def test_unnormalized_target_forward_and_backward():
    """Targets whose rows do not sum to 1 still match the PyTorch reference.

    Pins the per-row ``sum(p)`` factor in the backward (``sum_p * softmax(x) - p``):
    with a normalized target ``sum_p == 1`` and the factor is invisible, so this
    uses raw non-negative weights (``sum_p != 1``) to exercise it.
    """
    B, S, V = 1, 256, 4096
    logits_ref = torch.randn(B, S, V, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    logits_tri = logits_ref.detach().clone().requires_grad_(True)
    # Raw non-negative weights, deliberately NOT renormalized to sum to 1.
    target_probs = torch.rand(B, S, V, dtype=torch.bfloat16, device="cuda")
    mask = torch.ones(B, S, 1, device="cuda")

    ref_loss = _pytorch_reference(logits_ref, target_probs, mask)
    ref_loss.backward()
    tri_loss = fused_soft_cross_entropy(logits_tri, target_probs, mask)
    tri_loss.backward()

    torch.testing.assert_close(tri_loss, ref_loss, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(logits_tri.grad, logits_ref.grad, rtol=1e-3, atol=1e-3)


def _sequence_major(tensor):
    """Return ``tensor`` with its values unchanged but stored sequence-major.

    Args:
        tensor: Tensor of shape [batch, sequence, vocab].

    Returns:
        Tensor of shape [batch, sequence, vocab] viewing a contiguous
        [sequence, batch, vocab] buffer. With batch > 1 its batch and sequence
        axes cannot be flattened into one without a copy.
    """
    return tensor.transpose(0, 1).contiguous().transpose(0, 1)


def test_backward_leaves_logits_intact():
    """By default the backward returns a new gradient tensor and leaves ``logits`` unchanged.

    Regression for #5181: the backward used to overwrite ``logits`` with its
    gradient without bumping the version counter. A graph branch that had saved
    ``logits`` and a second backward through a retained graph then silently
    computed from the gradient values.
    """
    logits, target_probs, mask = _make_inputs(2, 64, 1024, dtype=torch.float32)
    original = logits.clone()
    ref_logits = logits.clone().requires_grad_(True)
    _pytorch_reference(ref_logits, target_probs, mask).backward()
    logits.requires_grad_(True)

    loss = fused_soft_cross_entropy(logits, target_probs, mask)
    square_sum = (logits * logits).sum()  # saves logits for its own backward
    loss.backward(retain_graph=True)

    assert torch.equal(logits.detach(), original)
    torch.testing.assert_close(logits.grad, ref_logits.grad, rtol=1e-4, atol=1e-9)

    loss.backward()
    torch.testing.assert_close(logits.grad, 2 * ref_logits.grad, rtol=1e-4, atol=1e-9)

    logits.grad = None
    square_sum.backward()
    torch.testing.assert_close(logits.grad, 2 * original)


def test_inplace_backward_overwrites_logits_and_bumps_version():
    """With ``inplace=True`` the gradient replaces ``logits`` and autograd sees the write.

    The version bump turns a later autograd read of the overwritten logits, by
    another graph branch or by a second backward through a retained graph, into
    an error instead of a silently wrong gradient.
    """
    logits, target_probs, mask = _make_inputs(2, 64, 1024, dtype=torch.float32)
    ref_logits = logits.clone().requires_grad_(True)
    _pytorch_reference(ref_logits, target_probs, mask).backward()
    logits.requires_grad_(True)
    version = logits._version

    loss = fused_soft_cross_entropy(logits, target_probs, mask, inplace=True)
    square_sum = (logits * logits).sum()  # saves logits for its own backward
    loss.backward(retain_graph=True)

    torch.testing.assert_close(logits.grad, ref_logits.grad, rtol=1e-4, atol=1e-9)
    assert torch.equal(logits.detach(), logits.grad)
    assert logits._version > version
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        square_sum.backward()
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


@pytest.mark.parametrize("inplace", [False, True])
def test_masked_soft_cross_entropy_forwards_inplace(inplace):
    """``masked_soft_cross_entropy`` hands ``inplace`` to the fused kernel on CUDA."""
    logits, target_probs, mask = _make_inputs(1, 16, 256, dtype=torch.float32)
    original = logits.clone()
    logits.requires_grad_(True)

    masked_soft_cross_entropy(logits, target_probs, mask, inplace=inplace).backward()

    assert torch.equal(logits.detach(), logits.grad if inplace else original)


@pytest.mark.parametrize("inplace", [False, True])
def test_backward_scales_by_upstream_gradient(inplace):
    """A weighted loss, as when EAGLE weights each TTT step, scales the gradient like PyTorch."""
    logits, target_probs, mask = _make_inputs(1, 128, 4096, dtype=torch.float32)
    ref_logits = logits.clone().requires_grad_(True)
    (0.37 * _pytorch_reference(ref_logits, target_probs, mask)).backward()
    logits.requires_grad_(True)

    (0.37 * fused_soft_cross_entropy(logits, target_probs, mask, inplace=inplace)).backward()

    torch.testing.assert_close(logits.grad, ref_logits.grad, rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize(
    "strided_input", ["logits_sequence_major", "logits_vocab_slice", "target_probs", "position_mask"]
)
def test_strided_inputs_match_pytorch(strided_input, inplace):
    """Each input gives the PyTorch loss and gradient in a non-contiguous layout.

    Regression for #5181: the kernels read ``position_mask`` at unit stride, so a
    float32 mask sliced with stride 2 supervised the wrong rows. ``logits`` and
    ``target_probs`` whose batch and sequence axes could not be flattened as a
    view raised instead.
    """
    logits, target_probs, mask = _make_inputs(2, 64, 1024, dtype=torch.float32)
    ref_logits = logits.clone().requires_grad_(True)
    ref_loss = _pytorch_reference(ref_logits, target_probs, mask)
    ref_loss.backward()

    if strided_input == "logits_sequence_major":
        logits = _sequence_major(logits)
    elif strided_input == "logits_vocab_slice":
        # The leading columns of a wider buffer, read without a copy (row stride vocab + 8).
        wide = torch.cat([logits, torch.full((2, 64, 8), 7.0, device="cuda")], dim=-1)
        logits = wide[..., :-8]
    elif strided_input == "target_probs":
        target_probs = _sequence_major(target_probs)
    else:
        # Column 0 of a [batch, sequence, 2] table: the same values at stride 2,
        # next to their complements.
        mask = torch.cat([mask, 1.0 - mask], dim=-1)[..., :1]
    logits.requires_grad_(True)
    version = logits._version

    loss = fused_soft_cross_entropy(logits, target_probs, mask, inplace=inplace)
    loss.backward()

    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(logits.grad, ref_logits.grad, rtol=1e-4, atol=1e-9)
    if strided_input == "logits_vocab_slice":
        # An in-place gradient stays inside each row's logits columns.
        assert (wide[..., -8:] == 7.0).all()
        assert (logits._version > version) == inplace
        expected = ref_logits.grad if inplace else ref_logits.detach()
        torch.testing.assert_close(logits.detach(), expected, rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize("leading_blocks", [1, 2])
def test_all_neg_inf_leading_vocab_blocks_match_pytorch(leading_blocks: int) -> None:
    """Leading all -inf blocks leave the gradient finite, as in PyTorch.

    Regression for #5181: when vocab exceeds MAX_FUSED_SIZE the forward walks a
    row in blocks, and a first block of -inf logits made its online softmax
    compute exp(-inf - -inf) = NaN, turning the row's loss and its whole
    gradient into NaN.
    """
    leading_columns = leading_blocks * MAX_FUSED_SIZE
    vocab = leading_columns + 1
    logits, target_probs, _ = _make_inputs(1, 2, vocab, dtype=torch.float32)
    logits[0, 0, :leading_columns] = float("-inf")
    mask = torch.ones(1, 2, 1, device="cuda")
    ref_logits = logits.clone().requires_grad_(True)
    ref_loss = _pytorch_reference(ref_logits, target_probs, mask)
    ref_loss.backward()
    logits.requires_grad_(True)

    loss = fused_soft_cross_entropy(logits, target_probs, mask)
    loss.backward()

    # Target mass on -inf logits makes the cross-entropy +inf, in PyTorch as well.
    assert torch.isposinf(ref_loss)
    assert torch.isposinf(loss)
    assert torch.isfinite(logits.grad).all()
    torch.testing.assert_close(logits.grad, ref_logits.grad, rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize(
    "logits_shape,target_shape,mask_shape,match",
    [
        ((8, 16), (8, 16), (8, 1), "logits must have shape"),
        ((2, 4, 16), (4, 2, 16), (2, 4, 1), "target_probs must have"),
        ((2, 4, 16), (2, 4, 16), (4, 2), "position_mask must have"),
        ((2, 4, 16), (2, 4, 16), (4, 2, 1), "position_mask must have"),
    ],
)
def test_rejects_mismatched_shapes(logits_shape, target_shape, mask_shape, match):
    """Inputs whose shapes the kernels would silently misalign are rejected."""
    logits = torch.zeros(logits_shape, device="cuda")
    target_probs = torch.zeros(target_shape, device="cuda")
    mask = torch.ones(mask_shape, device="cuda")

    with pytest.raises(ValueError, match=match):
        fused_soft_cross_entropy(logits, target_probs, mask)


@pytest.mark.parametrize("alias", ["expanded_rows", "overlapping_rows", "targets", "mask", "grad_output"])
def test_inplace_uses_separate_gradient_for_shared_storage(alias: str) -> None:
    """Both overlapping logits and shared read operands must keep their original data."""
    rows, vocab = 4, 8
    storage = torch.linspace(0.25, 1.25, (rows + 1) * vocab, device="cuda")
    logits = storage[:-vocab].view(1, rows, vocab)
    target_probs = torch.full_like(logits, 1.0 / vocab)
    target_probs[0, 0].zero_()
    target_probs[0, 0, 0] = 1.0
    mask = torch.ones((1, rows, 1), device="cuda")
    grad_output = torch.tensor(0.37, device="cuda")

    if alias == "expanded_rows":
        logits = logits[:, :1].expand_as(logits)
    elif alias == "overlapping_rows":
        logits = storage.as_strided((1, rows, vocab), (rows * vocab, vocab - 1, 1))
    elif alias == "targets":
        target_probs = storage[vocab:].view_as(logits)
    elif alias == "mask":
        mask = storage[:rows].view_as(mask)
        mask.copy_(torch.tensor([[[1.0], [0.0], [1.0], [1.0]]], device="cuda"))
    else:
        grad_output = storage[0]

    original = storage.clone()
    logits = logits.detach().requires_grad_()
    ref_logits = logits.detach().clone().requires_grad_()
    ref_loss = _pytorch_reference(ref_logits, target_probs, mask)
    (ref_grad,) = torch.autograd.grad(ref_loss, ref_logits, grad_outputs=grad_output)
    version = logits._version

    loss = fused_soft_cross_entropy(logits, target_probs, mask, inplace=True)
    (grad,) = torch.autograd.grad(loss, logits, grad_outputs=grad_output)

    torch.testing.assert_close(loss, ref_loss)
    torch.testing.assert_close(grad, ref_grad)
    torch.testing.assert_close(storage, original, rtol=0, atol=0)
    assert logits._version == version


def test_compiled_inplace_request_uses_separate_gradient() -> None:
    """Full-graph tracing can compute gradients without accessing real storage addresses."""
    logits, target_probs, mask = _make_inputs(1, 4, 16, dtype=torch.float32)
    original = logits.clone()
    ref_logits = original.clone().requires_grad_()
    ref_loss = _pytorch_reference(ref_logits, target_probs, mask)
    (ref_grad,) = torch.autograd.grad(ref_loss, ref_logits)
    logits.requires_grad_()

    compiled_loss = torch.compile(fused_soft_cross_entropy, backend="aot_eager", fullgraph=True)
    loss = compiled_loss(logits, target_probs, mask, inplace=True)
    (grad,) = torch.autograd.grad(loss, logits)

    torch.testing.assert_close(loss, ref_loss)
    torch.testing.assert_close(grad, ref_grad)
    torch.testing.assert_close(logits, original, rtol=0, atol=0)


def test_inplace_uses_separate_gradient_for_overlapping_dlpack_storage() -> None:
    """A shifted DLPack view can share bytes while reporting a different storage address."""
    rows, vocab = 1024, 32
    backing = torch.linspace(0.25, 1.25, rows * vocab * 3 // 2, device="cuda")
    target_probs = backing[: rows * vocab].view(1, rows, vocab)
    logits = torch.from_dlpack(backing[rows * vocab // 2 :].view_as(target_probs)).requires_grad_()
    mask = (torch.arange(rows, device="cuda") >= rows // 2).view(1, rows, 1)
    assert logits.untyped_storage().data_ptr() != target_probs.untyped_storage().data_ptr()
    original = backing.clone()
    ref_logits = logits.detach().clone().requires_grad_()
    ref_loss = _pytorch_reference(ref_logits, target_probs.clone(), mask)
    (ref_grad,) = torch.autograd.grad(ref_loss, ref_logits)

    loss = fused_soft_cross_entropy(logits, target_probs, mask, inplace=True)
    (grad,) = torch.autograd.grad(loss, logits)

    torch.testing.assert_close(backing, original, rtol=0, atol=0)
    torch.testing.assert_close(loss, ref_loss)
    torch.testing.assert_close(grad, ref_grad)
