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
import inspect

import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components.loss.te_parallel_ce import (
    HAVE_TE_PARALLEL_CE,
    MISSING_TE_PARALLEL_CE_MSG,
    TEParallelCrossEntropy,
)


@pytest.mark.skipif(not HAVE_TE_PARALLEL_CE, reason=MISSING_TE_PARALLEL_CE_MSG)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("ignore_index", [-100, -199])
def test_te_parallel_cross_entropy(reduction, ignore_index):
    """Tests te_parallel_cross_entropy against PyTorch's CE.

    * has close output with PyTorch's cross_entropy
    * works with different reduction methods
    * works with different ignore_index values
    """

    device = torch.device("cuda")
    batch_size = 8
    seq_length = 2048
    vocab_size = 128256
    dtype = torch.bfloat16

    logits = torch.randn(batch_size, seq_length, vocab_size, dtype=dtype, device=device)
    targets = torch.randint(0, vocab_size, (batch_size, seq_length), device=device)

    # Measure memory for PyTorch implementation
    torch.cuda.reset_peak_memory_stats()
    with torch.amp.autocast(device_type="cuda", dtype=dtype):
        pytorch_loss = F.cross_entropy(
            logits.view(-1, vocab_size), targets.view(-1), reduction=reduction, ignore_index=ignore_index
        )
        if reduction == "none":
            pytorch_loss = pytorch_loss.view(batch_size, seq_length)

    pytorch_memory = torch.cuda.max_memory_allocated()

    torch.cuda.empty_cache()
    import gc

    gc.collect()

    # Measure memory for TE implementation
    torch.cuda.reset_peak_memory_stats()
    with torch.amp.autocast(device_type="cuda", dtype=dtype):
        te_loss = TEParallelCrossEntropy(tp_group=None, reduction=reduction, ignore_index=ignore_index)(logits, targets)

    te_memory = torch.cuda.max_memory_allocated()

    print("\nTE Parallel CE Memory usage comparison:")
    print(f"PyTorch implementation: {pytorch_memory / 1024**2:.2f} MB")
    print(f"TE parallel implementation: {te_memory / 1024**2:.2f} MB")

    if te_memory < pytorch_memory:
        print(f"Memory savings: {(pytorch_memory - te_memory) / 1024**2:.2f} MB")
    else:
        print(f"Memory overhead: {(te_memory - pytorch_memory) / 1024**2:.2f} MB")

    pytorch_loss = pytorch_loss.float()
    te_loss = te_loss.float()

    if reduction == "none":
        assert torch.allclose(te_loss, pytorch_loss, rtol=1e-2, atol=1e-2), (
            f"Loss mismatch: PyTorch shape={pytorch_loss.shape}, TE shape={te_loss.shape}\n"
            f"PyTorch mean={pytorch_loss.mean().item()}, TE mean={te_loss.mean().item()}"
        )
    else:
        assert torch.allclose(te_loss, pytorch_loss, rtol=1e-2, atol=1e-2), (
            f"Loss mismatch with reduction={reduction}: PyTorch={pytorch_loss}, TE={te_loss}"
        )


@pytest.mark.skipif(not HAVE_TE_PARALLEL_CE, reason=MISSING_TE_PARALLEL_CE_MSG)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_te_parallel_cross_entropy_with_masking(reduction):
    """Tests te_parallel_cross_entropy with loss masking against masked_cross_entropy."""

    from nemo_automodel.components.loss.masked_ce import MaskedCrossEntropy

    device = torch.device("cuda")
    batch_size = 4
    seq_length = 100
    vocab_size = 128
    dtype = torch.bfloat16

    logits = torch.randn(batch_size, seq_length, vocab_size, dtype=dtype, device=device)
    targets = torch.randint(0, vocab_size, (batch_size, seq_length), device=device)
    # Put the mask on CPU to cover the branch that moves it to `labels.device`.
    loss_mask = torch.randint(0, 2, (batch_size, seq_length), device=torch.device("cpu"))
    if loss_mask.sum() == 0:
        loss_mask[0, 0] = 1
    num_label_tokens = int(loss_mask.sum().item())

    with torch.amp.autocast(device_type="cuda", dtype=dtype):
        # MaskedCrossEntropy fills in ignore_index for masked positions in-place, so we need to clone the targets for test correctness
        masked_ce_loss = MaskedCrossEntropy(reduction=reduction)(
            logits,
            targets.clone(),
            mask=loss_mask,
            num_label_tokens=(num_label_tokens if reduction == "sum" else None),
        )
        if reduction == "none":
            masked_ce_loss = masked_ce_loss.view(batch_size, seq_length)

    with torch.amp.autocast(device_type="cuda", dtype=dtype):
        te_loss = TEParallelCrossEntropy(reduction=reduction)(
            logits,
            targets.clone(),
            mask=loss_mask,
            num_label_tokens=(num_label_tokens if reduction == "sum" else None),
        )

    masked_ce_loss = masked_ce_loss.float()
    te_loss = te_loss.float()

    if reduction == "none":
        assert torch.allclose(te_loss, masked_ce_loss, rtol=1e-2, atol=1e-2), (
            f"Loss mismatch: MaskedCrossEntropy shape={masked_ce_loss.shape}, TEParallelCrossEntropy shape={te_loss.shape}\n"
            f"MaskedCrossEntropy mean={masked_ce_loss.mean().item()}, TEParallelCrossEntropy mean={te_loss.mean().item()}"
        )
    else:
        assert torch.allclose(te_loss, masked_ce_loss, rtol=1e-2, atol=1e-2), (
            f"Loss mismatch with reduction={reduction}: MaskedCrossEntropy={masked_ce_loss}, TEParallelCrossEntropy={te_loss}"
        )


@pytest.mark.skipif(not HAVE_TE_PARALLEL_CE, reason=MISSING_TE_PARALLEL_CE_MSG)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_te_parallel_cross_entropy_invalid_reduction_raises():
    device = torch.device("cuda")
    vocab_size = 128
    dtype = torch.bfloat16

    logits = torch.randn(2, 4, vocab_size, dtype=dtype, device=device)
    targets = torch.randint(0, vocab_size, (2, 4), device=device)

    with torch.amp.autocast(device_type="cuda", dtype=dtype):
        with pytest.raises(ValueError, match=r"Invalid reduction:"):
            TEParallelCrossEntropy(reduction="not-a-valid-reduction")(logits, targets)


def test_te_parallel_cross_entropy_rejects_per_token_weights():
    """TE parallel CE must not accept loss_weights.

    TE's Triton backward loads ``grad_output`` as a single scalar, so a
    per-token upstream gradient silently collapses to the first token's value:
    the loss would be right while every token trained with one sample's
    multiplier. Omitting the parameter is what makes the recipe's
    ``_supports_loss_weights`` gate reject this loss at setup.
    """
    from nemo_automodel.recipes.llm.train_ft import _supports_loss_weights

    parameters = inspect.signature(TEParallelCrossEntropy.__call__).parameters
    assert "loss_weights" not in parameters
    assert _supports_loss_weights(TEParallelCrossEntropy(reduction="sum")) is False


@pytest.mark.skipif(not HAVE_TE_PARALLEL_CE, reason=MISSING_TE_PARALLEL_CE_MSG)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_te_parallel_cross_entropy_does_not_mutate_labels():
    """The caller's labels must survive a masked TE loss unchanged.

    ``TEParallelCrossEntropy`` calls ``to_local()`` on a DTensor ``labels``, and
    that local shard aliases the DTensor's storage -- so an in-place fill would
    corrupt the caller's distributed tensor, not just a local copy.
    """
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 5, device="cuda")
    labels = torch.randint(high=5, size=(2, 4), device="cuda")
    mask = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]], device="cuda")

    before = labels.clone()
    TEParallelCrossEntropy()(logits, labels, mask=mask)

    assert torch.equal(labels, before), f"labels were mutated in place: {before.tolist()} -> {labels.tolist()}"


@pytest.mark.skipif(not HAVE_TE_PARALLEL_CE, reason=MISSING_TE_PARALLEL_CE_MSG)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("sliced", ["logits", "labels", "both"])
def test_te_parallel_cross_entropy_shifted_views_match_pytorch(sliced, reduction):
    """Shifted views with batch > 1 give PyTorch's loss and gradient.

    Regression for #5182: ``logits[:, :-1, :]`` and ``labels[:, 1:]`` keep a unit
    last stride, but their rows are not one stride apart across the batch
    boundary. The kernels walked every row at one stride, so the second sample
    read the wrong logits and labels, the forward wrote gradient values into the
    first sample's excluded last position, and trailing rows kept their raw
    logits as the gradient.
    """
    torch.manual_seed(0)
    batch, seq, vocab = 2, 5, 16
    full_logits = torch.randn(batch, seq, vocab, device="cuda")
    full_labels = torch.randint(0, vocab, (batch, seq), device="cuda")
    full_labels[1, 2] = -100  # an ignored token inside the shifted view

    backing = full_logits.clone().requires_grad_(True)
    logits = backing[:, :-1, :] if sliced in ("logits", "both") else backing[:, :-1, :].contiguous()
    labels = full_labels[:, 1:] if sliced in ("labels", "both") else full_labels[:, 1:].contiguous()
    loss = TEParallelCrossEntropy(reduction=reduction)(logits, labels)

    reference_leaf = full_logits.clone().requires_grad_(True)
    reference = F.cross_entropy(
        reference_leaf[:, :-1, :].reshape(-1, vocab), full_labels[:, 1:].reshape(-1), reduction=reduction
    )
    if reduction == "none":
        reference = reference.view(batch, seq - 1)

    torch.testing.assert_close(loss, reference)
    # Nothing may be written outside the view.
    torch.testing.assert_close(backing.detach()[:, -1], full_logits[:, -1], rtol=0, atol=0)

    if reduction == "none":
        weights = torch.rand_like(reference)
        (loss * weights).sum().backward()
        (reference * weights).sum().backward()
    else:
        loss.backward()
        reference.backward()
    torch.testing.assert_close(backing.grad, reference_leaf.grad)


@pytest.mark.skipif(not HAVE_TE_PARALLEL_CE, reason=MISSING_TE_PARALLEL_CE_MSG)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("layout", ["contiguous", "padded_rows", "strided_labels", "strided_vocab"])
def test_te_parallel_cross_entropy_strides_and_buffer_reuse(layout: str) -> None:
    """Use the declared row and label strides and reuse writable logits when possible."""
    torch.manual_seed(37)
    batch, seq, vocab = 2, 5, 7
    backing = torch.randn(batch, seq, vocab, device="cuda")
    logits = backing
    labels = torch.randint(vocab, (batch, seq), device="cuda")
    if layout == "padded_rows":
        backing = F.pad(backing, (0, 3), value=0.37)
        logits = backing[..., :vocab]
    elif layout == "strided_labels":
        labels = torch.stack((labels, (labels + 1) % vocab), dim=-1)[..., 0]
    elif layout == "strided_vocab":
        backing = torch.stack((backing, torch.zeros_like(backing)), dim=-1).flatten(-2)
        logits = backing[..., ::2]

    original = backing.clone()
    ref_logits = logits.clone().requires_grad_()
    logits.requires_grad_()
    weights = torch.linspace(0.1, 0.9, batch * seq, device="cuda").view(batch, seq)
    ref_loss = F.cross_entropy(ref_logits.flatten(0, 1), labels.flatten(), reduction="none").view_as(labels)
    (ref_grad,) = torch.autograd.grad(ref_loss, ref_logits, grad_outputs=weights)

    loss = TEParallelCrossEntropy(reduction="none")(logits, labels)
    (grad,) = torch.autograd.grad(loss, logits, grad_outputs=weights)

    torch.testing.assert_close(loss, ref_loss)
    torch.testing.assert_close(grad, ref_grad)
    if layout == "strided_vocab":
        torch.testing.assert_close(backing, original, rtol=0, atol=0)
    else:
        torch.testing.assert_close(logits.detach(), ref_grad)
        if layout == "padded_rows":
            torch.testing.assert_close(backing[..., vocab:], original[..., vocab:], rtol=0, atol=0)


@pytest.mark.skipif(not HAVE_TE_PARALLEL_CE, reason=MISSING_TE_PARALLEL_CE_MSG)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("row_stride", [0, 1])
def test_te_parallel_cross_entropy_copies_overlapping_logits_rows(row_stride: int) -> None:
    """Overlapping token rows need separate gradient storage, even with unit vocabulary stride."""
    backing = torch.tensor([2.0, 0.0, 1.0], device="cuda", requires_grad=True)
    labels = torch.tensor([[0, 1]], device="cuda")
    original = backing.detach().clone()
    ref_backing = original.clone().requires_grad_()
    ref_logits = ref_backing.as_strided((1, 2, 2), (3, row_stride, 1))
    ref_loss = F.cross_entropy(ref_logits.reshape(2, 2), labels.reshape(2), reduction="sum")
    (ref_grad,) = torch.autograd.grad(ref_loss, ref_backing)

    logits = backing.as_strided((1, 2, 2), (3, row_stride, 1))
    loss = TEParallelCrossEntropy(reduction="sum")(logits, labels)
    (grad,) = torch.autograd.grad(loss, backing)

    torch.testing.assert_close(backing, original, rtol=0, atol=0)
    torch.testing.assert_close(loss, ref_loss)
    torch.testing.assert_close(grad, ref_grad)
