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
import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components.loss.linear_ce import (
    HAVE_CUT_CROSS_ENTROPY,
    FusedLinearCrossEntropy,
)


def test_resolve_lm_weight_returns_regular_tensor_unchanged():
    weight = torch.randn(8, 4, requires_grad=True)

    assert FusedLinearCrossEntropy.resolve_lm_weight(weight, grad_reduce_group=None) is weight


@pytest.mark.skipif(not HAVE_CUT_CROSS_ENTROPY, reason="Linear loss CE is not installed")
def test_fused_cross_entropy():
    """Tests FusedLinearCrossEntropy against PyTorch's CE.

    * has close output with PyTorch's cross_entropy
    * uses less memory than PyTorch's cross_entropy
    """
    if not torch.cuda.is_available():
        pytest.skip("This test requires a GPU")

    device = torch.device("cuda")
    batch_size = 8
    seq_length = 2048  # Added sequence length dimension
    hidden_dim = 4096
    vocab_size = 128256
    dtype = torch.bfloat16
    # Create inputs on GPU
    hidden_states = torch.randn(batch_size, seq_length, hidden_dim, dtype=dtype, device=device)
    weight = torch.randn(vocab_size, hidden_dim, dtype=dtype, device=device)  # Note: transposed shape
    targets = torch.randint(0, vocab_size, (batch_size, seq_length), device=device)

    # Measure memory for PyTorch implementation
    torch.cuda.reset_peak_memory_stats()
    with torch.amp.autocast(device_type="cuda", dtype=dtype):
        # Reshape for matmul: [batch_size, seq_length, hidden_dim] -> [batch_size * seq_length, hidden_dim]
        hidden_states_reshaped = hidden_states.reshape(-1, hidden_dim)
        logits = torch.matmul(hidden_states_reshaped, weight.t())  # Use transpose for matmul
        # Reshape targets for loss: [batch_size, seq_length] -> [batch_size * seq_length]
        targets_reshaped = targets.reshape(-1)
        pytorch_loss = F.cross_entropy(logits, targets_reshaped, reduction="sum")
    pytorch_memory = torch.cuda.max_memory_allocated()

    torch.cuda.empty_cache()  # Clear CUDA cache
    import gc

    gc.collect()

    # Measure memory for fused implementation
    torch.cuda.reset_peak_memory_stats()
    with torch.amp.autocast(device_type="cuda", dtype=dtype):
        fused_loss = FusedLinearCrossEntropy()(hidden_states, targets, weight)
    fused_memory = torch.cuda.max_memory_allocated()

    # Compare results and memory usage
    print("\nMemory usage comparison:")
    print(f"PyTorch implementation: {pytorch_memory / 1024**2:.2f} MB")
    print(f"Fused implementation: {fused_memory / 1024**2:.2f} MB")
    print(f"Memory savings: {(pytorch_memory - fused_memory) / 1024**2:.2f} MB")

    # Convert both losses to float32 for comparison
    pytorch_loss = pytorch_loss.float()
    fused_loss = fused_loss.float()

    # Check if the losses are close
    assert torch.allclose(fused_loss, pytorch_loss, rtol=1e-2, atol=1e-2), (
        f"Loss mismatch: PyTorch={pytorch_loss.item()}, Fused={fused_loss.item()}"
    )
    # Check if the fused implementation uses less memory
    assert fused_memory < pytorch_memory, "Fused implementation should use less memory than PyTorch implementation"


def test_fused_cross_entropy_raises_when_dependency_missing(monkeypatch):
    """Ensure that FusedLinearCrossEntropy raises ImportError if the optional
    cut_cross_entropy package is not available (HAVE_CUT_CROSS_ENTROPY=False).

    This exercises the guard clause on line ~150 of linear_ce.py.
    """

    from nemo_automodel.components.loss import linear_ce as linear_ce_mod

    # Temporarily pretend the optional dependency is missing
    monkeypatch.setattr(linear_ce_mod, "HAVE_CUT_CROSS_ENTROPY", False)

    loss_fn = linear_ce_mod.FusedLinearCrossEntropy()

    # Dummy tensors - they will not be used because we expect an early ImportError
    hidden = torch.randn(1, 2, 3)
    labels = torch.zeros(1, 2, dtype=torch.long)
    weight = torch.randn(4, 3)

    with pytest.raises(ImportError) as exc_info:
        loss_fn(hidden, labels, weight)

    # The error message should point users to the missing package
    from nemo_automodel.shared.import_utils import MISSING_CUT_CROSS_ENTROPY_MSG

    assert MISSING_CUT_CROSS_ENTROPY_MSG in str(exc_info.value)


def test_is_triton_greater_or_equal(monkeypatch):
    """Unit test for new_is_triton_greater_or_equal helper (lines 89-99).

    We monkeypatch importlib.metadata.version to control the installed
    version string and assert the comparison logic works as intended.
    """

    from importlib.metadata import PackageNotFoundError

    from nemo_automodel.components.loss import linear_ce as linear_ce_mod

    def _metadata_version(versions):
        def _version(package_name):
            try:
                return versions[package_name]
            except KeyError:
                raise PackageNotFoundError(package_name)

        return _version

    # Case 1: installed version is higher ⇒ function returns True
    monkeypatch.setattr(linear_ce_mod, "metadata_version", _metadata_version({"pytorch-triton": "3.5.0"}))
    assert linear_ce_mod.new_is_triton_greater_or_equal("3.1.0") is True

    # Case 2: installed version is lower ⇒ returns False
    monkeypatch.setattr(linear_ce_mod, "metadata_version", _metadata_version({"pytorch-triton": "2.9.0"}))
    assert linear_ce_mod.new_is_triton_greater_or_equal("3.1.0") is False

    # Case 3: pytorch-triton package missing, but triton is installed ⇒ use triton
    monkeypatch.setattr(linear_ce_mod, "metadata_version", _metadata_version({"triton": "3.5.0"}))
    assert linear_ce_mod.new_is_triton_greater_or_equal("3.1.0") is True

    # Case 4: package not installed ⇒ PackageNotFoundError ⇒ returns False
    def _raise_package_not_found(package_name):
        raise PackageNotFoundError(package_name)

    monkeypatch.setattr(linear_ce_mod, "metadata_version", _raise_package_not_found)
    assert linear_ce_mod.new_is_triton_greater_or_equal("3.1.0") is False


def test_is_triton_greater_or_equal_3_2_0(monkeypatch):
    """Ensure the convenience wrapper compares against 3.1.0 (despite name)."""

    from nemo_automodel.components.loss import linear_ce as linear_ce_mod

    monkeypatch.setattr(linear_ce_mod, "metadata_version", lambda _: "3.5.0")
    assert linear_ce_mod.new_is_triton_greater_or_equal_3_2_0() is True

    monkeypatch.setattr(linear_ce_mod, "metadata_version", lambda _: "3.0.0")
    assert linear_ce_mod.new_is_triton_greater_or_equal_3_2_0() is False


def test_fused_cross_entropy_normalizes_by_num_tokens(monkeypatch):
    """When num_label_tokens is passed and reduction='sum', the returned loss
    should be divided by that value. We monkeypatch the external dependency to
    avoid requiring the real cut_cross_entropy implementation.
    """

    from nemo_automodel.components.loss import linear_ce as linear_ce_mod

    # Pretend the optional package is present
    monkeypatch.setattr(linear_ce_mod, "HAVE_CUT_CROSS_ENTROPY", True)

    # Replace linear_cross_entropy with a deterministic stub that returns a scalar tensor
    def _fake_linear_ce(hidden, weight, targets=None, **kwargs):  # noqa: D401,E501 - signature match not required
        return torch.tensor(20.0)

    monkeypatch.setattr(linear_ce_mod, "linear_cross_entropy", _fake_linear_ce, raising=False)

    loss_fn = linear_ce_mod.FusedLinearCrossEntropy(reduction="sum")

    # Dummy tensors - shapes are irrelevant for the stub
    hidden = torch.randn(2, 3, 4)
    labels = torch.zeros(2, 3, dtype=torch.long)
    weight = torch.randn(5, 4)

    out = loss_fn(hidden, labels, weight, num_label_tokens=10)

    # The stub returns 20, so after division by 10 we expect 2.0
    assert torch.is_tensor(out)
    assert out.item() == pytest.approx(2.0)


def test_fused_cross_entropy_applies_per_token_weights(monkeypatch):
    """The fused path requests unreduced values before applying objective weights."""
    from nemo_automodel.components.loss import linear_ce as linear_ce_mod

    monkeypatch.setattr(linear_ce_mod, "HAVE_CUT_CROSS_ENTROPY", True)
    captured = {}

    def _fake_linear_ce(hidden, weight, targets=None, **kwargs):
        captured["reduction"] = kwargs["reduction"]
        return torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    monkeypatch.setattr(linear_ce_mod, "linear_cross_entropy", _fake_linear_ce, raising=False)
    loss_weights = torch.tensor([[0.5, 0.5], [1.5, 1.5]])
    out = linear_ce_mod.FusedLinearCrossEntropy(reduction="sum")(
        torch.randn(2, 2, 3),
        torch.zeros(2, 2, dtype=torch.long),
        torch.randn(5, 3),
        num_label_tokens=4,
        loss_weights=loss_weights,
    )

    assert captured["reduction"] == "none"
    assert out.item() == pytest.approx((0.5 + 1.0 + 4.5 + 6.0) / 4)


def test_fused_cross_entropy_accumulates_hidden_grad_in_fp32(monkeypatch):
    """The fused kernel must not accumulate the hidden-state gradient in bf16 or filter tokens."""
    from nemo_automodel.components.loss import linear_ce as linear_ce_mod

    monkeypatch.setattr(linear_ce_mod, "HAVE_CUT_CROSS_ENTROPY", True)
    captured = {}

    def _fake_linear_ce(hidden, weight, targets=None, **kwargs):
        captured.update(kwargs)
        return torch.tensor(1.0)

    monkeypatch.setattr(linear_ce_mod, "linear_cross_entropy", _fake_linear_ce, raising=False)
    linear_ce_mod.FusedLinearCrossEntropy()(
        torch.randn(1, 2, 3), torch.zeros(1, 2, dtype=torch.long), torch.randn(5, 3)
    )

    assert captured["accum_e_fp32"] is True
    assert captured["filter_eps"] is None
    assert captured["impl"] == "cce"


def test_fused_cross_entropy_torch_compile_impl_omits_cce_options(monkeypatch):
    """impl='torch_compile' is forwarded without the cce-only kernel options."""
    from nemo_automodel.components.loss import linear_ce as linear_ce_mod

    monkeypatch.setattr(linear_ce_mod, "HAVE_CUT_CROSS_ENTROPY", True)
    captured = {}

    def _fake_linear_ce(hidden, weight, targets=None, **kwargs):
        captured.update(kwargs)
        return torch.tensor(1.0)

    monkeypatch.setattr(linear_ce_mod, "linear_cross_entropy", _fake_linear_ce, raising=False)
    linear_ce_mod.FusedLinearCrossEntropy(impl="torch_compile")(
        torch.randn(1, 2, 3), torch.zeros(1, 2, dtype=torch.long), torch.randn(5, 3)
    )

    assert captured["impl"] == "torch_compile"
    assert "accum_e_fp32" not in captured
    assert "filter_eps" not in captured


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the cce dtype check applies to CUDA inputs")
@pytest.mark.parametrize("fp32_operand", ["hidden_states", "lm_weight"])
def test_fused_cross_entropy_cce_rejects_fp32_operands(monkeypatch, fp32_operand):
    """An fp32 lm_head cannot train through the cce kernel; the loss says so up front."""
    from nemo_automodel.components.loss import linear_ce as linear_ce_mod

    monkeypatch.setattr(linear_ce_mod, "HAVE_CUT_CROSS_ENTROPY", True)
    monkeypatch.setattr(linear_ce_mod, "linear_cross_entropy", lambda *a, **k: torch.tensor(1.0), raising=False)
    hidden = torch.randn(1, 2, 3, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(5, 3, device="cuda", dtype=torch.bfloat16)
    if fp32_operand == "hidden_states":
        hidden = hidden.float()
    else:
        weight = weight.float()
    labels = torch.zeros(1, 2, dtype=torch.long, device="cuda")

    with pytest.raises(ValueError, match=f"requires bf16/fp16 {fp32_operand}"):
        linear_ce_mod.FusedLinearCrossEntropy()(hidden, labels, weight)
    # torch_compile projects with a plain matmul and keeps accepting fp32.
    linear_ce_mod.FusedLinearCrossEntropy(impl="torch_compile")(hidden, labels, weight)


def _torch_compile_stand_in(hidden, weight, targets=None, *, ignore_index=-100, reduction="sum", **_):
    """cut-cross-entropy's ``torch_compile`` projection, ``e @ c.T``, which aligns no dtypes itself."""
    assert hidden.dtype == weight.dtype, f"mixed operands reached the kernel: {hidden.dtype} vs {weight.dtype}"
    logits = (hidden @ weight.T).float()
    return F.cross_entropy(
        logits.view(-1, logits.shape[-1]), targets.view(-1), ignore_index=ignore_index, reduction=reduction
    )


@pytest.mark.parametrize(
    ("hidden_dtype", "weight_dtype"),
    [(torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)],
    ids=["bf16-backbone-fp32-head", "fp32-states-bf16-head"],
)
def test_fused_cross_entropy_projects_hidden_states_in_the_weight_dtype(monkeypatch, hidden_dtype, weight_dtype):
    """The loss projects in the dtype of the weight it consumes, so a bf16 backbone meets an fp32 head
    (DeepSeek V4.1, ``lm_head_precision: float32``) and fp32 FSDP outputs meet a gathered master weight."""
    from nemo_automodel.components.loss import linear_ce as linear_ce_mod

    monkeypatch.setattr(linear_ce_mod, "HAVE_CUT_CROSS_ENTROPY", True)
    monkeypatch.setattr(linear_ce_mod, "linear_cross_entropy", _torch_compile_stand_in, raising=False)
    torch.manual_seed(0)
    hidden = torch.randn(2, 5, 8, dtype=hidden_dtype, requires_grad=True)
    weight = torch.randn(11, 8, dtype=weight_dtype, requires_grad=True)
    labels = torch.randint(0, 11, (2, 5))
    labels[0, 0] = -100

    loss = linear_ce_mod.FusedLinearCrossEntropy(impl="torch_compile")(hidden, labels, weight, num_label_tokens=9)
    loss.backward()

    expected = F.cross_entropy(
        (hidden.detach().to(weight_dtype) @ weight.detach().T).float().view(-1, 11), labels.view(-1), reduction="sum"
    )
    torch.testing.assert_close(loss, expected / 9)
    assert hidden.grad is not None and hidden.grad.dtype == hidden_dtype  # the cast is differentiable
    assert weight.grad is not None and weight.grad.dtype == weight_dtype


def test_fused_cross_entropy_rejects_unknown_impl():
    with pytest.raises(ValueError, match="impl must be"):
        FusedLinearCrossEntropy(impl="cce_exact")


@pytest.mark.skipif(not HAVE_CUT_CROSS_ENTROPY or not torch.cuda.is_available(), reason="requires fused CE on CUDA")
@pytest.mark.parametrize("impl", ["cce", "torch_compile"])
def test_fused_weighted_cross_entropy_matches_pytorch_gradient(impl):
    """A real fused kernel must match the weighted PyTorch loss and gradients."""
    torch.manual_seed(3)
    hidden = torch.randn(2, 3, 8, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(13, 8, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    labels = torch.tensor([[1, 2, -100], [3, 4, 5]], device="cuda")
    loss_weights = torch.tensor([[0.5] * 3, [1.5] * 3], device="cuda")

    loss = FusedLinearCrossEntropy(impl=impl)(
        hidden,
        labels,
        weight,
        num_label_tokens=5,
        loss_weights=loss_weights,
    )
    reference_hidden = hidden.detach().float().requires_grad_()
    reference_weight = weight.detach().float().requires_grad_()
    logits = reference_hidden @ reference_weight.T
    if impl == "torch_compile":
        # torch_compile materializes BF16 logits before the fp32 CE, like MaskedCrossEntropy.
        logits = logits.bfloat16().float()
    per_token = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        reduction="none",
    ).reshape_as(labels)
    reference = (per_token * loss_weights).sum() / 5

    torch.testing.assert_close(loss, reference)
    loss.backward()
    reference.backward()
    torch.testing.assert_close(hidden.grad.float(), reference_hidden.grad, rtol=2.0e-2, atol=3.0e-3)
    torch.testing.assert_close(weight.grad.float(), reference_weight.grad, rtol=2.0e-2, atol=3.0e-3)


@pytest.mark.parametrize("packed_shape", [(6, 8), (1, 6, 8)])
@pytest.mark.parametrize("weighted", [False, True])
def test_fused_cross_entropy_thd_layout_matches_batched_targets(
    monkeypatch: pytest.MonkeyPatch, packed_shape: tuple[int, ...], weighted: bool
) -> None:
    """THD activations keep label order and gradients across original packed rows."""
    from nemo_automodel.components.loss import linear_ce as linear_ce_mod

    def strict_kernel(hidden, weight, *, targets, reduction, **kwargs):
        # CCE checks this before flattening; the old THD path violated it.
        assert hidden.shape[:-1] == targets.shape
        logits = hidden @ weight.T
        loss = F.cross_entropy(logits.reshape(-1, 13), targets.reshape(-1), reduction=reduction)
        return loss.reshape_as(targets) if reduction == "none" else loss

    monkeypatch.setattr(linear_ce_mod, "HAVE_CUT_CROSS_ENTROPY", True)
    monkeypatch.setattr(linear_ce_mod, "linear_cross_entropy", strict_kernel, raising=False)
    torch.manual_seed(3)
    hidden = torch.randn(packed_shape, requires_grad=True)
    weight = torch.randn(13, 8, requires_grad=True)
    labels = torch.tensor([[1, 2, -100], [3, 4, 5]])
    weights = torch.tensor([[0.5] * 3, [1.5] * 3]) if weighted else None
    result = FusedLinearCrossEntropy()(hidden, labels, weight, num_label_tokens=5, loss_weights=weights)
    actual_grads = torch.autograd.grad(result, (hidden, weight))
    ref_hidden = hidden.detach().clone().requires_grad_()
    ref_weight = weight.detach().clone().requires_grad_()
    per_token = F.cross_entropy(
        (ref_hidden.reshape(-1, 8) @ ref_weight.T), labels.reshape(-1), reduction="none"
    ).reshape_as(labels)
    reference = (per_token * weights if weighted else per_token).sum() / 5
    expected_grads = torch.autograd.grad(reference, (ref_hidden, ref_weight))
    torch.testing.assert_close(result, reference)
    for actual, expected in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA mixed-dtype GEMMs")
@pytest.mark.parametrize("need_hidden,need_weight", [(True, True), (False, True), (True, False)])
def test_tiled_cce_backward_accumulates_token_tiles(need_hidden, need_weight):
    from nemo_automodel.components.loss.linear_ce import _TiledCCEVocabChunkKernel

    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(17)
    x = torch.randn(13, 16, device=device, generator=rng).bfloat16()
    w = (torch.randn(19, 16, device=device, generator=rng) / 4).bfloat16()
    targets = torch.arange(13, device=device) - 3
    upstream = torch.randn(13, device=device, generator=rng)
    xf = x.float().requires_grad_()
    wf = w.float().requires_grad_()
    softcap = 3.0
    logits = softcap * ((xf @ wf.T) / softcap).tanh()
    # Include finite normalization mass from other shards. Negative targets have
    # their target logit on one of those shards and only contribute probabilities here.
    lse = torch.logaddexp(logits.logsumexp(-1), torch.ones_like(upstream))
    target_logit = logits.gather(1, targets.clamp_min(0)[:, None]).squeeze(1)
    (lse - torch.where(targets >= 0, target_logit, 0.0)).backward(upstream)

    kernel = _TiledCCEVocabChunkKernel(softcap)
    kernel._logit_tile_bytes = 4 * 5 * w.shape[0]
    dh, dw = kernel.backward(
        x, w, targets, lse.detach(), torch.zeros_like(lse), upstream, need_hidden=need_hidden, need_weight=need_weight
    )
    for actual, expected, requested in ((dh, xf.grad, need_hidden), (dw, wf.grad, need_weight)):
        if requested:
            torch.testing.assert_close(actual.float(), expected, rtol=0.009, atol=0.002)
        else:
            assert actual is None
