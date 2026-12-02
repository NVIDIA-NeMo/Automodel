# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU numerical checks of Ergo's elementwise kernels against the eager chains they replace."""

import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.ergo import kernels
from nemo_automodel.components.models.ergo.config import ErgoConfig
from nemo_automodel.components.models.ergo.layers import ErgoBlock

requires_gpu_triton = pytest.mark.skipif(
    not torch.cuda.is_available() or not kernels.HAVE_TRITON, reason="CUDA and Triton are required"
)
requires_gpu_quack = pytest.mark.skipif(
    not torch.cuda.is_available() or not kernels.has_library_rms_norm(), reason="CUDA and quack-kernels are required"
)
requires_gpu_te = pytest.mark.skipif(
    not torch.cuda.is_available() or not kernels.has_squared_relu(), reason="CUDA and Transformer Engine are required"
)

EPS = 1e-12
# A BF16 value differs from its neighbour by 2 ** -8 relative. The kernels differ from the eager chains only
# in the accumulation order of FP32 sums, which moves a few values per million by one such step; a chain with
# a wrong rounding sequence moves about a quarter of them (see the negative control below).
BF16_TOLERANCE = 2e-4
FP32_TOLERANCE = 2e-6


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Return the L2 distance of two tensors of one shape, relative to the L2 norm of the second."""
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    delta = torch.linalg.vector_norm(actual.float() - expected.float())
    return float(delta / torch.linalg.vector_norm(expected.float()).clamp_min(1e-30))


def _tolerance(tensor: torch.Tensor) -> float:
    return FP32_TOLERANCE if tensor.dtype == torch.float32 else BF16_TOLERANCE


def _eager_expert_norm(x: torch.Tensor, scale: torch.Tensor, counts: list[int]) -> torch.Tensor:
    """The eager per-expert norm.

    Args:
        x: Expert outputs of shape [rows, hidden], grouped by expert.
        scale: FP32 scales of shape [experts, hidden].
        counts: Rows of every expert.

    Returns:
        Tensor of shape [rows, hidden] in the dtype of ``x``.
    """
    segments = [
        F.rms_norm(segment, (x.shape[-1],), scale[index], EPS).to(x.dtype)
        for index, segment in enumerate(x.split(counts))
        if counts[index]
    ]
    return torch.cat(segments)


@requires_gpu_quack
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_library_rms_norm_matches_the_eager_chain_on_a_projection_slice(dtype: torch.dtype) -> None:
    """Query heads are a [batch, sequence, heads, head_dim] view of the first columns of a wider projection."""
    torch.manual_seed(5)
    heads, head_dim = 6, 128
    projection = torch.randn(2, 9, heads * head_dim + 40, device="cuda", dtype=dtype) * 3
    weight = torch.rand(head_dim, device="cuda") + 0.5
    upstream = torch.randn(2, 9, heads, head_dim, device="cuda", dtype=dtype)

    results = []
    for use_kernel in (True, False):
        source = projection.clone().requires_grad_()
        scale = weight.clone().requires_grad_()
        query = source[..., : heads * head_dim].reshape(2, 9, heads, head_dim)
        if use_kernel:
            output = kernels.library_rms_norm(query, scale, EPS, out_dtype=dtype)
        else:
            output = F.rms_norm(query, (head_dim,), scale, EPS).to(dtype)
        output.backward(upstream)
        results.append((output, source.grad, scale.grad))

    for actual, expected in zip(*results):
        assert _relative_error(actual, expected) <= _tolerance(expected)
    # The columns after the slice belong to other projections and receive no gradient from it.
    assert results[0][1][..., heads * head_dim :].count_nonzero() == 0


@requires_gpu_triton
def test_expert_norm_matches_the_eager_chain_with_uneven_and_empty_experts() -> None:
    torch.manual_seed(7)
    hidden = 8192
    counts = [5, 0, 1300, 0, 71, 9]
    rows = sum(counts)
    values = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) * 2
    scales = torch.rand(len(counts), hidden, device="cuda") + 0.5
    upstream = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)

    results = []
    for use_kernel in (True, False):
        x = values.clone().requires_grad_()
        scale = scales.clone().requires_grad_()
        if use_kernel:
            output = kernels.rms_norm(x, scale, EPS, out_dtype=torch.bfloat16, group_sizes=torch.tensor(counts))
        else:
            output = _eager_expert_norm(x, scale, counts)
        output.backward(upstream)
        results.append((output, x.grad, scale.grad))

    for actual, expected in zip(*results):
        assert _relative_error(actual, expected) <= _tolerance(expected)
    assert results[0][2][[1, 3]].count_nonzero() == 0


@requires_gpu_quack
def test_tolerance_detects_a_wrong_rounding_sequence() -> None:
    """Rounding the normalized values before the scale is a different chain, and the tolerance rejects it."""
    torch.manual_seed(11)
    hidden = 8192
    x = torch.randn(64, hidden, device="cuda", dtype=torch.bfloat16) * 2
    scale = torch.rand(hidden, device="cuda") + 0.5
    reference = F.rms_norm(x, (hidden,), scale, EPS)
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + EPS)
    rounded_twice = (normalized.to(torch.bfloat16).float() * scale).to(torch.bfloat16)

    assert reference.dtype == torch.bfloat16
    kernel = kernels.library_rms_norm(x, scale, EPS, out_dtype=torch.bfloat16)
    assert _relative_error(kernel, reference) <= BF16_TOLERANCE
    assert _relative_error(rounded_twice, reference) > 5 * BF16_TOLERANCE


@requires_gpu_triton
def test_shared_norm_adds_the_routed_output_after_rounding() -> None:
    torch.manual_seed(13)
    hidden = 8192
    routed_values = torch.randn(33, hidden, device="cuda", dtype=torch.bfloat16)
    shared_values = torch.randn(33, hidden, device="cuda", dtype=torch.bfloat16) * 4
    weight = torch.rand(hidden, device="cuda") + 0.5
    upstream = torch.randn(33, hidden, device="cuda", dtype=torch.bfloat16)

    results = []
    for use_kernel in (True, False):
        routed = routed_values.clone().requires_grad_()
        shared = shared_values.clone().requires_grad_()
        scale = weight.clone().requires_grad_()
        if use_kernel:
            output = kernels.rms_norm(shared, scale, EPS, out_dtype=torch.bfloat16, addend=routed)
        else:
            normalized = F.rms_norm(shared, (hidden,), scale, EPS).to(torch.bfloat16)
            output = (routed.float() + normalized.float()).to(torch.bfloat16)
        output.backward(upstream)
        results.append((output, routed.grad, shared.grad, scale.grad))

    for actual, expected in zip(*results):
        assert _relative_error(actual, expected) <= _tolerance(expected)
    assert torch.equal(results[0][1], upstream)


@requires_gpu_triton
@pytest.mark.parametrize("train_coefficients", [True, False])
def test_norm_residual_matches_the_eager_chain(train_coefficients: bool) -> None:
    torch.manual_seed(17)
    hidden = 8192
    branch_values = torch.randn(3, 21, hidden, device="cuda", dtype=torch.bfloat16)
    residual_values = torch.randn(3, 21, hidden, device="cuda")
    vectors = [torch.rand(hidden, device="cuda") + 0.5 for _ in range(3)]
    upstream = torch.randn(3, 21, hidden, device="cuda")

    results = []
    for use_kernel in (True, False):
        branch = branch_values.clone().requires_grad_()
        residual = residual_values.clone().requires_grad_()
        weight, beta, alpha = (vector.clone().requires_grad_(train_coefficients) for vector in vectors)
        if use_kernel:
            output = kernels.rms_norm_residual(branch, weight, EPS, beta=beta, alpha=alpha, residual=residual)
        else:
            output = beta * F.rms_norm(branch.float(), (hidden,), weight, EPS) + alpha * residual
        output.backward(upstream)
        gradients = [branch.grad, residual.grad]
        if train_coefficients:
            gradients += [weight.grad, beta.grad, alpha.grad]
        results.append((output, *gradients))

    for actual, expected in zip(*results):
        assert _relative_error(actual, expected) <= _tolerance(expected)


@requires_gpu_triton
def test_scale_gradient_is_identical_across_runs() -> None:
    """The per-expert scale gradient is a fixed-order reduction, not an atomic accumulation."""
    torch.manual_seed(19)
    hidden = 8192
    counts = (3, 2000, 0, 45)
    x = torch.randn(sum(counts), hidden, device="cuda", dtype=torch.bfloat16)
    upstream = torch.randn(sum(counts), hidden, device="cuda", dtype=torch.bfloat16)

    gradients = []
    for _ in range(2):
        scale = torch.full((len(counts), hidden), 0.75, device="cuda", requires_grad=True)
        output = kernels.rms_norm(
            x, scale, EPS, out_dtype=torch.bfloat16, group_sizes=torch.tensor(counts, device="cuda")
        )
        output.backward(upstream)
        gradients.append(scale.grad)

    assert torch.equal(gradients[0], gradients[1])
    assert gradients[0].abs().sum() > 0


@requires_gpu_triton
@pytest.mark.parametrize("layer_id", [0, 1, 3])
def test_block_with_kernels_matches_the_eager_block(layer_id: int) -> None:
    """A dense, a local and a global block agree with the eager operators in outputs and every gradient."""
    torch.manual_seed(23 + layer_id)

    def build(elementwise_backend: str, rope: str) -> ErgoBlock:
        config = ErgoConfig(
            vocab_size=64,
            hidden_size=512,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=128,
            local_attention_window=8,
            num_experts=4,
            num_experts_per_tok=2,
            first_dense_intermediate_size=640,
            moe_intermediate_size=320,
            shared_intermediate_size=448,
            compute_dtype="bfloat16",
            elementwise_backend=elementwise_backend,
        )
        backend = BackendConfig(
            attn="sdpa",
            linear="torch",
            rope=rope,
            experts="torch_mm",
            dispatcher="torch",
            rope_fusion=False,
            enable_hf_state_dict_adapter=False,
        )
        return ErgoBlock(config, layer_id, backend, torch.bfloat16)

    eager = build("torch", "torch")
    with torch.no_grad():
        for name, parameter in eager.named_parameters():
            if parameter.ndim == 1 or name.endswith(".scale"):
                parameter.uniform_(0.5, 1.5)
            else:
                torch.nn.init.normal_(parameter, std=0.05)
        for name, buffer in eager.named_buffers():
            if name.endswith("e_score_correction_bias"):
                buffer.zero_()
    fused = build("fused", "triton")
    fused.load_state_dict(eager.state_dict())
    eager, fused = eager.cuda(), fused.cuda()

    values = torch.randn(2, 24, 512, device="cuda")
    positions = torch.arange(24, device="cuda").expand(2, 24)
    upstream = torch.randn(2, 24, 512, device="cuda")
    results = []
    for block in (fused, eager):
        residual = values.clone().requires_grad_()
        output = block(residual, positions, None, None)
        output.backward(upstream)
        results.append((output, residual.grad, {name: p.grad for name, p in block.named_parameters()}))

    (output, input_grad, grads), (expected_output, expected_input_grad, expected_grads) = results
    assert output.dtype == torch.float32
    # BF16 branches round at every step; one step of the fused chain can land on the other side of a tie.
    assert _relative_error(output, expected_output) <= 2e-3
    assert _relative_error(input_grad, expected_input_grad) <= 2e-2
    assert grads.keys() == expected_grads.keys()
    for name, expected in expected_grads.items():
        assert (grads[name] is None) == (expected is None), name
        if expected is not None and expected.abs().sum() > 0:
            assert _relative_error(grads[name], expected) <= 5e-2, name


def test_elementwise_backend_is_validated() -> None:
    with pytest.raises(ValueError, match="elementwise_backend"):
        ErgoConfig(elementwise_backend="cuda")


@requires_gpu_te
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_squared_relu_is_bit_identical_to_the_eager_chain(dtype: torch.dtype) -> None:
    torch.manual_seed(29)
    values = torch.randn(3, 17, 640, device="cuda", dtype=dtype) * 3
    upstream = torch.randn(3, 17, 640, device="cuda", dtype=dtype)

    results = []
    for use_kernel in (True, False):
        x = values.clone().requires_grad_()
        output = kernels.squared_relu(x) if use_kernel else F.relu(x.float()).square().to(dtype)
        output.backward(upstream)
        results.append((output, x.grad))

    (output, gradient), (expected_output, expected_gradient) = results
    assert output.dtype == dtype and (expected_output > 0).any() and (expected_output == 0).any()
    assert torch.equal(output, expected_output)
    assert torch.equal(gradient, expected_gradient)
