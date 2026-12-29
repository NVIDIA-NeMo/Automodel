# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext

import pytest
import torch

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.dory import DoryForCausalLM, ngpt_kernels
from tests.unit_tests.models.dory.test_dory_model import tiny_config


@pytest.mark.cpu_only
def test_packed_rotary_norm_option_preserves_cpu_forward():
    """An enabled optimization still uses the reference path for CPU inputs."""
    reference = DoryForCausalLM(tiny_config())
    model = DoryForCausalLM(tiny_config(), fuse_packed_rotary_norm=True)
    model.load_state_dict(reference.state_dict())
    ids = torch.arange(8).view(1, -1)
    torch.testing.assert_close(model(ids).logits, reference(ids).logits, atol=0, rtol=0)


@pytest.mark.run_only_on("GPU")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("scale_dtype", [torch.bfloat16, torch.float32])
def test_packed_rotary_norm_matches_te_forward_and_backward(scale_dtype):
    """Compare strided packed heads, a partial final tile and both learned scale dtypes to stock operators."""
    pytest.importorskip("triton")
    pytest.importorskip("transformer_engine.pytorch")
    from transformer_engine.pytorch.attention.rope import apply_rotary_pos_emb

    from nemo_automodel.components.models.dory.packed_rotary_norm import packed_rotary_norm

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(12)
    positions = torch.cat((torch.arange(43, device=device), torch.arange(86, device=device)))
    inv_frequency = 10000 ** (-torch.arange(128, device=device).float() / 128)
    phase = torch.outer(positions.float(), inv_frequency)
    angles = torch.cat((phase, phase), dim=-1).unsqueeze(1)
    cos, sin = angles.cos(), angles.sin()
    qgkv = torch.randn(129, 40, 256, dtype=torch.bfloat16, device=device, generator=generator)
    q = qgkv[:, :16].detach().requires_grad_()
    k = qgkv[:, 32:36].detach().requires_grad_()
    scale = (torch.randn(16, 256, dtype=scale_dtype, device=device, generator=generator) + 1).requires_grad_()

    def rotate(x):
        return apply_rotary_pos_emb(x.unsqueeze(1), angles.unsqueeze(1), tensor_format="sbhd", fused=True).squeeze(1)

    expected = ngpt_kernels.scaled_l2norm(rotate(q), scale), ngpt_kernels.l2norm(rotate(k))
    actual = (
        packed_rotary_norm(q, cos, sin, scale, ngpt_kernels.EPS),
        packed_rotary_norm(k, cos, sin, None, ngpt_kernels.EPS),
    )
    cotangents = tuple(torch.randn(y.shape, dtype=y.dtype, device=device, generator=generator) for y in expected)
    inputs = (q, k, scale)
    expected_grads = torch.autograd.grad(expected, inputs, cotangents)
    actual_grads = torch.autograd.grad(actual, inputs, cotangents)

    # A different reduction tree can change the rounding of a small number of BF16 values.
    for got, want in zip((*actual, *actual_grads), (*expected, *expected_grads), strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        error = (got.float() - want.float()).norm()
        assert error <= 1.5e-4 * want.float().norm()

    with torch.no_grad():
        shortcut = packed_rotary_norm(q, cos, sin, scale, ngpt_kernels.EPS)
    torch.testing.assert_close(shortcut, actual[0], rtol=0, atol=0)


@pytest.mark.run_only_on("GPU")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("fp8", [False, True])
def test_packed_rotary_norm_dispatches_during_hopper_checkpoint_replay(fp8, monkeypatch):
    """Check the real Hopper predicate and model gradients with grouped checkpointing."""
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("The fused dispatch requires Hopper")
    pytest.importorskip("triton")
    te = pytest.importorskip("transformer_engine.pytorch")
    from transformer_engine.common.recipe import Float8CurrentScaling

    from nemo_automodel.components.models.dory import packed_rotary_norm as rotary

    torch.manual_seed(82)
    config = tiny_config(
        hidden_size=512,
        intermediate_size=1024,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        sliding_window=64,
    )
    backend = BackendConfig(attn="te", linear="te", rope_fusion=False)
    reference = DoryForCausalLM(config, backend=backend, checkpoint_group_size=2).cuda().bfloat16().train()
    candidate = (
        DoryForCausalLM(config, backend=backend, checkpoint_group_size=2, fuse_packed_rotary_norm=True)
        .cuda()
        .bfloat16()
        .train()
    )
    candidate.load_state_dict(reference.state_dict(), strict=True)
    ids = torch.randint(0, config.vocab_size, (192,), device="cuda")
    inputs = dict(
        qkv_format="thd",
        cu_seqlens=torch.tensor([0, 64, 128, 192], device="cuda", dtype=torch.int32),
        max_seqlen=64,
        position_ids=torch.arange(64, device="cuda").repeat(3),
        num_loops=2,
        use_cache=False,
    )
    launch = rotary.packed_rotary_norm
    launches = []

    def count(x, cos, sin, scale, eps):
        launches.append(x.shape)
        return launch(x, cos, sin, scale, eps)

    monkeypatch.setattr(rotary, "packed_rotary_norm", count)
    outputs = []
    for model in (reference, candidate):
        recipe = Float8CurrentScaling() if fp8 else None
        with te.autocast(enabled=True, recipe=recipe) if fp8 else nullcontext():
            output = model(ids, **inputs).logits.float()
        before_backward = len(launches)
        output.square().mean().backward()
        outputs.append(output.detach())
        if model is reference:
            assert not launches
        else:
            assert 0 < before_backward < len(launches)

    expected, actual = outputs
    assert (actual - expected).norm() <= 1e-2 * expected.norm()
    error_sq = norm_sq = 0
    for baseline, fused in zip(reference.parameters(), candidate.parameters(), strict=True):
        assert (baseline.grad is None) == (fused.grad is None)
        if baseline.grad is not None:
            expected_grad = baseline.grad.float()
            error_sq += (expected_grad - fused.grad.float()).square().sum()
            norm_sq += expected_grad.square().sum()
    assert error_sq <= 1e-4 * norm_sq
