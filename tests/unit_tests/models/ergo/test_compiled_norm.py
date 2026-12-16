# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU numerical checks for opt-in compiled expert normalization."""

import functools

import pytest
import torch
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

from nemo_automodel.components.models.ergo.layers import ErgoExpertOutputNorm
from nemo_automodel.components.moe.parallelizer import router_save_checkpoint_policy


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA Inductor")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows", [0, 7])
def test_compiled_expert_norm_gradients_and_checkpoint(dtype: torch.dtype, rows: int) -> None:
    """Uneven/empty routing preserves parameter identity through recomputation."""
    if torch._dynamo.config.disable:
        pytest.skip("Compiled normalization requires TORCHDYNAMO_DISABLE=0")
    torch.manual_seed(91)
    eager = ErgoExpertOutputNorm(6, 8192, 1e-12).cuda()
    compiled = ErgoExpertOutputNorm(6, 8192, 1e-12, compile_norm=True).cuda()
    with torch.no_grad():
        eager.scale.uniform_(0.2, 1.8)
    compiled.load_state_dict(eager.state_dict())
    original_scale = compiled.scale
    optimizer = torch.optim.SGD(compiled.parameters(), lr=1e-3)
    x = torch.randn(rows, 8192, dtype=dtype, device="cuda", requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    counts = torch.tensor([0, 0, rows // 2, 0, rows - rows // 2], device="cuda")

    def forward(values: torch.Tensor) -> torch.Tensor:
        return compiled(values, counts)

    output = checkpoint(
        forward,
        x,
        use_reentrant=False,
        context_fn=functools.partial(create_selective_checkpoint_contexts, router_save_checkpoint_policy(8192, 6)),
    )
    reference = eager(reference_x, counts)
    upstream = torch.randn_like(output)
    output.backward(upstream)
    reference.backward(upstream)
    assert output.dtype == dtype
    assert compiled.scale is original_scale
    assert compiled.scale.grad.dtype == torch.float32
    tolerance = 5e-3 if dtype == torch.bfloat16 else 2e-5
    for actual, expected in ((output, reference), (x.grad, reference_x.grad), (compiled.scale.grad, eager.scale.grad)):
        assert torch.isfinite(actual).all()
        delta = torch.linalg.vector_norm(actual.float() - expected.float())
        denominator = torch.linalg.vector_norm(expected.float()).clamp_min(1e-20)
        assert delta / denominator <= tolerance
    assert compiled.scale.grad[[0, 1, 3, 5]].count_nonzero() == 0
    expected_update = original_scale.detach() - 1e-3 * original_scale.grad
    optimizer.step()
    assert compiled.scale is original_scale
    torch.testing.assert_close(compiled.scale, expected_update)


def test_checkpoint_worker_inherits_and_restores_compile_budget() -> None:
    """A worker's default limit must not invalidate previously compiled variants."""
    from collections.abc import Iterator
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager

    from nemo_automodel.components.models.ergo.layers import ErgoBlock
    from tests.unit_tests.models.ergo.test_model import backend, tiny_config

    config = tiny_config()
    settings = backend()
    settings.compile_norm = True
    block = ErgoBlock(config, config.num_dense_blocks, settings, torch.float32)
    events = []

    @contextmanager
    def original_context() -> Iterator[None]:
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    with torch._dynamo.config.patch(cache_size_limit=13, accumulated_cache_size_limit=51):
        factory = block.nemo_checkpoint_context_fn(lambda: (original_context(), original_context()))
        forward, recompute = factory()

    def recompute_on_worker() -> None:
        with torch._dynamo.config.patch(cache_size_limit=1, accumulated_cache_size_limit=2):
            with forward:
                assert torch._dynamo.config.cache_size_limit == 13
            assert torch._dynamo.config.cache_size_limit == 1
            with pytest.raises(RuntimeError, match="unwind"):
                with recompute:
                    assert torch._dynamo.config.cache_size_limit == 13
                    assert torch._dynamo.config.accumulated_cache_size_limit == 51
                    raise RuntimeError("unwind")
            assert torch._dynamo.config.cache_size_limit == 1
            assert torch._dynamo.config.accumulated_cache_size_limit == 2

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(recompute_on_worker).result()
    assert events == ["enter", "exit", "enter", "exit"]
    settings.compile_norm = False
    eager = ErgoBlock(config, config.num_dense_blocks, settings, torch.float32)
    assert eager.nemo_checkpoint_context_fn(factory) is factory
