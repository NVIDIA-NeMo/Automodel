# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import gc
import io

import pytest
import torch

from tests.unit_tests.models.dory2.test_dory2_model import conditioned_model


@pytest.mark.cpu_only
def test_checkpoint_input_offload_requires_grouped_checkpoints():
    """The opt-in validates the byte limit and requires model-owned checkpoint groups."""
    with pytest.raises(ValueError, match="requires grouped activation checkpointing"):
        conditioned_model(max_pinned_checkpoint_bytes=1024)
    with pytest.raises(ValueError, match="must be nonnegative"):
        conditioned_model(checkpoint_group_size=2, max_pinned_checkpoint_bytes=-1)


@pytest.mark.cpu_only
def test_checkpoint_input_offload_keeps_cpu_state_and_outputs():
    """CPU follows the normal checkpoint path and uses the same checkpoint keys."""
    model = conditioned_model(checkpoint_group_size=2, max_pinned_checkpoint_bytes=4096)
    reference = conditioned_model(checkpoint_group_size=2)
    reference.load_state_dict(model.state_dict(), strict=True)
    restored = copy.deepcopy(model)
    ids = torch.arange(16).reshape(2, 8)
    torch.testing.assert_close(restored(ids).logits, reference(ids).logits, atol=0, rtol=0)
    assert model.model._checkpoint_input_offload.live_bytes == 0
    assert restored.model._checkpoint_input_offload.live_bytes == 0


@pytest.mark.run_only_on("GPU")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_checkpoint_input_offload_bounds_live_graphs_and_resumes():
    """Compare source-order logits, complete gradients, and momentum updates with ordinary checkpointing."""
    rows = 32
    model = conditioned_model(checkpoint_group_size=2).cuda()
    budget = rows * model.config.hidden_size * next(model.parameters()).element_size()
    reference = copy.deepcopy(model)
    model = conditioned_model(checkpoint_group_size=2, max_pinned_checkpoint_bytes=budget).cuda()
    model.load_state_dict(reference.state_dict())
    offload = model.model._checkpoint_input_offload
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.05, momentum=0.9)
    tokens = torch.arange(rows, device="cuda")
    offsets = torch.tensor([0, 13, rows], dtype=torch.int32, device="cuda")
    kwargs = dict(qkv_format="thd", cu_seqlens=offsets, num_loops=3)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    with torch.cuda.stream(stream):
        first = model(tokens, **kwargs)
        assert offload.live_bytes == budget
        second = model(tokens.flip(0), **kwargs)
        assert offload.live_bytes == budget
        torch.testing.assert_close(second.logits, reference(tokens.flip(0), **kwargs).logits, atol=0, rtol=0)
    torch.cuda.current_stream().wait_stream(stream)
    del second
    gc.collect()
    assert offload.live_bytes == budget
    first.logits.float().square().mean().backward(retain_graph=True)
    assert offload.live_bytes == budget
    model.zero_grad(set_to_none=True)
    first.logits.float().square().mean().backward()
    torch.cuda.current_stream().wait_stream(stream)
    del first
    gc.collect()
    assert offload.live_bytes == 0

    abandoned = model(tokens, **kwargs)
    assert offload.live_bytes == budget
    del abandoned
    gc.collect()
    assert offload.live_bytes == 0

    def step(net, optim, ids):
        optim.zero_grad(set_to_none=True)
        out = net(ids, **kwargs).logits
        out.float().square().mean().backward()
        optim.step()
        return out.detach()

    model_logits = step(model, optimizer, tokens)
    baseline_logits = step(reference, reference_optimizer, tokens)
    torch.testing.assert_close(model_logits, baseline_logits, atol=0, rtol=0)
    for a, b in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=0, rtol=0)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert offload.live_bytes == 0

    snapshot = io.BytesIO()
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, snapshot)
    snapshot.seek(0)
    restored_state = torch.load(snapshot, map_location="cuda", weights_only=True)
    restored = conditioned_model(checkpoint_group_size=2, max_pinned_checkpoint_bytes=budget).cuda()
    restored.load_state_dict(restored_state["model"], strict=True)
    restored_optimizer = torch.optim.SGD(restored.parameters(), lr=0.05, momentum=0.9)
    restored_optimizer.load_state_dict(restored_state["optimizer"])
    assert restored.model._checkpoint_input_offload.live_bytes == 0
    changed_tokens = tokens.roll(1)
    actual = step(restored, restored_optimizer, changed_tokens)
    expected = step(reference, reference_optimizer, changed_tokens)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for a, b in zip(restored.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=0, rtol=0)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
