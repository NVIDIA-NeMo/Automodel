# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise River-1's native varlen CUDA attention with a partial context-parallel query shard."""

import math

import pytest
import torch

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.river1 import attention
from nemo_automodel.components.models.river1.config import River1Config

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the CUDA BF16 varlen kernel")


def _reference(q, k, v, positions, docs, start, window):
    """Compute every GQA head separately using the document and physical query position."""
    rows = slice(start, start + q.size(1))
    delta = positions[:, rows, None] - positions[:, None, :]
    visible = (docs[:, rows, None] == docs[:, None, :]) & (delta >= 0)
    if window is not None:
        visible &= delta < window
    outputs, weights = [], []
    for head in range(q.size(2)):
        kv_head = head // (q.size(2) // k.size(2))
        scores = q[:, :, head] @ k[:, :, kv_head].transpose(-1, -2) / math.sqrt(q.size(-1))
        probs = scores.masked_fill(~visible, -torch.inf).softmax(-1)
        weights.append(probs)
        outputs.append(probs @ v[:, :, kv_head])
    return torch.stack(outputs, dim=2), weights


@torch.no_grad()
def _saved_output_vjp(q, k, v, output, weights, direction):
    """Flash backward centers dP using dot(dO, saved BF16 O), accumulating in FP32."""
    dq, dk, dv = (torch.zeros_like(t) for t in (q, k, v))
    for head, probs in enumerate(weights):
        kv_head = head // (q.size(2) // k.size(2))
        grad = direction[:, :, head].float()
        # Round the independent forward result, so a faulty kernel cannot supply its own reference.
        saved = output[:, :, head].to(direction.dtype).float()
        row_dot = (grad * saved).sum(dim=-1, keepdim=True)
        dprob = grad @ v[:, :, kv_head].transpose(-1, -2)
        ds = probs * (dprob - row_dot) / math.sqrt(q.size(-1))
        dq[:, :, head] = ds @ k[:, :, kv_head]
        dk[:, :, kv_head] += ds.transpose(-1, -2) @ q[:, :, head]
        # The dV tensor-core product takes BF16 probabilities and BF16 dO, accumulating in FP32.
        dv[:, :, kv_head] += probs.to(direction.dtype).float().transpose(-1, -2) @ grad
    return dq, dk, dv


@pytest.mark.parametrize("backend", ["torch", "te"])
@pytest.mark.parametrize("window", [2048, None], ids=["local-w2048", "global"])
def test_varlen_packed_partial_query_forward_and_backward(
    window: int | None, backend: str, tiny_config: River1Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    if backend == "te":
        pytest.importorskip("transformer_engine.pytorch")
        monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
        monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
        monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    tiny_config.hidden_size = 512
    tiny_config.num_attention_heads = 4
    tiny_config.head_dim = tiny_config.global_mla_head_dim = 128
    tiny_config.local_kv_heads = tiny_config.global_mla_kv_heads = 2
    tiny_config.sliding_window = 2048
    # Final layer is global MLA, while the first is local GQA.
    layer = attention.River1Attention(tiny_config, int(window is None), BackendConfig(attn=backend)).cuda()
    assert layer.use_varlen and (layer.te_attention is not None) == (backend == "te")

    # The shard sees four queries at the end of A and two at the start of B.
    start, end_a, total = 2051, 2055, 2062
    local_a = end_a - start
    generator = torch.Generator(device="cuda").manual_seed(37)

    def random(shape):
        return torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)

    q = random((1, 6, 4, 128))
    k = random((1, total, 2, 128))
    v = random(k.shape)
    # For the first query, keys 3 and 4 straddle W=2048. Equal, high logits make their
    # inclusion directly observable even with BF16 rounding and over two thousand other keys.
    q[:, 0] = 0
    q[:, 0, :, 0] = 16
    k[:, 3:5, :, 0] = 8
    positions = torch.cat((torch.arange(end_a), torch.arange(total - end_a))).cuda()[None, :]
    docs = (torch.arange(total, device="cuda") >= end_a).long()[None, :]
    inputs = tuple(x.requires_grad_() for x in (q, k, v))
    refs = tuple(x.detach().float().requires_grad_() for x in inputs)

    # TE releases its saved backward metadata after each VJP. Exercise each
    # independent gradient on a new forward with the same inputs.
    def attend() -> torch.Tensor:
        return attention._varlen_attention(*inputs, positions, docs, start, window, layer.te_attention)

    actual = attend()
    expected, weights = _reference(*refs, positions, docs, start, window)
    torch.testing.assert_close(actual.float(), expected, rtol=0.015, atol=0.012)

    # B-only loss cannot reach A's keys or values. The first query's loss separately
    # distinguishes the local/global boundary and catches a top-left aligned causal mask.
    dk_b, dv_b = torch.autograd.grad(attend()[:, local_a:].float().sum(), (k, v))
    assert not dk_b[:, :end_a].count_nonzero() and not dv_b[:, :end_a].count_nonzero()
    (dv_first,) = torch.autograd.grad(attend()[:, 0].float().sum(), (v,))
    assert dv_first[:, 4].min() > 0.25
    if window is None:
        assert dv_first[:, 3].min() > 0.25
    else:
        assert dv_first[:, 3].count_nonzero() == 0
    assert dv_first[:, start + 1 :].count_nonzero() == 0

    direction = random(actual.shape)
    grads = torch.autograd.grad(actual, inputs, direction)
    expected_grads = torch.autograd.grad(expected, refs, direction.float())
    rounded_grads = _saved_output_vjp(*refs, expected, weights, direction)
    for grad, ref, rounded in zip(grads, expected_grads, rounded_grads, strict=True):
        torch.testing.assert_close(grad.float(), rounded, rtol=0.03, atol=0.02)
        assert torch.linalg.vector_norm(grad.float() - ref) < 0.025 * torch.linalg.vector_norm(ref)

    with torch.no_grad():
        changed_v = v.clone()
        changed_v[:, :end_a] += 2
        changed = attention._varlen_attention(q, k, changed_v, positions, docs, start, window, layer.te_attention)
        assert (changed[:, :local_a] - actual[:, :local_a]).abs().max() > 1
        torch.testing.assert_close(changed[:, local_a:], actual[:, local_a:], atol=0, rtol=0)
        for q_slice, kv_slice, doc_start in [
            (slice(0, local_a), slice(0, end_a), start),
            (slice(local_a, 6), slice(end_a, total), 0),
        ]:
            solo = attention._varlen_attention(
                q[:, q_slice],
                k[:, kv_slice],
                v[:, kv_slice],
                positions[:, kv_slice],
                docs[:, kv_slice],
                doc_start,
                window,
                layer.te_attention,
            )
            torch.testing.assert_close(solo, actual[:, q_slice], atol=0.01, rtol=0.01)


@pytest.mark.parametrize("backend", ["torch", "te"])
def test_cp_preserves_document_relative_key_blocks(
    backend: str, tiny_config: River1Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cropped CP shard must retain the document's softmax reduction boundaries."""
    if backend == "te":
        pytest.importorskip("transformer_engine.pytorch")
        monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
        monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
        monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    tiny_config.num_attention_heads = 4
    tiny_config.head_dim = 128
    tiny_config.local_kv_heads = 2
    tiny_config.sliding_window = 2048
    te = attention.River1Attention(tiny_config, 0, BackendConfig(attn=backend)).cuda().te_attention
    # The first CP16 shard after the window is full starts at 2176 in a 4352-token
    # document. A 17-token prefix distinguishes document alignment from pack alignment.
    prefix, start, length = 17, 2176, 272
    end = start + length
    generator = torch.Generator(device="cuda").manual_seed(1027)

    def draw(heads: int) -> torch.Tensor:
        return torch.randn(1, prefix + end, heads, 128, device="cuda", dtype=torch.bfloat16, generator=generator)

    q, k, v = draw(4), draw(2), draw(2)
    positions = torch.cat((torch.arange(prefix), torch.arange(end))).cuda()[None, :]
    docs = torch.arange(prefix + end, device="cuda").ge(prefix).long()[None, :]
    full = attention._varlen_attention(q, k, v, positions, docs, 0, 2048, te)
    local = attention._varlen_attention(q[:, -length:], k, v, positions, docs, prefix + start, 2048, te)
    torch.testing.assert_close(local, full[:, -length:], rtol=0, atol=0)
