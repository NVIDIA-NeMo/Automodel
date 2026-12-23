# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Independent numerical and document-boundary checks for GLM-5.4 recurrent MLA."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.glm_loop import layers as glm_loop_layers
from nemo_automodel.components.models.glm_loop.config import GlmLoopTextConfig
from nemo_automodel.components.models.glm_loop.layers import GlmLoopMLA
from nemo_automodel.components.models.glm_moe_dsa.cp import gather_order, layout_indices_for_rank


def _make_attention() -> GlmLoopMLA:
    torch.manual_seed(32)
    config = GlmLoopTextConfig(
        vocab_size=32,
        hidden_size=24,
        num_hidden_layers=1,
        loop_prelude_layers=0,
        loop_layers=1,
        loop_coda_layers=0,
        loop_swa_window=2,
        q_lora_rank=12,
        kv_lora_rank=6,
        qk_nope_head_dim=4,
        qk_rope_head_dim=8,
        qk_head_dim=12,
        v_head_dim=7,
        num_attention_heads=2,
        num_key_value_heads=2,
        index_n_heads=16,
        index_head_dim=16,
        index_topk=3,
        dtype="float32",
        pad_token_id=0,
        rope_parameters={"mrope_section": [1, 1, 2]},
    )
    backend = BackendConfig(attn="sdpa", rms_norm="torch_fp32", experts="torch", dispatcher="torch", linear="torch")
    return GlmLoopMLA(config, backend)


@pytest.fixture
def attention() -> GlmLoopMLA:
    return _make_attention()


def _freqs(length: int) -> torch.Tensor:
    angles = torch.arange(length)[:, None] * torch.tensor([1.0, 0.07, 0.019, 0.002])[None, :]
    return torch.polar(torch.ones_like(angles), angles)


def _oracle_rope(x: torch.Tensor, freq: torch.Tensor) -> torch.Tensor:
    """Evaluate the rotation by complex multiplication.

    Args:
        x: Tensor [length, heads, rope_dim] of adjacent channel pairs.
        freq: Complex rotations [length, rope_dim / 2].

    Returns:
        Tensor [length, heads, rope_dim] in real-then-imaginary order.
    """
    pairs = torch.view_as_complex(x.double().reshape(*x.shape[:-1], -1, 2).contiguous())
    rotated = pairs * freq[:, None].to(torch.complex128)
    return torch.cat((rotated.real, rotated.imag), dim=-1).to(x.dtype)


def test_indexer_rotation_and_per_query_selection(attention: GlmLoopMLA) -> None:
    length = 19
    h = torch.randn(length, 24)
    freq = _freqs(length)
    _, topk, _ = attention(h, freq)
    idx = attention.indexer
    projected = idx.wq_b(attention.q_a_layernorm(attention.q_a_proj(h))).view(length, idx.num_heads, -1)
    keys = idx.k_norm(idx.wk(h)).unsqueeze(1)
    hadamard = torch.ones(1, 1)
    for _ in range(4):
        hadamard = torch.kron(hadamard, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    hadamard /= 4
    rotated = []
    for projection in (projected, keys):
        rope, plain = projection.split([8, 8], dim=-1)
        want = torch.cat((_oracle_rope(rope, freq), plain), -1) @ hadamard
        torch.testing.assert_close(idx._rotate_projected(projection, freq, "thd"), want, rtol=1e-5, atol=1e-6)
        rotated.append(want)
    q, k = rotated
    weights = F.linear(h, idx.weights_proj.weight) / idx.num_heads**0.5
    scores = torch.einsum("qhd,kd->qhk", q, k.squeeze(1)).relu() / 4
    scores = torch.einsum("qhk,qh->qk", scores, weights)
    for i in range(length):
        expected = scores[i, : i + 1].topk(min(i + 1, 3)).indices.sort().values
        actual = topk[i, 0]
        torch.testing.assert_close(actual[actual >= 0].long().sort().values, expected)
    assert attention.q_a_layernorm.eps == attention.kv_a_layernorm.eps == 1e-5


def test_cpu_indexer_uses_fp32_butterflies_with_optional_cuda_extension(
    attention: GlmLoopMLA, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(glm_loop_layers, "hadamard_transform", pytest.fail)
    x = torch.randn(5, 2, 16).bfloat16()
    # At zero angle only the even/odd permutation precedes the Hadamard.
    freq = _freqs(1).expand(5, -1)
    projected = torch.cat((x[..., :8:2], x[..., 1:8:2], x[..., 8:]), dim=-1)
    signs = torch.tensor([[(-1) ** (i & j).bit_count() for j in range(16)] for i in range(16)])
    expected = (projected.double() @ signs.double() / 4).to(x.dtype)
    torch.testing.assert_close(attention.indexer._rotate_projected(x, freq, "thd"), expected, rtol=0, atol=0)


def test_both_banks_share_one_softmax_and_both_receive_gradients(attention: GlmLoopMLA) -> None:
    length = 11
    freq = _freqs(length)
    before, current = [torch.randn(length, 24, requires_grad=True) for _ in range(2)]
    _, indices, first_kv = attention(before, freq, save_kv=True)
    out, carry, _ = attention(current, freq, prev_topk_indices=indices, loop_prefix_kv=first_kv)
    assert carry is indices
    # Independently expand the MLA projections and use one ordinary softmax per query.
    q0, qr = (
        attention.q_b_proj(attention.q_a_layernorm(attention.q_a_proj(current))).view(length, 2, 12).split((4, 8), -1)
    )
    q = torch.cat((q0, _oracle_rope(qr, freq)), -1)
    banks = []
    for x in (before, current):
        latent, rot = attention.kv_a_proj_with_mqa(x).split((6, 8), -1)
        parts = attention.kv_b_proj(attention.kv_a_layernorm(latent)).view(length, 2, 11)
        k0, v = parts.split((4, 7), -1)
        k = torch.cat((k0, _oracle_rope(rot[:, None], freq).expand(-1, 2, -1)), -1)
        banks.append((k, v))
    expected = []
    for i in range(length):
        selected = indices[i, 0]
        selected = selected[selected >= 0].long()
        local = torch.arange(max(0, i - 1), i + 1)
        k = torch.cat((banks[0][0][selected], banks[1][0][local]))
        v = torch.cat((banks[0][1][selected], banks[1][1][local]))
        probs = ((q[i] * k).sum(-1) / 12**0.5).softmax(0)
        expected.append((probs[..., None] * v).sum(0))
    expected = attention.o_proj(torch.stack(expected).flatten(-2))
    torch.testing.assert_close(out, expected, atol=2e-6, rtol=1e-5)
    dy = torch.randn_like(out)
    variables = (before, current, attention.kv_b_proj.weight)
    actual_grad = torch.autograd.grad(out, variables, dy)
    expected_grad = torch.autograd.grad(expected, variables, dy)
    for actual, want in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(actual, want, atol=3e-6, rtol=2e-5)
        assert actual.norm() > 0


def test_packed_selection_precedes_topk_and_matches_separate_documents(attention: GlmLoopMLA) -> None:
    lengths = (11, 8)
    boundaries = torch.tensor([0, 11, 19], dtype=torch.int32)
    padded = torch.tensor([0, 13, 23], dtype=torch.int32)
    padding = torch.tensor([False] * 11 + [True] * 2 + [False] * 8 + [True] * 2)
    x0, x1 = [torch.randn(23, 24) for _ in range(2)]
    x0[padding] *= 100
    x1[padding] *= 100
    freq = torch.cat((_freqs(13), _freqs(10)))
    meta = dict(cu_seqlens=boundaries, cu_seqlens_padded=padded, padding_mask=padding)
    y0, indices, kv = attention(x0, freq, save_kv=True, **meta)
    y1, _, _ = attention(x1, freq, prev_topk_indices=indices, loop_prefix_kv=kv, **meta)
    for i, n in enumerate(lengths):
        start = int(padded[i])
        sl = slice(start, start + n)
        z0, picked, latent = attention(x0[sl], _freqs(n), save_kv=True)
        z1, _, _ = attention(x1[sl], _freqs(n), prev_topk_indices=picked, loop_prefix_kv=latent)
        torch.testing.assert_close(y0[sl], z0)
        torch.testing.assert_close(y1[sl], z1)
        local = indices[sl]
        local = torch.where(local >= 0, local - start, -1)
        torch.testing.assert_close(local.sort(-1).values, picked.sort(-1).values)
    assert (indices[padding] == -1).all() and (y1[padding] == 0).all()


def test_batch_sparse_selections_are_per_example(attention: GlmLoopMLA) -> None:
    x, y = torch.randn(2, 13, 24), torch.randn(2, 13, 24)
    freq = _freqs(13).expand(2, -1, -1)
    _, idx, kv = attention(x, freq, save_kv=True)
    out, _, _ = attention(y, freq, prev_topk_indices=idx, loop_prefix_kv=kv)
    for i in range(2):
        _, own, bank = attention(x[i], freq[i], save_kv=True)
        expected, _, _ = attention(y[i], freq[i], prev_topk_indices=own, loop_prefix_kv=bank)
        torch.testing.assert_close(out[i], expected, atol=2e-6, rtol=1e-5)


def _cp_worker(rank: int, init_file: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    try:
        attn = _make_attention()
        hidden0, hidden1 = [torch.randn(24, 24, requires_grad=True) for _ in range(2)]
        freq = torch.cat((_freqs(16), _freqs(8)))
        dy = torch.randn_like(hidden0)
        meta = dict(cu_seqlens=torch.tensor([0, 13, 20]), cu_seqlens_padded=torch.tensor([0, 16, 24]))
        _, full_topk, prefix = attn(hidden0, freq, save_kv=True, **meta)
        expected, _, _ = attn(hidden1, freq, prev_topk_indices=full_topk, loop_prefix_kv=prefix, **meta)
        grad_ref = torch.autograd.grad(expected, (hidden0, hidden1), dy)
        for layout in ("contiguous", "head_tail"):
            rows = layout_indices_for_rank(layout, rank, 2, 24, hidden0.device)
            sharded = dict(
                **meta,
                _glm_dsa_cp_group=dist.group.WORLD,
                glm_dsa_cp_query_indices=rows,
                _glm_dsa_cp_gather_order=gather_order(layout, 2, 24, hidden0.device),
            )
            local0, local1 = [h.detach().index_select(0, rows).requires_grad_() for h in (hidden0, hidden1)]
            _, topk, kv = attn(local0, freq[rows], save_kv=True, **sharded)
            actual, _, _ = attn(local1, freq[rows], prev_topk_indices=topk, loop_prefix_kv=kv, **sharded)
            torch.testing.assert_close(topk.sort(-1).values, full_topk[rows].sort(-1).values)
            torch.testing.assert_close(actual, expected[rows], atol=2e-6, rtol=1e-5)
            grads = torch.autograd.grad(actual, (local0, local1), dy[rows])
            for got, ref in zip(grads, grad_ref, strict=True):
                torch.testing.assert_close(got, ref[rows], atol=3e-6, rtol=2e-5)
    finally:
        dist.destroy_process_group()


def test_cp_dual_bank_outputs_and_gradients_match_cp1(tmp_path: Path) -> None:
    mp.spawn(_cp_worker, (str(tmp_path / "cp_group"),), nprocs=2)


def test_padding_keys_do_not_consume_sparse_slots(attention: GlmLoopMLA) -> None:
    first, second = torch.randn(2, 13, 24), torch.randn(2, 13, 24)
    padding = torch.zeros(2, 13, dtype=torch.bool)
    padding[0, :4] = True
    padding[1, -3:] = True
    freqs = _freqs(13).expand(2, -1, -1)
    _, picked, kv = attention(first, freqs, padding_mask=padding, save_kv=True)
    actual, _, _ = attention(second, freqs, loop_prefix_kv=kv, prev_topk_indices=picked, padding_mask=padding)
    for b in range(2):
        keep = ~padding[b]
        _, ref_ids, ref_kv = attention(first[b, keep], freqs[b, keep], save_kv=True)
        want, _, _ = attention(second[b, keep], freqs[b, keep], loop_prefix_kv=ref_kv, prev_topk_indices=ref_ids)
        torch.testing.assert_close(actual[b, keep], want, atol=2e-6, rtol=1e-5)
    assert bool((actual[padding] == 0).all())
