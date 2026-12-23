# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

"""Unit tests for the standalone helpers in
``nemo_automodel.components.models.deepseek_v4.layers``.

Pieces here are easy to construct in isolation (grouped output projection,
the Hyper-Connections weight builder, and the partial-RoPE helper).
Full-model behaviour is covered by ``test_dsv4_model_smoke.py``.
"""

from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

from nemo_automodel.components.models.deepseek_v4 import layers as dsv4_layers
from nemo_automodel.components.models.deepseek_v4 import optimized_kernels as dsv4_optimized_kernels
from nemo_automodel.components.models.deepseek_v4.config import DeepseekV4Config
from nemo_automodel.components.models.deepseek_v4.cp import build_dsv4_cp_causal_padding_mask
from nemo_automodel.components.models.deepseek_v4.kernels._tilelang import HAS_TILELANG
from nemo_automodel.components.models.deepseek_v4.layers import (
    DeepseekV4Attention,
    DeepseekV4GroupedLinear,
    DeepseekV4HyperConnection,
    DeepseekV4RotaryEmbedding,
    _apply_partial_rope_interleaved,
    _build_indexer_topk_compressed_mask,
    _rms_norm_last_dim,
    _yarn_correction_dim,
    _yarn_correction_range,
    _yarn_linear_ramp,
    build_causal_padding_mask,
    build_packed_causal_padding_mask,
    eager_attention_with_sink,
)
from nemo_automodel.components.models.deepseek_v4.optimized_kernels import (
    build_dsv4_sparse_topk_indices,
    dense_attention_topk_torch,
    dsv4_indexer_scores,
    dsv4_indexer_topk_scores,
    dsv4_sinkhorn_normalize,
    dsv4_sparse_attention,
    extract_indexer_topk_scores_torch,
    indexer_scores_torch,
    is_dsv4_kernel_available,
    sinkhorn_normalize_torch,
)

_MILES_INDEXER_REQUIRED_DYNAMIC_SMEM_BYTES = 229376


def _cuda_device_capability() -> tuple[int, int]:
    if not torch.cuda.is_available():
        return (0, 0)
    return torch.cuda.get_device_capability()


def _cuda_device_optin_shared_memory() -> int:
    if not torch.cuda.is_available():
        return 0
    return getattr(torch.cuda.get_device_properties(0), "shared_memory_per_block_optin", 0)


def _can_run_tilelang_sparse_attn() -> bool:
    return (
        HAS_TILELANG
        and is_dsv4_kernel_available("sparse_attn")
        and torch.cuda.is_available()
        and _cuda_device_capability() >= (8, 9)
    )


def _can_run_tilelang_indexer() -> bool:
    return (
        HAS_TILELANG
        and is_dsv4_kernel_available("indexer")
        and torch.cuda.is_available()
        and _cuda_device_optin_shared_memory() >= _MILES_INDEXER_REQUIRED_DYNAMIC_SMEM_BYTES
    )


def _miles_q_positions(seqlen_local: int, cp_rank: int, device: torch.device) -> torch.Tensor:
    start = cp_rank * seqlen_local
    return torch.arange(start, start + seqlen_local, device=device)


def _miles_window_topk_idxs(
    q_positions: torch.Tensor,
    *,
    window_size: int,
    cp_size: int,
    batch_size: int,
) -> torch.Tensor:
    seqlen_local = q_positions.shape[0]
    seqlen_global = seqlen_local * cp_size
    base = q_positions.unsqueeze(1)
    offsets = torch.arange(min(seqlen_global, window_size), device=q_positions.device)
    k_pos = (base - window_size + 1).clamp(0) + offsets
    topk = torch.where(k_pos > base, torch.full_like(k_pos, -1), k_pos)
    return topk.unsqueeze(0).expand(batch_size, -1, -1)


def _miles_compress_topk_idxs(
    q_positions: torch.Tensor,
    *,
    ratio: int,
    cp_size: int,
    batch_size: int,
) -> torch.Tensor:
    seqlen_local = q_positions.shape[0]
    seqlen_global = seqlen_local * cp_size
    offset = seqlen_global
    group_idx = torch.arange(seqlen_global // ratio, device=q_positions.device).repeat(seqlen_local, 1)
    first_invalid = (q_positions + 1).unsqueeze(1) // ratio
    compressed = torch.where(group_idx >= first_invalid, torch.full_like(group_idx, -1), group_idx + offset)
    return compressed.unsqueeze(0).expand(batch_size, -1, -1)


def _run_forward_backward(fn, inputs, grad_output):
    leaves = [input_.detach().clone().requires_grad_(True) for input_ in inputs]
    output = fn(*leaves)
    torch.autograd.backward(output, grad_output.to(dtype=output.dtype, device=output.device))
    return output.detach(), [leaf.grad.detach() for leaf in leaves]


class TestDeepseekV4AttentionMask:
    def test_indexer_topk_mask_preserves_pool_zero_with_clamped_invalid_entries(self):
        """A valid pool index 0 must survive duplicate writes from clamped ``-1`` slots."""
        attention_mask = torch.zeros(1, 1, 1, 1)
        indexer_topk = torch.tensor([[[2, 0, -1, -1]]])

        min_val = torch.finfo(attention_mask.dtype).min
        expected_compressed_mask = torch.tensor([[[[0.0, min_val, 0.0, min_val, min_val]]]])
        compressed_mask = _build_indexer_topk_compressed_mask(attention_mask, indexer_topk, n_pooled=5).unsqueeze(1)
        torch.testing.assert_close(compressed_mask, expected_compressed_mask)

    def test_indexer_topk_mask_drops_high_invalid_entries(self):
        """Positive out-of-range pool IDs must not become scatter/gather indices."""
        attention_mask = torch.zeros(1, 1, 1, 1)
        indexer_topk = torch.tensor([[[2, 99, 0, -1]]])

        min_val = torch.finfo(attention_mask.dtype).min
        expected_compressed_mask = torch.tensor([[[[0.0, min_val, 0.0, min_val, min_val]]]])
        compressed_mask = _build_indexer_topk_compressed_mask(attention_mask, indexer_topk, n_pooled=5).unsqueeze(1)
        torch.testing.assert_close(compressed_mask, expected_compressed_mask)

    def test_sparse_topk_builder_drops_high_invalid_entries(self):
        compressed_topk = torch.tensor([[[0, 99], [1, -1], [99, 0], [-1, -1]]])
        topk = build_dsv4_sparse_topk_indices(
            batch_size=1,
            seq_len=4,
            key_len=6,
            window_size=2,
            device=torch.device("cpu"),
            compress_ratio=4,
            compressed_topk=compressed_topk,
            n_pooled=2,
        )

        assert (topk >= 6).sum().item() == 0
        assert topk[0, 0, -2].item() == 4
        assert topk[0, 0, -1].item() == -1

    def test_sparse_topk_builder_uses_global_query_positions_for_cp(self):
        topk = build_dsv4_sparse_topk_indices(
            batch_size=1,
            seq_len=2,
            key_len=10,
            vanilla_key_len=8,
            window_size=4,
            device=torch.device("cpu"),
            compress_ratio=4,
            n_pooled=2,
            q_positions=torch.tensor([[4, 5]]),
        )

        torch.testing.assert_close(topk[0, 0], torch.tensor([1, 2, 3, 4, 8, -1]))
        torch.testing.assert_close(topk[0, 1], torch.tensor([2, 3, 4, 5, 8, -1]))

    def test_cp_causal_mask_uses_local_queries_and_global_keys(self):
        mask = build_dsv4_cp_causal_padding_mask(
            position_ids=torch.tensor([[4, 5]]),
            key_len=8,
            dtype=torch.float32,
            device=torch.device("cpu"),
            cp_group=None,
            sliding_window=3,
        )

        min_val = torch.finfo(torch.float32).min
        expected = torch.full((1, 1, 2, 8), min_val)
        expected[0, 0, 0, 2:5] = 0
        expected[0, 0, 1, 3:6] = 0
        torch.testing.assert_close(mask, expected)

    def test_query_positions_match_miles_contiguous_cp(self, monkeypatch):
        cp_group = object()
        monkeypatch.setattr(dsv4_layers, "dsv4_cp_enabled", lambda group: group is cp_group)
        monkeypatch.setattr(dsv4_layers, "dsv4_cp_rank", lambda group: 2)

        actual = dsv4_layers._query_positions(
            None,
            batch=3,
            seq_len=5,
            device=torch.device("cpu"),
            cp_group=cp_group,
        )
        expected = _miles_q_positions(5, cp_rank=2, device=torch.device("cpu")).unsqueeze(0).expand(3, -1)

        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("cp_size", [1, 2, 4])
    @pytest.mark.parametrize("cp_rank", [0, 1])
    def test_sparse_topk_window_matches_miles_cp_formula(self, cp_size, cp_rank):
        if cp_rank >= cp_size:
            pytest.skip("rank does not exist for this cp_size")
        batch_size, seqlen_local, window_size = 2, 6, 5
        q_positions = _miles_q_positions(seqlen_local, cp_rank=cp_rank, device=torch.device("cpu"))
        expected = _miles_window_topk_idxs(
            q_positions,
            window_size=window_size,
            cp_size=cp_size,
            batch_size=batch_size,
        )

        actual = build_dsv4_sparse_topk_indices(
            batch_size=batch_size,
            seq_len=seqlen_local,
            key_len=seqlen_local * cp_size,
            vanilla_key_len=seqlen_local * cp_size,
            window_size=window_size,
            device=torch.device("cpu"),
            q_positions=q_positions,
        )

        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("cp_size", [1, 2, 4])
    @pytest.mark.parametrize("cp_rank", [0, 1])
    def test_sparse_topk_compressed_tail_matches_miles_cp_formula(self, cp_size, cp_rank):
        if cp_rank >= cp_size:
            pytest.skip("rank does not exist for this cp_size")
        batch_size, seqlen_local, ratio, window_size = 2, 8, 4, 3
        seqlen_global = seqlen_local * cp_size
        n_pooled = seqlen_global // ratio
        q_positions = _miles_q_positions(seqlen_local, cp_rank=cp_rank, device=torch.device("cpu"))
        expected_compressed = _miles_compress_topk_idxs(
            q_positions,
            ratio=ratio,
            cp_size=cp_size,
            batch_size=batch_size,
        )

        actual = build_dsv4_sparse_topk_indices(
            batch_size=batch_size,
            seq_len=seqlen_local,
            key_len=seqlen_global + n_pooled,
            vanilla_key_len=seqlen_global,
            window_size=window_size,
            device=torch.device("cpu"),
            compress_ratio=ratio,
            n_pooled=n_pooled,
            q_positions=q_positions,
        )

        torch.testing.assert_close(actual[..., window_size:], expected_compressed)

    def test_overlap_transform_with_cp_matches_miles_global_boundary(self, monkeypatch):
        cp_group = object()
        batch, local_windows, ratio, head_dim = 1, 2, 4, 3
        rank0 = torch.arange(batch * local_windows * ratio * 2 * head_dim, dtype=torch.float32).view(
            batch, local_windows, ratio, 2 * head_dim
        )
        rank1 = rank0 + 1000
        full = torch.cat([rank0, rank1], dim=1)
        expected = dsv4_layers._overlap_transform(full, head_dim=head_dim, fill_value=-99.0)[:, local_windows:]

        monkeypatch.setattr(dsv4_layers, "dsv4_cp_enabled", lambda group: group is cp_group)
        monkeypatch.setattr(dsv4_layers, "dsv4_cp_rank", lambda group: 1)
        monkeypatch.setattr(
            dsv4_layers,
            "dsv4_cp_all_gather",
            lambda tensor, *, dim, cp_group: full,
        )

        actual = dsv4_layers._overlap_transform_with_cp(
            rank1,
            head_dim=head_dim,
            fill_value=-99.0,
            cp_group=cp_group,
        )

        torch.testing.assert_close(actual, expected)

    def test_compressed_window_metadata_handles_1d_mixed_and_short_windows(self):
        seq_ids, positions = dsv4_layers._compressed_window_metadata(
            seq_ids=torch.tensor([1, 1, 1, 1, 2, 2, 0, 0]),
            position_ids=torch.tensor([0, 1, 2, 3, 0, 1, 0, 1]),
            ready_len=8,
            ratio=2,
        )

        torch.testing.assert_close(seq_ids, torch.tensor([[1, 1, 2, 0]]))
        torch.testing.assert_close(positions, torch.tensor([[0, 1, 0, 0]]))

        empty_seq_ids, empty_positions = dsv4_layers._compressed_window_metadata(
            seq_ids=torch.tensor([1]),
            position_ids=torch.tensor([0]),
            ready_len=1,
            ratio=2,
        )
        assert empty_seq_ids.shape == (1, 0)
        assert empty_positions.shape == (1, 0)

    def test_overlap_pool_all_masked_padding_window_is_finite_zero(self):
        torch.manual_seed(1234)
        batch, n_windows, ratio, head_dim = 1, 2, 4, 3
        feat = 2 * head_dim
        kv = torch.randn(batch, n_windows * ratio, feat)
        gate = torch.randn(batch, n_windows * ratio, feat)
        ape = torch.zeros(ratio, feat)
        window_seq_ids = torch.tensor([[1, 0]])

        pooled = dsv4_layers._pool_windows(
            kv,
            gate,
            ape,
            ratio=ratio,
            head_dim=head_dim,
            overlap=True,
            window_seq_ids=window_seq_ids,
        )

        assert torch.isfinite(pooled).all()
        torch.testing.assert_close(pooled[:, 1], torch.zeros(batch, head_dim))

    def test_packed_topk_uses_padded_lengths_for_tail_padding(self):
        seq_len = 8
        real_seq_lens = torch.tensor([[3, 2]], dtype=torch.long)
        padded_seq_lens = torch.tensor([[3, 5]], dtype=torch.long)

        real_mask = build_packed_causal_padding_mask(
            real_seq_lens,
            seq_len=seq_len,
            dtype=torch.float32,
            device=torch.device("cpu"),
            sliding_window=4,
        )
        real_topk = build_dsv4_sparse_topk_indices(
            batch_size=1,
            seq_len=seq_len,
            key_len=seq_len,
            window_size=4,
            device=torch.device("cpu"),
            attention_mask=real_mask,
        )

        padded_mask = build_packed_causal_padding_mask(
            padded_seq_lens,
            seq_len=seq_len,
            dtype=torch.float32,
            device=torch.device("cpu"),
            sliding_window=4,
        )
        padded_topk = build_dsv4_sparse_topk_indices(
            batch_size=1,
            seq_len=seq_len,
            key_len=seq_len,
            window_size=4,
            device=torch.device("cpu"),
            attention_mask=padded_mask,
        )

        assert (real_topk[0, 5:] >= 0).sum(dim=-1).eq(0).all()
        assert (padded_topk[0, 5:] >= 0).sum(dim=-1).gt(0).all()

    def test_packed_hca_uses_document_metadata_for_compressed_mask(self):
        torch.manual_seed(1234)
        cfg = self._tiny_hca_config()
        seq_len = cfg.compress_ratios[0]
        hidden_states, position_embeddings, position_embeddings_compress, rotary_compress, attention_mask = (
            self._hca_inputs(cfg, seq_len)
        )
        attention = DeepseekV4Attention(cfg, layer_idx=0)
        attention.init_weights(torch.device("cpu"))
        attention.eval()

        with torch.no_grad():
            _, attention_weights = attention(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_embeddings_compress=position_embeddings_compress,
                rotary_compress=rotary_compress,
                position_ids=torch.arange(seq_len),
                packed_seq_ids=torch.ones(seq_len, dtype=torch.long),
            )

        assert attention_weights.shape[-1] == seq_len + 1
        torch.testing.assert_close(
            attention_weights[..., :-1, -1],
            torch.zeros_like(attention_weights[..., :-1, -1]),
            atol=0.0,
            rtol=0.0,
        )
        assert (attention_weights[..., -1, -1] > 0).all()

    def test_packed_csa_indexer_filters_compressed_keys_by_document(self):
        torch.manual_seed(1234)
        cfg = self._tiny_hca_config()
        cfg.compress_ratios = [4]
        cfg.sliding_window = 8
        seq_len = 8
        hidden_states = torch.randn(1, seq_len, cfg.hidden_size)
        position_ids = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
        packed_seq_ids = torch.tensor([1, 1, 1, 1, 2, 2, 2, 2])
        partial_rotary_factor = float(cfg.qk_rope_head_dim) / float(cfg.head_dim)
        rotary = DeepseekV4RotaryEmbedding(
            rope_theta=float(cfg.rope_theta),
            head_dim=int(cfg.head_dim),
            partial_rotary_factor=partial_rotary_factor,
        )
        rotary_compress = DeepseekV4RotaryEmbedding(
            rope_theta=float(cfg.compress_rope_theta),
            head_dim=int(cfg.head_dim),
            partial_rotary_factor=partial_rotary_factor,
        )
        position_embeddings = rotary(hidden_states, position_ids.unsqueeze(0))
        position_embeddings_compress = rotary_compress(hidden_states, position_ids.unsqueeze(0))
        attention_mask = build_packed_causal_padding_mask(
            torch.tensor([[4, 4]]),
            seq_len=seq_len,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
            sliding_window=cfg.sliding_window,
        )
        attention = DeepseekV4Attention(cfg, layer_idx=0)
        attention.init_weights(torch.device("cpu"))
        attention.eval()

        with torch.no_grad():
            _, attention_weights = attention(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_embeddings_compress=position_embeddings_compress,
                rotary_compress=rotary_compress,
                position_ids=position_ids,
                packed_seq_ids=packed_seq_ids,
            )

        compressed_weights = attention_weights[..., -2:]
        torch.testing.assert_close(
            compressed_weights[..., [0, 1, 2, 4, 5, 6], :],
            torch.zeros_like(compressed_weights[..., [0, 1, 2, 4, 5, 6], :]),
            atol=0.0,
            rtol=0.0,
        )
        assert (compressed_weights[..., 3, 0] > 0).all()
        torch.testing.assert_close(
            compressed_weights[..., 3, 1],
            torch.zeros_like(compressed_weights[..., 3, 1]),
            atol=0.0,
            rtol=0.0,
        )
        torch.testing.assert_close(
            compressed_weights[..., 7, 0],
            torch.zeros_like(compressed_weights[..., 7, 0]),
            atol=0.0,
            rtol=0.0,
        )
        assert (compressed_weights[..., 7, 1] > 0).all()

    def test_short_hca_training_window_stays_disabled_without_group_hca(self):
        """All-short groups should keep the original no-HCA path and grad=None semantics."""
        torch.manual_seed(1234)
        cfg = self._tiny_hca_config()
        seq_len = 7
        hidden_states, position_embeddings, position_embeddings_compress, rotary_compress, attention_mask = (
            self._hca_inputs(cfg, seq_len)
        )

        attention = DeepseekV4Attention(cfg, layer_idx=0)
        attention.init_weights(torch.device("cpu"))
        attention_ref = DeepseekV4Attention(cfg, layer_idx=0)
        attention_ref.load_state_dict(attention.state_dict())

        attention_ref.eval()
        with torch.no_grad():
            expected, expected_weights = attention_ref(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_embeddings_compress=position_embeddings_compress,
                rotary_compress=rotary_compress,
            )

        attention.train()
        actual, actual_weights = attention(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_embeddings_compress=position_embeddings_compress,
            rotary_compress=rotary_compress,
        )

        assert expected_weights.shape[-1] == seq_len
        assert actual_weights.shape[-1] == seq_len
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        actual.square().sum().backward()

        compressor = attention.compressor
        assert compressor is not None
        params = list(compressor.named_parameters())
        before = {name: param.detach().clone() for name, param in params}
        for name, param in params:
            assert param.grad is None, name

        optimizer = torch.optim.AdamW([param for _, param in params], lr=1e-3, weight_decay=0.1)
        optimizer.step()
        for name, param in params:
            torch.testing.assert_close(param, before[name], atol=0.0, rtol=0.0)

    def test_short_hca_training_window_is_fully_masked_when_group_has_hca(self, monkeypatch):
        """Mixed short/long groups should mask the synthetic HCA position completely."""
        torch.manual_seed(1234)
        cfg = self._tiny_hca_config()
        seq_len = 7
        hidden_states, position_embeddings, position_embeddings_compress, rotary_compress, attention_mask = (
            self._hca_inputs(cfg, seq_len)
        )

        attention = DeepseekV4Attention(cfg, layer_idx=0)
        attention.init_weights(torch.device("cpu"))
        attention_ref = DeepseekV4Attention(cfg, layer_idx=0)
        attention_ref.load_state_dict(attention.state_dict())

        attention_ref.eval()
        with torch.no_grad():
            expected, expected_weights = attention_ref(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_embeddings_compress=position_embeddings_compress,
                rotary_compress=rotary_compress,
            )

        attention.train()
        compressor = attention.compressor
        assert compressor is not None
        monkeypatch.setattr(
            compressor,
            "_compute_fsdp_group_has_complete_hca_window",
            lambda local_has_complete_hca_window, device: True,
        )
        actual, actual_weights = attention(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_embeddings_compress=position_embeddings_compress,
            rotary_compress=rotary_compress,
        )

        assert expected_weights.shape[-1] == seq_len
        assert actual_weights.shape[-1] == seq_len + 1
        torch.testing.assert_close(
            actual_weights[..., -1], torch.zeros_like(actual_weights[..., -1]), atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)

    def test_short_hca_training_window_keeps_compressor_in_backward(self, monkeypatch):
        """Mixed-group short HCA ranks should produce zero-valued compressor gradients."""
        torch.manual_seed(1234)
        cfg = self._tiny_hca_config()
        seq_len = 7
        hidden_states, position_embeddings, position_embeddings_compress, rotary_compress, attention_mask = (
            self._hca_inputs(cfg, seq_len)
        )
        attention = DeepseekV4Attention(cfg, layer_idx=0)
        attention.init_weights(torch.device("cpu"))
        attention.train()
        compressor = attention.compressor
        assert compressor is not None
        monkeypatch.setattr(
            compressor,
            "_compute_fsdp_group_has_complete_hca_window",
            lambda local_has_complete_hca_window, device: True,
        )

        output, _ = attention(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_embeddings_compress=position_embeddings_compress,
            rotary_compress=rotary_compress,
        )
        output.square().sum().backward()

        for name, param in compressor.named_parameters():
            assert param.grad is not None, name
            assert torch.isfinite(param.grad).all(), name
            torch.testing.assert_close(param.grad, torch.zeros_like(param.grad), atol=0.0, rtol=0.0)

    def test_short_hca_training_window_stays_disabled_without_attention_mask(self, monkeypatch):
        """Synthetic HCA alignment requires a mask so the extra position can be hidden."""
        torch.manual_seed(1234)
        cfg = self._tiny_hca_config()
        seq_len = 7
        hidden_states, position_embeddings, position_embeddings_compress, rotary_compress, _ = self._hca_inputs(
            cfg, seq_len
        )
        attention = DeepseekV4Attention(cfg, layer_idx=0)
        attention.init_weights(torch.device("cpu"))
        attention.train()
        compressor = attention.compressor
        assert compressor is not None
        monkeypatch.setattr(
            compressor,
            "_compute_fsdp_group_has_complete_hca_window",
            lambda local_has_complete_hca_window, device: True,
        )

        _, actual_weights = attention(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=None,
            position_embeddings_compress=position_embeddings_compress,
            rotary_compress=rotary_compress,
        )

        assert actual_weights.shape[-1] == seq_len

    @pytest.mark.parametrize(
        ("seq_len", "group_has_hca", "expected_attention_width"),
        (
            (127, False, 127),
            (127, True, 128),
            (128, False, 129),
            (129, False, 130),
        ),
    )
    def test_hca_window_boundary_paths(self, monkeypatch, seq_len, group_has_hca, expected_attention_width):
        torch.manual_seed(1234)
        cfg = self._tiny_hca_config()
        hidden_states, position_embeddings, position_embeddings_compress, rotary_compress, attention_mask = (
            self._hca_inputs(cfg, seq_len)
        )
        attention = DeepseekV4Attention(cfg, layer_idx=0)
        attention.init_weights(torch.device("cpu"))
        attention.train()
        if group_has_hca:
            compressor = attention.compressor
            assert compressor is not None
            monkeypatch.setattr(
                compressor,
                "_compute_fsdp_group_has_complete_hca_window",
                lambda local_has_complete_hca_window, device: True,
            )

        _, actual_weights = attention(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_embeddings_compress=position_embeddings_compress,
            rotary_compress=rotary_compress,
        )

        assert actual_weights.shape[-1] == expected_attention_width

    def test_validated_complete_hca_windows_avoid_collective_and_preserve_gradients(self, monkeypatch):
        """The model's all-rank complete-window contract removes only a redundant decision."""
        from unittest.mock import Mock

        torch.manual_seed(1234)
        cfg = self._tiny_hca_config()
        hidden, rotary, rotary_compress_values, rotary_compress, mask = self._hca_inputs(cfg, 129)
        attention = DeepseekV4Attention(cfg, layer_idx=0)
        attention.init_weights(torch.device("cpu"))
        attention.train()
        decision = Mock(return_value=True)
        monkeypatch.setattr(attention.compressor, "_compute_fsdp_group_has_complete_hca_window", decision)
        upstream = torch.randn_like(hidden)
        records = []
        for complete in (False, True):
            attention.zero_grad(set_to_none=True)
            x = hidden.detach().clone().requires_grad_()
            output, _ = attention(
                x,
                position_embeddings=rotary,
                attention_mask=mask,
                position_embeddings_compress=rotary_compress_values,
                rotary_compress=rotary_compress,
                _dsv4_complete_compressor_windows=complete,
            )
            output.backward(upstream)
            records.append((output.detach(), x.grad.clone(), [p.grad.clone() for p in attention.parameters()]))
            assert decision.call_count == 1
        for actual, expected in zip(records[1][:2], records[0][:2], strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for actual, expected in zip(records[1][2], records[0][2], strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @pytest.mark.parametrize(
        ("ratio", "segments", "expected"),
        [
            # Segment: (document id or 0 for padding, length, first position or None for a constant
            # position 0). Expected: (document, window, first source row) of every pooled window.
            (128, [(1, 128, 0), (2, 128, 0)], [(1, 0, 0), (2, 0, 128)]),
            (128, [(1, 256, 0), (2, 384, 0)], [(1, 0, 0), (1, 1, 128), (2, 0, 256), (2, 1, 384), (2, 2, 512)]),
            # Document 2 starts at row 100: its windows are rows 100..227 and 228..355.
            (128, [(1, 100, 0), (2, 300, 0)], [(2, 0, 100), (2, 1, 228)]),
            (128, [(1, 100, 0), (0, 28, 0), (2, 300, 0), (0, 84, 0)], [(2, 0, 128), (2, 1, 256)]),
            (128, [(1, 127, 0), (2, 127, 0)], []),
            # Positions that run over the row keep the row-aligned windows that lie inside one document.
            (128, [(1, 100, 0), (2, 300, 100)], [(2, 1, 128), (2, 2, 256)]),
            # Padding that is its own document with one repeated position never forms a window.
            (128, [(1, 100, 0), (2, 28, None), (3, 300, 0), (4, 128, None)], [(3, 0, 128), (3, 1, 256)]),
            # Ratio 4: document 1 keeps window 0; document 2 starts at row 6 and has three windows.
            (4, [(1, 6, 0), (2, 14, 0)], [(1, 0, 0), (2, 0, 6), (2, 1, 10), (2, 2, 14)]),
            # Positions 1..10: only window 1 (positions 4..7, rows 3..6) is complete.
            (4, [(1, 10, 1)], [(1, 1, 3)]),
        ],
    )
    def test_align_packed_compressor_windows_selects_complete_document_windows(
        self, ratio: int, segments: list[tuple[int, int, int | None]], expected: list[tuple[int, int, int]]
    ):
        seq_ids = torch.cat([torch.full((length,), doc) for doc, length, _ in segments]).unsqueeze(0)
        position_ids = torch.cat(
            [
                torch.zeros(length, dtype=torch.long) if first is None else torch.arange(first, first + length)
                for _, length, first in segments
            ]
        ).unsqueeze(0)
        # Feature 0 of token ``row`` is ``row``, so a window's source rows can be read back.
        kv = torch.arange(seq_ids.shape[1], dtype=torch.float32).view(1, -1, 1).repeat(1, 1, 2)

        aligned_kv, aligned_gate, aligned_seq_ids, aligned_positions = dsv4_layers._align_packed_compressor_windows(
            kv, -kv, seq_ids, position_ids, ratio
        )
        window_seq_ids, window_positions = dsv4_layers._compressed_window_metadata(
            seq_ids=aligned_seq_ids, position_ids=aligned_positions, ready_len=aligned_kv.shape[1], ratio=ratio
        )

        usable = (seq_ids.shape[1] // ratio) * ratio
        assert aligned_kv.shape[1] == usable
        torch.testing.assert_close(aligned_gate, -aligned_kv)
        if [row for _, _, row in expected] == list(range(0, usable, ratio)):
            # Every row chunk already is a complete window: nothing moves.
            assert torch.equal(aligned_kv, kv[:, :usable])
        windows = []
        for slot in range(0 if window_seq_ids is None else window_seq_ids.shape[1]):
            if window_seq_ids[0, slot] > 0:
                rows = aligned_kv[0, slot * ratio : (slot + 1) * ratio, 0].long()
                torch.testing.assert_close(rows, torch.arange(int(rows[0]), int(rows[0]) + ratio))
                # A window never moves behind the row chunk that holds its last token, so kernels that
                # bound compressed keys by the query's row offset still reach it.
                assert slot <= int(rows[-1]) // ratio
                windows.append((int(window_seq_ids[0, slot]), int(window_positions[0, slot]), int(rows[0])))
        assert windows == expected
        # Slots without a window are padding: they must not keep a document id.
        assert not aligned_seq_ids[0, len(expected) * ratio :].any()

    def test_align_packed_compressor_windows_handles_each_batch_row_on_its_own(self):
        ratio = 4
        layouts = ([6, 14], [9, 11])
        seq_ids = torch.stack(
            [torch.cat([torch.full((n,), i + 1) for i, n in enumerate(lengths)]) for lengths in layouts]
        )
        position_ids = torch.stack([torch.cat([torch.arange(n) for n in lengths]) for lengths in layouts])
        kv = torch.randn(2, 20, 3)
        gate = torch.randn(2, 20, 3)

        batched = dsv4_layers._align_packed_compressor_windows(kv, gate, seq_ids, position_ids, ratio)

        for row in range(2):
            single = dsv4_layers._align_packed_compressor_windows(
                kv[row : row + 1], gate[row : row + 1], seq_ids[row], position_ids[row], ratio
            )
            for batched_tensor, single_tensor in zip(batched, single, strict=True):
                assert torch.equal(batched_tensor[row : row + 1], single_tensor)
        # Row 0 pools windows of rows 0..3, 6..9, 10..13, 14..17; row 1 pools 0..3, 4..7, 9..12, 13..16.
        assert batched[2][:, ::ratio].tolist() == [[1, 2, 2, 2, 0], [1, 1, 2, 2, 0]]

    def test_packed_hca_pools_each_document_from_its_own_start(self):
        """A packed document that starts off a 128-token boundary pools the same keys as when it runs alone."""
        torch.manual_seed(1234)
        cfg = self._tiny_hca_config()
        lengths = [100, 300]
        attention = DeepseekV4Attention(cfg, layer_idx=0)
        attention.init_weights(torch.device("cpu"))
        attention.eval()
        hidden_states = torch.randn(1, sum(lengths), cfg.hidden_size)
        position_ids, packed_seq_ids, position_embeddings_compress, rotary_compress, _ = self._packed_inputs(
            cfg, hidden_states, lengths
        )
        second = hidden_states[:, lengths[0] :]
        _, single_embeddings_compress, single_rotary_compress, _ = self._hca_inputs(cfg, lengths[1])[1:]

        with torch.no_grad():
            packed_pool, _, pooled_seq_ids, pooled_positions = attention.compressor(
                hidden_states,
                q_residual=None,
                rotary=rotary_compress,
                position_embeddings=position_embeddings_compress,
                cache=dsv4_layers.DeepseekV4TrainCache(),
                layer_idx=0,
                start_pos=0,
                position_ids=position_ids,
                packed_seq_ids=packed_seq_ids,
            )
            single_pool, _, _, _ = attention.compressor(
                second,
                q_residual=None,
                rotary=single_rotary_compress,
                position_embeddings=single_embeddings_compress,
                cache=dsv4_layers.DeepseekV4TrainCache(),
                layer_idx=0,
                start_pos=0,
            )

        # Document 1 has no complete window; document 2 has windows 0 and 1.
        valid = pooled_seq_ids[0] > 0
        assert pooled_seq_ids[0, valid].tolist() == [2, 2]
        assert pooled_positions[0, valid].tolist() == [0, 1]
        torch.testing.assert_close(packed_pool[0, 0, valid], single_pool[0, 0], rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize(
        ("compress_ratio", "sliding_window", "lengths", "causal_positions", "reach_position", "reach_tokens", "index"),
        [
            # HCA: compressed window 0 of document 2 becomes visible at its position 127. Position 200
            # reaches tokens 0..72 of the document only through that window.
            (128, 128, [100, 300], (126, 127, 130, 149, 200, 298), 200, 73, {}),
            # CSA with the indexer selecting every key: position 20 of document 2 reaches its tokens
            # 0..11 only through compressed keys.
            (4, 8, [6, 26], tuple(range(25)), 20, 12, {}),
            # CSA with the indexer choosing two keys per query, so its scores decide the result: they
            # must come from the same per-document windows as the compressor pool they index.
            (4, 8, [6, 26], tuple(range(25)), None, 0, {"index_topk": 2, "index_n_heads": 16}),
        ],
    )
    def test_packed_unaligned_document_stays_causal_and_matches_separate_run(
        self,
        compress_ratio: int,
        sliding_window: int,
        lengths: list[int],
        causal_positions: tuple[int, ...],
        reach_position: int | None,
        reach_tokens: int,
        index: dict[str, int],
    ):
        """Document 2 starts off a compressor-window boundary; it must behave as when it runs alone."""
        torch.manual_seed(1234)
        cfg = self._tiny_hca_config(compress_ratio=compress_ratio, sliding_window=sliding_window, **index)
        attention = DeepseekV4Attention(cfg, layer_idx=0)
        attention.init_weights(torch.device("cpu"))
        attention.eval()
        hidden_states = torch.randn(1, sum(lengths), cfg.hidden_size, requires_grad=True)
        position_ids, packed_seq_ids, position_embeddings_compress, rotary_compress, attention_mask = (
            self._packed_inputs(cfg, hidden_states, lengths)
        )
        compressor_parameters = [attention.compressor.wkv.weight, attention.compressor.wgate.weight]
        # A fixed random upstream gradient, so the parameter gradients below are not a plain count.
        upstream = torch.randn(1, sum(lengths), cfg.hidden_size)

        packed_output, _ = attention(
            hidden_states,
            position_embeddings=position_embeddings_compress,
            attention_mask=attention_mask,
            position_embeddings_compress=position_embeddings_compress,
            rotary_compress=rotary_compress,
            position_ids=position_ids,
            packed_seq_ids=packed_seq_ids,
        )

        # No position of document 2 may depend on a later token of the row.
        start = lengths[0]
        for position in causal_positions:
            row = start + position
            (dependence,) = torch.autograd.grad(packed_output[0, row].sum(), hidden_states, retain_graph=True)
            assert dependence[0, row + 1 :].abs().max().item() == 0.0, f"position {position} depends on a later token"
        if reach_position is not None:
            # Tokens outside the sliding window are reached through compressed keys, so those are in use.
            (dependence,) = torch.autograd.grad(
                packed_output[0, start + reach_position].sum(), hidden_states, retain_graph=True
            )
            assert (dependence[0, start : start + reach_tokens].abs().amax(dim=-1) > 0).all()
        packed_gradients = torch.autograd.grad((packed_output * upstream).sum(), compressor_parameters)

        separate_outputs = []
        separate_gradients = [torch.zeros_like(parameter) for parameter in compressor_parameters]
        offset = 0
        for length in lengths:
            document = hidden_states[:, offset : offset + length].detach()
            _, _, single_embeddings_compress, single_rotary_compress, single_mask = self._hca_inputs(cfg, length)
            output, _ = attention(
                document,
                position_embeddings=single_embeddings_compress,
                attention_mask=single_mask,
                position_embeddings_compress=single_embeddings_compress,
                rotary_compress=single_rotary_compress,
            )
            separate_outputs.append(output.detach())
            gradients = torch.autograd.grad(
                (output * upstream[:, offset : offset + length]).sum(), compressor_parameters, allow_unused=True
            )
            for total, gradient in zip(separate_gradients, gradients, strict=True):
                if gradient is not None:  # a document shorter than one window does not use the compressor
                    total += gradient
            offset += length
        # Packed and separate runs do the same arithmetic on differently shaped tensors, so they agree
        # to float32 rounding; the misplaced windows this guards against change outputs by 1e-2 or more.
        torch.testing.assert_close(packed_output.detach(), torch.cat(separate_outputs, dim=1), rtol=1e-5, atol=1e-6)
        for packed_gradient, separate_gradient in zip(packed_gradients, separate_gradients, strict=True):
            torch.testing.assert_close(packed_gradient, separate_gradient, rtol=1e-4, atol=1e-6)

    @staticmethod
    def _packed_inputs(
        cfg: DeepseekV4Config,
        hidden_states: torch.Tensor,
        lengths: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor], nn.Module, torch.Tensor]:
        """Build the attention inputs of one packed row whose documents are directly concatenated.

        Args:
            cfg: Model config; supplies the rotary settings and the sliding window.
            hidden_states: Tensor of shape [1, sequence, hidden] with sequence equal to ``sum(lengths)``.
            lengths: Document lengths in row order.

        Returns:
            Positions of shape [1, sequence] that restart at zero for each document, document ids of shape
            [1, sequence] starting at one, the compress-rope cosine and sine of shape
            [1, sequence, rotary_channels], the compress-rope module, and the additive block-causal
            sliding-window mask of shape [1, 1, sequence, sequence].
        """
        position_ids = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
        packed_seq_ids = torch.cat(
            [torch.full((length,), index + 1) for index, length in enumerate(lengths)]
        ).unsqueeze(0)
        rotary_compress = DeepseekV4RotaryEmbedding(
            rope_theta=float(cfg.compress_rope_theta),
            head_dim=int(cfg.head_dim),
            partial_rotary_factor=float(cfg.qk_rope_head_dim) / float(cfg.head_dim),
        )
        position_embeddings_compress = rotary_compress(hidden_states, position_ids)
        attention_mask = build_packed_causal_padding_mask(
            torch.tensor([lengths]),
            seq_len=sum(lengths),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
            sliding_window=cfg.sliding_window,
        )
        return position_ids, packed_seq_ids, position_embeddings_compress, rotary_compress, attention_mask

    @staticmethod
    def _tiny_hca_config(
        compress_ratio: int = 128, sliding_window: int = 128, index_topk: int = 512, index_n_heads: int = 64
    ) -> DeepseekV4Config:
        return DeepseekV4Config(
            vocab_size=32,
            hidden_size=16,
            moe_intermediate_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            qk_rope_head_dim=4,
            q_lora_rank=8,
            o_lora_rank=8,
            o_groups=1,
            n_routed_experts=2,
            n_shared_experts=0,
            num_experts_per_tok=1,
            max_position_embeddings=256,
            compress_ratios=[compress_ratio],
            sliding_window=sliding_window,
            index_topk=index_topk,
            index_n_heads=index_n_heads,
            attention_dropout=0.0,
            num_hash_layers=0,
            hc_mult=1,
            num_nextn_predict_layers=0,
            rms_norm_eps=1e-6,
            torch_dtype="float32",
        )

    @staticmethod
    def _hca_inputs(
        cfg: DeepseekV4Config,
        seq_len: int,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
        nn.Module,
        torch.Tensor,
    ]:
        hidden_states = torch.randn(1, seq_len, cfg.hidden_size)
        position_ids = torch.arange(seq_len).unsqueeze(0)
        partial_rotary_factor = float(cfg.qk_rope_head_dim) / float(cfg.head_dim)
        rotary = DeepseekV4RotaryEmbedding(
            rope_theta=float(cfg.rope_theta),
            head_dim=int(cfg.head_dim),
            partial_rotary_factor=partial_rotary_factor,
        )
        rotary_compress = DeepseekV4RotaryEmbedding(
            rope_theta=float(cfg.compress_rope_theta),
            head_dim=int(cfg.head_dim),
            partial_rotary_factor=partial_rotary_factor,
        )
        position_embeddings = rotary(hidden_states, position_ids)
        position_embeddings_compress = rotary_compress(hidden_states, position_ids)
        attention_mask = build_causal_padding_mask(
            None,
            seq_len=seq_len,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
            batch_size=hidden_states.shape[0],
            sliding_window=cfg.sliding_window,
        )
        return hidden_states, position_embeddings, position_embeddings_compress, rotary_compress, attention_mask


class TestRMSNormLastDim:
    def _reference(self, x, eps):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)

    def test_matches_reference_forward_backward(self):
        eps = 1e-6
        x = torch.randn(2, 3, 5, 7)
        grad = torch.randn_like(x)
        expected, (expected_grad,) = _run_forward_backward(lambda x_: self._reference(x_, eps), (x,), grad)
        actual, (actual_grad,) = _run_forward_backward(lambda x_: _rms_norm_last_dim(x_, eps), (x,), grad)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_grad, expected_grad)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for bf16 RMSNorm parity")
    def test_cuda_bfloat16_matches_reference_forward_backward(self):
        eps = 1e-6
        x = torch.randn(2, 4, 16, 64, device="cuda", dtype=torch.bfloat16)
        grad = torch.randn_like(x)
        expected, (expected_grad,) = _run_forward_backward(lambda x_: self._reference(x_, eps), (x,), grad)
        actual, (actual_grad,) = _run_forward_backward(lambda x_: _rms_norm_last_dim(x_, eps), (x,), grad)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-2, atol=2e-2)

    def test_bias_free_linear_matches_post_scale_forward_backward(self):
        eps = 1e-6
        x = torch.randn(2, 5, 7)
        weight = torch.randn(3, 7)
        grad = torch.randn(2, 5, 3)

        def reference(x_, weight_):
            scale = torch.rsqrt(x_.square().mean(-1, keepdim=True) + eps)
            return torch.nn.functional.linear(x_, weight_) * scale

        expected, expected_grads = _run_forward_backward(reference, (x, weight), grad)
        actual, actual_grads = _run_forward_backward(
            lambda x_, weight_: torch.nn.functional.linear(_rms_norm_last_dim(x_, eps), weight_),
            (x, weight),
            grad,
        )
        torch.testing.assert_close(actual, expected)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
            torch.testing.assert_close(actual_grad, expected_grad)


class TestDeepseekV4GroupedLinear:
    """Block-diagonal grouped linear backing the V4 attention output
    projection ``wo_a`` (n_groups=8 in DSV4-Flash).
    """

    def test_weight_shape(self):
        # n_heads=64, head_dim=512, n_groups=8 -> in_per_group=4096, out_total=8192
        proj = DeepseekV4GroupedLinear(in_features_per_group=4096, out_features=8192, n_groups=8)
        assert proj.weight.shape == (8192, 4096)
        assert proj.bias is None  # bias=False default

    def test_n_groups_attribute(self):
        proj = DeepseekV4GroupedLinear(64, 256, n_groups=4)
        assert proj.n_groups == 4

    def test_forward_shape(self):
        bsz, seq, n_groups, in_per = 2, 4, 8, 64
        out_total = 256
        proj = DeepseekV4GroupedLinear(in_per, out_total, n_groups=n_groups)
        x = torch.randn(bsz, seq, n_groups, in_per)
        out = proj(x)
        assert out.shape == (bsz, seq, n_groups, out_total // n_groups)

    def test_forward_matches_per_group_matmul(self):
        """Output should equal a per-group matmul: y[g] = x[g] @ W[g].T."""
        n_groups, in_per = 4, 8
        out_total = 16
        proj = DeepseekV4GroupedLinear(in_per, out_total, n_groups=n_groups)
        with torch.no_grad():
            proj.weight.normal_()
        x = torch.randn(3, n_groups, in_per)
        out = proj(x)
        w_ref = proj.weight.view(n_groups, out_total // n_groups, in_per)
        out_ref = torch.stack([x[:, g, :] @ w_ref[g].t() for g in range(n_groups)], dim=1)
        torch.testing.assert_close(out, out_ref)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_token_major_output_and_gradients_match_the_per_group_reference(self, dtype: torch.dtype):
        """The out= path returns a contiguous token-major output (the caller's flatten is a view) and the
        same input / weight gradients as the per-group matmul."""
        torch.manual_seed(0)
        n_groups, in_per, out_total = 4, 6, 20
        proj = DeepseekV4GroupedLinear(in_per, out_total, n_groups=n_groups).to(dtype)
        x = torch.randn(2, 3, n_groups, in_per, dtype=dtype, requires_grad=True)
        out = proj(x)
        assert out.shape == (2, 3, n_groups, out_total // n_groups) and out.is_contiguous()
        assert out.flatten(2).data_ptr() == out.data_ptr()
        gx, gw = torch.autograd.grad((out.float() ** 2).sum(), (x, proj.weight))
        x_ref = x.detach().clone().requires_grad_()
        w_ref = proj.weight.detach().clone().requires_grad_()
        w_groups = w_ref.view(n_groups, out_total // n_groups, in_per)
        ref = torch.stack([x_ref[..., g, :] @ w_groups[g].t() for g in range(n_groups)], dim=-2)
        ref_gx, ref_gw = torch.autograd.grad((ref.float() ** 2).sum(), (x_ref, w_ref))
        tol = {} if dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(out, ref, **tol)
        torch.testing.assert_close(gx, ref_gx, **tol)
        torch.testing.assert_close(gw, ref_gw, **tol)

    @pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
    def test_autocast_with_fp32_parameters_matches_the_plain_bmm_path(self, input_dtype: torch.dtype):
        """AMP training: FP32 parameters, BF16 (or FP32) activations under autocast. The out= path must behave like
        the autocast bmm it replaces — BF16 output, gradients in the dtype of the tensor they belong to."""
        torch.manual_seed(0)
        n_groups, in_per, out_total = 4, 6, 20
        proj = DeepseekV4GroupedLinear(in_per, out_total, n_groups=n_groups)  # FP32 weight
        x = torch.randn(2, 3, n_groups, in_per, dtype=input_dtype, requires_grad=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = proj(x)
        assert out.dtype == torch.bfloat16 and out.is_contiguous()
        gx, gw = torch.autograd.grad(out.float().square().sum(), (x, proj.weight))
        assert gx.dtype == input_dtype and gw.dtype == torch.float32
        x_ref = x.detach().clone().requires_grad_()
        w_ref = proj.weight.detach().clone().requires_grad_()
        w_groups = w_ref.view(n_groups, out_total // n_groups, in_per)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            ref = torch.stack([x_ref[..., g, :] @ w_groups[g].t() for g in range(n_groups)], dim=-2)
        ref_gx, ref_gw = torch.autograd.grad(ref.float().square().sum(), (x_ref, w_ref))
        assert ref.dtype == torch.bfloat16
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(gx, ref_gx, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(gw, ref_gw, rtol=2e-2, atol=2e-2)

    def test_fp8_conversion_keeps_the_grouped_projection(self):
        """`fp8:` leaves wo_a grouped (same output and gradients) and converts the plain wo_b after it."""
        pytest.importorskip("torchao.float8", reason="torchao not available")
        from torchao.float8.float8_linear import Float8Linear

        from nemo_automodel.components.quantization.fp8 import FP8Config, apply_fp8_to_model

        torch.manual_seed(0)
        n_groups, in_per, out_total = 2, 64, 128
        model = nn.ModuleDict(
            {
                "wo_a": DeepseekV4GroupedLinear(in_per, out_total, n_groups=n_groups),
                "wo_b": nn.Linear(out_total, 64, bias=False),
            }
        )
        x = torch.randn(3, n_groups, in_per)
        ref = model["wo_a"](x)
        (ref_gw,) = torch.autograd.grad(ref.square().sum(), (model["wo_a"].weight,))

        apply_fp8_to_model(model, config=FP8Config(enabled=True, recipe_name="tensorwise", emulate=True))

        assert type(model["wo_a"]) is DeepseekV4GroupedLinear
        assert isinstance(model["wo_b"], Float8Linear)
        out = model["wo_a"](x)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        (gw,) = torch.autograd.grad(out.square().sum(), (model["wo_a"].weight,))
        torch.testing.assert_close(gw, ref_gw, rtol=0, atol=0)
        assert model["wo_b"](out.flatten(1)).shape == (3, 64)

    @pytest.mark.runtime_budget(20, hard_timeout=90, reason="torch.compile tracing of the module")
    def test_compiled_forward_backward_matches_eager_without_graph_breaks(self):
        """Under the compiler the module traces the plain bmm (Dynamo cannot capture a strided out= buffer):
        fullgraph compiles, no graph breaks, same values and gradients as eager."""
        torch._dynamo.reset()
        torch.manual_seed(0)
        n_groups, in_per, out_total = 4, 6, 20
        proj = DeepseekV4GroupedLinear(in_per, out_total, n_groups=n_groups)
        x = torch.randn(2, 3, n_groups, in_per, requires_grad=True)
        explanation = torch._dynamo.explain(proj)(x)
        assert explanation.graph_break_count == 0 and explanation.graph_count == 1, explanation
        compiled = torch.compile(proj, backend="eager", fullgraph=True)
        out_c = compiled(x)
        gx_c, gw_c = torch.autograd.grad(out_c.square().sum(), (x, proj.weight))
        out_e = proj(x)
        gx_e, gw_e = torch.autograd.grad(out_e.square().sum(), (x, proj.weight))
        torch.testing.assert_close(out_c, out_e)
        torch.testing.assert_close(gx_c, gx_e)
        torch.testing.assert_close(gw_c, gw_e)


class TestDeepseekV4HyperConnection:
    """``compute_weights`` returns the (pre, post, comb) tensors used at
    each HC site.  Shapes are deterministic given ``hc_mult`` and
    ``hidden_size``; values change with the learned parameters.
    """

    @pytest.fixture
    def hc(self):
        # Use explicit zeros so formula-specific tests have a deterministic
        # starting point independent of the production random-init scheme.
        m = DeepseekV4HyperConnection(
            hc_mult=4,
            hidden_size=16,
            hc_sinkhorn_iters=4,
            hc_eps=1e-6,
            rms_norm_eps=1e-6,
        )
        with torch.no_grad():
            m.fn.zero_()
            m.base.zero_()
            m.scale.zero_()
        return m

    def test_init_weights_matches_reference_scheme(self, hc):
        with torch.no_grad():
            hc.fn.fill_(float("nan"))
            hc.base.fill_(float("nan"))
            hc.scale.fill_(float("nan"))

        hc.init_weights(0.02)

        assert torch.isfinite(hc.fn).all()
        assert torch.count_nonzero(hc.fn) > 0
        torch.testing.assert_close(hc.base, torch.zeros_like(hc.base))
        torch.testing.assert_close(hc.scale, torch.ones_like(hc.scale))

    def test_parameter_dtypes_are_fp32(self, hc):
        # HC params must stay fp32 even when the surrounding model is bf16.
        assert hc.fn.dtype == torch.float32
        assert hc.base.dtype == torch.float32
        assert hc.scale.dtype == torch.float32

    def test_compute_weights_output_shapes(self, hc):
        bsz, seq, hc_mult, hidden = 2, 5, 4, 16
        x = torch.randn(bsz, seq, hc_mult, hidden)
        pre, post, comb = hc.compute_weights(x)
        assert pre.shape == (bsz, seq, hc_mult)
        assert post.shape == (bsz, seq, hc_mult)
        assert comb.shape == (bsz, seq, hc_mult, hc_mult)

    def test_post_uses_2x_sigmoid(self, hc):
        """``post`` is ``2 * sigmoid(...)``, so it can exceed 1."""
        x = torch.randn(2, 3, 4, 16)
        with torch.no_grad():
            hc.scale.data[1].fill_(50.0)
            hc.base.data[hc.hc_mult : 2 * hc.hc_mult].fill_(50.0)
        _, post, _ = hc.compute_weights(x)
        assert post.max().item() > 1.5

    def test_comb_rows_sum_close_to_one(self, hc):
        """After softmax+sinkhorn, ``comb`` is doubly-(near-)stochastic."""
        x = torch.randn(1, 2, 4, 16)
        _, _, comb = hc.compute_weights(x)
        row_sums = comb.sum(dim=-1)
        col_sums = comb.sum(dim=-2)
        torch.testing.assert_close(row_sums, torch.ones_like(row_sums), rtol=0, atol=1e-2)
        torch.testing.assert_close(col_sums, torch.ones_like(col_sums), rtol=0, atol=1e-2)


class TestDeepseekV4OptimizedKernels:
    """Numerical equivalence tests for optional DSV4 kernel dispatch."""

    def test_full_tensor_if_dtensor_clones_gathered_value(self, monkeypatch):
        """Returned fp32 holder values must not alias storage FSDP may reshard."""
        full = torch.arange(4, dtype=torch.float32, requires_grad=True)

        class FakeDTensor:
            def full_tensor(self):
                return full

        monkeypatch.setattr(dsv4_layers, "DTensor", FakeDTensor)

        gathered = dsv4_layers._full_tensor_if_dtensor(FakeDTensor())

        assert torch.equal(gathered, full)
        assert gathered.data_ptr() != full.data_ptr()
        gathered.sum().backward()
        assert torch.equal(full.grad, torch.ones_like(full))

    def test_full_tensor_if_dtensor_clones_regular_tensor(self):
        """FSDP can reshard a regular-looking tensor returned from an fp32 holder."""
        tensor = torch.arange(4, dtype=torch.float32, requires_grad=True)

        gathered = dsv4_layers._full_tensor_if_dtensor(tensor)

        assert torch.equal(gathered, tensor)
        assert gathered.data_ptr() != tensor.data_ptr()
        gathered.sum().backward()
        assert torch.equal(tensor.grad, torch.ones_like(tensor))

    def test_eager_attention_with_sink_passes_reference_to_sinks_holder(self):
        """FSDP2-wrapped fp32 sink holders need a tensor input during recompute."""
        batch, heads, seq_len, dim = 1, 2, 3, 4
        q = torch.randn(batch, heads, seq_len, dim)
        kv = torch.randn(batch, 1, seq_len, dim)
        sinks = torch.randn(heads)

        class SinksParam:
            def __init__(self, value):
                self.value = value
                self.reference_shape = None

            def __call__(self, reference):
                self.reference_shape = reference.shape
                return self.value

        class DummyModule:
            num_key_value_groups = heads
            training = False

            def __init__(self, value):
                self.sinks_param = SinksParam(value)

        module = DummyModule(sinks)

        output, _ = eager_attention_with_sink(module, q, kv, kv, None, scaling=dim**-0.5)

        assert output.shape == (batch, seq_len, heads, dim)
        assert module.sinks_param.reference_shape == q.shape

    @pytest.mark.parametrize(
        "device",
        [
            "cpu",
            pytest.param(
                "cuda",
                marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available"),
            ),
        ],
    )
    def test_eager_attention_with_sink_matches_unpacked_packed_sequence(self, device):
        torch.manual_seed(123)
        batch, seq_len, heads, dim = 2, 6, 3, 8
        seq_lens = torch.tensor([[3, 2, 0], [1, 4, 0]], dtype=torch.long)
        sliding_window = 3
        q = torch.randn(batch, heads, seq_len, dim, device=device)
        kv = torch.randn(batch, 1, seq_len, dim, device=device)
        sinks = torch.randn(heads, device=device)
        grad = torch.randn(batch, seq_len, heads, dim, device=device)
        grad = torch.where(
            (
                torch.arange(seq_len, device=device).expand(batch, -1)
                < seq_lens.to(device=device).sum(dim=-1, keepdim=True)
            )
            .unsqueeze(-1)
            .unsqueeze(-1),
            grad,
            torch.zeros_like(grad),
        )

        class DummyModule:
            num_key_value_groups = heads
            training = False

            def __init__(self, sinks):
                self.sinks = sinks

        def packed_attention(q_, kv_, sinks_):
            attention_mask = build_packed_causal_padding_mask(
                seq_lens,
                seq_len=seq_len,
                dtype=q_.dtype,
                device=q_.device,
                sliding_window=sliding_window,
            )
            return eager_attention_with_sink(
                DummyModule(sinks_),
                q_,
                kv_,
                kv_,
                attention_mask,
                scaling=dim**-0.5,
            )[0]

        def unpacked_attention(q_, kv_, sinks_):
            outputs = []
            for batch_idx in range(batch):
                batch_outputs = []
                offset = 0
                for length in seq_lens[batch_idx].tolist():
                    if length == 0:
                        continue
                    attention_mask = build_causal_padding_mask(
                        attention_mask=None,
                        seq_len=length,
                        dtype=q_.dtype,
                        device=q_.device,
                        batch_size=1,
                        sliding_window=sliding_window,
                    )
                    doc_output = eager_attention_with_sink(
                        DummyModule(sinks_),
                        q_[batch_idx : batch_idx + 1, :, offset : offset + length],
                        kv_[batch_idx : batch_idx + 1, :, offset : offset + length],
                        kv_[batch_idx : batch_idx + 1, :, offset : offset + length],
                        attention_mask,
                        scaling=dim**-0.5,
                    )[0]
                    batch_outputs.append(doc_output)
                    offset += length
                padding = seq_len - offset
                if padding:
                    batch_outputs.append(q_.new_zeros(1, padding, heads, dim))
                outputs.append(torch.cat(batch_outputs, dim=1))
            return torch.cat(outputs, dim=0)

        previous_matmul_precision = torch.get_float32_matmul_precision()
        if device == "cuda":
            # Packed and unpacked inputs select different matmul kernels. Use IEEE
            # FP32 so this test measures attention equivalence rather than TF32
            # rounding differences between those kernels.
            torch.set_float32_matmul_precision("highest")
        try:
            expected, expected_grads = _run_forward_backward(unpacked_attention, (q, kv, sinks), grad)
            actual, actual_grads = _run_forward_backward(packed_attention, (q, kv, sinks), grad)

            rtol, atol = (1e-4, 1e-5) if device == "cuda" else (1e-5, 1e-6)
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
            for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
                torch.testing.assert_close(actual_grad, expected_grad, rtol=rtol, atol=atol)
        finally:
            torch.set_float32_matmul_precision(previous_matmul_precision)

    def test_sinkhorn_torch_backend_matches_reference(self):
        torch.manual_seed(123)
        x = torch.randn(2, 3, 4, 4)
        grad = torch.randn_like(x)
        expected, (expected_grad,) = _run_forward_backward(
            lambda x_: sinkhorn_normalize_torch(x_, repeat=5, eps=1e-6),
            (x,),
            grad,
        )
        actual, (actual_grad,) = _run_forward_backward(
            lambda x_: dsv4_sinkhorn_normalize(x_, backend="torch", repeat=5, eps=1e-6),
            (x,),
            grad,
        )
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_grad, expected_grad)

    def test_sinkhorn_auto_backend_falls_back_to_torch_when_tilekernels_missing(self, monkeypatch):
        monkeypatch.setattr(dsv4_optimized_kernels, "is_dsv4_kernel_available", lambda name: False)
        torch.manual_seed(123)
        x = torch.randn(2, 3, 4, 4)
        grad = torch.randn_like(x)

        expected, (expected_grad,) = _run_forward_backward(
            lambda x_: sinkhorn_normalize_torch(x_, repeat=5, eps=1e-6),
            (x,),
            grad,
        )
        actual, (actual_grad,) = _run_forward_backward(
            lambda x_: dsv4_sinkhorn_normalize(x_, backend="auto", repeat=5, eps=1e-6),
            (x,),
            grad,
        )

        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_grad, expected_grad)

    def test_tilelang_attention_keeps_sinkhorn_optional(self):
        backend = type("Backend", (), {"attn": "tilelang"})()

        assert dsv4_layers._dsv4_kernel_backend(backend) == "tilelang"
        assert dsv4_layers._dsv4_sinkhorn_backend(backend) == "auto"

    def test_vendored_tilelang_module_imports_with_phony_decorator(self, monkeypatch):
        import builtins
        import importlib
        import importlib.util
        import sys

        from nemo_automodel.shared.import_utils import UnavailableError

        helper_name = "nemo_automodel.components.models.deepseek_v4.kernels._tilelang"
        module_name = "nemo_automodel.components.models.deepseek_v4.kernels.tilelang_indexer_fwd"
        helper_path = dsv4_layers.__file__.rsplit("/", 1)[0] + "/kernels/_tilelang.py"
        original_import = builtins.__import__
        sys.modules.pop("tilelang", None)
        sys.modules.pop("tilelang.language", None)

        def block_tilelang(name, globals_=None, locals_=None, fromlist=(), level=0):
            if name == "tilelang" or name.startswith("tilelang."):
                raise ImportError("blocked tilelang")
            return original_import(name, globals_, locals_, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", block_tilelang)
        spec = importlib.util.spec_from_file_location(helper_name, helper_path)
        helper = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(helper)
        assert "tilelang" not in sys.modules

        monkeypatch.setitem(sys.modules, helper_name, helper)
        sys.modules.pop(module_name, None)
        try:
            module = importlib.import_module(module_name)
            with pytest.raises(UnavailableError):
                module.tl_indexer_fwd_impl(heads=1, index_dim=8)
        finally:
            sys.modules.pop(module_name, None)

    def test_sparse_attention_torch_matches_dense_topk_reference(self):
        torch.manual_seed(123)
        bsz, seq, heads, dim = 2, 7, 3, 8
        n_pooled = 3
        q = torch.randn(bsz, seq, heads, dim)
        kv = torch.randn(bsz, seq + n_pooled, dim)
        sinks = torch.randn(heads)
        grad = torch.randn_like(q)
        topk = build_dsv4_sparse_topk_indices(
            batch_size=bsz,
            seq_len=seq,
            key_len=seq + n_pooled,
            window_size=4,
            device=q.device,
            compress_ratio=4,
            n_pooled=n_pooled,
        )
        expected, expected_grads = _run_forward_backward(
            lambda q_, kv_, sinks_: dense_attention_topk_torch(q_, kv_, sinks_, topk, dim**-0.5),
            (q, kv, sinks),
            grad,
        )
        actual, actual_grads = _run_forward_backward(
            lambda q_, kv_, sinks_: dsv4_sparse_attention(
                q_,
                kv_,
                sinks_,
                topk,
                dim**-0.5,
                backend="sparse_torch",
            ),
            (q, kv, sinks),
            grad,
        )
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-6)

    def test_sparse_attention_torch_ignores_high_invalid_topk(self):
        torch.manual_seed(123)
        bsz, seq, heads, dim = 1, 3, 2, 8
        q = torch.randn(bsz, seq, heads, dim)
        kv = torch.randn(bsz, 4, dim)
        sinks = torch.randn(heads)
        grad = torch.randn_like(q)
        topk = torch.tensor([[[0, 99, -1], [1, 2, 99], [3, -1, 99]]])

        expected, expected_grads = _run_forward_backward(
            lambda q_, kv_, sinks_: dense_attention_topk_torch(q_, kv_, sinks_, topk, dim**-0.5),
            (q, kv, sinks),
            grad,
        )
        actual, actual_grads = _run_forward_backward(
            lambda q_, kv_, sinks_: dsv4_sparse_attention(
                q_,
                kv_,
                sinks_,
                topk,
                dim**-0.5,
                backend="sparse_torch",
            ),
            (q, kv, sinks),
            grad,
        )
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-6)

    def test_sparse_attention_matches_current_eager_mask_path(self):
        torch.manual_seed(123)
        bsz, seq, heads, dim = 2, 7, 3, 8
        n_pooled, ratio, window = 3, 4, 4
        q = torch.randn(bsz, seq, heads, dim)
        kv = torch.randn(bsz, seq + n_pooled, dim)
        sinks = torch.randn(heads)
        grad = torch.randn_like(q)

        base_mask = build_causal_padding_mask(
            attention_mask=None,
            seq_len=seq,
            dtype=q.dtype,
            device=q.device,
            batch_size=bsz,
            sliding_window=window,
        )
        min_val = torch.finfo(q.dtype).min
        q_pos = torch.arange(seq, device=q.device)
        p_pos = torch.arange(n_pooled, device=q.device)
        allowed = p_pos.unsqueeze(0) < ((q_pos + 1) // ratio).unsqueeze(1)
        compressed_mask = torch.where(
            allowed,
            torch.zeros((), dtype=q.dtype, device=q.device),
            torch.full((), min_val, dtype=q.dtype, device=q.device),
        )
        attention_mask = torch.cat([base_mask, compressed_mask.expand(bsz, seq, n_pooled).unsqueeze(1)], dim=-1)
        topk = build_dsv4_sparse_topk_indices(
            batch_size=bsz,
            seq_len=seq,
            key_len=seq + n_pooled,
            window_size=window,
            device=q.device,
            attention_mask=attention_mask,
            compress_ratio=ratio,
            n_pooled=n_pooled,
        )

        class DummyModule:
            num_key_value_groups = heads

            def __init__(self, sinks):
                self.sinks = sinks
                self.training = False

        expected, expected_grads = _run_forward_backward(
            lambda q_, kv_, sinks_: eager_attention_with_sink(
                DummyModule(sinks_),
                q_.transpose(1, 2),
                kv_.unsqueeze(1),
                kv_.unsqueeze(1),
                attention_mask,
                scaling=dim**-0.5,
            )[0],
            (q, kv, sinks),
            grad,
        )
        actual, actual_grads = _run_forward_backward(
            lambda q_, kv_, sinks_: dsv4_sparse_attention(
                q_,
                kv_,
                sinks_,
                topk,
                dim**-0.5,
                backend="sparse_torch",
            ),
            (q, kv, sinks),
            grad,
        )
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-6)

    def test_sparse_attention_backward_threads_follow_head_count(self):
        from nemo_automodel.components.models.deepseek_v4.kernels.tilelang_sparse_mla_bwd import _bwd_threads_for_heads

        assert [_bwd_threads_for_heads(h) for h in (8, 16, 32, 64, 128)] == [128, 128, 256, 512, 512]

    def test_sparse_attention_tilelang_runs_sixty_four_heads_in_one_backward_kernel(self, monkeypatch):
        """TP=1 V4 shapes (64 heads, head_dim 512) no longer split the backward into 16-head kernels."""
        import nemo_automodel.components.models.deepseek_v4.optimized_kernels as optimized_kernels

        whole = Mock(side_effect=lambda q, *args, **kwargs: q.clone())
        chunked = Mock(side_effect=lambda q, *args, **kwargs: q.clone())
        monkeypatch.setattr(optimized_kernels, "_HAS_MILES_SPARSE_ATTN", True)
        monkeypatch.setattr(optimized_kernels, "_HAS_MILES_SPARSE_ATTN_CHUNKED", True)
        monkeypatch.setattr(optimized_kernels, "_miles_sparse_attn_tilelang", whole)
        monkeypatch.setattr(optimized_kernels, "_miles_sparse_attn_tilelang_head_chunked", chunked)
        monkeypatch.setattr(optimized_kernels, "_should_use_tilelang", lambda *args, **kwargs: True)
        q = torch.randn(1, 4, 64, 512, dtype=torch.bfloat16)
        kv = torch.randn(1, 8, 512, dtype=torch.bfloat16)
        sinks = torch.randn(64)
        topk = torch.zeros(1, 4, 32, dtype=torch.int32)

        out = optimized_kernels.dsv4_sparse_attention(q, kv, sinks, topk, 512**-0.5, backend="tilelang")

        assert out.shape == q.shape
        whole.assert_called_once()
        chunked.assert_not_called()

    def test_indexer_scores_torch_backend_matches_reference(self):
        torch.manual_seed(123)
        bsz, seq, heads, dim, pooled = 2, 7, 3, 8, 5
        q = torch.randn(bsz, seq, heads, dim)
        pooled_kv = torch.randn(bsz, pooled, dim)
        weights = torch.randn(bsz, seq, heads)
        grad = torch.randn(bsz, seq, pooled)
        expected, expected_grads = _run_forward_backward(
            lambda q_, pooled_kv_, weights_: indexer_scores_torch(q_, pooled_kv_, weights_, dim**-0.5),
            (q, pooled_kv, weights),
            grad,
        )
        actual, actual_grads = _run_forward_backward(
            lambda q_, pooled_kv_, weights_: dsv4_indexer_scores(
                q_,
                pooled_kv_,
                weights_,
                compress_ratio=4,
                softmax_scale=dim**-0.5,
                backend="torch",
            ),
            (q, pooled_kv, weights),
            grad,
        )
        torch.testing.assert_close(actual, expected)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
            torch.testing.assert_close(actual_grad, expected_grad)

    def test_indexer_topk_scores_torch_backend_matches_reference(self):
        torch.manual_seed(123)
        bsz, seq, heads, dim, pooled, topk = 2, 7, 3, 8, 5, 4
        q = torch.randn(bsz, seq, heads, dim)
        pooled_kv = torch.randn(bsz, pooled, dim)
        weights = torch.randn(bsz, seq, heads)
        topk_indices = torch.randint(0, pooled, (bsz, seq, topk))
        topk_indices[:, :, -1] = -1
        grad = torch.randn(bsz, seq, topk)

        expected, expected_grads = _run_forward_backward(
            lambda q_, pooled_kv_, weights_: extract_indexer_topk_scores_torch(
                indexer_scores_torch(q_, pooled_kv_, weights_, dim**-0.5),
                topk_indices,
            ),
            (q, pooled_kv, weights),
            grad,
        )
        actual, actual_grads = _run_forward_backward(
            lambda q_, pooled_kv_, weights_: dsv4_indexer_topk_scores(
                q_,
                pooled_kv_,
                weights_,
                topk_indices,
                compress_ratio=4,
                softmax_scale=dim**-0.5,
                backend="torch",
            ),
            (q, pooled_kv, weights),
            grad,
        )
        torch.testing.assert_close(actual, expected)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
            torch.testing.assert_close(actual_grad, expected_grad)

    def test_indexer_topk_scores_torch_ignores_high_invalid_topk(self):
        torch.manual_seed(123)
        bsz, seq, heads, dim, pooled = 1, 3, 2, 8, 4
        q = torch.randn(bsz, seq, heads, dim)
        pooled_kv = torch.randn(bsz, pooled, dim)
        weights = torch.randn(bsz, seq, heads)
        topk_indices = torch.tensor([[[0, 99, -1], [1, 2, 99], [3, -1, 99]]])
        grad = torch.randn(bsz, seq, topk_indices.shape[-1])

        expected, expected_grads = _run_forward_backward(
            lambda q_, pooled_kv_, weights_: extract_indexer_topk_scores_torch(
                indexer_scores_torch(q_, pooled_kv_, weights_, dim**-0.5),
                topk_indices,
            ),
            (q, pooled_kv, weights),
            grad,
        )
        actual, actual_grads = _run_forward_backward(
            lambda q_, pooled_kv_, weights_: dsv4_indexer_topk_scores(
                q_,
                pooled_kv_,
                weights_,
                topk_indices,
                compress_ratio=4,
                softmax_scale=dim**-0.5,
                backend="torch",
            ),
            (q, pooled_kv, weights),
            grad,
        )
        torch.testing.assert_close(actual, expected)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
            torch.testing.assert_close(actual_grad, expected_grad)


class TestApplyPartialRopeInterleaved:
    """Released DSV4-Flash uses INTERLEAVED RoPE pairs ``(2k, 2k+1)``."""

    def _reference_apply(self, x, cos, sin, rd):
        half = rd // 2
        nope, rope = x[..., :-rd], x[..., -rd:]
        rope_pairs = rope.unflatten(-1, (-1, 2))
        a, b = rope_pairs[..., 0], rope_pairs[..., 1]
        c = cos[..., :half]
        s = sin[..., :half]
        while c.ndim < a.ndim:
            c = c.unsqueeze(1)
            s = s.unsqueeze(1)
        new_a = a * c - b * s
        new_b = a * s + b * c
        new_rope = torch.stack([new_a, new_b], dim=-1).flatten(-2)
        return torch.cat([nope, new_rope], dim=-1)

    def _make_cos_sin(self, batch, seq, rd):
        """Build the Llama-style ``cat([f, f], -1)`` cos/sin tensors that
        ``_apply_partial_rope_interleaved`` consumes (it uses only the
        first half).
        """
        half = rd // 2
        freqs = torch.arange(half, dtype=torch.float32) * 0.1
        pos = torch.arange(seq, dtype=torch.float32).unsqueeze(-1) * freqs
        cos_h = pos.cos()
        sin_h = pos.sin()
        cos = torch.cat([cos_h, cos_h], dim=-1).unsqueeze(0).expand(batch, -1, -1)
        sin = torch.cat([sin_h, sin_h], dim=-1).unsqueeze(0).expand(batch, -1, -1)
        return cos, sin

    def test_preserves_nope_prefix(self):
        bsz, heads, seq, rd, nope = 1, 2, 4, 8, 16
        x = torch.randn(bsz, heads, seq, nope + rd)
        cos, sin = self._make_cos_sin(bsz, seq, rd)
        y = _apply_partial_rope_interleaved(x, cos, sin, rope_head_dim=rd)
        torch.testing.assert_close(y[..., :nope], x[..., :nope])

    def test_inverse_with_negated_sin_round_trips(self):
        """Rotating with ``sin`` then ``-sin`` recovers the input."""
        bsz, heads, seq, rd = 2, 4, 3, 8
        x = torch.randn(bsz, heads, seq, rd + 4)
        cos, sin = self._make_cos_sin(bsz, seq, rd)
        rotated = _apply_partial_rope_interleaved(x, cos, sin, rope_head_dim=rd)
        unrotated = _apply_partial_rope_interleaved(rotated, cos, -sin, rope_head_dim=rd)
        torch.testing.assert_close(unrotated, x, rtol=1e-4, atol=1e-5)

    def test_zero_angles_is_identity(self):
        bsz, heads, seq, rd = 1, 1, 2, 4
        x = torch.randn(bsz, heads, seq, rd)
        cos = torch.ones(bsz, seq, rd)
        sin = torch.zeros(bsz, seq, rd)
        y = _apply_partial_rope_interleaved(x, cos, sin, rope_head_dim=rd)
        torch.testing.assert_close(y, x)

    def test_matches_reference_forward_backward(self):
        bsz, heads, seq, rd, nope = 2, 3, 4, 8, 5
        x = torch.randn(bsz, heads, seq, nope + rd, requires_grad=True)
        cos, sin = self._make_cos_sin(bsz, seq, rd)
        cos = cos.clone().requires_grad_()
        sin = sin.clone().requires_grad_()

        x_ref = x.detach().clone().requires_grad_()
        cos_ref = cos.detach().clone().requires_grad_()
        sin_ref = sin.detach().clone().requires_grad_()
        expected = self._reference_apply(x_ref, cos_ref, sin_ref, rd)
        actual = _apply_partial_rope_interleaved(x, cos, sin, rope_head_dim=rd)

        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad)
        torch.testing.assert_close(x.grad, x_ref.grad)
        torch.testing.assert_close(cos.grad, cos_ref.grad)
        torch.testing.assert_close(sin.grad, sin_ref.grad)


class TestYaRNHelpers:
    """Sanity checks on the three pure-math helpers that build the YaRN
    correction ramp.  Reference math: ``dsv4flash/inference/model.py:
    precompute_freqs_cis`` (the inner ``find_correction_dim`` /
    ``find_correction_range`` / ``linear_ramp_factor`` helpers).
    """

    def test_correction_dim_monotonic_in_rotations(self):
        """``find_correction_dim`` is monotonically *decreasing* in
        ``num_rotations`` (more rotations ⇒ lower dim index, since the
        higher-frequency dims rotate more often within a fixed window).
        """
        # DSV4-Flash compress-rope: dim=64, base=160000, max_seq_len=65536
        d_low = _yarn_correction_dim(num_rotations=1, dim=64, base=160000, max_seq_len=65536)
        d_high = _yarn_correction_dim(num_rotations=32, dim=64, base=160000, max_seq_len=65536)
        assert d_high < d_low

    def test_correction_range_clamped(self):
        """``find_correction_range`` clamps to ``[0, dim-1]``."""
        low, high = _yarn_correction_range(low_rot=32, high_rot=1, dim=64, base=160000, max_seq_len=65536)
        assert 0 <= low <= high <= 63

    def test_linear_ramp_endpoints_and_clamp(self):
        """Ramp is ``0`` below ``min_v``, ``1`` above ``max_v``, linear in
        between.  ``dim=32`` matches DSV4 inv_freq length.
        """
        ramp = _yarn_linear_ramp(min_v=15.0, max_v=25.0, dim=32)
        # Below min: 0
        assert torch.all(ramp[:16] == 0.0)
        # Above max: 1
        assert torch.all(ramp[26:] == 1.0)
        # In between: in [0, 1]
        assert torch.all((ramp >= 0.0) & (ramp <= 1.0))

    def test_linear_ramp_handles_min_eq_max(self):
        """When ``min == max`` the helper bumps ``max`` by 1e-3 to avoid
        division by zero; the ramp should still be a valid step function."""
        ramp = _yarn_linear_ramp(min_v=5.0, max_v=5.0, dim=10)
        assert torch.all((ramp >= 0.0) & (ramp <= 1.0))


class TestDeepseekV4RotaryEmbeddingYaRN:
    """``DeepseekV4RotaryEmbedding`` with and without ``rope_scaling``.

    DSV4-Flash uses YaRN on the compress-rope path only:
        rope_theta=160000, factor=16, original_max_position_embeddings=65536,
        beta_fast=32, beta_slow=1.
    """

    def _yarn_kwargs(self, **overrides):
        kwargs = dict(
            rope_theta=160000.0,
            head_dim=128,
            partial_rotary_factor=0.5,  # qk_rope_head_dim=64
            rope_scaling={
                "type": "yarn",
                "factor": 16,
                "original_max_position_embeddings": 65536,
                "beta_fast": 32,
                "beta_slow": 1,
            },
        )
        kwargs.update(overrides)
        return kwargs

    def test_no_rope_scaling_is_plain_rope(self):
        """``rope_scaling=None`` ⇒ plain ``1 / theta^(2i/d)`` inv_freq."""
        rope = DeepseekV4RotaryEmbedding(rope_theta=10000.0, head_dim=128, partial_rotary_factor=0.5, rope_scaling=None)
        dim = 64  # head_dim * partial_rotary_factor
        expected = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        torch.testing.assert_close(rope.inv_freq, expected)

    def test_yarn_attenuates_high_freq_dims_by_factor(self):
        """The highest-frequency dims (above the correction range) are
        divided by ``factor`` exactly; lowest-frequency dims (below the
        correction range) are unchanged.
        """
        plain = DeepseekV4RotaryEmbedding(
            rope_theta=160000.0, head_dim=128, partial_rotary_factor=0.5, rope_scaling=None
        )
        yarn = DeepseekV4RotaryEmbedding(**self._yarn_kwargs())

        ratio = yarn.inv_freq / plain.inv_freq

        # Low-frequency dims (small i, low rotation rate) are below the
        # correction-range floor — ramp=0, smooth=1, so inv_freq is unchanged.
        torch.testing.assert_close(ratio[:8], torch.ones(8), rtol=0, atol=1e-5)

        # High-frequency dims (large i, fast rotation) are above the ceiling —
        # ramp=1, smooth=0, so inv_freq /= factor (exactly 1/16).
        torch.testing.assert_close(ratio[-4:], torch.full((4,), 1.0 / 16.0), rtol=0, atol=1e-5)

        # Middle band is monotonically interpolating between 1.0 and 1/16.
        mid = ratio[8:-4]
        assert torch.all(mid <= ratio[7:-4][:-1] + 1e-6)
        assert torch.all(mid >= 1.0 / 16.0 - 1e-6)

    def test_yarn_factor_one_is_no_op(self):
        """``factor=1`` ⇒ ``inv_freq / 1 * (1-smooth) + inv_freq*smooth`` = ``inv_freq``."""
        plain = DeepseekV4RotaryEmbedding(
            rope_theta=160000.0, head_dim=128, partial_rotary_factor=0.5, rope_scaling=None
        )
        yarn = DeepseekV4RotaryEmbedding(
            **self._yarn_kwargs(
                rope_scaling={
                    "type": "yarn",
                    "factor": 1,
                    "original_max_position_embeddings": 65536,
                    "beta_fast": 32,
                    "beta_slow": 1,
                }
            )
        )
        torch.testing.assert_close(yarn.inv_freq, plain.inv_freq, rtol=0, atol=1e-7)

    def test_yarn_zero_original_max_pos_is_no_op(self):
        """``original_max_position_embeddings=0`` short-circuits YaRN
        (matches reference's ``if original_seq_len > 0`` gate)."""
        plain = DeepseekV4RotaryEmbedding(
            rope_theta=160000.0, head_dim=128, partial_rotary_factor=0.5, rope_scaling=None
        )
        yarn = DeepseekV4RotaryEmbedding(
            **self._yarn_kwargs(
                rope_scaling={
                    "type": "yarn",
                    "factor": 16,
                    "original_max_position_embeddings": 0,
                    "beta_fast": 32,
                    "beta_slow": 1,
                }
            )
        )
        torch.testing.assert_close(yarn.inv_freq, plain.inv_freq, rtol=0, atol=1e-7)

    def test_yarn_unrecognized_type_is_no_op(self):
        """A ``rope_scaling`` dict whose ``type`` is not ``"yarn"`` should
        be ignored (the gate is exact-string-match insensitive only to case).
        """
        plain = DeepseekV4RotaryEmbedding(
            rope_theta=160000.0, head_dim=128, partial_rotary_factor=0.5, rope_scaling=None
        )
        yarn = DeepseekV4RotaryEmbedding(
            rope_theta=160000.0,
            head_dim=128,
            partial_rotary_factor=0.5,
            rope_scaling={"type": "linear", "factor": 16},
        )
        torch.testing.assert_close(yarn.inv_freq, plain.inv_freq)

    def test_yarn_matches_reference_math_pointwise(self):
        """Recompute YaRN's ``inv_freq`` from the reference formula and
        check pointwise equality (catches any drift in the helper port).
        """
        rope_theta = 160000.0
        dim = 64
        factor = 16
        orig = 65536
        beta_fast = 32
        beta_slow = 1

        # Reference formula from dsv4flash/inference/model.py:
        #   freqs = 1.0 / (base ** (arange(0, dim, 2) / dim))
        #   low, high = find_correction_range(beta_fast, beta_slow, dim, base, orig)
        #   smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        #   freqs = freqs / factor * (1 - smooth) + freqs * smooth
        plain_freqs = 1.0 / (rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        low, high = _yarn_correction_range(beta_fast, beta_slow, dim, rope_theta, orig)
        smooth = 1.0 - _yarn_linear_ramp(low, high, dim // 2)
        expected = plain_freqs / factor * (1.0 - smooth) + plain_freqs * smooth

        yarn = DeepseekV4RotaryEmbedding(**self._yarn_kwargs())
        torch.testing.assert_close(yarn.inv_freq, expected, rtol=0, atol=1e-7)

    def test_yarn_forward_returns_correct_shape_and_dtype(self):
        """Smoke check: the YaRN-modified rotary still produces ``(cos, sin)``
        sized to ``qk_rope_head_dim`` and downcasts to ``x.dtype`` if the
        forward returns BF16-casted tensors.
        """
        rope = DeepseekV4RotaryEmbedding(**self._yarn_kwargs())
        bsz, seq = 2, 16
        x = torch.zeros(bsz, seq, dtype=torch.bfloat16)
        position_ids = torch.arange(seq).unsqueeze(0).expand(bsz, -1)
        cos, sin = rope(x, position_ids)
        # rope_head_dim = head_dim * partial_rotary_factor = 64
        assert cos.shape == (bsz, seq, 64)
        assert sin.shape == (bsz, seq, 64)
        assert not torch.isnan(cos).any() and not torch.isnan(sin).any()


def test_compiled_hyperconnection_uses_copied_stage_parameters(monkeypatch):
    """A PP-style copy from meta must execute and differentiate its own weights."""
    import copy

    original_compile = torch.compile
    monkeypatch.setattr(
        torch, "compile", lambda function, **kwargs: original_compile(function, backend="eager", **kwargs)
    )
    kwargs = dict(hc_mult=4, hidden_size=8, hc_sinkhorn_iters=3, hc_eps=1e-6, rms_norm_eps=1e-6)
    with torch.device("meta"):
        source = DeepseekV4HyperConnection(**kwargs, compile_hc=True)
    stage = copy.deepcopy(source).to_empty(device="cpu")
    stage.init_weights(0.1)
    reference = DeepseekV4HyperConnection(**kwargs)
    reference.load_state_dict(stage.state_dict())
    inputs = torch.randn(2, 5, 4, 8, requires_grad=True)
    reference_inputs = inputs.detach().clone().requires_grad_()
    actual = stage(inputs)
    expected = reference(reference_inputs)
    upstream = [torch.randn_like(value) for value in expected]
    for observed, wanted in zip(actual, expected):
        torch.testing.assert_close(observed, wanted)
    torch.autograd.backward(actual, upstream)
    torch.autograd.backward(expected, upstream)
    torch.testing.assert_close(inputs.grad, reference_inputs.grad)
    for (name, parameter), (reference_name, reference_parameter) in zip(
        stage.named_parameters(), reference.named_parameters()
    ):
        assert name == reference_name
        torch.testing.assert_close(parameter.grad, reference_parameter.grad)
    assert all(parameter.device.type == "meta" for parameter in source.parameters())


@pytest.mark.parametrize("selective", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_frozen_indexer_replay_preserves_attention_and_interleaved_microbatch_gradients(selective, packed):
    """Replay skips selection work without changing sparse keys or any attention gradient."""
    import copy
    from unittest.mock import patch

    from torch.utils.checkpoint import checkpoint

    from nemo_automodel.components.distributed.activation_checkpointing import make_selective_checkpoint_context_fn

    cfg = TestDeepseekV4AttentionMask._tiny_hca_config()
    cfg.compress_ratios = [4]
    cfg.sliding_window = 4
    cfg.index_topk = 1
    cfg.index_head_dim = 8
    cfg.index_n_heads = 2
    torch.manual_seed(1243)
    reference = DeepseekV4Attention(cfg, layer_idx=0)
    reference.init_weights(torch.device("cpu"))
    reference.compressor.indexer.requires_grad_(False)
    _, rotary_main, rotary_compress, rotary, mask = TestDeepseekV4AttentionMask._hca_inputs(cfg, 16)
    inputs = [torch.randn(1, 16, cfg.hidden_size) for _ in range(2)]
    upstream = [torch.randn_like(x) for x in inputs]
    if packed:
        seq_ids = torch.tensor([[1] * 8 + [2] * 8])
        positions = torch.arange(8).repeat(2).unsqueeze(0)
        rotary_main = rotary(inputs[0], positions)
        rotary_compress = rotary_main
        mask = build_packed_causal_padding_mask(
            torch.tensor([[8, 8]]),
            16,
            dtype=torch.float32,
            device=torch.device("cpu"),
            sliding_window=cfg.sliding_window,
        )
    else:
        seq_ids = None
        positions = torch.arange(16).unsqueeze(0)

    runs = []
    for enabled in (False, True):
        module = copy.deepcopy(reference)
        module.compressor.indexer.reuse_selection_on_recompute = enabled
        xs = [x.clone().requires_grad_() for x in inputs]
        selections = []
        hook = module.compressor.indexer.register_forward_hook(
            lambda _module, _args, output: selections.append(output.detach().clone())
        )
        inner = make_selective_checkpoint_context_fn() if selective else None
        context_fn = dsv4_layers.dsv4_indexer_replay.checkpoint_context_fn(inner)

        def forward(x):
            """Run the attention layer under checkpointing.

            Args:
                x: Tensor of shape [batch, sequence, hidden].

            Returns:
                Attention output of shape [batch, sequence, hidden].
            """
            return module(
                x,
                position_embeddings=rotary_main,
                position_embeddings_compress=rotary_compress,
                rotary_compress=rotary,
                position_ids=positions,
                packed_seq_ids=seq_ids,
                attention_mask=mask,
            )[0]

        with patch.object(
            module.compressor.indexer, "_select_keys", wraps=module.compressor.indexer._select_keys
        ) as select:
            # Both forwards remain live; backward traverses the second call first.
            outputs = [checkpoint(forward, x, use_reentrant=False, context_fn=context_fn) for x in xs]
            loss = sum((outputs[i] * upstream[i]).sum() for i in (1, 0))
            params = tuple(p for p in module.parameters() if p.requires_grad)
            gradients = torch.autograd.grad(loss, (*xs, *params))
            assert select.call_count == (2 if enabled else 4)
        hook.remove()
        assert selections[0].shape == (1, 16, 1)
        runs.append((outputs, gradients, selections[:2]))

    for before, after in zip(runs[0], runs[1]):
        for expected, actual in zip(before, after):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
