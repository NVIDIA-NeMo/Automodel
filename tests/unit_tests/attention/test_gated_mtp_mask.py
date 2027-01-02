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

"""Tests for the gated-LoRA MTP attention mask helpers."""

from __future__ import annotations

import pytest
import torch

from nemo_automodel.components.attention.gated_mtp_mask import create_gated_mtp_block_mask, create_gated_mtp_sdpa_mask


def _reference_gated_mtp_mask(num_depths, valid_mask):
    """Element-level reference built from an explicit list of the layout's tokens.

    Returns:
        Bool Tensor of shape [batch, 1, sequence * (1 + depths), sequence * (1 + depths)].
    """
    batch, seq_len = valid_mask.shape
    # (anchor, depth) of every token in the depth-major [clean | depth 1 | ... | depth D] order; depth 0 = clean.
    tokens = [(t, d) for d in range(num_depths + 1) for t in range(seq_len)]
    total = len(tokens)
    mask = torch.zeros(batch, 1, total, total, dtype=torch.bool)
    for b in range(batch):
        for q, (anchor_q, depth_q) in enumerate(tokens):
            for k, (anchor_k, depth_k) in enumerate(tokens):
                if depth_k == 0:
                    # clean keys: at or before the query's clean position (its anchor), and not padding
                    allowed = anchor_k <= anchor_q and bool(valid_mask[b, anchor_k])
                else:
                    # mask keys: only from mask queries of the same anchor at the same or a deeper depth
                    allowed = depth_q > 0 and anchor_k == anchor_q and depth_k <= depth_q
                if depth_q == 0 and not bool(valid_mask[b, anchor_q]) and q == k:
                    # a padded clean query has no valid key above; let it attend only itself
                    allowed = True
                mask[b, 0, q, k] = allowed
    return mask


@pytest.mark.parametrize("num_depths", [1, 3])
def test_sdpa_mask_matches_reference(num_depths):
    valid_mask = torch.ones(2, 5, dtype=torch.long)
    valid_mask[1, 4] = 0
    sdpa = create_gated_mtp_sdpa_mask(num_depths, valid_mask, dtype=torch.float32)
    reference = _reference_gated_mtp_mask(num_depths, valid_mask)
    assert sdpa.shape == reference.shape
    assert torch.equal(sdpa == 0.0, reference)
    assert torch.equal(torch.isneginf(sdpa), ~reference)


def test_sdpa_mask_has_no_fully_masked_rows():
    # Padded anchors still attend their own mask token, so SDPA never softmaxes an all -inf row.
    valid_mask = torch.tensor([[1, 1, 0, 0]])
    sdpa = create_gated_mtp_sdpa_mask(2, valid_mask, dtype=torch.float32)
    assert (sdpa == 0.0).any(dim=-1)[0, 0, valid_mask.shape[1] :].all()


def test_sdpa_mask_left_padding_has_no_fully_masked_rows():
    # A left-padded clean query has no earlier valid clean key; it must still attend itself.
    valid_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1]])
    sdpa = create_gated_mtp_sdpa_mask(2, valid_mask, dtype=torch.float32)
    assert (sdpa == 0.0).any(dim=-1).all()


def test_block_mask_matches_sdpa_mask_on_cpu():
    valid_mask = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]])
    block_mask = create_gated_mtp_block_mask(2, valid_mask, use_compile=False)
    sdpa = create_gated_mtp_sdpa_mask(2, valid_mask, dtype=torch.float32)
    total = valid_mask.shape[1] * 3
    assert block_mask.shape == (2, 1, total, total)
    # Evaluate the mask_mod on every (query, key) pair; the BlockMask is built from the same mask_mod.
    q_idx = torch.arange(total).view(-1, 1)
    kv_idx = torch.arange(total).view(1, -1)
    for b in range(2):
        dense = block_mask.mask_mod(torch.tensor(b), torch.tensor(0), q_idx, kv_idx)
        assert torch.equal(dense, sdpa[b, 0] == 0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention requires CUDA")
def test_flex_block_mask_matches_sdpa_outputs():
    """flex_attention with the BlockMask and SDPA with the dense mask agree on the same q/k/v."""
    from torch.nn.attention.flex_attention import flex_attention

    device = torch.device("cuda")
    torch.manual_seed(0)
    num_depths, seq_len = 3, 32
    batch, heads, head_dim = 2, 2, 16
    total = seq_len * (1 + num_depths)
    q, k, v = (torch.randn(batch, heads, total, head_dim, device=device) for _ in range(3))
    valid_mask = torch.ones(batch, seq_len, dtype=torch.long, device=device)
    valid_mask[1, -5:] = 0

    dense = create_gated_mtp_sdpa_mask(num_depths, valid_mask, dtype=torch.float32)
    out_sdpa = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=dense)
    block_mask = create_gated_mtp_block_mask(num_depths, valid_mask, use_compile=False)
    out_flex = flex_attention(q, k, v, block_mask=block_mask)

    # Different kernels agree only up to kernel precision; a mask bug shows O(0.1-1) differences.
    assert torch.allclose(out_sdpa, out_flex, atol=2e-3, rtol=1e-2), (out_sdpa - out_flex).abs().max()


def test_packed_doc_ids_isolate_documents_in_sdpa_and_block_mask():
    """Document IDs block cross-document attention for both clean and mask queries on SDPA and Flex BlockMask."""
    num_depths, seq_len = 2, 6
    # Row 0: two documents (1, 1, 1, 2, 2, 2). Row 1: doc 1, doc 2, plus trailing pad (0).
    doc_ids = torch.tensor([[1, 1, 1, 2, 2, 2], [1, 1, 2, 2, 0, 0]], dtype=torch.long)
    valid_mask = doc_ids != 0

    sdpa = create_gated_mtp_sdpa_mask(num_depths, valid_mask, dtype=torch.float32, doc_ids=doc_ids)
    allowed_sdpa = sdpa == 0.0
    total = seq_len * (1 + num_depths)
    assert sdpa.shape == (2, 1, total, total)
    assert torch.isfinite(sdpa.exp()).all()  # no all-(-inf) rows

    # Evaluate FlexAttention's BlockMask.mask_mod directly on CPU over the full grid.
    block_mask = create_gated_mtp_block_mask(num_depths, valid_mask, use_compile=False, doc_ids=doc_ids)
    assert block_mask.mask_mod is not None
    b_idx = torch.arange(2)[:, None, None, None]
    h_idx = torch.zeros(1, 1, 1, 1, dtype=torch.long)
    q_idx = torch.arange(total)[None, None, :, None]
    kv_idx = torch.arange(total)[None, None, None, :]
    allowed_block = block_mask.mask_mod(b_idx, h_idx, q_idx, kv_idx)
    assert torch.equal(allowed_block, allowed_sdpa)

    # Row 0: doc-2 clean query (pos 3) and depth-1 mask (pos 3 + S) must not attend doc-1 keys (0..2).
    assert not allowed_sdpa[0, 0, 3, :3].any()
    assert not allowed_sdpa[0, 0, seq_len + 3, :3].any()
    assert not allowed_sdpa[0, 0, seq_len + 3, seq_len : seq_len + 3].any()
    # Same-document clean key 3 is still attended by depth-1 mask of anchor 3.
    assert allowed_sdpa[0, 0, seq_len + 3, 3]
    # Padded clean queries (row 1, pos 4 and 5) stay self-attending to avoid NaN softmax.
    assert allowed_sdpa[1, 0, 4, 4] and allowed_sdpa[1, 0, 5, 5]

    # End-to-end SDPA numerical parity: each packed document's output must match running it unpacked.
    torch.manual_seed(7)
    q, k, v = (torch.randn(2, 2, total, 8) for _ in range(3))
    out_packed = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=sdpa)
    assert torch.isfinite(out_packed).all()
    for doc_slice in (slice(0, 3), slice(3, 6)):
        d_len = doc_slice.stop - doc_slice.start
        d_valid = torch.ones(1, d_len, dtype=torch.long)
        d_mask = create_gated_mtp_sdpa_mask(num_depths, d_valid, dtype=torch.float32)
        d_indices = [d * seq_len + i for d in range(1 + num_depths) for i in range(doc_slice.start, doc_slice.stop)]
        out_unpacked = torch.nn.functional.scaled_dot_product_attention(
            q[0:1, :, d_indices], k[0:1, :, d_indices], v[0:1, :, d_indices], attn_mask=d_mask
        )
        torch.testing.assert_close(out_packed[0:1, :, d_indices], out_unpacked, atol=1e-6, rtol=1e-5)

    with pytest.raises(ValueError, match="doc_ids must have shape"):
        create_gated_mtp_sdpa_mask(num_depths, valid_mask, dtype=torch.float32, doc_ids=doc_ids[:, :3])
    with pytest.raises(ValueError, match="doc_ids must have shape"):
        create_gated_mtp_block_mask(num_depths, valid_mask, use_compile=False, doc_ids=doc_ids[:, :3])
