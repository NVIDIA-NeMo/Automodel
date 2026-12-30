# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

from nemo_automodel.components.models.common.packed_seq import (
    PackedSeqParams,
    convert_bool_4d_mask_to_additive,
    indexed_mask_to_4d_block_causal,
    packed_seq_params_from_doc_ids,
    restrict_4d_mask_to_sliding_window,
    to_flash_attention_kwargs,
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("query,key", [(3, 3), (2, 5)])
def test_convert_bool_4d_mask_to_additive(dtype: torch.dtype, query: int, key: int) -> None:
    keep = (torch.arange(key) % 2 == 0).expand(2, 3, query, key)
    before = keep.clone()
    bias = convert_bool_4d_mask_to_additive(keep, dtype)
    assert bias.shape == keep.shape and bias.device == keep.device and bias.dtype == dtype
    assert (bias[before] == 0).all()
    assert (bias[~before] == torch.finfo(dtype).min).all()
    assert torch.equal(keep, before)


@pytest.mark.parametrize(
    "mask",
    [
        torch.tensor([[True, False]]),
        torch.ones(1, 2, 3, dtype=torch.bool),
        torch.tensor([[[[0, 1]]]], dtype=torch.int64),
        torch.tensor([[[[0.0, 1.0]]]]),
        torch.tensor([[[[0.0, -23.0]]]], dtype=torch.float16),
    ],
)
def test_other_masks_pass_through_by_identity(mask: torch.Tensor) -> None:
    assert convert_bool_4d_mask_to_additive(mask, torch.bfloat16) is mask


def _block_causal_from_cu_seqlens(cu_seqlens: torch.Tensor, total: int) -> torch.Tensor:
    """Reference allowed-attention mask [total, total] from cu_seqlens.

    Args:
        cu_seqlens: Int tensor of shape [num_segments + 1], segment offsets over
            the flattened token axis.
        total: Number of flattened tokens (batch * sequence).

    Returns:
        Bool tensor of shape [total, total]; True means query i may attend key j
        (same segment and j <= i).
    """
    seg_id = torch.zeros(total, dtype=torch.long)
    for k in range(cu_seqlens.numel() - 1):
        seg_id[cu_seqlens[k] : cu_seqlens[k + 1]] = k
    same = seg_id.unsqueeze(1) == seg_id.unsqueeze(0)
    causal = torch.ones(total, total, dtype=torch.bool).tril()
    return same & causal


def test_basic_cu_seqlens_and_max_seqlen():
    doc_ids = torch.tensor([[1, 1, 2, 2, 2, 0]])
    params = packed_seq_params_from_doc_ids(doc_ids)
    # segments: doc1 (len 2), doc2 (len 3), padding (len 1)
    assert params.cu_seqlens.dtype == torch.int32
    assert params.cu_seqlens.tolist() == [0, 2, 5, 6]
    assert params.max_seqlen == 3
    assert int(params.cu_seqlens[-1]) == doc_ids.numel()
    assert torch.equal(params.doc_ids, doc_ids)


def test_cu_seqlens_spans_full_flattened_batch_with_padding():
    doc_ids = torch.tensor([[1, 1, 2, 2, 2, 0], [1, 2, 2, 3, 3, 3]])
    params = packed_seq_params_from_doc_ids(doc_ids)
    # row0: 2,3,1 (pad) ; row1: 1,2,3 -> offsets accumulate across the flattened 12 tokens
    assert params.cu_seqlens.tolist() == [0, 2, 5, 6, 7, 9, 12]
    assert int(params.cu_seqlens[-1]) == doc_ids.numel()


def test_row_boundary_prevents_cross_row_merge():
    """A row fully filled by document 1 must not merge with the next row's doc 1."""
    doc_ids = torch.tensor([[1, 1, 1, 1], [1, 1, 2, 2]])
    params = packed_seq_params_from_doc_ids(doc_ids)
    # Without a forced row boundary this would be [0, 6, 8] (rows merged).
    assert params.cu_seqlens.tolist() == [0, 4, 6, 8]


def test_parity_with_sdpa_block_causal_mask():
    """cu_seqlens segmentation must match the SDPA 4D block-causal mask exactly.

    Equal masks == identical cross-document isolation, i.e. no attention leakage
    between the flash (cu_seqlens) and sdpa (block-causal) packing paths.
    """
    doc_ids = torch.tensor([[1, 1, 2, 2, 2, 0], [1, 1, 1, 2, 0, 0]])
    batch, seq = doc_ids.shape
    params = packed_seq_params_from_doc_ids(doc_ids)

    flash_allowed = _block_causal_from_cu_seqlens(params.cu_seqlens, batch * seq)

    sdpa_4d = indexed_mask_to_4d_block_causal(doc_ids)  # [B, 1, S, S]
    # The flash path treats the batch as one flattened stream; compare per row
    # (block-diagonal across rows is guaranteed by the forced row boundaries).
    # Compare only non-padding positions: padding tokens attend themselves in the
    # flash varlen path (own 1-length segment) but nothing under SDPA. That row
    # differs harmlessly because padding labels are ignored by the loss.
    for b in range(batch):
        valid = doc_ids[b] > 0
        block = flash_allowed[b * seq : (b + 1) * seq, b * seq : (b + 1) * seq]
        assert torch.equal(block[valid][:, valid], sdpa_4d[b, 0][valid][:, valid]), f"row {b} mask mismatch"
        # cross-row blocks must be all-disallowed
        for b2 in range(batch):
            if b2 == b:
                continue
            cross = flash_allowed[b * seq : (b + 1) * seq, b2 * seq : (b2 + 1) * seq]
            assert not cross.any(), f"cross-row leakage between {b} and {b2}"


def test_to_flash_attention_kwargs_shape_and_keys():
    doc_ids = torch.tensor([[1, 1, 2, 2, 0]])
    params = packed_seq_params_from_doc_ids(doc_ids)
    kwargs = to_flash_attention_kwargs(params)
    assert set(kwargs) == {"cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"}
    assert torch.equal(kwargs["cu_seq_lens_q"], kwargs["cu_seq_lens_k"])
    assert torch.equal(kwargs["cu_seq_lens_q"], params.cu_seqlens)
    assert kwargs["max_length_q"] == kwargs["max_length_k"] == params.max_seqlen
    assert isinstance(kwargs["max_length_q"], int)


def test_single_document_no_padding():
    doc_ids = torch.tensor([[1, 1, 1, 1]])
    params = packed_seq_params_from_doc_ids(doc_ids)
    assert params.cu_seqlens.tolist() == [0, 4]
    assert params.max_seqlen == 4


def test_rejects_non_2d():
    with pytest.raises(ValueError, match="2D"):
        packed_seq_params_from_doc_ids(torch.tensor([1, 1, 2, 2]))


@pytest.mark.parametrize("strided", [False, True])
def test_offsets_match_document_runs_in_each_batch_document(strided):
    """Padding gaps and reused IDs split runs, including for noncontiguous inputs."""
    generator = torch.Generator().manual_seed(48)
    for batch_size, sequence_length in ((1, 1), (1, 32), (2, 17), (4, 9)):
        for _ in range(8):
            storage = torch.randint(0, 4, (batch_size, sequence_length * 2), generator=generator)
            ids = storage[:, ::2] if strided else storage[:, :sequence_length].contiguous()
            expected = []
            for batch_index, document in enumerate(ids.tolist()):
                for token_index, document_id in enumerate(document):
                    if token_index == 0 or document_id != document[token_index - 1]:
                        expected.append(batch_index * sequence_length + token_index)
            expected.append(batch_size * sequence_length)

            params = packed_seq_params_from_doc_ids(ids)
            assert params.cu_seqlens.tolist() == expected
            assert params.cu_seqlens.dtype == torch.int32
            assert params.max_seqlen == max(end - start for start, end in zip(expected, expected[1:]))
            assert params.doc_ids is ids


def test_returns_typed_params():
    params = packed_seq_params_from_doc_ids(torch.tensor([[1, 1, 0]]))
    assert isinstance(params, PackedSeqParams)


def build_reference_4d_block_causal(attention_mask: torch.Tensor) -> torch.Tensor:
    """Compute the 4D block-causal mask independently in pure Python.

    Args:
        attention_mask: Integer or boolean tensor of shape [batch, sequence]
            marking document membership with positive IDs and padding with
            zero or negative values.

    Returns:
        Boolean tensor of shape [batch, 1, sequence, sequence] where True means
        query i and key j share a positive document ID and j <= i.
    """
    batch_size, sequence_length = attention_mask.shape
    rows = attention_mask.tolist()
    result = torch.zeros((batch_size, 1, sequence_length, sequence_length), dtype=torch.bool)
    for batch_idx, row in enumerate(rows):
        for query_idx, query_doc in enumerate(row):
            if query_doc > 0:
                for key_idx in range(query_idx + 1):
                    if row[key_idx] == query_doc:
                        result[batch_idx, 0, query_idx, key_idx] = True
                    else:
                        result[batch_idx, 0, query_idx, key_idx] = False
            else:
                continue
    return result


BLOCK_CAUSAL_LAYOUT_CASES = [
    pytest.param([[1, 1, 2, 2, 2, 0], [1, 2, 2, 3, 3, 3]], torch.int64, id="contiguous_int64"),
    pytest.param([[1, 1, 2, 2, 0], [1, 2, 3, 3, 3]], torch.int32, id="contiguous_int32"),
    pytest.param([[1, 1, 2, 2, 0], [1, 2, 2, 3, 0]], torch.uint8, id="contiguous_uint8"),
    pytest.param([[0, 0, 1, 1, 0, 2, 2, 0], [3, 3, 0, 1, 1, 0, 0, 0]], torch.int64, id="disjoint_with_interior_zeros"),
    pytest.param([[1, 1, 4, 4, 0], [0, 0, 0, 0, 0], [2, 2, 2, 0, 0]], torch.int64, id="skipped_ids_and_empty_row"),
    pytest.param([[1, 0, 1, 2, 2], [2, 1, 2, 1, 0]], torch.int64, id="interleaved_and_split_doc_ids"),
    pytest.param([[-1, -1, 0, 1, 1, 0]], torch.int64, id="negative_padding_entries"),
    pytest.param([[0, 0, 0], [0, 0, 0]], torch.int64, id="all_padding"),
    pytest.param([[1], [0], [2]], torch.int64, id="single_column"),
    pytest.param([[True, True, False], [True, False, True]], torch.bool, id="boolean_mask"),
]


@pytest.mark.parametrize("rows, dtype", BLOCK_CAUSAL_LAYOUT_CASES)
def test_indexed_mask_to_4d_block_causal_matches_reference_across_layouts(
    rows: list[list[int | bool]],
    dtype: torch.dtype,
) -> None:
    attention_mask = torch.tensor(rows, dtype=dtype)
    original_snapshot = attention_mask.clone()
    expected = build_reference_4d_block_causal(attention_mask)

    actual = indexed_mask_to_4d_block_causal(attention_mask)

    assert actual.dtype == torch.bool, "block-causal mask must have bool dtype"
    assert actual.shape == expected.shape, "block-causal mask shape must be [batch, 1, sequence, sequence]"
    assert torch.equal(actual, expected), "block-causal mask must match pure-Python reference bit-for-bit"
    assert torch.equal(attention_mask, original_snapshot), "attention_mask must not be mutated"


@pytest.mark.parametrize("shape", [(0, 4), (2, 0), (0, 0)], ids=["zero_batch", "zero_seq", "zero_both"])
def test_indexed_mask_to_4d_block_causal_handles_empty_masks(shape: tuple[int, int]) -> None:
    attention_mask = torch.empty(shape, dtype=torch.int64)

    actual = indexed_mask_to_4d_block_causal(attention_mask)

    assert actual.shape == (shape[0], 1, shape[1], shape[1]), "empty mask shape must preserve [batch, 1, seq, seq]"
    assert actual.dtype == torch.bool, "empty mask must return bool dtype"


def test_indexed_mask_to_4d_block_causal_handles_non_contiguous_strided_views() -> None:
    backing = torch.tensor(
        [
            [1, 9, 1, 9, 2, 9, 2, 9, 0, 9],
            [0, 9, 2, 9, 1, 9, 2, 9, 0, 9],
        ],
        dtype=torch.int32,
    )
    strided_mask = backing[:, ::2]
    assert not strided_mask.is_contiguous(), "fixture must be non-contiguous"
    expected = build_reference_4d_block_causal(strided_mask)

    actual = indexed_mask_to_4d_block_causal(strided_mask)

    assert torch.equal(actual, expected), "strided mask must match reference bit-for-bit"


def test_indexed_mask_to_4d_block_causal_fast_path_skips_full_causal_and_pairwise_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disjoint_mask = torch.tensor(
        [
            [1, 1, 2, 2, 2, 0],
            [0, 1, 1, 0, 3, 3],
        ],
        dtype=torch.int64,
    )
    interleaved_mask = torch.tensor([[1, 2, 1, 2, 0]], dtype=torch.int64)
    expected_disjoint = build_reference_4d_block_causal(disjoint_mask)
    expected_interleaved = build_reference_4d_block_causal(interleaved_mask)

    def fail_ones(*args: object, **kwargs: object) -> object:
        raise AssertionError("full [sequence, sequence] torch.ones causal matrix must not be allocated")

    fallback_calls = 0
    original_logical_and = torch.Tensor.logical_and_

    def track_logical_and(self: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
        """Count in-place logical_and_ calls while forwarding unchanged.

        Args:
            self: Boolean mask tensor of shape [batch, sequence, sequence], mutated in place.
            other: Broadcastable boolean tensor of shape [batch, sequence, 1].

        Returns:
            The mutated self tensor of shape [batch, sequence, sequence].
        """
        nonlocal fallback_calls
        fallback_calls += 1
        return original_logical_and(self, other)

    monkeypatch.setattr(torch, "ones", fail_ones)
    monkeypatch.setattr(torch.Tensor, "logical_and_", track_logical_and)

    actual_disjoint = indexed_mask_to_4d_block_causal(disjoint_mask)
    disjoint_fallback_calls = fallback_calls
    actual_interleaved = indexed_mask_to_4d_block_causal(interleaved_mask)

    assert torch.equal(actual_disjoint, expected_disjoint), "disjoint fast-path mask must match reference"
    assert disjoint_fallback_calls == 0, "disjoint packed mask must stay on the block-diagonal fast path"
    assert torch.equal(actual_interleaved, expected_interleaved), "interleaved fallback mask must match reference"
    assert fallback_calls == 1, "interleaved mask must use the in-place vectorized fallback"


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_indexed_mask_to_4d_block_causal_matches_reference_on_random_masks(seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    batch_size = int(torch.randint(1, 5, (1,), generator=generator).item())
    sequence_length = int(torch.randint(1, 17, (1,), generator=generator).item())
    max_doc = int(torch.randint(1, 6, (1,), generator=generator).item())
    attention_mask = torch.randint(0, max_doc + 1, (batch_size, sequence_length), generator=generator)
    expected = build_reference_4d_block_causal(attention_mask)

    actual = indexed_mask_to_4d_block_causal(attention_mask)

    assert torch.equal(actual, expected), "random mask must match pure-Python reference bit-for-bit"


@pytest.mark.parametrize(
    "attention_mask",
    [
        pytest.param(torch.tensor([[1, 1, 2, 2, 0], [1, 2, 2, 3, 3]], dtype=torch.int32), id="disjoint"),
        pytest.param(torch.tensor([[1, 2, 1, 0], [0, 2, 0, 2]], dtype=torch.int64), id="interleaved"),
    ],
)
def test_indexed_mask_to_4d_block_causal_succeeds_under_deterministic_algorithms(
    attention_mask: torch.Tensor,
) -> None:
    expected = build_reference_4d_block_causal(attention_mask)
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

    try:
        torch.use_deterministic_algorithms(True)
        actual = indexed_mask_to_4d_block_causal(attention_mask)
    finally:
        torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn_only)

    assert torch.equal(actual, expected), "deterministic mode mask must match reference bit-for-bit"


def test_neat_packed_collater_block_causal_emits_exact_4d_mask() -> None:
    from nemo_automodel.components.datasets.utils import neat_packed_collater
    from nemo_automodel.components.models.common.packing import PackingCapabilities

    batch = [
        {
            "input_ids": [10, 11, 12, 13, 14, 0],
            "labels": [11, 12, -100, 14, -100, -100],
            "position_ids": [0, 1, 2, 0, 1, 0],
            "attention_mask": [1, 1, 1, 2, 2, 0],
        },
        {
            "input_ids": [20, 21, 22, 23, 24, 25],
            "labels": [21, -100, 23, -100, 25, -100],
            "position_ids": [0, 1, 0, 1, 0, 1],
            "attention_mask": [1, 1, 2, 2, 3, 3],
        },
    ]
    contract = PackingCapabilities(packed_mask_type="block_causal")
    expected_mask = build_reference_4d_block_causal(torch.tensor([row["attention_mask"] for row in batch]))

    collated = neat_packed_collater(batch, packing=contract)

    assert torch.equal(collated["attention_mask"], expected_mask), "collater block_causal mask must match reference"


@pytest.mark.parametrize("cached", [0, 2])
def test_sliding_window_restriction_matches_per_document_window(cached: int) -> None:
    """The window applies inside each document, for masks of shape [batch, 1, query, key]."""
    ids = torch.tensor([[1, 1, 1, 1, 1, 2, 2, 2, 2, 0], [1, 1, 2, 2, 2, 2, 2, 2, 0, 0]])
    allowed = indexed_mask_to_4d_block_causal(ids)[:, :, cached:]
    original = allowed.clone()
    distance = torch.arange(10)[cached:, None] - torch.arange(10)

    windowed = restrict_4d_mask_to_sliding_window(allowed, 3)
    additive = torch.zeros(allowed.shape).masked_fill(~allowed, torch.finfo(torch.float32).min)
    windowed_additive = restrict_4d_mask_to_sliding_window(additive, 3)

    assert torch.equal(windowed, original & (distance < 3))
    assert torch.equal(allowed, original)
    assert torch.equal(windowed_additive == 0, windowed)
    assert (windowed_additive[~windowed] <= torch.finfo(torch.float32).min).all()
    # No query of a pack loses its last visible key, so no row is all -inf, not even for padding.
    assert windowed_additive.isfinite().any(dim=-1).all()


def test_sliding_window_restriction_blocks_later_tokens_and_reads_integer_masks() -> None:
    """A full mask of shape [1, 1, 6, 6] becomes the causal window for every mask type."""
    distance = torch.arange(6)[:, None] - torch.arange(6)
    expected = ((distance >= 0) & (distance < 3))[None, None]
    ones = torch.ones(1, 1, 6, 6)

    assert torch.equal(restrict_4d_mask_to_sliding_window(ones.bool(), 3), expected)
    assert torch.equal(restrict_4d_mask_to_sliding_window(ones.long(), 3), expected)
    assert torch.equal(restrict_4d_mask_to_sliding_window(ones - 1, 3) == 0, expected)


@pytest.mark.parametrize("excluded", [float("-inf"), torch.finfo(torch.float32).min], ids=["inf", "finite"])
def test_sliding_window_restriction_hides_every_key_from_an_empty_query(excluded: float) -> None:
    """A query must read nothing when its only visible key leaves the window, or when -inf hides every key.

    The additive mask has shape [1, 1, 10, 10], and the values have shape [1, 1, 10, 4].
    """
    allowed = torch.ones(10, 10, dtype=torch.bool).tril()
    allowed[5] = torch.arange(10) == 1
    mask = torch.zeros(1, 1, 10, 10).masked_fill(~allowed, excluded)
    mask[..., 7, :] = float("-inf")
    mask[..., 9, 8] = -0.5
    windowed = restrict_4d_mask_to_sliding_window(mask, 4)
    query, key, value = torch.randn(3, 1, 1, 10, 4, generator=torch.Generator().manual_seed(0))
    output = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=windowed)

    assert torch.equal(output[0, 0, [5, 7]], torch.zeros(2, 4))
    assert windowed[0, 0, 9, 8] == -0.5
