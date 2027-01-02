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


import io
import logging
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from nemo_automodel.components.datasets.vlm.collate_fns import _extract_image_config as collate_extract_image_config
from nemo_automodel.components.datasets.vlm.collate_fns import neat_packed_vlm_collater
from nemo_automodel.components.datasets.vlm.neat_packing_vlm import (
    NeatPackConfig,
    _build_packed_vlm_sample,
    _compute_mrope_position_ids,
    _estimate_sample_length,
    _estimate_video_tokens,
    _image_token_counter,
    _shift_sample,
    neat_pack_dataset_vlm,
)
from nemo_automodel.components.models.common.packing import get_packing_capabilities


class _FakeDataset:
    """Mimics PreTokenizedDatasetWrapper for testing."""

    def __init__(self, samples):
        self._samples = samples

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, idx):
        return self._samples[idx]


def _make_vlm_sample(seq_len, has_image=False, has_video=False):
    """Create a fake VLM sample (unshifted, as from PreTokenizedDatasetWrapper)."""
    sample = {
        "input_ids": torch.arange(1, seq_len + 1),
        "attention_mask": torch.ones(seq_len, dtype=torch.long),
        "labels": torch.arange(101, 101 + seq_len),
    }
    if has_image:
        n_images = 2
        sample["pixel_values"] = torch.randn(n_images, 3, 224, 224)
        sample["image_grid_thw"] = torch.tensor([[1, 224, 224]] * n_images)
    if has_video:
        n_videos = 1
        sample["pixel_values_videos"] = torch.randn(n_videos, 3, 224, 224)
        sample["video_grid_thw"] = torch.tensor([[1, 224, 224]] * n_videos)
    return sample


class TestShiftSample:
    def test_shift(self):
        sample = _make_vlm_sample(5)
        shifted = _shift_sample(sample)

        # input_ids[:-1] -> length 4
        assert shifted["input_ids"].shape == (4,)
        assert shifted["input_ids"].tolist() == [1, 2, 3, 4]

        # labels[1:] -> length 4
        assert shifted["labels"].shape == (4,)
        assert shifted["labels"].tolist() == [102, 103, 104, 105]

        # attention_mask[:-1] -> length 4
        assert shifted["attention_mask"].shape == (4,)

    def test_shift_preserves_media(self):
        sample = _make_vlm_sample(5, has_image=True)
        shifted = _shift_sample(sample)

        assert "pixel_values" in shifted
        assert shifted["pixel_values"].shape == sample["pixel_values"].shape

    def test_shift_mm_token_type_ids_1d(self):
        sample = _make_vlm_sample(5)
        sample["mm_token_type_ids"] = torch.tensor([0, 1, 1, 0, 0])
        shifted = _shift_sample(sample)
        assert shifted["mm_token_type_ids"].tolist() == [0, 1, 1, 0]

    def test_shift_mm_token_type_ids_2d(self):
        sample = _make_vlm_sample(5)
        sample["mm_token_type_ids"] = torch.tensor([[0, 1, 1, 0, 0]])
        shifted = _shift_sample(sample)
        assert shifted["mm_token_type_ids"].tolist() == [0, 1, 1, 0]


class TestBuildPackedVlmSample:
    def test_basic(self):
        # Pre-shifted samples
        samples = [
            {
                "input_ids": torch.tensor([1, 2, 3]),
                "labels": torch.tensor([102, 103, 104]),
            },
            {
                "input_ids": torch.tensor([4, 5]),
                "labels": torch.tensor([105, 106]),
            },
        ]
        result = _build_packed_vlm_sample(samples, pack_size=8, padding_idx=0)

        # No pre-padding: length = sum of samples (3 + 2 = 5)
        assert result["input_ids"].shape == (5,)
        assert result["input_ids"].tolist() == [1, 2, 3, 4, 5]
        assert result["attention_mask"].tolist() == [1, 1, 1, 2, 2]
        assert result["position_ids"].tolist() == [0, 1, 2, 0, 1]

    def test_media_concat(self):
        samples = [
            {
                "input_ids": torch.tensor([1, 2]),
                "labels": torch.tensor([10, 20]),
                "pixel_values": torch.randn(2, 3, 224, 224),
                "image_grid_thw": torch.tensor([[1, 224, 224], [1, 224, 224]]),
            },
            {
                "input_ids": torch.tensor([3]),
                "labels": torch.tensor([30]),
                "pixel_values": torch.randn(1, 3, 224, 224),
                "image_grid_thw": torch.tensor([[1, 224, 224]]),
            },
        ]
        result = _build_packed_vlm_sample(samples, pack_size=4, padding_idx=0)

        assert result["pixel_values"].shape[0] == 3  # 2 + 1
        assert result["image_grid_thw"].shape[0] == 3
        assert result["n_images"] == 3
        assert result["n_videos"] == 0

    def test_variable_resolution_media_lists_are_preserved(self):
        samples = [
            {
                "input_ids": torch.tensor([1, 2]),
                "labels": torch.tensor([10, 20]),
                "pixel_values": [torch.randn(3, 8, 12)],
            },
            {
                "input_ids": torch.tensor([3, 4]),
                "labels": torch.tensor([30, 40]),
                "pixel_values": [torch.randn(3, 16, 8)],
            },
        ]

        result = _build_packed_vlm_sample(samples, pack_size=4, padding_idx=0)

        assert isinstance(result["pixel_values"], list)
        assert [tuple(value.shape) for value in result["pixel_values"]] == [(3, 8, 12), (3, 16, 8)]

    def test_mm_token_type_ids_propagated(self):
        samples = [
            {
                "input_ids": torch.tensor([1, 2, 3]),
                "labels": torch.tensor([10, 20, 30]),
                "mm_token_type_ids": torch.tensor([0, 1, 0]),
            },
            {
                "input_ids": torch.tensor([4, 5]),
                "labels": torch.tensor([40, 50]),
                "mm_token_type_ids": torch.tensor([1, 1]),
            },
        ]
        result = _build_packed_vlm_sample(samples, pack_size=8, padding_idx=0)
        assert result["mm_token_type_ids"].tolist() == [0, 1, 0, 1, 1]

    def test_sequence_alignment_pads_each_document_and_preserves_real_lengths(self):
        samples = [
            {"input_ids": torch.tensor([1, 2, 3]), "labels": torch.tensor([11, 12, 13])},
            {"input_ids": torch.tensor([4, 5]), "labels": torch.tensor([14, 15])},
        ]

        result = _build_packed_vlm_sample(
            samples,
            pack_size=8,
            padding_idx=0,
            sequence_alignment=4,
        )

        assert result["input_ids"].tolist() == [1, 2, 3, 0, 4, 5, 0, 0]
        assert result["labels"].tolist() == [11, 12, 13, -100, 14, 15, -100, -100]
        assert result["seq_lens"] == [3, 2]
        assert result["seq_lens_padded"] == [4, 4]
        assert result["position_ids"].tolist() == [0, 1, 2, 3, 0, 1, 2, 3]


class TestNeatPackDatasetVlm:
    def test_end_to_end(self):
        samples = [
            _make_vlm_sample(5),  # after shift -> 4 tokens
            _make_vlm_sample(4),  # after shift -> 3 tokens
            _make_vlm_sample(3),  # after shift -> 2 tokens
        ]
        ds = _FakeDataset(samples)

        # pack_size=6, shifted lengths: 4, 3, 2 -> total 9 -> 2 packs
        packed = neat_pack_dataset_vlm(ds, pack_size=6, padding_idx=0)

        assert len(packed) >= 1

        for i in range(len(packed)):
            pack_len = len(packed[i]["input_ids"])
            assert pack_len <= 6  # no longer than pack_size
            assert pack_len > 0
            assert len(packed[i]["labels"]) == pack_len
            assert len(packed[i]["attention_mask"]) == pack_len
            pos = packed[i]["position_ids"]
            pos_len = pos.shape[-1] if isinstance(pos, torch.Tensor) else len(pos)
            assert pos_len == pack_len

    def test_autoregressive_shift(self):
        """Verify shift happens before packing."""
        sample = _make_vlm_sample(4)
        ds = _FakeDataset([sample])

        packed = neat_pack_dataset_vlm(ds, pack_size=5, padding_idx=0)

        ids = packed[0]["input_ids"]
        labels = packed[0]["labels"]
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if isinstance(labels, torch.Tensor):
            labels = labels.tolist()

        # Original: input_ids=[1,2,3,4], labels=[101,102,103,104]
        # After shift: input_ids=[1,2,3], labels=[102,103,104]
        assert ids[:3] == [1, 2, 3]
        assert labels[:3] == [102, 103, 104]

    def test_with_images(self):
        samples = [
            _make_vlm_sample(4, has_image=True),
            _make_vlm_sample(3, has_image=True),
        ]
        ds = _FakeDataset(samples)

        packed = neat_pack_dataset_vlm(ds, pack_size=8, padding_idx=0)

        # Check that pixel_values are present in the packed output
        assert any(packed[i].get("pixel_values") is not None for i in range(len(packed)))

    def test_n_images_count(self):
        samples = [
            _make_vlm_sample(4, has_image=True),  # 2 images
            _make_vlm_sample(3),  # 0 images
        ]
        ds = _FakeDataset(samples)

        packed = neat_pack_dataset_vlm(ds, pack_size=8, padding_idx=0)

        # All should fit in one pack
        assert len(packed) == 1
        assert packed[0]["n_images"] == 2
        assert packed[0]["n_videos"] == 0

    def test_drop_long(self):
        samples = [
            _make_vlm_sample(10),  # after shift -> 9 tokens, exceeds pack_size=6
            _make_vlm_sample(3),  # after shift -> 2 tokens, fits
        ]
        ds = _FakeDataset(samples)

        packed = neat_pack_dataset_vlm(
            ds,
            pack_size=6,
            padding_idx=0,
            drop_long_samples=True,
        )
        assert len(packed) == 1

    def test_alignment_is_included_in_knapsack_capacity_and_materialization(self):
        samples = [_make_vlm_sample(4) for _ in range(3)]  # shifted real length 3 each
        raw = [{"_text_tokens": 4, "conversation": []} for _ in samples]

        packed = neat_pack_dataset_vlm(
            _FakeDataset(samples),
            ds_raw=raw,
            pack_size=16,
            padding_idx=0,
            sequence_alignment=8,
            balance_media_tokens=False,
        )

        # Raw lengths total 9 and would fit one pack. CP-aligned lengths total
        # 24, so the planner must produce two packs instead of overflowing later.
        assert len(packed) == 2
        materialized_lengths = sorted(len(packed[i]["input_ids"]) for i in range(len(packed)))
        assert materialized_lengths == [8, 16]
        for i in range(len(packed)):
            item = packed[i]
            assert sum(item["seq_lens_padded"]) == len(item["input_ids"])
            assert all(length % 8 == 0 for length in item["seq_lens_padded"])

    @pytest.mark.parametrize("multiple", [1, 4, 8])
    def test_document_padding_uses_explicit_multiple(self, multiple):
        packed = NeatPackConfig(pack_size=16, packing_format="thd").build(
            dataset=_FakeDataset([_make_vlm_sample(4), _make_vlm_sample(4)]),
            padding_idx=0,
            ds_raw=[{"_text_tokens": 4, "conversation": []}] * 2,
            pad_each_document_to_multiple_of=multiple,
        )
        assert packed[0]["seq_lens"] == [3, 3]
        assert packed[0]["seq_lens_padded"] == [max(3, multiple)] * 2

    @pytest.mark.parametrize(("multiple", "num_packs"), [(4, 1), (8, 2)])
    def test_dynamic_cp_tail_fits_pack_budget(self, multiple, num_packs):
        packed = NeatPackConfig(pack_size=12, packing_format="thd").build(
            dataset=_FakeDataset([_make_vlm_sample(6), _make_vlm_sample(7)]),
            padding_idx=0,
            ds_raw=[{"_text_tokens": length, "conversation": []} for length in (6, 7)],
            pad_pack_to_multiple_of=multiple,
        )
        assert len(packed) == num_packs
        assert sorted(length for i in range(len(packed)) for length in packed[i]["seq_lens"]) == [5, 6]

    @pytest.mark.parametrize(("document", "pack"), [(0, 1), (1, 0), (-1, 1), (1, -1)])
    def test_thd_config_rejects_invalid_multiples(self, document, pack):
        with pytest.raises(ValueError, match="positive"):
            NeatPackConfig(pack_size=16, packing_format="thd").build(
                dataset=_FakeDataset([]),
                padding_idx=0,
                pad_each_document_to_multiple_of=document,
                pad_pack_to_multiple_of=pack,
            )

    def test_thd_config_explicit_padding_overrides_legacy_cp_default(self):
        config = NeatPackConfig(pack_size=14, collate_max_length=14, packing_format="thd")
        packed = config.build(
            dataset=_FakeDataset([_make_vlm_sample(4)]),
            padding_idx=0,
            ds_raw=[{"_text_tokens": 4, "conversation": []}],
            cp_size=4,
            pad_each_document_to_multiple_of=1,
            pad_pack_to_multiple_of=1,
        )
        assert packed[0]["seq_lens_padded"] == [3]

    def test_thd_config_derives_alignment_from_cp_size(self):
        samples = [_make_vlm_sample(4)]
        config = NeatPackConfig(pack_size=16, collate_max_length=16, packing_format="thd")

        packed = config.build(
            dataset=_FakeDataset(samples),
            padding_idx=0,
            ds_raw=[{"_text_tokens": 4, "conversation": []}],
            cp_size=4,
        )

        assert packed.sequence_alignment == 8
        assert packed[0]["seq_lens"] == [3]
        assert packed[0]["seq_lens_padded"] == [8]

    def test_thd_config_rejects_mrope_cp_and_unaligned_collate_length(self):
        with pytest.raises(NotImplementedError, match="multi-axis mRoPE"):
            NeatPackConfig(pack_size=16, packing_format="thd").build(
                dataset=_FakeDataset([]),
                padding_idx=0,
                get_rope_index=lambda: None,
                cp_size=2,
            )

        with pytest.raises(ValueError, match=r"collate_max_length must be divisible by 2 \* cp_size"):
            NeatPackConfig(pack_size=10, collate_max_length=10, packing_format="thd").build(
                dataset=_FakeDataset([]),
                padding_idx=0,
                cp_size=2,
            )


class TestNeatPackedVlmCollater:
    def test_collater(self):
        batch = [
            {
                "input_ids": torch.tensor([1, 2, 3, 0]),
                "labels": torch.tensor([10, 20, 30, -100]),
                "attention_mask": torch.tensor([1, 1, 2, 0]),
                "position_ids": torch.tensor([0, 1, 0, 0]),
                "n_images": 1,
                "n_videos": 0,
                "pixel_values": torch.randn(1, 3, 224, 224),
                "image_grid_thw": torch.tensor([[1, 224, 224]]),
            },
            {
                "input_ids": torch.tensor([4, 5, 6, 7]),
                "labels": torch.tensor([40, 50, 60, 70]),
                "attention_mask": torch.tensor([1, 1, 1, 1]),
                "position_ids": torch.tensor([0, 1, 2, 3]),
                "n_images": 2,
                "n_videos": 0,
                "pixel_values": torch.randn(2, 3, 224, 224),
                "image_grid_thw": torch.tensor([[1, 224, 224], [1, 224, 224]]),
            },
        ]
        result = neat_packed_vlm_collater(batch, packing=get_packing_capabilities("sdpa"))

        assert result["input_ids"].shape == (2, 4)
        assert result["labels"].shape == (2, 4)
        assert result["position_ids"].shape == (2, 4)
        assert result["attention_mask"].shape == (2, 1, 4, 4)
        assert result["attention_mask"].dtype == torch.bool
        assert "packed_token_indices" not in result

        # pixel_values concatenated: 1 + 2 = 3
        assert result["pixel_values"].shape[0] == 3

        # n_images_per_sample
        assert result["n_images_per_sample"].tolist() == [1, 2]

    def test_flash_emits_document_ids_and_no_mask(self):
        batch = [
            {
                "input_ids": torch.tensor([1, 2, 3, 0]),
                "labels": torch.tensor([10, 20, 30, -100]),
                "attention_mask": torch.tensor([1, 1, 2, 0]),
                "position_ids": torch.tensor([0, 1, 0, 0]),
            },
            {
                "input_ids": torch.tensor([4, 5, 6, 7]),
                "labels": torch.tensor([40, 50, 60, 70]),
                "attention_mask": torch.tensor([1, 1, 1, 1]),
                "position_ids": torch.tensor([0, 1, 2, 3]),
            },
        ]
        result = neat_packed_vlm_collater(
            batch, attn_implementation="flash_attention_2", packing=get_packing_capabilities("flash_attention_2")
        )

        # No attention_mask so HF takes the varlen-kwargs branch (not _upad_input).
        assert "attention_mask" not in result
        assert "cu_seq_lens_q" not in result
        flash = get_packing_capabilities("flash_attention_2").prepare_attention_inputs(result["_packed_seq_ids"])
        # row0: doc1(2), doc2(1), pad(1); row1: doc1(4) over the flattened 8 tokens.
        assert flash["cu_seq_lens_q"].tolist() == [0, 2, 3, 4, 8]
        assert torch.equal(flash["cu_seq_lens_q"], flash["cu_seq_lens_k"])
        assert flash["max_length_q"] == flash["max_length_k"] == 4
        # Per-document ids preserved for loss / context-parallel consumers.
        assert result["_packed_seq_ids"].tolist() == [[1, 1, 2, 0], [1, 1, 1, 1]]


class TestMRoPESupport:
    """Tests for mRoPE (multi-resolution RoPE) position_ids handling."""

    @staticmethod
    def _fake_get_rope_index(input_ids, attention_mask=None, **kwargs):
        """Simulate Qwen-VL's get_rope_index: returns [3, B, S] position_ids."""
        B, S = input_ids.shape
        # Simple mock: temporal=0..S-1, height=all zeros, width=all zeros
        t_pos = torch.arange(S).unsqueeze(0).expand(B, -1)
        h_pos = torch.zeros(B, S, dtype=torch.long)
        w_pos = torch.zeros(B, S, dtype=torch.long)
        position_ids = torch.stack([t_pos, h_pos, w_pos], dim=0)  # [3, B, S]
        return position_ids, torch.zeros(B)

    def test_compute_mrope_position_ids(self):
        """Per-sample mRoPE position_ids are computed correctly."""
        sample = _make_vlm_sample(5)
        pos = _compute_mrope_position_ids(sample, self._fake_get_rope_index)

        assert pos is not None
        assert pos.shape == (3, 5)  # [3, seq_len]
        # temporal dimension should be 0,1,2,3,4
        assert pos[0].tolist() == [0, 1, 2, 3, 4]
        # height and width should be all zeros
        assert pos[1].tolist() == [0, 0, 0, 0, 0]

    def test_shift_with_mrope(self):
        """mRoPE position_ids are shifted correctly: [:, :-1]."""
        sample = _make_vlm_sample(5)
        sample["position_ids"] = torch.stack(
            [
                torch.arange(5),  # temporal
                torch.zeros(5, dtype=torch.long),  # height
                torch.zeros(5, dtype=torch.long),  # width
            ]
        )  # [3, 5]

        shifted = _shift_sample(sample, has_mrope=True)

        assert shifted["position_ids"].shape == (3, 4)  # [3, seq_len-1]
        assert shifted["position_ids"][0].tolist() == [0, 1, 2, 3]

    def test_build_packed_with_mrope(self):
        """Packed sample concatenates 3D position_ids correctly."""
        samples = [
            {
                "input_ids": torch.tensor([1, 2, 3]),
                "labels": torch.tensor([10, 20, 30]),
                "position_ids": torch.tensor(
                    [
                        [0, 1, 2],  # temporal
                        [0, 0, 0],  # height
                        [0, 0, 0],  # width
                    ]
                ),
            },
            {
                "input_ids": torch.tensor([4, 5]),
                "labels": torch.tensor([40, 50]),
                "position_ids": torch.tensor(
                    [
                        [0, 1],  # temporal (reset)
                        [0, 0],  # height
                        [0, 0],  # width
                    ]
                ),
            },
        ]
        result = _build_packed_vlm_sample(samples, pack_size=7, padding_idx=0, has_mrope=True)

        # No pre-padding: [3, 5] (3+2 tokens)
        assert result["position_ids"].shape == (3, 5)
        # temporal: [0,1,2, 0,1] (concat, no pad)
        assert result["position_ids"][0].tolist() == [0, 1, 2, 0, 1]
        # height: [0,0,0, 0,0]
        assert result["position_ids"][1].tolist() == [0, 0, 0, 0, 0]

    def test_end_to_end_with_mrope(self):
        """Full pipeline with get_rope_index produces 3D position_ids."""
        samples = [
            _make_vlm_sample(5),
            _make_vlm_sample(4),
        ]
        ds = _FakeDataset(samples)

        packed = neat_pack_dataset_vlm(
            ds,
            pack_size=8,
            padding_idx=0,
            get_rope_index=self._fake_get_rope_index,
        )

        assert len(packed) >= 1
        pos = packed[0]["position_ids"]
        # With mRoPE, position_ids should be 2D: [3, actual_len]
        if isinstance(pos, torch.Tensor):
            assert pos.ndim == 2
            assert pos.shape[0] == 3
            assert pos.shape[1] <= 8  # no longer than pack_size
            assert pos.shape[1] > 0

    def test_collater_with_mrope(self):
        """Collater stacks 3D mRoPE position_ids to [3, B, S]."""
        batch = [
            {
                "input_ids": torch.tensor([1, 2, 3, 0]),
                "labels": torch.tensor([10, 20, 30, -100]),
                "attention_mask": torch.tensor([1, 1, 1, 0]),
                "position_ids": torch.tensor(
                    [
                        [0, 1, 2, 0],  # temporal
                        [0, 0, 0, 0],  # height
                        [0, 0, 0, 0],  # width
                    ]
                ),  # [3, 4]
                "n_images": 0,
                "n_videos": 0,
            },
            {
                "input_ids": torch.tensor([4, 5, 6, 7]),
                "labels": torch.tensor([40, 50, 60, 70]),
                "attention_mask": torch.tensor([1, 1, 1, 1]),
                "position_ids": torch.tensor(
                    [
                        [0, 1, 2, 3],
                        [0, 0, 0, 0],
                        [0, 0, 0, 0],
                    ]
                ),  # [3, 4]
                "n_images": 0,
                "n_videos": 0,
            },
        ]
        result = neat_packed_vlm_collater(batch, packing=get_packing_capabilities("sdpa"))

        # position_ids should be [3, B=2, S=4]
        assert result["position_ids"].shape == (3, 2, 4)
        assert result["position_ids"][0, 0].tolist() == [0, 1, 2, 0]
        assert result["position_ids"][0, 1].tolist() == [0, 1, 2, 3]


def test_compute_mrope_position_ids_builds_required_mm_token_type_ids():
    """Signatures with a required mm_token_type_ids (e.g. Qwen3-VL) must get it built.

    When the pretokenized sample lacks the tensor, it is rebuilt from the bound
    model config's image/video token ids (0 = text, 1 = image, 2 = video);
    without this the packed mRoPE path crashes with a missing-argument TypeError.
    """
    import torch

    from nemo_automodel.components.datasets.vlm.neat_packing_vlm import _compute_mrope_position_ids

    captured = {}

    class _Cfg:
        image_token_id = 7
        video_token_id = 8

    class _Model:
        config = _Cfg()

        def get_rope_index(
            self,
            input_ids,
            mm_token_type_ids,
            image_grid_thw=None,
            video_grid_thw=None,
            attention_mask=None,
            **kwargs,
        ):
            """Fake Qwen3-VL-style rope builder.

            Args:
                input_ids: Tensor of shape [1, seq].
                mm_token_type_ids: Tensor of shape [1, seq] (0 text, 1 image, 2 video).

            Returns:
                position_ids of shape [3, 1, seq] and a dummy rope-delta tensor.
            """
            captured["mm"] = mm_token_type_ids
            seq = input_ids.shape[1]
            pos = torch.arange(seq).unsqueeze(0).expand(3, seq).unsqueeze(1)
            return pos, torch.zeros(1)

    sample = {"input_ids": torch.tensor([1, 7, 7, 2, 8, 3])}
    pos = _compute_mrope_position_ids(sample, _Model().get_rope_index)

    assert pos.shape == (3, 6)
    assert captured["mm"].tolist() == [[0, 1, 1, 0, 2, 0]]


def test_compute_mrope_position_ids_passes_sample_mm_token_type_ids_through():
    """A processor-produced mm_token_type_ids on the sample wins over reconstruction."""
    import torch

    from nemo_automodel.components.datasets.vlm.neat_packing_vlm import _compute_mrope_position_ids

    captured = {}

    class _Model:
        config = None

        def get_rope_index(self, input_ids, mm_token_type_ids, attention_mask=None, **kwargs):
            """Fake rope builder; input_ids/mm_token_type_ids are [1, seq]."""
            captured["mm"] = mm_token_type_ids
            seq = input_ids.shape[1]
            return torch.arange(seq).unsqueeze(0).expand(3, seq).unsqueeze(1), torch.zeros(1)

    sample = {
        "input_ids": torch.tensor([1, 2, 3, 4]),
        "mm_token_type_ids": torch.tensor([0, 1, 1, 0]),
    }
    pos = _compute_mrope_position_ids(sample, _Model().get_rope_index)

    assert pos.shape == (3, 4)
    assert captured["mm"].tolist() == [[0, 1, 1, 0]]


class TestVariableResolutionImagePacking:
    def test_mismatched_image_shapes_are_kept_as_per_image_list(self):
        samples = [
            {
                "input_ids": torch.tensor([1, 2]),
                "labels": torch.tensor([10, 20]),
                "pixel_values": torch.randn(2, 3, 8, 8),  # two 8x8 images
            },
            {
                "input_ids": torch.tensor([3]),
                "labels": torch.tensor([30]),
                "pixel_values": torch.randn(1, 3, 12, 4),  # one 12x4 image
            },
        ]
        result = _build_packed_vlm_sample(samples, pack_size=4, padding_idx=0)

        assert isinstance(result["pixel_values"], list)
        assert [tuple(v.shape) for v in result["pixel_values"]] == [(3, 8, 8), (3, 8, 8), (3, 12, 4)]

    def test_matching_image_shapes_still_concatenate(self):
        samples = [
            {"input_ids": torch.tensor([1]), "labels": torch.tensor([10]), "pixel_values": torch.randn(2, 3, 8, 8)},
            {"input_ids": torch.tensor([2]), "labels": torch.tensor([20]), "pixel_values": torch.randn(1, 3, 8, 8)},
        ]
        result = _build_packed_vlm_sample(samples, pack_size=4, padding_idx=0)
        assert isinstance(result["pixel_values"], torch.Tensor)
        assert tuple(result["pixel_values"].shape) == (3, 3, 8, 8)


def test_image_sizes_and_ownership_survive_native_packing_and_collation():
    from nemo_automodel.components.datasets.vlm.neat_packing_vlm import PackedDatasetWrapper
    from nemo_automodel.components.datasets.vlm.pp_media import VLM_PP_MEDIA_KEY, prepare_vlm_media_for_pp

    documents = [
        {
            "input_ids": torch.tensor([1, 2, 3]),
            "labels": torch.tensor([1, 2, 3]),
            "attention_mask": torch.ones(3, dtype=torch.long),
            "pixel_values": torch.ones(2, 3, 8, 8),
            "image_sizes": torch.tensor([[8, 8], [8, 8]]),
        },
        {
            "input_ids": torch.tensor([3, 4]),
            "labels": torch.tensor([3, 4]),
            "attention_mask": torch.ones(2, dtype=torch.long),
            "pixel_values": torch.full((1, 3, 12, 4), 2.0),
            "image_sizes": torch.tensor([[12, 4]]),
        },
    ]
    packed = PackedDatasetWrapper(documents, bins=[[0, 1]], pack_size=4)[0]
    assert packed["n_images"] == 3
    assert packed["pixel_values"].shape == (3, 3, 12, 8)
    torch.testing.assert_close(packed["image_sizes"], torch.tensor([[8, 8], [8, 8], [12, 4]]))
    separate = PackedDatasetWrapper(documents, bins=[[0], [1]], pack_size=4)
    separate_packs = [separate[0], separate[1]]
    batch = neat_packed_vlm_collater(separate_packs, padding_idx=0, packing=get_packing_capabilities("sdpa"))
    assert batch["pixel_values"].shape == (3, 3, 12, 8)
    torch.testing.assert_close(batch["n_images_per_sample"], torch.tensor([2, 1]))
    torch.testing.assert_close(batch["image_sizes"], packed["image_sizes"])
    prepare_vlm_media_for_pp(batch, batch_size=2, n_microbatches=2)
    media = batch[VLM_PP_MEDIA_KEY]
    assert [value.shape[0] for value in media["pixel_values"]] == [2, 1]
    torch.testing.assert_close(media["image_grid_hws"][0], documents[0]["image_sizes"])
    torch.testing.assert_close(media["image_grid_hws"][1], documents[1]["image_sizes"])
    assert documents[0]["pixel_values"].shape == (2, 3, 8, 8)
    assert documents[1]["pixel_values"].shape == (1, 3, 12, 4)


# Qwen2-VL-style processor geometry: 14px patches merged 2x2, i.e. 28px per token side.
_QWEN_STYLE_IMAGE_CFG = {
    "patch_size": 14,
    "merge_size": 2,
    "factor": 28,
    "min_pixels": 56 * 56,
    "max_pixels": 28 * 28 * 1280,
}


def _processor(processor_cls, image_processor):
    """A real ``processor_cls`` token-count contract over ``image_processor``, without loading a tokenizer."""
    processor = processor_cls.__new__(processor_cls)
    processor.image_processor = image_processor
    return processor


def _qwen3_5_processor():
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

    # Qwen3.5 geometry: 16px patches merged 2x2, resized to 64Ki-16Mi pixels.
    image_processor = Qwen2VLImageProcessor(
        patch_size=16, merge_size=2, temporal_patch_size=2, size={"shortest_edge": 65536, "longest_edge": 16777216}
    )
    return _processor(Qwen3VLProcessor, image_processor)


def _gemma4_processor():
    gemma4_image_processing = pytest.importorskip("transformers.models.gemma4.image_processing_gemma4")
    from transformers.models.gemma4.processing_gemma4 import Gemma4Processor

    return _processor(Gemma4Processor, gemma4_image_processing.Gemma4ImageProcessor())


def _pixtral_processor():
    from transformers.models.pixtral.image_processing_pixtral import PixtralImageProcessor
    from transformers.models.pixtral.processing_pixtral import PixtralProcessor

    processor = _processor(PixtralProcessor, PixtralImageProcessor())
    # Pixtral geometry: 16px patches, no merging, one row-break token per patch row.
    processor.patch_size = 16
    processor.spatial_merge_size = 1
    return processor


def _png_bytes(height, width):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height)).save(buffer, format="PNG")
    return buffer.getvalue()


def _image_example(image, text="abcdef"):
    """Raw conversation with one image; ``"abcdef"`` estimates to 6 // 3 = 2 text tokens."""
    content = [{"type": "image", "image": image}, {"type": "text", "text": text}]
    return {"conversation": [{"role": "user", "content": content}]}


class TestImageTokenCounter:
    @pytest.mark.parametrize("height, width", [(64, 64), (100, 300), (280, 560), (1000, 3000), (5000, 4000)])
    def test_matches_qwen3_5_processor_output(self, height, width):
        processor = _qwen3_5_processor()
        grid_thw = processor.image_processor(images=Image.new("RGB", (width, height)), return_tensors="pt")[
            "image_grid_thw"
        ]

        assert _image_token_counter(processor)(height, width) == int(grid_thw.prod()) // 2**2

    @pytest.mark.parametrize("height, width", [(64, 64), (100, 300), (280, 560), (1000, 3000)])
    def test_matches_gemma4_processor_output(self, height, width):
        processor = _gemma4_processor()
        outputs = processor.image_processor(images=Image.new("RGB", (width, height)), return_tensors="pt")

        assert _image_token_counter(processor)(height, width) == int(outputs["num_soft_tokens_per_image"][0])

    def test_processor_without_token_count(self):
        assert _image_token_counter(None) is None
        assert _image_token_counter(SimpleNamespace(image_processor=SimpleNamespace(patch_size=14))) is None


class TestEstimateSampleLength:
    @pytest.mark.parametrize("form", ["bytes", "path", "dict_bytes", "dict_path"])
    def test_decompression_bomb_falls_back(self, form, tmp_path, monkeypatch, caplog):
        data = _png_bytes(64, 64)
        path = tmp_path / "image.png"
        path.write_bytes(data)
        image = {
            "bytes": data,
            "path": str(path),
            "dict_bytes": {"bytes": data, "path": None},
            "dict_path": {"bytes": None, "path": str(path)},
        }[form]
        processor = _qwen3_5_processor()
        example = _image_example(image)
        # Trigger Pillow's real protection with a tiny image, without large allocations.
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
        with pytest.raises(Image.DecompressionBombError):
            Image.open(io.BytesIO(data))

        estimate = _estimate_sample_length(example, count_image_tokens=_image_token_counter(processor))

        assert estimate.media_tokens == 500
        assert estimate.total_tokens == 502
        assert estimate.unsized_media == 1
        with caplog.at_level(logging.WARNING):
            packed = NeatPackConfig(pack_size=1024).build(
                dataset=_FakeDataset([_make_vlm_sample(4)]), padding_idx=0, ds_raw=[example], processor=processor
            )

        assert packed.bins == [[0]]
        assert "1 media items have no mm_inputs_meta and no readable image size" in caplog.text
        # Planning fallback must leave Pillow's rejection in force for later decoding.
        with pytest.raises(Image.DecompressionBombError):
            Image.open(io.BytesIO(data))

    @pytest.mark.parametrize("height, width", [(6432, 32), (32, 6432)])
    def test_image_the_processor_rejects_falls_back(self, height, width, caplog):
        processor = _qwen3_5_processor()
        rejected = Image.new("RGB", (width, height))
        ds_raw = [_image_example(Image.new("RGB", (280, 280))), _image_example(rejected)]
        # Qwen rejects aspect ratios above 200, both when counting tokens and when tokenizing.
        with pytest.raises(ValueError, match="aspect ratio must be smaller than 200"):
            processor._get_num_multimodal_tokens(image_sizes=[(height, width)])

        estimate = _estimate_sample_length(ds_raw[1], count_image_tokens=_image_token_counter(processor))

        assert estimate.media_tokens == 500
        assert estimate.total_tokens == 502
        assert estimate.unsized_media == 1
        with caplog.at_level(logging.WARNING):
            packed = NeatPackConfig(pack_size=1024).build(
                dataset=_FakeDataset([_make_vlm_sample(83), _make_vlm_sample(4)]),
                padding_idx=0,
                ds_raw=ds_raw,
                processor=processor,
            )

        assert [sorted(bin_indices) for bin_indices in packed.bins] == [[0, 1]]
        assert "1 media items have no mm_inputs_meta and no readable image size" in caplog.text
        # Planning fallback must leave the rejection to tokenization, which replaces the sample.
        with pytest.raises(ValueError, match="aspect ratio must be smaller than 200"):
            processor.image_processor(images=rejected, return_tensors="pt")

    @pytest.mark.parametrize(("budget", "bins"), [(None, [[0], [1]]), (500, [[0, 1]])])
    def test_mapping_patch_size_uses_processor_token_count(self, budget, bins):
        processor = _pixtral_processor()
        # Pixtral stores a height / width mapping, which is not a smart-resize geometry.
        assert processor.image_processor.patch_size == {"height": 16, "width": 16}
        assert collate_extract_image_config(processor) is None
        # 512x512 is 32 rows of 32 patches plus a row break: 1056 image tokens.
        ds_raw = [_image_example(Image.new("RGB", (512, 512))) for _ in range(2)]

        packed = NeatPackConfig(pack_size=2048, raw_image_token_budget=budget).build(
            dataset=_FakeDataset([_make_vlm_sample(1058) for _ in range(2)]),
            padding_idx=0,
            ds_raw=ds_raw,
            processor=processor,
        )

        # At 1056 tokens per image the planner needs two packs. The fixed budget fits both in one.
        assert [sorted(bin_indices) for bin_indices in packed.bins] == bins

    @pytest.mark.parametrize("form", ["pil", "lazy_bytes", "decode_false_dict", "path"])
    def test_image_tokens_come_from_image_size(self, form, tmp_path):
        # Qwen3.5 resizes 280x560 to 288x576: (288 / 16) * (576 / 16) / 2**2 = 162 tokens.
        data = _png_bytes(280, 560)
        if form == "pil":
            image = Image.new("RGB", (560, 280))
        elif form == "lazy_bytes":
            image = Image.open(io.BytesIO(data))
        elif form == "decode_false_dict":
            image = {"bytes": data, "path": None}
        else:
            path = tmp_path / "image.png"
            path.write_bytes(data)
            image = str(path)

        count_image_tokens = _image_token_counter(_qwen3_5_processor())
        estimate = _estimate_sample_length(_image_example(image), count_image_tokens=count_image_tokens)

        assert estimate.media_tokens == 162
        assert estimate.total_tokens == 164
        assert estimate.unsized_media == 0

    def test_unreadable_image_falls_back(self):
        estimate = _estimate_sample_length(
            _image_example("https://example.com/image.png"),
            count_image_tokens=_image_token_counter(_qwen3_5_processor()),
        )

        assert estimate.media_tokens == 500
        assert estimate.unsized_media == 1

    def test_malformed_image_header_falls_back(self):
        data = b"P6\n3\x807 23\n255\n"
        # Pillow's PPM parser raises ValueError, not OSError, for the non-numeric width.
        with pytest.raises(ValueError):
            Image.open(io.BytesIO(data))

        estimate = _estimate_sample_length(
            _image_example(data), count_image_tokens=_image_token_counter(_qwen3_5_processor())
        )

        assert estimate.media_tokens == 500
        assert estimate.unsized_media == 1

    @pytest.mark.parametrize("height, width", [(0, 64), (64, 0)])
    def test_image_without_pixels_falls_back(self, height, width):
        estimate = _estimate_sample_length(
            _image_example(Image.new("RGB", (width, height))),
            count_image_tokens=_image_token_counter(_qwen3_5_processor()),
        )

        assert estimate.media_tokens == 500
        assert estimate.unsized_media == 1

    def test_missing_token_count_falls_back(self):
        estimate = _estimate_sample_length(
            _image_example(Image.new("RGB", (560, 280))), image_cfg=_QWEN_STYLE_IMAGE_CFG
        )

        assert estimate.media_tokens == 500
        assert estimate.unsized_media == 1

    def test_mm_inputs_meta_takes_precedence(self):
        example = _image_example(Image.new("RGB", (560, 280)))
        example["mm_inputs_meta"] = {"images_meta": [[560, 560]]}  # (40 * 40) / 4 = 400 tokens

        estimate = _estimate_sample_length(
            example, image_cfg=_QWEN_STYLE_IMAGE_CFG, count_image_tokens=_image_token_counter(_qwen3_5_processor())
        )

        assert estimate.media_tokens == 400
        assert estimate.unsized_media == 0


class TestNeatPackingFill:
    def test_packs_use_real_image_sizes(self):
        # Each sample estimates to 81 image + 2 text tokens, so four fit one 1024-token pack.
        # The 500-token fallback would need two packs.
        ds_raw = [_image_example(Image.new("RGB", (280, 280))) for _ in range(4)]
        dataset = _FakeDataset([_make_vlm_sample(83) for _ in range(4)])

        packed = neat_pack_dataset_vlm(dataset, pack_size=1024, ds_raw=ds_raw, processor=_qwen3_5_processor())

        assert len(packed) == 1
        assert sorted(packed.bins[0]) == [0, 1, 2, 3]

    def test_packs_count_tokens_with_the_processors_own_resize(self):
        # Gemma4 turns a 64x64 image into 256 tokens, so 258-token samples fit three to a 1024-token
        # pack. Qwen2-VL resize arithmetic would count 4 tokens and over-fill one pack with all four.
        ds_raw = [_image_example(Image.new("RGB", (64, 64))) for _ in range(4)]
        dataset = _FakeDataset([_make_vlm_sample(258) for _ in range(4)])

        packed = neat_pack_dataset_vlm(dataset, pack_size=1024, ds_raw=ds_raw, processor=_gemma4_processor())

        assert sorted(len(bin_indices) for bin_indices in packed.bins) == [1, 3]

    def test_warns_when_media_size_unknown(self, caplog):
        ds_raw = [_image_example("https://example.com/image.png") for _ in range(2)]
        dataset = _FakeDataset([_make_vlm_sample(4) for _ in range(2)])

        with caplog.at_level(logging.WARNING):
            neat_pack_dataset_vlm(dataset, pack_size=2048, ds_raw=ds_raw, processor=_qwen3_5_processor())

        assert "2 media items have no mm_inputs_meta and no readable image size" in caplog.text

    def test_warns_when_overflow_drops_samples(self, caplog):
        # Text-only estimates of 1 token put both samples in one bin, but each really
        # shifts to 4 tokens, so the second cannot fit the 6-token pack.
        ds_raw = [{"conversation": [{"role": "user", "content": "abcdef"}]} for _ in range(2)]
        dataset = _FakeDataset([_make_vlm_sample(5) for _ in range(2)])
        packed = neat_pack_dataset_vlm(dataset, pack_size=6, ds_raw=ds_raw)
        assert len(packed) == 1

        with caplog.at_level(logging.WARNING):
            pack = packed[0]

        assert len(pack["input_ids"]) == 4
        assert "Pack 0: dropped 1 of 2 samples that did not fit pack_size 6" in caplog.text


# Qwen3-VL video processor defaults.
_QWEN3_VL_VIDEO_CFG = {
    "patch_size": 16,
    "merge_size": 2,
    "temporal_patch_size": 2,
    "factor": 32,
    "min_pixels": 128 * 32 * 32,
    "max_pixels": 768 * 32 * 32,
    "fps": 2,
    "min_frames": 4,
    "max_frames": 768,
}


class TestEstimateVideoTokens:
    # Expected counts are what Qwen3VLVideoProcessor returns for these clips:
    # sample_frames takes min(max(n, min_frames), max_frames, total_frames), so a clip
    # with fewer than min_frames frames keeps all of its frames instead of being counted
    # as min_frames.
    @pytest.mark.parametrize(
        "vid_meta, expected",
        [
            ([2, 224, 224, 2.0, 1.0], 64),  # grid (1, 16, 16)
            ([2, 480, 640, 30.0, 2 / 30], 300),  # grid (1, 30, 40)
            ([3, 224, 224, 30.0, 0.1], 98),  # 3 frames padded to 4: grid (2, 14, 14)
            ([4, 224, 224, 2.0, 2.0], 98),  # grid (2, 14, 14)
            ([300, 448, 448, 30.0, 10.0], 360),  # 20 sampled frames: grid (10, 12, 12)
        ],
    )
    def test_matches_qwen3_vl_video_processor(self, vid_meta, expected):
        assert _estimate_video_tokens(vid_meta, _QWEN3_VL_VIDEO_CFG) == expected

    def test_unknown_frame_count_uses_duration(self):
        # No frame count or fps: 5 s at 2 fps samples 10 frames rather than min_frames.
        cfg = dict(_QWEN3_VL_VIDEO_CFG, min_pixels=100, max_pixels=100_000_000)
        assert _estimate_video_tokens([0, 320, 320, 0.0, 5.0], cfg) == 5 * 100
