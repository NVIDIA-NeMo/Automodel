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

"""Unit tests for resolution and duration bucketing in TextToVideoDataset."""

import json
from pathlib import Path

import pytest
import torch

from nemo_automodel.components.datasets.diffusion.collate_fns import (
    build_video_multiresolution_dataloader,
    collate_fn_video,
)
from nemo_automodel.components.datasets.diffusion.sampler import SequentialBucketSampler
from nemo_automodel.components.datasets.diffusion.text_to_video_dataset import TextToVideoDataset


def _latent_frames(num_frames: int) -> int:
    # Wan-style temporal compression: 4n + 1 frames encode to n + 1 latent frames.
    return (num_frames - 1) // 4 + 1


def _write_cache(cache_dir: Path, samples: list[tuple[tuple[int, int], int | None]]) -> None:
    """Write a video cache with one entry per (resolution, num_frames) sample.

    A ``num_frames`` of ``None`` leaves the field out of the metadata, like older caches; those samples get
    latents with 5 frames.
    """
    entries = []
    for idx, ((width, height), num_frames) in enumerate(samples):
        frames = _latent_frames(num_frames) if num_frames is not None else 5
        cache_file = cache_dir / f"sample_{idx}.meta"
        torch.save(
            {
                "video_latents": torch.randn(1, 4, frames, height // 8, width // 8),
                "text_embeddings": torch.randn(1, 6, 8),
            },
            cache_file,
        )
        entry = {
            "cache_file": str(cache_file),
            "bucket_resolution": [width, height],
            "aspect_ratio": width / height,
        }
        if num_frames is not None:
            entry["num_frames"] = num_frames
        entries.append(entry)
    (cache_dir / "shard_0.json").write_text(json.dumps(entries))
    (cache_dir / "metadata.json").write_text(json.dumps({"shards": ["shard_0.json"]}))


# Two clip lengths at the same resolution, plus a second resolution.
MIXED_DURATIONS = [((64, 64), 33)] * 4 + [((64, 64), 81)] * 4 + [((96, 64), 33)] * 2


class TestDurationBuckets:
    def test_frame_counts_get_separate_buckets(self, tmp_path):
        _write_cache(tmp_path, MIXED_DURATIONS)
        dataset = TextToVideoDataset(str(tmp_path))

        assert set(dataset.bucket_groups) == {
            ("square", (64, 64), 33),
            ("square", (64, 64), 81),
            ("wide", (96, 64), 33),
        }
        for key, group in dataset.bucket_groups.items():
            assert group["num_frames"] == key[2]
            assert {dataset.metadata[i]["num_frames"] for i in group["indices"]} == {key[2]}

    def test_buckets_sorted_by_pixels_times_frames(self, tmp_path):
        _write_cache(tmp_path, MIXED_DURATIONS)
        dataset = TextToVideoDataset(str(tmp_path))

        # 64*64*33 < 96*64*33 < 64*64*81
        assert dataset.sorted_bucket_keys == [
            ("square", (64, 64), 33),
            ("wide", (96, 64), 33),
            ("square", (64, 64), 81),
        ]

    def test_bucket_info_names_frame_counts(self, tmp_path):
        _write_cache(tmp_path, MIXED_DURATIONS)
        info = TextToVideoDataset(str(tmp_path)).get_bucket_info()

        assert info == {
            "total_buckets": 3,
            "buckets": {"square/64x64/33f": 4, "square/64x64/81f": 4, "wide/96x64/33f": 2},
        }

    def test_metadata_without_num_frames_keeps_one_bucket_per_resolution(self, tmp_path):
        _write_cache(tmp_path, [((64, 64), None)] * 3 + [((96, 64), None)] * 2)
        dataset = TextToVideoDataset(str(tmp_path))

        assert dataset.sorted_bucket_keys == [("square", (64, 64), None), ("wide", (96, 64), None)]
        assert dataset.get_bucket_info()["buckets"] == {"square/64x64": 3, "wide/96x64": 2}

    @pytest.mark.parametrize("num_replicas", [1, 2])
    def test_sampler_batches_never_mix_frame_counts(self, tmp_path, num_replicas):
        _write_cache(tmp_path, MIXED_DURATIONS)
        dataset = TextToVideoDataset(str(tmp_path))

        for rank in range(num_replicas):
            sampler = SequentialBucketSampler(dataset, base_batch_size=2, num_replicas=num_replicas, rank=rank, seed=0)
            batches = list(sampler)
            assert len(batches) == len(sampler)
            for batch in batches:
                assert len({dataset.metadata[i]["num_frames"] for i in batch}) == 1
                assert len({tuple(dataset.metadata[i]["bucket_resolution"]) for i in batch}) == 1

    def test_dataloader_collates_mixed_duration_cache(self, tmp_path):
        _write_cache(tmp_path, MIXED_DURATIONS)
        dataloader, sampler = build_video_multiresolution_dataloader(
            cache_dir=str(tmp_path), batch_size=2, num_workers=0, pin_memory=False
        )

        latent_frames = sorted(batch["video_latents"].shape[2] for batch in dataloader)
        # 2 batches of 33-frame clips at 64x64, 1 at 96x64, and 2 batches of 81-frame clips.
        assert latent_frames == [_latent_frames(33)] * 3 + [_latent_frames(81)] * 2
        assert len(sampler) == 5

    def test_bucket_by_num_frames_false_keeps_one_bucket_per_resolution(self, tmp_path):
        _write_cache(tmp_path, MIXED_DURATIONS)
        dataset = TextToVideoDataset(str(tmp_path), bucket_by_num_frames=False)

        assert dataset.sorted_bucket_keys == [("square", (64, 64), None), ("wide", (96, 64), None)]
        assert dataset.get_bucket_info()["buckets"] == {"square/64x64": 8, "wide/96x64": 2}


# Three clip lengths at one resolution, one clip each: split by length, every clip is its own bucket.
ONE_CLIP_PER_LENGTH = [((64, 64), 33), ((64, 64), 49), ((64, 64), 81)]


class TestBuilderFrameSplit:
    @pytest.mark.parametrize("rank", [0, 1])
    def test_batch_of_one_keeps_one_bucket_per_resolution(self, tmp_path, rank):
        # A batch of one sample cannot mix clip lengths, so the builder does not split by length there. Split,
        # each single-clip bucket would be padded to every rank: 3 steps per rank instead of 2.
        _write_cache(tmp_path, ONE_CLIP_PER_LENGTH)
        dataloader, sampler = build_video_multiresolution_dataloader(
            cache_dir=str(tmp_path),
            batch_size=1,
            dp_rank=rank,
            dp_world_size=2,
            drop_last=False,
            num_workers=0,
            pin_memory=False,
        )

        assert dataloader.dataset.sorted_bucket_keys == [("square", (64, 64), None)]
        assert len(sampler) == 2
        assert [batch["video_latents"].shape[0] for batch in dataloader] == [1, 1]

    @pytest.mark.parametrize(
        ("batch_size", "dynamic_batch_size"),
        [(2, False), (1, True)],
        ids=["batch_2", "dynamic_batch_size"],
    )
    def test_batches_above_one_split_by_length(self, tmp_path, batch_size, dynamic_batch_size):
        _write_cache(tmp_path, ONE_CLIP_PER_LENGTH)
        dataloader, _ = build_video_multiresolution_dataloader(
            cache_dir=str(tmp_path),
            batch_size=batch_size,
            dynamic_batch_size=dynamic_batch_size,
            drop_last=False,
            num_workers=0,
            pin_memory=False,
        )

        assert dataloader.dataset.sorted_bucket_keys == [
            ("square", (64, 64), 33),
            ("square", (64, 64), 49),
            ("square", (64, 64), 81),
        ]
        latent_frames = sorted(batch["video_latents"].shape[2] for batch in dataloader)
        assert latent_frames == [_latent_frames(n) for n in (33, 49, 81)]


class TestCollateFrameGuard:
    def test_mixed_latent_frames_raise_clear_error(self):
        def sample(frames):
            return {
                "video_latents": torch.randn(1, 4, frames, 8, 8),
                "text_embeddings": torch.randn(1, 6, 8),
                "bucket_resolution": torch.tensor([64, 64]),
            }

        with pytest.raises(ValueError, match=r"Mixed latent frame counts in batch: \[9, 21\]"):
            collate_fn_video([sample(21), sample(9)])
