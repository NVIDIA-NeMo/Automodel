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

"""Unit tests for multiresolution dataloader components.

This module contains both CPU and GPU tests for:
- SequentialBucketSampler
- collate_fn_production
- _build_multiresolution_dataloader_core

GPU tests are skipped when CUDA is not available.
"""

import json
import re
import tempfile
from collections import Counter
from itertools import islice
from pathlib import Path
from typing import Dict, List

import pytest
import torch
from torchdata.stateful_dataloader import StatefulDataLoader

from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.datasets.diffusion.collate_fns import (
    TextToVideoDataloaderConfig,
    _build_multiresolution_dataloader_core,
    build_video_multiresolution_dataloader,
    collate_fn_production,
)
from nemo_automodel.components.datasets.diffusion.sampler import (
    SequentialBucketSampler,
)
from nemo_automodel.components.datasets.diffusion.text_to_image_dataset import (
    TextToImageDataset,
)
from nemo_automodel.recipes._typed_config import RecipeConfig

# ============================================================================
# Fixtures and Helpers
# ============================================================================


class MockCacheBuilder:
    """Helper class to create mock cache directories for testing."""

    def __init__(self, cache_dir: Path, num_samples: int = 10):
        self.cache_dir = cache_dir
        self.num_samples = num_samples
        self.metadata = []

    def create_sample(
        self,
        idx: int,
        crop_resolution: tuple = (512, 512),
        original_resolution: tuple = (1024, 768),
        aspect_ratio: float = 1.0,
    ) -> Dict:
        """Create a single sample cache file and metadata entry."""
        cache_file = self.cache_dir / f"sample_{idx:04d}.pt"

        # Create mock latent and text embeddings
        data = {
            "latent": torch.randn(16, crop_resolution[1] // 8, crop_resolution[0] // 8),
            "crop_offset": [0, 0],
            "prompt": f"Test prompt {idx}",
            "image_path": f"/fake/path/image_{idx}.jpg",
            "clip_hidden": torch.randn(1, 77, 768),
            "pooled_prompt_embeds": torch.randn(1, 768),
            "prompt_embeds": torch.randn(1, 256, 4096),
            "clip_tokens": torch.randint(0, 49408, (1, 77)),
            "t5_tokens": torch.randint(0, 32128, (1, 256)),
        }

        torch.save(data, cache_file)

        metadata_entry = {
            "cache_file": str(cache_file),
            "crop_resolution": list(crop_resolution),
            "original_resolution": list(original_resolution),
            "aspect_ratio": aspect_ratio,
            "bucket_id": idx % 5,
        }

        return metadata_entry

    def build_cache(
        self,
        resolutions: List[tuple] = None,
        aspect_ratios: List[float] = None,
    ):
        """Build the complete mock cache with metadata."""
        if resolutions is None:
            resolutions = [(512, 512)] * self.num_samples
        if aspect_ratios is None:
            aspect_ratios = [1.0] * self.num_samples

        self.metadata = []
        for idx in range(self.num_samples):
            res = resolutions[idx % len(resolutions)]
            ar = aspect_ratios[idx % len(aspect_ratios)]
            entry = self.create_sample(
                idx,
                crop_resolution=res,
                aspect_ratio=ar,
            )
            self.metadata.append(entry)

        # Create shard file
        shard_file = self.cache_dir / "metadata_shard_0000.json"
        with open(shard_file, "w") as f:
            json.dump(self.metadata, f)

        # Create main metadata file
        metadata_file = self.cache_dir / "metadata.json"
        with open(metadata_file, "w") as f:
            json.dump({"shards": ["metadata_shard_0000.json"]}, f)

        return self.metadata


@pytest.fixture
def simple_dataset():
    """Create a simple dataset with uniform resolution."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir)
        builder = MockCacheBuilder(cache_dir, num_samples=20)
        builder.build_cache()
        dataset = TextToImageDataset(str(cache_dir))
        yield dataset


@pytest.fixture
def multi_resolution_dataset():
    """Create a dataset with multiple resolutions."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir)
        builder = MockCacheBuilder(cache_dir, num_samples=100)
        resolutions = [
            (512, 512),  # Square
            (512, 768),  # Portrait
            (768, 512),  # Landscape
        ]
        aspect_ratios = [1.0, 0.67, 1.5]
        builder.build_cache(resolutions=resolutions, aspect_ratios=aspect_ratios)
        dataset = TextToImageDataset(str(cache_dir))
        yield dataset


@pytest.fixture(scope="module")
def large_dataset():
    """Create one shared larger dataset for sampler stress tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir)
        builder = MockCacheBuilder(cache_dir, num_samples=100)
        resolutions = [
            (256, 256),
            (512, 512),
            (512, 768),
            (768, 512),
            (1024, 1024),
        ]
        aspect_ratios = [1.0, 1.0, 0.67, 1.5, 1.0]
        builder.build_cache(resolutions=resolutions, aspect_ratios=aspect_ratios)
        dataset = TextToImageDataset(str(cache_dir))
        yield dataset


# ============================================================================
# CPU Tests - SequentialBucketSampler
# ============================================================================


class TestSequentialBucketSamplerCPU:
    """CPU tests for SequentialBucketSampler."""

    def test_sampler_init_basic(self, simple_dataset):
        """Test basic sampler initialization."""
        sampler = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
        )

        assert sampler.base_batch_size == 4
        assert sampler.num_replicas == 1
        assert sampler.rank == 0
        assert sampler.epoch == 0

    def test_sampler_len(self, simple_dataset):
        """Test sampler __len__ returns correct batch count."""
        sampler = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
        )

        length = len(sampler)
        assert length > 0
        assert isinstance(length, int)

    def test_sampler_iter_yields_batches(self, simple_dataset):
        """Test sampler iteration yields batches of indices."""
        sampler = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
        )

        batches = list(sampler)

        assert len(batches) > 0
        for batch in batches:
            assert isinstance(batch, list)
            assert all(isinstance(idx, int) for idx in batch)

    def test_sampler_batch_size_respected(self, simple_dataset):
        """Test batches have correct size (except possibly last)."""
        batch_size = 4
        sampler = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=batch_size,
            num_replicas=1,
            rank=0,
            drop_last=True,
        )

        batches = list(sampler)

        for batch in batches:
            assert len(batch) == batch_size

    def test_sampler_drop_last_false(self, simple_dataset):
        """Test sampler with drop_last=False includes all samples."""
        sampler = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
            drop_last=False,
        )

        batches = list(sampler)
        all_indices = [idx for batch in batches for idx in batch]

        # Should include indices for all or most samples
        assert len(all_indices) >= len(simple_dataset) - 1

    def test_sampler_set_epoch(self, simple_dataset):
        """Test set_epoch changes sampler state."""
        sampler = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
        )

        assert sampler.epoch == 0
        sampler.set_epoch(5)
        assert sampler.epoch == 5

    def test_sampler_deterministic_shuffling(self, simple_dataset):
        """Test same seed produces same batch order."""
        sampler1 = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
            seed=42,
        )

        sampler2 = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
            seed=42,
        )

        batches1 = list(sampler1)
        batches2 = list(sampler2)

        assert batches1 == batches2

    def test_sampler_different_seeds_different_order(self, simple_dataset):
        """Test different seeds produce different batch orders."""
        sampler1 = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
            seed=42,
            shuffle_within_bucket=True,
        )

        sampler2 = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
            seed=123,
            shuffle_within_bucket=True,
        )

        batches1 = list(sampler1)
        batches2 = list(sampler2)

        # With different seeds, at least some batches should differ
        # (might be same if dataset is very small or uniform)
        if len(batches1) > 1:
            assert batches1 != batches2 or len(simple_dataset) <= 4

    def test_sampler_no_shuffle(self, simple_dataset):
        """Test sampler without shuffling."""
        sampler = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
            shuffle_buckets=False,
            shuffle_within_bucket=False,
        )

        batches = list(sampler)
        assert len(batches) > 0

    def test_sampler_different_order_across_epochs(self, large_dataset):
        """Test that bucket and element order differs across epochs."""
        sampler = SequentialBucketSampler(
            large_dataset,
            base_batch_size=8,
            num_replicas=1,
            rank=0,
            seed=42,
            shuffle_buckets=True,
            shuffle_within_bucket=True,
            drop_last=False,  # Must be False to ensure all samples are yielded each epoch
        )

        # Collect batches for epoch 0
        sampler.set_epoch(0)
        batches_epoch_0 = list(sampler)

        # Collect batches for epoch 1
        sampler.set_epoch(1)
        batches_epoch_1 = list(sampler)

        # Collect batches for epoch 2
        sampler.set_epoch(2)
        batches_epoch_2 = list(sampler)

        # All epochs should have the same number of batches
        assert len(batches_epoch_0) == len(batches_epoch_1) == len(batches_epoch_2)

        # The order should be different across epochs
        # Compare flattened index lists to check ordering
        indices_epoch_0 = [idx for batch in batches_epoch_0 for idx in batch]
        indices_epoch_1 = [idx for batch in batches_epoch_1 for idx in batch]
        indices_epoch_2 = [idx for batch in batches_epoch_2 for idx in batch]

        # At least one pair of epochs should have different ordering
        assert (
            indices_epoch_0 != indices_epoch_1
            or indices_epoch_1 != indices_epoch_2
            or indices_epoch_0 != indices_epoch_2
        ), "Expected different ordering across epochs when shuffling is enabled"

        # Verify all epochs cover the same samples (just in different order)
        assert set(indices_epoch_0) == set(indices_epoch_1) == set(indices_epoch_2)

    def test_sampler_dynamic_batch_size_disabled(self, multi_resolution_dataset):
        """Test sampler with dynamic_batch_size=False uses fixed batch size."""
        batch_size = 4
        sampler = SequentialBucketSampler(
            multi_resolution_dataset,
            base_batch_size=batch_size,
            dynamic_batch_size=False,
            num_replicas=1,
            rank=0,
            drop_last=True,
        )

        batches = list(sampler)

        for batch in batches:
            assert len(batch) == batch_size

    def test_sampler_dynamic_batch_size_enabled(self, multi_resolution_dataset):
        """Test sampler with dynamic_batch_size=True varies batch size."""
        sampler = SequentialBucketSampler(
            multi_resolution_dataset,
            base_batch_size=8,
            base_resolution=(512, 512),
            dynamic_batch_size=True,
            num_replicas=1,
            rank=0,
            drop_last=True,
        )

        batches = list(sampler)

        # With multiple resolutions, batch sizes should vary
        # (or at least be calculated dynamically)
        assert len(batches) > 0

    def test_sampler_get_batch_info(self, simple_dataset):
        """Test get_batch_info returns bucket information."""
        sampler = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
        )

        info = sampler.get_batch_info(0)

        if info:  # May be empty if batch_idx is out of range
            assert "bucket_key" in info or info == {}
            if "bucket_key" in info:
                assert "resolution" in info
                assert "batch_size" in info

    def test_state_dict_returns_expected_keys(self, simple_dataset):
        """Test state_dict returns epoch and batches_yielded."""
        sampler = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
        )

        state = sampler.state_dict()

        assert "epoch" in state
        assert "batches_yielded" in state
        assert state["epoch"] == 0
        assert state["batches_yielded"] == 0

    def test_state_dict_tracks_batches_yielded(self, simple_dataset):
        """Test batches_yielded increments during iteration."""
        sampler = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
        )

        all_batches = list(sampler)
        state = sampler.state_dict()

        assert state["batches_yielded"] == len(all_batches)

    def test_state_dict_tracks_partial_iteration(self, large_dataset):
        """Test state_dict after partial iteration reflects correct count."""
        sampler = SequentialBucketSampler(
            large_dataset,
            base_batch_size=8,
            num_replicas=1,
            rank=0,
        )

        stop_after = 3
        for i, _ in enumerate(sampler):
            if i + 1 >= stop_after:
                break

        state = sampler.state_dict()
        assert state["batches_yielded"] == stop_after

    def test_state_dict_reflects_epoch(self, simple_dataset):
        """Test state_dict returns the current epoch."""
        sampler = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
        )

        sampler.set_epoch(7)
        list(sampler)
        state = sampler.state_dict()

        assert state["epoch"] == 7

    def test_load_state_dict_restores_epoch(self, simple_dataset):
        """Test load_state_dict restores the epoch."""
        sampler = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
        )

        sampler.load_state_dict({"epoch": 5, "batches_yielded": 0})
        assert sampler.epoch == 5

    def test_resume_produces_correct_batches(self, large_dataset):
        """Test that partial iteration + resumed iteration == full iteration.

        This is the core correctness test for mid-epoch checkpointing:
        1. Run a full epoch and record all batches.
        2. Run a fresh sampler, stop partway, save state_dict.
        3. Create a new sampler, load_state_dict, iterate to completion.
        4. Assert concat(first_half, second_half) == full_epoch.
        """
        seed = 42
        batch_size = 8

        # Full epoch reference
        full_sampler = SequentialBucketSampler(
            large_dataset,
            base_batch_size=batch_size,
            num_replicas=1,
            rank=0,
            seed=seed,
        )
        full_sampler.set_epoch(0)
        full_batches = list(full_sampler)
        assert len(full_batches) > 4, "Need enough batches to split meaningfully"

        # Partial iteration: stop at midpoint
        midpoint = len(full_batches) // 2
        partial_sampler = SequentialBucketSampler(
            large_dataset,
            base_batch_size=batch_size,
            num_replicas=1,
            rank=0,
            seed=seed,
        )
        partial_sampler.set_epoch(0)
        first_half = []
        for i, batch in enumerate(partial_sampler):
            first_half.append(batch)
            if i + 1 >= midpoint:
                break

        state = partial_sampler.state_dict()
        assert state["batches_yielded"] == midpoint

        # Resume from checkpoint
        resume_sampler = SequentialBucketSampler(
            large_dataset,
            base_batch_size=batch_size,
            num_replicas=1,
            rank=0,
            seed=seed,
        )
        resume_sampler.load_state_dict(state)
        second_half = list(resume_sampler)

        # Concatenation should equal the full epoch
        resumed_all = first_half + second_half
        assert len(resumed_all) == len(full_batches)
        for i, (expected, actual) in enumerate(zip(full_batches, resumed_all)):
            assert expected == actual, f"Batch {i} differs after resume"

    def test_resume_at_every_position(self, simple_dataset):
        """Test resuming from every possible position produces correct results."""
        seed = 123
        batch_size = 4

        full_sampler = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=batch_size,
            num_replicas=1,
            rank=0,
            seed=seed,
        )
        full_sampler.set_epoch(0)
        full_batches = list(full_sampler)

        # Try resuming from every position
        for resume_point in range(len(full_batches)):
            resume_sampler = SequentialBucketSampler(
                simple_dataset,
                base_batch_size=batch_size,
                num_replicas=1,
                rank=0,
                seed=seed,
            )
            resume_sampler.load_state_dict({"epoch": 0, "batches_yielded": resume_point})
            remaining = list(resume_sampler)

            assert remaining == full_batches[resume_point:]

    def test_resume_with_distributed(self, large_dataset):
        """Test resume works correctly in simulated multi-rank setup."""
        seed = 42
        world_size = 2

        for rank in range(world_size):
            full_sampler = SequentialBucketSampler(
                large_dataset,
                base_batch_size=8,
                num_replicas=world_size,
                rank=rank,
                seed=seed,
            )
            full_sampler.set_epoch(0)
            full_batches = list(full_sampler)

            midpoint = len(full_batches) // 2

            # Partial run
            partial_sampler = SequentialBucketSampler(
                large_dataset,
                base_batch_size=8,
                num_replicas=world_size,
                rank=rank,
                seed=seed,
            )
            partial_sampler.set_epoch(0)
            first_half = []
            for i, batch in enumerate(partial_sampler):
                first_half.append(batch)
                if i + 1 >= midpoint:
                    break

            state = partial_sampler.state_dict()

            # Resume
            resume_sampler = SequentialBucketSampler(
                large_dataset,
                base_batch_size=8,
                num_replicas=world_size,
                rank=rank,
                seed=seed,
            )
            resume_sampler.load_state_dict(state)
            second_half = list(resume_sampler)

            assert first_half + second_half == full_batches, f"Resume failed for rank {rank}"

    def test_resume_twice_within_epoch(self, simple_dataset):
        """Test a checkpoint taken after a resume still resumes at the right batch.

        Run 1 stops after ``k1`` batches and checkpoints. Run 2 resumes, stops after
        ``k2`` more batches and checkpoints again. Run 3 resumes from that second
        checkpoint. The three runs together must replay the epoch exactly once.
        """
        seed = 42
        batch_size = 2

        def make_sampler():
            return SequentialBucketSampler(
                simple_dataset,
                base_batch_size=batch_size,
                num_replicas=1,
                rank=0,
                seed=seed,
            )

        full_sampler = make_sampler()
        full_sampler.set_epoch(0)
        full_batches = list(full_sampler)
        k1, k2 = 3, 2
        assert len(full_batches) > k1 + k2, "Need enough batches to resume twice"

        consumed = []

        run1 = make_sampler()
        run1.set_epoch(0)
        for batch in run1:
            consumed.append(batch)
            if len(consumed) == k1:
                break
        state1 = run1.state_dict()

        run2 = make_sampler()
        run2.load_state_dict(state1)
        for batch in run2:
            consumed.append(batch)
            if len(consumed) == k1 + k2:
                break
        state2 = run2.state_dict()
        assert state2["batches_yielded"] == k1 + k2

        run3 = make_sampler()
        run3.load_state_dict(state2)
        consumed.extend(run3)

        assert consumed == full_batches

    @pytest.mark.cpu_only
    def test_restored_position_belongs_to_its_epoch(self, simple_dataset) -> None:
        """A pending cursor replaces earlier progress and cannot carry into a different epoch."""
        sampler = SequentialBucketSampler(simple_dataset, base_batch_size=2, num_replicas=1, rank=0)
        next(iter(sampler))
        state = {"epoch": 3, "batches_yielded": 2}
        sampler.load_state_dict(state)
        sampler.set_epoch(3)
        assert sampler.state_dict() == state

        sampler.set_epoch(4)
        assert sampler.state_dict() == {"epoch": 4, "batches_yielded": 0}
        assert len(list(sampler)) == len(sampler)

    def test_batches_yielded_resets_each_iteration(self, simple_dataset):
        """Test _batches_yielded resets to 0 at the start of each __iter__."""
        sampler = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
        )

        # First iteration
        list(sampler)
        count1 = sampler.state_dict()["batches_yielded"]
        assert count1 > 0

        # Second iteration should reset and produce the same count
        list(sampler)
        count2 = sampler.state_dict()["batches_yielded"]
        assert count2 == count1


class TestSequentialBucketSamplerDistributedCPU:
    """CPU tests for SequentialBucketSampler distributed training support."""

    def test_multi_rank_same_batch_count(self, large_dataset):
        """Test all ranks get same number of batches."""
        world_size = 4
        batch_counts = []

        for rank in range(world_size):
            sampler = SequentialBucketSampler(
                large_dataset,
                base_batch_size=8,
                num_replicas=world_size,
                rank=rank,
            )
            batch_counts.append(len(sampler))

        # All ranks should have same batch count
        assert len(set(batch_counts)) == 1

    def test_multi_rank_different_samples(self, large_dataset):
        """Test different ranks get different samples."""
        world_size = 2

        sampler0 = SequentialBucketSampler(
            large_dataset,
            base_batch_size=8,
            num_replicas=world_size,
            rank=0,
            seed=42,
        )

        sampler1 = SequentialBucketSampler(
            large_dataset,
            base_batch_size=8,
            num_replicas=world_size,
            rank=1,
            seed=42,
        )

        batches0 = list(sampler0)
        batches1 = list(sampler1)

        # Ranks should have different samples (due to DDP splitting)
        all_indices0 = set(idx for batch in batches0 for idx in batch)
        all_indices1 = set(idx for batch in batches1 for idx in batch)

        # There might be some overlap due to padding, but mostly different
        # The intersection should be much smaller than either set
        assert len(all_indices0 & all_indices1) < len(all_indices0)

    def test_single_rank_equivalent(self, simple_dataset):
        """Test single rank (world_size=1) processes all data."""
        sampler = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
        )

        batches = list(sampler)
        all_indices = [idx for batch in batches for idx in batch]

        # Should cover most of the dataset
        assert len(set(all_indices)) >= len(simple_dataset) * 0.5


# ============================================================================
# CPU Tests - collate_fn_production
# ============================================================================


class TestCollateFnProductionCPU:
    """CPU tests for collate_fn_production."""

    def test_collate_basic(self, simple_dataset):
        """Test basic collation of batch items."""
        # Get some samples
        items = [simple_dataset[i] for i in range(4)]

        batch = collate_fn_production(items)

        assert isinstance(batch, dict)
        assert "latent" in batch
        assert "crop_resolution" in batch

    def test_collate_stacks_tensors(self, simple_dataset):
        """Test collate function stacks tensors correctly."""
        items = [simple_dataset[i] for i in range(4)]

        batch = collate_fn_production(items)

        assert batch["latent"].shape[0] == 4
        assert batch["crop_resolution"].shape[0] == 4
        assert batch["original_resolution"].shape[0] == 4
        assert batch["crop_offset"].shape[0] == 4

    def test_collate_preserves_metadata(self, simple_dataset):
        """Test collate function preserves metadata lists."""
        items = [simple_dataset[i] for i in range(4)]

        batch = collate_fn_production(items)

        assert len(batch["prompt"]) == 4
        assert len(batch["image_path"]) == 4
        assert len(batch["bucket_id"]) == 4
        assert len(batch["aspect_ratio"]) == 4

    def test_collate_handles_embeddings(self, simple_dataset):
        """Test collate with embedding mode."""
        items = [simple_dataset[i] for i in range(4)]

        batch = collate_fn_production(items)

        if "clip_hidden" in items[0]:
            assert batch["clip_hidden"].shape[0] == 4
            assert batch["pooled_prompt_embeds"].shape[0] == 4
            assert batch["prompt_embeds"].shape[0] == 4

    def test_collate_same_resolution_required(self, multi_resolution_dataset):
        """Test collate requires same resolution in batch."""
        # Get items with DIFFERENT resolutions (should fail)
        items = []
        res_set = set()
        for i in range(len(multi_resolution_dataset)):
            item = multi_resolution_dataset[i]
            res = tuple(item["crop_resolution"].tolist())
            if res not in res_set:
                items.append(item)
                res_set.add(res)
            if len(items) >= 2:
                break

        if len(items) >= 2:
            with pytest.raises(AssertionError, match="Mixed resolutions"):
                collate_fn_production(items)


# ============================================================================
# CPU Tests - _build_multiresolution_dataloader_core
# ============================================================================


class TestBuildMultiresolutionDataloaderCoreCPU:
    """CPU tests for _build_multiresolution_dataloader_core."""

    @pytest.mark.cpu_only
    def test_video_loader_resume_preserves_training_rng(self, tmp_path: Path) -> None:
        """Starting and resuming the shared diffusion loader must not advance global CPU RNG."""
        rows = []
        for i in range(4):
            path = tmp_path / f"sample-{i}.meta"
            torch.save(
                {"video_latents": torch.full((1, 1, 1, 2, 2), float(i)), "text_embeddings": torch.zeros(1, 1, 2)}, path
            )
            rows.append({"cache_file": str(path), "bucket_resolution": [16, 16]})
        (tmp_path / "rows.json").write_text(json.dumps(rows))
        (tmp_path / "metadata.json").write_text(json.dumps({"shards": ["rows.json"]}))
        config = TextToVideoDataloaderConfig(cache_dir=str(tmp_path), num_workers=0, pin_memory=False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            loader = config.build(dp_rank=0, dp_world_size=1, batch_size=1).dataloader
            initial_rng = torch.get_rng_state()
            iterator = iter(loader)
            assert torch.equal(torch.get_rng_state(), initial_rng)
            next(iterator)
            checkpoint = loader.state_dict()
            training_rng = torch.get_rng_state()
            expected_latents = next(iterator)["video_latents"]
            expected_noise = torch.randn_like(expected_latents)

            resumed = config.build(dp_rank=0, dp_world_size=1, batch_size=1).dataloader
            resumed.load_state_dict(checkpoint)
            torch.set_rng_state(training_rng)
            actual_latents = next(iter(resumed))["video_latents"]
            assert torch.equal(actual_latents, expected_latents)
            assert torch.equal(torch.randn_like(actual_latents), expected_noise)

    def test_build_dataloader_returns_tuple(self, simple_dataset):
        """Test function returns dataloader and sampler."""
        dataloader, sampler = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=simple_dataset,
            batch_size=4,
            dp_rank=0,
            dp_world_size=1,
            num_workers=0,
        )

        assert dataloader is not None
        assert sampler is not None
        assert isinstance(sampler, SequentialBucketSampler)

    def test_dataloader_iteration(self, simple_dataset):
        """Test dataloader can be iterated."""
        dataloader, sampler = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=simple_dataset,
            batch_size=4,
            dp_rank=0,
            dp_world_size=1,
            num_workers=0,
        )

        batch_count = 0
        for batch in dataloader:
            assert isinstance(batch, dict)
            assert "latent" in batch
            batch_count += 1
            if batch_count >= 2:
                break

        assert batch_count > 0

    def test_dataloader_batch_content(self, simple_dataset):
        """Test dataloader batches have correct content."""
        dataloader, _ = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=simple_dataset,
            batch_size=4,
            dp_rank=0,
            dp_world_size=1,
            num_workers=0,
        )

        for batch in dataloader:
            assert batch["latent"].dim() == 4  # [B, C, H, W]
            assert len(batch["prompt"]) == batch["latent"].shape[0]
            break

    def test_dataloader_with_shuffle(self, simple_dataset):
        """Test dataloader with shuffle enabled."""
        dataloader, _ = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=simple_dataset,
            batch_size=4,
            dp_rank=0,
            dp_world_size=1,
            shuffle=True,
            num_workers=0,
        )

        for batch in dataloader:
            assert batch is not None
            break

    def test_dataloader_without_shuffle(self, simple_dataset):
        """Test dataloader with shuffle disabled."""
        dataloader, _ = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=simple_dataset,
            batch_size=4,
            dp_rank=0,
            dp_world_size=1,
            shuffle=False,
            num_workers=0,
        )

        for batch in dataloader:
            assert batch is not None
            break

    def test_dataloader_with_dynamic_batch(self, multi_resolution_dataset):
        """Test dataloader with dynamic batch sizing."""
        dataloader, _ = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=multi_resolution_dataset,
            batch_size=8,
            base_resolution=(512, 512),
            dp_rank=0,
            dp_world_size=1,
            dynamic_batch_size=True,
            num_workers=0,
        )

        for batch in dataloader:
            assert batch is not None
            break


# ============================================================================
# GPU Tests - SequentialBucketSampler
# ============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
class TestSequentialBucketSamplerGPU:
    """GPU tests for SequentialBucketSampler."""

    def test_sampler_with_gpu_tensors(self, simple_dataset):
        """Test sampler works with dataset that loads GPU tensors."""

        sampler = SequentialBucketSampler(
            simple_dataset,
            base_batch_size=4,
            num_replicas=1,
            rank=0,
        )

        batches = list(sampler)
        assert len(batches) > 0

        # Load a batch and move to GPU
        for batch_indices in batches[:1]:
            items = [simple_dataset[i] for i in batch_indices]
            for item in items:
                latent_gpu = item["latent"].cuda()
                assert latent_gpu.is_cuda
            break


# ============================================================================
# GPU Tests - collate_fn_production
# ============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
class TestCollateFnProductionGPU:
    """GPU tests for collate_fn_production."""

    def test_collate_gpu_tensors(self, simple_dataset):
        """Test collate with GPU tensors."""

        # Get samples and move to GPU
        items = []
        for i in range(4):
            item = simple_dataset[i]
            # Keep on CPU for collation (standard practice)
            items.append(item)

        batch = collate_fn_production(items)

        # Move batch to GPU
        batch_gpu = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        assert batch_gpu["latent"].is_cuda
        assert batch_gpu["crop_resolution"].is_cuda

    def test_collate_then_transfer_to_gpu(self, simple_dataset):
        """Test collating on CPU then transferring to GPU."""
        items = [simple_dataset[i] for i in range(4)]
        batch = collate_fn_production(items)

        device = torch.device("cuda:0")

        # Transfer tensors to GPU
        latent_gpu = batch["latent"].to(device)
        assert latent_gpu.device.type == "cuda"

        crop_res_gpu = batch["crop_resolution"].to(device)
        assert crop_res_gpu.device.type == "cuda"


# ============================================================================
# GPU Tests - _build_multiresolution_dataloader_core
# ============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
class TestBuildMultiresolutionDataloaderCoreGPU:
    """GPU tests for _build_multiresolution_dataloader_core."""

    def test_dataloader_with_pin_memory(self, simple_dataset):
        """Test dataloader with pin_memory for faster GPU transfer."""

        dataloader, _ = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=simple_dataset,
            batch_size=4,
            dp_rank=0,
            dp_world_size=1,
            pin_memory=True,
            num_workers=0,
        )

        for batch in dataloader:
            # Transfer to GPU (should be faster with pinned memory)
            latent_gpu = batch["latent"].cuda(non_blocking=True)
            assert latent_gpu.is_cuda
            break

    def test_dataloader_batch_to_gpu(self, simple_dataset):
        """Test full batch transfer to GPU."""
        dataloader, _ = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=simple_dataset,
            batch_size=4,
            dp_rank=0,
            dp_world_size=1,
            num_workers=0,
        )

        device = torch.device("cuda:0")

        for batch in dataloader:
            # Transfer all tensors to GPU
            latent_gpu = batch["latent"].to(device)
            crop_res_gpu = batch["crop_resolution"].to(device)
            orig_res_gpu = batch["original_resolution"].to(device)
            crop_offset_gpu = batch["crop_offset"].to(device)

            assert latent_gpu.is_cuda
            assert crop_res_gpu.is_cuda
            assert orig_res_gpu.is_cuda
            assert crop_offset_gpu.is_cuda

            # Check embeddings if present
            if "clip_hidden" in batch:
                clip_hidden_gpu = batch["clip_hidden"].to(device)
                pooled_prompt_embeds_gpu = batch["pooled_prompt_embeds"].to(device)
                prompt_embeds_gpu = batch["prompt_embeds"].to(device)

                assert clip_hidden_gpu.is_cuda
                assert pooled_prompt_embeds_gpu.is_cuda
                assert prompt_embeds_gpu.is_cuda

            break

    def test_dataloader_gpu_memory_cleanup(self, simple_dataset):
        """Test GPU memory is properly cleaned up after iteration."""
        torch.cuda.empty_cache()
        initial_memory = torch.cuda.memory_allocated()

        dataloader, _ = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=simple_dataset,
            batch_size=4,
            dp_rank=0,
            dp_world_size=1,
            num_workers=0,
        )

        device = torch.device("cuda:0")

        # Process some batches
        for i, batch in enumerate(dataloader):
            latent_gpu = batch["latent"].to(device)
            del latent_gpu
            if i >= 2:
                break

        # Cleanup
        torch.cuda.empty_cache()
        final_memory = torch.cuda.memory_allocated()

        # Memory should be back to approximately initial level
        # (allowing some overhead for CUDA context)
        assert final_memory < initial_memory + 10 * 1024 * 1024  # 10MB tolerance

    def test_dataloader_multi_gpu_simulation(self, large_dataset):
        """Test dataloader configuration for multi-GPU training."""
        gpu_count = torch.cuda.device_count()

        # Create dataloaders for each GPU (simulated)
        dataloaders = []
        for rank in range(min(gpu_count, 2)):  # Use up to 2 GPUs for test
            dl, _ = _build_multiresolution_dataloader_core(
                collate_fn=collate_fn_production,
                dataset=large_dataset,
                batch_size=8,
                dp_rank=rank,
                dp_world_size=min(gpu_count, 2),
                num_workers=0,
            )
            dataloaders.append(dl)

        # Verify each dataloader produces batches
        for rank, dl in enumerate(dataloaders):
            batch_count = 0
            for batch in dl:
                assert batch["latent"] is not None
                batch_count += 1
                if batch_count >= 2:
                    break
            assert batch_count > 0

    def test_gpu_operations_on_batch(self, simple_dataset):
        """Test performing GPU operations on loaded batch."""
        dataloader, _ = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=simple_dataset,
            batch_size=4,
            dp_rank=0,
            dp_world_size=1,
            num_workers=0,
        )

        device = torch.device("cuda:0")

        for batch in dataloader:
            latent_gpu = batch["latent"].to(device)

            # Perform some operations
            latent_normalized = latent_gpu / latent_gpu.std()
            latent_mean = latent_gpu.mean(dim=(2, 3))

            assert latent_normalized.is_cuda
            assert latent_mean.is_cuda
            assert torch.isfinite(latent_normalized).all()
            assert torch.isfinite(latent_mean).all()

            break


# ============================================================================
# Integration Tests
# ============================================================================


class TestDataloaderIntegration:
    """Integration tests for full dataloader pipeline."""

    def test_full_epoch_iteration_cpu(self, simple_dataset):
        """Test iterating through a full epoch on CPU."""
        dataloader, sampler = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=simple_dataset,
            batch_size=4,
            dp_rank=0,
            dp_world_size=1,
            num_workers=0,
        )

        batch_count = 0
        for batch in dataloader:
            assert batch["latent"] is not None
            batch_count += 1

        assert batch_count == len(sampler)

    def test_multiple_epochs_cpu(self, simple_dataset):
        """Test iterating through multiple epochs."""
        dataloader, sampler = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=simple_dataset,
            batch_size=4,
            dp_rank=0,
            dp_world_size=1,
            num_workers=0,
        )

        for epoch in range(3):
            sampler.set_epoch(epoch)
            batch_count = 0
            for batch in dataloader:
                batch_count += 1
            assert batch_count > 0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
    def test_full_epoch_iteration_gpu(self, simple_dataset):
        """Test iterating through a full epoch with GPU transfer."""
        dataloader, sampler = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=simple_dataset,
            batch_size=4,
            dp_rank=0,
            dp_world_size=1,
            pin_memory=True,
            num_workers=0,
        )

        device = torch.device("cuda:0")
        batch_count = 0

        for batch in dataloader:
            latent_gpu = batch["latent"].to(device, non_blocking=True)
            assert latent_gpu.is_cuda
            batch_count += 1

        assert batch_count == len(sampler)

    def test_deterministic_across_ranks(self, large_dataset):
        """Test deterministic behavior across simulated distributed ranks."""
        world_size = 2
        seed = 42

        # Create samplers for two ranks
        sampler0 = SequentialBucketSampler(
            large_dataset,
            base_batch_size=8,
            num_replicas=world_size,
            rank=0,
            seed=seed,
        )

        sampler1 = SequentialBucketSampler(
            large_dataset,
            base_batch_size=8,
            num_replicas=world_size,
            rank=1,
            seed=seed,
        )

        # Same batch count
        assert len(sampler0) == len(sampler1)

        # Different actual samples
        batches0 = list(sampler0)
        batches1 = list(sampler1)

        all_indices0 = set(idx for batch in batches0 for idx in batch)
        all_indices1 = set(idx for batch in batches1 for idx in batch)

        # Combined should cover more of the dataset
        combined = all_indices0 | all_indices1
        assert len(combined) > len(all_indices0)

    def test_dataloader_returns_stateful_type(self, simple_dataset):
        """Test _build_multiresolution_dataloader_core returns StatefulDataLoader."""
        dataloader, _ = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=simple_dataset,
            batch_size=4,
            dp_rank=0,
            dp_world_size=1,
            num_workers=0,
        )

        assert isinstance(dataloader, StatefulDataLoader)

    def test_stateful_dataloader_state_dict(self, simple_dataset):
        """Test StatefulDataLoader.state_dict() includes sampler state."""
        dataloader, sampler = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=simple_dataset,
            batch_size=4,
            dp_rank=0,
            dp_world_size=1,
            num_workers=0,
            pin_memory=False,
        )

        # Iterate partway
        it = iter(dataloader)
        next(it)
        next(it)

        dl_state = dataloader.state_dict()

        # The StatefulDataLoader should have captured state
        assert isinstance(dl_state, dict)
        assert len(dl_state) > 0

    def test_stateful_dataloader_save_load_resume(self, large_dataset):
        """Test full save/load/resume cycle through StatefulDataLoader.

        Verifies that calling state_dict() on the dataloader and then
        load_state_dict() on a fresh dataloader produces the correct
        remaining batches.
        """
        batch_size = 8

        # Full epoch reference
        full_dl, full_sampler = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=large_dataset,
            batch_size=batch_size,
            dp_rank=0,
            dp_world_size=1,
            num_workers=0,
            pin_memory=False,
        )
        full_sampler.set_epoch(0)

        full_latents = []
        for batch in full_dl:
            full_latents.append(batch["latent"])

        total_batches = len(full_latents)
        assert total_batches > 4

        # Partial iteration + checkpoint
        partial_dl, partial_sampler = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=large_dataset,
            batch_size=batch_size,
            dp_rank=0,
            dp_world_size=1,
            num_workers=0,
            pin_memory=False,
        )
        partial_sampler.set_epoch(0)

        midpoint = total_batches // 2
        first_latents = []
        for i, batch in enumerate(partial_dl):
            first_latents.append(batch["latent"])
            if i + 1 >= midpoint:
                break

        dl_state = partial_dl.state_dict()

        # Resume from checkpoint
        resume_dl, resume_sampler = _build_multiresolution_dataloader_core(
            collate_fn=collate_fn_production,
            dataset=large_dataset,
            batch_size=batch_size,
            dp_rank=0,
            dp_world_size=1,
            num_workers=0,
            pin_memory=False,
        )
        resume_sampler.set_epoch(0)
        resume_dl.load_state_dict(dl_state)

        second_latents = []
        for batch in resume_dl:
            second_latents.append(batch["latent"])

        # first_half + second_half should cover the full epoch
        all_latents = first_latents + second_latents
        assert len(all_latents) == total_batches

        for i, (expected, actual) in enumerate(zip(full_latents, all_latents)):
            assert torch.equal(expected, actual), f"Batch {i} latents differ after resume"

    @pytest.mark.parametrize("k2", [pytest.param(0, marks=pytest.mark.cpu_only), 2])
    def test_stateful_dataloader_resume_twice_within_epoch(self, simple_dataset, k2: int) -> None:
        """Test two mid-epoch save/load cycles replay every batch exactly once."""

        def make_dataloader():
            dataloader, sampler = _build_multiresolution_dataloader_core(
                collate_fn=collate_fn_production,
                dataset=simple_dataset,
                batch_size=2,
                dp_rank=0,
                dp_world_size=1,
                num_workers=0,
                pin_memory=False,
            )
            sampler.set_epoch(0)
            return dataloader

        full_paths = [tuple(batch["image_path"]) for batch in make_dataloader()]
        k1 = 3
        assert len(full_paths) > k1 + k2

        seen = []
        run1 = make_dataloader()
        for batch in run1:
            seen.append(tuple(batch["image_path"]))
            if len(seen) == k1:
                break
        state = run1.state_dict()

        run2 = make_dataloader()
        run2.load_state_dict(state)
        if k2:
            seen.extend(tuple(batch["image_path"]) for batch in islice(run2, k2))
        state = run2.state_dict()

        run3 = make_dataloader()
        run3.load_state_dict(state)
        seen.extend(tuple(batch["image_path"]) for batch in run3)

        assert seen == full_paths


@pytest.mark.parametrize(
    "num_samples,batch_size,resolutions,dp_world_size,expected_sizes,repeated_indices",
    [
        (8, 16, [(256, 256)], 1, [8], []),
        (5, 4, [(256, 256)], 1, [4, 1], []),
        (6, 4, [(256, 256), (256, 512)], 1, [3, 3], []),
        (8, 16, [(256, 256)], 2, [4], []),
        (5, 4, [(256, 256)], 2, [3], [0]),
        (6, 4, [(256, 256), (256, 512)], 2, [2, 2], [0, 1]),
    ],
)
def test_validation_config_keeps_real_cache_bucket_tails(
    tmp_path, num_samples, batch_size, resolutions, dp_world_size, expected_sizes, repeated_indices
):
    MockCacheBuilder(tmp_path, num_samples=num_samples).build_cache(resolutions=resolutions)
    node = {
        "_target_": "nemo_automodel.components.datasets.diffusion.build_text_to_image_multiresolution_dataloader",
        "cache_dir": str(tmp_path),
        "shuffle": False,
        "num_workers": 0,
        "pin_memory": False,
    }
    cfg = RecipeConfig(ConfigNode({"data": {"dataloader": dict(node), "validation_dataloader": dict(node)}}))
    seen_indices = Counter()
    for rank in range(dp_world_size):
        built = cfg.diffusion_validation_dataloader.build(
            dp_rank=rank, dp_world_size=dp_world_size, batch_size=batch_size
        )

        batches = list(built.dataloader)

        assert [batch["image_latents"].shape[0] for batch in batches] == expected_sizes
        assert len(built.dataloader) == len(expected_sizes)
        assert built.drop_last is False
        seen_indices.update(index for indices in built.sampler for index in indices)

        training = cfg.diffusion_dataloader.build(dp_rank=rank, dp_world_size=dp_world_size, batch_size=batch_size)
        assert training.drop_last is True
        assert training.sampler.drop_last is True
        assert [batch["image_latents"].shape[0] for batch in training.dataloader] == [
            size for size in expected_sizes if size == batch_size
        ]

    assert seen_indices == Counter(range(num_samples)) + Counter(repeated_indices)


# ============================================================================
# CPU Tests - cache processor check
# ============================================================================


def _write_video_cache(cache_dir: Path, processor: str) -> None:
    """Write a one-sample video cache whose metadata.json records ``processor``."""
    path = cache_dir / "sample.meta"
    torch.save({"video_latents": torch.zeros(1, 1, 1, 2, 2), "text_embeddings": torch.zeros(1, 1, 2)}, path)
    (cache_dir / "rows.json").write_text(json.dumps([{"cache_file": str(path), "bucket_resolution": [16, 16]}]))
    (cache_dir / "metadata.json").write_text(json.dumps({"processor": processor, "shards": ["rows.json"]}))


def test_video_loader_rejects_cache_from_another_processor(tmp_path: Path) -> None:
    _write_video_cache(tmp_path, "ltx2")

    with pytest.raises(ValueError, match="--processor 'ltx2', but this config requires --processor 'ltx2.5'"):
        build_video_multiresolution_dataloader(
            cache_dir=str(tmp_path), model_type="ltx2", processor="ltx2.5", num_workers=0, pin_memory=False
        )


@pytest.mark.parametrize("processor", ["ltx2.5", None])
def test_video_loader_accepts_matching_or_unchecked_cache(tmp_path: Path, processor: str | None) -> None:
    _write_video_cache(tmp_path, "ltx2.5")
    config = TextToVideoDataloaderConfig(
        cache_dir=str(tmp_path), model_type="ltx2", processor=processor, num_workers=0, pin_memory=False
    )

    assert len(config.build(dp_rank=0, dp_world_size=1, batch_size=1).dataloader.dataset) == 1


@pytest.mark.parametrize(
    ("recipe_name", "own", "other"),
    [
        ("ltx2_5_t2v_flow", "ltx2.5", "ltx2"),
        ("ltx2_5_t2v_flow_lora", "ltx2.5", "ltx2"),
        ("ltx2_3_t2v_flow", "ltx2", "ltx2.5"),
        ("ltx2_3_t2v_flow_lora", "ltx2", "ltx2.5"),
    ],
)
def test_ltx2_recipes_accept_only_their_own_cache(tmp_path: Path, recipe_name: str, own: str, other: str) -> None:
    # LTX-2.3 and LTX-2.5 caches share model_type and tensor shapes; only the recorded processor differs.
    import yaml

    recipe = Path(__file__).resolve().parents[4] / "examples/diffusion/finetune" / f"{recipe_name}.yaml"
    node = yaml.safe_load(recipe.read_text())["data"]["dataloader"]

    def build(processor: str):
        cache_dir = tmp_path / processor
        cache_dir.mkdir()
        _write_video_cache(cache_dir, processor)
        loader = {**node, "cache_dir": str(cache_dir), "num_workers": 0, "pin_memory": False}
        return RecipeConfig(ConfigNode({"data": {"dataloader": loader}})).diffusion_dataloader.build(
            dp_rank=0, dp_world_size=1, batch_size=1
        )

    assert len(build(own).dataloader.dataset) == 1
    with pytest.raises(ValueError, match=re.escape(f"requires --processor '{own}'")):
        build(other)
