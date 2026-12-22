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

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, TypedDict

from torch.utils.data import Dataset

from .multi_tier_bucketing import MultiTierBucketCalculator

logger = logging.getLogger(__name__)


class _BucketGroup(TypedDict):
    indices: list[int]
    aspect_name: str
    aspect_ratio: float
    resolution: tuple[int, int]
    num_frames: int | None
    pixels: int


class BaseMultiresolutionDataset(Dataset, ABC):
    """Abstract base class for multiresolution datasets with bucket-based sampling."""

    def __init__(self, cache_dir: str, quantization: int = 64, bucket_by_num_frames: bool = True):
        """
        Args:
            cache_dir: Directory containing preprocessed cache (metadata.json + shards)
            quantization: Resolution quantization factor (64 for images, 8 for video)
            bucket_by_num_frames: Give each ``num_frames`` value its own bucket. False keeps one bucket per
                resolution, which is enough when every batch holds a single sample.
        """
        self.cache_dir = Path(cache_dir)
        self.bucket_by_num_frames = bucket_by_num_frames

        # Load metadata
        self.metadata = self._load_metadata()

        logger.info(f"Loaded dataset with {len(self.metadata)} samples")

        # Group by bucket
        self._group_by_bucket()

        # Initialize bucket calculator for dynamic batch sizes
        self.calculator = MultiTierBucketCalculator(quantization=quantization)

    def _load_metadata(self) -> List[Dict]:
        """Load metadata from cache directory.

        Expects metadata.json with "shards" key referencing shard files.
        """
        metadata_file = self.cache_dir / "metadata.json"

        if not metadata_file.exists():
            raise FileNotFoundError(f"No metadata.json found in {self.cache_dir}")

        with open(metadata_file, "r") as f:
            data = json.load(f)

        if not isinstance(data, dict) or "shards" not in data:
            raise ValueError(f"Invalid metadata format in {metadata_file}. Expected dict with 'shards' key.")

        # Load all shard files
        metadata = []
        for shard_name in data["shards"]:
            shard_path = self.cache_dir / shard_name
            with open(shard_path, "r") as f:
                shard_data = json.load(f)
                metadata.extend(shard_data)

        return metadata

    def _aspect_ratio_to_name(self, aspect_ratio: float) -> str:
        """Convert aspect ratio to a descriptive name."""
        if aspect_ratio < 0.85:
            return "tall"
        elif aspect_ratio > 1.18:
            return "wide"
        else:
            return "square"

    def _group_by_bucket(self) -> None:
        """Group samples by bucket (aspect_ratio + resolution + num_frames).

        Video samples with different frame counts get separate buckets, because their latents cannot be
        concatenated into one batch. Samples without a ``num_frames`` entry (images, older caches) share a
        single temporal bucket per resolution, keyed with ``num_frames=None``.
        """
        self.bucket_groups = {}

        # Support both bucket_resolution (video) and crop_resolution (image) keys
        resolution_key = "bucket_resolution" if "bucket_resolution" in self.metadata[0] else "crop_resolution"

        for idx, item in enumerate(self.metadata):
            aspect_ratio = item.get("aspect_ratio", 1.0)
            aspect_name = self._aspect_ratio_to_name(aspect_ratio)
            resolution = tuple(item[resolution_key])
            num_frames = item.get("num_frames") if self.bucket_by_num_frames else None
            if num_frames is not None:
                num_frames = int(num_frames)
            bucket_key = (aspect_name, resolution, num_frames)

            if bucket_key not in self.bucket_groups:
                group: _BucketGroup = {
                    "indices": [],
                    "aspect_name": aspect_name,
                    "aspect_ratio": aspect_ratio,
                    "resolution": resolution,
                    "num_frames": num_frames,
                    "pixels": resolution[0] * resolution[1],
                }
                self.bucket_groups[bucket_key] = group

            self.bucket_groups[bucket_key]["indices"].append(idx)

        # Sort buckets by size (low to high for optimal memory usage): pixels times frames, so a longer clip at the
        # same resolution comes later. Buckets without num_frames count as one frame, which keeps the image order.
        self.sorted_bucket_keys = sorted(self.bucket_groups.keys(), key=self._bucket_sort_key)

        logger.info(f"\nDataset organized into {len(self.bucket_groups)} buckets:")
        for key in self.sorted_bucket_keys:
            bucket = self.bucket_groups[key]
            logger.info(f"  {self._bucket_label(key)}: {len(bucket['indices']):5d} samples")

    def _bucket_sort_key(self, key: tuple[str, tuple[int, int], int | None]) -> int:
        """Return the sort key of a bucket: its pixel count times its frame count."""
        bucket = self.bucket_groups[key]
        frames = bucket["num_frames"] if bucket["num_frames"] is not None else 1
        return bucket["pixels"] * frames

    @staticmethod
    def _bucket_label(key: tuple[str, tuple[int, int], int | None]) -> str:
        """Return a readable bucket name such as ``wide/832x480`` or ``wide/832x480/33f``."""
        aspect_name, resolution, num_frames = key
        label = f"{aspect_name}/{resolution[0]}x{resolution[1]}"
        if num_frames is not None:
            label += f"/{num_frames}f"
        return label

    def get_bucket_info(self) -> Dict:
        """Get bucket organization information."""
        return {
            "total_buckets": len(self.bucket_groups),
            "buckets": {self._bucket_label(k): len(v["indices"]) for k, v in self.bucket_groups.items()},
        }

    def __len__(self) -> int:
        return len(self.metadata)

    @abstractmethod
    def __getitem__(self, idx: int) -> Dict:
        """Load a single sample. Subclasses must implement."""
        ...
