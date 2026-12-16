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
from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import Any, TypeAlias, TypedDict

from torch.utils.data import Dataset

from .multi_tier_bucketing import MultiTierBucketCalculator

logger = logging.getLogger(__name__)

_JsonScalar: TypeAlias = int | float | str | bool | None
_ResolutionKey: TypeAlias = tuple[int, int, *tuple[_JsonScalar, ...]]
_BucketKey: TypeAlias = tuple[str, _ResolutionKey]


class _BucketGroup(TypedDict):
    indices: list[int]
    aspect_name: str
    aspect_ratio: float
    resolution: tuple[int, int]
    pixels: int


class BucketInfo(TypedDict):
    """Counts for the dataset and each bucket."""

    total_buckets: int
    buckets: dict[str, int]


class BaseMultiresolutionDataset(Dataset[dict[str, Any]], ABC):
    """Abstract base class for multiresolution datasets with bucket-based sampling."""

    bucket_groups: dict[Hashable, _BucketGroup]
    sorted_bucket_keys: Sequence[Hashable]

    def __init__(self, cache_dir: str, quantization: int = 64) -> None:
        """
        Args:
            cache_dir: Directory containing preprocessed cache (metadata.json + shards)
            quantization: Resolution quantization factor (64 for images, 8 for video)
        """
        self.cache_dir = Path(cache_dir)

        # Load metadata
        self.metadata = self._load_metadata()

        logger.info(f"Loaded dataset with {len(self.metadata)} samples")

        # Group by bucket
        self._group_by_bucket()

        # Initialize bucket calculator for dynamic batch sizes
        self.calculator = MultiTierBucketCalculator(quantization=quantization)

    def _load_metadata(self) -> list[dict[str, Any]]:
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

        shards = data["shards"]
        if not isinstance(shards, list):
            raise ValueError(f"Invalid metadata format in {metadata_file}. Expected 'shards' to be a list.")

        # Load all shard files
        metadata: list[dict[str, Any]] = []
        resolution_key: str | None = None
        for shard_name in shards:
            if not isinstance(shard_name, str):
                raise ValueError(
                    f"Invalid metadata format in {metadata_file}. Expected each shard name in 'shards' to be a string."
                )
            shard_path = self.cache_dir / shard_name
            with open(shard_path, "r") as f:
                shard_data = json.load(f)

            if not isinstance(shard_data, list):
                raise ValueError(f"Invalid shard format in {shard_path}. Expected a list of records.")

            for record_idx, record in enumerate(shard_data):
                if not isinstance(record, dict):
                    raise ValueError(f"Invalid record {record_idx} in {shard_path}: expected a dict.")
                if resolution_key is None:
                    resolution_key = "bucket_resolution" if "bucket_resolution" in record else "crop_resolution"
                resolution = record.get(resolution_key)
                if not isinstance(resolution, list) or len(resolution) < 2:
                    raise ValueError(
                        f"Invalid record {record_idx} in {shard_path}: "
                        f"'{resolution_key}' must be a list with at least 2 entries."
                    )
                metadata.append(record)

        if not metadata:
            raise ValueError(f"No metadata records loaded from {metadata_file}.")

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
        """Group samples by bucket (aspect_ratio + resolution)."""
        bucket_groups: dict[Hashable, _BucketGroup] = {}

        # Support both bucket_resolution (video) and crop_resolution (image) keys
        resolution_key = "bucket_resolution" if "bucket_resolution" in self.metadata[0] else "crop_resolution"

        for idx, item in enumerate(self.metadata):
            aspect_ratio: float = item.get("aspect_ratio", 1.0)
            aspect_name = self._aspect_ratio_to_name(aspect_ratio)
            raw_resolution: list[Any] = item[resolution_key]
            width: int = raw_resolution[0]
            height: int = raw_resolution[1]
            spatial_resolution: tuple[int, int] = (width, height)
            tail: tuple[_JsonScalar, ...] = tuple(raw_resolution[2:])
            resolution: _ResolutionKey = (width, height, *tail)
            bucket_key: _BucketKey = (aspect_name, resolution)

            if bucket_key not in bucket_groups:
                group: _BucketGroup = {
                    "indices": [],
                    "aspect_name": aspect_name,
                    "aspect_ratio": aspect_ratio,
                    "resolution": spatial_resolution,
                    "pixels": width * height,
                }
                bucket_groups[bucket_key] = group

            bucket_groups[bucket_key]["indices"].append(idx)

        # Sort buckets by resolution (low to high for optimal memory usage)
        sorted_bucket_keys = sorted(bucket_groups, key=lambda k: bucket_groups[k]["pixels"])

        self.bucket_groups = bucket_groups
        self.sorted_bucket_keys = sorted_bucket_keys

        logger.info(f"\nDataset organized into {len(bucket_groups)} buckets:")
        for key in sorted_bucket_keys:
            bucket = bucket_groups[key]
            aspect_name, resolution = bucket["aspect_name"], bucket["resolution"]
            logger.info(
                f"  {aspect_name:6s} {resolution[0]:4d}x{resolution[1]:4d}: {len(bucket['indices']):5d} samples"
            )

    def get_bucket_info(self) -> BucketInfo:
        """Get bucket organization information."""
        buckets: dict[str, int] = {}
        for group in self.bucket_groups.values():
            width, height = group["resolution"]
            buckets[f"{group['aspect_name']}/{width}x{height}"] = len(group["indices"])
        return {"total_buckets": len(self.bucket_groups), "buckets": buckets}

    def __len__(self) -> int:
        return len(self.metadata)

    # Keep `idx` for subclass keyword compatibility; torch's Dataset names the parameter `index`.
    @abstractmethod
    def __getitem__(self, idx: int) -> dict[str, Any]:  # ty: ignore[invalid-method-override]
        """Load a single sample. Subclasses must implement."""
        ...
