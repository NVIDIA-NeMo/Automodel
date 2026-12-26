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

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch

from .base_dataset import BaseMultiresolutionDataset

VIDEO_OPTIONAL_FIELDS = (
    "text_mask",
    "text_embeddings_2",
    "text_mask_2",
    "image_embeds",
    # LTX-2 dual-stream cache keys: audio latents [1, 8, L, 16] and the
    # audio-stream text conditioning [1, T, D_a]. L follows the clip's
    # num_frames, and the dataset buckets samples by num_frames, so torch.cat
    # collation in collate_optional_video_fields stays valid.
    "audio_latents",
    "audio_text_embeddings",
)


def load_optional_video_fields(data: dict, device: str = "cpu") -> dict:
    """Extract optional model-specific fields, moving to device."""
    result = {}
    for key in VIDEO_OPTIONAL_FIELDS:
        if key in data and data[key] is not None:
            result[key] = data[key].to(device)
    return result


def collate_optional_video_fields(batch: List[Dict], result: dict) -> None:
    """Concatenate optional video fields present in batch into result dict."""
    if not batch:
        return
    for key in VIDEO_OPTIONAL_FIELDS:
        if key in batch[0]:
            result[key] = torch.cat([item[key] for item in batch], dim=0)


@dataclass
class TextToVideoDatasetConfig:
    """Construction-time configuration for :class:`TextToVideoDataset`."""

    cache_dir: str
    """Directory containing preprocessed cache (metadata.json + shards + WxH/*.meta)."""
    model_type: str = "wan"
    """Model type for model-specific fields (e.g. 'wan', 'hunyuan')."""
    device: str = "cpu"
    """Device to load tensors to."""
    bucket_by_num_frames: bool = True
    """Give each clip length its own bucket (False: one bucket per resolution)."""
    processor: str | None = None
    """``--processor`` the cache must have been preprocessed with, as metadata.json records it. None skips the check."""

    def build(self) -> "TextToVideoDataset":
        """Build a :class:`TextToVideoDataset` from this :class:`TextToVideoDatasetConfig`."""
        return TextToVideoDataset(
            cache_dir=self.cache_dir,
            model_type=self.model_type,
            device=self.device,
            bucket_by_num_frames=self.bucket_by_num_frames,
            processor=self.processor,
        )


class TextToVideoDataset(BaseMultiresolutionDataset):
    """Text-to-Video dataset with multiresolution bucket organization.

    Loads preprocessed .meta files organized by resolution bucket.
    Compatible with SequentialBucketSampler for multiresolution training.
    """

    def __init__(
        self,
        cache_dir: str,
        model_type: str = "wan",
        device: str = "cpu",
        bucket_by_num_frames: bool = True,
        *,
        processor: str | None = None,
    ):
        """
        Args:
            cache_dir: Directory containing preprocessed cache (metadata.json + shards + WxH/*.meta)
            model_type: Model type for model-specific fields ("wan", "hunyuan", etc.)
            device: Device to load tensors to
            bucket_by_num_frames: Give each ``num_frames`` value its own bucket (False: one bucket per resolution)
            processor: ``--processor`` the cache must have been preprocessed with, as metadata.json
                records it. Caches of related models can share ``model_type`` and tensor shapes
                (LTX-2.3's ``ltx2`` and LTX-2.5's ``ltx2.5``), so nothing else catches the wrong one.
                None skips the check.

        Raises:
            ValueError: If ``processor`` is set and metadata.json records a different one.
        """
        self.model_type = model_type
        self.device = device
        super().__init__(cache_dir, quantization=8, bucket_by_num_frames=bucket_by_num_frames)
        if processor is not None:
            with open(self.cache_dir / "metadata.json") as f:
                found = json.load(f).get("processor")
            if found != processor:
                raise ValueError(
                    f"{self.cache_dir} was preprocessed with --processor {found!r}, but this config requires "
                    f"--processor {processor!r}. Preprocess the videos again with --processor {processor} "
                    "and a different --output_dir."
                )

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Load a single video sample from its .meta file."""
        item = self.metadata[idx]
        cache_file = Path(item["cache_file"])

        with open(cache_file, "rb") as f:
            data = torch.load(f, weights_only=True)

        video_latents = data["video_latents"].to(self.device)
        text_embeddings = data["text_embeddings"].to(self.device)

        output = {
            "video_latents": video_latents,
            "text_embeddings": text_embeddings,
            "bucket_resolution": torch.tensor(item["bucket_resolution"]),
            "aspect_ratio": item.get("aspect_ratio", 1.0),
        }

        # Model-specific optional fields
        output.update(load_optional_video_fields(data, self.device))

        return output
