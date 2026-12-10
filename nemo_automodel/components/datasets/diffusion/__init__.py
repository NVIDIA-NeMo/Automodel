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

"""Diffusion model datasets and dataloaders."""

import importlib
from types import FunctionType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base_dataset import BaseMultiresolutionDataset as BaseMultiresolutionDataset
    from .collate_fns import (
        build_text_to_image_multiresolution_dataloader as build_text_to_image_multiresolution_dataloader,
    )
    from .collate_fns import build_video_multiresolution_dataloader as build_video_multiresolution_dataloader
    from .collate_fns import collate_fn_production as collate_fn_production
    from .collate_fns import collate_fn_text_to_image as collate_fn_text_to_image
    from .collate_fns import collate_fn_video as collate_fn_video
    from .meta_files_dataset import MetaFilesDataset as MetaFilesDataset
    from .meta_files_dataset import build_dataloader as build_dataloader
    from .mock_dataloader import build_mock_dataloader as build_mock_dataloader
    from .multi_tier_bucketing import MultiTierBucketCalculator as MultiTierBucketCalculator
    from .sampler import SequentialBucketSampler as SequentialBucketSampler
    from .text_to_image_dataset import TextToImageDataset as TextToImageDataset
    from .text_to_video_dataset import VIDEO_OPTIONAL_FIELDS as VIDEO_OPTIONAL_FIELDS
    from .text_to_video_dataset import TextToVideoDataset as TextToVideoDataset

_LazyExport = type | FunctionType | tuple[str, ...]

_LAZY_ATTRS = {
    # Dataset classes
    "BaseMultiresolutionDataset": (".base_dataset", "BaseMultiresolutionDataset"),
    "TextToImageDataset": (".text_to_image_dataset", "TextToImageDataset"),
    "TextToVideoDataset": (".text_to_video_dataset", "TextToVideoDataset"),
    "MetaFilesDataset": (".meta_files_dataset", "MetaFilesDataset"),
    # Utilities
    "MultiTierBucketCalculator": (".multi_tier_bucketing", "MultiTierBucketCalculator"),
    "SequentialBucketSampler": (".sampler", "SequentialBucketSampler"),
    "VIDEO_OPTIONAL_FIELDS": (".text_to_video_dataset", "VIDEO_OPTIONAL_FIELDS"),
    # Collate functions
    "collate_fn_text_to_image": (".collate_fns", "collate_fn_text_to_image"),
    "collate_fn_video": (".collate_fns", "collate_fn_video"),
    "collate_fn_production": (".collate_fns", "collate_fn_production"),
    # Dataloader builders
    "build_text_to_image_multiresolution_dataloader": (
        ".collate_fns",
        "build_text_to_image_multiresolution_dataloader",
    ),
    "build_video_multiresolution_dataloader": (".collate_fns", "build_video_multiresolution_dataloader"),
    # Legacy (non-multiresolution)
    "build_dataloader": (".meta_files_dataset", "build_dataloader"),
    # Mock/test
    "build_mock_dataloader": (".mock_dataloader", "build_mock_dataloader"),
}

__all__ = sorted(_LAZY_ATTRS.keys())


def __getattr__(name: str) -> _LazyExport:
    """Resolve and cache a dataset class, function, or tuple of optional video fields."""
    if name in _LAZY_ATTRS:
        module_path, attr_name = _LAZY_ATTRS[name]
        module = importlib.import_module(module_path, __name__)
        attr: _LazyExport = getattr(module, attr_name)
        globals()[name] = attr
        return attr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List the public names without loading the modules that define them."""
    return sorted(__all__)
