# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Frame sampling adapted from Hugging Face Transformers (Apache-2.0).
# Copyright 2026 the HuggingFace Team. All rights reserved.
# https://github.com/huggingface/transformers/blob/db29288bb61f29535a855fa8611cf7c6d4b2c74e/src/transformers/models/muse_glimmer/video_processing_muse_glimmer.py

"""Video sampling for the Glimmer 1.5 recipes on the supported Transformers release."""

from collections.abc import Sequence

import torch
from transformers import MuseGlimmerVideoProcessor
from transformers.video_utils import VideoMetadata

# BaseVideoProcessor binds the remaining resize, normalization and output options to the frame sampler.
_VideoOption = bool | int | float | str | Sequence[float] | dict[str, int] | None


class MuseGlimmer15VideoProcessor(MuseGlimmerVideoProcessor):
    """Use complete temporal groups and FP64 frame indices for Glimmer 1.5."""

    def sample_frames(
        self,
        metadata: VideoMetadata,
        temporal_patch_size: int | None = None,
        num_frames: int | None = None,
        fps: int | float | None = None,
        **kwargs: _VideoOption,
    ) -> torch.Tensor:
        """Choose uniformly spaced frames, repeating a short clip to fill one temporal patch.

        Args:
            metadata: Clip length and source frame rate. Missing FPS defaults to 24 for timestamps.
            temporal_patch_size: Frames per encoder temporal patch.
            num_frames: Cap on the requested frame count.
            fps: Requested sampling rate.
            **kwargs: Preprocessing options forwarded by Transformers and unused during frame selection.

        Returns:
            Integer indices of shape [sampled_frames] in temporal order.
        """
        if metadata.fps is None:
            metadata.fps = 24
        group = self.temporal_patch_size if temporal_patch_size is None else temporal_patch_size
        limit = self.num_frames if num_frames is None else num_frames
        rate = self.fps if fps is None else fps
        total = metadata.total_num_frames
        requested = min(total, limit, int(total * rate / metadata.fps))
        count = max(1, requested // group) * group
        return torch.linspace(0, total - 1, count, dtype=torch.float64).long()
