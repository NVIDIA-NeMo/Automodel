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

"""Native FineWeb binary stream configuration for the modded-nanogpt Track 3 recipe."""

from dataclasses import dataclass

from nemo_automodel.components.datasets.llm.track3 import Track3Loader
from nemo_automodel.components.datasets.loader import DataloaderConfig, StreamDatasetConfig, TextStreamBuildContext


@dataclass
class Track3DataloaderConfig(DataloaderConfig):
    """The Track 3 binary stream supplies complete, unpacked microbatches."""

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_config, Track3DatasetConfig):
            raise TypeError("Track3DataloaderConfig requires Track3DatasetConfig")


@dataclass
class Track3DatasetConfig(StreamDatasetConfig[TextStreamBuildContext, Track3Loader]):
    """Build the rank-local portion of the fixed, ordered FineWeb token stream."""

    data_dir: str

    @property
    def dataloader_config_type(self) -> type[Track3DataloaderConfig]:
        """Return the compatible native stream adapter."""
        return Track3DataloaderConfig

    def build(self, *, context: TextStreamBuildContext) -> Track3Loader:
        """Resolve rank, microbatch size and run length from the native recipe."""
        schedule = context.training_schedule
        if schedule is None or schedule.max_steps is None:
            raise ValueError("Track 3 requires a finite step_scheduler.max_steps")
        if context.batch_size != 64 or schedule.global_batch_size != 512 or schedule.local_batch_size != 64:
            raise ValueError("Track 3 requires 512 sequences per global batch and 64 per microbatch")
        return Track3Loader(
            data_dir=self.data_dir,
            split="train" if context.is_training else "val",
            rank=context.dp_rank,
            world_size=context.dp_world_size,
            steps=schedule.max_steps if context.is_training else 20,
        )
