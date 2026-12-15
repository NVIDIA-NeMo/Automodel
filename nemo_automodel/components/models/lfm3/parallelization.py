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

"""Activation-checkpointing policy of LFM3."""

from torch import nn

from nemo_automodel.components.distributed import ModelParallelizer


class Lfm3ModelParallelizer(ModelParallelizer):
    """Checkpoint whole decoder layers, which recomputes the convolution layers in backward as well."""

    def _use_full_layer_activation_checkpointing(self, model: nn.Module) -> bool:
        """A decoder layer takes all its inputs as arguments and the model builds no cache in training."""
        del model
        return True


PARALLELIZER = Lfm3ModelParallelizer()

__all__ = ["PARALLELIZER"]
