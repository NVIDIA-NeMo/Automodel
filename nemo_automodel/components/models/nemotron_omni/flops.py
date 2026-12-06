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

"""Model FLOPs of a text batch of a Nemotron vision-language model."""

from __future__ import annotations

from typing import Protocol

from transformers import NemotronHConfig

from nemo_automodel.components.utils.flops_utils import nemotronh_flops


class _VisionLanguageConfig(Protocol):
    """``NemotronOmniConfig``, or the config class a checkpoint brings; both keep the language model here."""

    llm_config: NemotronHConfig


def model_flops(config: _VisionLanguageConfig, gbs: int = 1, seq_len: int | None = None) -> float:
    """Model FLOPs of a text batch: the backbone of the language model.

    The vision and sound encoders do not run on a batch without media and are not counted. An MTP head is not
    counted, as for the language model on its own.

    Args:
        config: Config of the vision-language model.
        gbs: Sequences in the global batch.
        seq_len: Tokens per sequence; ``max_position_embeddings`` of the language model when omitted.

    Returns:
        FLOPs of the forward and backward pass of one step.
    """
    return nemotronh_flops(config.llm_config, gbs, seq_len)
