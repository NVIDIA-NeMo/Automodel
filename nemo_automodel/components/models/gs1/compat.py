# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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


"""Runtime patches that let the pinned GS1 checkpoint code run on the installed Transformers."""

from __future__ import annotations

import torch
from transformers.configuration_utils import PreTrainedConfig


def ensure_gs1_transformers_compat() -> None:
    """Keep the pinned GS1 code compatible with Transformers' cache API."""
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5 import modeling_qwen3_5

    gated_delta_net = modeling_qwen3_5.Qwen3_5GatedDeltaNet
    if not hasattr(gated_delta_net, "causal_conv1d_fn"):

        def causal_conv1d_compat(
            *, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, activation: str | None
        ) -> torch.Tensor:
            # Positional, as in Transformers' own call: with the causal-conv1d package installed, the kernel wrapper
            # drops keywords the package does not name, and the package calls its input `x`, not `hidden_states`.
            return modeling_qwen3_5.causal_conv1d_fn(x, weight, bias, activation=activation)

        gated_delta_net.causal_conv1d_fn = staticmethod(causal_conv1d_compat)
    if not hasattr(gated_delta_net, "chunk_gated_delta_rule"):
        gated_delta_net.chunk_gated_delta_rule = staticmethod(modeling_qwen3_5.torch_chunk_gated_delta_rule)

    cache_class = getattr(modeling_qwen3_5, "Qwen3_5DynamicCache", None)
    if cache_class is None or not hasattr(cache_class, "conv_states"):

        class Qwen3_5DynamicCache(DynamicCache):
            def __init__(self, config: PreTrainedConfig) -> None:
                super().__init__(config=config)

            @property
            def conv_states(self) -> dict[int, torch.Tensor | None]:
                return {
                    index: self.get_conv_state(index)
                    for index, layer in enumerate(self.layers)
                    if hasattr(layer, "conv_states")
                }

            @property
            def recurrent_states(self) -> dict[int, torch.Tensor | None]:
                return {
                    index: self.get_recurrent_state(index)
                    for index, layer in enumerate(self.layers)
                    if hasattr(layer, "recurrent_states")
                }

        modeling_qwen3_5.Qwen3_5DynamicCache = Qwen3_5DynamicCache
    rotary = modeling_qwen3_5.Qwen3_5TextRotaryEmbedding
    if not getattr(rotary.forward, "_gs1_position_ids_compat", False):
        rotary_forward = rotary.forward

        def rotary_compat(self, x, position_ids):
            if position_ids.ndim == 2:
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
            return rotary_forward(self, x, position_ids)

        rotary_compat._gs1_position_ids_compat = True
        rotary.forward = rotary_compat
