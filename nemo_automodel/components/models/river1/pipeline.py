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

"""Pipeline transport for River1 residual streams and Engram token IDs."""

import torch
from torch import nn

from nemo_automodel.components.models.common.lm_head import LMHead

from .config import River1Config


class River1PipelineMixin:
    """Run a contiguous partition of River1 using the native pipeline schedule."""

    config: River1Config
    model: nn.Module
    lm_head: LMHead | None
    _pp_keep_self_forward = True
    _pp_return_hidden_states_supported = True
    _pp_return_hidden_states = False

    def customize_pipeline_stage_modules(
        self, module_names_per_stage: list[list[str]], *, layers_prefix: str, text_model: nn.Module | None = None
    ) -> list[list[str]]:
        """Keep the framework's layer ranges and place the input and output blocks."""
        stages = [list(names) for names in module_names_per_stage]
        stages[0].append(f"{layers_prefix}embed")
        stages[-1].remove(f"{layers_prefix}norm")
        stages[-1].append(f"{layers_prefix}final")
        return stages

    def get_pipeline_stage_metas(
        self, *, is_first: bool, microbatch_size: int, seq_len: int, dtype: torch.dtype
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Describe activations [B,S,N,H] and int64 token metadata [B,S,3]."""
        shape = (microbatch_size, seq_len)
        payload = (
            torch.empty(*shape, self.config.mhc_streams, self.config.hidden_size, dtype=dtype, device="meta"),
            torch.empty(*shape, 3, dtype=torch.long, device="meta"),
        )
        inputs = (torch.empty(*shape, dtype=torch.long, device="meta"),) if is_first else payload
        if self.lm_head is None:
            return inputs, payload
        width = self.config.hidden_size if self._pp_return_hidden_states else self.config.vocab_size
        output_dtype = dtype if self._pp_return_hidden_states else (self.lm_head.logits_dtype or dtype)
        return inputs, (torch.empty(*shape, width, dtype=output_dtype, device="meta"),)
