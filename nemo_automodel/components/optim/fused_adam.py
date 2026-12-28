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

"""AutoModel checkpoint serialization for Transformer Engine FusedAdam."""

from typing import Any

import torch
from torch.distributed.tensor import DTensor

from nemo_automodel.shared.import_utils import safe_import_from

_, TEFusedAdam = safe_import_from("transformer_engine.pytorch.optimizers", "FusedAdam")


class FusedAdam(TEFusedAdam):
    """TE FusedAdam with BF16 moments saved in their training dtype."""

    def state_dict(self) -> dict[str, Any]:
        """Pack unscaled moments as stored and decode only TE's scaled state formats."""
        if torch.bfloat16 not in (self.exp_avg_dtype, self.exp_avg_sq_dtype):
            return super().state_dict()

        # TE stores its BF16 moments and INT16 master remainders as ready-to-save
        # tensors, including their DTensor placements.
        packed = torch.optim.Optimizer.state_dict(self)
        scaled = {name for name, dtype in self.name_to_dtype_map.items() if dtype in (torch.float16, torch.uint8)}
        if not scaled:
            return packed

        for group, saved_group in zip(self.param_groups, packed["param_groups"], strict=True):
            for param, index in zip(group["params"], saved_group["params"], strict=True):
                state = packed["state"].get(index, {})
                if fields := scaled.intersection(state):
                    # PyTorch's packed state still references the live optimizer buffers.
                    saved = packed["state"][index] = state.copy()
                    for name in fields:
                        value = self.get_unscaled_state(param, name)
                        if isinstance(param, DTensor):
                            value = DTensor.from_local(
                                value, param.device_mesh, param.placements, shape=param.shape, stride=param.stride()
                            )
                        saved[name] = value
        return packed
