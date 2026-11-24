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

"""Model-owned FSDP2 and activation-checkpointing plan for Dory.

Dory's blocks hold a single mixer (attention or MLP) plus the nGPT SLERP update, so the default submodule
checkpointing, which looks for ``self_attn`` / ``mlp`` / norm children, finds nothing to wrap. This plan checkpoints
whole blocks instead: a block saves only its input, and a recurrent block saves one input per loop.

Blocks listed in the model's ``fsdp_root_layers`` stay in the root FSDP unit instead of getting their own units.
The root unit gathers them once per step and keeps them unsharded through forward, recompute and backward. This is
required when data-parallel ranks run different numbers of recurrent loops (per-block units would issue mismatched
collectives), and it saves the per-loop all-gathers of the recurrent block otherwise.
"""

from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy, OffloadPolicy

from nemo_automodel.components.distributed.parallelizer import ModelParallelizer


class DoryModelParallelizer(ModelParallelizer):
    """FSDP2 plan with whole-block activation checkpointing and optional root-owned blocks."""

    def _use_full_layer_activation_checkpointing(self, model: nn.Module) -> bool:
        return True

    def _apply_fsdp_sharding(
        self,
        module: nn.Module,
        mesh: DeviceMesh,
        mp_policy: MixedPrecisionPolicy | None,
        offload_policy: OffloadPolicy | None = None,
        enable_fsdp2_prefetch: bool = True,
        fsdp2_backward_prefetch_depth: int = 2,
        fsdp2_forward_prefetch_depth: int = 1,
        reshard_after_forward: bool | None = None,
        **kwargs,
    ) -> None:
        backbone = getattr(module, "backbone", None)
        root_layers = frozenset(getattr(module, "fsdp_root_layers", None) or ())
        pp = "pp" in (mesh.mesh_dim_names or ()) and mesh["pp"].size() > 1
        if not root_layers or backbone is None or pp:
            return super()._apply_fsdp_sharding(
                module,
                mesh,
                mp_policy,
                offload_policy,
                enable_fsdp2_prefetch,
                fsdp2_backward_prefetch_depth,
                fsdp2_forward_prefetch_depth,
                reshard_after_forward,
                **kwargs,
            )
        units = [layer for layer in backbone.layers if layer.layer_idx not in root_layers]
        for i, layer in enumerate(units):
            self._fully_shard_module(
                layer,
                mesh=mesh,
                mp_policy=mp_policy,
                reshard_after_forward=(
                    reshard_after_forward if reshard_after_forward is not None else i < len(units) - 1
                ),
                offload_policy=offload_policy,
            )
        if not enable_fsdp2_prefetch or reshard_after_forward is False:
            return
        for i, unit in enumerate(units):
            forward = units[i + 1 : i + 1 + fsdp2_forward_prefetch_depth]
            backward = units[max(0, i - fsdp2_backward_prefetch_depth) : i][::-1]
            if forward:
                unit.set_modules_to_forward_prefetch(forward)
            if backward:
                unit.set_modules_to_backward_prefetch(backward)


PARALLELIZER = DoryModelParallelizer()

__all__ = ["DoryModelParallelizer", "PARALLELIZER"]
