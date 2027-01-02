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

"""River-1 FSDP policies for owner-sharded Engram tables and FP32 computation."""

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, OffloadPolicy, fully_shard
from torch.distributed.tensor import DTensor

from nemo_automodel.components.distributed import ModelParallelizer
from nemo_automodel.components.distributed.config import FSDP2Config
from nemo_automodel.components.distributed.mesh import MeshAxisName, MeshContext
from nemo_automodel.components.distributed.mesh_utils import get_flat_mesh
from nemo_automodel.components.models.river1.backend import River1BackendConfig
from nemo_automodel.components.models.river1.engram import River1Engram
from nemo_automodel.components.models.river1.layers import River1FinalMHC, River1MHC
from nemo_automodel.components.models.river1.moe import River1Gate


def engram_owner_parameters(module: nn.Module) -> set[nn.Parameter]:
    """Collect tables whose sharding and gradient averaging are owned by Engram.

    Args:
        module: River-1 model, pipeline stage, or FSDP unit.

    Returns:
        Registered DTensor parameters with global shape [rows, head_dim] and
        placement Shard(0) across this stage's DP/CP ranks. Each rank stores
        only its contiguous row interval.
    """
    return {
        child.table.weight
        for child in module.modules()
        if isinstance(child, River1Engram) and isinstance(child.table.weight, DTensor)
    }


def _requires_fp32(module: nn.Module) -> bool:
    return isinstance(module, (River1MHC, River1FinalMHC)) or (isinstance(module, River1Gate) and module.fp32_router)


class River1ModelParallelizer(ModelParallelizer):
    """Bind table ownership before EP or dense FSDP2 takes parameter snapshots."""

    _customizes_moe_fsdp = True

    def _prepare_model(self, model: nn.Module, mesh_context: MeshContext) -> None:
        if mesh_context.cp_size > 1 and mesh_context.device_mesh is not None:
            from .model import River1ForCausalLM

            if not isinstance(model, River1ForCausalLM):
                raise TypeError("River-1 CP requires a River1ForCausalLM model or pipeline stage")
            model.set_cp_mesh(mesh_context.device_mesh[MeshAxisName.CP])
        for module in model.modules():
            if isinstance(module, River1Gate) and module.fp32_router:
                # FSDP groups parameters within one block, where the layer-qualified
                # router name in _keep_in_fp32_modules_strict no longer matches.
                module.router._hf_compute_dtype = torch.float32
            if isinstance(module, River1Engram) and module.table.owner_group_pending:
                if not isinstance(mesh_context.strategy_config, FSDP2Config) or mesh_context.device_mesh is None:
                    raise ValueError("Distributed River-1 Engram training requires an FSDP2 device mesh")
                # Include every data replica in owner routing and gradient averaging.
                # PP stages have distinct parameters and must have distinct owner groups.
                module.bind_owner_mesh(get_flat_mesh(mesh_context.device_mesh, MeshAxisName.DP_CP))

    def _apply_moe(self, model: nn.Module, mesh_context: MeshContext) -> nn.Module:
        from .model import River1ForCausalLM

        if isinstance(model, River1ForCausalLM) and isinstance(model.backend, River1BackendConfig):
            counts = model.backend.checkpoint_free_layers
            if counts:
                if len(counts) != mesh_context.pp_size:
                    raise ValueError(
                        f"checkpoint_free_layers needs one count per pipeline stage ({mesh_context.pp_size})"
                    )
                mesh = mesh_context.device_mesh
                stage = mesh[MeshAxisName.PP].get_local_rank() if mesh is not None and mesh_context.pp_enabled else 0
                layers = list(model.model.layers.values())
                for layer in layers[max(0, len(layers) - counts[stage]) :]:
                    layer._nemo_disable_activation_checkpointing = True
        return super()._apply_moe(model, mesh_context)

    def _fully_shard_module(
        self,
        module: nn.Module | list[nn.Module],
        *,
        mesh: DeviceMesh,
        mp_policy: MixedPrecisionPolicy | None,
        offload_policy: OffloadPolicy | None = None,
        reshard_after_forward: bool | int | None = None,
        ignored_params: set[nn.Parameter] | None = None,
    ) -> nn.Module | list[nn.Module]:
        """Shard a unit, preserving callable FP32 leaves and existing Engram placement.

        Args:
            module: FSDP unit selected by the dense or expert parallelizer, or the
                controllers of all blocks that share one FP32 unit.
            mesh: FSDP mesh for ordinary parameters in this unit.
            mp_policy: Compute and reduction precision for ordinary parameters.
            offload_policy: Parameter and gradient offload settings.
            reshard_after_forward: FSDP policy for retaining gathered parameters.
            ignored_params: Parameters of arbitrary shape managed outside this
                unit, including EP-sharded expert weights.

        Returns:
            The module sharded in place.
        """
        fp32 = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32, cast_forward_inputs=False)
        if isinstance(module, list):
            return fully_shard(
                module,
                mesh=mesh,
                mp_policy=fp32,
                offload_policy=offload_policy,
                reshard_after_forward=reshard_after_forward,
            )
        for child in module.modules():
            if child is not module and _requires_fp32(child) and not isinstance(child, FSDPModule):
                fully_shard(
                    child,
                    mesh=mesh,
                    mp_policy=fp32,
                    offload_policy=offload_policy,
                    reshard_after_forward=reshard_after_forward,
                )
        return fully_shard(
            module,
            mesh=mesh,
            mp_policy=fp32 if _requires_fp32(module) else mp_policy,
            offload_policy=offload_policy,
            reshard_after_forward=reshard_after_forward,
            ignored_params=engram_owner_parameters(module).union(ignored_params or ()) or None,
        )


PARALLELIZER = River1ModelParallelizer()
