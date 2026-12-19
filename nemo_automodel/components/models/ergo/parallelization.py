# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ergo precision policy over the shared FSDP sharding implementation."""

from __future__ import annotations

import os
from dataclasses import replace

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, OffloadPolicy, fully_shard

from nemo_automodel.components.distributed import ModelParallelizer
from nemo_automodel.components.distributed.config import FSDP2Config
from nemo_automodel.components.distributed.mesh import MeshContext
from nemo_automodel.components.distributed.parallelizer_utils import fully_shard_by_dtype
from nemo_automodel.components.models.ergo.layers import (
    FP32_OWNER_MARKER,
    FP32_OWNER_MODULE_NAMES,
    FP32_UNGROUPED_OWNER_NAMES,
)


def _all_fp32(modules: list[nn.Module]) -> bool:
    """Whether every parameter of the modules is stored in FP32, so one FSDP group can hold them all."""
    return all(parameter.dtype == torch.float32 for module in modules for parameter in module.parameters())


class ErgoParallelizer(ModelParallelizer):
    """Isolate FP32 scale/router/embedding owners under BF16 branch compute."""

    _customizes_moe_fsdp = True

    def _apply_unsharded(self, model: nn.Module, mesh_context: MeshContext) -> nn.Module:
        """Keep explicit compute views on singleton FSDP groups, including PP stages.

        Generic unsharded autocast does not round the FP32-logit head's master
        weight to branch compute dtype. Size-one FSDP uses the same model-owned
        precision policy as larger groups and preserves FP32 optimizer leaves.
        """
        config = mesh_context.strategy_config
        if not isinstance(config, FSDP2Config) or mesh_context.device_mesh is None:
            raise ValueError("Ergo unsharded training requires an FSDP2 configuration and device mesh")
        return self._apply(
            model,
            device_mesh=mesh_context.device_mesh,
            mp_policy=config.mp_policy,
            tp_shard_plan=config.tp_plan,
            offload_policy=config.offload_policy,
            sequence_parallel=config.sequence_parallel,
            activation_checkpointing=mesh_context.activation_checkpointing,
            enable_async_tensor_parallel=config.enable_async_tensor_parallel,
            enable_compile=config.enable_compile,
            enable_fsdp2_prefetch=config.enable_fsdp2_prefetch,
            fsdp2_backward_prefetch_depth=config.fsdp2_backward_prefetch_depth,
            fsdp2_forward_prefetch_depth=config.fsdp2_forward_prefetch_depth,
            reshard_after_forward=config.reshard_after_forward,
            activation_checkpointing_scope=config.activation_checkpointing_scope,
            frozen_multimodal_sharding=config.multimodal.frozen_sharding,
            reapply_trainability=mesh_context.reapply_trainability,
        )

    def _prepare_model(self, model: nn.Module, mesh_context: MeshContext) -> None:
        """Bind attention and MoE to the stage's CP group before FSDP owns weights."""
        from nemo_automodel.components.models.ergo.model import ErgoForCausalLM

        if not isinstance(model, ErgoForCausalLM):
            raise TypeError("ErgoParallelizer requires an Ergo model or pipeline stage")
        # The size-one FSDP path below serves single-rank meshes inside a larger job, such as pipeline stages.
        # A job of one rank is not a layout this model trains in, and its first forward would fail on devices.
        world_size = dist.get_world_size() if dist.is_initialized() else int(os.environ.get("WORLD_SIZE", "1"))
        if world_size == 1:
            raise ValueError(
                "Ergo does not support training on a single rank (world size 1); its layouts combine expert "
                "parallelism with pipeline or data parallelism. Launch at least two ranks."
            )
        if mesh_context.tp_size != 1:
            raise ValueError("Ergo qualification currently requires TP1")
        if mesh_context.cp_size <= 1:
            return
        if model.backend.attn not in ("sdpa", "te", "magi"):
            raise ValueError("Ergo context parallelism requires SDPA, TE or Magi attention")
        cp_mesh = mesh_context.device_mesh["cp"]
        model.model.cp_mesh = cp_mesh
        for layer in model.model.layers.values():
            layer.attention.setup_cp_attention(cp_mesh)
            layer.feed_forward.set_cp_mesh(cp_mesh)

    def _use_full_layer_activation_checkpointing(self, model: nn.Module) -> bool:
        """Checkpoint stateless residual blocks without wrapping the read-only MLP alias.

        The shared submodule fallback discovers ``mlp`` first. Ergo exposes that
        name only for MoE discovery; execution and checkpoint keys belong to
        ``feed_forward``. Whole-block replay preserves that single owner and
        also recomputes the FP32 normalization/residual operations.
        """
        del model
        return True

    def _fully_shard_module(
        self,
        module: nn.Module,
        *,
        mesh: DeviceMesh,
        mp_policy: MixedPrecisionPolicy | None = None,
        offload_policy: OffloadPolicy | None = None,
        reshard_after_forward: bool | int | None = None,
        ignored_params: set[nn.Parameter] | None = None,
    ) -> nn.Module:
        """Preserve model-owned FP32 computation through shared dtype grouping.

        Args:
            module: Owner of matrices [output, input], expert projections
                [experts, input, output], expert scales [experts, hidden], and
                normalization/residual vectors [hidden]. Modified in place.
            mesh: FSDP data-shard mesh, preserving existing expert placements.
            mp_policy: Branch compute policy; explicit model casts own inputs
                and outputs, including the FP32 residual stream.
            offload_policy: Shared parameter offload policy.
            reshard_after_forward: Shared FSDP resharding setting.
            ignored_params: Arbitrary-shaped parameters already owned by other
                sharding units; their placements remain unchanged.

        Returns:
            The same module with global-shaped DTensor parameters and dtype
            uniform FSDP owners. Nested owners retain their allocations.
        """
        if isinstance(module, FSDPModule):
            return module
        if mp_policy is not None:
            mp_policy = replace(mp_policy, cast_forward_inputs=False, output_dtype=None)
        owned = set(ignored_params or ())
        for child in module.modules():
            if child is not module and isinstance(child, FSDPModule):
                owned.update(child.parameters())
        # Expert projections are direct Parameters while their FP32 output
        # transform is a child. Isolate that child first: a whole-tree minority
        # grouping cannot isolate direct projections from a different-dtype child.
        # The model declares its FP32 owners by registered name. A module handed
        # over on its own has no name here and carries the marker child instead.
        fp32_owners = [
            child for name, child in module.named_modules() if name.rpartition(".")[2] in FP32_OWNER_MODULE_NAMES
        ]
        if FP32_OWNER_MARKER in dict(module.named_children()):
            fp32_owners.insert(0, module)
        pending = [
            child
            for child in fp32_owners
            if not isinstance(child, FSDPModule) and not all(parameter in owned for parameter in child.parameters())
        ]
        nested = {inner for outer in pending for inner in outer.modules() if inner is not outer}
        pending = [child for child in pending if child not in nested]
        ungrouped = {
            child for name, child in module.named_modules() if name.rpartition(".")[2] in FP32_UNGROUPED_OWNER_NAMES
        }
        grouped = [child for child in pending if child not in ungrouped]
        if len(grouped) > 1 and mp_policy is not None and _all_fp32(grouped):
            # A block has about ten FP32 owners of one small vector or matrix each. As separate FSDP units every
            # one issues its own all-gather per forward, recompute and backward and its own reduce-scatter per
            # microbatch; as one group they share one of each. The group is gathered at the block's first FP32
            # owner and resharded after its last.
            group_kwargs: dict[str, DeviceMesh | MixedPrecisionPolicy | OffloadPolicy | bool | int] = {
                "mesh": mesh,
                "mp_policy": replace(
                    mp_policy, param_dtype=torch.float32, reduce_dtype=torch.float32, cast_forward_inputs=False
                ),
            }
            if offload_policy is not None:
                group_kwargs["offload_policy"] = offload_policy
            if reshard_after_forward is not None:
                group_kwargs["reshard_after_forward"] = reshard_after_forward
            fully_shard(grouped, **group_kwargs)
            for child in grouped:
                owned.update(child.parameters())
            pending = [child for child in pending if child in ungrouped]
        for child in pending:
            fully_shard_by_dtype(
                child,
                mesh=mesh,
                mp_policy=mp_policy,
                offload_policy=offload_policy,
                fp32_compute_module_names=("",),
                reshard_after_forward=reshard_after_forward,
            )
            owned.update(child.parameters())
        if isinstance(module, FSDPModule):
            return module
        fully_shard_by_dtype(
            module,
            mesh=mesh,
            mp_policy=mp_policy,
            offload_policy=offload_policy,
            reshard_after_forward=reshard_after_forward,
            ignored_params=owned or None,
        )
        return module
