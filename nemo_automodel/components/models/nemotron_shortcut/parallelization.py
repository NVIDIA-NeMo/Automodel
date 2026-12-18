# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Distributed-parallelization registration for Nemotron Shortcut."""

from __future__ import annotations

from functools import lru_cache

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, OffloadPolicy, fully_shard

from nemo_automodel.components.distributed import ModelParallelizer
from nemo_automodel.components.distributed.activation_checkpointing import unwrap_checkpoint_wrapper
from nemo_automodel.components.distributed.parallelizer_utils import fully_shard_by_dtype
from nemo_automodel.components.models.nemotron_shortcut.layers import (
    Nemotron4Block,
    Nemotron4ShortcutMoEBlock,
    Nemotron4WideResidualConnection,
    Nemotron4WideResidualRead,
)

# FP32 state at every model dtype: the router correction bias, the wide-residual logits and the GDP decay
# parameters. The checkpoint stores the bias in FP32; the logits and decay parameters are created in FP32.
FP32_STATE_NAMES = (
    "e_score_correction_bias",
    "read_logit",
    "write_logit",
    "retention_logit",
    "shortcut_read.logit",
    "residual_readout.logit",
    "_fp32_params",
)


def _is_fp32_state(name: str) -> bool:
    return any(token in name for token in FP32_STATE_NAMES)


@lru_cache
def _replicate_mesh(mesh: DeviceMesh) -> DeviceMesh:
    """Return the mesh on which FSDP keeps a full copy of a parameter on every rank of ``mesh``.

    The first dimension replicates over the ranks of ``mesh`` through its own process group; the second,
    which FSDP shards over, holds this rank alone. FSDP then gathers nothing and reduces the gradients with
    one all-reduce per unit.

    Args:
        mesh: One-dimensional FSDP mesh of this rank.
    """
    own_rank = dist.new_group([dist.get_rank()], use_local_synchronization=True)
    return DeviceMesh.from_group(
        [mesh.get_group(), own_rank],
        mesh.device_type,
        mesh.mesh.reshape(-1, 1),
        mesh_dim_names=("fp32_replicate", "fp32_shard"),
    )


def _fp32_state_mesh(mesh: DeviceMesh) -> DeviceMesh:
    """Mesh of the FP32 state units: replicated over a one-dimensional ``mesh``, sharded like the rest otherwise."""
    return _replicate_mesh(mesh) if mesh.ndim == 1 else mesh


# Leftover weights of one block (outside its FP32 state and routed experts) from which the block keeps an FSDP
# unit of its own. Per block of the checkpoints: Nano 0.06 B to 0.09 B, Super 0.19 B to 0.29 B.
OWN_UNIT_MIN_PARAMETERS = 128_000_000


def _only_model_dtype_weights_left(
    block: Nemotron4Block | Nemotron4ShortcutMoEBlock, ignored: set[nn.Parameter]
) -> bool:
    """Whether the parameters of ``block`` outside ``ignored`` are neither FP32 state nor routed experts."""
    elsewhere = {parameter for name, parameter in block.named_parameters() if _is_fp32_state(name)}
    if isinstance(block, Nemotron4ShortcutMoEBlock):
        elsewhere.update(block.moe.experts.parameters())
    return bool(ignored) and ignored.issuperset(elsewhere)


class Nemotron4ModelParallelizer(ModelParallelizer):
    """Group the weights FSDP owns into few units; FSDP needs one parameter dtype per unit.

    In the expert-parallel flow the FP32 state of all blocks forms one unit per module name (the model's
    ``_fsdp_shard_across_blocks``). These units and the stream readout live on a replicate mesh: every rank
    holds the few scalars in full, FSDP gathers nothing for them and all-reduces their gradients. A block
    whose FP32 state is in those units and whose routed experts, if it has any, are owned by expert
    parallelism gets no unit of its own while fewer than ``OWN_UNIT_MIN_PARAMETERS`` weights are left in it:
    they join the unit of the text decoder, which gathers them in one collective and reduces their gradients
    in one, instead of one of each per block.

    The threshold protects the allocator from the buffers of that merged unit. FSDP keeps the gradients of
    all weights of a unit until its backward pass ends and reduces them through one more buffer, each a
    contiguous block as large as the unit's weights (twice that for FP32 reduction of BF16 weights). With
    Nano (3.4 B weights in 44 blocks) they fit next to the activations; with Super (13.3 B in 56 blocks) the
    allocator has to keep them reserved on top of the activations and runs out of device memory. A block at or
    above the threshold therefore keeps a unit of its own, which reduces and frees its gradients as soon as
    its backward pass is done. The cause is the size of the merged unit, but the blocks are handed over one
    at a time before the text decoder, so the rule reads the size of the block at hand; the blocks of one
    model are of similar size and the checkpoints fall on either side of the threshold.

    Without expert parallelism (for example one rank per pipeline stage) FSDP is handed whole blocks and the
    whole model, which hold FP32 state next to weights in the model dtype: the wide-residual logits get
    replicated units that stay gathered, and the rest of the FP32 state is sharded in FP32 units of its own.
    The compiled stream regions read the logits after their module has returned, so a unit that frees them
    at the end of its forward would hand the regions freed memory.
    """

    _customizes_moe_fsdp = True

    def _fully_shard_module(
        self,
        module: nn.Module | list[nn.Module],
        *,
        mesh: DeviceMesh,
        mp_policy: MixedPrecisionPolicy,
        offload_policy: OffloadPolicy | None = None,
        reshard_after_forward: bool | int | None = None,
        ignored_params: set[nn.Parameter] | None = None,
    ) -> nn.Module | list[nn.Module]:
        """Apply FSDP to the parameters of ``module`` that no other boundary owns.

        Args:
            module: A block, the text decoder (handed over by the expert-parallel flow), the whole model
                (handed over by the dense flow), or the FP32 state modules of all blocks under one name, which
                form one replicated unit. FP32 state that is neither ignored nor in an FSDP unit yet is
                sharded by dtype; the wide-residual logits get replicated units of their own first.
            mesh: FSDP mesh of the module.
            mp_policy: Compute and reduction precision of the module.
            offload_policy: Parameter and gradient offload policy.
            reshard_after_forward: Reshard policy of the module. The units of the wide-residual logits, a
                few scalars each, stay gathered.
            ignored_params: Parameters owned by another parallelism boundary or FSDP unit.

        Returns:
            The module; wrapped by the FSDP2 primitive unless it is a block that joins the text decoder's unit.
        """
        if isinstance(module, list):
            fully_shard(
                module,
                mesh=_fp32_state_mesh(mesh),
                mp_policy=mp_policy,
                offload_policy=offload_policy,
                reshard_after_forward=reshard_after_forward,
            )
            return module
        ignored = set(ignored_params or ())
        # Activation checkpointing hands over the block inside its wrapper.
        block = unwrap_checkpoint_wrapper(module)
        if (
            isinstance(block, (Nemotron4Block, Nemotron4ShortcutMoEBlock))
            and _only_model_dtype_weights_left(block, ignored)
            and sum(parameter.numel() for parameter in block.parameters() if parameter not in ignored)
            < OWN_UNIT_MIN_PARAMETERS
        ):
            return module
        for child in module.modules():
            if (
                child is not module
                and isinstance(child, (Nemotron4WideResidualRead, Nemotron4WideResidualConnection))
                and not isinstance(child, FSDPModule)
                and ignored.isdisjoint(child.parameters())
            ):
                fully_shard(
                    child,
                    mesh=_fp32_state_mesh(mesh),
                    mp_policy=MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32),
                    offload_policy=offload_policy,
                    reshard_after_forward=False,
                )
        owned = ignored
        for child in module.modules():
            if child is module:
                continue
            if isinstance(child, FSDPModule):
                owned.update(child.parameters())
            elif isinstance(child, Nemotron4ShortcutMoEBlock):
                # A block without a unit was left to this one because expert parallelism owns its experts.
                owned.update(child.moe.experts.parameters())
        fully_shard_by_dtype(
            module,
            mesh=mesh,
            mp_policy=mp_policy,
            offload_policy=offload_policy,
            fp32_compute_module_names=FP32_STATE_NAMES,
            reshard_after_forward=reshard_after_forward,
            ignored_params=owned or None,
        )
        return module


PARALLELIZER = Nemotron4ModelParallelizer()

__all__ = ["FP32_STATE_NAMES", "OWN_UNIT_MIN_PARAMETERS", "PARALLELIZER"]
