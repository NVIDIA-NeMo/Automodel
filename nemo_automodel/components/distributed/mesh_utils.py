# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Device mesh construction and access utilities for distributed training."""

import datetime
import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from nemo_automodel.components.distributed.config import (
    DDPConfig,
    DistributedStrategyConfig,
    FSDP2Config,
    MegatronFSDPConfig,
    StrategyName,
    StrategyShardingSpec,
)
from nemo_automodel.components.distributed.mesh import MeshAxisName, ParallelismSizes

__all__ = [
    "ResolvedMeshTopology",
    "_create_device_meshes",
    "_create_fsdp2_device_mesh",
    "_create_megatron_fsdp_device_mesh",
    "_unflatten_compat",
    "get_flat_mesh",
    "get_submesh",
    "get_fsdp_dp_mesh",
    "resolve_mesh_topology",
]

_FSDP2_DEFAULT_SPEC: StrategyShardingSpec = FSDP2Config().sharding_spec()
_MEGATRON_FSDP_DEFAULT_SPEC: StrategyShardingSpec = MegatronFSDPConfig().sharding_spec()


@dataclass(frozen=True)
class _MeshSpec:
    """Named mesh shape plus derived flattened axes."""

    shape: tuple[int, ...]
    axes: tuple[MeshAxisName, ...]
    flattened_axes: dict[MeshAxisName, tuple[MeshAxisName, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedMeshTopology:
    """Pure-Python resolved 5D device mesh topology and axis shapes.

    Attributes:
        strategy_name: Canonical strategy identifier (``"fsdp2"``, ``"megatron_fsdp"``, or ``"ddp"``).
        world_size: Caller-supplied world size (global world size, or ``len(ranks)`` for
            separate sub-mesh splits such as knowledge distillation).
        effective_world_size: Number of ranks participating in this mesh (``len(ranks)`` when
            ``ranks`` is provided, otherwise ``world_size``).
        dp_size: Resolved data-parallel degree.
        dp_replicate_size: Resolved HSDP replication degree (``1`` when unconfigured or unsupported).
        dp_shard_size: Resolved DP sharding degree (``dp_size // dp_replicate_size`` for FSDP2,
            ``dp_size`` for MegatronFSDP, ``1`` for DDP).
        cp_size: Resolved context-parallel degree.
        tp_size: Resolved tensor-parallel degree.
        pp_size: Resolved pipeline-parallel degree.
        ep_size: Resolved expert-parallel degree.
        ep_shard_size: Resolved expert-parallel sharding degree (``1`` when ``ep_size == 1``).
        root_mesh_shape: Physical root ``DeviceMesh`` shape, or ``None`` when the strategy creates no root mesh.
        root_mesh_names: Physical root ``DeviceMesh`` axis names, or ``None`` when no root mesh is created.
        root_flattened_axes: Derived flattened-axis definitions on the root mesh.
        moe_mesh_shape: Physical MoE ``DeviceMesh`` shape ``(ep_shard_size, ep_size)`` when ``ep_size > 1``,
            else ``None``.
        moe_mesh_names: Physical MoE ``DeviceMesh`` axis names ``(EP_SHARD, EP)`` when ``ep_size > 1``, else ``None``.
        ranks: Validated ordered rank subset tuple, or ``None`` when spanning the full world.
    """

    strategy_name: StrategyName
    world_size: int
    effective_world_size: int
    dp_size: int
    dp_replicate_size: int
    dp_shard_size: int
    cp_size: int
    tp_size: int
    pp_size: int
    ep_size: int
    ep_shard_size: int
    root_mesh_shape: tuple[int, ...] | None
    root_mesh_names: tuple[MeshAxisName, ...] | None
    root_flattened_axes: tuple[tuple[MeshAxisName, tuple[MeshAxisName, ...]], ...]
    moe_mesh_shape: tuple[int, int] | None
    moe_mesh_names: tuple[MeshAxisName, MeshAxisName] | None
    ranks: tuple[int, ...] | None

    def _root_mesh_spec(self) -> _MeshSpec | None:
        """Build the internal ``_MeshSpec`` used by runtime ``DeviceMesh`` constructors."""
        if self.root_mesh_shape is None or self.root_mesh_names is None:
            return None
        return _MeshSpec(
            shape=self.root_mesh_shape,
            axes=self.root_mesh_names,
            flattened_axes=dict(self.root_flattened_axes),
        )


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _resolve_degree(name: str, value: int | None) -> int:
    return 1 if value is None else _validate_positive_int(name, value)


def _validate_ranks(ranks: Sequence[int] | None, *, world_size: int) -> tuple[int, ...] | None:
    if ranks is None:
        return None
    resolved: list[int] = []
    for rank in ranks:
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise ValueError(f"mesh ranks must contain integers, got {rank!r}")
        if rank < 0:
            raise ValueError(f"mesh rank {rank} must be non-negative")
        resolved.append(rank)
    if not resolved:
        raise ValueError("mesh ranks must not be empty")
    if len(set(resolved)) != len(resolved):
        raise ValueError("mesh ranks must be unique")
    if resolved != sorted(resolved):
        raise ValueError(
            "mesh ranks must be in strictly ascending order so DeviceMesh coordinates match "
            f"torch.distributed process-group local ranks, got {tuple(resolved)}"
        )
    if len(resolved) > world_size:
        raise ValueError(f"mesh ranks length ({len(resolved)}) cannot exceed world_size ({world_size})")
    if len(resolved) < world_size:
        for rank in resolved:
            if rank >= world_size:
                raise ValueError(f"mesh rank {rank} out of range [0, {world_size})")
    return tuple(resolved)


def _resolve_dp_size(
    dp_size: int | None,
    *,
    effective_world_size: int,
    non_dp_size: int,
    expression: str,
    factors: tuple[int, ...],
) -> int:
    if dp_size is not None:
        total_mesh_size = dp_size * non_dp_size
        if total_mesh_size != effective_world_size:
            raise ValueError(
                f"dp_size ({dp_size}) * ({expression}) ({non_dp_size}) = {total_mesh_size} "
                f"must equal effective world_size ({effective_world_size})"
            )
        return dp_size

    if effective_world_size % non_dp_size != 0:
        factors_str = " * ".join(str(factor) for factor in factors)
        raise ValueError(
            f"world_size ({effective_world_size}) must be divisible by ({expression}) ({factors_str} = {non_dp_size})"
        )
    return effective_world_size // non_dp_size


def resolve_mesh_topology(
    strategy_spec: StrategyShardingSpec,
    parallelism: ParallelismSizes,
    *,
    world_size: int,
    ranks: Sequence[int] | None = None,
) -> ResolvedMeshTopology:
    """Resolve and validate a 5D device mesh topology without initializing ``torch.distributed``.

    Args:
        strategy_spec: Typed sharding and capability contract returned by a strategy config's
            ``sharding_spec()`` method.
        parallelism: Requested parallelism degrees.
        world_size: Positive integer world size (either the global world size, or ``len(ranks)``
            for separate sub-mesh splits whose global rank IDs may be ``>= len(ranks)``).
        ranks: Optional strictly ascending subset of global ranks participating in the mesh.

    Returns:
        A frozen :class:`ResolvedMeshTopology` containing validated dimensions, root/MoE mesh
        shapes, flattened axis definitions, and normalized ranks.

    Raises:
        ValueError: If any degree, rank subset, strategy capability, HSDP constraint, or
            divisibility invariant is violated.
    """
    validated_world_size = _validate_positive_int("world_size", world_size)
    validated_ranks = _validate_ranks(ranks, world_size=validated_world_size)
    effective_world_size = len(validated_ranks) if validated_ranks is not None else validated_world_size

    tp_size = _resolve_degree("tp_size", parallelism.tp_size)
    cp_size = _resolve_degree("cp_size", parallelism.cp_size)
    pp_size = _resolve_degree("pp_size", parallelism.pp_size)
    ep_size = _resolve_degree("ep_size", parallelism.ep_size)
    dp_replicate_size = _resolve_degree("dp_replicate_size", parallelism.dp_replicate_size)
    dp_size_opt = None if parallelism.dp_size is None else _validate_positive_int("dp_size", parallelism.dp_size)

    if dp_replicate_size > 1 and not strategy_spec.supports_dp_replicate:
        raise ValueError("dp_replicate_size is only supported with FSDP2Config")
    if tp_size > 1 and not strategy_spec.supports_tp:
        raise ValueError(f"{strategy_spec.strategy_name} does not support tensor parallelism")
    if pp_size > 1 and not strategy_spec.supports_pp:
        raise ValueError(f"{strategy_spec.strategy_name} does not support pipeline parallelism")
    if cp_size > 1 and not strategy_spec.supports_cp:
        raise ValueError(f"{strategy_spec.strategy_name} does not support context parallelism")
    if ep_size > 1 and not strategy_spec.supports_ep:
        raise ValueError(f"{strategy_spec.strategy_name} does not support expert parallelism")

    if strategy_spec.strategy_name == "fsdp2":
        dp_size = _resolve_dp_size(
            dp_size_opt,
            effective_world_size=effective_world_size,
            non_dp_size=tp_size * cp_size * pp_size,
            expression="tp_size * cp_size * pp_size",
            factors=(tp_size, cp_size, pp_size),
        )
        if dp_size % dp_replicate_size != 0:
            raise ValueError("dp_size must be a multiple of dp_replicate_size")
        if dp_replicate_size >= dp_size and dp_replicate_size != 1:
            raise ValueError(
                f"dp_replicate_size={dp_replicate_size} must be less than dp_size={dp_size} "
                "since DDP usecase is not supported by FSDP2"
            )
        dp_shard_size = dp_size // dp_replicate_size
        non_pp_size = dp_size * cp_size * tp_size
        if non_pp_size % ep_size != 0:
            raise ValueError(f"{non_pp_size=} must be a multiple of {ep_size=}")
        if ep_size > 1:
            ep_shard_size = non_pp_size // ep_size
            moe_mesh_shape: tuple[int, int] | None = (ep_shard_size, ep_size)
            moe_mesh_names: tuple[MeshAxisName, MeshAxisName] | None = (MeshAxisName.EP_SHARD, MeshAxisName.EP)
        else:
            ep_shard_size = 1
            moe_mesh_shape = None
            moe_mesh_names = None
        return ResolvedMeshTopology(
            strategy_name="fsdp2",
            world_size=validated_world_size,
            effective_world_size=effective_world_size,
            dp_size=dp_size,
            dp_replicate_size=dp_replicate_size,
            dp_shard_size=dp_shard_size,
            cp_size=cp_size,
            tp_size=tp_size,
            pp_size=pp_size,
            ep_size=ep_size,
            ep_shard_size=ep_shard_size,
            root_mesh_shape=(pp_size, dp_replicate_size, dp_shard_size, cp_size, tp_size),
            root_mesh_names=(
                MeshAxisName.PP,
                MeshAxisName.DP_REPLICATE,
                MeshAxisName.DP_SHARD,
                MeshAxisName.CP,
                MeshAxisName.TP,
            ),
            root_flattened_axes=(
                (MeshAxisName.DP, (MeshAxisName.DP_REPLICATE, MeshAxisName.DP_SHARD)),
                (MeshAxisName.DP_SHARD_CP, (MeshAxisName.DP_SHARD, MeshAxisName.CP)),
                (MeshAxisName.DP_CP, (MeshAxisName.DP_REPLICATE, MeshAxisName.DP_SHARD, MeshAxisName.CP)),
            ),
            moe_mesh_shape=moe_mesh_shape,
            moe_mesh_names=moe_mesh_names,
            ranks=validated_ranks,
        )

    if strategy_spec.strategy_name == "megatron_fsdp":
        dp_size = _resolve_dp_size(
            dp_size_opt,
            effective_world_size=effective_world_size,
            non_dp_size=tp_size * cp_size,
            expression="tp_size * cp_size",
            factors=(tp_size, cp_size),
        )
        return ResolvedMeshTopology(
            strategy_name="megatron_fsdp",
            world_size=validated_world_size,
            effective_world_size=effective_world_size,
            dp_size=dp_size,
            dp_replicate_size=1,
            dp_shard_size=dp_size,
            cp_size=cp_size,
            tp_size=tp_size,
            pp_size=1,
            ep_size=1,
            ep_shard_size=1,
            root_mesh_shape=(dp_size, cp_size, tp_size),
            root_mesh_names=(MeshAxisName.DP, MeshAxisName.CP, MeshAxisName.TP),
            root_flattened_axes=((MeshAxisName.DP_CP, (MeshAxisName.DP, MeshAxisName.CP)),) if cp_size > 1 else (),
            moe_mesh_shape=None,
            moe_mesh_names=None,
            ranks=validated_ranks,
        )

    if strategy_spec.strategy_name == "ddp":
        dp_size = _resolve_dp_size(
            dp_size_opt,
            effective_world_size=effective_world_size,
            non_dp_size=1,
            expression="1",
            factors=(1,),
        )
        return ResolvedMeshTopology(
            strategy_name="ddp",
            world_size=validated_world_size,
            effective_world_size=effective_world_size,
            dp_size=dp_size,
            dp_replicate_size=1,
            dp_shard_size=1,
            cp_size=1,
            tp_size=1,
            pp_size=1,
            ep_size=1,
            ep_shard_size=1,
            root_mesh_shape=None,
            root_mesh_names=None,
            root_flattened_axes=(),
            moe_mesh_shape=None,
            moe_mesh_names=None,
            ranks=validated_ranks,
        )

    raise ValueError(f"Unknown distributed strategy name: {strategy_spec.strategy_name!r}")


def _create_device_meshes(
    strategy_config: DistributedStrategyConfig,
    parallelism: ParallelismSizes,
    *,
    world_size: int,
    timeout_minutes: int | None = None,
    ranks: Sequence[int] | None = None,
) -> tuple[DeviceMesh | None, DeviceMesh | None]:
    """Create raw device meshes based on distributed config type."""
    if not isinstance(strategy_config, (FSDP2Config, MegatronFSDPConfig, DDPConfig)):
        raise ValueError(f"Unknown distributed strategy config type: {type(strategy_config)}")

    strategy_spec = strategy_config.sharding_spec()
    if strategy_spec.strategy_name == "fsdp2":
        return _create_fsdp2_device_mesh(
            parallelism,
            world_size=world_size,
            timeout_minutes=timeout_minutes,
            ranks=ranks,
        )
    if strategy_spec.strategy_name == "megatron_fsdp":
        mesh = _create_megatron_fsdp_device_mesh(
            parallelism,
            world_size=world_size,
            timeout_minutes=timeout_minutes,
            ranks=ranks,
        )
        return mesh, None
    resolve_mesh_topology(
        strategy_spec,
        parallelism,
        world_size=world_size,
        ranks=ranks,
    )
    return None, None


def _mesh_device_type() -> str:
    if dist.is_available() and dist.is_initialized():
        backend = str(dist.get_backend()).lower()
        return "cuda" if "nccl" in backend and torch.cuda.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _init_named_mesh(
    spec: _MeshSpec,
    *,
    timeout_minutes: int | None = None,
    ranks: Sequence[int] | None = None,
) -> DeviceMesh:
    _validate_mesh_spec(spec)
    device_type = _mesh_device_type()
    backend_override = _nccl_backend_override(spec.axes, device_type=device_type, timeout_minutes=timeout_minutes)
    if ranks is None:
        if backend_override is not None:
            # A world-sized axis reuses the default process group, which already has the
            # configured timeout. Overriding it would allocate another world-sized communicator.
            backend_override = {
                axis: backend_override[axis]
                for axis, size in zip(spec.axes, spec.shape)
                if not _can_reuse_default_group(size)
            } or None
        device_mesh = init_device_mesh(
            device_type=device_type,
            mesh_shape=spec.shape,
            mesh_dim_names=spec.axes,
            backend_override=backend_override,
        )
    else:
        device_mesh = DeviceMesh(
            device_type=device_type,
            mesh=torch.tensor(ranks, dtype=torch.int64).reshape(spec.shape),
            mesh_dim_names=spec.axes,
            backend_override=backend_override,
        )
    if ranks is None:
        _register_flattened_axes(device_mesh, spec.flattened_axes, timeout_minutes=timeout_minutes)
    else:
        _register_flattened_axes_for_rank_subset(
            device_mesh,
            spec,
            ranks=ranks,
            timeout_minutes=timeout_minutes,
        )
    return device_mesh


def _nccl_backend_override(
    axes: tuple[str, ...],
    *,
    device_type: str,
    timeout_minutes: int | None,
):
    """Create per-axis timeout options without replacing the default backend.

    ``init_process_group(timeout=...)`` configures the default process group, but
    ``init_device_mesh`` creates additional per-axis process groups. Without a
    backend override those groups keep PyTorch's default NCCL timeout.
    Preserve composite backends so CPU-offloaded tensors can still use Gloo.
    """
    if timeout_minutes is None or device_type != "cuda":
        return None

    timeout = datetime.timedelta(minutes=timeout_minutes)
    backend = dist.get_backend() if dist.is_initialized() else "nccl"
    override = {}
    for axis in axes:
        options = dist.ProcessGroupNCCL.Options()
        options._timeout = timeout
        override[axis] = (backend, options)
    return override


def _can_reuse_default_group(group_size: int) -> bool:
    """Return whether a mesh dimension spans the default process group."""
    return dist.is_initialized() and group_size == dist.get_world_size()


def _validate_mesh_spec(spec: _MeshSpec) -> None:
    for shape, axis in zip(spec.shape, spec.axes):
        assert isinstance(shape, int) and not isinstance(shape, bool), (
            f"Expected {axis} to be an int, but got {type(shape)}"
        )
        assert shape > 0, f"Expected {axis} > 0, got {shape}"


def _register_flattened_axes(
    device_mesh: DeviceMesh,
    flattened_axes: dict[MeshAxisName, tuple[MeshAxisName, ...]],
    *,
    timeout_minutes: int | None = None,
) -> None:
    if not flattened_axes:
        return
    if not hasattr(device_mesh, "_flatten_mapping"):
        device_mesh._flatten_mapping = {}
    backend_overrides = _nccl_backend_override(
        tuple(flattened_axes),
        device_type=device_mesh.device_type,
        timeout_minutes=timeout_minutes,
    )
    for flattened_axis, source_axes in flattened_axes.items():
        source_mesh = device_mesh[source_axes]
        backend_override = backend_overrides.get(flattened_axis) if backend_overrides else None
        # The default process group already has the configured timeout. Supplying
        # an override for the same world-sized ranks would allocate another NCCL communicator.
        if backend_override is not None and _can_reuse_default_group(source_mesh.size()):
            backend_override = None
        flattened_mesh = source_mesh._flatten(
            mesh_dim_name=flattened_axis,
            backend_override=backend_override,
        )
        device_mesh._flatten_mapping.setdefault(flattened_axis, flattened_mesh)


def _register_flattened_axes_for_rank_subset(
    device_mesh: DeviceMesh,
    spec: _MeshSpec,
    *,
    ranks: Sequence[int],
    timeout_minutes: int | None,
) -> None:
    """Register flattened axes without slicing a mesh on non-member ranks.

    PyTorch cannot slice an explicit ``DeviceMesh`` on ranks outside that mesh.
    Separate-model jobs still need every global rank to create process groups in
    the same order, so construct each flattened subgroup explicitly and retain
    the subgroup local to the current rank.
    """
    if not spec.flattened_axes:
        return
    if not hasattr(device_mesh, "_flatten_mapping"):
        device_mesh._flatten_mapping = {}

    rank_tensor = torch.tensor(ranks, dtype=torch.int64).reshape(spec.shape)
    current_rank = dist.get_rank()
    for flattened_axis, source_axes in spec.flattened_axes.items():
        source_indices = tuple(spec.axes.index(axis) for axis in source_axes)
        other_indices = tuple(index for index in range(len(spec.axes)) if index not in source_indices)
        other_shapes = tuple(spec.shape[index] for index in other_indices)
        local_ranks = None
        local_group = None
        first_ranks = None
        for other_coordinate in itertools.product(*(range(size) for size in other_shapes)):
            index = [slice(None)] * len(spec.axes)
            for axis_index, coordinate in zip(other_indices, other_coordinate):
                index[axis_index] = coordinate
            subgroup_ranks = rank_tensor[tuple(index)].reshape(-1).tolist()
            first_ranks = first_ranks or subgroup_ranks
            group = dist.new_group(ranks=subgroup_ranks)
            if current_rank in subgroup_ranks:
                local_ranks = subgroup_ranks
                local_group = group

        flat_ranks = local_ranks or first_ranks
        flattened_mesh = DeviceMesh(
            device_mesh.device_type,
            mesh=torch.tensor(flat_ranks, dtype=torch.int64),
            mesh_dim_names=(flattened_axis,),
            _init_backend=False,
        )
        flattened_mesh._dim_group_names = [local_group.group_name] if local_group is not None else []
        device_mesh._flatten_mapping.setdefault(flattened_axis, flattened_mesh)


def _create_fsdp2_device_mesh(
    parallelism: ParallelismSizes,
    *,
    world_size: int,
    timeout_minutes: int | None = None,
    ranks: Sequence[int] | None = None,
) -> tuple[DeviceMesh, DeviceMesh | None]:
    """Create the FSDP2 root mesh and optional MoE mesh."""
    topology = resolve_mesh_topology(
        _FSDP2_DEFAULT_SPEC,
        parallelism,
        world_size=world_size,
        ranks=ranks,
    )
    root_spec = topology._root_mesh_spec()
    if root_spec is None:
        raise RuntimeError("Resolved FSDP2 topology is missing a root mesh spec")
    device_mesh = _init_named_mesh(
        root_spec,
        timeout_minutes=timeout_minutes,
        ranks=topology.ranks,
    )

    moe_mesh = None
    if topology.moe_mesh_shape is not None:
        moe_mesh = _create_moe_mesh(
            device_mesh,
            ep_shard_size=topology.ep_shard_size,
            ep_size=topology.ep_size,
            pp_size=topology.pp_size,
            timeout_minutes=timeout_minutes,
            ranks=topology.ranks,
        )

    return device_mesh, moe_mesh


def _create_megatron_fsdp_device_mesh(
    parallelism: ParallelismSizes,
    *,
    world_size: int,
    timeout_minutes: int | None = None,
    ranks: Sequence[int] | None = None,
) -> DeviceMesh:
    """Create the Megatron FSDP mesh."""
    topology = resolve_mesh_topology(
        _MEGATRON_FSDP_DEFAULT_SPEC,
        parallelism,
        world_size=world_size,
        ranks=ranks,
    )
    root_spec = topology._root_mesh_spec()
    if root_spec is None:
        raise RuntimeError("Resolved MegatronFSDP topology is missing a root mesh spec")
    return _init_named_mesh(
        root_spec,
        timeout_minutes=timeout_minutes,
        ranks=topology.ranks,
    )


def _create_moe_mesh(
    device_mesh: DeviceMesh,
    *,
    ep_shard_size: int,
    ep_size: int,
    pp_size: int = 1,
    timeout_minutes: int | None = None,
    ranks: Sequence[int] | None = None,
) -> DeviceMesh:
    non_pp_axes = (MeshAxisName.DP_REPLICATE, MeshAxisName.DP_SHARD, MeshAxisName.CP, MeshAxisName.TP)
    if ranks is not None:
        current_rank = dist.get_rank()
        ranks_per_stage = ep_shard_size * ep_size
        backend_override = _nccl_backend_override(
            (MeshAxisName.EP_SHARD, MeshAxisName.EP),
            device_type=device_mesh.device_type,
            timeout_minutes=timeout_minutes,
        )
        local_mesh = None
        first_mesh = None
        for stage in range(pp_size):
            stage_ranks = ranks[stage * ranks_per_stage : (stage + 1) * ranks_per_stage]
            stage_mesh = DeviceMesh(
                device_mesh.device_type,
                mesh=torch.tensor(stage_ranks, dtype=torch.int64).reshape(ep_shard_size, ep_size),
                mesh_dim_names=(MeshAxisName.EP_SHARD, MeshAxisName.EP),
                backend_override=backend_override,
            )
            if first_mesh is None:
                first_mesh = stage_mesh
            if current_rank in stage_ranks:
                local_mesh = stage_mesh
        if first_mesh is None:
            raise RuntimeError("Failed to construct an expert-parallel mesh")
        return local_mesh if local_mesh is not None else first_mesh
    return _unflatten_compat(
        device_mesh[non_pp_axes]._flatten(),
        axis=0,
        sizes=(ep_shard_size, ep_size),
        names=(MeshAxisName.EP_SHARD, MeshAxisName.EP),
        timeout_minutes=timeout_minutes,
    )


def _unflatten_compat(
    flat_mesh: DeviceMesh,
    axis: int,
    sizes: tuple,
    names: tuple,
    *,
    timeout_minutes: int | None = None,
) -> DeviceMesh:
    """Unflatten a mesh with its NCCL timeout, including the PyTorch 2.9 fallback.

    PyTorch reuses the default process group for a world-sized dimension only
    when no backend override is supplied. The default group already has the
    configured distributed timeout, so omitting that redundant override avoids
    allocating another NCCL communicator.
    """
    if hasattr(flat_mesh, "_unflatten"):
        if timeout_minutes is not None and flat_mesh.device_type == "cuda":
            backend_override = _nccl_backend_override(
                names,
                device_type=flat_mesh.device_type,
                timeout_minutes=timeout_minutes,
            )
            backend_override = {
                name: backend_override[name] for name, size in zip(names, sizes) if not _can_reuse_default_group(size)
            }
            if backend_override:
                return flat_mesh._unflatten(
                    axis,
                    sizes,
                    names,
                    backend_override=backend_override,
                )
        return flat_mesh._unflatten(axis, sizes, names)
    new_mesh_tensor = flat_mesh.mesh.reshape(sizes)
    from torch.distributed.device_mesh import DeviceMesh as _DeviceMesh

    return _DeviceMesh(flat_mesh.device_type, new_mesh_tensor, mesh_dim_names=names)


def get_flat_mesh(device_mesh: "DeviceMesh", name: str) -> "DeviceMesh":
    """Access a 1D submesh by parallelism name (e.g. ``"dp"``, ``"tp"``, ``"dp_cp"``).

    PyTorch 2.11 deprecates ``root_mesh["name"]`` for dimensions created via
    ``_flatten()``.  This reads the ``_flatten()`` result directly.

    Args:
        device_mesh: Any DeviceMesh (root or submesh).
        name: Parallelism dimension name.
    """
    if name in device_mesh.mesh_dim_names:
        return device_mesh[name]
    # _get_root_mesh() was added in PyTorch 2.10; fall back for 2.9.x.
    if hasattr(device_mesh, "_get_root_mesh"):
        root = device_mesh._get_root_mesh()
    else:
        root = device_mesh
    if hasattr(root, "_flatten_mapping") and name in root._flatten_mapping:
        return root._flatten_mapping[name]
    raise KeyError(
        f"Mesh dim {name!r} not found in mesh_dim_names {device_mesh.mesh_dim_names} "
        f"or root _flatten_mapping {set(getattr(root, '_flatten_mapping', {}))}"
    )


def get_submesh(device_mesh: "DeviceMesh", names: tuple) -> "DeviceMesh":
    """Access a submesh by parallelism dim names.

    Handles all cases: single dims, multi-dim slices, and combinations that
    include ``_flatten()``-created dims (e.g. ``("dp_replicate", "dp_shard_cp")``).
    For the latter, finds the parent ``_flatten()`` result and calls ``_unflatten()``
    to decompose it into the requested shape.

    Args:
        device_mesh: Any DeviceMesh (root or submesh).
        names: Tuple of dimension names.
    """
    if len(names) == 1:
        return get_flat_mesh(device_mesh, names[0])
    if all(n in device_mesh.mesh_dim_names for n in names):
        return device_mesh[names]

    # Some dims were created via _flatten(); resolve sizes and unflatten from parent.
    # Strategy: find a parent flattened mesh whose size equals the product of
    # requested dims, unflatten it, then validate that process groups for any
    # dim that also exists on the root mesh are identical (guards against
    # ambiguous size collisions between different flattened meshes).
    from math import prod

    import torch.distributed as dist

    sizes = tuple(get_flat_mesh(device_mesh, n).size() for n in names)
    target = prod(sizes)
    if hasattr(device_mesh, "_get_root_mesh"):
        root = device_mesh._get_root_mesh()
    else:
        root = device_mesh

    for fm in getattr(root, "_flatten_mapping", {}).values():
        if fm.size() != target:
            continue
        try:
            result = _unflatten_compat(fm, 0, sizes, names)
        except (ValueError, RuntimeError):
            continue
        # Validate: for each requested dim, verify its process group matches
        # what get_flat_mesh returns (works for both mesh dims and flattened dims).
        valid = True
        for name in names:
            expected = set(dist.get_process_group_ranks(get_flat_mesh(device_mesh, name).get_group()))
            actual = set(dist.get_process_group_ranks(result[name].get_group()))
            if expected != actual:
                valid = False
                break
        if valid:
            return result
    raise KeyError(
        f"No parent flattened mesh found for dims {names} with target size {target}. "
        f"Available: {set(root._flatten_mapping)}"
    )


def get_fsdp_dp_mesh(
    device_mesh: "DeviceMesh",
    dp_replicate_name: str = MeshAxisName.DP_REPLICATE,
    dp_shard_cp_name: str = MeshAxisName.DP_SHARD_CP,
) -> "DeviceMesh":
    """Return the DP mesh for FSDP2 without losing the original root mesh.

    ``get_submesh()`` may rebuild a fresh DeviceMesh when asked to compose native
    and flattened dims like ``("dp_replicate", "dp_shard_cp")``. That is fine
    for many local operations, but FSDP2 expects its DP mesh to share the same
    root mesh as TP/EP meshes. On multi-node TP runs this can break group
    construction in non-obvious ways.

    Prefer native dimensions whenever possible:
    - cp=1, dp_replicate=1  -> ``device_mesh["dp_shard"]``
    - cp=1, dp_replicate>1  -> ``device_mesh[("dp_replicate", "dp_shard")]``
    - cp>1, dp_replicate=1  -> ``device_mesh["dp_shard_cp"]``

    When both CP and replicated DP are active we fall back to ``get_submesh()``
    because the composed mesh is genuinely multi-level.
    """

    dp_shard_name = MeshAxisName.DP_SHARD
    cp_name = MeshAxisName.CP

    native_dims_available = (
        dp_replicate_name in device_mesh.mesh_dim_names
        and dp_shard_name in device_mesh.mesh_dim_names
        and cp_name in device_mesh.mesh_dim_names
    )
    if native_dims_available:
        cp_size = device_mesh[cp_name].size()
        dp_replicate_size = device_mesh[dp_replicate_name].size()

        if dp_replicate_size > 1 and cp_size > 1:
            pass
        elif dp_replicate_size > 1:
            return device_mesh[(dp_replicate_name, dp_shard_name)]
        elif cp_size > 1:
            return get_flat_mesh(device_mesh, dp_shard_cp_name)
        else:
            return device_mesh[dp_shard_name]

    return get_submesh(device_mesh, (dp_replicate_name, dp_shard_cp_name))


def create_ring_ulysses_mesh(
    device_mesh: "DeviceMesh",
    *,
    ring_degree: int,
    ulysses_degree: int,
) -> "DeviceMesh":
    """Derive a 2D ``("ring", "ulysses")`` view of the mesh's ``"cp"`` axis.

    Diffusers' context-parallel API (``ContextParallelConfig.mesh``) requires a
    device mesh with dimensions named ``"ring"`` and ``"ulysses"``. This reshapes
    the 1D ``"cp"`` axis of an existing root mesh into that layout so context
    parallelism shares the process groups already created for FSDP2, instead of
    initializing a second world mesh.

    Args:
        device_mesh: Root mesh containing a ``"cp"`` dimension (as created by
            ``_create_fsdp2_device_mesh``).
        ring_degree: Size of the ring-attention dimension.
        ulysses_degree: Size of the Ulysses (all-to-all) attention dimension.

    Returns:
        A 2D DeviceMesh of shape ``(ring_degree, ulysses_degree)`` with dim
        names ``("ring", "ulysses")`` covering this rank's CP group.

    Raises:
        ValueError: If ``ring_degree * ulysses_degree`` does not equal the size
            of the mesh's ``"cp"`` dimension.
    """
    cp_mesh = device_mesh[MeshAxisName.CP]
    if ring_degree * ulysses_degree != cp_mesh.size():
        raise ValueError(
            f"ring_degree ({ring_degree}) * ulysses_degree ({ulysses_degree}) must equal "
            f"the cp mesh size ({cp_mesh.size()})."
        )
    return _unflatten_compat(cp_mesh, 0, (ring_degree, ulysses_degree), ("ring", "ulysses"))
