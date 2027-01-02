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

"""Pure-CPU tests for StrategyShardingSpec and resolve_mesh_topology."""

from __future__ import annotations

import os
import sys
from dataclasses import FrozenInstanceError, fields
from pathlib import Path

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from nemo_automodel.components.distributed.config import (
    DDPConfig,
    FSDP2Config,
    MegatronFSDPConfig,
    StrategyShardingSpec,
)
from nemo_automodel.components.distributed.mesh import MeshAxisName, ParallelismSizes
from nemo_automodel.components.distributed.mesh_utils import (
    ResolvedMeshTopology,
    _create_device_meshes,
    _create_fsdp2_device_mesh,
    _create_megatron_fsdp_device_mesh,
    get_flat_mesh,
    resolve_mesh_topology,
)

pytestmark = pytest.mark.cpu_only


class TestStrategyShardingSpec:
    def test_fsdp2_sharding_spec_contract(self) -> None:
        default_spec = FSDP2Config().sharding_spec()
        assert isinstance(default_spec, StrategyShardingSpec)
        assert len(fields(StrategyShardingSpec)) == 9
        assert default_spec.strategy_name == "fsdp2"
        assert (default_spec.param_dp_sharded, default_spec.grad_dp_sharded, default_spec.optim_dp_sharded) == (
            True,
            True,
            True,
        )
        assert (
            default_spec.supports_dp_replicate,
            default_spec.supports_tp,
            default_spec.supports_cp,
            default_spec.supports_pp,
            default_spec.supports_ep,
        ) == (True, True, True, True, True)
        assert default_spec == FSDP2Config(sequence_parallel=True).sharding_spec()
        assert hash(default_spec) == hash(FSDP2Config().sharding_spec())

        with pytest.raises(FrozenInstanceError):
            setattr(default_spec, "supports_tp", False)

    @pytest.mark.parametrize(
        ("zero_dp_strategy", "expected_flags"),
        [
            (0, (False, False, False)),
            (1, (False, False, True)),
            (2, (False, True, True)),
            (3, (True, True, True)),
        ],
    )
    def test_megatron_fsdp_zero_dp_strategy_sharding_flags(
        self, zero_dp_strategy: int, expected_flags: tuple[bool, bool, bool]
    ) -> None:
        spec = MegatronFSDPConfig(zero_dp_strategy=zero_dp_strategy).sharding_spec()
        assert spec.strategy_name == "megatron_fsdp"
        assert (spec.param_dp_sharded, spec.grad_dp_sharded, spec.optim_dp_sharded) == expected_flags
        assert (
            spec.supports_dp_replicate,
            spec.supports_tp,
            spec.supports_cp,
            spec.supports_pp,
            spec.supports_ep,
        ) == (False, True, True, False, False)

    @pytest.mark.parametrize("bad_zero", [-1, 4, True, False, "3"])
    def test_megatron_fsdp_rejects_invalid_zero_dp_strategy(self, bad_zero: int | bool | str) -> None:
        with pytest.raises(ValueError, match="zero_dp_strategy"):
            MegatronFSDPConfig(zero_dp_strategy=bad_zero)

    def test_ddp_sharding_spec_contract(self) -> None:
        spec = DDPConfig().sharding_spec()
        assert spec.strategy_name == "ddp"
        assert (spec.param_dp_sharded, spec.grad_dp_sharded, spec.optim_dp_sharded) == (False, False, False)
        assert (
            spec.supports_dp_replicate,
            spec.supports_tp,
            spec.supports_cp,
            spec.supports_pp,
            spec.supports_ep,
        ) == (False, False, False, False, False)


class TestResolveMeshTopology:
    @pytest.mark.parametrize(
        ("world_size", "sizes", "expected_root", "expected_moe", "expected_dp"),
        [
            (1, ParallelismSizes(), (1, 1, 1, 1, 1), None, (1, 1, 1, 1)),
            (4, ParallelismSizes(tp_size=2), (1, 1, 2, 1, 2), None, (2, 1, 2, 1)),
            (8, ParallelismSizes(dp_replicate_size=2, tp_size=2), (1, 2, 2, 1, 2), None, (4, 2, 2, 1)),
            (8, ParallelismSizes(tp_size=2, ep_size=4), (1, 1, 4, 1, 2), (2, 4), (4, 1, 4, 2)),
            (
                16,
                ParallelismSizes(dp_size=4, dp_replicate_size=2, tp_size=2, cp_size=2, ep_size=8),
                (1, 2, 2, 2, 2),
                (2, 8),
                (4, 2, 2, 2),
            ),
            (
                64,
                ParallelismSizes(pp_size=2, dp_replicate_size=2, tp_size=4, cp_size=2, ep_size=8),
                (2, 2, 2, 2, 4),
                (4, 8),
                (4, 2, 2, 4),
            ),
            (8, ParallelismSizes(dp_size=4, tp_size=2, ep_size=8), (1, 1, 4, 1, 2), (1, 8), (4, 1, 4, 1)),
        ],
    )
    def test_fsdp2_topology_matrix(
        self,
        world_size: int,
        sizes: ParallelismSizes,
        expected_root: tuple[int, ...],
        expected_moe: tuple[int, int] | None,
        expected_dp: tuple[int, int, int, int],
    ) -> None:
        topo = resolve_mesh_topology(FSDP2Config().sharding_spec(), sizes, world_size=world_size)
        assert isinstance(topo, ResolvedMeshTopology)
        assert topo.world_size == world_size
        assert topo.effective_world_size == world_size
        assert (topo.dp_size, topo.dp_replicate_size, topo.dp_shard_size, topo.ep_shard_size) == expected_dp
        assert topo.root_mesh_shape == expected_root
        assert topo.root_mesh_names == (
            MeshAxisName.PP,
            MeshAxisName.DP_REPLICATE,
            MeshAxisName.DP_SHARD,
            MeshAxisName.CP,
            MeshAxisName.TP,
        )
        assert topo.moe_mesh_shape == expected_moe
        assert topo.moe_mesh_names == ((MeshAxisName.EP_SHARD, MeshAxisName.EP) if expected_moe else None)
        assert topo.ranks is None
        assert hash(topo) == hash(resolve_mesh_topology(FSDP2Config().sharding_spec(), sizes, world_size=world_size))

    @pytest.mark.parametrize(
        ("world_size", "sizes", "expected_shape", "expect_dp_cp"),
        [
            (1, ParallelismSizes(), (1, 1, 1), False),
            (8, ParallelismSizes(tp_size=2, cp_size=2), (2, 2, 2), True),
            (16, ParallelismSizes(dp_size=4, tp_size=4), (4, 1, 4), False),
        ],
    )
    def test_megatron_fsdp_topology_matrix(
        self,
        world_size: int,
        sizes: ParallelismSizes,
        expected_shape: tuple[int, ...],
        expect_dp_cp: bool,
    ) -> None:
        topo = resolve_mesh_topology(
            MegatronFSDPConfig(zero_dp_strategy=2).sharding_spec(), sizes, world_size=world_size
        )
        assert topo.root_mesh_shape == expected_shape
        assert topo.root_mesh_names == (MeshAxisName.DP, MeshAxisName.CP, MeshAxisName.TP)
        assert topo.moe_mesh_shape is None
        assert topo.moe_mesh_names is None
        assert (MeshAxisName.DP_CP in dict(topo.root_flattened_axes)) is expect_dp_cp

    @pytest.mark.parametrize("world_size", [1, 4, 8])
    def test_ddp_topology_matrix(self, world_size: int) -> None:
        topo = resolve_mesh_topology(DDPConfig().sharding_spec(), ParallelismSizes(), world_size=world_size)
        assert topo.dp_size == world_size
        assert topo.dp_replicate_size == 1
        assert topo.dp_shard_size == 1
        assert topo.root_mesh_shape is None
        assert topo.root_mesh_names is None
        assert topo.moe_mesh_shape is None
        assert topo.moe_mesh_names is None

    def test_explicit_dp_size_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="must equal effective world_size"):
            resolve_mesh_topology(FSDP2Config().sharding_spec(), ParallelismSizes(dp_size=4, tp_size=4), world_size=8)
        with pytest.raises(ValueError, match="must equal effective world_size"):
            _create_fsdp2_device_mesh(ParallelismSizes(dp_size=4, tp_size=4), world_size=8)
        with pytest.raises(ValueError, match="must equal effective world_size"):
            _create_megatron_fsdp_device_mesh(ParallelismSizes(dp_size=2, tp_size=2), world_size=8)
        with pytest.raises(ValueError, match="must equal effective world_size"):
            _create_device_meshes(DDPConfig(), ParallelismSizes(dp_size=3), world_size=4)

    def test_rank_subsets_and_validation(self) -> None:
        topo = resolve_mesh_topology(
            FSDP2Config().sharding_spec(),
            ParallelismSizes(tp_size=2),
            world_size=8,
            ranks=[4, 5, 6, 7],
        )
        assert topo.world_size == 8
        assert topo.effective_world_size == 4
        assert topo.dp_size == 2
        assert topo.root_mesh_shape == (1, 1, 2, 1, 2)
        assert topo.ranks == (4, 5, 6, 7)

        # Matches kd_utils.create_kd_distributed_setups: world_size=teacher_size with global rank IDs >= teacher_size.
        kd_teacher = resolve_mesh_topology(
            FSDP2Config().sharding_spec(),
            ParallelismSizes(tp_size=2),
            world_size=2,
            ranks=(2, 3),
        )
        assert kd_teacher.world_size == 2
        assert kd_teacher.effective_world_size == 2
        assert kd_teacher.dp_size == 1
        assert kd_teacher.root_mesh_shape == (1, 1, 1, 1, 2)
        assert kd_teacher.ranks == (2, 3)

        with pytest.raises(ValueError, match="must equal effective world_size"):
            resolve_mesh_topology(
                FSDP2Config().sharding_spec(),
                ParallelismSizes(dp_size=4, tp_size=2),
                world_size=8,
                ranks=[0, 1, 2, 3],
            )
        with pytest.raises(ValueError, match="cannot exceed world_size"):
            resolve_mesh_topology(
                FSDP2Config().sharding_spec(),
                ParallelismSizes(),
                world_size=2,
                ranks=(0, 1, 2),
            )
        for bad_ranks, pattern in [
            ((), "must not be empty"),
            ([], "must not be empty"),
            ([0, 1, 1, 2], "must be unique"),
            ((3, 1), "strictly ascending"),
            ([2, 0, 1, 3], "strictly ascending"),
            ([-1, 0], "must be non-negative"),
            ([0, 8], "out of range"),
            ([False, True], "must contain integers"),
        ]:
            with pytest.raises(ValueError, match=pattern):
                resolve_mesh_topology(FSDP2Config().sharding_spec(), ParallelismSizes(), world_size=8, ranks=bad_ranks)

    @pytest.mark.parametrize("bad_val", [0, -1, True, False])
    def test_rejects_non_positive_and_bool_degrees(self, bad_val: int | bool) -> None:
        spec = FSDP2Config().sharding_spec()
        with pytest.raises(ValueError, match="world_size"):
            resolve_mesh_topology(spec, ParallelismSizes(), world_size=bad_val)
        for field_name in ("dp_size", "dp_replicate_size", "tp_size", "pp_size", "cp_size", "ep_size"):
            invalid_sizes = ParallelismSizes(**{field_name: bad_val})
            with pytest.raises(ValueError, match=field_name):
                resolve_mesh_topology(spec, invalid_sizes, world_size=8)

    @pytest.mark.parametrize(
        ("strategy", "sizes", "world_size", "pattern"),
        [
            (FSDP2Config(), ParallelismSizes(tp_size=3), 8, "must be divisible"),
            (FSDP2Config(), ParallelismSizes(dp_replicate_size=3), 8, "multiple of dp_replicate_size"),
            (FSDP2Config(), ParallelismSizes(dp_replicate_size=4), 4, "must be less than dp_size"),
            (FSDP2Config(), ParallelismSizes(pp_size=2, tp_size=2, ep_size=8), 8, "multiple of ep_size"),
            (MegatronFSDPConfig(), ParallelismSizes(dp_replicate_size=2), 8, "only supported with FSDP2Config"),
            (MegatronFSDPConfig(), ParallelismSizes(pp_size=2), 8, "pipeline parallelism"),
            (MegatronFSDPConfig(), ParallelismSizes(ep_size=2), 8, "expert parallelism"),
            (DDPConfig(), ParallelismSizes(dp_replicate_size=2), 4, "only supported with FSDP2Config"),
            (DDPConfig(), ParallelismSizes(tp_size=2), 4, "tensor parallelism"),
            (DDPConfig(), ParallelismSizes(pp_size=2), 4, "pipeline parallelism"),
            (DDPConfig(), ParallelismSizes(cp_size=2), 4, "context parallelism"),
            (DDPConfig(), ParallelismSizes(ep_size=2), 4, "expert parallelism"),
        ],
    )
    def test_invalid_strategy_and_divisibility_combinations(
        self,
        strategy: FSDP2Config | MegatronFSDPConfig | DDPConfig,
        sizes: ParallelismSizes,
        world_size: int,
        pattern: str,
    ) -> None:
        with pytest.raises(ValueError, match=pattern):
            resolve_mesh_topology(strategy.sharding_spec(), sizes, world_size=world_size)


def _assert_mesh_parity(
    strategy: FSDP2Config | MegatronFSDPConfig | DDPConfig,
    sizes: ParallelismSizes,
    *,
    world_size: int,
    ranks: list[int] | None = None,
) -> None:
    topo = resolve_mesh_topology(strategy.sharding_spec(), sizes, world_size=world_size, ranks=ranks)
    device_mesh, moe_mesh = _create_device_meshes(strategy, sizes, world_size=world_size, ranks=ranks)
    if topo.root_mesh_shape is None:
        assert device_mesh is None
        assert moe_mesh is None
    else:
        assert device_mesh is not None
        assert topo.root_mesh_names is not None
        assert device_mesh.shape == topo.root_mesh_shape
        assert device_mesh.mesh_dim_names == topo.root_mesh_names
        for flat_name, src_axes in topo.root_flattened_axes:
            expected_flat = 1
            for axis in src_axes:
                expected_flat *= topo.root_mesh_shape[topo.root_mesh_names.index(axis)]
            assert get_flat_mesh(device_mesh, flat_name).size() == expected_flat
    if topo.moe_mesh_shape is None:
        assert moe_mesh is None
    else:
        assert moe_mesh is not None
        assert moe_mesh.shape == topo.moe_mesh_shape
        assert moe_mesh.mesh_dim_names == topo.moe_mesh_names


@pytest.mark.parametrize(
    ("world_size", "cases"),
    [
        (
            1,
            [
                (FSDP2Config(), ParallelismSizes(), 1, None),
                (MegatronFSDPConfig(), ParallelismSizes(), 1, None),
                (DDPConfig(), ParallelismSizes(), 1, None),
            ],
        ),
        (
            8,
            [
                (FSDP2Config(), ParallelismSizes(dp_replicate_size=2, tp_size=2, ep_size=4), 8, None),
                (FSDP2Config(), ParallelismSizes(tp_size=2, ep_size=2), 8, [0, 1, 2, 3]),
                (FSDP2Config(), ParallelismSizes(tp_size=2), 4, [4, 5, 6, 7]),
                (FSDP2Config(), ParallelismSizes(pp_size=2, ep_size=2), 8, [0, 1, 2, 3]),
                (MegatronFSDPConfig(zero_dp_strategy=1), ParallelismSizes(cp_size=2, tp_size=2), 8, None),
                (MegatronFSDPConfig(zero_dp_strategy=3), ParallelismSizes(tp_size=2), 8, [0, 1, 2, 3]),
                (DDPConfig(), ParallelismSizes(), 8, None),
            ],
        ),
        (
            16,
            [
                (FSDP2Config(), ParallelismSizes(pp_size=2, dp_replicate_size=2, tp_size=2, ep_size=4), 16, None),
                (MegatronFSDPConfig(zero_dp_strategy=2), ParallelismSizes(dp_size=4, cp_size=2, tp_size=2), 16, None),
            ],
        ),
    ],
)
def test_fake_backend_filestore_mesh_parity(
    world_size: int,
    cases: list[tuple[FSDP2Config | MegatronFSDPConfig | DDPConfig, ParallelismSizes, int, list[int] | None]],
    tmp_path: Path,
) -> None:
    store = dist.FileStore(str(tmp_path / f"fake-store-{world_size}"), 1)
    dist.init_process_group("fake", store=store, rank=0, world_size=world_size)
    try:
        for strategy, sizes, case_world_size, ranks in cases:
            _assert_mesh_parity(strategy, sizes, world_size=case_world_size, ranks=ranks)
    finally:
        dist.destroy_process_group()


def _gloo_parity_worker(rank: int, world_size: int, init_file: str) -> None:
    store = dist.FileStore(init_file, world_size)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
    try:
        cases = [
            (FSDP2Config(), ParallelismSizes(tp_size=2, ep_size=2), world_size, None),
            (FSDP2Config(), ParallelismSizes(dp_size=4, dp_replicate_size=2), world_size, None),
            (FSDP2Config(), ParallelismSizes(tp_size=2), world_size, [0, 1]),
            # Exercises separate-mesh KD split (world_size=teacher_size, ranks=(2, 3)).
            (FSDP2Config(), ParallelismSizes(tp_size=2), 2, [2, 3]),
            (MegatronFSDPConfig(zero_dp_strategy=2), ParallelismSizes(cp_size=2, tp_size=2), world_size, None),
            (DDPConfig(), ParallelismSizes(), world_size, None),
        ]
        for strategy, sizes, case_world_size, ranks in cases:
            _assert_mesh_parity(strategy, sizes, world_size=case_world_size, ranks=ranks)

        # Unsorted rank subsets must be rejected before creating any process groups.
        with pytest.raises(ValueError, match="strictly ascending"):
            _create_device_meshes(
                FSDP2Config(),
                ParallelismSizes(cp_size=2, ep_size=2),
                world_size=world_size,
                ranks=(3, 1),
            )

        # Non-contiguous strictly ascending subset (1, 3) with inferred DP=1 must keep
        # DeviceMesh coordinates and torch.distributed process-group local ranks aligned.
        sub_mesh, sub_moe = _create_device_meshes(
            FSDP2Config(),
            ParallelismSizes(cp_size=2, ep_size=2),
            world_size=world_size,
            ranks=(1, 3),
        )
        assert sub_mesh is not None
        assert sub_moe is not None
        if rank in (1, 3):
            expected_local = 0 if rank == 1 else 1
            for group in (
                sub_mesh[MeshAxisName.CP].get_group(),
                sub_moe[MeshAxisName.EP].get_group(),
                get_flat_mesh(sub_mesh, MeshAxisName.DP_CP).get_group(),
                get_flat_mesh(sub_mesh, MeshAxisName.DP_SHARD_CP).get_group(),
            ):
                assert dist.get_process_group_ranks(group) == [1, 3]
                assert dist.get_group_rank(group, rank) == expected_local
            assert sub_mesh[MeshAxisName.CP].get_local_rank() == expected_local
            assert sub_moe[MeshAxisName.EP].get_local_rank() == expected_local
        dist.barrier()
    finally:
        dist.destroy_process_group()


# Over the default 5s budget on purpose: mp.spawn starts 4 worker processes that each re-import torch from scratch.
@pytest.mark.timeout(70)
def test_gloo_runtime_mesh_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    if sys.platform == "darwin" and "GLOO_SOCKET_IFNAME" not in os.environ:
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0")
    world_size = 4
    mp.spawn(_gloo_parity_worker, args=(world_size, str(tmp_path / "rendezvous")), nprocs=world_size, join=True)
