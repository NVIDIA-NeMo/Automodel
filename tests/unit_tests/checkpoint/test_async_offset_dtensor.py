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

"""Regression tests for async DCP staging of DTensors with non-zero storage offsets."""

from __future__ import annotations

import os
import socket
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from torch.distributed.checkpoint.staging import DefaultStager, StagingOptions
from torch.distributed.checkpoint.state_dict_saver import AsyncCheckpointerType
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from nemo_automodel.components.checkpoint.checkpointing import (
    Checkpointer,
    CheckpointingConfig,
    _materialize_offset_dtensors_for_async_save,
)

pytestmark = pytest.mark.cpu_only


class _ThreadAsyncCheckpointerType:
    """Redirect PROCESS to THREAD in unit tests so PyTorch does not leave a persistent daemon process."""

    PROCESS = AsyncCheckpointerType.THREAD
    THREAD = AsyncCheckpointerType.THREAD


def _cpu_stager() -> DefaultStager:
    return DefaultStager(StagingOptions(False, False, False, False))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _single_rank_gloo_context() -> tuple[DeviceMesh, bool, dict[str, str | None]]:
    saved_env = {key: os.environ.get(key) for key in ("MASTER_ADDR", "MASTER_PORT", "GLOO_SOCKET_IFNAME")}
    if dist.is_initialized():
        mesh = init_device_mesh("cpu", (1,))
        return mesh, False, saved_env
    port = _free_port()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if os.name == "posix":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group("gloo", rank=0, world_size=1, timeout=timedelta(seconds=30))
    mesh = init_device_mesh("cpu", (1,))
    return mesh, True, saved_env


def _restore_env(saved_env: dict[str, str | None]) -> None:
    for key, val in saved_env.items():
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = val


def _make_cpu_async_checkpointer(out_dir: str, dp_rank: int = 0) -> Checkpointer:
    config = CheckpointingConfig(
        enabled=True,
        checkpoint_dir=out_dir,
        model_save_format="safetensors",
        model_cache_dir=os.path.join(out_dir, "cache"),
        model_repo_id="test/model",
        save_consolidated="false",
        is_peft=False,
        is_async=True,
    )
    config.is_async = True
    with patch("nemo_automodel.components.checkpoint.checkpointing.DefaultStager", side_effect=_cpu_stager):
        return Checkpointer(config, dp_rank=dp_rank, tp_rank=0, pp_rank=0, moe_mesh=None)


def test_materialize_offset_dtensors_clones_only_offset_views() -> None:
    mesh, owns_pg, saved_env = _single_rank_gloo_context()
    try:
        base = torch.arange(12.0).reshape(4, 3)
        replicated = distribute_tensor(base, mesh, [Replicate()])
        offset_view = replicated[1:3]
        assert offset_view.storage_offset() > 0

        plain_view = base[1:3]
        assert plain_view.storage_offset() > 0

        nested_orig = {"inner": [offset_view], "pair": (replicated, offset_view)}
        state = {
            "zero_offset": replicated,
            "alpha_post": offset_view,
            "plain": plain_view,
            "nested": nested_orig,
            "meta": "keep",
        }

        if hasattr(torch._C, "_has_storage_data"):
            assert _materialize_offset_dtensors_for_async_save(state) is state
            return

        materialized = _materialize_offset_dtensors_for_async_save(state)

        assert materialized is not state
        assert materialized["zero_offset"] is replicated
        assert materialized["plain"] is plain_view
        assert materialized["meta"] == "keep"
        assert isinstance(materialized["alpha_post"], DTensor)
        assert materialized["alpha_post"].storage_offset() == 0
        assert materialized["alpha_post"].placements == offset_view.placements
        assert torch.equal(materialized["alpha_post"].to_local(), offset_view.to_local())
        # Caller containers are not mutated.
        assert state["alpha_post"] is offset_view
        assert state["nested"] is nested_orig
        assert materialized["nested"] is not nested_orig
        assert materialized["nested"]["inner"][0].storage_offset() == 0
        assert torch.equal(materialized["nested"]["inner"][0].to_local(), offset_view.to_local())
        assert materialized["nested"]["pair"][0] is replicated
        assert materialized["nested"]["pair"][1].storage_offset() == 0
        assert torch.equal(materialized["nested"]["pair"][1].to_local(), offset_view.to_local())
    finally:
        if owns_pg:
            dist.destroy_process_group()
        _restore_env(saved_env)


def test_materialize_offset_dtensors_preserves_identity_when_nothing_cloned() -> None:
    mesh, owns_pg, saved_env = _single_rank_gloo_context()
    try:
        base = torch.arange(6.0).reshape(2, 3)
        dt = distribute_tensor(base, mesh, [Replicate()])
        state = {"a": dt, "b": base, "c": (1, "x")}
        assert _materialize_offset_dtensors_for_async_save(state) is state
    finally:
        if owns_pg:
            dist.destroy_process_group()
        _restore_env(saved_env)


def test_materialize_offset_dtensors_noop_when_storage_data_probe_exists() -> None:
    class _FakeC:
        @staticmethod
        def _has_storage_data(x: torch.Tensor) -> bool:
            return False

    sentinel_dt = object()
    state = {"view": sentinel_dt}
    with patch.object(torch, "_C", _FakeC):
        assert _materialize_offset_dtensors_for_async_save(state) is state


def test_async_do_save_roundtrip_with_offset_dtensor_views(tmp_path) -> None:
    mesh, owns_pg, saved_env = _single_rank_gloo_context()
    try:
        checkpointer = _make_cpu_async_checkpointer(str(tmp_path))
        try:
            full = torch.arange(12.0).reshape(4, 3)
            full_dt = distribute_tensor(full, mesh, [Shard(0)]).redistribute(mesh, [Replicate()])
            alpha_pre = full_dt[0:1]
            alpha_post = full_dt[1:2]
            alpha_res = full_dt[2:3]
            assert alpha_post.storage_offset() > 0
            assert alpha_res.storage_offset() > 0

            ckpt_dir = tmp_path / "step_1" / "model"
            ckpt_dir.mkdir(parents=True)
            # Use thread upload executor to avoid leaving PyTorch's persistent PROCESS daemon in pytest.
            with patch(
                "nemo_automodel.components.checkpoint.checkpointing.AsyncCheckpointerType",
                _ThreadAsyncCheckpointerType,
            ):
                future = checkpointer._do_save(
                    {"alpha_pre": alpha_pre, "alpha_post": alpha_post, "alpha_res": alpha_res},
                    str(ckpt_dir),
                )
            assert future is not None
            future.result()

            loaded = {
                "alpha_pre": distribute_tensor(torch.zeros(1, 3), mesh, [Replicate()]),
                "alpha_post": distribute_tensor(torch.zeros(1, 3), mesh, [Replicate()]),
                "alpha_res": distribute_tensor(torch.zeros(1, 3), mesh, [Replicate()]),
            }
            dcp.load(loaded, checkpoint_id=str(ckpt_dir))
            assert torch.equal(loaded["alpha_pre"].to_local(), full[0:1])
            assert torch.equal(loaded["alpha_post"].to_local(), full[1:2])
            assert torch.equal(loaded["alpha_res"].to_local(), full[2:3])
        finally:
            checkpointer.close()
    finally:
        if owns_pg:
            dist.destroy_process_group()
        _restore_env(saved_env)


def _distributed_offset_dtensor_worker(rank: int, world_size: int, port: int, out_dir: str) -> None:
    torch.set_num_threads(1)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if os.name == "posix":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group("gloo", rank=rank, world_size=world_size, timeout=timedelta(seconds=60))
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        # 4 experts x 6 x 5, sharded on dim 0 across ranks: each rank owns 2 local experts.
        grouped = torch.arange(world_size * 2 * 6 * 5, dtype=torch.float32).reshape(world_size * 2, 6, 5)
        sharded = distribute_tensor(grouped, mesh, [Shard(0)])
        local_grouped = sharded.to_local()

        # Per-expert DTensor views matching split_experts_weights_dtensor_aware: expert 1 starts at offset > 0.
        expert_0 = DTensor.from_local(local_grouped[0], mesh, [Shard(0)])
        expert_1 = DTensor.from_local(local_grouped[1], mesh, [Shard(0)])
        assert expert_0.storage_offset() == 0
        assert expert_1.storage_offset() > 0

        checkpointer = _make_cpu_async_checkpointer(out_dir, dp_rank=rank)
        try:
            ckpt_dir = os.path.join(out_dir, "step_1", "model")
            os.makedirs(ckpt_dir, exist_ok=True)
            with patch(
                "nemo_automodel.components.checkpoint.checkpointing.AsyncCheckpointerType",
                _ThreadAsyncCheckpointerType,
            ):
                future = checkpointer._do_save({"experts.0.w1": expert_0, "experts.1.w1": expert_1}, ckpt_dir)
            assert future is not None
            future.result()
            dist.barrier()

            loaded_0 = distribute_tensor(torch.zeros(world_size * 6, 5), mesh, [Shard(0)])
            loaded_1 = distribute_tensor(torch.zeros(world_size * 6, 5), mesh, [Shard(0)])
            dcp.load({"experts.0.w1": loaded_0, "experts.1.w1": loaded_1}, checkpoint_id=ckpt_dir)
            assert torch.equal(loaded_0.to_local(), local_grouped[0])
            assert torch.equal(loaded_1.to_local(), local_grouped[1])
        finally:
            checkpointer.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(os.name != "posix", reason="Gloo multi-process test runs on POSIX")
def test_async_do_save_distributed_sharded_expert_views(tmp_path) -> None:
    port = _free_port()
    mp.spawn(_distributed_offset_dtensor_worker, args=(2, port, str(tmp_path)), nprocs=2, join=True)
