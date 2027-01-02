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

"""CPU-only multi-rank tests for collective safety in checkpoint lifecycle."""

from __future__ import annotations

import threading
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from nemo_automodel.components.checkpoint.checkpointing import (
    Checkpointer,
    _ensure_dirs,
    _ensure_shared_dirs,
)
from nemo_automodel.components.checkpoint.lifecycle import (
    CheckpointLifecycle,
    _collective_device,
    any_participant_reported,
    run_coordinator_step,
)

_PARTIAL_VISIBILITY_MSG = "not visible on every participating rank"


class _SimulatedDistWorld:
    """In-process multi-thread collective simulator with strict deadlock detection."""

    def __init__(self, world_size: int = 2, backend: str = "gloo", timeout: float = 5.0) -> None:
        self.world_size = world_size
        self.backend = backend
        self._barrier = threading.Barrier(world_size, timeout=timeout)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._reduce_vals: list[int] = []

    def rank(self, group=None) -> int:
        return self._local.rank

    def get_backend(self, group=None) -> str:
        return self.backend

    def all_reduce(self, tensor: torch.Tensor, op=None, group=None) -> None:
        assert op == torch.distributed.ReduceOp.MAX, f"unexpected op: {op}"
        if "gloo" in self.backend:
            assert tensor.device.type == "cpu", f"gloo cannot reduce non-CPU tensor: {tensor.device}"
        with self._lock:
            self._reduce_vals.append(int(tensor.item()))
        self._barrier.wait()
        reduced = max(self._reduce_vals)
        tensor.fill_(reduced)
        self._barrier.wait()
        if self._local.rank == 0:
            self._reduce_vals.clear()
        self._barrier.wait()

    def barrier(self, group=None) -> None:
        self._barrier.wait()

    def run(self, monkeypatch: pytest.MonkeyPatch, fn):
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True, raising=False)
        monkeypatch.setattr(torch.distributed, "get_rank", self.rank, raising=False)
        monkeypatch.setattr(torch.distributed, "get_backend", self.get_backend, raising=False)
        monkeypatch.setattr(torch.distributed, "all_reduce", self.all_reduce, raising=False)
        monkeypatch.setattr(torch.distributed, "barrier", self.barrier, raising=False)

        results = {}
        errors = {}

        def _worker(rank: int) -> None:
            self._local.rank = rank
            try:
                results[rank] = fn(rank)
            except (Exception, SystemExit) as exc:
                errors[rank] = exc
                self._barrier.abort()

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(self.world_size)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        return results, errors


def _make_lifecycle(ckpt_root: Path) -> CheckpointLifecycle:
    config = SimpleNamespace(checkpoint_dir=str(ckpt_root), max_recent_checkpoints=None)
    return CheckpointLifecycle(config=config, process_group=None)  # type: ignore[arg-type]


@pytest.mark.parametrize("missing_ranks", [set(), {1}, {0}, {0, 1}])
def test_validate_checkpoint_dir_exists_collective_visibility(tmp_path, monkeypatch, missing_ranks):
    existing = tmp_path / "epoch_0_step_10"
    existing.mkdir()
    absent = tmp_path / "epoch_0_step_missing"
    world = _SimulatedDistWorld(world_size=2)

    def _run(rank: int):
        lifecycle = _make_lifecycle(tmp_path)
        target = str(absent if rank in missing_ranks else existing)
        try:
            lifecycle.validate_checkpoint_dir_exists(target, "epoch_0_step_10")
            return None
        except FileNotFoundError as exc:
            return exc

    results, errors = world.run(monkeypatch, _run)
    assert not errors
    if not missing_ranks:
        assert results == {0: None, 1: None}
    else:
        assert isinstance(results[0], FileNotFoundError)
        assert isinstance(results[1], FileNotFoundError)
        if 0 not in missing_ranks:
            assert _PARTIAL_VISIBILITY_MSG in str(results[0])


def test_collective_device_and_any_participant_reported_respect_backend(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True, raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3, raising=False)

    for cpu_backend in ("gloo", "cpu:gloo", "cpu:gloo,cuda:nccl", "mpi", "ccl", "fake"):
        monkeypatch.setattr(torch.distributed, "get_backend", lambda group=None, b=cpu_backend: b, raising=False)
        assert _collective_device(None) == torch.device("cpu")

    seen_devices: list[torch.device] = []
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group=None: "gloo", raising=False)
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, op=None, group=None: seen_devices.append(tensor.device),
        raising=False,
    )
    assert any_participant_reported(True, process_group=None) is True
    assert seen_devices == [torch.device("cpu")]

    for cuda_backend in ("nccl", "cuda:nccl"):
        monkeypatch.setattr(torch.distributed, "get_backend", lambda group=None, b=cuda_backend: b, raising=False)
        assert _collective_device(None) == torch.device("cuda", 3)

    monkeypatch.setattr(torch.distributed, "get_backend", lambda group=None: "undefined", raising=False)
    for cfg in ("nccl", "cuda:nccl"):
        monkeypatch.setattr(torch.distributed, "get_backend_config", lambda group=None, c=cfg: c, raising=False)
        assert _collective_device(None) == torch.device("cuda", 3)
    for cfg in ("cpu:gloo", "cpu:gloo,cuda:nccl"):
        monkeypatch.setattr(torch.distributed, "get_backend_config", lambda group=None, c=cfg: c, raising=False)
        assert _collective_device(None) == torch.device("cpu")


def test_run_coordinator_step_propagates_errors_and_preserves_hooks(tmp_path, monkeypatch):
    for exc_factory, expected_rank0 in (
        (lambda: OSError("disk full"), RuntimeError),
        (lambda: SystemExit(2), SystemExit),
    ):
        world = _SimulatedDistWorld(world_size=2)

        def _run(rank: int, make_exc=exc_factory):
            try:
                run_coordinator_step(lambda: (_ for _ in ()).throw(make_exc()), description="write metadata")
                return None
            except (Exception, SystemExit) as exc:
                return exc

        results, errors = world.run(monkeypatch, _run)
        assert not errors
        assert isinstance(results[0], expected_rank0)
        if expected_rank0 is RuntimeError:
            assert isinstance(results[0].__cause__, OSError)
        assert isinstance(results[1], RuntimeError) and "Failed to write metadata" in str(results[1])

    # Coordinator log failure after reduction must not deadlock peers.
    world_log = _SimulatedDistWorld(world_size=2)
    monkeypatch.setattr(
        "nemo_automodel.components.checkpoint.lifecycle.logger.error",
        MagicMock(side_effect=OSError("log disk full")),
    )

    def _run_log_fail(rank: int):
        try:
            run_coordinator_step(lambda: (_ for _ in ()).throw(OSError("ckpt disk full")), description="write")
            return None
        except (Exception, SystemExit) as exc:
            return exc

    log_res, log_err = world_log.run(monkeypatch, _run_log_fail)
    assert not log_err
    assert isinstance(log_res[0], OSError) and "log disk full" in str(log_res[0])
    assert isinstance(log_res[1], RuntimeError) and "Failed to write" in str(log_res[1])

    # CheckpointLifecycle.run_coordinator_step must honor subclass/monkeypatched hooks.
    lifecycle = _make_lifecycle(tmp_path)
    hook_calls: list[bool] = []
    monkeypatch.setattr(lifecycle, "_is_coordinator", lambda: False)
    monkeypatch.setattr(lifecycle, "_any_participant_reported", lambda r: hook_calls.append(r) or False)
    ran = []
    lifecycle.run_coordinator_step(lambda: ran.append(True), description="hooked step")
    assert ran == [] and hook_calls == [False]


def test_peft_do_save_and_ensure_dirs_collective_safety(tmp_path, monkeypatch):
    # 1. PEFT _do_save: single-process preserves original exception directly.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False, raising=False)
    monkeypatch.setattr(
        "nemo_automodel.components.checkpoint.checkpointing._save_safetensors",
        MagicMock(side_effect=OSError("readonly fs")),
    )
    ckptr = MagicMock(spec=Checkpointer)
    ckptr.config = SimpleNamespace(is_peft=True, is_async=False)
    ckptr.process_group = None
    with pytest.raises(OSError, match="readonly fs"):
        Checkpointer._do_save(ckptr, {"lora.weight": torch.ones(2)}, str(tmp_path / "model"))

    # 2. PEFT _do_save: distributed happy path runs only on rank 0; failure aborts both ranks.
    saved: list[int] = []
    monkeypatch.setattr(
        "nemo_automodel.components.checkpoint.checkpointing._save_safetensors",
        lambda sd, p: saved.append(1),
    )
    world_ok = _SimulatedDistWorld(world_size=2)
    _, err_ok = world_ok.run(
        monkeypatch,
        lambda rank: Checkpointer._do_save(ckptr, {"lora.weight": torch.ones(2)}, str(tmp_path / "model")),
    )
    assert not err_ok and saved == [1]

    monkeypatch.setattr(
        "nemo_automodel.components.checkpoint.checkpointing._save_safetensors",
        MagicMock(side_effect=OSError("disk full")),
    )
    world_fail = _SimulatedDistWorld(world_size=2)

    def _run_peft_fail(rank: int):
        try:
            Checkpointer._do_save(ckptr, {"lora.weight": torch.ones(2)}, str(tmp_path / "model"))
            return None
        except RuntimeError as exc:
            return exc

    res_fail, err_fail = world_fail.run(monkeypatch, _run_peft_fail)
    assert not err_fail
    assert isinstance(res_fail[0], RuntimeError) and "save PEFT adapter" in str(res_fail[0])
    assert isinstance(res_fail[1], RuntimeError) and "save PEFT adapter" in str(res_fail[1])

    # 3. _ensure_dirs (rank 1 fails) and _ensure_shared_dirs (rank 0 fails) abort without deadlock.
    for fn, fail_rank in ((_ensure_dirs, 1), (_ensure_shared_dirs, 0)):
        world_dir = _SimulatedDistWorld(world_size=2)

        def _fake_create(*dirs, _w=world_dir, _fr=fail_rank):
            if _w.rank() == _fr:
                raise PermissionError("mkdir denied")

        monkeypatch.setattr("nemo_automodel.components.checkpoint.checkpointing._create_dirs", _fake_create)

        def _run_dir(rank: int, _fn=fn):
            try:
                _fn(str(tmp_path / "d"))
                return None
            except (PermissionError, RuntimeError) as exc:
                return exc

        d_res, d_err = world_dir.run(monkeypatch, _run_dir)
        assert not d_err
        assert isinstance(d_res[fail_rank], PermissionError)
        assert isinstance(d_res[1 - fail_rank], RuntimeError)


def _gloo_lifecycle_worker(rank: int, world_size: int, store_path: str, root_dir: str) -> None:
    store = torch.distributed.FileStore(store_path, world_size)
    torch.distributed.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        root = Path(root_dir)
        lifecycle = _make_lifecycle(root)
        present = root / "epoch_0_step_10"
        missing = root / "epoch_0_step_absent"

        def _expect(fn, exc_type: type[BaseException], needle: str) -> None:
            try:
                fn()
            except exc_type as exc:
                assert needle in str(exc), f"rank {rank} unexpected error: {exc}"
            else:
                raise AssertionError(f"rank {rank} did not raise {exc_type.__name__} ({needle})")

        lifecycle.validate_checkpoint_dir_exists(str(present), "epoch_0_step_10")

        target = str(present if rank == 0 else missing)
        needle = _PARTIAL_VISIBILITY_MSG if rank == 0 else "does not exist"
        _expect(lambda: lifecycle.validate_checkpoint_dir_exists(target, "epoch_0_step_10"), FileNotFoundError, needle)

        marker = root / "coord_written.txt"
        lifecycle.run_coordinator_step(lambda: marker.write_text("ok", encoding="utf-8"), description="write marker")
        assert marker.read_text(encoding="utf-8") == "ok"

        _expect(
            lambda: lifecycle.run_coordinator_step(
                lambda: (_ for _ in ()).throw(OSError("disk full")), description="flush metadata"
            ),
            RuntimeError,
            "Failed to flush metadata",
        )

        shared_dir = root / "shared_dcp"
        _ensure_shared_dirs(str(shared_dir))
        assert shared_dir.is_dir()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def test_real_gloo_multiprocess_checkpoint_lifecycle(tmp_path):
    if not (torch.distributed.is_available() and torch.distributed.is_gloo_available()):
        pytest.skip("torch.distributed gloo backend is not available")

    (tmp_path / "epoch_0_step_10").mkdir()
    store_path = str(tmp_path / "gloo_store")
    torch.multiprocessing.spawn(_gloo_lifecycle_worker, args=(2, store_path, str(tmp_path)), nprocs=2, join=True)
