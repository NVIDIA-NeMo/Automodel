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

from __future__ import annotations

import importlib
import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def patch_torch_distributed(monkeypatch, request):
    """
    Automatically patch torch.cuda and torch.distributed for legacy unit tests.

    Tests whose name starts with ``test_real_`` opt out of stubs so they can
    exercise unmocked PyTorch CPU/CUDA guards and real multi-rank Gloo groups.
    """
    if request.function.__name__.startswith("test_real_"):
        return

    # CUDA stubs
    if not hasattr(torch, "cuda"):
        torch.cuda = types.SimpleNamespace()

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None, raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu", raising=False)

    # Distributed stubs
    dist_stub = types.ModuleType("torch.distributed")

    # Minimal API surface that NeMo timers touch
    dist_stub.is_available = lambda: False
    dist_stub.get_world_size = lambda group=None: 1
    dist_stub.get_rank = lambda group=None: 0
    dist_stub.barrier = lambda group=None: None
    dist_stub.is_initialized = lambda: False  # helps _get_default_group check
    dist_stub.get_backend = lambda group=None: "gloo"

    def _all_gather(dest: torch.Tensor, src: torch.Tensor, group: Any = None):  # noqa: D401
        """
        Dummy all_gather / all_gather_into_tensor implementation for world_size=1.
        """
        dest.copy_(src)

    # Provide both APIs that the library may request.
    dist_stub.all_gather_into_tensor = _all_gather
    dist_stub._all_gather_base = _all_gather

    monkeypatch.setattr(torch, "distributed", dist_stub, raising=False)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist_stub)

    # Import the module *after* stubs are in place so it picks them up.
    # Force reload in case it was imported by another test module
    global timers_mod
    if "nemo_automodel.components.training.timers" in sys.modules:
        timers_mod = importlib.reload(sys.modules["nemo_automodel.components.training.timers"])
    else:
        timers_mod = importlib.import_module("nemo_automodel.components.training.timers")
    # Re-export so tests can use a short alias.
    globals().update(
        {
            "Timer": timers_mod.Timer,
            "DummyTimer": timers_mod.DummyTimer,
            "Timers": timers_mod.Timers,
        }
    )


# Individual unit tests
def test_dummy_timer_raises_on_elapsed():
    """DummyTimer.elapsed must raise to prevent accidental use."""
    dummy = DummyTimer()  # noqa: F821
    with pytest.raises(Exception):
        _ = dummy.elapsed()


def test_timer_basic_start_stop_elapsed():
    """
    Timer should accumulate elapsed time correctly between explicit
    start() and stop() calls.
    """
    t = Timer("unit-test")  # noqa: F821
    t.start()
    time.sleep(0.02)
    t.stop()

    measured = t.elapsed(reset=False)  # do not reset so we can re-query
    assert measured > 0.0
    # 20 ms sleep + small overhead. Expect < 100 ms on normal CI machines.
    assert measured < 0.1


def test_timer_double_start_fails():
    """Calling start() twice without an intermediate stop() must assert."""
    t = Timer("unit-test-double-start")  # noqa: F821
    t.start()
    with pytest.raises(AssertionError):
        t.start()


def test_timer_elapsed_resets_properly():
    """
    elapsed(reset=True) should zero the internal counter while leaving
    _active_time untouched.
    """
    t = Timer("reset-test")  # noqa: F821
    t.start()
    time.sleep(0.01)
    t.stop()

    first = t.elapsed(reset=True)
    second = t.elapsed(reset=False)  # should be 0 because of previous reset
    assert first > 0.0
    assert second == 0.0
    # active_time aggregates all usage and must still be >= first
    assert t.active_time() >= first


def test_timers_collection_and_logging(monkeypatch, capsys):
    """
    End-to-end test of the Timers container:
      * creating timers via __call__
      * automatic DummyTimer routing based on log_level
      * string generation / stdout logging
    """
    timers = Timers(log_level=1, log_option="max")  # noqa: F821

    dummy = timers("foo", log_level=2)
    assert isinstance(dummy, DummyTimer)  # noqa: F821

    # log_level within threshold → real Timer
    real_timer = timers("bar", log_level=1)
    real_timer.start()
    time.sleep(0.015)
    real_timer.stop()

    # Ask Timers to print.  Rank==0 under the stub.
    timers.log(names=["bar"], normalizer=1.0, reset=True)

    captured = capsys.readouterr().out
    # Expect the name and the word "max" in the printed string.
    assert "bar" in captured
    assert "max" in captured.lower()


def test_timer_context_manager_with_barrier_and_restart():
    """
    Using Timer as a context manager should start/stop automatically. When elapsed is called
    while the timer is running with barrier=True, it should stop, report, reset, and restart.
    """
    t = Timer("cm-barrier")  # noqa: F821
    t.set_barrier_group(object())
    # Use context manager with barrier
    with t.with_barrier(True):
        time.sleep(0.01)
        # Call elapsed while started; should handle stop/reset/restart internally
        e = t.elapsed(reset=True, barrier=True)
        assert e > 0.0
        time.sleep(0.005)
    # After exiting context, timer is stopped; elapsed without reset keeps value 0 due to prior reset
    assert t.elapsed(reset=False) >= 0.0


def test_dummy_timer_noops_and_active_time_raises():
    dummy = DummyTimer()  # noqa: F821
    # start/stop/reset should be no-ops
    dummy.start()
    dummy.stop()
    dummy.reset()
    # active_time should raise
    with pytest.raises(Exception):
        _ = dummy.active_time()


def test_timers_call_existing_mismatch_and_dummy_with_barrier():
    timers = Timers(log_level=1, log_option="max")  # noqa: F821
    timers("same", log_level=1)
    # Calling again with different log_level should assert
    with pytest.raises(AssertionError):
        _ = timers("same", log_level=0)
    # Requesting a timer above allowed level returns DummyTimer and should support barrier via context
    dt = timers("dummy", log_level=2, barrier=True)
    assert isinstance(dt, DummyTimer)  # noqa: F821
    # Ensure context manager path exercises __enter__/__exit__ on DummyTimer
    with dt:
        pass


def test_get_all_timers_string_variants_and_names_none():
    # max/minmax
    timers_max = Timers(log_level=2, log_option="max")  # noqa: F821
    a = timers_max("a", log_level=1)
    a.start()
    time.sleep(0.005)
    a.stop()
    out_max = timers_max.get_all_timers_string(names=None, normalizer=1.0, reset=True, barrier=False)
    assert out_max is not None and "max" in out_max.lower()

    timers_minmax = Timers(log_level=2, log_option="minmax")  # noqa: F821
    b = timers_minmax("b", log_level=1)
    b.start()
    time.sleep(0.003)
    b.stop()
    out_minmax = timers_minmax.get_all_timers_string(names=["b"], normalizer=1.0, reset=True, barrier=False)
    assert out_minmax is not None and "(" in out_minmax and ")" in out_minmax

    # all-ranks string: when no timers recorded for provided names, should return None
    timers_all = Timers(log_level=2, log_option="all")  # noqa: F821
    none_out = timers_all.get_all_timers_string(names=["missing"], normalizer=1.0, reset=True, barrier=False)
    assert none_out is None

    # all-ranks string with an existing timer
    c = timers_all("c", log_level=1)
    c.start()
    time.sleep(0.002)
    c.stop()
    out_all = timers_all.get_all_timers_string(names=["c"], normalizer=1.0, reset=True, barrier=False)
    assert out_all is not None and "times across ranks" in out_all


def test_timers_write_and_wandb():
    timers = Timers(log_level=2, log_option="max")  # noqa: F821
    t = timers("write", log_level=1)
    t.start()
    time.sleep(0.004)
    t.stop()

    added = []

    class TBWriter:
        def add_scalar(self, name, value, iteration):
            added.append((name, value, iteration))

    tb = TBWriter()
    timers.write(names=["write"], writer=tb, iteration=5)
    assert any(n == "write-time" and i == 5 for (n, _, i) in added)

    logged = []

    class WBWriter:
        def log(self, data, iteration):
            logged.append((data, iteration))

    wb = WBWriter()
    timers.write_to_wandb(names=["write"], writer=wb, iteration=7)


def test_reload_uses_legacy_all_gather_when_torch_version_old(monkeypatch):
    # Force version check to return False and reload module
    import nemo_automodel.shared.import_utils as iu

    monkeypatch.setattr(iu, "is_torch_min_version", lambda v, check_equality=True: False, raising=False)

    mod = importlib.reload(importlib.import_module("nemo_automodel.components.training.timers"))
    # Under our fixture, both APIs point to the same stub function but attribute must resolve to _all_gather_base
    assert getattr(torch.distributed, "_all_gather_base") is mod.dist_all_gather_func

    # Restore original module state for subsequent tests
    importlib.reload(mod)


def test_existing_timer_with_barrier_return_path():
    timers = Timers(log_level=2, log_option="max")  # noqa: F821
    t1 = timers("exist", log_level=1)
    # Re-call with barrier=True should return same instance (with context barrier configured)
    t2 = timers("exist", barrier=True)
    assert t1 is t2


def test_default_log_level_is_max_value_timer_created():
    timers = Timers(log_level=2, log_option="max")  # noqa: F821
    # No log_level provided should default to _max_log_level and create a real Timer
    t = timers("no_level")
    assert isinstance(t, Timer)  # noqa: F821


def test_barrier_true_path_in_get_elapsed_time_all_ranks():
    timers = Timers(log_level=2, log_option="all")  # noqa: F821
    t = timers("barrier_ranks", log_level=1)
    t.start()
    time.sleep(0.002)
    t.stop()
    out = timers.get_all_timers_string(names=["barrier_ranks"], barrier=True)
    assert out is not None


def test_minmax_returns_none_when_no_timers_present():
    timers = Timers(log_level=2, log_option="minmax")  # noqa: F821
    out = timers.get_all_timers_string(names=["does_not_exist"], normalizer=1.0, reset=True, barrier=False)
    assert out is None


def _reload_real_timers_module():
    import nemo_automodel.components.training.timers as mod

    return importlib.reload(mod)


def test_real_timer_base_exit_preserves_barrier_parity_on_exception_and_resets_flag(monkeypatch):
    """Exiting TimerBase normally or via an exception executes the same stop barrier and resets _context_barrier."""
    mod = _reload_real_timers_module()
    barrier_calls: list[Any] = []
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: barrier_calls.append(group))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    timers = mod.Timers(log_level=2, log_option="max")
    # Normal path records entry + exit barriers (2 calls).
    with timers("read", log_level=1, barrier=True):
        assert len(barrier_calls) == 1
    assert len(barrier_calls) == 2

    # Exception path (e.g., iterator StopIteration on one rank) must also record entry + exit barriers (2 calls).
    barrier_calls.clear()
    with pytest.raises(StopIteration):
        with timers("read", log_level=1, barrier=True):
            assert len(barrier_calls) == 1
            raise StopIteration
    assert len(barrier_calls) == 2

    read_timer = timers._timers["read"]
    assert read_timer._context_barrier is False

    # Subsequent context entry without barrier=True must not trigger barrier.
    with read_timer:
        pass
    assert len(barrier_calls) == 2

    # _context_barrier still resets to False if stop() itself raises.
    def _failing_barrier(group=None) -> None:
        raise RuntimeError("barrier boom")

    read_timer._context_barrier = True
    read_timer._started = True
    monkeypatch.setattr(torch.distributed, "barrier", _failing_barrier)
    with pytest.raises(RuntimeError, match="barrier boom"):
        read_timer.__exit__(None, None, None)
    assert read_timer._context_barrier is False


def test_real_timer_cpu_safe_and_monotonic_against_ntp_jump(monkeypatch):
    """Timer skips CUDA sync when CUDA is unavailable and resists NTP wall-clock jumps."""
    mod = _reload_real_timers_module()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def _forbid_cuda_sync() -> None:
        raise AssertionError("torch.cuda.synchronize must not be called when CUDA is unavailable")

    monkeypatch.setattr(torch.cuda, "synchronize", _forbid_cuda_sync)

    wall_times = iter([1_700_000_000.0, 1_699_999_000.0])  # -1000s backward NTP jump
    monkeypatch.setattr(time, "time", lambda: next(wall_times))

    t = mod.Timer("monotonic")
    t.start()
    time.sleep(0.005)
    t.stop()

    measured = t.elapsed(reset=True)
    assert measured > 0.0


@pytest.mark.parametrize(
    ("backend", "cuda_avail", "expected"),
    [
        ("gloo", False, torch.device("cpu")),
        ("gloo", True, torch.device("cpu")),
        ("fake", False, torch.device("cpu")),
        ("nccl", True, torch.device("cuda", 0)),
        ("nccl", False, torch.device("cuda")),
        ("cpu:gloo,cuda:nccl", False, torch.device("cpu")),
        ("cpu:gloo,cuda:nccl", True, torch.device("cuda", 0)),
        ("cuda:nccl,cpu:gloo", True, torch.device("cuda", 0)),
    ],
)
def test_real_get_gather_device_backends(monkeypatch, backend: str, cuda_avail: bool, expected: torch.device):
    """_get_gather_device resolves plain and composite NCCL/Gloo backend strings."""
    mod = _reload_real_timers_module()
    monkeypatch.setattr(torch.distributed, "get_backend", lambda: backend)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_avail)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    assert mod._get_gather_device() == expected


def test_real_get_gather_device_rejects_unsupported_backend(monkeypatch):
    """_get_gather_device raises RuntimeError for unknown distributed backends."""
    mod = _reload_real_timers_module()
    monkeypatch.setattr(torch.distributed, "get_backend", lambda: "mpi")

    with pytest.raises(RuntimeError, match="Unsupported distributed backend"):
        mod._get_gather_device()


def test_real_timers_uninitialized_and_empty_names(capsys):
    """Timers handles uninitialized distributed state and empty names without collectives."""
    mod = _reload_real_timers_module()
    assert not torch.distributed.is_initialized()

    timers = mod.Timers(log_level=2, log_option="all")
    with timers("step", log_level=1):
        time.sleep(0.005)

    empty = timers._get_elapsed_time_all_ranks([], reset=False, barrier=True)
    assert empty.shape == (1, 0)
    assert empty.dtype == torch.float32
    assert empty.device == torch.device("cpu")

    gathered = timers._get_elapsed_time_all_ranks(["step", "missing"], reset=False, barrier=True)
    assert gathered.shape == (1, 2)
    assert gathered.dtype == torch.float32
    assert gathered.device == torch.device("cpu")
    assert gathered[0, 0].item() > 0.0
    assert gathered[0, 1].item() == 0.0

    timers.log(names=["step"], normalizer=1.0, reset=True)
    captured = capsys.readouterr().out
    assert "step" in captured
    assert "rank  0" in captured


def test_real_timers_all_gather_non_aliasing_barrier_and_cpu_return(monkeypatch):
    """_get_elapsed_time_all_ranks uses non-aliasing buffers, honors barrier on empty names, and returns CPU."""
    mod = _reload_real_timers_module()
    barrier_calls = 0
    all_gather_calls = 0

    def _record_barrier() -> None:
        nonlocal barrier_calls
        barrier_calls += 1

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda: "gloo")
    monkeypatch.setattr(torch.distributed, "barrier", _record_barrier)

    def _inspect_all_gather(output_tensor: torch.Tensor, input_tensor: torch.Tensor) -> None:
        nonlocal all_gather_calls
        all_gather_calls += 1
        assert output_tensor.is_contiguous()
        assert input_tensor.is_contiguous()
        assert output_tensor.dtype == torch.float32
        assert input_tensor.dtype == torch.float32
        assert output_tensor.shape == (4,)
        assert input_tensor.shape == (2,)
        assert output_tensor.untyped_storage().data_ptr() != input_tensor.untyped_storage().data_ptr()
        output_tensor[:2].copy_(input_tensor)
        output_tensor[2:].copy_(input_tensor * 2.0)

    monkeypatch.setattr(mod, "dist_all_gather_func", _inspect_all_gather)

    timers = mod.Timers(log_level=2, log_option="max")
    with timers("a", log_level=1):
        time.sleep(0.005)

    # Empty names with barrier=True must still synchronize ranks while skipping all_gather.
    empty = timers._get_elapsed_time_all_ranks([], reset=False, barrier=True)
    assert empty.shape == (2, 0)
    assert empty.device == torch.device("cpu")
    assert barrier_calls == 1
    assert all_gather_calls == 0

    out = timers._get_elapsed_time_all_ranks(["a", "b"], reset=True, barrier=True)
    assert out.shape == (2, 2)
    assert out.dtype == torch.float32
    assert out.device == torch.device("cpu")
    assert out[0, 0].item() > 0.0
    assert out[1, 0].item() == pytest.approx(out[0, 0].item() * 2.0)
    assert out[0, 1].item() == 0.0
    assert barrier_calls == 2
    assert all_gather_calls == 1


def test_real_timers_fake_backend_filestore(tmp_path: Path):
    """Real PyTorch FileStore + fake backend exercises barrier and all_gather_into_tensor on CPU."""
    mod = _reload_real_timers_module()
    store = dist.FileStore(str(tmp_path / "fake_rdvz"), 2)
    dist.init_process_group(backend="fake", store=store, rank=0, world_size=2)
    try:
        timers = mod.Timers(log_level=2, log_option="max")
        with timers("step", log_level=1):
            time.sleep(0.005)

        gathered = timers._get_elapsed_time_all_ranks(["step", "missing"], reset=True, barrier=True)
        assert gathered.shape == (2, 2)
        assert gathered.dtype == torch.float32
        assert gathered.device == torch.device("cpu")

        empty = timers._get_elapsed_time_all_ranks([], reset=False, barrier=True)
        assert empty.shape == (2, 0)
        assert empty.dtype == torch.float32
        assert empty.device == torch.device("cpu")
    finally:
        dist.destroy_process_group()


def _two_rank_gloo_worker(rank: int, world_size: int, rdvz_file: str) -> None:
    """Spawned 2-rank CPU Gloo worker exercising Timers with FileStore rendezvous."""
    import os

    from nemo_automodel.components.training.timers import Timers as RealTimers

    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")

    store = dist.FileStore(rdvz_file, world_size)
    dist.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=world_size,
    )
    try:
        timers = RealTimers(log_level=2, log_option="all")
        with timers("phase_a", log_level=1):
            time.sleep(0.005 if rank == 0 else 0.08)
        with timers("phase_b", log_level=1):
            time.sleep(0.005)

        # Asymmetric StopIteration exit with barrier=True must keep both ranks synchronized.
        try:
            with timers("read", log_level=1, barrier=True):
                if rank == 0:
                    raise StopIteration
                time.sleep(0.005)
        except StopIteration:
            assert rank == 0

        gathered = timers._get_elapsed_time_all_ranks(["phase_a", "phase_b"], reset=False, barrier=True)
        assert gathered.shape == (world_size, 2)
        assert gathered.dtype == torch.float32
        assert gathered.device == torch.device("cpu")
        assert gathered[1, 0].item() > gathered[0, 0].item()
        assert gathered[1, 0].item() >= 0.05
        assert gathered[0, 1].item() > 0.0
        assert gathered[1, 1].item() > 0.0

        rendered = timers.get_all_timers_string(names=["phase_a", "phase_b"], reset=True, barrier=True)
        assert rendered is not None
        assert "phase_a:" in rendered
        assert "rank  0:" in rendered
        assert "rank  1:" in rendered

        # Empty names with barrier=True must synchronize both ranks and return [W, 0] CPU tensor.
        empty = timers._get_elapsed_time_all_ranks([], reset=True, barrier=True)
        assert empty.shape == (world_size, 0)
        assert empty.dtype == torch.float32
        assert empty.device == torch.device("cpu")
    finally:
        dist.destroy_process_group()


@pytest.mark.timeout(70)
def test_real_timers_two_rank_gloo_filestore(tmp_path: Path, monkeypatch):
    """Real 2-rank CPU Gloo test via port-free FileStore rendezvous."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    rdvz_path = tmp_path / "rendezvous"
    mp.spawn(_two_rank_gloo_worker, args=(2, str(rdvz_path)), nprocs=2, join=True)
