# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

"""Unit tests for ``destroy_global_state`` DeepEP-aware teardown ordering."""

import os

import pytest

import nemo_automodel.components.distributed.init_utils as init_utils
import nemo_automodel.components.moe.megatron.fused_a2a as fused_a2a


def _patch_common(monkeypatch, calls, *, initialized: bool):
    monkeypatch.setattr(init_utils.signal, "signal", lambda *a, **k: None)
    monkeypatch.setattr(fused_a2a, "free_buffer", lambda: calls.append("free_buffer"))
    monkeypatch.setattr(init_utils.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(init_utils.torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(init_utils.torch.distributed, "is_initialized", lambda: initialized)
    monkeypatch.setattr(init_utils.torch.distributed, "destroy_process_group", lambda: calls.append("destroy_pg"))


def test_frees_deepep_buffer_before_destroying_process_group(monkeypatch):
    # The DeepEP buffer MUST be freed before destroy_process_group(); otherwise destroy hangs on
    # DeepEP's leftover NCCL sub-group state.
    calls = []
    _patch_common(monkeypatch, calls, initialized=True)

    init_utils.destroy_global_state()

    assert calls == ["free_buffer", "destroy_pg"]


def test_frees_buffer_even_without_process_group(monkeypatch):
    # free_buffer is best-effort and still runs when no process group is initialized; the PG
    # destroy is then skipped.
    calls = []
    _patch_common(monkeypatch, calls, initialized=False)

    init_utils.destroy_global_state()

    assert calls == ["free_buffer"]


def test_buffer_free_failure_does_not_block_pg_destroy(monkeypatch):
    # A failing free_buffer (e.g. deep_ep not importable) must not prevent destroy_process_group.
    calls = []
    _patch_common(monkeypatch, calls, initialized=True)

    def _boom():
        raise RuntimeError("deep_ep unavailable")

    monkeypatch.setattr(fused_a2a, "free_buffer", _boom)

    init_utils.destroy_global_state()

    assert calls == ["destroy_pg"]


def test_initialize_distributed_already_initialized(monkeypatch):
    monkeypatch.setattr(init_utils.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(init_utils.torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(init_utils.torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(init_utils.torch.cuda, "device_count", lambda: 0)

    dist_info = init_utils.initialize_distributed(backend="gloo")
    assert isinstance(dist_info, init_utils.DistInfo)
    assert dist_info.backend == "gloo"
    assert dist_info.rank == 0
    assert dist_info.world_size == 1
    assert dist_info.device == init_utils.torch.device("cpu")
    assert dist_info.is_main is True


def _capture_nccl2_env_at_process_group_creation(monkeypatch) -> list[str | None]:
    """Stub out process-group creation and record the backend selector it would have seen."""
    seen: list[str | None] = []
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setattr(init_utils.torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(init_utils.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(
        init_utils.torch.distributed,
        "init_process_group",
        lambda **kwargs: seen.append(os.environ.get("TORCH_DIST_USE_NCCL2")),
    )
    monkeypatch.setattr(init_utils.torch.distributed, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(init_utils.torch.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(init_utils.torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(init_utils.atexit, "register", lambda fn: fn)
    return seen


def test_initialize_distributed_legacy_nccl_selects_legacy_backend(monkeypatch):
    # setenv then delenv so monkeypatch restores the variable after the test.
    monkeypatch.setenv("TORCH_DIST_USE_NCCL2", "placeholder")
    monkeypatch.delenv("TORCH_DIST_USE_NCCL2")
    seen = _capture_nccl2_env_at_process_group_creation(monkeypatch)

    init_utils.initialize_distributed(backend="nccl", legacy_nccl=True)

    assert seen == ["0"]


def test_initialize_distributed_keeps_default_backend_without_legacy_nccl(monkeypatch):
    monkeypatch.setenv("TORCH_DIST_USE_NCCL2", "placeholder")
    monkeypatch.delenv("TORCH_DIST_USE_NCCL2")
    seen = _capture_nccl2_env_at_process_group_creation(monkeypatch)

    init_utils.initialize_distributed(backend="nccl")

    assert seen == [None]
    assert "TORCH_DIST_USE_NCCL2" not in os.environ


def test_initialize_distributed_legacy_nccl_keeps_explicit_environment_value(monkeypatch):
    monkeypatch.setenv("TORCH_DIST_USE_NCCL2", "1")
    seen = _capture_nccl2_env_at_process_group_creation(monkeypatch)

    init_utils.initialize_distributed(backend="nccl", legacy_nccl=True)

    assert seen == ["1"]


def test_initialize_distributed_keeps_one_triton_cache_for_all_local_gpus(monkeypatch, tmp_path):
    inductor_cache_dirs = pytest.importorskip("torch._inductor.runtime.cache_dir_utils")
    monkeypatch.setenv("TRITON_HOME", str(tmp_path))
    monkeypatch.setenv("TRITON_CACHE_DIR", "placeholder")
    monkeypatch.delenv("TRITON_CACHE_DIR")
    _capture_nccl2_env_at_process_group_creation(monkeypatch)

    init_utils.initialize_distributed(backend="nccl")

    triton_default = os.path.join(str(tmp_path), ".triton", "cache")
    assert os.environ["TRITON_CACHE_DIR"] == triton_default
    # Without the pinned value, torch.compile would give each GPU its own directory.
    assert inductor_cache_dirs.triton_cache_dir(0) == inductor_cache_dirs.triton_cache_dir(5) == triton_default


def test_initialize_distributed_keeps_explicit_triton_cache_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "shared"))
    _capture_nccl2_env_at_process_group_creation(monkeypatch)

    init_utils.initialize_distributed(backend="nccl")

    assert os.environ["TRITON_CACHE_DIR"] == str(tmp_path / "shared")
