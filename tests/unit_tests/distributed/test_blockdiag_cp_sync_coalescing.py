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

"""Unit and multi-rank Gloo CPU tests for blockdiag CP per-layer sync elimination and plan reuse."""

from __future__ import annotations

import datetime
import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nemo_automodel.components.distributed.blockdiag_cp import exchange as bd_exchange
from nemo_automodel.components.distributed.blockdiag_cp import kernels as bd_kernels
from nemo_automodel.components.distributed.blockdiag_cp import runtime as bd_runtime
from nemo_automodel.components.distributed.blockdiag_cp import state as bd_state


def test_needed_only_preflight_caches_multiple_configs_and_invalidates_on_meta_change(monkeypatch):
    """Alternating attention configs hit the step preflight cache, while replacing varlen_meta re-runs it."""
    monkeypatch.setattr(bd_kernels, "_varlen_backend_unavailable_reason", lambda *a, **k: None)
    monkeypatch.setattr(bd_kernels, "_varlen_metadata_unavailable_reason", lambda *a, **k: None)

    meta_a = {"n_real": 4}
    meta_b = {"n_real": 8}
    state = {"attn_backend": "flash", "kv_exchange": "a2a", "varlen_meta": meta_a}

    assert bd_runtime._needed_only_preflight(
        state, None, "flash", torch.bfloat16, torch.device("cpu"), query_len=4, key_len=16
    ) == (True, None)
    # A second config (e.g., hybrid attention dtype) must not evict the first entry.
    assert bd_runtime._needed_only_preflight(
        state, None, "flash", torch.float16, torch.device("cpu"), query_len=4, key_len=16
    ) == (True, None)

    calls = 0

    def counting_backend_reason(*args, **kwargs):
        nonlocal calls
        calls += 1
        return None

    monkeypatch.setattr(bd_kernels, "_varlen_backend_unavailable_reason", counting_backend_reason)

    # Alternating back between the two cached configs hits the cache with zero recomputation.
    for _ in range(4):
        assert bd_runtime._needed_only_preflight(
            state, None, "flash", torch.bfloat16, torch.device("cpu"), query_len=4, key_len=16
        ) == (True, None)
        assert bd_runtime._needed_only_preflight(
            state, None, "flash", torch.float16, torch.device("cpu"), query_len=4, key_len=16
        ) == (True, None)
    assert calls == 0

    # Replacing varlen_meta invalidates the preflight key cleanly.
    state["varlen_meta"] = meta_b
    assert bd_runtime._needed_only_preflight(
        state, None, "flash", torch.bfloat16, torch.device("cpu"), query_len=4, key_len=16
    ) == (True, None)
    assert calls == 1


def test_needed_kv_a2a_plan_reuses_cache_and_invalidates_on_geometry_change():
    """_needed_kv_a2a_plan caches send_index per step geometry and rebuilds if geometry changes."""
    dev = torch.device("cpu")
    plan = bd_exchange._compute_blockdiag_kv_plan(torch.ones(16, dtype=torch.long), world=4, local_len=4, dev=dev)

    in0, out0, idx0 = bd_exchange._needed_kv_a2a_plan(plan, rank=1, world=4, local_len=4, dev=dev)
    in1, out1, idx1 = bd_exchange._needed_kv_a2a_plan(plan, rank=1, world=4, local_len=4, dev=dev)
    assert in0 == in1 and out0 == out1
    assert idx0 is idx1  # cached tensor reused without re-running torch.arange + torch.cat
    # Returned split lists are defensive copies so callers cannot corrupt the cached lists.
    in1.append(999)
    in2, _, idx2 = bd_exchange._needed_kv_a2a_plan(plan, rank=1, world=4, local_len=4, dev=dev)
    assert in2 == in0
    assert idx2 is idx0

    # Changing plan geometry invalidates the cached entry.
    plan2 = bd_exchange._compute_blockdiag_kv_plan(
        torch.tensor([1] * 6 + [2] * 10, dtype=torch.long), world=4, local_len=4, dev=dev
    )
    _, _, idx_new = bd_exchange._needed_kv_a2a_plan(plan2, rank=1, world=4, local_len=4, dev=dev)
    assert idx_new is not idx0


def test_cp_blockdiag_sdpa_verifies_once_per_structural_invariant_in_step(monkeypatch):
    """Identical layers in a step share one verified check; changing shape/dtype/meta re-verifies."""
    monkeypatch.setattr(bd_runtime, "_cp_group_spans_nodes", lambda _group: False)
    monkeypatch.setattr(bd_kernels, "_varlen_backend_unavailable_reason", lambda *a, **k: None)
    monkeypatch.setattr(bd_kernels, "_varlen_metadata_unavailable_reason", lambda *a, **k: None)
    monkeypatch.setattr(dist, "get_world_size", lambda _group=None: 1)

    all_reduce_calls = 0
    monkeypatch.setattr(dist, "all_reduce", lambda *a, **k: all_reduce_calls.__add__(1))

    doc_ids = torch.ones(1, 8, dtype=torch.long)
    gm = {"n_real": 4, "s_first": 0, "real_end": 4}
    step_state = {
        "group": None,
        "doc_ids": doc_ids,
        "row_offset": 0,
        "attn_backend": "flash",
        "kv_exchange": "a2a",
        "varlen_meta": gm,
    }

    def fake_a2a(query, key, value, *args, **kwargs):
        return query + 1.0

    monkeypatch.setattr(bd_exchange, "_blockdiag_a2a_attention", fake_a2a)

    token = bd_state._CP_BLOCKDIAG_STATE.set(step_state)
    try:
        q = torch.randn(1, 4, 4, 8, dtype=torch.float32)
        k = torch.randn(1, 2, 4, 8, dtype=torch.float32)
        v = torch.randn(1, 2, 4, 8, dtype=torch.float32)

        # 8 identical layers -> 1 verified structural invariant recorded in step_state.
        for _ in range(8):
            out = bd_runtime.cp_blockdiag_sdpa(q, k, v)
            assert torch.equal(out, q + 1.0)
        assert len(step_state["_needed_only_verified"]) == 1
        assert all_reduce_calls == 0

        # Changing attention shape (e.g., hybrid layer) records a second invariant.
        q2 = torch.randn(1, 8, 4, 16, dtype=torch.float32)
        k2 = torch.randn(1, 4, 4, 16, dtype=torch.float32)
        v2 = torch.randn(1, 4, 4, 16, dtype=torch.float32)
        bd_runtime.cp_blockdiag_sdpa(q2, k2, v2)
        assert len(step_state["_needed_only_verified"]) == 2
        # Repeating the new shape reuses its verified entry without growing the set.
        bd_runtime.cp_blockdiag_sdpa(q2, k2, v2)
        assert len(step_state["_needed_only_verified"]) == 2

        # Replacing varlen_meta triggers a new invariant entry.
        step_state["varlen_meta"] = {"n_real": 4, "s_first": 0, "real_end": 4}
        bd_runtime.cp_blockdiag_sdpa(q, k, v)
        assert len(step_state["_needed_only_verified"]) == 3
    finally:
        bd_state._CP_BLOCKDIAG_STATE.reset(token)


def _multirank_blockdiag_sync_worker(rank: int, world_size: int, init_file: str, mode: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=60),
    )
    orig_ar = dist.all_reduce
    orig_spans = bd_runtime._cp_group_spans_nodes
    orig_backend_reason = bd_kernels._varlen_backend_unavailable_reason
    orig_meta_reason = bd_kernels._varlen_metadata_unavailable_reason
    orig_varlen = bd_exchange._cp_blockdiag_varlen
    try:
        bd_runtime._cp_group_spans_nodes = lambda _group: False
        bd_kernels._varlen_backend_unavailable_reason = lambda *a, **k: None
        bd_kernels._varlen_metadata_unavailable_reason = lambda *a, **k: None

        local_len = 8
        full_len = world_size * local_len
        # Leave the last rank all-padding so collective safety across asymmetric ranks is exercised.
        doc_ids = torch.ones(1, full_len, dtype=torch.long)
        doc_ids[:, (world_size - 1) * local_len :] = 0

        # For world_size==2 use halo (doc fits <=2 ranks); for world_size==4 use a2a (doc spans >2 ranks).
        kv_exchange = "halo" if world_size == 2 else "a2a"
        row_offset = rank * local_len
        gm = bd_kernels.precompute_blockdiag_varlen_meta(doc_ids, row_offset, local_len, torch.device("cpu"))
        step_state = {
            "group": dist.group.WORLD,
            "doc_ids": doc_ids,
            "row_offset": row_offset,
            "attn_backend": "flash",
            "kv_exchange": kv_exchange,
            "varlen_meta": gm,
        }

        ar_calls = 0

        def counted_ar(*args, **kwargs):
            nonlocal ar_calls
            ar_calls += 1
            return orig_ar(*args, **kwargs)

        dist.all_reduce = counted_ar  # type: ignore[assignment]

        def fake_varlen(query, key_full, value_full, *args, meta=None, **kwargs):
            if meta is not None and meta.get("n_real", 0) == 0:
                return torch.zeros_like(query)
            return query + 0.5

        bd_exchange._cp_blockdiag_varlen = fake_varlen  # type: ignore[assignment]

        token = bd_state._CP_BLOCKDIAG_STATE.set(step_state)
        try:
            q = torch.randn(1, 4, local_len, 8, dtype=torch.bfloat16)
            k = torch.randn(1, 4, local_len, 8, dtype=torch.bfloat16)
            v = torch.randn(1, 4, local_len, 8, dtype=torch.bfloat16)

            if mode == "success":
                # 32 identical layers (simulating forward + AC recompute): only 1 preflight + 1 layer-0 consensus.
                for _ in range(32):
                    out = bd_runtime.cp_blockdiag_sdpa(q, k, v)
                    if rank == world_size - 1:
                        assert torch.equal(out, torch.zeros_like(q))
                    else:
                        assert torch.equal(out, q + 0.5)
                assert ar_calls == 2, f"rank {rank}: expected 2 all_reduces (preflight + layer-0), got {ar_calls}"

                # Shape change mid-step triggers 1 additional consensus (no new preflight since backend/dtype/len match).
                q_alt = torch.randn(1, 2, local_len, 16, dtype=torch.bfloat16)
                k_alt = torch.randn(1, 2, local_len, 16, dtype=torch.bfloat16)
                v_alt = torch.randn(1, 2, local_len, 16, dtype=torch.bfloat16)
                out_alt = bd_runtime.cp_blockdiag_sdpa(q_alt, k_alt, v_alt)
                assert out_alt.shape == q_alt.shape
                assert ar_calls == 3, f"rank {rank}: expected 3 all_reduces after shape change, got {ar_calls}"
            else:
                # Failure on layer 0: rank 0's kernel returns None while last rank is all-padding.
                # All ranks (including the all-padding rank) must raise RuntimeError without hanging.
                def failing_varlen(query, key_full, value_full, *args, meta=None, **kwargs):
                    if rank == 0:
                        return None
                    return torch.zeros_like(query)

                bd_exchange._cp_blockdiag_varlen = failing_varlen  # type: ignore[assignment]
                with pytest.raises(RuntimeError, match="varlen kernel failed on at least one CP rank"):
                    bd_runtime.cp_blockdiag_sdpa(q, k, v)
                assert ar_calls == 2
        finally:
            bd_state._CP_BLOCKDIAG_STATE.reset(token)
    finally:
        dist.all_reduce = orig_ar  # type: ignore[assignment]
        bd_runtime._cp_group_spans_nodes = orig_spans  # type: ignore[assignment]
        bd_kernels._varlen_backend_unavailable_reason = orig_backend_reason  # type: ignore[assignment]
        bd_kernels._varlen_metadata_unavailable_reason = orig_meta_reason  # type: ignore[assignment]
        bd_exchange._cp_blockdiag_varlen = orig_varlen  # type: ignore[assignment]
        dist.destroy_process_group()


@pytest.mark.skipif(
    sys.platform == "win32", reason="the CPU Gloo backend does not support multi-process tests on Windows"
)
def test_blockdiag_cp_2rank_halo_reduces_layer_syncs_and_keeps_failure_consensus(tmp_path, monkeypatch):
    """2-rank Gloo CPU halo path reduces 32 layers to 1 post-layer-0 sync and raises on all ranks if layer 0 fails."""
    if "GLOO_SOCKET_IFNAME" not in os.environ:
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    mp.spawn(_multirank_blockdiag_sync_worker, args=(2, str(tmp_path / "bd_2_ok"), "success"), nprocs=2, join=True)
    mp.spawn(_multirank_blockdiag_sync_worker, args=(2, str(tmp_path / "bd_2_fail"), "fail"), nprocs=2, join=True)


@pytest.mark.skipif(
    sys.platform == "win32", reason="the CPU Gloo backend does not support multi-process tests on Windows"
)
def test_blockdiag_cp_4rank_a2a_reduces_layer_syncs_and_keeps_failure_consensus(tmp_path, monkeypatch):
    """4-rank Gloo CPU a2a path reduces 32 layers to 1 post-layer-0 sync and raises on all ranks if layer 0 fails."""
    if "GLOO_SOCKET_IFNAME" not in os.environ:
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    mp.spawn(_multirank_blockdiag_sync_worker, args=(4, str(tmp_path / "bd_4_ok"), "success"), nprocs=4, join=True)
    mp.spawn(_multirank_blockdiag_sync_worker, args=(4, str(tmp_path / "bd_4_fail"), "fail"), nprocs=4, join=True)
