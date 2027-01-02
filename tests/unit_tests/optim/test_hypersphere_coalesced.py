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

"""Coalesced squared-norm all-reduce tests for unit-hypersphere projection."""

from __future__ import annotations

import datetime
import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from nemo_automodel.components.optim.hypersphere import (
    UnitHypersphereWeights,
    _combine_bf16_remainder,
    _split_into_bf16_remainder,
    normalize_hypersphere_weight_,
    normalize_hypersphere_weights,
    register_hypersphere_projection,
)


def _reference_normalize(weight: torch.Tensor, axis: int, eps: float = 1e-6) -> torch.Tensor:
    sq = weight.float().square().sum(dim=axis, keepdim=True)
    return (weight.float() / (sq.sqrt() + eps)).to(weight.dtype)


def test_normalize_hypersphere_weights_mixed_dtypes_and_masters_cpu():
    """Plain fp32, bf16, fp16, 3D, frozen, and optimizer-master specs all match reference in one call."""
    torch.manual_seed(0)
    w_fp32_a = nn.Parameter(torch.randn(12, 16, dtype=torch.float32))
    w_fp32_b = nn.Parameter(torch.randn(8, 10, dtype=torch.float32))
    w_bf16 = nn.Parameter(torch.randn(12, 16, dtype=torch.bfloat16))
    w_fp16 = nn.Parameter(torch.randn(6, 8, dtype=torch.float16))
    w_3d = nn.Parameter(torch.randn(3, 8, 12, dtype=torch.float32))
    w_frozen = nn.Parameter(torch.randn(4, 4, dtype=torch.float32), requires_grad=False)

    master_bf16 = w_bf16.detach().float().clone()
    master_fp16 = w_fp16.detach().float().clone()
    opt = torch.optim.SGD([w_bf16, w_fp16])
    setattr(opt, "master_weights", True)
    opt.state[w_bf16]["master_param"] = master_bf16
    opt.state[w_fp16]["master_param"] = master_fp16

    expected_fp32_a = _reference_normalize(w_fp32_a.detach(), 1)
    expected_fp32_b = _reference_normalize(w_fp32_b.detach(), 0)
    expected_bf16_master = _reference_normalize(master_bf16, 1)
    expected_fp16_master = _reference_normalize(master_fp16, 0)
    expected_3d = _reference_normalize(w_3d.detach(), 1)
    frozen_before = w_frozen.detach().clone()

    specs = [
        ("fp32_a", w_fp32_a, 1),
        ("fp32_b", w_fp32_b, 0),
        ("bf16", w_bf16, 1),
        ("fp16", w_fp16, 0),
        ("3d", w_3d, 1),
        ("frozen", w_frozen, 1),
    ]
    normalize_hypersphere_weights(specs, opt)

    torch.testing.assert_close(w_fp32_a.detach(), expected_fp32_a, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(w_fp32_b.detach(), expected_fp32_b, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(master_bf16, expected_bf16_master, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(w_bf16.detach(), expected_bf16_master.to(torch.bfloat16), atol=0, rtol=0)
    torch.testing.assert_close(master_fp16, expected_fp16_master, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(w_fp16.detach(), expected_fp16_master.to(torch.float16), atol=0, rtol=0)
    torch.testing.assert_close(w_3d.detach(), expected_3d, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(w_frozen.detach(), frozen_before, atol=0, rtol=0)


def test_normalize_hypersphere_weights_bf16_remainders_cpu():
    """Coalesced projection preserves TE bf16+int16 remainder parity on CPU."""
    torch.manual_seed(7)
    w0 = F.normalize(torch.randn(16, 32), dim=-1)
    p_rem = nn.Parameter(torch.empty(16, 32, dtype=torch.bfloat16))
    r_rem = torch.empty(16, 32, dtype=torch.int16)
    _split_into_bf16_remainder(w0.clone(), p_rem.data, r_rem)
    assert torch.equal(_combine_bf16_remainder(p_rem.data, r_rem), w0)

    p_master = nn.Parameter(p_rem.detach().clone())
    master_fp32 = w0.clone()

    opt = torch.optim.SGD([p_rem, p_master])
    setattr(opt, "master_weights", True)
    opt.state[p_rem]["master_param"] = r_rem
    opt.state[p_master]["master_param"] = master_fp32

    normalize_hypersphere_weights([("rem", p_rem, 1), ("master", p_master, 1)], opt)

    rebuilt = _combine_bf16_remainder(p_rem.detach(), r_rem)
    torch.testing.assert_close(rebuilt, master_fp32, atol=0, rtol=0)
    torch.testing.assert_close(p_rem.detach(), p_master.detach(), atol=0, rtol=0)
    torch.testing.assert_close(rebuilt.norm(dim=1), torch.ones(16), atol=1e-5, rtol=0)


def test_normalize_hypersphere_fp64_inputs_cpu():
    """FP64 weights work across single, batched, and optimizer post-hook projection while preserving dtype."""
    w_single = nn.Parameter(torch.tensor([[3.0, 4.0], [2.0, 0.0]], dtype=torch.float64))
    expected_single = _reference_normalize(w_single.detach().clone(), 1)
    normalize_hypersphere_weight_(w_single, 1)
    assert w_single.dtype == torch.float64
    torch.testing.assert_close(w_single.detach(), expected_single, atol=1e-6, rtol=1e-6)

    w_batch = nn.Parameter(torch.tensor([[3.0, 4.0], [2.0, 0.0]], dtype=torch.float64))
    expected_batch = _reference_normalize(w_batch.detach().clone(), 1)
    w_hook = nn.Parameter(torch.tensor([[3.0, 4.0]], dtype=torch.float64))
    opt = torch.optim.Adam([w_hook])

    class _SpecModule(UnitHypersphereWeights):
        def weight_specs(self) -> list[tuple[str, torch.Tensor, int]]:
            return [("w", w_hook, 1)]

    handle = register_hypersphere_projection(opt, _SpecModule())
    try:
        w_hook.grad = torch.tensor([[0.5, -0.25]], dtype=torch.float64)
        opt.step()
    finally:
        handle.remove()

    normalize_hypersphere_weights([("w", w_batch, 1)])
    assert w_batch.dtype == torch.float64
    assert w_hook.dtype == torch.float64
    torch.testing.assert_close(w_batch.detach(), expected_batch, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(w_hook.detach(), _reference_normalize(w_hook.detach(), 1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w_hook.detach().norm(dim=1), torch.ones(1, dtype=torch.float64), atol=1e-5, rtol=0)


def test_normalize_hypersphere_weights_empty_and_frozen_noop():
    """Empty or all-frozen spec lists do not invoke any collectives."""
    calls = 0
    orig = dist.all_reduce

    def fail_if_called(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    frozen = nn.Parameter(torch.randn(4, 4), requires_grad=False)
    setattr(dist, "all_reduce", fail_if_called)
    try:
        normalize_hypersphere_weights([])
        normalize_hypersphere_weights([("frozen", frozen, 1)])
    finally:
        setattr(dist, "all_reduce", orig)
    assert calls == 0


def _coalesced_dtensor_worker(rank: int, world_size: int, init_file: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        torch.manual_seed(123)
        if world_size == 2:
            mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",))
            specs = []
            expected_fulls = []
            for idx in range(16):
                full = torch.randn(12, 8, dtype=torch.float32)
                axis = idx % 2
                # Shard(0) on all params: axis=0 requires 1 reduction over dp; axis=1 is shard-local.
                param = nn.Parameter(distribute_tensor(full.clone(), mesh, [Shard(0)]))
                specs.append((f"w{idx}", param, axis))
                expected_fulls.append(_reference_normalize(full, axis))

            orig_ar = dist.all_reduce
            calls = 0

            def counted_ar(*args, **kwargs):
                nonlocal calls
                calls += 1
                return orig_ar(*args, **kwargs)

            setattr(dist, "all_reduce", counted_ar)
            try:
                normalize_hypersphere_weights(specs)
            finally:
                setattr(dist, "all_reduce", orig_ar)

            # 8 axis=0 weights coalesced into 1 all_reduce instead of 8.
            assert calls == 1, f"expected 1 coalesced all_reduce on 2-rank dp mesh, got {calls}"
            for (_, param, _), expected in zip(specs, expected_fulls, strict=True):
                torch.testing.assert_close(param.full_tensor(), expected, atol=1e-5, rtol=1e-5)

            # Empty local shard on rank 1 (5 rows total across 2 ranks -> rank 0 gets 3, rank 1 gets 2;
            # construct a 0-row local shard on rank 1 via DTensor.from_local with global shape (4, 8)).
            local_rows = 4 if rank == 0 else 0
            torch.manual_seed(99)
            full_4 = torch.randn(4, 8, dtype=torch.float32)
            local_part = full_4[:local_rows].clone()
            empty_dt = nn.Parameter(
                DTensor.from_local(
                    local_part,
                    mesh,
                    [Shard(0)],
                    run_check=False,
                    shape=torch.Size((4, 8)),
                    stride=torch.Size((8, 1)),
                )
            )
            solid_dt = nn.Parameter(distribute_tensor(torch.randn(6, 8, dtype=torch.float32), mesh, [Shard(0)]))
            calls = 0
            setattr(dist, "all_reduce", counted_ar)
            try:
                normalize_hypersphere_weights([("empty", empty_dt, 0), ("solid", solid_dt, 0)])
            finally:
                setattr(dist, "all_reduce", orig_ar)
            assert calls == 1
            if rank == 0:
                torch.testing.assert_close(empty_dt.to_local(), _reference_normalize(full_4, 0), atol=1e-5, rtol=1e-5)
            else:
                assert empty_dt.to_local().shape == (0, 8)
        else:
            mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))
            dp_group = mesh.get_group("dp")
            tp_group = mesh.get_group("tp")
            specs = []
            expected_fulls = []
            for idx in range(24):
                full = torch.randn(12, 8, dtype=torch.float32)
                axis = 0 if idx < 12 else 1
                # [Shard(0), Shard(1)]: axis=0 reduces over dp only, axis=1 reduces over tp only.
                param = nn.Parameter(distribute_tensor(full.clone(), mesh, [Shard(0), Shard(1)]))
                specs.append((f"w{idx}", param, axis))
                expected_fulls.append(_reference_normalize(full, axis))

            orig_ar = dist.all_reduce
            calls_by_group: dict[dist.ProcessGroup | None, int] = {}

            def counted_ar(*args, **kwargs):
                grp = kwargs.get("group", None)
                calls_by_group[grp] = calls_by_group.get(grp, 0) + 1
                return orig_ar(*args, **kwargs)

            setattr(dist, "all_reduce", counted_ar)
            try:
                normalize_hypersphere_weights(specs)
            finally:
                setattr(dist, "all_reduce", orig_ar)

            assert calls_by_group == {dp_group: 1, tp_group: 1}, f"unexpected calls: {calls_by_group}"
            for (_, param, _), expected in zip(specs, expected_fulls, strict=True):
                torch.testing.assert_close(param.full_tensor(), expected, atol=1e-5, rtol=1e-5)

            # Verify parity with single-weight normalize_hypersphere_weight_.
            w_single = distribute_tensor(torch.randn(12, 8, dtype=torch.float32), mesh, [Shard(0), Shard(1)])
            w_batch = nn.Parameter(w_single.detach().clone())
            normalize_hypersphere_weight_(w_single, axis=0)
            normalize_hypersphere_weights([("batch", w_batch, 0)])
            assert isinstance(w_batch.data, DTensor)
            torch.testing.assert_close(w_batch.data.to_local(), w_single.to_local(), atol=0, rtol=0)

            # Multi-group parameter (same elements split across both dp and tp mesh dims)
            # coalesced alongside single-group parameters still uses 1 all_reduce per mesh dim.
            import nemo_automodel.components.optim.hypersphere as hs_mod

            torch.manual_seed(777)
            local_multi = torch.randn(6, 4, dtype=torch.float32)
            gathered_parts = [torch.empty_like(local_multi) for _ in range(4)]
            dist.all_gather(gathered_parts, local_multi)
            global_multi_sq = torch.stack([p.square().sum(dim=0, keepdim=True) for p in gathered_parts], dim=0).sum(
                dim=0
            )
            expected_multi = local_multi / (global_multi_sq.sqrt() + 1e-6)

            p_both = nn.Parameter(
                DTensor.from_local(
                    local_multi.clone(),
                    mesh,
                    [Shard(0), Shard(1)],
                    run_check=False,
                    shape=torch.Size((12, 8)),
                    stride=torch.Size((8, 1)),
                )
            )
            orig_rg = hs_mod._reduction_groups
            group_map = {id(p_both): [dp_group, tp_group]}
            setattr(hs_mod, "_reduction_groups", lambda p, ax: group_map.get(id(p), []))
            calls_by_group.clear()
            setattr(dist, "all_reduce", counted_ar)
            try:
                normalize_hypersphere_weights([("both", p_both, 0), ("dp", specs[0][1], 0), ("tp", specs[12][1], 1)])
            finally:
                setattr(dist, "all_reduce", orig_ar)
                setattr(hs_mod, "_reduction_groups", orig_rg)
            assert calls_by_group == {dp_group: 1, tp_group: 1}, f"unexpected multi-group calls: {calls_by_group}"
            assert isinstance(p_both.data, DTensor)
            torch.testing.assert_close(p_both.data.to_local(), expected_multi, atol=1e-5, rtol=1e-5)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    sys.platform == "win32", reason="the CPU Gloo backend does not support multi-process tests on Windows"
)
def test_coalesced_dtensor_all_reduce_2rank(tmp_path, monkeypatch):
    """2-rank FSDP2 Shard(0) coalesces 8 sharded norms into 1 all_reduce and supports empty local shards."""
    if "GLOO_SOCKET_IFNAME" not in os.environ:
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    mp.spawn(_coalesced_dtensor_worker, args=(2, str(tmp_path / "dist_init_2")), nprocs=2, join=True)


@pytest.mark.skipif(
    sys.platform == "win32", reason="the CPU Gloo backend does not support multi-process tests on Windows"
)
def test_coalesced_dtensor_all_reduce_4rank_2d_mesh(tmp_path, monkeypatch):
    """4-rank 2D (dp x tp) mesh coalesces 24 sharded norms into 1 all_reduce per mesh dimension."""
    if "GLOO_SOCKET_IFNAME" not in os.environ:
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    mp.spawn(_coalesced_dtensor_worker, args=(4, str(tmp_path / "dist_init_4")), nprocs=4, join=True)
