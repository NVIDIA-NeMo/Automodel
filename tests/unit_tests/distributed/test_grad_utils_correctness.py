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

"""Correctness, non-fp32 in-place clipping, and multi-rank Gloo tests for grad_utils."""

from __future__ import annotations

import datetime
import math
import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

from nemo_automodel.components.distributed import grad_utils


@pytest.mark.parametrize("grad_dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_clip_grad_by_total_norm_scales_non_fp32_gradients_in_place(grad_dtype):
    """clip_grad_by_total_norm_ must update bf16/fp16 gradients in place rather than scaling discarded copies."""
    torch.manual_seed(0)
    p1 = torch.nn.Parameter(torch.zeros(4, 4, dtype=grad_dtype))
    p2 = torch.nn.Parameter(torch.zeros(4, 4, dtype=grad_dtype))
    g1_orig = torch.full((4, 4), 3.0, dtype=grad_dtype)
    g2_orig = torch.full((4, 4), 4.0, dtype=grad_dtype)
    p1.grad = g1_orig.clone()
    p2.grad = g2_orig.clone()

    total_norm = 5.0
    max_grad_norm = 2.0
    expected_coeff = max_grad_norm / (total_norm + 1.0e-6)

    grad_utils.clip_grad_by_total_norm_([p1, p2], max_grad_norm=max_grad_norm, total_norm=total_norm)

    torch.testing.assert_close(p1.grad, (g1_orig.float() * expected_coeff).to(grad_dtype))
    torch.testing.assert_close(p2.grad, (g2_orig.float() * expected_coeff).to(grad_dtype))


def test_clip_grad_by_total_norm_leaves_gradients_unchanged_when_below_threshold():
    """When clip_coeff >= 1.0, gradients remain untouched without modification."""
    p = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
    orig = torch.randn(4, 4, dtype=torch.bfloat16)
    p.grad = orig.clone()

    grad_utils.clip_grad_by_total_norm_([p], max_grad_norm=10.0, total_norm=2.0)

    assert torch.equal(p.grad, orig)


@pytest.mark.parametrize("grad_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("norm_type", [1, 2, 2.0, 3, math.inf])
def test_get_grad_norm_handles_low_precision_and_empty_gradients_cpu(monkeypatch, grad_dtype, norm_type):
    """get_grad_norm matches exact fp32 reference on CPU without hardcoded .cuda() calls."""
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **k: None)
    torch.manual_seed(13)
    p1 = torch.nn.Parameter(torch.zeros(8, 6, dtype=grad_dtype))
    p2 = torch.nn.Parameter(torch.zeros(5, 4, dtype=grad_dtype))
    p_empty = torch.nn.Parameter(torch.zeros(0, 4, dtype=grad_dtype))
    p_none = torch.nn.Parameter(torch.zeros(3, 3, dtype=grad_dtype))

    g1 = torch.randn(8, 6, dtype=grad_dtype)
    g2 = torch.randn(5, 4, dtype=grad_dtype)
    p1.grad = g1
    p2.grad = g2
    p_empty.grad = torch.empty(0, 4, dtype=grad_dtype)
    p_none.grad = None

    got = grad_utils.get_grad_norm([p1, p2, p_empty, p_none], None, None, norm_type=norm_type)  # type: ignore[arg-type]

    g1_f, g2_f = g1.float(), g2.float()
    if norm_type == math.inf:
        expected = max(g1_f.abs().max().item(), g2_f.abs().max().item())
    else:
        expected = (g1_f.norm(norm_type).item() ** norm_type + g2_f.norm(norm_type).item() ** norm_type) ** (
            1.0 / norm_type
        )
    assert math.isclose(got, expected, rel_tol=1e-5, abs_tol=1e-6)

    # Empty parameter list and all-empty gradients cleanly return 0.0.
    assert grad_utils.get_grad_norm([], None, None, norm_type=norm_type) == 0.0  # type: ignore[arg-type]
    assert grad_utils.get_grad_norm([p_empty, p_none], None, None, norm_type=norm_type) == 0.0  # type: ignore[arg-type]


def _multirank_grad_utils_worker(rank: int, world_size: int, init_file: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        mesh = init_device_mesh("cpu", (2, world_size // 2) if world_size > 1 else (1, 1), mesh_dim_names=("dp", "tp"))
        dp_group = mesh.get_group("dp")
        tp_group = mesh.get_group("tp")

        torch.manual_seed(100 + rank)
        p1 = torch.nn.Parameter(torch.zeros(16, 16, dtype=torch.bfloat16))
        p2 = torch.nn.Parameter(torch.zeros(8, 8, dtype=torch.float32))
        g1 = torch.randn(16, 16, dtype=torch.bfloat16)
        g2 = torch.randn(8, 8, dtype=torch.float32)
        p1.grad = g1.clone()
        p2.grad = g2.clone()

        # Gather full gradients across ranks to verify exact global norm across dp x tp.
        g1_parts = [torch.empty_like(g1) for _ in range(world_size)]
        g2_parts = [torch.empty_like(g2) for _ in range(world_size)]
        dist.all_gather(g1_parts, g1)
        dist.all_gather(g2_parts, g2)
        all_g1 = torch.cat([t.float() for t in g1_parts])
        all_g2 = torch.cat([t.float() for t in g2_parts])

        for norm_type in (1, 2, math.inf):
            got = grad_utils.get_grad_norm([p1, p2], dp_group, tp_group, norm_type=norm_type)
            if norm_type == math.inf:
                expected = max(all_g1.abs().max().item(), all_g2.abs().max().item())
            else:
                expected = (
                    all_g1.norm(norm_type).item() ** norm_type + all_g2.norm(norm_type).item() ** norm_type
                ) ** (1.0 / norm_type)
            assert math.isclose(got, expected, rel_tol=1e-5, abs_tol=1e-5), (
                f"rank {rank} norm_type={norm_type}: got {got} != expected {expected}"
            )

        # Clip bf16 + fp32 mixed gradients in place across ranks.
        grad_utils.clip_grad_by_total_norm_([p1, p2], max_grad_norm=1.0, total_norm=10.0)
        expected_coeff = 1.0 / (10.0 + 1.0e-6)
        torch.testing.assert_close(p1.grad, (g1.float() * expected_coeff).to(torch.bfloat16))
        torch.testing.assert_close(p2.grad, g2 * expected_coeff)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    sys.platform == "win32", reason="the CPU Gloo backend does not support multi-process tests on Windows"
)
def test_grad_utils_2rank_gloo(tmp_path, monkeypatch):
    """2-rank Gloo CPU test for get_grad_norm (L1/L2/inf) and in-place mixed-precision clipping."""
    if "GLOO_SOCKET_IFNAME" not in os.environ:
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    mp.spawn(_multirank_grad_utils_worker, args=(2, str(tmp_path / "gu_2")), nprocs=2, join=True)


@pytest.mark.skipif(
    sys.platform == "win32", reason="the CPU Gloo backend does not support multi-process tests on Windows"
)
def test_grad_utils_4rank_gloo(tmp_path, monkeypatch):
    """4-rank Gloo CPU test for get_grad_norm (L1/L2/inf) and in-place mixed-precision clipping."""
    if "GLOO_SOCKET_IFNAME" not in os.environ:
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    mp.spawn(_multirank_grad_utils_worker, args=(4, str(tmp_path / "gu_4")), nprocs=4, join=True)
