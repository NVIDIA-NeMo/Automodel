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

"""Tests for fused TP all-reduces and zero-copy all-valid indexing in KDLoss."""

from __future__ import annotations

import datetime
import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn_func
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from nemo_automodel.components.loss.kd_loss import KDLoss, _AllReduceSecondSum, _kl_forward_tp


def test_kd_loss_all_valid_fast_path_matches_masked_and_preserves_gradients():
    """All-valid batches bypass boolean indexing copies while matching masked loss and gradients."""
    torch.manual_seed(11)
    t_logits = torch.randn(2, 6, 32, dtype=torch.float32)
    s_logits = torch.randn(2, 6, 32, dtype=torch.float32)
    labels_all_valid = torch.randint(0, 32, (2, 6))
    labels_with_one_ignored = labels_all_valid.clone()
    labels_with_one_ignored[0, 0] = -100

    s_fast = s_logits.clone().requires_grad_(True)
    loss_fast = KDLoss(temperature=2.0)(s_fast, t_logits, labels_all_valid)
    loss_fast.backward()

    # Reference via full log_softmax
    s_ref = s_logits.clone().requires_grad_(True)
    t_lp = F.log_softmax(t_logits.view(-1, 32) / 2.0, dim=-1)
    s_lp = F.log_softmax(s_ref.view(-1, 32) / 2.0, dim=-1)
    ref = (F.kl_div(s_lp, t_lp, reduction="none", log_target=True).sum(-1).mean()) * 4.0
    ref.backward()

    torch.testing.assert_close(loss_fast, ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(s_fast.grad, s_ref.grad, atol=1e-6, rtol=1e-5)

    # Mixed masked batch still selects only valid rows accurately.
    s_masked = s_logits.clone().requires_grad_(True)
    loss_masked = KDLoss(temperature=2.0)(s_masked, t_logits, labels_with_one_ignored)
    loss_masked.backward()
    assert s_masked.grad is not None
    assert s_masked.grad[0, 0].abs().max().item() == 0.0
    assert s_masked.grad[0, 1].abs().max().item() > 0.0


def test_all_reduce_second_sum_does_not_mutate_inputs(monkeypatch):
    """_AllReduceSecondSum leaves upstream tensors intact for autograd."""
    monkeypatch.setattr(dist, "all_reduce", lambda *a, **k: None)
    a = torch.randn(8, 1, dtype=torch.float32)
    a_copy = a.clone()
    b = torch.randn(8, 1, dtype=torch.float32, requires_grad=True)
    b_copy = b.detach().clone()
    out_a, out_b = _AllReduceSecondSum.apply(a, b, None)
    assert torch.equal(a, a_copy)
    assert torch.equal(b.detach(), b_copy)
    assert out_a.shape == (8, 1) and out_b.shape == (8, 1)
    assert out_a.untyped_storage().data_ptr() == out_b.untyped_storage().data_ptr()
    assert out_a.storage_offset() == 0 and out_b.storage_offset() == 1
    out_b.sum().backward()
    assert b.grad is not None and torch.equal(b.grad, torch.ones_like(b))


def test_kl_forward_tp_detaches_frozen_teacher_denom_and_preserves_trainable_fallback(monkeypatch):
    """Frozen teacher path severs the teacher denom autograd edge; trainable teacher still gets gradients."""
    monkeypatch.setattr(dist, "all_reduce", lambda *a, **k: None)
    monkeypatch.setattr(dist_nn_func, "all_reduce", lambda x, **k: x)

    orig_apply = _AllReduceSecondSum.apply
    fused_calls = 0

    def spy_apply(first: torch.Tensor, second: torch.Tensor, group: dist.ProcessGroup | None):
        nonlocal fused_calls
        fused_calls += 1
        return orig_apply(first, second, group)

    monkeypatch.setattr(_AllReduceSecondSum, "apply", spy_apply)

    orig_log = torch.log
    denom_requires_grad_at_log: list[bool] = []

    def spy_log(x: torch.Tensor) -> torch.Tensor:
        if fused_calls > 0 and not denom_requires_grad_at_log:
            denom_requires_grad_at_log.append(x.requires_grad)
        return orig_log(x)

    monkeypatch.setattr(torch, "log", spy_log)

    # Frozen teacher: teacher denom is detached immediately so teacher_log_prob has no autograd graph.
    t_frozen = torch.randn(8, 16, dtype=torch.float32)
    s_student = torch.randn(8, 16, dtype=torch.float32, requires_grad=True)
    loss_frozen = _kl_forward_tp(t_frozen, s_student, None)
    loss_frozen.sum().backward()
    assert fused_calls == 1
    assert denom_requires_grad_at_log == [False]
    assert s_student.grad is not None

    # Trainable teacher: falls back cleanly without calling _AllReduceSecondSum and propagates teacher grads.
    t_train = torch.randn(8, 16, dtype=torch.float32, requires_grad=True)
    s_train = torch.randn(8, 16, dtype=torch.float32, requires_grad=True)
    loss_train = _kl_forward_tp(t_train, s_train, None)
    loss_train.sum().backward()
    assert fused_calls == 1
    assert t_train.grad is not None and s_train.grad is not None


def _tp_fusion_worker(rank: int, world_size: int, init_file: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=60),
    )
    orig_ar = dist.all_reduce
    try:
        torch.manual_seed(37)
        vocab = 32
        assert vocab % world_size == 0
        t_full = torch.randn(12, vocab, dtype=torch.float32)
        s_full = torch.randn(12, vocab, dtype=torch.float32)
        t_local = t_full.chunk(world_size, dim=-1)[rank].contiguous()
        s_local = s_full.chunk(world_size, dim=-1)[rank].contiguous()

        # 1. Exact forward + backward parity and collective count == 3 in forward, 1 in backward.
        s_loc = s_local.clone().requires_grad_(True)
        fwd_calls = 0
        bwd_calls = 0

        def counted_ar(*args, **kwargs):
            nonlocal fwd_calls
            fwd_calls += 1
            return orig_ar(*args, **kwargs)

        assert dist.group.WORLD is not None
        setattr(dist, "all_reduce", counted_ar)
        try:
            actual = _kl_forward_tp(t_local, s_loc, dist.group.WORLD)
        finally:
            setattr(dist, "all_reduce", orig_ar)
        assert fwd_calls == 3, f"expected 3 fused forward all_reduces, got {fwd_calls}"

        def counted_bwd_ar(*args, **kwargs):
            nonlocal bwd_calls
            bwd_calls += 1
            return orig_ar(*args, **kwargs)

        setattr(dist, "all_reduce", counted_bwd_ar)
        try:
            actual.sum().backward()
        finally:
            setattr(dist, "all_reduce", orig_ar)
        assert bwd_calls == 1, f"expected 1 backward all_reduce, got {bwd_calls}"

        s_ref = s_full.detach().clone().requires_grad_(True)
        t_lp = F.log_softmax(t_full, dim=-1)
        s_lp = F.log_softmax(s_ref, dim=-1)
        expected = F.kl_div(s_lp, t_lp, reduction="none", log_target=True).sum(-1)
        expected.sum().backward()

        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(s_loc.grad, s_ref.grad.chunk(world_size, dim=-1)[rank], atol=1e-6, rtol=1e-5)

        # 2. Mixed-dtype teacher/student fusion matches fp32 reference within bf16 teacher precision.
        t_bf16 = t_local.to(torch.bfloat16)
        s_mix = s_local.clone().requires_grad_(True)
        actual_mix = _kl_forward_tp(t_bf16, s_mix, dist.group.WORLD)
        actual_mix.sum().backward()
        t_lp_mix = F.log_softmax(t_full.to(torch.bfloat16).float(), dim=-1)
        s_lp_mix = F.log_softmax(s_ref, dim=-1)
        expected_mix = F.kl_div(s_lp_mix, t_lp_mix, reduction="none", log_target=True).sum(-1)
        torch.testing.assert_close(actual_mix, expected_mix, atol=1e-2, rtol=1e-2)

        # 3. Differentiable teacher fallback keeps teacher gradient intact.
        t_req = t_local.clone().requires_grad_(True)
        s_req = s_local.clone().requires_grad_(True)
        out_req = _kl_forward_tp(t_req, s_req, dist.group.WORLD)
        out_req.sum().backward()
        assert t_req.grad is not None and torch.isfinite(t_req.grad).all()
        assert s_req.grad is not None and torch.isfinite(s_req.grad).all()

        # 4. Full KDLoss forward with DTensor Shard(-1) and all-valid labels matches non-TP.
        mesh = init_device_mesh("cpu", (world_size,))
        s_dt = DTensor.from_local(s_local.detach().clone(), mesh, [Shard(-1)]).requires_grad_(True)
        t_dt = DTensor.from_local(t_local.detach().clone(), mesh, [Shard(-1)])
        labels = torch.arange(12)
        kd_loss = KDLoss(tp_group=dist.group.WORLD, temperature=1.5)(s_dt, t_dt, labels)
        kd_loss.backward()
        ref_t_lp = F.log_softmax(t_full / 1.5, dim=-1)
        s_full_req = s_full.detach().clone().requires_grad_(True)
        ref_s_lp = F.log_softmax(s_full_req / 1.5, dim=-1)
        ref_kd = F.kl_div(ref_s_lp, ref_t_lp, reduction="none", log_target=True).sum(-1).mean() * (1.5**2)
        ref_kd.backward()
        torch.testing.assert_close(kd_loss, ref_kd, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            s_dt.grad.to_local(), s_full_req.grad.chunk(world_size, dim=-1)[rank], atol=1e-5, rtol=1e-5
        )
    finally:
        dist.all_reduce = orig_ar  # type: ignore[assignment]
        dist.destroy_process_group()


@pytest.mark.skipif(
    sys.platform == "win32", reason="the CPU Gloo backend does not support multi-process tests on Windows"
)
def test_kd_loss_tp_fusion_2rank(tmp_path, monkeypatch):
    """2-rank Gloo CPU TP KDLoss runs 3 forward all_reduces and matches full-vocab forward/backward."""
    if "GLOO_SOCKET_IFNAME" not in os.environ:
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    mp.spawn(_tp_fusion_worker, args=(2, str(tmp_path / "kd_tp_2")), nprocs=2, join=True)


@pytest.mark.skipif(
    sys.platform == "win32", reason="the CPU Gloo backend does not support multi-process tests on Windows"
)
def test_kd_loss_tp_fusion_4rank(tmp_path, monkeypatch):
    """4-rank Gloo CPU TP KDLoss runs 3 forward all_reduces and matches full-vocab forward/backward."""
    if "GLOO_SOCKET_IFNAME" not in os.environ:
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    mp.spawn(_tp_fusion_worker, args=(4, str(tmp_path / "kd_tp_4")), nprocs=4, join=True)
