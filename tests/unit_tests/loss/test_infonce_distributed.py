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
"""Two-rank gloo checks that the InfoNCE losses gather hard negatives that differ across ranks."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from nemo_automodel.components.loss.infonce import (
    InfoNCEDistillLoss,
    InfoNCELoss,
    infonce_distill_loss,
    infonce_loss,
)

pytestmark = pytest.mark.cpu_only

_WORLD_SIZE = 2
_BATCH = 2
_STUDENT_HIDDEN = 4
_TEACHER_HIDDEN = 6

# Per rank: (negatives K, hard_negatives_mask or None), or None when every rank runs pure in-batch mode.
_SCENARIOS = {
    "ragged_k": [(1, [[1], [1]]), (3, [[1, 1, 0], [1, 0, 0]])],
    "none_on_every_rank": [None, None],
}


def _rank_inputs(scenario: str, rank: int) -> dict[str, torch.Tensor | None]:
    generator = torch.Generator().manual_seed(rank)
    inputs = {
        "s_q": torch.randn(_BATCH, _STUDENT_HIDDEN, generator=generator),
        "s_d": torch.randn(_BATCH, _STUDENT_HIDDEN, generator=generator),
        "t_q": torch.randn(_BATCH, _TEACHER_HIDDEN, generator=generator),
        "t_d": torch.randn(_BATCH, _TEACHER_HIDDEN, generator=generator),
    }
    negatives = _SCENARIOS[scenario][rank]
    if negatives is None:
        return {**inputs, "s_n": None, "t_n": None, "mask": None}
    k, mask = negatives
    return {
        **inputs,
        "s_n": torch.randn(_BATCH, k, _STUDENT_HIDDEN, generator=generator),
        "t_n": torch.randn(_BATCH, k, _TEACHER_HIDDEN, generator=generator),
        "mask": None if mask is None else torch.tensor(mask),
    }


def _losses(
    s_q: torch.Tensor,
    s_d: torch.Tensor,
    t_q: torch.Tensor,
    t_d: torch.Tensor,
    s_n: torch.Tensor | None,
    t_n: torch.Tensor | None,
    mask: torch.Tensor | None,
    *,
    modules: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the InfoNCE and InfoNCE-distill losses with default settings.

    Args:
        s_q: Tensor of shape [batch, student_hidden].
        s_d: Tensor of shape [batch, student_hidden].
        t_q: Tensor of shape [batch, teacher_hidden].
        t_d: Tensor of shape [batch, teacher_hidden].
        s_n: Optional Tensor of shape [batch, negatives, student_hidden].
        t_n: Optional Tensor of shape [batch, negatives, teacher_hidden].
        mask: Optional Tensor of shape [batch, negatives], 1 for a real negative and 0 for padding.
        modules: Use the modules, which gather across ranks, instead of the single-process functions.

    Returns:
        Tuple of two scalar Tensors: the InfoNCE loss and the InfoNCE-distill loss.
    """
    nce = InfoNCELoss() if modules else infonce_loss
    kd = InfoNCEDistillLoss() if modules else infonce_distill_loss
    return (
        nce(s_q, s_d, hard_negatives=s_n, hard_negatives_mask=mask),
        kd(s_q, s_d, t_q, t_d, student_hard_negatives=s_n, teacher_hard_negatives=t_n, hard_negatives_mask=mask),
    )


def _loss_step(rank: int, scenario: str, init_file: str, output_prefix: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=_WORLD_SIZE, timeout=timedelta(seconds=30)
    )
    try:
        x = _rank_inputs(scenario, rank)
        s_q, s_d = x["s_q"].requires_grad_(), x["s_d"].requires_grad_()
        s_n = None if x["s_n"] is None else x["s_n"].requires_grad_()
        nce, kd = _losses(s_q, s_d, x["t_q"], x["t_d"], s_n, x["t_n"], x["mask"], modules=True)
        (nce + kd).backward()
        result = {
            "nce": nce.detach(),
            "kd": kd.detach(),
            "s_q_grad": s_q.grad,
            "s_n_grad": None if s_n is None else s_n.grad,
        }
        torch.save(result, f"{output_prefix}.{rank}")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("scenario", sorted(_SCENARIOS))
def test_cross_device_negatives_match_single_process_on_padded_batch(tmp_path, scenario):
    """Every rank's loss and gradients equal one process scoring all ranks' negatives padded to the largest K."""
    mp.spawn(
        _loss_step,
        args=(scenario, str(tmp_path / "rendezvous"), str(tmp_path / "result")),
        nprocs=_WORLD_SIZE,
        join=True,
    )

    ranks = [_rank_inputs(scenario, rank) for rank in range(_WORLD_SIZE)]
    k = max(0 if x["s_n"] is None else x["s_n"].shape[1] for x in ranks)
    s_n, t_n, mask = [], [], []
    for x in ranks:
        if x["s_n"] is None:
            s_n.append(torch.zeros(_BATCH, k, _STUDENT_HIDDEN))
            t_n.append(torch.zeros(_BATCH, k, _TEACHER_HIDDEN))
            mask.append(torch.zeros(_BATCH, k, dtype=torch.long))
            continue
        pad = k - x["s_n"].shape[1]
        s_n.append(F.pad(x["s_n"], (0, 0, 0, pad)))
        t_n.append(F.pad(x["t_n"], (0, 0, 0, pad)))
        rank_mask = torch.ones(_BATCH, x["s_n"].shape[1], dtype=torch.long) if x["mask"] is None else x["mask"]
        mask.append(F.pad(rank_mask, (0, pad)))

    s_q = torch.cat([x["s_q"] for x in ranks]).requires_grad_()
    s_d = torch.cat([x["s_d"] for x in ranks]).requires_grad_()
    t_q, t_d = torch.cat([x["t_q"] for x in ranks]), torch.cat([x["t_d"] for x in ranks])
    s_n = torch.cat(s_n).requires_grad_() if k else None
    t_n, mask = (torch.cat(t_n), torch.cat(mask)) if k else (None, None)
    nce, kd = _losses(s_q, s_d, t_q, t_d, s_n, t_n, mask, modules=False)
    (nce + kd).backward()

    for rank, x in enumerate(ranks):
        result = torch.load(tmp_path / f"result.{rank}", weights_only=True)
        rows = slice(rank * _BATCH, (rank + 1) * _BATCH)
        torch.testing.assert_close(result["nce"], nce.detach())
        torch.testing.assert_close(result["kd"], kd.detach())
        # Every rank scores the full gathered batch, so the gather's backward sums world_size copies of the gradient.
        torch.testing.assert_close(result["s_q_grad"], _WORLD_SIZE * s_q.grad[rows])
        if x["s_n"] is not None:
            torch.testing.assert_close(result["s_n_grad"], _WORLD_SIZE * s_n.grad[rows, : x["s_n"].shape[1]])


def _fp16_step(rank: int, init_file: str, output_prefix: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=_WORLD_SIZE, timeout=timedelta(seconds=30)
    )
    try:
        x = _rank_inputs("ragged_k", rank)
        s_q, s_d, s_n = (x[key].half().requires_grad_() for key in ("s_q", "s_d", "s_n"))
        InfoNCELoss()(s_q, s_d, hard_negatives=s_n, hard_negatives_mask=x["mask"]).backward()
        torch.save({"s_q_grad": s_q.grad, "s_n_grad": s_n.grad}, f"{output_prefix}.{rank}")
    finally:
        dist.destroy_process_group()


def test_fp16_gather_padding_keeps_gradients_finite(tmp_path):
    """The padding added for the gather must not make fp16 gradients NaN, as all-zero rows do through F.normalize."""
    mp.spawn(
        _fp16_step,
        args=(str(tmp_path / "rendezvous"), str(tmp_path / "result")),
        nprocs=_WORLD_SIZE,
        join=True,
    )
    for rank in range(_WORLD_SIZE):
        result = torch.load(tmp_path / f"result.{rank}", weights_only=True)
        assert torch.isfinite(result["s_q_grad"]).all()
        assert torch.isfinite(result["s_n_grad"]).all()


def _invalid_negatives_step(rank: int, mode: str, init_file: str, output_prefix: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=_WORLD_SIZE, timeout=timedelta(seconds=30)
    )
    try:
        generator = torch.Generator().manual_seed(rank)
        s_q = torch.randn(_BATCH, _STUDENT_HIDDEN, generator=generator)
        s_d = torch.randn(_BATCH, _STUDENT_HIDDEN, generator=generator)
        t_q = torch.randn(_BATCH, _TEACHER_HIDDEN, generator=generator)
        t_d = torch.randn(_BATCH, _TEACHER_HIDDEN, generator=generator)
        if mode == "none_on_one_rank":
            if rank == 0:
                s_n = torch.randn(_BATCH, 2, _STUDENT_HIDDEN, generator=generator)
                t_n = torch.randn(_BATCH, 2, _TEACHER_HIDDEN, generator=generator)
            else:
                s_n, t_n = None, None
            mask = None
        elif mode == "empty_query_row":
            k = 1 if rank == 0 else 2
            s_n = torch.randn(_BATCH, k, _STUDENT_HIDDEN, generator=generator)
            t_n = torch.randn(_BATCH, k, _TEACHER_HIDDEN, generator=generator)
            mask = torch.tensor([[1], [1]]) if rank == 0 else torch.tensor([[1, 0], [0, 0]])
        else:  # invalid_mask_shape
            k = 1 if rank == 0 else 2
            s_n = torch.randn(_BATCH, k, _STUDENT_HIDDEN, generator=generator)
            t_n = torch.randn(_BATCH, k, _TEACHER_HIDDEN, generator=generator)
            mask = torch.tensor([[1], [1]]) if rank == 0 else torch.ones(_BATCH, k, 1, dtype=torch.long)

        errors = {}
        for name, fn in (
            ("nce", lambda: InfoNCELoss()(s_q, s_d, hard_negatives=s_n, hard_negatives_mask=mask)),
            (
                "kd",
                lambda: InfoNCEDistillLoss()(
                    s_q,
                    s_d,
                    t_q,
                    t_d,
                    student_hard_negatives=s_n,
                    teacher_hard_negatives=t_n,
                    hard_negatives_mask=mask,
                ),
            ),
        ):
            try:
                fn()
                errors[name] = None
            except ValueError as exc:
                errors[name] = str(exc)
        torch.save(errors, f"{output_prefix}.{rank}")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("mode", "expected_msg"),
    [
        ("none_on_one_rank", "at least one unmasked hard negative per query"),
        ("empty_query_row", "at least one unmasked hard negative per query"),
        ("invalid_mask_shape", "hard_negatives_mask to have shape [B, K]"),
    ],
)
def test_zero_hard_negatives_raises_value_error_on_every_rank(tmp_path, mode, expected_msg):
    """Any rank with missing/empty hard negatives or a malformed mask shape fails fast on every rank."""
    mp.spawn(
        _invalid_negatives_step,
        args=(mode, str(tmp_path / "rendezvous"), str(tmp_path / "result")),
        nprocs=_WORLD_SIZE,
        join=True,
    )
    for rank in range(_WORLD_SIZE):
        errors = torch.load(tmp_path / f"result.{rank}", weights_only=True)
        for key in ("nce", "kd"):
            assert errors[key] is not None
            assert expected_msg in errors[key]


def _mismatched_shapes_step(rank: int, init_file: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=_WORLD_SIZE, timeout=timedelta(seconds=15)
    )
    try:
        inputs = _rank_inputs("ragged_k", rank)
        student = inputs["s_n"]
        teacher = inputs["t_n"]
        assert student is not None and teacher is not None
        loss = InfoNCEDistillLoss()
        for bad_student, bad_teacher in (
            (student, None),
            (student, teacher[:1]),
            (student, teacher[:, :1]),
            (student, teacher[..., :-1]),
            (student.flatten(), teacher),
        ):
            with pytest.raises(ValueError, match="hard negatives"):
                loss(
                    inputs["s_q"],
                    inputs["s_d"],
                    inputs["t_q"],
                    inputs["t_d"],
                    student_hard_negatives=bad_student if rank == 1 else student,
                    teacher_hard_negatives=bad_teacher if rank == 1 else teacher,
                )

        with pytest.raises(ValueError, match="hard negatives"):
            InfoNCELoss()(inputs["s_q"], inputs["s_d"], hard_negatives=student[:1] if rank == 0 else student)

        # Locally valid embeddings can still disagree across ranks. Exercise
        # the in-batch-only path too, where there are no negatives to pad.
        query = inputs["s_q"]
        teacher_query = inputs["t_q"]
        assert query is not None and teacher_query is not None
        for short in (query[:1], query[:, :-1]):
            local = short if rank == 1 else query
            with pytest.raises(ValueError, match="embedding"):
                InfoNCELoss()(local, local)

        with pytest.raises(ValueError, match="embedding"):
            InfoNCELoss()(query, query[:1] if rank == 0 else query)
        with pytest.raises(ValueError, match="embedding"):
            local_teacher = teacher_query[:, :-1] if rank == 0 else teacher_query
            loss(query, query, local_teacher, local_teacher)

        # The rejected steps must leave the process group usable.
        assert torch.isfinite(loss(query, query, teacher_query, teacher_query, student, teacher))
    finally:
        dist.destroy_process_group()


def test_mismatched_hard_negatives_fail_on_every_rank(tmp_path):
    """Mismatched query, document or hard-negative shapes must fail before a gather."""
    mp.spawn(_mismatched_shapes_step, args=(str(tmp_path / "rendezvous"),), nprocs=_WORLD_SIZE, join=True)
