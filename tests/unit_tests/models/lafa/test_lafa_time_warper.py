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
#
# Provenance: fixtures/reference_time_warper.npz (with its .json metadata) holds outputs of the original TimeWarping
# from large-flow-lms (https://github.com/lafa-gh/large-flow-lms) at commit 40885e933dd2798e4589e57a8cf1883839c76f0f,
# Apache License 2.0, src/lafa/time_warping.py: tables after a fixed sequence of update_warping calls, sampling queries
# on a fixed table (with ties on a flat CDF and an all-zero table), and the conversions of load_state_dict. It was
# written by nemo_fixtures/generate_reference.py of https://github.com/pyther-hub/large-flow-lms, branch
# nemo-fixture-generator (it imports the original code), with the settings, seeds and versions recorded in the .json
# file. The update order mirrors src/lafa/flow_model.py lines 1328-1365.

"""LafaTimeWarper against the original TimeWarping, and its state, checks and data-parallel reduction."""

import json
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from torch.distributed import ProcessGroup

from nemo_automodel.components.checkpoint.checkpointing import load_torch_ckpt
from nemo_automodel.components.models.lafa.time_warper import LafaTimeWarper

pytestmark = pytest.mark.cpu_only

FIXTURES = Path(__file__).with_name("fixtures")
METADATA = json.loads((FIXTURES / "reference_time_warper.json").read_text())
with np.load(FIXTURES / "reference_time_warper.npz", allow_pickle=False) as _archive:
    REFERENCE = {name: torch.from_numpy(_archive[name]) for name in _archive.files}
NUM_BINS = METADATA["settings"]["num_bins"]
BLOCK_SIZE = METADATA["settings"]["bd_size"]
ATOL = 1e-6
# Sampling divides by a bin's mass after a float32 cumsum, so its rounding noise is about 1e-6 on its own (a float64 run
# differs from the fixture by up to 8e-7) and changes with the CPU's summation order: 1.7e-6 on a Kaggle x86 host.
SAMPLING_ATOL = 1e-5


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, atol: float = ATOL) -> None:
    torch.testing.assert_close(actual, expected, atol=atol, rtol=0.0)


def _warper(per_position: bool, table: torch.Tensor | None = None) -> LafaTimeWarper:
    warper = LafaTimeWarper(num_bins=NUM_BINS, block_size=BLOCK_SIZE, per_position=per_position)
    if table is not None:
        warper.load_state_dict({"dist": "ema", "loss_ema": table})
    return warper


def test_reference_uses_the_original_settings():
    assert METADATA["settings"] == {
        "num_bins": 200,
        "bd_size": 4,
        "t_min": 0.0,
        "t_max": 1.0,
        "ema_decay": 0.99,
        "device": "cpu",
    }
    assert REFERENCE["update_call_sizes"].shape == (METADATA["updates"]["steps"], BLOCK_SIZE)


@pytest.mark.parametrize("per_position", [True, False], ids=["per_position", "shared"])
def test_update_sequence_reproduces_reference_table(per_position):
    sizes = REFERENCE["update_call_sizes"]
    t_calls = torch.split(REFERENCE["update_t"], sizes.flatten().tolist())
    loss_calls = torch.split(REFERENCE["update_loss"], sizes.flatten().tolist())
    warper = _warper(per_position)

    for step in range(sizes.shape[0]):
        calls = range(step * BLOCK_SIZE, (step + 1) * BLOCK_SIZE)
        if per_position:
            for position, call in enumerate(calls):
                warper.update(t_calls[call], loss_calls[call], position=position, process_group=None)
        else:
            t = torch.cat([t_calls[call] for call in calls])
            losses = torch.cat([loss_calls[call] for call in calls])
            warper.update(t, losses, position=None, process_group=None)

    expected = REFERENCE["per_position_table" if per_position else "shared_table"]
    _assert_close(warper.loss_ema, expected)


def test_sampling_matches_reference():
    sampler = _warper(True, REFERENCE["sampling_table"])
    pooled = _warper(False, REFERENCE["sampling_table"])
    num_steps = REFERENCE["grid"].numel() - 1

    _assert_close(sampler.sample_coupled(REFERENCE["tau"]), REFERENCE["coupled_times"], SAMPLING_ATOL)
    _assert_close(
        sampler.coupled_fit_times(REFERENCE["fit_t"], REFERENCE["fit_anchor"]), REFERENCE["fit_times"], SAMPLING_ATOL
    )
    _assert_close(sampler.grid_per_position(num_steps), REFERENCE["grid_per_position"], SAMPLING_ATOL)
    _assert_close(pooled.grid(num_steps), REFERENCE["grid"], SAMPLING_ATOL)
    _assert_close(sampler.grid(num_steps), REFERENCE["grid"], SAMPLING_ATOL)
    with torch.random.fork_rng():
        torch.manual_seed(METADATA["seeds"]["sample"])
        samples = pooled.sample(REFERENCE["samples"].numel())
    _assert_close(samples, REFERENCE["samples"], SAMPLING_ATOL)


def test_grids_are_pinned_and_times_stay_in_range():
    """The original pins grid ends to exactly 0 and 1 and clamps every time into [0, 1]; rounding would not."""
    sampler = _warper(True, REFERENCE["sampling_table"])
    grids = torch.cat((sampler.grid_per_position(8), sampler.grid(8).unsqueeze(0)))
    times = torch.cat((sampler.sample_coupled(REFERENCE["tau"]).flatten(), grids.flatten()))

    assert torch.equal(grids[:, 0], torch.zeros(len(grids))) and torch.equal(grids[:, -1], torch.ones(len(grids)))
    assert bool(((times >= 0.0) & (times <= 1.0)).all())


def test_edge_cases_match_reference():
    """Quantiles tied on the flat CDF of zero-loss bins, and an all-zero table, as the original resolves them."""
    sampler = _warper(True, REFERENCE["sampling_table"])
    zeros = _warper(True, torch.zeros(BLOCK_SIZE, NUM_BINS))

    _assert_close(sampler.sample_coupled(REFERENCE["tie_tau"]), REFERENCE["tie_times"])
    _assert_close(zeros.grid_per_position(8), REFERENCE["zero_grid_per_position"])
    _assert_close(zeros.sample_coupled(REFERENCE["tau"]), REFERENCE["zero_coupled_times"])


def test_layout_conversion_matches_reference():
    shared = _warper(False, REFERENCE["sampling_table"])
    per_position = _warper(True, REFERENCE["shared_row"])

    _assert_close(shared.loss_ema, REFERENCE["shared_from_per_position"])
    _assert_close(per_position.loss_ema, REFERENCE["per_position_from_shared"])


@pytest.mark.parametrize("per_position", [True, False], ids=["per_position", "shared"])
def test_state_dict_round_trips(per_position, tmp_path):
    table = REFERENCE["per_position_table" if per_position else "shared_table"]
    warper = _warper(per_position, table)

    state = warper.state_dict()
    assert set(state) == {"dist", "loss_ema"} and state["dist"] == "ema"
    assert (state["loss_ema"].dtype, state["loss_ema"].device) == (torch.float32, torch.device("cpu"))
    assert torch.equal(state["loss_ema"], table)

    # As BaseRecipe saves and restores a tracked object: torch.save of state_dict(), then a weights-only load.
    path = tmp_path / "time_warper.pt"
    torch.save(state, path)
    restored = _warper(per_position)
    restored.load_state_dict(load_torch_ckpt(path, weights_only=True))
    assert torch.equal(restored.loss_ema, table)

    # The saved state is a copy: later updates leave it unchanged.
    warper.update(torch.tensor([0.5]), torch.tensor([9.0]), position=0 if per_position else None, process_group=None)
    assert torch.equal(state["loss_ema"], table)
    assert not torch.equal(warper.loss_ema, table)


def test_state_without_dist_loads_as_ema():
    warper = _warper(False)
    warper.load_state_dict({"loss_ema": REFERENCE["shared_table"]})

    assert torch.equal(warper.loss_ema, REFERENCE["shared_table"])


@pytest.mark.parametrize(
    ("per_position", "state", "error", "message"),
    [
        (True, {"dist": "uniform", "loss_ema": torch.ones(NUM_BINS)}, ValueError, "Only EMA"),
        (True, {"dist": "ema"}, ValueError, "missing loss_ema"),
        (True, {"dist": "ema", "loss_ema": [1.0] * NUM_BINS}, TypeError, "must be a tensor, got list"),
        (True, {"dist": "ema", "loss_ema": torch.ones(NUM_BINS - 1)}, ValueError, f"with {NUM_BINS} bins"),
        (False, {"dist": "ema", "loss_ema": torch.ones(BLOCK_SIZE, NUM_BINS + 1)}, ValueError, f"with {NUM_BINS} bins"),
        (True, {"dist": "ema", "loss_ema": torch.ones(2, BLOCK_SIZE, NUM_BINS)}, ValueError, f"with {NUM_BINS} bins"),
        (True, {"dist": "ema", "loss_ema": torch.ones(BLOCK_SIZE - 1, NUM_BINS)}, ValueError, "Expected 4 position"),
        (True, {"dist": "ema", "loss_ema": torch.full((NUM_BINS,), torch.nan)}, ValueError, "non-finite"),
        (False, {"dist": "ema", "loss_ema": torch.full((NUM_BINS,), torch.inf)}, ValueError, "non-finite"),
    ],
    ids=[
        "not-ema",
        "no-table",
        "not-a-tensor",
        "too-few-bins",
        "too-many-bins",
        "rank-3",
        "too-few-positions",
        "nan",
        "inf",
    ],
)
def test_invalid_states_are_rejected(per_position, state, error, message):
    warper = _warper(per_position)

    with pytest.raises(error, match=message):
        warper.load_state_dict(state)
    assert torch.equal(warper.loss_ema, _warper(per_position).loss_ema)


@pytest.mark.parametrize(
    ("per_position", "position", "num_losses", "message"),
    [
        (False, 0, 3, "position must be given for a per-position time warper, and only for one"),
        (True, None, 3, "position must be given for a per-position time warper, and only for one"),
        (True, BLOCK_SIZE, 3, r"position must lie in \[0, 4\), got 4"),
        (True, -1, 3, r"position must lie in \[0, 4\), got -1"),
        (True, 0, 2, "t and losses must have as many elements, got 3 and 2"),
    ],
    ids=["position-on-shared", "no-position", "position-too-large", "negative-position", "size-mismatch"],
)
def test_update_rejects_bad_arguments(per_position, position, num_losses, message):
    warper = _warper(per_position)

    with pytest.raises(ValueError, match=message):
        warper.update(torch.full((3,), 0.5), torch.ones(num_losses), position=position, process_group=None)


@pytest.mark.parametrize(
    "query",
    [
        lambda warper: warper.sample_coupled(torch.zeros(2)),
        lambda warper: warper.coupled_fit_times(torch.zeros(2), torch.zeros(2, dtype=torch.long)),
        lambda warper: warper.grid_per_position(4),
    ],
    ids=["sample_coupled", "coupled_fit_times", "grid_per_position"],
)
def test_per_position_queries_reject_a_shared_warper(query):
    with pytest.raises(ValueError, match="A shared time warper has no per-position histograms"):
        query(_warper(False))


@pytest.mark.parametrize(
    ("anchor", "message"),
    [
        (torch.tensor([0, BLOCK_SIZE]), r"anchor positions must lie in \[0, 4\)"),
        (torch.tensor([-1, 0]), r"anchor positions must lie in \[0, 4\)"),
        (torch.tensor([0]), r"t and anchor must have the same shape, got \(2,\) and \(1,\)"),
    ],
    ids=["anchor-too-large", "negative-anchor", "shape-mismatch"],
)
def test_coupled_fit_times_rejects_bad_anchors(anchor, message):
    with pytest.raises(ValueError, match=message):
        _warper(True).coupled_fit_times(torch.tensor([0.2, 0.7]), anchor)


@pytest.mark.parametrize("arguments", [{"num_bins": 0, "block_size": 4}, {"num_bins": 200, "block_size": 0}])
def test_construction_rejects_empty_tables(arguments):
    with pytest.raises(ValueError, match="num_bins and block_size must be positive"):
        LafaTimeWarper(per_position=True, **arguments)


@pytest.mark.parametrize(
    "grid", [LafaTimeWarper.grid, LafaTimeWarper.grid_per_position], ids=["pooled", "per-position"]
)
def test_grids_need_a_step(grid):
    with pytest.raises(ValueError, match="num_steps must be positive, got 0"):
        grid(_warper(True), 0)


@pytest.mark.parametrize("rank_has_samples", [True, False], ids=["both-ranks", "empty-rank"])
def test_update_pools_the_samples_of_every_rank(monkeypatch, rank_has_samples):
    """With a process group, a rank's update equals one update on the samples of all ranks, even with none of its own."""
    group = cast(ProcessGroup, object())  # never used as a group: all_reduce is replaced below
    generator = torch.Generator().manual_seed(0)
    size = 40 if rank_has_samples else 0
    own_t, other_t = torch.rand(size, generator=generator), torch.rand(50, generator=generator)
    own_losses, other_losses = torch.rand(size, generator=generator), torch.rand(50, generator=generator)

    # Record what the other rank contributes to the reduction.
    contributions = []
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op, group: contributions.append(tensor.clone()))
    _warper(False).update(other_t, other_losses, position=None, process_group=group)

    reductions = []

    def all_reduce(tensor, op, group):
        reductions.append((op, group))
        tensor += contributions[0]

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    warper = _warper(False)
    warper.update(own_t, own_losses, position=None, process_group=group)

    pooled = _warper(False)
    pooled.update(torch.cat((own_t, other_t)), torch.cat((own_losses, other_losses)), position=None, process_group=None)
    assert reductions == [(torch.distributed.ReduceOp.SUM, group)]
    _assert_close(warper.loss_ema, pooled.loss_ema)
    assert not torch.equal(warper.loss_ema, _warper(False).loss_ema)


def test_to_moves_the_table():
    warper = _warper(True, REFERENCE["sampling_table"])

    assert warper.to("meta") is warper
    assert warper.device == torch.device("meta") and warper.loss_ema.shape == (BLOCK_SIZE, NUM_BINS)
