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

"""PolarMuon matches a plain rewrite of Megatron-LM's Muon, however the parameters are split over ranks."""

import copy
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

from nemo_automodel.components.optim import polar_muon
from nemo_automodel.components.optim.optimizer import LRSchedulerConfig, PolarMuonConfig, build_optimizer_config
from nemo_automodel.shared.matrix_layout import TransposedMatrixModule

pytestmark = [pytest.mark.cpu_only, pytest.mark.timeout(180)]

LR, DECAY, MOMENTUM, STEPS = 0.1, 0.1, 0.9, 4


class _Experts(TransposedMatrixModule, nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up = nn.Parameter(torch.empty(4, 6, 10))
        self.down = nn.Parameter(torch.empty(4, 10, 6))


class _Model(nn.Module):
    """One parameter of every kind; no size divides evenly over three or four ranks."""

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.embed = nn.Embedding(11, 6)
        self.fused = nn.Linear(6, 13, bias=False)
        self.fused.matrix_row_splits = (7, 4, 2)
        self.tall = nn.Linear(5, 9)
        self.wide = nn.Linear(17, 2, bias=False)
        self.experts = _Experts()
        self.gate = nn.Parameter(torch.empty(4, 6))
        self.norm = nn.LayerNorm(6)
        self.conv = nn.Parameter(torch.empty(6, 1, 4))
        self.lm_head = nn.Linear(6, 11, bias=False)
        generator = torch.Generator().manual_seed(0)
        for param in self.parameters():
            nn.init.normal_(param, generator=generator)
        self.to(dtype)


def _gradients(model: nn.Module, step: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(100 + step)
    return {name: torch.randn(p.shape, generator=generator).to(p.dtype) for name, p in model.named_parameters()}


def _reference(dtype: torch.dtype, steps: int) -> dict[str, torch.Tensor]:
    """Train whole tensors as Megatron-LM does, written out one matrix at a time."""
    model = _Model(dtype)
    weights = {name: p.detach().float() for name, p in model.named_parameters()}
    state = {name: [torch.zeros_like(w), torch.zeros_like(w)] for name, w in weights.items()}
    matrices = {"fused.weight": (7, 4, 2), "tall.weight": (9,), "wide.weight": (2,)}
    matrices |= {"experts.up": (6,), "experts.down": (10,)}

    def orthogonal(x: torch.Tensor) -> torch.Tensor:
        flip = x.shape[0] > x.shape[1]
        y = x.T if flip else x
        y = (y / y.norm().clamp_min(1e-15)).bfloat16()
        for i in range(16):
            a, b, c = polar_muon._POLAR_EXPRESS[min(i, 7)]
            gram = y @ y.T
            y = torch.addmm(y, torch.addmm(gram, gram, gram, beta=b, alpha=c), y, beta=a)
        return (y.T if flip else y).float()

    for step in range(1, steps + 1):
        for name, gradient in _gradients(model, step).items():
            w, (first, second), g = weights[name], state[name], gradient.float()
            if name in matrices:
                w.mul_(1 - LR * DECAY)
                first.lerp_(g, 1 - MOMENTUM)
                for matrix, m in zip(w if w.ndim == 3 else [w], first if w.ndim == 3 else [first]):
                    for part, update in zip(matrix.split(matrices[name]), m.split(matrices[name])):
                        part.sub_(orthogonal(update) * LR * 0.2 * max(part.shape) ** 0.5)
            else:
                w.mul_(1 - LR * (DECAY if w.ndim > 1 else 0))
                first.lerp_(g, 0.1)
                second.lerp_(g * g, 0.05)
                w.sub_(LR * (first / (1 - 0.9**step)) / ((second / (1 - 0.95**step)).sqrt() + 1e-8))
    return {name: w.to(dtype) for name, w in weights.items()}


def _config(**options) -> PolarMuonConfig:
    config = build_optimizer_config("polar_muon", {"lr": LR, "weight_decay": DECAY, "betas": [0.9, 0.95], **options})
    assert isinstance(config, PolarMuonConfig)
    return config


def _close(actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype) -> None:
    # Batched and single BF16 products round differently, by far less than one update.
    torch.testing.assert_close(actual, expected, rtol=0, atol=2e-2 if dtype == torch.bfloat16 else 5e-3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_one_process_matches_the_reference(dtype: torch.dtype) -> None:
    model = _Model(dtype)
    (optimizer,) = _config().build(model)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    for step in range(1, STEPS + 1):
        for name, gradient in _gradients(model, step).items():
            model.get_parameter(name).grad = gradient
        optimizer.step()
        optimizer.zero_grad()
    for name, expected in _reference(dtype, STEPS).items():
        _close(model.get_parameter(name).detach(), expected, dtype)
        assert (expected - before[name]).abs().max() > 0.02, name


def test_routing_follows_megatron() -> None:
    routed = polar_muon.route_parameters(_Model(torch.float32), lambda name: name == "wide.weight")
    names = {id(p): n for n, p in _named(routed)}
    assert [names[id(p)] for p in routed.muon] == ["fused", "tall", "up", "down"]
    assert [names[id(p)] for p in routed.decayed] == ["gate", "conv", "embed", "wide", "lm_head"]
    assert len(routed.undecayed) == 3 and all(p.ndim == 1 for p in routed.undecayed)
    assert list(routed.row_splits.values()) == [(7, 4, 2)]


def _named(routed: polar_muon._Routed) -> list[tuple[str, torch.Tensor]]:
    shapes = {(13, 6): "fused", (9, 5): "tall", (4, 6, 10): "up", (4, 10, 6): "down", (4, 6): "gate"}
    shapes |= {(6, 1, 4): "conv", (2, 17): "wide"}
    tables = iter(("embed", "lm_head"))
    return [(shapes.get(tuple(p.shape)) or next(tables), p) for p in (*routed.muon, *routed.decayed)]


def test_orthogonalize_gives_orthogonal_matrices_and_keeps_zeros() -> None:
    torch.manual_seed(0)
    for shape in ((3, 8, 20), (3, 20, 8), (2, 16, 16)):
        x = torch.randn(shape)
        result = polar_muon.orthogonalize(x, 16)
        singular = torch.linalg.svdvals(result.float())
        assert result.dtype == torch.bfloat16
        assert (singular[:, :-1] - 1).abs().max() < 0.05
        u, _, vh = torch.linalg.svd(x, full_matrices=False)
        assert torch.nn.functional.cosine_similarity(result.float().flatten(), (u @ vh).flatten(), dim=0) > 0.995
    assert not polar_muon.orthogonalize(torch.zeros(1, 4, 6), 16).any()


def test_the_schedule_moves_every_group_and_leaves_vectors_undecayed() -> None:
    (optimizer,) = _config().build(_Model(torch.float32))
    steps = type("Steps", (), {"num_epochs": 1, "epoch_len": 100, "max_steps": 100})()
    (schedule,) = LRSchedulerConfig(lr_warmup_steps=10, lr_decay_style="constant").build(optimizer, steps)
    assert {group["lr"] for group in optimizer.param_groups} == {LR * 0.1}
    schedule.step(10)
    assert [group["lr"] for group in optimizer.param_groups] == [LR] * 3
    assert [group["weight_decay"] for group in optimizer.param_groups] == [DECAY, DECAY, 0]


def test_overrides_scale_the_matching_parameters_of_every_group() -> None:
    model = _Model(torch.float32)
    config = _config(param_group_overrides=[{"pattern": "^(tall|gate)", "lr_mult": 0.5, "wd_mult": 2.0}])
    (optimizer,) = config.build(model)
    steps = type("Steps", (), {"num_epochs": 1, "epoch_len": 100, "max_steps": 100})()
    (schedule,) = LRSchedulerConfig(lr_warmup_steps=1, lr_decay_style="constant").build(optimizer, steps)
    schedule.step(1)
    found = {id(p): (g["muon"], g["lr"], g["weight_decay"]) for g in optimizer.param_groups for p in g["params"]}
    assert found[id(model.fused.weight)] == (True, LR, DECAY)
    assert found[id(model.tall.weight)] == (True, LR / 2, DECAY * 2)
    assert found[id(model.gate)] == (False, LR / 2, DECAY * 2)
    assert found[id(model.tall.bias)] == (False, LR / 2, 0)
    assert found[id(model.norm.weight)] == (False, LR, 0)
    assert len(found) == len(list(model.parameters()))


def test_bad_settings_are_rejected() -> None:
    model = _Model(torch.float32)
    with pytest.raises(ValueError, match="ns_steps"):
        _config(ns_steps=0).build(model)
    model.fused.matrix_row_splits = (7, 4)
    with pytest.raises(ValueError, match="do not add up to 13 rows"):
        _config().build(model)


# --------------------------------------------------------------------- several ranks


def _shard(model: _Model, layout: str) -> None:
    """Split parameters as FSDP2 (rows over all ranks) and expert parallelism do."""
    ranks = dist.get_world_size()
    dense = init_device_mesh("cpu", (ranks,), mesh_dim_names=("dp",))
    if layout == "experts-and-fsdp":
        grid = init_device_mesh("cpu", (ranks // 2, 2), mesh_dim_names=("ep_shard", "ep"))
        experts, placements = grid, [Shard(1), Shard(0)]
    elif layout == "expert-columns":
        experts, placements = dense, [Shard(2)]
    elif layout == "replicated":
        grid = init_device_mesh("cpu", (2, ranks // 2), mesh_dim_names=("replicate", "shard"))
        experts, placements = grid, [Replicate(), Shard(1)]
    else:
        experts, placements = dense, [Shard(0)]
    for name, param in list(model.named_parameters()):
        owner, _, leaf = name.rpartition(".")
        mesh, where = (experts, placements) if owner == "experts" else (dense, [Shard(0)])
        new = nn.Parameter(distribute_tensor(param.detach(), mesh, where, src_data_rank=None))
        setattr(model.get_submodule(owner), leaf, new)


def _set_gradients(model: _Model, step: int, skip: str | None = None) -> None:
    for name, gradient in _gradients(model, step).items():
        param = model.get_parameter(name)
        if name == skip and dist.get_rank() == 0:
            param.grad = None
            continue
        if name == skip:
            gradient = torch.zeros_like(gradient)
        param.grad = distribute_tensor(gradient, param.device_mesh, param.placements, src_data_rank=None)


def _worker(rank: int, ranks: int, layout: str, dtype: torch.dtype, folder: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{folder}/rendezvous", rank=rank, world_size=ranks)
    try:
        polar_muon._EXCHANGE_ELEMENTS = 40  # Several exchanges per step.
        model = _Model(dtype)
        _shard(model, layout)
        (optimizer,) = _config().build(model)
        for step in range(1, STEPS + 1):
            if step == 3:
                # Save, and go on in a fresh model and optimizer.
                options = StateDictOptions(flatten_optimizer_state_dict=True)
                saved = get_optimizer_state_dict(model, optimizer, options=options)
                dcp.save({"optim": saved, "model": model.state_dict()}, checkpoint_id=f"{folder}/checkpoint")
                masters = [s["master"].to_local().clone() for s in optimizer.state.values() if "master" in s]
                model = _Model(dtype)
                nn.init.zeros_(model.fused.weight)
                _shard(model, layout)
                (optimizer,) = _config(lr=1.0).build(model)
                loaded = {
                    "optim": get_optimizer_state_dict(model, optimizer, options=options),
                    "model": model.state_dict(),
                }
                dcp.load(loaded, checkpoint_id=f"{folder}/checkpoint")
                model.load_state_dict(loaded["model"])
                set_optimizer_state_dict(model, optimizer, loaded["optim"], options=options)
                states = [s["master"].to_local() for s in optimizer.state.values() if "master" in s]
                assert len(states) == (len(masters) if dtype != torch.float32 else 0)
                assert all(torch.equal(a, b) and a.dtype == torch.float32 for a, b in zip(states, masters))
            _set_gradients(model, step)
            optimizer.step()
            optimizer.zero_grad()
        for name, expected in _reference(dtype, STEPS).items():
            _close(model.get_parameter(name).full_tensor().detach(), expected, dtype)
        # A parameter without a gradient on one rank is updated on all of them, or the ranks would wait forever.
        before = model.fused.weight.full_tensor().detach().clone()
        _set_gradients(model, 9, skip="fused.weight")
        optimizer.step()
        assert not torch.equal(before, model.fused.weight.full_tensor())
        # One without a gradient anywhere is left alone.
        optimizer.zero_grad()
        before = copy.deepcopy([p.to_local().detach().clone() for p in model.parameters()])
        optimizer.step()
        assert all(torch.equal(a, p.to_local()) for a, p in zip(before, model.parameters()))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("ranks", "layout", "dtype"),
    [
        (3, "expert-batches", torch.float32),
        (4, "experts-and-fsdp", torch.bfloat16),
        (6, "experts-and-fsdp", torch.float32),
        (3, "expert-columns", torch.bfloat16),
        (4, "replicated", torch.float32),
    ],
)
def test_split_parameters_match_the_reference_across_a_checkpoint(
    ranks: int, layout: str, dtype: torch.dtype, tmp_path: Path
) -> None:
    mp.spawn(_worker, args=(ranks, layout, dtype, str(tmp_path)), nprocs=ranks)
