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

"""Hyperball formula, batching and resume checks using independent base updates."""

import copy

import pytest
import torch
from torch import nn

from nemo_automodel.components.optim.hyperball import MuonH, _apply_step
from nemo_automodel.components.optim.optimizer import AdamHConfig

pytestmark = pytest.mark.cpu_only


def reference_step(weight, direction, radius, lr, decay):
    if torch.count_nonzero(direction) == 0:
        return weight
    trial = (1 - lr * decay) * weight + lr * radius * direction / direction.norm()
    return trial * (radius / trial.norm())


def test_cpu_projection_preserves_a_restored_radius_at_small_lr():
    """A large expert matrix can lose a substantial fraction of a warmup step to FP32 norm error."""
    torch.manual_seed(1996)
    weight = torch.randn(2048, 768) * 0.02
    direction = torch.randn_like(weight)
    lr = 0.0070710678 / 100
    before = weight.double()
    # A radius saved with the distributed weights can be more accurate than a local CPU norm.
    radius = before.norm().float().reshape(1, 1)
    expected = reference_step(before, direction.double(), radius.double(), lr, 0)
    _apply_step(weight, direction, radius, lr)
    # Compare the displacement: merely checking that the final weights are close can hide a radial error.
    error = (weight.double() - expected).norm() / (expected - before).norm()
    assert error < 0.005


def test_adamh_checkpoint_before_first_gradient():
    """Saving a partially used model must preserve Adam's lazy initialization for an inactive expert."""
    torch.manual_seed(36)
    model = nn.ModuleList([nn.Linear(6, 4, bias=False) for _ in range(2)])
    cfg = AdamHConfig(lr=0.01, amsgrad=True)
    optimizer = cfg.build(model)[0]
    model[0].weight.grad = torch.randn_like(model[0].weight)
    optimizer.step()

    restored = copy.deepcopy(model)
    second = cfg.build(restored)[0]
    second.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    assert model[1].weight not in optimizer.state
    for original, loaded in zip(model.parameters(), restored.parameters(), strict=True):
        original.grad = loaded.grad = torch.randn_like(original)
    optimizer.step()
    second.step()
    for original, loaded in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(loaded, original, atol=0, rtol=0)
    assert second.state[restored[1].weight]["step"].item() == 1


@pytest.mark.parametrize("shape", [(4, 7), (9, 3), (2, 4, 7)])
def test_adamh_matches_separate_experts_and_auxiliary_adam(shape):
    torch.manual_seed(142)
    model = nn.Module()
    model.register_parameter("proj", nn.Parameter(torch.randn(shape)))
    model.register_parameter("bias", nn.Parameter(torch.randn(4)))
    model.embed = nn.Embedding(7, 4)
    cfg = AdamHConfig(lr=0.02, weight_decay=0.1, betas=(0.9, 0.95))
    optim = cfg.build(model)[0]
    references = model.proj.detach().clone().reshape(-1, *shape[-2:])
    radii = [p.norm().clone() for p in references]
    units = [nn.Parameter(torch.zeros_like(p)) for p in references]
    ref_adam = torch.optim.Adam(units, lr=1, betas=cfg.betas)
    bias = nn.Parameter(model.bias.detach().clone())
    aux = torch.optim.AdamW([bias], lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay)
    for step in range(4):
        model.proj.grad = torch.randn_like(model.proj)
        for p, grad in zip(units, model.proj.grad.reshape_as(references), strict=True):
            p.detach().zero_()
            p.grad = grad
        bias.grad = model.bias.grad = torch.randn_like(bias)
        ref_adam.step()
        aux.step()
        optim.step()
        for w, r, d in zip(references, radii, units, strict=True):
            w.copy_(reference_step(w, d.detach(), r, cfg.lr, 0))
        torch.testing.assert_close(model.proj, references.reshape_as(model.proj))
        torch.testing.assert_close(model.bias, bias)
        assert model.embed.weight not in optim.state
        if step == 1:
            state = copy.deepcopy(optim.state_dict())
            optim = cfg.build(model)[0]
            optim.load_state_dict(state)


def test_adamh_scheduler_reports_zero_decay_on_constrained_groups_without_changing_updates():
    """A zero ``wd_mult`` on constrained groups is metadata: auxiliary decay and every weight stay the same."""
    from nemo_automodel.components.optim.scheduler import OptimizerParamScheduler

    def run(previous_metadata):
        torch.manual_seed(7)
        model = nn.Module()
        model.proj = nn.Linear(5, 3)
        model.gain = nn.Parameter(torch.ones(3))
        cfg = AdamHConfig(
            lr=0.02,
            weight_decay=0.1,
            betas=(0.9, 0.95),
            param_group_overrides=[{"pattern": "bias", "wd_mult": 0.0, "lr_mult": 0.5}],
        )
        optim = cfg.build(model)[0]
        assert [group["wd_mult"] for group in optim.param_groups if group["hyperball"]] == [0.0]
        if previous_metadata:
            for group in optim.param_groups:
                if group["hyperball"]:
                    del group["wd_mult"]
        scheduler = OptimizerParamScheduler(
            optim,
            init_lr=0.0,
            max_lr=0.02,
            min_lr=0.0,
            lr_warmup_steps=2,
            lr_decay_steps=10,
            lr_decay_style="linear",
            start_wd=0.1,
            end_wd=0.1,
            wd_incr_steps=10,
            wd_incr_style="constant",
        )
        generator = torch.Generator().manual_seed(11)
        for _ in range(4):
            scheduler.step(1)
            for p in model.parameters():
                p.grad = torch.randn(p.shape, generator=generator)
            optim.step()
        names = {id(p): name for name, p in model.named_parameters()}
        groups = {names[id(group["params"][0])]: group for group in optim.param_groups}
        return [p.detach().clone() for p in model.parameters()], groups

    weights, groups = run(previous_metadata=False)
    previous_weights, previous_groups = run(previous_metadata=True)
    assert groups["proj.weight"]["weight_decay"] == 0.0
    assert previous_groups["proj.weight"]["weight_decay"] == pytest.approx(0.1)
    for name in ("gain", "proj.bias"):
        assert groups[name]["weight_decay"] == previous_groups[name]["weight_decay"]
        assert groups[name]["lr"] == previous_groups[name]["lr"]
    assert groups["gain"]["weight_decay"] == pytest.approx(0.1) and groups["proj.bias"]["weight_decay"] == 0.0
    assert groups["proj.bias"]["lr"] == pytest.approx(0.5 * groups["gain"]["lr"])
    for new, old in zip(weights, previous_weights, strict=True):
        assert torch.equal(new, old)


@pytest.mark.parametrize("decay", [0.0, 0.1])
def test_muon_h_matches_independent_matrix_steps(decay, eager_dion):
    dion = pytest.importorskip("dion")
    torch.manual_seed(48)
    weight = nn.Parameter(torch.randn(2, 6, 3))
    expect = weight.detach().clone()
    radii = [p.norm().clone() for p in expect]
    targets = [nn.Parameter(torch.zeros_like(p)) for p in expect]
    opt = MuonH([weight], lr=0.03, weight_decay=decay, adjust_lr=None, nesterov=True)
    base = dion.Muon(targets, lr=1, weight_decay=0, adjust_lr=None, nesterov=True)
    for _ in range(4):
        weight.grad = torch.randn_like(weight)
        for p, grad in zip(targets, weight.grad, strict=True):
            p.detach().zero_()
            p.grad = grad
        base.step()
        opt.step()
        for w, r, d in zip(expect, radii, targets, strict=True):
            w.copy_(reference_step(w, d.detach(), r, 0.03, 0.0))
        torch.testing.assert_close(weight, expect)


@pytest.mark.parametrize("kind", ["adamh", "muonh"])
def test_native_checkpoint_restores_initial_radius_and_next_step(kind, tmp_path, eager_dion):
    import torch.distributed.checkpoint as dcp

    from nemo_automodel.components.checkpoint.stateful_wrappers import OptimizerState
    from nemo_automodel.components.optim.optimizer import build_optimizer_config

    if kind == "muonh":
        pytest.importorskip("dion")
    torch.manual_seed(5)
    model = nn.Linear(6, 4, bias=False)
    cfg = build_optimizer_config(kind, {"lr": 0.02})
    optimizer = cfg.build(model)[0]
    model.weight.grad = torch.randn_like(model.weight)
    optimizer.step()
    checkpoint = {"model": model, "optim": OptimizerState(model, optimizer)}
    dcp.save(checkpoint, checkpoint_id=tmp_path)
    restored = nn.Linear(6, 4, bias=False)
    restored.weight.data.mul_(4.0)
    second = cfg.build(restored)[0]
    dcp.load({"model": restored, "optim": OptimizerState(restored, second)}, checkpoint_id=tmp_path)
    torch.testing.assert_close(
        second.state[restored.weight]["initial_radius"], optimizer.state[model.weight]["initial_radius"]
    )
    model.weight.grad = restored.weight.grad = torch.randn_like(model.weight)
    optimizer.step()
    second.step()
    torch.testing.assert_close(restored.weight, model.weight)
