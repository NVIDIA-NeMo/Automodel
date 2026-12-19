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

from nemo_automodel.components.optim.hyperball import MuonH, _apply_step, track3_newton_schulz
from nemo_automodel.components.optim.optimizer import AdamHConfig, MuonConfig, MuonHConfig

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


@pytest.mark.parametrize("transpose", [False, True])
def test_track3_uses_twelve_iterations_per_matrix(transpose: bool) -> None:
    # At this singular value the cubic and quintic corrections disappear on BF16
    # addition: twelve doublings, starting at 2^-21, must give exactly 2^-9.
    wide = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0**-21, 0.0]])
    target = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0**-9, 0.0]], dtype=torch.bfloat16)
    inputs = torch.stack([wide, torch.zeros_like(wide), wide * 256])
    expected = torch.stack([target, torch.zeros_like(target), target])
    if transpose:
        inputs, expected = inputs.mT, expected.mT
    torch.testing.assert_close(track3_newton_schulz(inputs, epsilon=0.5), expected, rtol=0, atol=0)


def test_track3_matches_pinned_submissions() -> None:
    # H100 golden from result 5 and result 12 in modded-nanogpt at
    # 5b957bb4bc594be249c50a70e350e659b32075fb. On this ill-conditioned
    # matrix the recorded eager and compiled reference values agree exactly.
    inputs = torch.diag(torch.tensor([1.0, 1 / 4096]))
    expected = torch.diag(torch.tensor([1.0, 0.796875], dtype=torch.bfloat16))
    torch.testing.assert_close(track3_newton_schulz(inputs, epsilon=1e-8), expected, rtol=0, atol=0)


def test_track3_fixed_normalization_epsilon() -> None:
    # In the small-signal regime each iteration doubles x, so the final result
    # is 2^12 * (2^-40 / 1e-7) rounded at BF16 precision.
    matrix = torch.diag(torch.tensor([2.0**-40, 0.0]))
    expected = torch.diag(torch.tensor([2.0**-28 / 1e-7, 0.0], dtype=torch.bfloat16))
    torch.testing.assert_close(track3_newton_schulz(matrix, epsilon=0.5), expected, atol=0, rtol=0.008)


def test_track3_muon_weight_step_uses_unscaled_decay() -> None:
    pytest.importorskip("dion")
    params = nn.ParameterList([nn.Parameter(torch.ones(shape)) for shape in ((4, 1), (1, 4))])
    optimizer = MuonConfig(
        lr=0.125, weight_decay=0.5, ns_variant="hyperball_12", adjust_lr="track3", nesterov=True
    ).build(params)[0]
    for param in params:
        param.grad = torch.zeros_like(param)
        param.grad[0, 0] = 1
    optimizer.step()
    # Both decay at the same base LR. Only the tall matrix doubles its update.
    for param, scale in zip(params, (2, 1), strict=True):
        expected = torch.full_like(param, 1 - 0.125 * 0.5)
        expected[0, 0] -= scale * 0.125
        torch.testing.assert_close(param, expected, atol=0, rtol=0)


@pytest.mark.parametrize("config_type", [MuonConfig, MuonHConfig])
def test_muon_newton_schulz_selection(config_type: type[MuonConfig]) -> None:
    pytest.importorskip("dion")
    from dion.muon import zeropower_via_newtonschulz5

    model = nn.Linear(4, 3, bias=False)
    assert config_type().build(model)[0]._newton_schulz_func is zeropower_via_newtonschulz5
    assert config_type(ns_variant="hyperball_12").build(model)[0]._newton_schulz_func is track3_newton_schulz
    with pytest.raises(ValueError, match="ns_variant"):
        config_type(ns_variant="unknown").build(model)
