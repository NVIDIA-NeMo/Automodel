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

"""Hyperball on the Qwen3-MoE layout: auxiliary router, one sphere per expert gate, up and down matrix."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch import nn

from nemo_automodel.components.checkpoint.stateful_wrappers import OptimizerState
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.experts import GroupedExperts
from nemo_automodel.components.moe.layers import Gate
from nemo_automodel.components.optim.optimizer import LRSchedulerConfig, build_optimizer_config

pytestmark = pytest.mark.cpu_only

EXPERTS, DIM, INTER, VOCAB = 3, 6, 4, 11
LR, AUX_LR = 0.02, 0.003
BETAS, EPS, MU = (0.9, 0.95), 1e-8, 0.95


class _Model(nn.Module):
    """One block with the parameter names and storage of Qwen3-MoE: ``[E, in, 2 * inter]`` gate and up."""

    def __init__(self) -> None:
        super().__init__()
        config = MoEConfig(
            n_routed_experts=EXPERTS,
            n_shared_experts=0,
            n_activated_experts=2,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=True,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            dim=DIM,
            inter_dim=INTER,
            moe_inter_dim=INTER,
            norm_topk_prob=False,
            dtype=torch.float32,
        )
        self.embed_tokens = nn.Embedding(VOCAB, DIM)
        self.q_proj = nn.Linear(DIM, DIM, bias=False)
        self.input_layernorm = nn.RMSNorm(DIM)
        self.mlp = nn.Module()
        self.mlp.gate = Gate(config)
        self.mlp.experts = GroupedExperts(config)
        self.lm_head = nn.Linear(DIM, VOCAB, bias=False)
        generator = torch.Generator().manual_seed(1996)
        with torch.no_grad():
            for param in self.parameters():
                if param.ndim >= 2:
                    param.copy_(torch.randn(param.shape, generator=generator) * 0.02)


def _logical_matrices(name: str, value: torch.Tensor) -> list[torch.Tensor]:
    """Views of the matrices the paper constrains: one per projection, expert, and gate or up half."""
    if name == "mlp.experts.gate_and_up_projs":
        return [expert[:, cols] for expert in value for cols in (slice(None, INTER), slice(INTER, None))]
    if name == "mlp.experts.down_projs":
        return list(value)
    return [value]


class _AdamDirection:
    """Float64 Adam update ``m_hat / (sqrt(v_hat) + eps)`` of one matrix."""

    def __init__(self) -> None:
        self.m = self.v = 0.0
        self.t = 0

    def __call__(self, grad: torch.Tensor) -> torch.Tensor:
        self.t += 1
        self.m = BETAS[0] * self.m + (1 - BETAS[0]) * grad
        self.v = BETAS[1] * self.v + (1 - BETAS[1]) * grad * grad
        return (self.m / (1 - BETAS[0] ** self.t)) / ((self.v / (1 - BETAS[1] ** self.t)).sqrt() + EPS)


class _MuonDirection:
    """dion.Muon with unit LR on a stand-alone copy of one matrix: its own momentum and orthogonalization."""

    def __init__(self, shape: torch.Size) -> None:
        import dion

        self.target = nn.Parameter(torch.zeros(shape))
        self.base = dion.Muon([self.target], lr=1, mu=MU, weight_decay=0, adjust_lr=None, nesterov=True)

    def __call__(self, grad: torch.Tensor) -> torch.Tensor:
        self.target.detach().zero_()
        self.target.grad = grad.float().clone()
        self.base.step()
        return -self.target.detach().double()


def _hyperball_step(weight: torch.Tensor, update: torch.Tensor, radius: torch.Tensor, lr: float) -> torch.Tensor:
    """Wen et al., arXiv:2606.16899, Eq. 1 in float64."""
    trial = weight - lr * radius * update / update.norm()
    return radius * trial / trial.norm()


def _build(kind: str, model: nn.Module) -> tuple[torch.optim.Optimizer, list]:
    if kind == "adamh":
        settings = {
            "lr": LR,
            "betas": BETAS,
            "eps": EPS,
            "weight_decay": 0.0,
            "fused": False,
            "param_group_overrides": [
                {"pattern": r"norm|embed_tokens|lm_head|mlp\.gate\.weight", "lr_mult": AUX_LR / LR, "wd_mult": 0.0}
            ],
        }
    else:
        settings = {"lr": LR, "mu": MU, "nesterov": True, "scalar_lr": AUX_LR, "scalar_betas": BETAS}
        settings |= {"scalar_eps": EPS, "embed_lr": AUX_LR, "lm_head_lr": AUX_LR}
    optimizer = build_optimizer_config(kind, settings).build(model)[0]
    schedule = LRSchedulerConfig(lr_warmup_steps=0, lr_decay_style="constant", max_lr=LR, min_lr=0.0)
    schedulers = schedule.build([optimizer], SimpleNamespace(max_steps=100, num_epochs=1, epoch_len=None))
    return optimizer, schedulers


@pytest.mark.parametrize("overridden", [False, True])
def test_muonh_schedule_keeps_matrix_base_when_router_is_first(overridden):
    """With only a router and grouped experts, the first nonempty group can be auxiliary."""
    pytest.importorskip("dion")
    model = _Model().mlp
    overrides = [{"pattern": "experts", "lr_mult": 0.5}] if overridden else []
    target = "muonh" if overridden else "nemo_automodel.components.optim.hyperball.MuonH"
    config = build_optimizer_config(target, {"lr": LR, "scalar_lr": AUX_LR, "param_group_overrides": overrides})
    (optimizer,) = config.build(model)
    schedule = LRSchedulerConfig(lr_warmup_steps=2, lr_decay_style="linear", init_lr=0.0, min_lr=0.0)
    (scheduler,) = schedule.build([optimizer], SimpleNamespace(max_steps=10, num_epochs=1, epoch_len=None))
    for delta, factor in ((2, 1.0), (4, 0.5)):
        scheduler.step(delta)
        rates = {id(param): group["lr"] for group in optimizer.param_groups for param in group["params"]}
        assert rates[id(model.gate.weight)] == pytest.approx(AUX_LR * factor)
        for param in model.experts.parameters():
            assert rates[id(param)] == pytest.approx(LR * factor * (0.5 if overridden else 1.0))


@pytest.mark.parametrize("kind", ["adamh", "muonh"])
def test_inactive_expert_and_gate_stay_fixed_during_an_up_update(kind, eager_dion):
    """An empty expert and an inactive half must not inherit a neighbor's update."""
    if kind == "muonh":
        pytest.importorskip("dion")
    model = _Model()
    optimizer, _ = _build(kind, model)
    packed = model.mlp.experts.gate_and_up_projs
    before = packed.detach().clone()
    packed.grad = torch.zeros_like(packed)
    packed.grad[0, 0, INTER] = 1.0
    optimizer.step()
    torch.testing.assert_close(packed[1:], before[1:], rtol=0, atol=0)
    torch.testing.assert_close(packed[0, :, :INTER], before[0, :, :INTER], rtol=0, atol=0)
    # For this rank-one gradient both optimizers have the same normalized direction.
    up = before[0, :, INTER:].double()
    expected = _hyperball_step(up, packed.grad[0, :, INTER:].double(), up.norm(), LR)
    torch.testing.assert_close(packed[0, :, INTER:].double(), expected, rtol=0, atol=2e-7)


@pytest.mark.parametrize("kind", ["adamh", "muonh"])
def test_router_is_auxiliary_and_gate_up_have_separate_spheres(kind, tmp_path, eager_dion):
    if kind == "muonh":
        pytest.importorskip("dion")
    model = _Model()
    names = {id(p): n for n, p in model.named_parameters()}
    optimizer, schedulers = _build(kind, model)

    # Scope and scheduled LR of every parameter, after the scheduler has written the group LRs.
    constrained = {"q_proj.weight", "mlp.experts.gate_and_up_projs", "mlp.experts.down_projs"}
    auxiliary = {"embed_tokens.weight", "input_layernorm.weight", "mlp.gate.weight", "lm_head.weight"}
    seen = {}
    for group in optimizer.param_groups:
        on_sphere = group.get("hyperball", group.get("algorithm") == "muon")
        for param in group["params"]:
            seen[names[id(param)]] = (on_sphere, group["lr"], group.get("packed_matrices", 1))
    assert {n for n, (on_sphere, _, _) in seen.items() if on_sphere} == constrained
    assert {n for n, (on_sphere, _, _) in seen.items() if not on_sphere} == auxiliary
    for name, (on_sphere, lr, packed) in seen.items():
        assert lr == pytest.approx(LR if on_sphere else AUX_LR), name
        assert packed == (2 if name == "mlp.experts.gate_and_up_projs" else 1), name

    params = dict(model.named_parameters())
    expected = {n: params[n].detach().double().clone() for n in constrained | {"mlp.gate.weight"}}
    radii = {n: [m.norm().clone() for m in _logical_matrices(n, expected[n])] for n in constrained}
    make = (lambda matrix: _AdamDirection()) if kind == "adamh" else (lambda matrix: _MuonDirection(matrix.shape))
    directions = {n: [make(m) for m in _logical_matrices(n, expected[n])] for n in constrained}
    router = _AdamDirection()
    # A fused sphere moves the two halves by different relative steps when their gradients differ in size.
    fused = expected["mlp.experts.gate_and_up_projs"].clone()
    fused_radii = [expert.norm().clone() for expert in fused]
    fused_directions = [make(expert) for expert in fused]

    torch.manual_seed(7)
    for step in range(4):
        for name, param in params.items():
            grad = torch.randn_like(param)
            if name == "mlp.experts.gate_and_up_projs":
                grad[..., INTER:] *= 0.1
            param.grad = grad
            if name not in expected:
                continue
            if name == "mlp.gate.weight":
                expected[name] -= AUX_LR * router(grad.double())
                continue
            matrices = _logical_matrices(name, expected[name])
            grads = _logical_matrices(name, grad.double())
            for matrix, g, radius, direction in zip(matrices, grads, radii[name], directions[name], strict=True):
                matrix.copy_(_hyperball_step(matrix, direction(g), radius, LR))
            if name == "mlp.experts.gate_and_up_projs":
                for expert, g, radius, direction in zip(fused, grad.double(), fused_radii, fused_directions):
                    expert.copy_(_hyperball_step(expert, direction(g), radius, LR))
        optimizer.step()
        schedulers[0].step(1)
        for name, value in expected.items():
            torch.testing.assert_close(params[name].double(), value, rtol=0, atol=2e-6, msg=name)
        for name in constrained:
            for matrix, radius in zip(_logical_matrices(name, params[name].detach()), radii[name], strict=True):
                assert matrix.double().norm().item() == pytest.approx(radius.item(), rel=1e-5), name
        packed = params["mlp.experts.gate_and_up_projs"].double()
        assert (packed - fused).abs().max() > 1e-4, "separate spheres must differ from one fused sphere"

        if step == 1:
            # Native checkpoint: the per-half radii and the next steps survive a save and load into a new model.
            dcp.save({"model": model, "optim": OptimizerState(model, optimizer)}, checkpoint_id=tmp_path)
            model = _Model()
            with torch.no_grad():
                for param in model.parameters():
                    param.mul_(3.0)
            optimizer, schedulers = _build(kind, model)
            dcp.load({"model": model, "optim": OptimizerState(model, optimizer)}, checkpoint_id=tmp_path)
            params = dict(model.named_parameters())
            radius = optimizer.state[params["mlp.experts.gate_and_up_projs"]]["initial_radius"]
            assert radius.shape == (EXPERTS, 1, 2)
            torch.testing.assert_close(radius.double().flatten(), torch.stack(radii["mlp.experts.gate_and_up_projs"]))
