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

"""Unit-hypersphere weights: the projection every optimizer step ends with, and how optimizers get it."""

import copy
import datetime
import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn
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
from nemo_automodel.components.optim.optimizer import AdamConfig, build_optimizer_config

requires_cuda = pytest.mark.run_only_on("GPU")


class _HypersphereNet(nn.Module, UnitHypersphereWeights):
    """An embedding with unit-norm rows, a projection with unit-norm columns and an unconstrained head."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.proj = nn.Linear(8, 8, bias=False)
        self.head = nn.Linear(8, 16)
        normalize_hypersphere_weights(self.weight_specs())

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.proj(self.embed(ids)))

    def weight_specs(self) -> list[tuple[str, torch.Tensor, int]]:
        return [("embed.weight", self.embed.weight, 1), ("proj.weight", self.proj.weight, 0)]


def _train_step(model: nn.Module, optimizer: torch.optim.Optimizer, ids: torch.Tensor) -> None:
    model(ids).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad()


def _max_norm_error(weight: torch.Tensor, axis: int) -> float:
    return (weight.detach().norm(dim=axis) - 1).abs().max().item()


@pytest.mark.parametrize(
    "target, optimizer_cls",
    [("adam", torch.optim.Adam), ("torch.optim.AdamW", torch.optim.AdamW)],
    ids=["typed_config", "yaml_target"],
)
def test_optimizers_built_for_a_hypersphere_model_end_every_step_with_the_projection(target, optimizer_cls):
    # A registry name builds a typed config, a YAML ``_target_`` the factory config: both register the projection.
    torch.manual_seed(0)
    model = _HypersphereNet()
    reference = copy.deepcopy(model)
    (optimizer,) = build_optimizer_config(target, {"lr": 1e-2, "weight_decay": 0.0}).build(model)
    assert type(optimizer) is optimizer_cls
    reference_optimizer = optimizer_cls(reference.parameters(), lr=1e-2, weight_decay=0.0)
    ids = torch.randint(0, 16, (4, 6))
    for _ in range(3):
        _train_step(model, optimizer, ids)
        _train_step(reference, reference_optimizer, ids)
        normalize_hypersphere_weights(reference.weight_specs(), reference_optimizer)
        for (name, param), expected in zip(model.named_parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(param, expected, atol=0, rtol=0, msg=name)


def test_the_projection_covers_only_the_weights_its_optimizer_updates():
    torch.manual_seed(0)
    model = _HypersphereNet()
    projected = torch.optim.SGD([model.proj.weight], lr=0.5)
    unprojected = torch.optim.SGD([model.embed.weight, *model.head.parameters()], lr=0.5)
    register_hypersphere_projection(projected, model)
    model(torch.randint(0, 16, (4, 6))).square().mean().backward()
    unprojected.step()  # first, so that a projection of every weight would also put the embedding back
    projected.step()
    assert _max_norm_error(model.proj.weight, 0) < 1e-5
    assert _max_norm_error(model.embed.weight, 1) > 1e-3  # updated by the other optimizer only


def test_a_registered_projection_runs_after_every_step_until_removed():
    # A trainer that builds its own optimizer (outside the optimizer configs) registers the projection once.
    torch.manual_seed(0)
    model = _HypersphereNet()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    handle = register_hypersphere_projection(optimizer, model)
    ids = torch.randint(0, 16, (4, 6))
    for _ in range(2):
        _train_step(model, optimizer, ids)
        assert max(_max_norm_error(weight, axis) for _, weight, axis in model.weight_specs()) < 1e-5
    handle.remove()
    _train_step(model, optimizer, ids)
    assert _max_norm_error(model.proj.weight, 0) > 1e-3


def test_models_without_hypersphere_weights_train_as_before():
    torch.manual_seed(0)
    model = nn.Linear(4, 4)
    reference = copy.deepcopy(model)
    (optimizer,) = AdamConfig(lr=1e-2).build(model)
    reference_optimizer = torch.optim.Adam(reference.parameters(), lr=1e-2, weight_decay=AdamConfig.weight_decay)
    x = torch.randn(3, 4)
    for module, opt in ((model, optimizer), (reference, reference_optimizer)):
        module(x).square().mean().backward()
        opt.step()
    for (name, param), expected in zip(model.named_parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(param, expected, atol=0, rtol=0, msg=name)


def test_resuming_from_the_optimizer_state_dict_continues_the_run():
    torch.manual_seed(0)
    ids = torch.randint(0, 16, (4, 6))
    model = _HypersphereNet()
    (optimizer,) = AdamConfig(lr=1e-2, weight_decay=0.0).build(model)
    _train_step(model, optimizer, ids)
    assert len(optimizer.state_dict()["param_groups"]) == 1  # the plain Adam layout: the projection holds no state
    resumed = _HypersphereNet()
    resumed.load_state_dict(model.state_dict())
    (resumed_optimizer,) = AdamConfig(lr=1e-2, weight_decay=0.0).build(resumed)
    # A copy, as after a checkpoint round trip: state_dict() returns the live moment tensors.
    resumed_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    _train_step(model, optimizer, ids)
    _train_step(resumed, resumed_optimizer, ids)
    for (name, param), expected in zip(resumed.named_parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(param, expected, atol=0, rtol=0, msg=name)


def test_unit_hypersphere_weights_requires_its_subclasses_to_list_the_weights():
    with pytest.raises(NotImplementedError, match="weight_specs"):
        UnitHypersphereWeights().weight_specs()


@requires_cuda
def test_bf16_remainder_split_roundtrip():
    x = torch.randn(4096, device="cuda") * 3
    p = torch.empty(4096, device="cuda", dtype=torch.bfloat16)
    r = torch.empty(4096, device="cuda", dtype=torch.int16)
    _split_into_bf16_remainder(x.clone(), p, r)
    assert torch.equal(_combine_bf16_remainder(p, r), x)
    assert (p.float() - x).abs().max() <= x.abs().max() * 2**-8  # bf16 is a nearest rounding of the master


@requires_cuda
@pytest.mark.parametrize("steps", [3])
def test_normalization_with_te_param_remainders_matches_fp32_masters(steps):
    te_adam = pytest.importorskip("transformer_engine.pytorch.optimizers.fused_adam")

    torch.manual_seed(0)
    w0 = F.normalize(torch.randn(64, 256, device="cuda"), dim=-1).to(torch.bfloat16)
    pa = torch.nn.Parameter(w0.clone())  # remainders
    pb = torch.nn.Parameter(w0.clone())  # explicit fp32 masters
    kw = dict(lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0, master_weights=True)
    opt_a = te_adam.FusedAdam([pa], store_param_remainders=True, **kw)
    opt_b = te_adam.FusedAdam([pb], store_param_remainders=False, **kw)
    for _ in range(steps):
        g = torch.randn_like(pa)
        pa.grad, pb.grad = g.clone(), g.clone()
        opt_a.step()
        opt_b.step()
        normalize_hypersphere_weights([("w", pa, 1)], opt_a)
        normalize_hypersphere_weights([("w", pb, 1)], opt_b)
        master_a = _combine_bf16_remainder(pa.detach(), opt_a.state[pa]["master_param"])
        master_b = opt_b.state[pb]["master_param"]
        torch.testing.assert_close(master_a, master_b, atol=0, rtol=0)
        torch.testing.assert_close(master_a.norm(dim=1), torch.ones(64, device="cuda"), atol=1e-5, rtol=0)
        # the bf16 parameters agree up to TE's round-half-up vs PyTorch's round-half-even ties
        assert (pa.float() - pb.float()).abs().max() <= 2**-8


@requires_cuda
def test_normalization_of_fp32_parameters_ignores_te_unused_master_copy():
    # TE FusedAdam keeps a master_param for fp32 parameters too, but updates the parameter itself and leaves that
    # copy at its initial value: the normalization must start from the updated parameter.
    te_adam = pytest.importorskip("transformer_engine.pytorch.optimizers.fused_adam")
    torch.manual_seed(0)
    p = torch.nn.Parameter(F.normalize(torch.randn(64, 256, device="cuda"), dim=-1))
    w0 = p.detach().clone()
    opt = te_adam.FusedAdam([p], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0, master_weights=True)
    p.grad = torch.randn_like(p)
    opt.step()
    updated = p.detach().clone()
    assert (updated - w0).abs().max() > 1e-3
    normalize_hypersphere_weights([("w", p, 1)], opt)
    expected = updated / (updated.square().sum(dim=1, keepdim=True).sqrt() + 1e-6)
    torch.testing.assert_close(p.detach(), expected, atol=1e-6, rtol=1e-6)


def _dtensor_negative_axis_worker(rank: int, world_size: int, init_file: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        torch.manual_seed(0)
        full = torch.randn(6, 8)
        expected_rows = full / (full.square().sum(dim=1, keepdim=True).sqrt() + 1e-6)
        expected_cols = full / (full.square().sum(dim=0, keepdim=True).sqrt() + 1e-6)

        if world_size == 2:
            mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",))

            # Shard(1) normalized along negative axis=-1 must all-reduce across dp.
            row_sharded = distribute_tensor(full.clone(), mesh, [Shard(1)])
            normalize_hypersphere_weight_(row_sharded, axis=-1)
            torch.testing.assert_close(row_sharded.full_tensor(), expected_rows, atol=1e-5, rtol=1e-5)

            # Shard(0) normalized along negative axis=-2 must all-reduce across dp.
            col_sharded = nn.Parameter(distribute_tensor(full.clone(), mesh, [Shard(0)]))
            normalize_hypersphere_weights([("w", col_sharded, -2)])
            assert isinstance(col_sharded, DTensor)
            torch.testing.assert_close(col_sharded.full_tensor(), expected_cols, atol=1e-5, rtol=1e-5)
        else:
            mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))

            # 2D FSDP2 (Shard(0)) x TP (Shard(1)): axis=-1 reduces across tp only; axis=-2 across dp only.
            sharded_2d = distribute_tensor(full.clone(), mesh, [Shard(0), Shard(1)])
            normalize_hypersphere_weight_(sharded_2d, axis=-1)
            torch.testing.assert_close(sharded_2d.full_tensor(), expected_rows, atol=1e-5, rtol=1e-5)

            sharded_2d = distribute_tensor(full.clone(), mesh, [Shard(0), Shard(1)])
            normalize_hypersphere_weight_(sharded_2d, axis=-2)
            torch.testing.assert_close(sharded_2d.full_tensor(), expected_cols, atol=1e-5, rtol=1e-5)
    finally:
        dist.destroy_process_group()


def test_dtensor_negative_axis_normalizes_globally(tmp_path, monkeypatch):
    if "GLOO_SOCKET_IFNAME" not in os.environ:
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    init_file = str(tmp_path / "dist_init")
    mp.spawn(_dtensor_negative_axis_worker, args=(2, init_file), nprocs=2, join=True)


def test_dtensor_2d_mesh_negative_axis_normalizes_globally(tmp_path, monkeypatch):
    if "GLOO_SOCKET_IFNAME" not in os.environ:
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    init_file = str(tmp_path / "dist_init_2d")
    mp.spawn(_dtensor_negative_axis_worker, args=(4, init_file), nprocs=4, join=True)
