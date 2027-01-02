#!/usr/bin/env python3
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

import logging
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from nemo_automodel.components.distributed import megatron_fsdp as mfsdp
from nemo_automodel.components.distributed.config import FSDP2Config, MegatronFSDPConfig
from nemo_automodel.components.distributed.mesh import MeshAxisName, MeshContext


class _FakeModel:
    """Tiny stand-in with `.to()` chaining and optional checkpointing support."""

    def __init__(self, *, supports_gradient_checkpointing: bool):
        self.to_calls = []
        self.gradient_checkpointing_enabled = False
        if supports_gradient_checkpointing:
            self.gradient_checkpointing_enable = MagicMock(side_effect=self._enable_gc)

    def _enable_gc(self):
        self.gradient_checkpointing_enabled = True

    def to(self, *args, **kwargs):
        self.to_calls.append((args, kwargs))
        return self


def _make_manager(mesh, **config_kwargs):
    """Helper to create a MegatronFSDPManager with a mock mesh and config overrides."""
    config = MegatronFSDPConfig(**config_kwargs)
    return mfsdp.MegatronFSDPManager(config=config, device_mesh=mesh)


@pytest.mark.cpu_only
def test_manager_single_rank_accepts_unnamed_mesh() -> None:
    """The legacy single-rank path needs no named parallel axes."""
    model = _FakeModel(supports_gradient_checkpointing=True)
    optimizer = MagicMock()
    reapply = MagicMock()

    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    try:
        mgr = _make_manager(init_device_mesh("cpu", (1,)), activation_checkpointing=True)
        out_model, out_opt = mgr.parallelize(model, optimizer=optimizer, reapply_trainability=reapply)
    finally:
        dist.destroy_process_group()

    assert out_model is model
    assert out_opt is optimizer
    reapply.assert_called_once_with(model)

    # `.to("cuda").to(torch.bfloat16)` chain
    assert [args for (args, _kwargs) in model.to_calls] == [("cuda",), (torch.bfloat16,)]
    model.gradient_checkpointing_enable.assert_called_once_with()
    assert model.gradient_checkpointing_enabled is True


def test_parallelize_world_size_one_logs_error_when_checkpointing_not_supported(monkeypatch, caplog):
    monkeypatch.setattr(mfsdp, "dist", MagicMock(get_world_size=lambda: 1), raising=True)

    mesh = MagicMock()
    mgr = _make_manager(mesh, activation_checkpointing=True)
    model = _FakeModel(supports_gradient_checkpointing=False)

    caplog.set_level(logging.ERROR)
    mgr.parallelize(model, optimizer=None)
    assert "Model does not support gradient checkpointing. Skipping." in caplog.text


@pytest.mark.parametrize("flattened_dp_cp", [False, True])
def test_parallelize_world_size_gt_one_selects_tp_plan_passes_dims_and_warns_on_nonzero3(
    monkeypatch, caplog, flattened_dp_cp
):
    monkeypatch.setattr(mfsdp, "dist", MagicMock(get_world_size=lambda: 8), raising=True)

    # Real MeshContext roots keep dp_cp in _flatten_mapping instead of
    # advertising it in mesh_dim_names.
    mesh = MagicMock()
    mesh.get_rank.return_value = 0
    mesh._get_root_mesh.return_value = mesh
    if flattened_dp_cp:
        mesh.mesh_dim_names = ("dp", "cp", "tp")
        mesh._flatten_mapping = {"dp_cp": MagicMock()}
    else:
        mesh.mesh_dim_names = ("dp_cp", "tp")
        mesh._flatten_mapping = {}
    tp_mesh = MagicMock()
    tp_mesh.size.return_value = 2
    mesh.__getitem__ = lambda self, key: tp_mesh if key == "tp" else MagicMock()

    # Plan selection and strategy call should be delegated
    tp_plan = {"some.layer": object()}
    get_plan_mock = MagicMock(return_value=tp_plan)
    strat_mock = MagicMock(return_value=("parallel_model", "parallel_opt"))
    monkeypatch.setattr(mfsdp, "_get_parallel_plan", get_plan_mock, raising=True)
    monkeypatch.setattr(mfsdp, "megatron_fsdp_strategy_parallelize", strat_mock, raising=True)

    mgr = _make_manager(
        mesh,
        activation_checkpointing=True,
        zero_dp_strategy=2,
        report_nan_in_param_grad=True,
    )

    caplog.set_level(logging.WARNING)
    out_model, out_opt = mgr.parallelize(model=object(), optimizer="opt")
    assert (out_model, out_opt) == ("parallel_model", "parallel_opt")

    # Activation checkpointing is not supported here; should emit an error log.
    assert "Activation checkpointing is not yet supported with MegatronFSDP. Skipping." in caplog.text

    # zero_dp_strategy warning is emitted only on rank 0
    assert "MegatronFSDP zero_dp_strategy is not 3" in caplog.text

    # TP plan should be selected when tp mesh size > 1
    get_plan_mock.assert_called_once()
    plan_args, plan_kwargs = get_plan_mock.call_args
    assert plan_args[0] is not None  # model object
    assert plan_kwargs["sequence_parallel"] is False
    assert plan_kwargs["tp_shard_plan"] is None

    # Strategy should receive computed mesh dim names
    strat_mock.assert_called_once()
    strat_kwargs = strat_mock.call_args.kwargs
    assert strat_kwargs["device_mesh"] is mesh
    assert strat_kwargs["tp_shard_plan"] == tp_plan
    assert strat_kwargs["dp_shard_dim"] == "dp_cp"
    assert strat_kwargs["tp_dim"] == "tp"
    assert strat_kwargs["check_for_nan_in_grad"] is True
    assert strat_kwargs["report_nan_in_param_grad"] is True


def test_parallelize_world_size_gt_one_skips_tp_plan_when_tp_size_is_one(monkeypatch, capsys):
    monkeypatch.setattr(mfsdp, "dist", MagicMock(get_world_size=lambda: 2), raising=True)

    mesh = MagicMock()
    mesh.get_rank.return_value = 0
    mesh.mesh_dim_names = ("dp", "cp", "tp")
    tp_mesh = MagicMock()
    tp_mesh.size.return_value = 1
    mesh.__getitem__ = lambda self, key: tp_mesh if key == "tp" else MagicMock()

    get_plan_mock = MagicMock()
    strat_mock = MagicMock(return_value=("m", "o"))
    monkeypatch.setattr(mfsdp, "_get_parallel_plan", get_plan_mock, raising=True)
    monkeypatch.setattr(mfsdp, "megatron_fsdp_strategy_parallelize", strat_mock, raising=True)

    mgr = _make_manager(mesh)
    out_model, out_opt = mgr.parallelize(model=object(), optimizer=object())
    assert (out_model, out_opt) == ("m", "o")

    # No TP -> do not ask for a TP plan
    get_plan_mock.assert_not_called()

    # dp_shard_dim should be "dp" when dp_cp is not in mesh_dim_names
    strat_kwargs = strat_mock.call_args.kwargs
    assert strat_kwargs["tp_shard_plan"] is None
    assert strat_kwargs["dp_shard_dim"] == "dp"

    # zero_dp_strategy default is 3 -> no warning print
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("strategy_config", [None, FSDP2Config()])
def test_parallelize_megatron_fsdp_rejects_invalid_strategy_config(strategy_config):
    mesh = MagicMock()
    mesh.mesh_dim_names = ("dp", "tp")
    context = MeshContext(device_mesh=mesh, strategy_config=strategy_config)

    with pytest.raises(TypeError, match="Megatron-FSDP parallelization requires MegatronFSDPConfig"):
        mfsdp.parallelize_megatron_fsdp(_FakeModel(supports_gradient_checkpointing=False), context)


def test_parallelize_megatron_fsdp_requires_device_mesh():
    context = MeshContext(device_mesh=None, strategy_config=MegatronFSDPConfig())

    with pytest.raises(ValueError, match="Megatron-FSDP parallelization requires mesh_context.device_mesh."):
        mfsdp.parallelize_megatron_fsdp(_FakeModel(supports_gradient_checkpointing=False), context)


@pytest.mark.parametrize(
    ("config_ac", "mesh_ac", "expect_ac"),
    [
        (True, False, True),
        (False, True, False),
    ],
)
def test_parallelize_megatron_fsdp_world_size_one_preserves_ac_and_reapply_trainability(
    monkeypatch, config_ac, mesh_ac, expect_ac
):
    monkeypatch.setattr(mfsdp, "dist", MagicMock(get_world_size=lambda: 1), raising=True)

    mesh = MagicMock()
    mesh.mesh_dim_names = ("dp", "tp")
    reapply = MagicMock()
    context = MeshContext(
        device_mesh=mesh,
        strategy_config=MegatronFSDPConfig(activation_checkpointing=config_ac),
        activation_checkpointing=mesh_ac,
        reapply_trainability=reapply,
    )
    model = _FakeModel(supports_gradient_checkpointing=True)
    optimizer = MagicMock()

    out_model, out_opt = mfsdp.parallelize_megatron_fsdp(model, context, optimizer=optimizer)

    assert out_model is model
    assert out_opt is optimizer
    assert [args for (args, _kwargs) in model.to_calls] == [("cuda",), (torch.bfloat16,)]
    assert model.gradient_checkpointing_enabled is expect_ac
    reapply.assert_called_once_with(model)


@pytest.mark.parametrize(
    ("mesh_dim_names", "has_flattened_dp_cp", "tp_size", "expected_dp_shard_dim"),
    [
        (("dp", "cp", "tp"), True, 2, MeshAxisName.DP_CP),
        (("dp_cp", "tp"), False, 2, MeshAxisName.DP_CP),
        (("dp", "cp", "tp"), False, 1, MeshAxisName.DP),
    ],
)
def test_parallelize_megatron_fsdp_world_size_gt_one_from_mesh_context(
    monkeypatch, mesh_dim_names, has_flattened_dp_cp, tp_size, expected_dp_shard_dim
):
    monkeypatch.setattr(mfsdp, "dist", MagicMock(get_world_size=lambda: 4), raising=True)

    mesh = MagicMock()
    mesh.get_rank.return_value = 0
    mesh._get_root_mesh.return_value = mesh
    mesh.mesh_dim_names = mesh_dim_names
    mesh._flatten_mapping = {"dp_cp": MagicMock()} if has_flattened_dp_cp else {}
    tp_mesh = MagicMock()
    tp_mesh.size.return_value = tp_size
    mesh.__getitem__ = lambda self, key: tp_mesh if key == "tp" else MagicMock()

    tp_plan = {"some.layer": object()}
    get_plan_mock = MagicMock(return_value=tp_plan)
    strat_mock = MagicMock(return_value=("parallel_model", "parallel_opt"))
    monkeypatch.setattr(mfsdp, "_get_parallel_plan", get_plan_mock, raising=True)
    monkeypatch.setattr(mfsdp, "megatron_fsdp_strategy_parallelize", strat_mock, raising=True)

    reapply = MagicMock()
    optimizer = MagicMock()
    context = MeshContext.from_meshes(
        mesh,
        strategy_config=MegatronFSDPConfig(report_nan_in_param_grad=True),
        reapply_trainability=reapply,
    )

    out_model, out_opt = mfsdp.parallelize_megatron_fsdp(object(), context, optimizer=optimizer)

    assert (out_model, out_opt) == ("parallel_model", "parallel_opt")
    if tp_size > 1:
        get_plan_mock.assert_called_once()
        assert get_plan_mock.call_args.kwargs["tp_size"] == tp_size
    else:
        get_plan_mock.assert_not_called()

    strat_kwargs = strat_mock.call_args.kwargs
    assert strat_kwargs["device_mesh"] is mesh
    assert strat_kwargs["optimizer"] is optimizer
    assert strat_kwargs["tp_shard_plan"] == (tp_plan if tp_size > 1 else None)
    assert strat_kwargs["dp_shard_dim"] == expected_dp_shard_dim
    assert strat_kwargs["tp_dim"] == MeshAxisName.TP
    assert strat_kwargs["reapply_trainability"] is reapply
    assert strat_kwargs["report_nan_in_param_grad"] is True


def test_manager_parallelize_forwards_optimizer_and_reapply_via_mesh_context(monkeypatch):
    monkeypatch.setattr(mfsdp, "dist", MagicMock(get_world_size=lambda: 2))
    mesh = MagicMock()
    mesh.mesh_dim_names = ("dp", "tp")
    mgr = _make_manager(mesh, activation_checkpointing=False)
    reapply = MagicMock()
    optimizer = MagicMock()
    model = object()
    captured = {}

    def fake_parallelize(mod, ctx, *, optimizer=None):
        captured["model"] = mod
        captured["ctx"] = ctx
        captured["optimizer"] = optimizer
        return ("m", "o")

    monkeypatch.setattr(mfsdp, "parallelize_megatron_fsdp", fake_parallelize, raising=True)

    out = mgr.parallelize(model, optimizer=optimizer, reapply_trainability=reapply)
    assert out == ("m", "o")
    assert captured["model"] is model
    assert captured["optimizer"] is optimizer
    assert isinstance(captured["ctx"], MeshContext)
    assert captured["ctx"].device_mesh is mesh
    assert captured["ctx"].strategy_config is mgr.config
    assert captured["ctx"].reapply_trainability is reapply
    assert captured["ctx"].activation_checkpointing is False
