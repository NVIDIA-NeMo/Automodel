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

"""Tests for the model-owned parallelization contract."""

from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule

from nemo_automodel.components.distributed import (
    DDPConfig,
    FSDP2Config,
    MegatronFSDPConfig,
    MeshContext,
    ModelParallelizer,
)
from nemo_automodel.components.distributed.model_parallelizer import (
    _parallelize_moe,
    get_model_parallelizer,
    parallelize_model,
)


class _Sidecar:
    def __init__(self) -> None:
        self.context = None

    def parallelize(self, model, context, /):
        self.context = context
        model.was_parallelized = True
        return model


def _context() -> MeshContext:
    return MeshContext(strategy_config=FSDP2Config())


def test_contract_is_runtime_lightweight():
    assert hasattr(ModelParallelizer, "parallelize")
    assert not hasattr(ModelParallelizer(), "strategy")
    assert {
        "device_mesh",
        "moe_mesh",
        "strategy_config",
        "moe_parallel_config",
        "activation_checkpointing",
        "reapply_trainability",
    } <= MeshContext.__dataclass_fields__.keys()


def test_model_class_supplies_sidecar():
    sidecar = _Sidecar()

    class Model(nn.Module):
        parallelizer = sidecar

    model = Model()
    assert parallelize_model(model, _context()) is model
    assert model.was_parallelized is True
    assert sidecar.context is not None


def test_model_inherits_sidecar_from_base_class():
    sidecar = _Sidecar()

    class Base(nn.Module):
        parallelizer = sidecar

    class Model(Base):
        pass

    assert get_model_parallelizer(Model()) is sidecar


def test_missing_sidecar_uses_default():
    assert isinstance(get_model_parallelizer(nn.Linear(2, 2)), ModelParallelizer)


def test_invalid_sidecar_fails_at_setup():
    class Model(nn.Module):
        parallelizer = object()

    with pytest.raises(TypeError, match="must implement parallelize"):
        get_model_parallelizer(Model())


def test_legacy_manager_classes_are_deprecated(monkeypatch):
    from nemo_automodel.components.distributed import ddp, fsdp2, megatron_fsdp

    monkeypatch.setattr(ddp.DDPManager, "_setup_distributed", lambda self: None)

    with pytest.warns(DeprecationWarning, match="DDPManager is deprecated and will be removed in 0.8"):
        ddp.DDPManager(DDPConfig())
    with pytest.warns(DeprecationWarning, match="FSDP2Manager is deprecated and will be removed in 0.8"):
        fsdp2.FSDP2Manager(FSDP2Config(), device_mesh=Mock())
    with pytest.warns(DeprecationWarning, match="MegatronFSDPManager is deprecated and will be removed in 0.8"):
        megatron_fsdp.MegatronFSDPManager(MegatronFSDPConfig(), device_mesh=Mock())


def test_fsdp2_dispatch_receives_model_parallelizer(monkeypatch):
    parallelizer = ModelParallelizer()
    model = nn.Linear(2, 2)
    sentinel = nn.Linear(2, 2)
    context = _context()
    call = Mock(return_value=sentinel)
    monkeypatch.setattr("nemo_automodel.components.distributed.model_parallelizer._parallelize_fsdp2", call)

    assert parallelizer.parallelize(model, context) is sentinel
    call.assert_called_once_with(model, context, parallelizer=parallelizer)


@pytest.mark.parametrize("ep_size", [1, 2])
@pytest.mark.parametrize("reject", [False, True])
def test_model_preparation_precedes_strategy_dispatch(monkeypatch, ep_size, reject):
    """Validation must fail before either executor can mutate parameter ownership."""

    class PreparedSidecar(ModelParallelizer):
        def _prepare_model(self, model, mesh_context):
            assert mesh_context is context
            if reject:
                raise ValueError("unsupported topology")
            model.prepared = True

    model = nn.Linear(2, 2)
    context = SimpleNamespace(cp_size=1, ep_size=ep_size, strategy_config=FSDP2Config())

    def execute(model, context, *, parallelizer):
        assert model.prepared
        return model

    executor = Mock(side_effect=execute)
    target = "_parallelize_moe" if ep_size > 1 else "_parallelize_fsdp2"
    monkeypatch.setattr(f"nemo_automodel.components.distributed.model_parallelizer.{target}", executor)
    parallelizer = PreparedSidecar()
    if reject:
        with pytest.raises(ValueError, match="unsupported topology"):
            parallelizer.parallelize(model, context)
        executor.assert_not_called()
    else:
        assert parallelizer.parallelize(model, context) is model
        executor.assert_called_once_with(model, context, parallelizer=parallelizer)


def test_specialized_sidecar_routes_ep_through_unified_moe_executor(monkeypatch):
    parallelizer = ModelParallelizer()
    model = nn.Linear(2, 2)
    context = SimpleNamespace(cp_size=1, ep_size=2, strategy_config=FSDP2Config())
    call = Mock(return_value=model)
    monkeypatch.setattr("nemo_automodel.components.distributed.model_parallelizer._parallelize_moe", call)

    assert parallelizer.parallelize(model, context) is model
    call.assert_called_once_with(model, context, parallelizer=parallelizer)


def test_sidecar_apply_moe_hook_replaces_unified_moe_executor(monkeypatch):
    class _TowerSidecar(ModelParallelizer):
        def __init__(self) -> None:
            self.context = None

        def _apply_moe(self, model, mesh_context):
            self.context = mesh_context
            return model

    parallelizer = _TowerSidecar()
    model = nn.Linear(2, 2)
    context = SimpleNamespace(cp_size=1, ep_size=2, strategy_config=FSDP2Config())
    call = Mock()
    monkeypatch.setattr("nemo_automodel.components.distributed.model_parallelizer._parallelize_moe", call)

    assert parallelizer.parallelize(model, context) is model
    assert parallelizer.context is context
    call.assert_not_called()


def test_sidecar_apply_unsharded_hook_replaces_single_rank_flow(monkeypatch):
    class _TowerSidecar(ModelParallelizer):
        def __init__(self) -> None:
            self.context = None

        def _apply_unsharded(self, model, mesh_context):
            self.context = mesh_context
            return model

    parallelizer = _TowerSidecar()
    model = nn.Linear(2, 2)
    context = SimpleNamespace(cp_size=1, ep_size=1, device_mesh=object(), strategy_config=FSDP2Config())
    unsharded = Mock()
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.model_parallelizer._parallelize_unsharded_fsdp2", unsharded
    )
    monkeypatch.setattr("nemo_automodel.components.distributed.fsdp2.fsdp2_sharding_enabled", lambda mesh: False)

    assert parallelizer.parallelize(model, context) is model
    assert parallelizer.context is context
    unsharded.assert_not_called()


def test_offload_of_the_experts_alone_prepares_the_model_as_on_one_rank_and_offloads_its_packed_experts(monkeypatch):
    policy = CPUOffloadPolicy()
    config = FSDP2Config(offload_policy=policy, offload_packed_experts=True, offload_packed_experts_keep_on_device=3)
    model, prepared = nn.Linear(2, 2), nn.Linear(2, 2)
    context = SimpleNamespace(cp_size=1, ep_size=1, device_mesh=object(), strategy_config=config)
    unsharded = Mock(return_value=prepared)
    offload = Mock()
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.model_parallelizer._parallelize_unsharded_fsdp2", unsharded
    )
    monkeypatch.setattr("nemo_automodel.components.distributed.fsdp2.fsdp2_sharding_enabled", lambda mesh: False)
    monkeypatch.setattr("nemo_automodel.components.moe.quantized_experts.offload_packed_experts", offload)

    assert parallelize_model(model, context) is prepared
    unsharded.assert_called_once_with(model, context, parallelizer=get_model_parallelizer(model))
    offload.assert_called_once_with(prepared, policy, keep_on_device=3)


def test_offload_of_the_experts_alone_is_refused_for_a_model_prepared_with_fsdp_units_of_its_own(monkeypatch):
    config = FSDP2Config(offload_policy=CPUOffloadPolicy(), offload_packed_experts=True)
    model, prepared = nn.Linear(2, 2), nn.Sequential(nn.Linear(2, 2))
    # What fully_shard does to the class of a module it makes a unit of.
    prepared[0].__class__ = type("FSDPLinear", (FSDPModule, nn.Linear), {})
    context = SimpleNamespace(cp_size=1, ep_size=1, device_mesh=object(), strategy_config=config)
    offload = Mock()
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.model_parallelizer._parallelize_unsharded_fsdp2",
        Mock(return_value=prepared),
    )
    monkeypatch.setattr("nemo_automodel.components.distributed.fsdp2.fsdp2_sharding_enabled", lambda mesh: False)
    monkeypatch.setattr("nemo_automodel.components.moe.quantized_experts.offload_packed_experts", offload)

    with pytest.raises(NotImplementedError, match="ModelParallelizer wraps in FSDP units on one rank"):
        parallelize_model(model, context)
    offload.assert_not_called()


def test_offload_of_the_experts_alone_is_refused_on_a_mesh_of_several_ranks(monkeypatch):
    config = FSDP2Config(offload_policy=CPUOffloadPolicy(), offload_packed_experts=True)
    device_mesh = SimpleNamespace(size=lambda: 4)
    context = SimpleNamespace(cp_size=1, ep_size=1, device_mesh=device_mesh, strategy_config=config)
    offload = Mock()
    monkeypatch.setattr("nemo_automodel.components.distributed.fsdp2.fsdp2_sharding_enabled", lambda mesh: True)
    monkeypatch.setattr("nemo_automodel.components.moe.quantized_experts.offload_packed_experts", offload)

    with pytest.raises(ValueError, match="one rank, and this mesh has 4"):
        parallelize_model(nn.Linear(2, 2), context)
    offload.assert_not_called()


def test_offload_of_the_experts_alone_is_refused_with_expert_parallelism(monkeypatch):
    config = FSDP2Config(offload_policy=CPUOffloadPolicy(), offload_packed_experts=True)
    context = SimpleNamespace(cp_size=1, ep_size=2, device_mesh=object(), strategy_config=config)
    moe = Mock()
    monkeypatch.setattr("nemo_automodel.components.distributed.model_parallelizer._parallelize_moe", moe)

    with pytest.raises(ValueError, match="without expert parallelism"):
        parallelize_model(nn.Linear(2, 2), context)
    moe.assert_not_called()


def test_moe_executor_uses_generic_sharding_by_default(monkeypatch):
    parallelizer = ModelParallelizer()
    model = nn.Linear(2, 2)
    context = SimpleNamespace(
        ep_size=2,
        device_mesh=object(),
        moe_mesh=object(),
        strategy_config=FSDP2Config(),
        moe_parallel_config=None,
        activation_checkpointing=False,
        reapply_trainability=None,
        parallelize_axis_kwargs=lambda: {},
    )
    executor = Mock()
    monkeypatch.setattr("nemo_automodel.components.moe.parallelizer.parallelize_model", executor)

    assert _parallelize_moe(model, context, parallelizer=parallelizer) is model
    assert executor.call_args.kwargs["model_parallelizer"] is None


def test_moe_executor_receives_opted_in_model_parallelizer(monkeypatch):
    class MoEModelParallelizer(ModelParallelizer):
        _customizes_moe_fsdp = True

    parallelizer = MoEModelParallelizer()
    model = nn.Linear(2, 2)
    context = SimpleNamespace(
        ep_size=2,
        device_mesh=object(),
        moe_mesh=object(),
        strategy_config=FSDP2Config(),
        moe_parallel_config=None,
        activation_checkpointing=False,
        reapply_trainability=None,
        parallelize_axis_kwargs=lambda: {},
    )
    executor = Mock()
    monkeypatch.setattr("nemo_automodel.components.moe.parallelizer.parallelize_model", executor)

    assert _parallelize_moe(model, context, parallelizer=parallelizer) is model
    assert executor.call_args.kwargs["model_parallelizer"] is parallelizer


@pytest.mark.parametrize(
    ("strategy", "executor_name"),
    [
        (DDPConfig(), "_parallelize_ddp"),
        (MegatronFSDPConfig(), "_parallelize_megatron_fsdp"),
    ],
)
def test_model_parallelizer_dispatches_non_fsdp2_strategies(monkeypatch, strategy, executor_name):
    model = nn.Linear(2, 2)
    context = MeshContext(strategy_config=strategy)
    executor = Mock(return_value=model)
    monkeypatch.setattr(f"nemo_automodel.components.distributed.model_parallelizer.{executor_name}", executor)

    assert ModelParallelizer().parallelize(model, context) is model
    executor.assert_called_once_with(model, context)


@pytest.mark.parametrize(
    ("mesh_mode", "config_mode", "expected"),
    [(False, False, False), (True, False, True), (False, "selective", "selective"), ("selective", True, "selective")],
)
def test_ddp_applies_mesh_context_activation_checkpointing(monkeypatch, mesh_mode, config_mode, expected):
    """DDP uses the mesh mode when enabled and preserves config-only checkpointing."""
    from nemo_automodel.components.distributed.model_parallelizer import _parallelize_ddp

    model = nn.Linear(2, 2)
    executor = Mock(return_value=model)
    monkeypatch.setattr("nemo_automodel.components.distributed.ddp.parallelize_ddp", executor)

    config = DDPConfig(activation_checkpointing=config_mode)
    _parallelize_ddp(model, MeshContext(strategy_config=config, activation_checkpointing=mesh_mode))

    assert executor.call_args.args[1].activation_checkpointing == expected
    assert config.activation_checkpointing == config_mode


def _ddp_checkpointing_worker(rank: int, world_size: int, rendezvous: str) -> None:
    def loss(model: nn.Module, batch_rank: int) -> torch.Tensor:
        # Replay each rank's distinct batch and dropout masks in the reference.
        torch.manual_seed(100 + batch_rank)
        inputs = torch.randn(2, 4, 8)
        targets = torch.randn_like(inputs)
        return nn.functional.mse_loss(model(inputs), targets)

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=30)
    )
    try:
        torch.manual_seed(7)
        layer = nn.TransformerEncoderLayer(d_model=8, nhead=2, dim_feedforward=16, dropout=0.3, batch_first=True)
        template = nn.TransformerEncoder(layer, num_layers=1)
        reference = deepcopy(template)
        for batch_rank in range(world_size):
            (loss(reference, batch_rank) / world_size).backward()
        ref_grads = [p.grad for p in reference.parameters()]
        ref_norm = nn.utils.get_total_norm(ref_grads, error_if_nonfinite=True)
        torch.optim.SGD(reference.parameters(), lr=0.1).step()

        for enabled in (False, True):
            model = deepcopy(template)
            # Non-reentrant checkpointing can stop recomputation before a forward hook fires.
            attention_calls = []
            model.layers[0].self_attn.register_forward_pre_hook(lambda *_: attention_calls.append(1))
            context = MeshContext(
                strategy_config=DDPConfig(), activation_checkpointing=enabled, ddp_device=torch.device("cpu")
            )
            model = parallelize_model(model, context)
            assert isinstance(model, nn.parallel.DistributedDataParallel) == (world_size > 1)
            local_loss = loss(model, rank)
            assert len(attention_calls) == 1
            local_loss.backward()
            assert len(attention_calls) == (2 if enabled else 1)

            grads = [p.grad for p in model.parameters()]
            torch.testing.assert_close(grads, ref_grads)
            torch.testing.assert_close(nn.utils.get_total_norm(grads, error_if_nonfinite=True), ref_norm)
            torch.optim.SGD(model.parameters(), lr=0.1).step()
            torch.testing.assert_close(list(model.parameters()), list(reference.parameters()))
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize("world_size", [1, 2])
def test_ddp_mesh_checkpointing_recomputes_and_preserves_training_step(tmp_path: Path, world_size: int) -> None:
    torch.multiprocessing.spawn(
        _ddp_checkpointing_worker, args=(world_size, (tmp_path / "rendezvous").as_uri()), nprocs=world_size
    )


@pytest.fixture(params=["default", "qwen35", "nemotron"])
def mtp_parallelizer(request):
    from nemo_automodel.components.models.nemotron_v3.parallelization import NemotronHModelParallelizer
    from nemo_automodel.components.models.qwen3_5.parallelization import Qwen3_5ModelParallelizer

    return {
        "default": ModelParallelizer,
        "qwen35": Qwen3_5ModelParallelizer,
        "nemotron": NemotronHModelParallelizer,
    }[request.param]()


def _mtp_context(*, pp_size=2, cp_size=2, ep_size=1):
    mesh = MagicMock(spec=DeviceMesh)
    mesh.mesh_dim_names = ("pp", "cp", "tp")
    axes = {name: Mock() for name in mesh.mesh_dim_names}
    for name, size in (("pp", pp_size), ("cp", cp_size), ("tp", 1)):
        axes[name].size.return_value = size
    mesh.__getitem__.side_effect = axes.__getitem__
    moe_mesh = MagicMock(spec=DeviceMesh)
    moe_mesh.mesh_dim_names = ("ep",)
    moe_mesh.__getitem__.return_value.size.return_value = ep_size
    return MeshContext(device_mesh=mesh, moe_mesh=moe_mesh, strategy_config=FSDP2Config())


@pytest.mark.parametrize("ep_size", [1, 2])
@pytest.mark.parametrize(
    "pp_size, supports_mtp_cp, trimmed_stage, error, message",
    [
        (2, True, False, NotImplementedError, "use PP size 1 or CP size 1"),
        (2, False, False, NotImplementedError, "use PP size 1 or CP size 1"),
        (1, True, True, NotImplementedError, "use PP size 1 or CP size 1"),
        (1, False, False, RuntimeError, "does not support MTP with context parallelism"),
    ],
)
def test_mtp_rejected_before_strategy_dispatch(
    monkeypatch, mtp_parallelizer, ep_size, pp_size, supports_mtp_cp, trimmed_stage, error, message
):
    """Both EP routes reject before any TP, CP, or FSDP surgery can begin."""

    class Model(nn.Module):
        parallelizer = mtp_parallelizer

    model = Model()
    model.supports = SimpleNamespace(mtp_enabled=True, supports_mtp_cp=supports_mtp_cp, supports_mtp_cp_pp=False)
    if trimmed_stage:
        model._is_pipeline_parallel_stage = lambda: True
    context = _mtp_context(pp_size=pp_size, ep_size=ep_size)
    fsdp = Mock(side_effect=AssertionError("FSDP2 surgery reached"))
    moe = Mock(side_effect=AssertionError("MoE surgery reached"))
    monkeypatch.setattr("nemo_automodel.components.distributed.model_parallelizer._parallelize_fsdp2", fsdp)
    monkeypatch.setattr("nemo_automodel.components.distributed.model_parallelizer._parallelize_moe", moe)

    with pytest.raises(error, match=message):
        parallelize_model(model, context)

    fsdp.assert_not_called()
    moe.assert_not_called()
    assert not hasattr(model, "cp_mesh")


@pytest.mark.parametrize("ep_size", [1, 2])
@pytest.mark.parametrize(
    "pp_size, cp_size, mtp_enabled, supports_mtp_cp, supports_mtp_cp_pp",
    [
        (1, 2, True, True, False),
        (2, 1, True, False, False),
        (2, 2, False, False, False),
        (2, 2, True, True, True),
    ],
)
def test_mtp_supported_configurations_reach_strategy_dispatch(
    monkeypatch, mtp_parallelizer, ep_size, pp_size, cp_size, mtp_enabled, supports_mtp_cp, supports_mtp_cp_pp
):
    class Model(nn.Module):
        parallelizer = mtp_parallelizer

    model = Model()
    model.supports = SimpleNamespace(
        mtp_enabled=mtp_enabled, supports_mtp_cp=supports_mtp_cp, supports_mtp_cp_pp=supports_mtp_cp_pp
    )
    context = _mtp_context(pp_size=pp_size, cp_size=cp_size, ep_size=ep_size)
    fsdp = Mock(return_value=model)
    moe = Mock(return_value=model)
    monkeypatch.setattr("nemo_automodel.components.distributed.model_parallelizer._parallelize_fsdp2", fsdp)
    monkeypatch.setattr("nemo_automodel.components.distributed.model_parallelizer._parallelize_moe", moe)

    assert parallelize_model(model, context) is model
    selected, unused = (moe, fsdp) if ep_size > 1 else (fsdp, moe)
    selected.assert_called_once_with(model, context, parallelizer=mtp_parallelizer)
    unused.assert_not_called()


def test_cp_dispatch_accepts_modules_without_transformers_capabilities(monkeypatch):
    """Diffusers components reach this public API without model.supports."""
    model = nn.Linear(2, 2)
    context = _mtp_context(pp_size=1)
    fsdp = Mock(return_value=model)
    monkeypatch.setattr("nemo_automodel.components.distributed.model_parallelizer._parallelize_fsdp2", fsdp)

    assert parallelize_model(model, context) is model
    fsdp.assert_called_once_with(model, context, parallelizer=get_model_parallelizer(model))
    assert not hasattr(model, "supports")
