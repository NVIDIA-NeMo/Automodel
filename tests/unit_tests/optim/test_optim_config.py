# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Tests for nemo_automodel.components.optim.optimizer — typed configs + builders."""

import copy
import dataclasses
import math
import sys
import types
from datetime import timedelta
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from nemo_automodel.components.optim.gradient_sketch import GradientSketchOptimizer
from nemo_automodel.components.optim.optimizer import (
    OPTIMIZER_CONFIG_REGISTRY,
    AdamConfig,
    AdamWConfig,
    FusedAdamConfig,
    GradientSketchConfig,
    LRSchedulerConfig,
    OptimizerConfig,
    OptimizerFromFactoryConfig,
    ParamGroupOverride,
    build_optimizer,
    build_optimizer_config,
)
from nemo_automodel.components.optim.scheduler import OptimizerParamScheduler
from nemo_automodel.shared.matrix_layout import TransposedMatrixModule


def _model():
    return nn.Linear(4, 4)


class _RouterModel(nn.Module):
    """Model whose parameter names include a distinguishable ``router`` subtree."""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Linear(4, 4)
        self.router = nn.Linear(4, 2)
        self.norm = nn.LayerNorm(4)


def _groups_by_role(optimizer):
    """Map a built optimizer's param groups to {"router"|"default": group}."""
    return {("router" if g.get("lr_mult", 1.0) != 1.0 else "default"): g for g in optimizer.param_groups}


def _params():
    return list(_model().parameters())


# ---------------------------------------------------------------------------
# Typed config fields + build()
# ---------------------------------------------------------------------------


class TestAdamConfig:
    def test_defaults(self):
        cfg = AdamConfig()
        assert cfg.lr == 1e-4
        assert cfg.betas == (0.9, 0.999)
        assert cfg.eps == 1e-8
        assert cfg.amsgrad is False

    def test_build_returns_adam_with_fields(self):
        cfg = AdamConfig(lr=2e-4, betas=(0.8, 0.99), amsgrad=True, weight_decay=0.05)
        opt = cfg._build_optimizer(_params())
        assert isinstance(opt, torch.optim.Adam)
        group = opt.param_groups[0]
        assert group["lr"] == 2e-4
        assert group["betas"] == (0.8, 0.99)
        assert group["amsgrad"] is True
        assert group["weight_decay"] == 0.05

    def test_build_forwards_foreach(self):
        opt = AdamConfig()._build_optimizer(_params(), foreach=False)
        assert opt.param_groups[0]["foreach"] is False


class TestAdamWConfig:
    def test_defaults(self):
        cfg = AdamWConfig()
        assert cfg.fused is False
        assert cfg.weight_decay == 0.01

    def test_build_returns_adamw(self):
        opt = AdamWConfig(lr=1e-3)._build_optimizer(_params(), foreach=False)
        assert isinstance(opt, torch.optim.AdamW)
        assert opt.param_groups[0]["lr"] == 1e-3
        assert opt.param_groups[0]["foreach"] is False

    def test_build_fused_skips_foreach(self):
        # fused and foreach are mutually exclusive; foreach is disabled when fused.
        opt = AdamWConfig(fused=True)._build_optimizer(_params(), foreach=False)
        assert opt.param_groups[0]["fused"] is True
        assert not opt.param_groups[0]["foreach"]


class TestOptimizerConfigBase:
    def test_base_build_not_implemented(self):
        with pytest.raises(NotImplementedError):
            OptimizerConfig()._build_optimizer(_params())

    def test_build_from_param_groups_preserves_group_options(self):
        model = _model()
        params = list(model.parameters())
        param_groups = [
            {"params": [params[0]], "weight_decay": 0.1},
            {"params": [params[1]], "weight_decay": 0.0},
        ]

        opt = AdamWConfig(lr=1e-3, weight_decay=0.1).build_from_param_groups(param_groups)

        assert isinstance(opt, torch.optim.AdamW)
        assert opt.param_groups[0]["weight_decay"] == 0.1
        assert opt.param_groups[1]["weight_decay"] == 0.0


# ---------------------------------------------------------------------------
# Every typed-config field reaches the optimizer it builds
# ---------------------------------------------------------------------------


class _FieldModel(nn.Module):
    """An embedding, a matrix with a bias, and an ``lm_head``, so each Dion grouping field shapes some group."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(8, 4)
        self.proj = nn.Linear(4, 4)
        self.lm_head = nn.Linear(4, 8, bias=False)


# A value for each non-bool field that differs from its default in every config declaring it; bools are negated.
_OTHER_VALUE = {
    "param_group_overrides": [ParamGroupOverride("proj", lr_mult=0.5)],
    "lr": 0.25,
    "weight_decay": 0.25,
    "betas": (0.5, 0.75),
    "eps": 1e-3,
    "master_weight_dtype": "torch.float16",
    "master_weight_bits": 32,
    "scalar_opt": "lion",
    "scalar_betas": (0.5, 0.75),
    "scalar_eps": 1e-3,
    "scalar_lr": 0.125,
    "embed_lr": 0.125,
    "lm_head_lr": 0.125,
    "adamw_param_patterns": ["proj"],
    "mu": 0.5,
    "epsilon": 1e-3,
    "adjust_lr": "rms_norm",
    "ns_steps": 3,
    "ns_epsilon": 1e-3,
    "muon_update_scale": 0.5,
    "muon_beta2": 0.5,
    "fraction": 0.5,
    "ef_decay": 0.5,
    "rank_fraction": 0.5,
    "rank_multiple_of": 2,
    "power_iters": 2,
    "qr_method": "qr",
}


@pytest.fixture
def recorded_optimizer_calls(monkeypatch):
    """Replace every optimizer constructor the typed configs call with a recorder of ``(params, kwargs)``."""
    from nemo_automodel.components.optim import dion as optim_dion
    from nemo_automodel.components.optim import muown
    from nemo_automodel.components.optim import optimizer as optimizer_module

    calls = []

    class Recorder:
        def __init__(self, params, **kwargs):
            calls.append((params, kwargs))
            self.param_groups = []
            self.register_load_state_dict_pre_hook = MagicMock()
            self.register_load_state_dict_post_hook = MagicMock()

    monkeypatch.setattr(torch.optim, "Adam", Recorder)
    monkeypatch.setattr(torch.optim, "AdamW", Recorder)
    monkeypatch.setattr(muown, "Muown", Recorder)
    for module_name, class_names in (
        ("transformer_engine.pytorch.optimizers", ("FusedAdam",)),
        ("flashoptim", ("FlashAdamW",)),
        ("dion", ("Muon", "NorMuon", "Dion2", "Dion")),
    ):
        module = types.ModuleType(module_name)
        for class_name in class_names:
            setattr(module, class_name, Recorder)
        monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setattr(optim_dion, "_import_error", None)
    monkeypatch.setattr(optimizer_module, "apply_fused_adam_empty_shard_patch", lambda: None)
    return calls


@pytest.mark.parametrize("registry_name", [name for name in OPTIMIZER_CONFIG_REGISTRY if name != "gradient_sketch"])
def test_every_config_field_reaches_the_optimizer(registry_name, recorded_optimizer_calls):
    # Each config names its constructor arguments, so a field it forgets to pass would be silently ignored:
    # changing any field must change the constructor arguments or the parameter groups. gradient_sketch is
    # skipped because it builds its native optimizer through one of the other configs.
    model = _FieldModel()
    param_names = {id(param): name for name, param in model.named_parameters()}

    def built_with(config):
        recorded_optimizer_calls.clear()
        config.build(model)
        ((params, kwargs),) = recorded_optimizer_calls
        groups = [
            {**group, "params": [param_names[id(p)] for p in group["params"]]}
            if isinstance(group, dict)
            else param_names[id(group)]
            for group in params
        ]
        return groups, kwargs

    default = OPTIMIZER_CONFIG_REGISTRY[registry_name]()
    baseline = built_with(default)
    for config_field in dataclasses.fields(default):
        current = getattr(default, config_field.name)
        if config_field.name in _OTHER_VALUE:
            value = _OTHER_VALUE[config_field.name]
        else:
            assert isinstance(current, bool), f"add a non-default value for {config_field.name!r} to _OTHER_VALUE"
            value = not current
        changed = dataclasses.replace(default, **{config_field.name: value})
        assert built_with(changed) != baseline, f"{config_field.name} does not reach the optimizer"


# ---------------------------------------------------------------------------
# build_optimizer (Automodel-native orchestration)
# ---------------------------------------------------------------------------


class TestBuildOptimizer:
    def test_single_model_returns_one_optimizer(self):
        model = _model()
        optimizers = build_optimizer(model, AdamWConfig(lr=1e-3))
        assert len(optimizers) == 1
        assert isinstance(optimizers[0], torch.optim.AdamW)
        assert optimizers[0].param_groups[0]["lr"] == 1e-3

    def test_parts_model_returns_optimizer_per_part(self):
        class PartsModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.part1 = nn.Linear(4, 4)
                self.part2 = nn.Linear(4, 4)
                self.parts = [self.part1, self.part2]

        optimizers = build_optimizer(PartsModel(), AdamConfig())
        assert len(optimizers) == 2
        assert all(isinstance(o, torch.optim.Adam) for o in optimizers)

    def test_tp_mesh_disables_foreach(self):
        class FakeMesh:
            mesh_dim_names = ("tp",)

            def __getitem__(self, key):
                m = type("M", (), {})()
                m.size = lambda self=m: 2
                return m

        optimizers = build_optimizer(_model(), AdamConfig(), device_mesh=FakeMesh())
        assert optimizers[0].param_groups[0]["foreach"] is False

    def test_config_class_instead_of_instance_raises(self):
        with pytest.raises(TypeError, match="OptimizerConfig instance or a"):
            build_optimizer(_model(), AdamWConfig)


# ---------------------------------------------------------------------------
# OptimizerFromFactoryConfig
# ---------------------------------------------------------------------------


class TestOptimizerFromFactoryConfig:
    def test_build_constructs_from_factory(self):
        cfg = OptimizerFromFactoryConfig(
            factory=torch.optim.SGD,
            kwargs={"lr": 0.01, "momentum": 0.9},
        )
        optimizers = cfg.build(_model())
        assert len(optimizers) == 1
        assert isinstance(optimizers[0], torch.optim.SGD)
        assert optimizers[0].param_groups[0]["momentum"] == 0.9

    def test_build_resolves_dtype_string_kwargs(self):
        captured = {}

        def fake_factory(params, **kwargs):
            captured.update(kwargs)
            return torch.optim.SGD(params, lr=kwargs.get("lr", 0.01))

        OptimizerFromFactoryConfig(
            factory=fake_factory,
            kwargs={"lr": 1e-3, "master_weight_dtype": "torch.bfloat16"},
        ).build(_model())
        assert captured["master_weight_dtype"] is torch.bfloat16

    def test_build_requires_callable_factory(self):
        with pytest.raises(AssertionError, match="must be a callable"):
            OptimizerFromFactoryConfig(factory=None).build(_model())

    def test_build_from_param_groups_uses_factory(self):
        cfg = OptimizerFromFactoryConfig(
            factory=torch.optim.SGD,
            kwargs={"lr": 0.01, "momentum": 0.9},
        )
        params = list(_model().parameters())
        opt = cfg.build_from_param_groups([{"params": [params[0]]}, {"params": [params[1]], "weight_decay": 0.0}])

        assert isinstance(opt, torch.optim.SGD)
        assert len(opt.param_groups) == 2
        assert opt.param_groups[0]["momentum"] == 0.9


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_default_fused_adam_config_steps_with_fp32_master_weights(monkeypatch):
    """A default ``FusedAdamConfig`` builds TE FusedAdam and steps BF16 parameters with FP32 master weights."""
    fused_adam = pytest.importorskip("transformer_engine.pytorch.optimizers.fused_adam")
    # Building the optimizer patches these two; restore them after the test.
    monkeypatch.setattr(fused_adam, "multi_tensor_applier", fused_adam.multi_tensor_applier)
    monkeypatch.setattr(fused_adam.FusedAdam, "_apply_scale", fused_adam.FusedAdam._apply_scale)
    model = nn.Linear(4, 3).to(device="cuda", dtype=torch.bfloat16)
    before = model.weight.detach().float().clone()

    (optimizer,) = FusedAdamConfig().build(model)
    model.weight.grad = torch.ones_like(model.weight)
    model.bias.grad = torch.ones_like(model.bias)
    optimizer.step()
    torch.cuda.synchronize()

    assert isinstance(optimizer, fused_adam.FusedAdam)
    master_weight = optimizer.state[model.weight]["master_param"]
    assert master_weight.dtype == torch.float32
    assert torch.isfinite(master_weight).all()
    assert (master_weight < before).all()


# ---------------------------------------------------------------------------
# build_optimizer — (name_or_path, kwargs) tuple form
# ---------------------------------------------------------------------------


class TestBuildOptimizerTuple:
    def test_registry_name_builds_typed_config(self):
        optimizers = build_optimizer(_model(), ("adamw", {"lr": 1e-3, "betas": (0.9, 0.95)}))
        assert isinstance(optimizers[0], torch.optim.AdamW)
        assert optimizers[0].param_groups[0]["lr"] == 1e-3
        assert optimizers[0].param_groups[0]["betas"] == (0.9, 0.95)

    def test_registry_name_is_case_insensitive(self):
        optimizers = build_optimizer(_model(), ("Adam", {"lr": 2e-4}))
        assert isinstance(optimizers[0], torch.optim.Adam)
        assert optimizers[0].param_groups[0]["lr"] == 2e-4

    def test_import_path_to_torch_optimizer(self):
        optimizers = build_optimizer(_model(), ("torch.optim.SGD", {"lr": 0.01, "momentum": 0.9}))
        assert isinstance(optimizers[0], torch.optim.SGD)
        assert optimizers[0].param_groups[0]["momentum"] == 0.9

    def test_import_path_to_torch_optimizer_no_kwargs(self):
        optimizers = build_optimizer(_model(), ("torch.optim.RMSprop", {}))
        assert isinstance(optimizers[0], torch.optim.RMSprop)

    def test_import_path_to_optimizer_config(self):
        path = "nemo_automodel.components.optim.optimizer.AdamConfig"
        optimizers = build_optimizer(_model(), (path, {"lr": 3e-4}))
        assert isinstance(optimizers[0], torch.optim.Adam)
        assert optimizers[0].param_groups[0]["lr"] == 3e-4

    def test_resolves_dtype_string_kwargs(self):
        # dtype strings (e.g. for TE FusedAdam) are resolved to torch.dtype objects.
        captured = {}

        def fake_factory(params, **kwargs):
            captured.update(kwargs)
            return torch.optim.SGD(params, lr=kwargs.get("lr", 0.01))

        build_optimizer(
            _model(),
            OptimizerFromFactoryConfig(
                factory=fake_factory,
                kwargs={"lr": 1e-3, "master_weight_dtype": "torch.bfloat16", "exp_avg_dtype": "float16"},
            ),
        )
        assert captured["master_weight_dtype"] is torch.bfloat16
        assert captured["exp_avg_dtype"] is torch.float16

    def test_unknown_import_path_raises(self):
        with pytest.raises(ImportError):
            build_optimizer(_model(), ("torch.optim.NotAnOptimizer", {"lr": 1e-3}))

    def test_bare_name_without_dot_raises(self):
        # Not in the registry and not a dotted path.
        with pytest.raises(ValueError, match="dotted import path"):
            build_optimizer(_model(), ("lamb", {"lr": 1e-3}))

    def test_non_tuple_non_config_raises(self):
        with pytest.raises(TypeError, match="OptimizerConfig instance or a"):
            build_optimizer(_model(), 123)

    def test_tuple_wrong_length_raises(self):
        with pytest.raises(TypeError, match="length 2"):
            build_optimizer(_model(), ("adamw",))

    def test_tuple_non_string_name_raises(self):
        with pytest.raises(TypeError, match="registry name or import-path string"):
            build_optimizer(_model(), (torch.optim.SGD, {"lr": 0.01}))

    def test_tuple_non_dict_kwargs_raises(self):
        with pytest.raises(TypeError, match="dict of kwargs"):
            build_optimizer(_model(), ("adamw", [("lr", 1e-3)]))


# ---------------------------------------------------------------------------
# Dion-family typed configs (Dion / Dion2 / Muon / NorMuon)
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_world():
    """Single-process fake 4-rank world for building DTensor meshes on CPU."""
    from torch.testing._internal.distributed.fake_pg import FakeStore

    dist.init_process_group(backend="fake", rank=0, world_size=4, store=FakeStore())
    yield
    dist.destroy_process_group()


def _dion_test_model():
    return nn.Sequential(nn.Embedding(8, 16), nn.Linear(16, 16, bias=False), nn.Linear(16, 8, bias=False))


def _muon_uneven_worker(rank: int, world_size: int, rendezvous: str) -> None:
    from nemo_automodel.components.optim.optimizer import MuonConfig

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=45)
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("dp_shard",))
        config = MuonConfig(lr=0.02, nesterov=True)
        torch.manual_seed(782)
        # Use real all-to-all communication without paying the cost of compiling CPU kernels on each rank.
        with torch.compiler.set_stance(force_backend="eager"):
            for sizes in ((2, 2, 1), (2, 2, 0)):
                reference = nn.Linear(8, sum(sizes), bias=False)
                initial = reference.weight.detach().clone()
                model = nn.Linear(8, sum(sizes), bias=False)
                model.weight = nn.Parameter(distribute_tensor(initial.clone(), mesh, [Shard(0)]))
                assert model.weight.to_local().size(0) == sizes[rank]
                optimizer = config.build(model, device_mesh=mesh)[0]
                expected = config.build(reference)[0]
                for _ in range(2):
                    grad = torch.randn_like(reference.weight)
                    model.weight.grad = distribute_tensor(grad.clone(), mesh, [Shard(0)])
                    reference.weight.grad = grad
                    optimizer.step()
                    expected.step()
                    torch.testing.assert_close(model.weight.full_tensor(), reference.weight)
                    torch.testing.assert_close(
                        optimizer.state[model.weight]["momentum"].full_tensor(),
                        expected.state[reference.weight]["momentum"],
                    )
                assert not torch.equal(reference.weight, initial)
    finally:
        dist.destroy_process_group()


class _TransposedExperts(TransposedMatrixModule, nn.Module):
    """Grouped experts with ``[expert, in, out]`` storage: one tall and one wide matrix shape."""

    def __init__(self):
        super().__init__()
        self.gate_and_up_projs = nn.Parameter(torch.randn(3, 8, 24))
        self.down_projs = nn.Parameter(torch.randn(3, 12, 8))


class _TransposedExpertsModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=False)
        self.experts = _TransposedExperts()


class TestDionFamilyConfigs:
    """The dion-family configs share a per-part Dion ``build`` (``_DionConfigBase``)
    that runs ``build_dion_optimizer`` grouping and passes only constructor fields to
    the dion constructor.  They resolve from the registry by name and from a resolved
    ``dion.*`` class via ``_target_``.  Construction tests ``importorskip`` ``dion``."""

    def test_registry_resolves_to_config_types(self):
        from nemo_automodel.components.optim.optimizer import (
            Dion2Config,
            DionConfig,
            MuonConfig,
            NorMuonConfig,
            build_optimizer_config,
        )

        cases = {
            "muon": MuonConfig,
            "normuon": NorMuonConfig,
            "dion": DionConfig,
            "dion2": Dion2Config,
        }
        for name, cls in cases.items():
            cfg = build_optimizer_config(name, {"lr": 1e-3})
            assert isinstance(cfg, cls)
            assert cfg.lr == pytest.approx(1e-3)

    def test_config_specific_fields(self):
        from nemo_automodel.components.optim.optimizer import Dion2Config, NorMuonConfig

        assert Dion2Config(fraction=0.5, ef_decay=0.9).fraction == pytest.approx(0.5)
        assert NorMuonConfig(muon_beta2=0.99).muon_beta2 == pytest.approx(0.99)

    def test_target_class_routes_to_typed_config(self):
        # YAML ``_target_: dion.Muon`` must resolve to the typed MuonConfig (with grouping),
        # NOT the flat-params OptimizerFromFactoryConfig escape hatch.
        dion = pytest.importorskip("dion")
        from nemo_automodel.components.optim.optimizer import (
            MuonConfig,
            OptimizerFromFactoryConfig,
            build_optimizer_config,
        )

        cfg = build_optimizer_config(dion.Muon, {"lr": 5e-4, "embed_lr": 1e-4, "lm_head_lr": 1e-4})
        assert isinstance(cfg, MuonConfig)
        assert not isinstance(cfg, OptimizerFromFactoryConfig)
        assert cfg.embed_lr == pytest.approx(1e-4)
        assert cfg.lm_head_lr == pytest.approx(1e-4)

    def test_dion_config_class_lookup(self):
        from nemo_automodel.components.optim.optimizer import MuonConfig, dion_config_class

        assert dion_config_class(torch.optim.AdamW) is None
        assert dion_config_class(type("Muon", (), {"__module__": "dion.muon"})) is MuonConfig
        with pytest.raises(TypeError, match="Unsupported dion optimizer"):
            dion_config_class(type("Mystery", (), {"__module__": "dion.mystery"}))

    @pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="torch.optim.Muon needs PyTorch 2.9+")
    def test_torch_muon_target_is_a_plain_factory_not_dion(self):
        # torch.optim.Muon shares its name with dion.Muon; it must keep its own identity.
        from nemo_automodel.components.optim.optimizer import OptimizerFromFactoryConfig, build_optimizer_config

        cfg = build_optimizer_config(torch.optim.Muon, {"lr": 1e-3, "momentum": 0.8})
        assert isinstance(cfg, OptimizerFromFactoryConfig)
        assert cfg.factory is torch.optim.Muon
        (opt,) = cfg.build(nn.Linear(4, 4, bias=False))
        assert type(opt) is torch.optim.Muon
        assert opt.param_groups[0]["momentum"] == 0.8

    def test_build_groups_params_and_strips_grouping_kwargs(self):
        # build() runs Dion grouping; scalar_*/*_lr shape the groups and never reach the dion ctor.
        pytest.importorskip("dion")
        from nemo_automodel.components.optim.optimizer import MuonConfig

        opt = MuonConfig(lr=5e-4, scalar_opt="adamw", embed_lr=1e-4).build(_dion_test_model())[0]
        assert type(opt).__name__ == "Muon"
        assert len(opt.param_groups) >= 2  # matrix group + scalar/embed group(s)

    @pytest.mark.parametrize("name", ["muon", "normuon", "dion2", "muown"])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_adamw_step_dev_resume(self, name: str, dtype: torch.dtype, eager_dion: None) -> None:
        pytest.importorskip("dion")
        from nemo_automodel.components.optim.muown import Muown

        def make_optimizer(model: nn.ParameterList) -> torch.optim.Optimizer:
            if name == "muown":
                # Muown delegates only cautious AdamW to Dion.
                return Muown(
                    [{"params": [model[0]]}, {"params": list(model)[1:], "algorithm": "adamw", "cautious_wd": True}],
                    weight_decay=0.1,
                )
            return build_optimizer_config(name, {}).build(model)[0]

        # Parameters can miss gradients, so their counts need not match the group step.
        counts = (257, 300, 1000, 100000, 100001)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = nn.ParameterList([torch.ones(4, 4)] + [torch.zeros(4) for _ in counts]).to(device=device, dtype=dtype)
        optimizer = make_optimizer(model)
        for group in optimizer.param_groups:
            group["step"] = counts[-1]
        for param, count in zip(model[1:], counts, strict=True):
            optimizer.state[param]["step_dev"].fill_(count)
        saved = copy.deepcopy(optimizer.state_dict())
        ids = next(group["params"] for group in saved["param_groups"] if group["algorithm"] == "adamw")
        for key in ids:
            saved["state"][key]["step_dev"] = saved["state"][key]["step_dev"].cpu()
        # Legacy checkpoints rely on Dion's group-step fallback.
        del saved["state"][ids[-1]]["step_dev"]

        restored = copy.deepcopy(model)
        resumed = make_optimizer(restored)
        resumed.load_state_dict(saved)
        assert "step_dev" not in resumed.state[restored[0]]
        assert "step_dev" not in saved["state"][ids[-1]]
        assert saved["state"][ids[0]]["step_dev"].item() == counts[0]
        for param, other, count in zip(model[1:], restored[1:], counts, strict=True):
            step = resumed.state[other]["step_dev"]
            assert step.shape == () and step.dtype == torch.float32 and step.device == other.device
            assert step.item() == count
            param.grad = torch.ones_like(param)
            other.grad = param.grad.clone()
        optimizer.step()
        resumed.step()
        for param, other, count in zip(model[1:], restored[1:], counts, strict=True):
            assert resumed.state[other]["step_dev"].item() == count + 1
            torch.testing.assert_close(other, param, rtol=0, atol=0)

    @pytest.mark.cpu_only
    def test_muon_uneven_and_empty_shards_match_unsharded(self, tmp_path):
        pytest.importorskip("dion")
        # Other tests disable Dynamo at collection. Dion's fullgraph kernels need it even with the eager backend.
        with pytest.MonkeyPatch.context() as worker_env:
            worker_env.delenv("TORCH_COMPILE_DISABLE", raising=False)
            torch.multiprocessing.spawn(_muon_uneven_worker, args=(3, (tmp_path / "rendezvous").as_uri()), nprocs=3)

    @pytest.mark.parametrize("adjust_lr", ["spectral_norm", "rms_norm"])
    def test_muon_transposed_experts_match_independent_matrices(self, adjust_lr, eager_dion):
        # Grouped experts store [expert, in, out]; Muon must update each expert like plain dion.Muon on its
        # [out, in] transpose, including the shape-dependent LR scale and decoupled weight decay.
        dion = pytest.importorskip("dion")
        from nemo_automodel.components.optim.optimizer import MuonConfig

        torch.manual_seed(3)
        model = _TransposedExpertsModel()
        lr, weight_decay = 0.02, 0.1
        opt = MuonConfig(lr=lr, weight_decay=weight_decay, adjust_lr=adjust_lr).build(model)[0]
        experts = (model.experts.gate_and_up_projs, model.experts.down_projs)
        for param in experts:
            (group,) = [g for g in opt.param_groups if any(p is param for p in g["params"])]
            assert group["algorithm"] == "muon"
            if adjust_lr == "spectral_norm":
                fan_in, fan_out = param.shape[-2:]
                assert len(group["params"]) == 1
                assert group["adjust_lr"] is None
                assert group["lr"] == pytest.approx(lr * math.sqrt(fan_out / fan_in))
                assert group["lr"] * group["weight_decay"] == pytest.approx(lr * weight_decay)
            else:
                assert group["adjust_lr"] == adjust_lr

        initial = [param.detach().clone() for param in experts]
        references = [[nn.Parameter(matrix.detach().mT.clone()) for matrix in param] for param in experts]
        reference_opt = dion.Muon(
            [matrix for matrices in references for matrix in matrices],
            lr=lr,
            weight_decay=weight_decay,
            adjust_lr=adjust_lr,
            mu=0.95,
            nesterov=False,
            epsilon=1e-8,
            use_polar_express=False,
        )
        for _ in range(3):
            for param, matrices in zip(experts, references):
                param.grad = torch.randn_like(param)
                for matrix, grad in zip(matrices, param.grad):
                    matrix.grad = grad.mT.clone()
            opt.step()
            reference_opt.step()
        for param, before, matrices in zip(experts, initial, references):
            assert not torch.allclose(param.detach(), before)
            torch.testing.assert_close(param.detach(), torch.stack([m.detach().mT for m in matrices]))

    def test_muon_expert_lr_scale_survives_scheduler(self):
        pytest.importorskip("dion")
        from types import SimpleNamespace

        from nemo_automodel.components.optim.optimizer import MuonConfig

        model = _TransposedExpertsModel()
        opt = MuonConfig(lr=1e-3, weight_decay=0.1).build(model)[0]
        schedule = LRSchedulerConfig(lr_warmup_steps=2, init_lr=0.0, min_lr=1e-4).build(
            opt, SimpleNamespace(epoch_len=10, num_epochs=1, max_steps=10)
        )[0]
        for step in range(5):
            if step:
                schedule.step(1)
            base_lr, base_wd = opt.param_groups[0]["lr"], opt.param_groups[0]["weight_decay"]
            assert base_wd == pytest.approx(0.1)
            for param in (model.experts.gate_and_up_projs, model.experts.down_projs):
                (group,) = [g for g in opt.param_groups if any(p is param for p in g["params"])]
                scale = math.sqrt(param.shape[-1] / param.shape[-2])
                assert group["lr"] == pytest.approx(base_lr * scale)
                assert group["weight_decay"] == pytest.approx(base_wd / scale)

    @pytest.mark.parametrize(
        ("placements", "raises"),
        [((Replicate(), Shard(0)), False), ((Shard(1), Shard(0)), True)],
        ids=["ep_equals_dp", "ep_below_dp"],
    )
    def test_muon_rejects_experts_sharded_off_its_mesh(self, fake_world, placements, raises):
        # dion.Muon only gathers matrix shards over its DP mesh. Experts sharded only along the expert axis are
        # updated locally; experts whose matrix axis is FSDP-sharded on ep_shard (1 < EP < DP) must fail at build.
        pytest.importorskip("dion")
        from nemo_automodel.components.optim.optimizer import MuonConfig

        dp_mesh = init_device_mesh("cpu", (4,), mesh_dim_names=("dp_shard",))
        moe_mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("ep_shard", "ep"))
        model = _TransposedExpertsModel()
        for name in ("gate_and_up_projs", "down_projs"):
            full = getattr(model.experts, name).detach()
            local = full.tensor_split(2, 0)[0]
            if placements[0].is_shard():
                local = local.tensor_split(2, 1)[0]
            dtensor = DTensor.from_local(
                local, moe_mesh, placements, run_check=False, shape=full.shape, stride=full.stride()
            )
            setattr(model.experts, name, nn.Parameter(dtensor))
        config = MuonConfig(lr=1e-3)
        if raises:
            with pytest.raises(ValueError, match=r"experts\.gate_and_up_projs.*ep_size equal to the data-parallel"):
                config.build(model, device_mesh=dp_mesh)
        else:
            (opt,) = config.build(model, device_mesh=dp_mesh)
            assert {g["algorithm"] for g in opt.param_groups if g.get("matrix_transposed")} == {"muon"}

    def test_muon_flatten_keeps_grouped_experts_on_the_scalar_optimizer(self):
        # flatten=True would merge the expert axis into one matrix, so 3D experts stay on the scalar optimizer.
        pytest.importorskip("dion")
        from nemo_automodel.components.optim.optimizer import MuonConfig

        model = _TransposedExpertsModel()
        opt = MuonConfig(lr=1e-3, flatten=True).build(model)[0]
        (group,) = [g for g in opt.param_groups if any(p is model.experts.down_projs for p in g["params"])]
        assert group["algorithm"] == "adamw"

    @pytest.mark.parametrize("cls_name", ["Muon", "NorMuon", "Dion2", "Dion"])
    def test_all_dion_configs_build(self, cls_name):
        pytest.importorskip("dion")
        from nemo_automodel.components.optim import optimizer as opt_mod

        cfg_cls = {
            "Muon": opt_mod.MuonConfig,
            "NorMuon": opt_mod.NorMuonConfig,
            "Dion2": opt_mod.Dion2Config,
            "Dion": opt_mod.DionConfig,
        }[cls_name]
        model = _dion_test_model()
        opt = cfg_cls(lr=5e-4, scalar_lr=1e-4, adamw_param_patterns=[r"^1\.weight$"]).build(model)[0]
        assert type(opt).__name__ == cls_name
        (group,) = [g for g in opt.param_groups if any(p is model[1].weight for p in g["params"])]
        assert group["algorithm"] == "adamw"
        assert group["lr"] == pytest.approx(1e-4)


# ---------------------------------------------------------------------------
# LRSchedulerConfig
# ---------------------------------------------------------------------------


class TestLRSchedulerConfig:
    def test_defaults(self):
        cfg = LRSchedulerConfig()
        assert cfg.lr_decay_style == "cosine"
        assert cfg.lr_warmup_steps is None
        assert cfg.use_checkpoint_opt_param_scheduler is True
        assert cfg.override_opt_param_scheduler is False

    def test_all_fields_settable(self):
        cfg = LRSchedulerConfig(
            lr_warmup_steps=500,
            lr_decay_steps=10000,
            lr_decay_style="WSD",
            init_lr=1e-5,
            max_lr=1e-3,
            min_lr=1e-6,
            wsd_decay_steps=2000,
            lr_wsd_decay_style="cosine",
        )
        assert cfg.lr_warmup_steps == 500
        assert cfg.wsd_decay_steps == 2000
        assert cfg.lr_wsd_decay_style == "cosine"

    @staticmethod
    def _step_scheduler(*, epoch_len, num_epochs, max_steps):
        """A StepScheduler stand-in whose dataloader has no usable ``len()``.

        ``len(dataloader)`` raising mirrors an IterableDataset / streaming
        dataloader and proves ``build`` derives ``total_steps`` from
        ``epoch_len``/``max_steps`` and never calls ``len()``.
        """
        ss = MagicMock()
        ss.epoch_len = epoch_len
        ss.num_epochs = num_epochs
        ss.max_steps = max_steps
        ss.grad_acc_steps = 1
        dl = MagicMock()
        dl.__len__ = MagicMock(side_effect=TypeError("object of type 'IterableDataset' has no len()"))
        ss.dataloader = dl
        return ss

    def test_build_uses_epoch_len_not_dataloader_len(self):
        # epoch_len is already in optimizer-step units -> total_steps = num_epochs * epoch_len.
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.01)
        ss = self._step_scheduler(epoch_len=10, num_epochs=4, max_steps=None)
        scheds = LRSchedulerConfig(lr_warmup_steps=1).build(opt, ss)
        assert scheds[0].lr_decay_steps == 40  # defaults to total_steps

    def test_build_iterable_falls_back_to_max_steps(self):
        # epoch_len is None for iterable datasets -> total_steps comes from max_steps, no len().
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.01)
        ss = self._step_scheduler(epoch_len=None, num_epochs=10, max_steps=50)
        scheds = LRSchedulerConfig(lr_warmup_steps=1).build(opt, ss)
        assert scheds[0].lr_decay_steps == 50

    def test_build_iterable_without_max_steps_raises(self):
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.01)
        ss = self._step_scheduler(epoch_len=None, num_epochs=10, max_steps=None)
        with pytest.raises(ValueError, match="iterable/streaming"):
            LRSchedulerConfig(lr_warmup_steps=1).build(opt, ss)

    def test_build_caps_total_steps_at_max_steps(self):
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.01)
        ss = self._step_scheduler(epoch_len=100, num_epochs=10, max_steps=20)
        scheds = LRSchedulerConfig(lr_warmup_steps=1).build(opt, ss)
        assert scheds[0].lr_decay_steps == 20  # min(num_epochs*epoch_len=1000, max_steps=20)

    def test_build_keeps_caller_param_group_lr_and_weight_decay(self):
        # The retrieval recipes build a no-decay group and a projection group with its own lr this way.
        decay, no_decay, projection = (torch.nn.Parameter(torch.zeros(2)) for _ in range(3))
        opt = AdamWConfig(lr=1e-5, weight_decay=0.01).build_from_param_groups(
            [
                {"params": [decay]},
                {"params": [no_decay], "weight_decay": 0.0},
                {"params": [projection], "weight_decay": 0.0, "lr": 1e-3},
            ]
        )
        ss = self._step_scheduler(epoch_len=100, num_epochs=1, max_steps=None)
        scheduler = LRSchedulerConfig(lr_warmup_steps=10).build(opt, ss)[0]
        scheduler.step(10)  # end of warmup: group 0 is at the optimizer's lr
        decay_group, no_decay_group, projection_group = opt.param_groups

        assert decay_group["lr"] == pytest.approx(1e-5)
        assert decay_group["weight_decay"] == pytest.approx(0.01)
        assert no_decay_group["weight_decay"] == 0.0
        assert projection_group["weight_decay"] == 0.0
        assert projection_group["lr"] == pytest.approx(1e-3)


# ---------------------------------------------------------------------------
# Per-parameter-group LR overrides (issue #2961)
# ---------------------------------------------------------------------------


class TestParamGroupOverrides:
    def test_dict_overrides_are_coerced(self):
        cfg = AdamWConfig(param_group_overrides=[{"pattern": "router", "lr_mult": 0.1}])
        assert cfg.param_group_overrides == [ParamGroupOverride(pattern="router", lr_mult=0.1, wd_mult=1.0)]

    def test_invalid_override_type_raises(self):
        with pytest.raises(TypeError, match="param_group_overrides"):
            AdamWConfig(param_group_overrides=["router"])

    def test_no_overrides_single_group(self):
        opt = AdamWConfig(lr=1e-3).build(_RouterModel())[0]
        assert len(opt.param_groups) == 1

    @pytest.mark.parametrize("target", ["adamw", "torch.optim.AdamW", "torch.optim.Adam"])
    def test_groups_by_pattern_typed_and_factory(self, target):
        # Same behavior whether the config is the typed AdamWConfig ("adamw") or the
        # factory path (dotted torch import) that carries overrides inside kwargs.
        cfg = build_optimizer_config(
            target,
            {
                "lr": 1e-3,
                "weight_decay": 0.1,
                "param_group_overrides": [{"pattern": "router", "lr_mult": 0.1, "wd_mult": 0.0}],
            },
        )
        opt = cfg.build(_RouterModel())[0]

        assert len(opt.param_groups) == 2
        groups = _groups_by_role(opt)
        # router params (2: weight + bias) grouped separately, carrying the multipliers.
        assert len(groups["router"]["params"]) == 2
        assert groups["router"]["lr_mult"] == 0.1
        assert groups["router"]["wd_mult"] == 0.0
        # Stored lr is the unscaled base for every group; the scheduler applies lr_mult.
        assert groups["router"]["lr"] == pytest.approx(1e-3)
        assert groups["default"]["lr"] == pytest.approx(1e-3)
        # default group is placed first so base-LR detection reads the unscaled lr.
        assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)

    def test_group_pattern_matches_canonical_name_through_checkpoint_wrapper(self):
        model = _RouterModel()
        router_weight = model.router.weight
        model.router = checkpoint_wrapper(model.router)

        opt = AdamWConfig(
            lr=1e-3,
            param_group_overrides=[ParamGroupOverride(r"^router\.weight$", lr_mult=0.1)],
        ).build(model)[0]

        override_group = next(group for group in opt.param_groups if group.get("lr_mult") == 0.1)
        assert override_group["params"] == [router_weight]

    def test_non_matching_pattern_dropped(self, caplog):
        with caplog.at_level("WARNING"):
            opt = AdamWConfig(lr=1e-3, param_group_overrides=[ParamGroupOverride("does-not-exist", 0.5)]).build(
                _RouterModel()
            )[0]
        assert len(opt.param_groups) == 1  # empty override group dropped
        assert "matched no parameters" in caplog.text

    def test_first_matching_override_wins(self):
        # "router" and a broader ".*" both match router params; first override wins.
        cfg = AdamWConfig(
            lr=1e-3,
            param_group_overrides=[
                ParamGroupOverride("router", lr_mult=0.1),
                ParamGroupOverride(".*", lr_mult=0.5),
            ],
        )
        opt = cfg.build(_RouterModel())[0]
        by_mult = {g.get("lr_mult", 1.0): g for g in opt.param_groups}
        assert set(by_mult) == {0.1, 0.5}
        assert len(by_mult[0.1]["params"]) == 2  # router weight + bias only

    def test_scheduler_applies_lr_mult_and_wd_mult(self):
        cfg = AdamWConfig(lr=1e-3, weight_decay=0.1, param_group_overrides=[ParamGroupOverride("router", 0.1, 0.0)])
        opt = cfg.build(_RouterModel())[0]
        scheduler = OptimizerParamScheduler(
            opt,
            init_lr=1e-3,
            max_lr=1e-3,
            min_lr=1e-3,
            lr_warmup_steps=0,
            lr_decay_steps=100,
            lr_decay_style="constant",
            start_wd=0.1,
            end_wd=0.1,
            wd_incr_steps=100,
            wd_incr_style="constant",
        )
        scheduler.step(1)
        groups = _groups_by_role(opt)
        assert groups["router"]["lr"] == pytest.approx(1e-4)  # 1e-3 * 0.1
        assert groups["default"]["lr"] == pytest.approx(1e-3)
        assert groups["router"]["weight_decay"] == pytest.approx(0.0)  # 0.1 * 0.0
        assert groups["default"]["weight_decay"] == pytest.approx(0.1)

    def test_all_params_matched_no_double_scaling(self):
        # When every param matches an override there is no unscaled default group.
        # The stored lr must stay unscaled so LRSchedulerConfig's base_lr detection
        # (param_groups[0]["lr"]) is correct and the scheduler scales exactly once.
        cfg = AdamWConfig(lr=1e-3, param_group_overrides=[ParamGroupOverride(".*", lr_mult=0.1)])
        opt = cfg.build(_RouterModel())[0]
        assert len(opt.param_groups) == 1  # only the override group, no default
        assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)  # unscaled at construction

        step_scheduler = MagicMock()
        step_scheduler.epoch_len = 100
        step_scheduler.num_epochs = 1
        step_scheduler.max_steps = 100
        step_scheduler.grad_acc_steps = 1
        scheduler = LRSchedulerConfig(lr_warmup_steps=0, lr_decay_style="constant").build(opt, step_scheduler)[0]
        scheduler.step(1)
        # exactly one 0.1 factor applied (1e-4), not 1e-5 (double-scaled).
        assert opt.param_groups[0]["lr"] == pytest.approx(1e-4)

    def test_factory_reads_overrides_from_inherited_field(self):
        # Overrides set on the factory config's own field (not nested in kwargs) are honored.
        cfg = OptimizerFromFactoryConfig(
            factory=torch.optim.AdamW,
            kwargs={"lr": 1e-3},
            param_group_overrides=[ParamGroupOverride("router", lr_mult=0.1)],
        )
        opt = cfg.build(_RouterModel())[0]
        assert len(opt.param_groups) == 2
        assert _groups_by_role(opt)["router"]["lr_mult"] == 0.1


class TestGradientSketchConfig:
    def _model(self):
        return nn.Sequential(nn.Linear(7, 5), nn.Tanh(), nn.Linear(5, 3))

    def test_registered(self):
        assert OPTIMIZER_CONFIG_REGISTRY["gradient_sketch"] is GradientSketchConfig
        assert GradientSketchConfig.supports_megatron_fsdp_sharding is False

    def test_build_wraps_native_adamw(self):
        cfg = GradientSketchConfig(native=AdamWConfig(lr=5e-6, weight_decay=0.01), rank=3, target_modules=["0", "2"])
        (opt,) = cfg.build(self._model())
        assert isinstance(opt, GradientSketchOptimizer)
        assert isinstance(opt.native, torch.optim.AdamW)
        assert opt.param_groups[0]["lr"] == 5e-6 and opt.settings.rank == 3

    def test_native_accepts_yaml_dict(self):
        cfg = build_optimizer_config(
            "gradient_sketch", {"native": {"_target_": "adamw", "lr": 1e-5}, "rank": 2, "target_modules": ["0"]}
        )
        (opt,) = cfg.build(self._model())
        assert opt.param_groups[0]["lr"] == 1e-5

    def test_rejects_pipeline_parts(self):
        class Parts(nn.Module):
            def __init__(self):
                super().__init__()
                self.parts = [nn.Linear(2, 2), nn.Linear(2, 2)]

        with pytest.raises(NotImplementedError, match="pipeline"):
            GradientSketchConfig(native=AdamWConfig(), target_modules=["0"]).build(Parts())

    def test_invalid_settings_raise_at_construction(self):
        with pytest.raises(ValueError, match="rank"):
            GradientSketchConfig(native=AdamWConfig(), rank=0)

    def test_rejects_param_group_overrides(self):
        with pytest.raises(ValueError, match="param_group_overrides"):
            GradientSketchConfig(native=AdamWConfig(), param_group_overrides=[{"pattern": "bias", "lr_mult": 0.5}])

    class _FakeMesh:
        def __init__(self, sizes):
            self.sizes = sizes
            self.mesh_dim_names = tuple(sizes)

        def __getitem__(self, name):
            size = self.sizes[name]
            return type("_Dim", (), {"size": lambda self: size})()

    @pytest.mark.parametrize(
        "sizes, message",
        [
            ({"dp_replicate": 2, "dp_shard": 2, "cp": 1, "tp": 1}, "HSDP"),
            ({"dp_replicate": 1, "dp_shard": 2, "cp": 1, "tp": 2}, "tensor parallelism"),
        ],
    )
    def test_build_rejects_unsupported_mesh(self, sizes, message):
        cfg = GradientSketchConfig(native=AdamWConfig(), rank=2, target_modules=["0"])
        with pytest.raises(ValueError, match=f"gradient sketch does not support {message}"):
            cfg.build(self._model(), device_mesh=self._FakeMesh(sizes))

    def test_build_accepts_fsdp_with_context_parallelism(self):
        cfg = GradientSketchConfig(native=AdamWConfig(), rank=2, target_modules=["0"])
        mesh = self._FakeMesh({"pp": 1, "dp_replicate": 1, "dp_shard": 2, "cp": 2, "tp": 1})
        (opt,) = cfg.build(self._model(), device_mesh=mesh)
        assert isinstance(opt, GradientSketchOptimizer)
