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

"""Tests verifying that mlflow, wandb and trackio are optional extras.

Confirms:
1. WandbConfig / MLflowConfig can be *instantiated* without the extras installed.
2. WandbConfig.build() / MLflowConfig.build() raise when the extra is absent.
3. pyproject.toml declares [mlflow], [mlflow-full], [wandb], [tracking] extras
   and neither mlflow nor wandb appears in core dependencies.
4. Recipes import and can resolve an absent W&B run without tracking extras.
"""

import subprocess
import sys
import types
from pathlib import Path

import pytest

from nemo_automodel.components.loggers.loggers import MLflowConfig, TrackioConfig, WandbConfig
from nemo_automodel.shared.import_utils import UnavailableError

# ---------------------------------------------------------------------------
# WandbConfig
# ---------------------------------------------------------------------------


class TestWandbConfigOptional:
    @pytest.fixture(autouse=True)
    def _disable_wandb_telemetry(self, monkeypatch):
        monkeypatch.setenv("WANDB_MODE", "disabled")
        monkeypatch.setenv("WANDB_SILENT", "true")

    def test_instantiation_does_not_require_wandb(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "wandb", None)
        cfg = WandbConfig(project="test", entity="acme")
        assert cfg.project == "test"

    def test_build_raises_when_wandb_absent(self, monkeypatch):
        """build() propagates UnavailableError when wandb is not installed."""
        monkeypatch.setitem(sys.modules, "wandb", None)
        cfg = WandbConfig()
        with pytest.raises(UnavailableError, match="wandb is not installed"):
            cfg.build()

    def test_build_succeeds_with_mocked_wandb(self, monkeypatch):
        captured = {}
        fake_wandb = types.ModuleType("wandb")
        expected_run = types.SimpleNamespace(url=None)
        fake_wandb.init = lambda **kw: captured.update(kw) or expected_run
        fake_wandb.Settings = lambda **kw: None
        monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

        cfg = WandbConfig(project="p", entity="e")
        run = cfg.build(run_config={"lr": 0.001}, model_name="nvidia/llama-3")
        assert run is expected_run
        assert captured["project"] == "p"


# ---------------------------------------------------------------------------
# TrackioConfig
# ---------------------------------------------------------------------------


class TestTrackioConfigOptional:
    def test_instantiation_does_not_require_trackio(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "trackio", None)
        cfg = TrackioConfig(project="test")
        assert cfg.project == "test"

    def test_build_raises_when_trackio_absent(self, monkeypatch):
        """build() propagates UnavailableError when trackio is not installed."""
        monkeypatch.setitem(sys.modules, "trackio", None)
        with pytest.raises(UnavailableError, match="trackio is not installed"):
            TrackioConfig().build()


# ---------------------------------------------------------------------------
# MLflowConfig
# ---------------------------------------------------------------------------


class TestMLflowConfigOptional:
    def test_instantiation_does_not_require_mlflow(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "mlflow", None)
        cfg = MLflowConfig(experiment_name="my-exp")
        assert cfg.experiment_name == "my-exp"

    def test_build_raises_when_mlflow_absent_on_rank0(self, monkeypatch):
        import torch.distributed as dist

        monkeypatch.setitem(sys.modules, "mlflow", None)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_rank", lambda: 0)

        cfg = MLflowConfig()
        with pytest.raises(UnavailableError, match="mlflow is not installed"):
            cfg.build()


# ---------------------------------------------------------------------------
# pyproject.toml extras
# ---------------------------------------------------------------------------


class TestPyprojectExtras:
    def _load_optional_deps(self):
        import tomllib

        pyproject = Path(__file__).parents[3] / "pyproject.toml"
        with open(pyproject, "rb") as f:
            data = tomllib.load(f)
        return data["project"]

    def test_mlflow_extra_uses_skinny(self):
        proj = self._load_optional_deps()
        opt = proj["optional-dependencies"]
        assert "mlflow" in opt, "Missing [mlflow] extra"
        assert any("mlflow-skinny" in d for d in opt["mlflow"]), "[mlflow] must use mlflow-skinny"

    def test_mlflow_full_extra_uses_full_mlflow(self):
        proj = self._load_optional_deps()
        opt = proj["optional-dependencies"]
        assert "mlflow-full" in opt, "Missing [mlflow-full] extra"
        assert any("mlflow" in d and "skinny" not in d for d in opt["mlflow-full"])

    def test_wandb_extra_declared(self):
        proj = self._load_optional_deps()
        opt = proj["optional-dependencies"]
        assert "wandb" in opt, "Missing [wandb] extra"
        assert any("wandb" in d for d in opt["wandb"])

    def test_trackio_extra_declared(self):
        proj = self._load_optional_deps()
        opt = proj["optional-dependencies"]
        assert "trackio" in opt, "Missing [trackio] extra"
        assert any(d.startswith("trackio") for d in opt["trackio"])

    def test_tracking_meta_extra(self):
        proj = self._load_optional_deps()
        opt = proj["optional-dependencies"]
        assert "tracking" in opt, "Missing [tracking] meta-extra"
        assert any("mlflow" in d for d in opt["tracking"])
        assert any("wandb" in d for d in opt["tracking"])
        assert any("trackio" in d for d in opt["tracking"])

    def test_mlflow_and_wandb_absent_from_core_deps(self):
        proj = self._load_optional_deps()
        core = proj["dependencies"]
        assert not any(d.startswith("mlflow") for d in core), "mlflow must not be a core dep"
        assert not any(d.startswith("wandb") for d in core), "wandb must not be a core dep"
        assert not any(d.startswith("trackio") for d in core), "trackio must not be a core dep"


# ---------------------------------------------------------------------------
# Recipe module import smoke-test
# ---------------------------------------------------------------------------


# A fresh interpreter imports torch and the recipe modules with the extras absent.
@pytest.mark.cpu_only
@pytest.mark.timeout(90)
def test_recipes_import_without_tracking_extras():
    probe = """
import importlib
import sys

sys.modules.update(wandb=None, mlflow=None)
from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.recipes.llm.train_ft import TrainFinetuneRecipeForNextTokenPrediction

assert TrainFinetuneRecipeForNextTokenPrediction(ConfigNode({})).wandb_run is None
for name in (
    "llm.kd", "llm.train_seq_cls", "llm.benchmark", "dllm.train_ft", "diffusion.train",
    "vlm.finetune", "vlm.kd", "multimodal.finetune", "retrieval.train_bi_encoder",
):
    importlib.import_module(f"nemo_automodel.recipes.{name}")
"""
    result = subprocess.run(
        [sys.executable, "-c", probe], cwd=Path(__file__).parents[3], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
