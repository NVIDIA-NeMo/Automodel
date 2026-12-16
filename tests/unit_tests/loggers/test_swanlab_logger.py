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

"""Tests for mirroring the W&B logger to SwanLab (``wandb.swanlab:``)."""

import logging
import os
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest

from nemo_automodel.components.loggers import loggers
from nemo_automodel.components.loggers.loggers import SwanLabConfig, WandbConfig
from nemo_automodel.components.loggers.wandb_utils import init_wandb_run
from nemo_automodel.shared.import_utils import UnavailableError

_REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def fake_swanlab(monkeypatch):
    """Install a fake ``swanlab`` module and reset the once-per-process guard."""
    calls = []
    module = types.ModuleType("swanlab")
    module.has_run = lambda: False
    module.sync_wandb = lambda **kw: calls.append(kw)
    module.log = lambda data, step=None: calls.append(("log", data, step))
    module.Text = lambda value: ("text", value)
    monkeypatch.setitem(sys.modules, "swanlab", module)

    class Run:
        def log(self, data=None, step=None):
            calls.append(("wandb_log", data, step))

    wandb_run_module = types.ModuleType("wandb.sdk.wandb_run")
    wandb_run_module.Run = Run
    monkeypatch.setitem(sys.modules, "wandb.sdk.wandb_run", wandb_run_module)
    monkeypatch.setattr(loggers, "_SWANLAB_MIRROR_INSTALLED", None)
    return calls


@pytest.fixture
def fake_wandb(monkeypatch):
    captured = {}
    module = types.ModuleType("wandb")
    module.init = lambda **kw: captured.update(kw) or types.SimpleNamespace(url=None)
    module.Settings = lambda **kw: None
    monkeypatch.setitem(sys.modules, "wandb", module)
    return captured


def test_builtin_scalar_unwraps_zero_dim_values():
    import numpy as np
    import torch

    assert type(loggers._builtin_scalar(np.float32(1.5))) is float
    assert loggers._builtin_scalar(torch.tensor(2.0)) == 2.0
    vector = torch.ones(2)
    assert loggers._builtin_scalar(vector) is vector
    assert loggers._builtin_scalar("text") == "text"


@pytest.mark.parametrize(
    "cfg,expected",
    [
        (SwanLabConfig(), {"mode": "online", "wandb_run": True, "workspace": None, "log_dir": None}),
        (
            SwanLabConfig(mode="offline", workspace="team", log_dir="/tmp/swanlab", upload_to_wandb=False),
            {"mode": "offline", "wandb_run": False, "workspace": "team", "log_dir": "/tmp/swanlab"},
        ),
    ],
)
def test_mirror_wandb_forwards_options_and_patches_once(fake_swanlab, cfg, expected):
    cfg.mirror_wandb()
    cfg.mirror_wandb()
    assert fake_swanlab == [expected]


def test_mirror_wandb_raises_when_swanlab_absent(monkeypatch):
    monkeypatch.setitem(sys.modules, "swanlab", None)
    monkeypatch.setattr(loggers, "_SWANLAB_MIRROR_INSTALLED", None)
    with pytest.raises(UnavailableError, match="swanlab is not installed"):
        SwanLabConfig().mirror_wandb()


def test_wandb_config_parses_swanlab_sub_block():
    cfg = WandbConfig.from_kwargs(project="p", swanlab={"mode": "local"}, mode="offline")
    assert cfg.swanlab == SwanLabConfig(mode="local")
    assert cfg.extra == {"mode": "offline"}
    assert WandbConfig.from_kwargs(project="p").swanlab is None


def test_wandb_config_build_mirrors_before_init(fake_swanlab, fake_wandb):
    cfg = WandbConfig.from_kwargs(project="p", swanlab={"workspace": "team"})
    assert cfg.build(run_config={"lr": 0.1}, model_name="org/model") is not None
    assert fake_swanlab[0]["workspace"] == "team"
    # The sub-block configures the mirror; it is never forwarded to wandb.init.
    assert "swanlab" not in fake_wandb
    assert fake_wandb["project"] == "p"
    assert fake_wandb["config"] == {"lr": 0.1}


@pytest.mark.parametrize("existing_run", [False, True])
def test_failed_init_finishes_only_the_new_swanlab_run(fake_swanlab, fake_wandb, monkeypatch, existing_run):
    class CommError(Exception):
        pass

    swanlab = sys.modules["swanlab"]
    wandb = sys.modules["wandb"]
    SwanLabConfig().mirror_wandb()
    # The mirror remains installed when a later recipe omits its swanlab block.
    monkeypatch.setattr(swanlab, "has_run", Mock(side_effect=[existing_run, True]))
    swanlab.finish = Mock()
    wandb.errors = types.SimpleNamespace(CommError=CommError)
    wandb.init = Mock(side_effect=CommError("write denied"))

    assert WandbConfig().build({}) is None
    if existing_run:
        swanlab.finish.assert_not_called()
    else:
        swanlab.finish.assert_called_once_with(state="crashed", error="write denied")


def test_wandb_config_build_without_swanlab_does_not_mirror(fake_swanlab, fake_wandb):
    WandbConfig(project="p").build({})
    assert fake_swanlab == []


def test_init_wandb_run_mirrors_and_strips_swanlab(fake_swanlab, fake_wandb):
    assert init_wandb_run({"project": "p", "swanlab": {"mode": "local"}}, {"lr": 0.1}, default_name="d") is not None
    assert fake_swanlab[0]["mode"] == "local"
    assert "swanlab" not in fake_wandb
    assert fake_wandb["name"] == "d"


def test_mirror_logs_string_values_as_text(fake_swanlab):
    swanlab = sys.modules["swanlab"]
    SwanLabConfig().mirror_wandb()
    swanlab.log({"loss": 1.5, "timestamp": "2026-10-08T00:00:00Z"}, step=3)
    assert fake_swanlab[-1] == ("log", {"loss": 1.5, "timestamp": ("text", "2026-10-08T00:00:00Z")}, 3)


def test_mirror_converts_tensor_scalars_before_wandb_log(fake_swanlab):
    import numpy as np
    import torch

    run_cls = sys.modules["wandb.sdk.wandb_run"].Run
    SwanLabConfig().mirror_wandb()
    run_cls().log({"grad_norm": torch.tensor(3.0), "mfu": np.float32(0.5)}, step=7)
    run_cls().log(data={"loss": np.float64(1.0)}, step=8)
    assert fake_swanlab[-2] == ("wandb_log", {"grad_norm": 3.0, "mfu": 0.5}, 7)
    assert fake_swanlab[-1] == ("wandb_log", {"loss": 1.0}, 8)


def test_init_wandb_run_without_swanlab_does_not_mirror(fake_swanlab, fake_wandb):
    init_wandb_run({"project": "p"}, {}, default_name="d")
    assert fake_swanlab == []
    assert fake_wandb["project"] == "p"


def test_mirror_warns_when_reinstalled_with_different_settings(fake_swanlab, caplog):
    SwanLabConfig(mode="offline").mirror_wandb()
    with caplog.at_level(logging.WARNING):
        SwanLabConfig(mode="online").mirror_wandb()
    assert "ignoring the new settings" in caplog.text
    assert [c for c in fake_swanlab if isinstance(c, dict)] == [
        {"mode": "offline", "wandb_run": True, "workspace": None, "log_dir": None}
    ]


@pytest.mark.parametrize("value", [True, "online"])
def test_wandb_config_rejects_non_mapping_swanlab(value):
    with pytest.raises(TypeError, match="wandb.swanlab must be a mapping"):
        WandbConfig.from_kwargs(project="p", swanlab=value)


def test_wandb_config_accepts_swanlab_config_instance():
    cfg = SwanLabConfig(mode="local")
    assert WandbConfig.from_kwargs(swanlab=cfg).swanlab is cfg


_REAL_SDK_PROBE = """
import sys

import torch

from nemo_automodel.components.loggers.loggers import WandbConfig

out = sys.argv[1]
swanlab = {"mode": "offline", "upload_to_wandb": False, "log_dir": out}
run = WandbConfig.from_kwargs(project="probe", name="probe", dir=out, swanlab=swanlab).build(run_config={"lr": 0.1})
run.log({"loss": 1.5, "grad_norm": torch.tensor(2.0), "timestamp": "2026-10-11T00:00:00Z"}, step=1)
run.finish()
"""


def test_mirror_initializes_and_logs_with_real_sdks_offline(tmp_path):
    """Run the real swanlab and wandb SDKs offline; the mirror patches them process-wide, so use a subprocess."""
    pytest.importorskip("swanlab")
    pytest.importorskip("wandb")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [str(_REPO_ROOT), os.environ.get("PYTHONPATH")])),
        "WANDB_SILENT": "true",
        "WANDB_CONFIG_DIR": str(tmp_path / "wandb_config"),
        "WANDB_CACHE_DIR": str(tmp_path / "wandb_cache"),
        "WANDB_DATA_DIR": str(tmp_path / "wandb_data"),
    }
    env.pop("SWANLAB_API_KEY", None)
    probe = subprocess.run(
        [sys.executable, "-c", _REAL_SDK_PROBE, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert probe.returncode == 0, probe.stderr[-4000:]

    (record,) = tmp_path.glob("run-*/run-*.swanlab")
    content = record.read_bytes()
    for key in (b"loss", b"grad_norm", b"timestamp"):
        assert key in content
