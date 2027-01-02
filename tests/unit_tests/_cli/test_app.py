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

import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest
import yaml

sys.modules["nemo_run"] = mock.MagicMock()
sys.modules["torch.distributed.run"] = mock.MagicMock()

import nemo_automodel.cli.app as module
import nemo_automodel.cli.utils as utils

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_yaml_file():
    config_data = {"dummy_key": "dummy_value"}
    tmp_dir = tempfile.mkdtemp()
    tmp_file = Path(tmp_dir) / "config.yaml"
    with open(tmp_file, "w") as f:
        yaml.dump(config_data, f)
    yield tmp_file
    shutil.rmtree(tmp_dir)


@pytest.fixture
def recipe_yaml(tmp_path):
    """YAML with a recipe._target_ (no launcher section)."""
    cfg = tmp_path / "recipe.yaml"
    cfg.write_text(
        yaml.dump(
            {
                "recipe": {
                    "_target_": "nemo_automodel.recipes.llm.train_ft.TrainFinetuneRecipeForNextTokenPrediction",
                },
                "step_scheduler": {"num_epochs": 1},
            }
        )
    )
    return cfg


@pytest.fixture
def nemo_run_yaml(tmp_path):
    """YAML with recipe + nemo_run section."""
    cfg = tmp_path / "nemo_run.yaml"
    cfg.write_text(
        yaml.dump(
            {
                "recipe": {
                    "_target_": "nemo_automodel.recipes.llm.train_ft.TrainFinetuneRecipeForNextTokenPrediction",
                },
                "step_scheduler": {"num_epochs": 1},
                "nemo_run": {
                    "executor": "local",
                    "num_gpus_per_node": 1,
                },
            }
        )
    )
    return cfg


@pytest.fixture
def clear_recipe_discovery_cache():
    utils._discover_recipe_classes.cache_clear()
    yield
    utils._discover_recipe_classes.cache_clear()


# ---------------------------------------------------------------------------
# load_yaml tests
# ---------------------------------------------------------------------------


def test_load_yaml_valid(tmp_yaml_file):
    data = module.load_yaml(tmp_yaml_file)
    assert isinstance(data, dict)
    assert "dummy_key" in data


def test_load_yaml_missing():
    with pytest.raises(FileNotFoundError):
        module.load_yaml("non_existent.yaml")


def test_load_yaml_bad_format(tmp_path):
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(":\n  -")
    with pytest.raises(Exception):
        module.load_yaml(bad_yaml)


# ---------------------------------------------------------------------------
# recipe resolution tests
# ---------------------------------------------------------------------------


def test_discover_recipe_classes_scans_recipe_modules(monkeypatch, tmp_path, clear_recipe_discovery_cache):
    recipes_dir = tmp_path / "nemo_automodel" / "recipes"
    recipe_file = recipes_dir / "llm" / "train_ft.py"
    recipe_file.parent.mkdir(parents=True)
    recipe_file.write_text(
        "class BaseRecipe:\n"
        "    pass\n\n"
        "class HelperClass:\n"
        "    pass\n\n"
        "class TrainFinetuneRecipeForNextTokenPrediction(BaseRecipe):\n"
        "    pass\n\n"
        "class EvalRecipe:\n"
        "    pass\n"
    )
    private_file = recipes_dir / "_private.py"
    private_file.write_text("class HiddenRecipe:\n    pass\n")

    monkeypatch.setattr(utils, "_RECIPES_DIR", recipes_dir)

    assert utils._discover_recipe_classes() == {
        "EvalRecipe": "nemo_automodel.recipes.llm.train_ft.EvalRecipe",
        "TrainFinetuneRecipeForNextTokenPrediction": (
            "nemo_automodel.recipes.llm.train_ft.TrainFinetuneRecipeForNextTokenPrediction"
        ),
    }


def test_resolve_recipe_name_resolves_bare_class_name(monkeypatch):
    expected = "nemo_automodel.recipes.llm.train_ft.TrainFinetuneRecipeForNextTokenPrediction"
    monkeypatch.setattr(
        utils,
        "_discover_recipe_classes",
        lambda: {"TrainFinetuneRecipeForNextTokenPrediction": expected},
    )

    assert module.resolve_recipe_name("TrainFinetuneRecipeForNextTokenPrediction") == expected


def test_resolve_recipe_name_returns_fqn_unchanged(monkeypatch):
    raw = "nemo_automodel.recipes.llm.train_ft.Foo"
    discover = mock.MagicMock()
    monkeypatch.setattr(utils, "_discover_recipe_classes", discover)

    assert utils.resolve_recipe_name(raw) == raw
    discover.assert_not_called()


def test_resolve_recipe_name_raises_for_unknown_bare_name(monkeypatch):
    monkeypatch.setattr(
        utils,
        "_discover_recipe_classes",
        lambda: {"KnownRecipe": "nemo_automodel.recipes.llm.train_ft.KnownRecipe"},
    )

    with pytest.raises(ValueError, match="Unknown recipe class 'MissingRecipe'") as exc_info:
        utils.resolve_recipe_name("MissingRecipe")

    assert "  - KnownRecipe" in str(exc_info.value)


# ---------------------------------------------------------------------------
# build_parser tests
# ---------------------------------------------------------------------------


def test_build_parser_requires_config():
    parser = module.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_build_parser_accepts_config(tmp_path):
    cfg = tmp_path / "test.yaml"
    cfg.write_text("foo: bar")
    parser = module.build_parser()
    args, _ = parser.parse_known_args([str(cfg)])
    assert args.config == cfg
    assert args.nproc_per_node is None


def test_build_parser_nproc_per_node(tmp_path):
    cfg = tmp_path / "test.yaml"
    cfg.write_text("foo: bar")
    parser = module.build_parser()
    args, _ = parser.parse_known_args([str(cfg), "--nproc-per-node=4"])
    assert args.nproc_per_node == 4


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "section, launcher",
    [
        (None, "nemo_automodel.components.launcher.interactive.InteractiveLauncher"),
        ("nemo_run", "nemo_automodel.components.launcher.nemo_run.launcher.NemoRunLauncher"),
        ("skypilot", "nemo_automodel.components.launcher.skypilot.launcher.SkyPilotLauncher"),
    ],
)
def test_main_forwards_benchmark_to_workers(
    monkeypatch: pytest.MonkeyPatch, recipe_yaml: Path, section: str | None, launcher: str
) -> None:
    """Every launcher carries the benchmark flag and explicit overrides to the workers."""
    data = yaml.safe_load(recipe_yaml.read_text())
    data["ci"] = {"perf_testing": {"schedule": "nightly", "fake_balanced_gate": True}}
    # Launchers are selected by a nonempty section.
    if section:
        data[section] = {"job_name": "benchmark"}
    recipe_yaml.write_text(yaml.safe_dump(data))
    monkeypatch.setattr(sys, "argv", ["automodel", str(recipe_yaml), "--benchmark", "--step_scheduler.max_steps", "7"])
    with mock.patch(f"{launcher}.launch", return_value=0) as launch:
        assert module.main() == 0
    config, _, _, _, extra = launch.call_args.args
    assert extra == ["--benchmark", "--step_scheduler.max_steps", "7"]
    if section is None:
        assert config.step_scheduler.max_steps == 7
        assert config.model.backend.fake_balanced_gate is True
        assert config.checkpoint.enabled is False


@pytest.mark.cpu_only
@pytest.mark.parametrize("flag, benchmark", [(["--benchmark", "false"], False), (["--benchmark=true"], True)])
def test_main_passes_benchmark_values_to_workers(
    monkeypatch: pytest.MonkeyPatch, recipe_yaml: Path, flag: list[str], benchmark: bool
) -> None:
    """--benchmark is an ordinary override of the YAML switch, so its value spellings reach the workers."""
    data = yaml.safe_load(recipe_yaml.read_text())
    data["ci"] = {"perf_testing": {"schedule": "nightly"}}
    recipe_yaml.write_text(yaml.safe_dump(data))
    monkeypatch.setattr(sys, "argv", ["automodel", str(recipe_yaml), *flag])
    with mock.patch(
        "nemo_automodel.components.launcher.interactive.InteractiveLauncher.launch", return_value=0
    ) as launch:
        assert module.main() == 0
    config, _, _, _, extra = launch.call_args.args
    assert extra == flag
    assert config.get("step_scheduler.max_steps") == (50 if benchmark else None)
    # An on switch stays in the config for the recipe to summarize the run; an off one is removed.
    assert config.get("benchmark") is (True if benchmark else None)


# ---------------------------------------------------------------------------
# main() dispatch tests
# ---------------------------------------------------------------------------


def test_main_missing_recipe(monkeypatch, tmp_yaml_file):
    """YAML without recipe._target_ should exit with error."""
    monkeypatch.setattr("sys.argv", ["automodel", str(tmp_yaml_file)])
    with pytest.raises(SystemExit) as exc_info:
        module.main()
    assert exc_info.value.code == 1


def test_main_dispatches_to_interactive(monkeypatch, recipe_yaml):
    """No launcher section -> InteractiveLauncher."""
    monkeypatch.setattr("sys.argv", ["automodel", str(recipe_yaml)])

    launched = {}

    class FakeInteractiveLauncher:
        def launch(self, config, config_path, recipe_target, nproc, extra):
            launched["recipe_target"] = recipe_target
            launched["nproc"] = nproc
            return 0

    monkeypatch.setattr(
        "nemo_automodel.components.launcher.interactive.InteractiveLauncher",
        FakeInteractiveLauncher,
    )
    result = module.main()
    assert result == 0
    assert "TrainFinetuneRecipeForNextTokenPrediction" in launched["recipe_target"]


def test_main_dispatches_to_nemo_run(monkeypatch, nemo_run_yaml):
    """nemo_run: section -> NemoRunLauncher."""
    monkeypatch.setattr("sys.argv", ["automodel", str(nemo_run_yaml)])

    launched = {}

    class FakeNemoRunLauncher:
        def launch(self, config, config_path, recipe_target, launcher_config, extra):
            launched["launcher_config"] = launcher_config
            return 0

    monkeypatch.setattr(
        "nemo_automodel.components.launcher.nemo_run.launcher.NemoRunLauncher",
        FakeNemoRunLauncher,
    )
    result = module.main()
    assert result == 0
    assert launched["launcher_config"]["executor"] == "local"


def test_main_resolves_skypilot_env_vars(monkeypatch, tmp_path):
    cfg = tmp_path / "skypilot.yaml"
    cfg.write_text(
        yaml.dump(
            {
                "recipe": {
                    "_target_": "nemo_automodel.recipes.llm.train_ft.TrainFinetuneRecipeForNextTokenPrediction",
                },
                "skypilot": {
                    "cloud": "kubernetes",
                    "hf_token": "${HF_TOKEN}",
                    "env_vars": {"WANDB_API_KEY": "${WANDB_API_KEY,}"},
                },
            }
        )
    )
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    monkeypatch.setenv("WANDB_API_KEY", "wandb_test_key")
    monkeypatch.setattr("sys.argv", ["automodel", str(cfg)])

    launched = {}

    class FakeSkyPilotLauncher:
        def launch(self, config, config_path, recipe_target, launcher_config, extra):
            launched["launcher_config"] = launcher_config
            return 0

    monkeypatch.setattr(
        "nemo_automodel.components.launcher.skypilot.launcher.SkyPilotLauncher",
        FakeSkyPilotLauncher,
    )
    result = module.main()
    assert result == 0
    assert launched["launcher_config"]["hf_token"] == "hf_test_token"
    assert launched["launcher_config"]["env_vars"]["WANDB_API_KEY"] == "wandb_test_key"


def test_main_passes_extra_args(monkeypatch, recipe_yaml):
    """Extra CLI args should be forwarded to the launcher."""
    monkeypatch.setattr(
        "sys.argv",
        ["automodel", str(recipe_yaml), "--model.pretrained_model_name_or_path=foo"],
    )

    launched = {}

    class FakeInteractiveLauncher:
        def launch(self, config, config_path, recipe_target, nproc, extra):
            launched["extra"] = extra
            return 0

    monkeypatch.setattr(
        "nemo_automodel.components.launcher.interactive.InteractiveLauncher",
        FakeInteractiveLauncher,
    )
    module.main()
    assert "--model.pretrained_model_name_or_path=foo" in launched["extra"]


# ---------------------------------------------------------------------------
# Repo structure test (unchanged)
# ---------------------------------------------------------------------------


def test_repo_structure():
    repo_root = Path(__file__).parents[3]
    assert (repo_root / "nemo_automodel" / "cli" / "app.py").exists()
    assert (repo_root / "nemo_automodel").exists()
    assert (repo_root / "nemo_automodel" / "components").exists()
    assert (repo_root / "nemo_automodel" / "recipes").exists()
    assert (repo_root / "nemo_automodel" / "shared").exists()
    assert (repo_root / "docs").exists()
    assert (repo_root / "examples").exists()


@pytest.mark.parametrize(
    ("extra", "missing", "expected", "messages"),
    [
        ([], False, 0, ["global_batch_size: 64; local_batch_size: 8", "gradient accumulation steps: 8"]),
        (["--step_scheduler.val_check_interval=23"], False, 1, ["step_scheduler", "val_check_interval"]),
        (
            ["--skypilot.num_nodes", "2", "--optimizer.lr", "0.00017"],
            False,
            0,
            [
                "Launcher num_nodes: 1",
                "Training override skypilot.num_nodes = 2",
                "forwarded to training",
                "Training override optimizer.lr = 0.00017",
            ],
        ),
        (
            [
                "--distributed.dp_size=${DP_SIZE}",
                "--benchmark=${RUN_BENCHMARK,false}",
                "--wandb.api_key=test-preview-secret",
            ],
            False,
            0,
            [
                "${DP_SIZE}",
                "DP size or batch size unknown",
                "benchmark settings require runtime resolution",
                "Training override wandb.api_key = ******",
            ],
        ),
        ([], True, 1, ["missing.yaml"]),
    ],
)
def test_recipe_preview(monkeypatch, tmp_path, caplog, extra, missing, expected, messages):
    from nemo_automodel.components.config import loader
    from nemo_automodel.components.launcher.interactive import InteractiveLauncher
    from nemo_automodel.components.launcher.nemo_run.launcher import NemoRunLauncher
    from nemo_automodel.components.launcher.skypilot.launcher import SkyPilotLauncher

    example = Path(__file__).resolve().parents[3] / (
        "examples/llm_finetune/llama3_2/llama3_2_1b_squad_skypilot.yaml"
    )
    path = tmp_path / "missing.yaml" if missing else example
    launch = mock.Mock(return_value=0)
    download = mock.Mock(side_effect=AssertionError("Unexpected download"))
    resolve = mock.Mock(side_effect=AssertionError("Unexpected target resolution"))
    for cls in (InteractiveLauncher, NemoRunLauncher, SkyPilotLauncher):
        monkeypatch.setattr(cls, "launch", launch)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    monkeypatch.setattr(loader, "_resolve_target", resolve)
    monkeypatch.setenv("HF_TOKEN", "test-preview-secret")
    monkeypatch.setattr(sys, "argv", ["automodel", str(path), "--preview", *extra])
    with caplog.at_level("INFO"):
        assert module.main() == expected
    launch.assert_not_called()
    download.assert_not_called()
    resolve.assert_not_called()
    assert "test-preview-secret" not in caplog.text
    for message in messages:
        assert message in caplog.text
    if not missing:
        assert "Launcher: skypilot" in caplog.text
        assert "TrainFinetuneRecipeForNextTokenPrediction" in caplog.text
        assert "${HF_TOKEN}" in caplog.text
    if "--skypilot.num_nodes" in extra:
        # Compare the preview with the existing real CLI routing.
        forwarded_extra = [*extra, "--prev", "3"]
        monkeypatch.setattr(sys, "argv", ["automodel", str(path), *forwarded_extra])
        assert module.main() == 0
        config, _, _, launcher_config, forwarded = launch.call_args.args
        assert launcher_config["num_nodes"] == 1
        assert "skypilot" not in config
        assert forwarded == forwarded_extra


def test_preview_nemo_run_null_executor(monkeypatch, nemo_run_yaml, caplog):
    config = yaml.safe_load(nemo_run_yaml.read_text())
    config["nemo_run"]["executor"] = None
    nemo_run_yaml.write_text(yaml.safe_dump(config))
    launch = mock.Mock()
    monkeypatch.setattr("nemo_automodel.components.launcher.nemo_run.launcher.NemoRunLauncher.launch", launch)
    monkeypatch.setattr(sys, "argv", ["automodel", str(nemo_run_yaml), "--preview"])

    with caplog.at_level("INFO"):
        assert module.main() == 0

    launch.assert_not_called()
    assert "Launcher executor: local (resources require runtime)" in caplog.text
    assert "DP size or batch size unknown" in caplog.text
