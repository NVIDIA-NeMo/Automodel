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

from pathlib import Path

import pytest
import yaml

from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
from tools.lint_example_yamls import PERF_TESTING_STEPS

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def canonical_yaml(tmp_path: Path) -> Path:
    """Provide a real YAML boundary without importing a training model."""
    path = tmp_path / "canonical.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "recipe": "TrainFinetuneRecipeForNextTokenPrediction",
                "step_scheduler": {
                    "global_batch_size": 256,
                    "local_batch_size": 4,
                    "max_steps": 1000,
                    "num_epochs": 1,
                    "val_every_steps": 10,
                    "validate_on_checkpoint": True,
                },
                "checkpoint": {"enabled": True},
                "model": {"backend": {"attn": "sdpa", "fake_balanced_gate": False}},
                "dataset": {"dataset_name": "real-text"},
                "optimizer": {"lr": 0.0001},
                "distributed": {"ep_size": 8},
                "ci": {"perf_testing": {"schedule": "disabled", "time": "00:05:00"}},
            }
        )
    )
    return path


def test_benchmark_defaults_preserve_canonical_workload(canonical_yaml: Path) -> None:
    """Measurement controls must not substitute synthetic data or retune the workload."""
    original = canonical_yaml.read_text()
    cfg = parse_args_and_load_config(str(canonical_yaml), argv=["--benchmark"])
    assert cfg.step_scheduler.max_steps == 50
    assert cfg.step_scheduler.num_epochs is None
    assert cfg.checkpoint.enabled is False
    assert cfg.step_scheduler.val_every_steps is None
    assert cfg.step_scheduler.validate_on_checkpoint is False
    assert cfg.model.backend.fake_balanced_gate is False
    assert "benchmark_static_routing" not in cfg.model.backend
    assert "fake_gate_noise" not in cfg.model.backend
    assert "dispatcher_equal_token_counts" not in cfg.model.backend
    assert cfg.step_scheduler.global_batch_size == 256
    assert cfg.step_scheduler.local_batch_size == 4
    assert cfg.model.backend.attn == "sdpa"
    assert cfg.dataset.dataset_name == "real-text"
    assert cfg.optimizer.lr == 0.0001
    assert cfg.distributed.ep_size == 8
    # The switch stays on for the recipe, which summarizes the run.
    assert cfg.benchmark is True
    assert canonical_yaml.read_text() == original


@pytest.mark.parametrize("validation", [True, False])
@pytest.mark.parametrize("fake_gate", [True, False])
def test_benchmark_metadata_controls_validation_and_gate(
    canonical_yaml: Path, validation: bool, fake_gate: bool
) -> None:
    """Apply both strict boolean choices through the same CLI path used by workers."""
    data = yaml.safe_load(canonical_yaml.read_text())
    data["model"]["backend"]["fake_balanced_gate"] = not fake_gate
    data["ci"]["perf_testing"].update(validation=validation, fake_balanced_gate=fake_gate)
    canonical_yaml.write_text(yaml.safe_dump(data))
    cfg = parse_args_and_load_config(argv=["--config", str(canonical_yaml), "--benchmark"])
    assert cfg.model.backend.fake_balanced_gate is fake_gate
    assert cfg.step_scheduler.val_every_steps == (10 if validation else None)
    assert cfg.step_scheduler.validate_on_checkpoint is validation
    assert cfg.checkpoint.enabled is False


@pytest.mark.parametrize("static_routing", [True, False])
def test_benchmark_metadata_controls_static_routing(canonical_yaml: Path, static_routing: bool) -> None:
    """Static routing reaches the backend only through the benchmark flag, next to the balanced gate."""
    data = yaml.safe_load(canonical_yaml.read_text())
    data["model"]["backend"]["benchmark_static_routing"] = not static_routing
    data["ci"]["perf_testing"].update(fake_balanced_gate=True, benchmark_static_routing=static_routing)
    canonical_yaml.write_text(yaml.safe_dump(data))
    cfg = parse_args_and_load_config(str(canonical_yaml), argv=["--benchmark"])
    assert cfg.model.backend.benchmark_static_routing is static_routing
    assert cfg.model.backend.fake_balanced_gate is True
    normal = parse_args_and_load_config(str(canonical_yaml), argv=[])
    assert normal.model.backend.benchmark_static_routing is (not static_routing)
    assert normal.model.backend.fake_balanced_gate is False


@pytest.mark.parametrize("equal_counts", [True, False])
def test_benchmark_metadata_controls_equal_token_counts(canonical_yaml: Path, equal_counts: bool) -> None:
    """HybridEP's equal-token-count setting reaches the backend only through the benchmark flag."""
    data = yaml.safe_load(canonical_yaml.read_text())
    data["model"]["backend"]["dispatcher_equal_token_counts"] = not equal_counts
    data["ci"]["perf_testing"]["dispatcher_equal_token_counts"] = equal_counts
    canonical_yaml.write_text(yaml.safe_dump(data))
    cfg = parse_args_and_load_config(str(canonical_yaml), argv=["--benchmark"])
    assert cfg.model.backend.dispatcher_equal_token_counts is equal_counts
    normal = parse_args_and_load_config(str(canonical_yaml), argv=[])
    assert normal.model.backend.dispatcher_equal_token_counts is (not equal_counts)


def test_benchmark_fake_gate_pattern(canonical_yaml: Path) -> None:
    data = yaml.safe_load(canonical_yaml.read_text())
    data["ci"]["perf_testing"].update(fake_balanced_gate=True, fake_gate_pattern="shuffled")
    canonical_yaml.write_text(yaml.safe_dump(data))
    cfg = parse_args_and_load_config(str(canonical_yaml), argv=["--benchmark"])
    assert cfg.model.backend.fake_gate_pattern == "shuffled"
    assert "fake_gate_pattern" not in parse_args_and_load_config(str(canonical_yaml), argv=[]).model.backend
    args = ["--benchmark", "--model.backend.fake_gate_pattern", "sequential"]
    assert parse_args_and_load_config(str(canonical_yaml), argv=args).model.backend.fake_gate_pattern == "sequential"


@pytest.mark.parametrize("noise", [0, 0.3, 1.0])
def test_benchmark_metadata_controls_fake_gate_noise(canonical_yaml: Path, noise: float) -> None:
    """The balanced gate's noise reaches the backend only through the benchmark flag."""
    data = yaml.safe_load(canonical_yaml.read_text())
    data["model"]["backend"]["fake_gate_noise"] = 0.7
    data["ci"]["perf_testing"].update(fake_balanced_gate=True, fake_gate_noise=noise)
    canonical_yaml.write_text(yaml.safe_dump(data))
    cfg = parse_args_and_load_config(str(canonical_yaml), argv=["--benchmark"])
    assert cfg.model.backend.fake_gate_noise == noise
    assert cfg.model.backend.fake_balanced_gate is True
    normal = parse_args_and_load_config(str(canonical_yaml), argv=[])
    assert normal.model.backend.fake_gate_noise == 0.7
    assert normal.model.backend.fake_balanced_gate is False


def test_benchmark_warmup_steps_leave_the_run_unchanged(canonical_yaml: Path) -> None:
    """warmup_steps is for Core Models' averages; the benchmark run is the same with or without it."""
    without = parse_args_and_load_config(str(canonical_yaml), argv=["--benchmark"]).to_yaml_dict()
    data = yaml.safe_load(canonical_yaml.read_text())
    data["ci"]["perf_testing"]["warmup_steps"] = 10
    canonical_yaml.write_text(yaml.safe_dump(data))
    with_warmup = parse_args_and_load_config(str(canonical_yaml), argv=["--benchmark"]).to_yaml_dict()
    assert with_warmup["ci"]["perf_testing"].pop("warmup_steps") == 10
    assert with_warmup == without


def test_benchmark_json_output_path_leaves_the_run_unchanged(canonical_yaml: Path, tmp_path: Path) -> None:
    """The summary path only says where the recipe writes its summary; the run is the same."""
    without = parse_args_and_load_config(str(canonical_yaml), argv=["--benchmark"]).to_yaml_dict()
    path = str(tmp_path / "out" / "summary.json")
    cfg = parse_args_and_load_config(
        str(canonical_yaml), argv=["--benchmark", "--ci.perf_testing.json_output_path", path]
    )
    with_path = cfg.to_yaml_dict()
    assert with_path["ci"]["perf_testing"].pop("json_output_path") == path
    assert with_path == without


def test_linter_step_budget_matches_benchmark_default(canonical_yaml: Path) -> None:
    """The linter bounds warmup_steps by the number of steps that --benchmark runs."""
    cfg = parse_args_and_load_config(str(canonical_yaml), argv=["--benchmark"])
    assert cfg.step_scheduler.max_steps == PERF_TESTING_STEPS


@pytest.mark.parametrize("flag_first", [True, False])
def test_explicit_cli_settings_win_over_benchmark_defaults(canonical_yaml: Path, flag_first: bool) -> None:
    """Explicit budgets and metadata overrides work regardless of flag order."""
    overrides = [
        "--step_scheduler.max_steps",
        "7",
        "--step_scheduler.num_epochs",
        "3",
        "--checkpoint.enabled",
        "true",
        "--ci.perf_testing.validation",
        "true",
        "--ci.perf_testing.fake_balanced_gate",
        "true",
        "--model.backend.fake_balanced_gate",
        "false",
        "--ci.perf_testing.benchmark_static_routing",
        "true",
        "--model.backend.benchmark_static_routing",
        "false",
        "--ci.perf_testing.fake_gate_noise",
        "0.5",
        "--model.backend.fake_gate_noise",
        "0.25",
        "--ci.perf_testing.dispatcher_equal_token_counts",
        "true",
        "--model.backend.dispatcher_equal_token_counts",
        "false",
    ]
    argv = ["--benchmark", *overrides] if flag_first else [*overrides, "--benchmark"]
    cfg = parse_args_and_load_config(str(canonical_yaml), argv=argv)
    assert cfg.step_scheduler.max_steps == 7
    assert cfg.step_scheduler.num_epochs == 3
    assert cfg.checkpoint.enabled is True
    assert cfg.step_scheduler.val_every_steps == 10
    assert cfg.model.backend.fake_balanced_gate is False
    assert cfg.model.backend.benchmark_static_routing is False
    assert cfg.model.backend.fake_gate_noise == 0.25
    assert cfg.model.backend.dispatcher_equal_token_counts is False


@pytest.mark.parametrize(
    "argv, benchmark",
    [
        (["--benchmark"], True),
        (["--benchmark=True"], True),
        (["--benchmark", "true"], True),
        (["--benchmark=true"], True),
        (["--benchmark", "false"], False),
        (["--benchmark=False"], False),
    ],
)
def test_benchmark_flag_overrides_the_switch(canonical_yaml: Path, argv: list[str], benchmark: bool) -> None:
    """Every spelling of --benchmark sets the same switch; false runs the recipe normally."""
    cfg = parse_args_and_load_config(str(canonical_yaml), argv=argv)
    assert cfg.step_scheduler.max_steps == (50 if benchmark else 1000)
    assert cfg.checkpoint.enabled is not benchmark
    assert cfg.get("benchmark") is (True if benchmark else None)


@pytest.mark.parametrize("argv, benchmark", [([], True), (["--benchmark", "false"], False)])
def test_yaml_benchmark_switch(canonical_yaml: Path, argv: list[str], benchmark: bool) -> None:
    """`benchmark: true` in the YAML runs the benchmark, and the command line can turn it off."""
    data = yaml.safe_load(canonical_yaml.read_text())
    data["benchmark"] = True
    canonical_yaml.write_text(yaml.safe_dump(data))
    cfg = parse_args_and_load_config(str(canonical_yaml), argv=argv)
    assert cfg.step_scheduler.max_steps == (50 if benchmark else 1000)
    assert cfg.checkpoint.enabled is not benchmark
    assert cfg.get("benchmark") is (True if benchmark else None)


@pytest.mark.parametrize("argv", [["--benchmark", "1"], ["--benchmark", "fast"], ["--benchmark=null"]])
def test_benchmark_switch_rejects_non_booleans(canonical_yaml: Path, argv: list[str]) -> None:
    """A mistyped switch must fail instead of silently running the normal recipe."""
    with pytest.raises(ValueError, match="benchmark must be true or false"):
        parse_args_and_load_config(str(canonical_yaml), argv=argv)


def test_legacy_benchmark_section_is_not_the_switch(tmp_path: Path) -> None:
    """The deprecated benchmarking recipes keep their `benchmark` section and refuse --benchmark."""
    path = tmp_path / "legacy.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "recipe": "BenchmarkingRecipeForNextTokenPrediction",
                "benchmark": {"warmup_steps": 3},
                "step_scheduler": {"max_steps": 30},
            }
        )
    )
    cfg = parse_args_and_load_config(str(path), argv=["--benchmark.warmup_steps", "5"])
    assert cfg.benchmark.warmup_steps == 5
    assert cfg.step_scheduler.max_steps == 30
    with pytest.raises(ValueError, match="deprecated benchmarking recipe"):
        parse_args_and_load_config(str(path), argv=["--benchmark"])


def test_normal_launch_retains_training_settings(canonical_yaml: Path) -> None:
    """Performance metadata alone must not opt normal training into benchmark mode."""
    cfg = parse_args_and_load_config(str(canonical_yaml), argv=[])
    assert cfg.to_yaml_dict() == yaml.safe_load(canonical_yaml.read_text())


@pytest.mark.parametrize(
    "perf, message",
    [
        (None, "requires a ci.perf_testing mapping"),
        (False, "requires a ci.perf_testing mapping"),
        ({"validation": 1}, "validation must be a boolean"),
        ({"fake_balanced_gate": None}, "fake_balanced_gate must be a boolean"),
        ({"fake_balanced_gate": "invalid"}, "fake_balanced_gate must be a boolean"),
        ({"benchmark_static_routing": 1}, "benchmark_static_routing must be a boolean"),
        ({"dispatcher_equal_token_counts": "yes"}, "dispatcher_equal_token_counts must be a boolean"),
        ({"dispatcher_equal_token_counts": None}, "dispatcher_equal_token_counts must be a boolean"),
        ({"fake_gate_pattern": "random"}, "fake_gate_pattern must be"),
        ({"fake_gate_noise": 1.5}, "fake_gate_noise must be a number from 0 to 1"),
        ({"fake_gate_noise": -0.1}, "fake_gate_noise must be a number from 0 to 1"),
        ({"fake_gate_noise": True}, "fake_gate_noise must be a number from 0 to 1"),
        ({"fake_gate_noise": None}, "fake_gate_noise must be a number from 0 to 1"),
        ({"fake_gate_noise": "high"}, "fake_gate_noise must be a number from 0 to 1"),
        ({"warmup_steps": -1}, "warmup_steps must be a non-negative integer"),
        ({"warmup_steps": 2.5}, "warmup_steps must be a non-negative integer"),
        ({"warmup_steps": True}, "warmup_steps must be a non-negative integer"),
        ({"warmup_steps": None}, "warmup_steps must be a non-negative integer"),
        ({"json_output_path": 1}, "json_output_path must be a file path"),
        ({"json_output_path": ""}, "json_output_path must be a file path"),
        ({"json_output_path": True}, "json_output_path must be a file path"),
        ({"overrides": {"dataset": "synthetic"}}, "unsupported settings"),
    ],
)
def test_benchmark_rejects_invalid_metadata(canonical_yaml: Path, perf: object, message: str) -> None:
    """Malformed or general-purpose override sections must fail before training starts."""
    data = yaml.safe_load(canonical_yaml.read_text())
    data["ci"]["perf_testing"] = perf
    canonical_yaml.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=message):
        parse_args_and_load_config(str(canonical_yaml), argv=["--benchmark"])
