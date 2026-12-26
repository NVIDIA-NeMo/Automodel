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

import io
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest
import yaml as pyyaml
from ruamel.yaml import YAML

SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "tests" / "ci_tests" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import config_resolver  # noqa: E402

# Over the default 5s budget on purpose: this module launches a fresh interpreter, which re-imports torch from scratch.
# Shrink the work or the process count before raising this further.
pytestmark = pytest.mark.timeout(70)

yaml = YAML()


# ---------------------------------------------------------------------------
# Helper-level tests
# ---------------------------------------------------------------------------


def test_set_dotted_creates_nested_path():
    d: dict = {}
    config_resolver._set_dotted(d, "a.b.c", 5)
    assert d == {"a": {"b": {"c": 5}}}


def test_set_dotted_preserves_siblings():
    d = {"a": {"b": 1, "c": 2}}
    config_resolver._set_dotted(d, "a.b", 99)
    assert d == {"a": {"b": 99, "c": 2}}


def test_set_dotted_replaces_non_dict_intermediate():
    d = {"a": "scalar"}
    config_resolver._set_dotted(d, "a.b", 1)
    assert d == {"a": {"b": 1}}


@pytest.mark.parametrize(
    "raw,expected",
    [("5", 5), ("0", 0), ("-3", -3), ("1.5", 1.5), ("hello", "hello"), ("", "")],
)
def test_coerce(raw, expected):
    assert config_resolver._coerce(raw) == expected


# ---------------------------------------------------------------------------
# _resolve_env_layer
# ---------------------------------------------------------------------------


ENV_SPEC = {
    "MAX_STEPS": {"target": "step_scheduler.max_steps", "phases": ["nightly", "convergence"]},
    "LOCAL_BATCH_SIZE": {"target": "step_scheduler.local_batch_size", "phases": ["nightly"]},
}


def test_env_layer_applies_when_set_and_phase_matches(monkeypatch):
    monkeypatch.setenv("MAX_STEPS", "99")
    monkeypatch.delenv("LOCAL_BATCH_SIZE", raising=False)
    layer = config_resolver._resolve_env_layer(ENV_SPEC, phase="nightly")
    assert layer == {"step_scheduler.max_steps": 99}


def test_env_layer_skips_when_phase_excluded(monkeypatch):
    monkeypatch.setenv("MAX_STEPS", "99")
    layer = config_resolver._resolve_env_layer(ENV_SPEC, phase="checkpoint_robustness")
    assert layer == {}


def test_env_layer_skips_when_var_unset(monkeypatch):
    monkeypatch.delenv("MAX_STEPS", raising=False)
    layer = config_resolver._resolve_env_layer(ENV_SPEC, phase="nightly")
    assert layer == {}


# ---------------------------------------------------------------------------
# _resolve_computed_layer
# ---------------------------------------------------------------------------


def test_computed_layer_substitutes_env(monkeypatch):
    monkeypatch.setenv("PIPELINE_DIR", "/p")
    monkeypatch.setenv("TEST_NAME", "t1")
    entries = [
        {
            "target": "checkpoint.checkpoint_dir",
            "format": "{PIPELINE_DIR}/{TEST_NAME}/checkpoint",
            "phases": ["nightly"],
        }
    ]
    assert config_resolver._resolve_computed_layer(entries, "nightly") == {
        "checkpoint.checkpoint_dir": "/p/t1/checkpoint",
    }


def test_computed_layer_substitutes_date(monkeypatch):
    entries = [
        {
            "target": "wandb.project",
            "format": "test-{date:%Y%m%d}",
            "phases": ["convergence"],
        }
    ]
    result = config_resolver._resolve_computed_layer(entries, "convergence")
    today = datetime.now().strftime("%Y%m%d")
    assert result == {"wandb.project": f"test-{today}"}


def test_computed_layer_phase_filter():
    entries = [
        {
            "target": "wandb.name",
            "format": "x",
            "phases": ["convergence"],
        }
    ]
    assert config_resolver._resolve_computed_layer(entries, "nightly") == {}


def test_computed_layer_missing_substitution_exits(monkeypatch):
    monkeypatch.delenv("DOES_NOT_EXIST", raising=False)
    entries = [{"target": "x.y", "format": "{DOES_NOT_EXIST}", "phases": ["nightly"]}]
    with pytest.raises(SystemExit, match="missing substitution"):
        config_resolver._resolve_computed_layer(entries, "nightly")


# ---------------------------------------------------------------------------
# _resolve_conditional_layer
# ---------------------------------------------------------------------------


CONDITIONAL_ENTRIES = [
    {
        "when_recipe_contains_all": ["customizer_"],
        "apply": {"dataset.path_or_dataset_id": "{NEMO_CI_PATH}/prompt_completion/train.jsonl"},
    },
    {
        "when_recipe_contains_all": ["customizer_", "chat"],
        "apply": {"dataset.path_or_dataset_id": "{NEMO_CI_PATH}/chat/train.jsonl"},
    },
    {
        "when_recipe_contains_any": ["peft", "lora"],
        "phases": ["checkpoint_robustness"],
        "apply": {"peft.use_triton": False},
    },
]


def test_conditional_layer_contains_all_matches(monkeypatch):
    monkeypatch.setenv("NEMO_CI_PATH", "/data")
    out = config_resolver._resolve_conditional_layer(CONDITIONAL_ENTRIES, "nightly", "customizer_foo")
    assert out == {"dataset.path_or_dataset_id": "/data/prompt_completion/train.jsonl"}


def test_conditional_layer_later_rule_wins(monkeypatch):
    """Chat-specific customizer rule shadows the catch-all customizer rule."""
    monkeypatch.setenv("NEMO_CI_PATH", "/data")
    out = config_resolver._resolve_conditional_layer(CONDITIONAL_ENTRIES, "nightly", "customizer_foo_chat")
    assert out == {"dataset.path_or_dataset_id": "/data/chat/train.jsonl"}


def test_conditional_layer_skips_non_matching_recipe(monkeypatch):
    monkeypatch.setenv("NEMO_CI_PATH", "/data")
    assert config_resolver._resolve_conditional_layer(CONDITIONAL_ENTRIES, "nightly", "llama3_squad") == {}


def test_conditional_layer_phase_filter_excludes_non_robustness(monkeypatch):
    """peft rule is phase-filtered to robustness; nightly should not see it."""
    monkeypatch.setenv("NEMO_CI_PATH", "/data")
    out = config_resolver._resolve_conditional_layer(CONDITIONAL_ENTRIES, "nightly", "llama_lora")
    assert out == {}


def test_conditional_layer_contains_any_match():
    out = config_resolver._resolve_conditional_layer(CONDITIONAL_ENTRIES, "checkpoint_robustness", "llama_lora")
    assert out == {"peft.use_triton": False}


def test_conditional_layer_passes_non_string_values_through():
    """Non-string apply values (e.g. bool False) must not go through str.format."""
    entries = [{"when_recipe_contains_any": ["x"], "apply": {"some.flag": False, "some.num": 5}}]
    out = config_resolver._resolve_conditional_layer(entries, "nightly", "xfoo")
    assert out == {"some.flag": False, "some.num": 5}


# ---------------------------------------------------------------------------
# End-to-end: subprocess invocation against the real ci_config.yaml
# ---------------------------------------------------------------------------


RESOLVER = str(SCRIPTS_DIR / "config_resolver.py")
REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def synthetic_recipe(tmp_path: Path) -> Path:
    """A tiny recipe with a ci.nightly override, written to tmp_path."""
    path = tmp_path / "recipe.yaml"
    path.write_text(
        "step_scheduler:\n"
        "  global_batch_size: 8\n"
        "  max_steps: 1000\n"
        "ci:\n"
        "  recipe_owner: tester\n"
        "  nightly:\n"
        "    step_scheduler.max_steps: 7   # per-recipe override of phase default 50\n"
    )
    return path


def _run_resolver(args: list[str], env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, RESOLVER, *args],
        check=True,
        capture_output=True,
        text=True,
        env={**({} if env is None else env), "PATH": "/usr/bin:/bin"},
    )


@pytest.mark.parametrize("phase", ["nightly", "release", "convergence", "performance", "checkpoint_robustness"])
@pytest.mark.parametrize("env_overrides", [False, True])
def test_all_phases_preserve_recipe_workload(tmp_path: Path, phase: str, env_overrides: bool) -> None:
    recipe = {
        "step_scheduler": {"global_batch_size": 64, "local_batch_size": 8},
        "dataset": {"path_or_dataset_id": "org/training", "split": "train"},
        "validation_dataset": {"split": "validation", "limit_dataset_samples": 64},
        "packed_sequence": {"prepacked": True, "packed_sequence_size": 4096},
        "dataloader": {"batch_size": None, "shuffle": False},
        "distributed": {"ep_size": 8, "tp_size": 1},
        "ci": {phase: {"step_scheduler.max_steps": 3}},
    }
    base = tmp_path / "workload.yaml"
    base.write_text(pyyaml.safe_dump(recipe))
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": "workload"}
    if env_overrides:
        env.update(LOCAL_BATCH_SIZE="1", EP_SIZE="1")
    _run_resolver(["--base", str(base), "--phase", phase, "--output", str(out)], env=env)
    resolved = pyyaml.safe_load(out.read_text())
    assert resolved["step_scheduler"]["max_steps"] == 3
    assert resolved["step_scheduler"]["global_batch_size"] == 64
    assert resolved["step_scheduler"]["local_batch_size"] == 8
    for section in ("dataset", "validation_dataset", "packed_sequence", "dataloader", "distributed"):
        assert resolved[section] == recipe[section]


def test_end_to_end_phase_defaults_and_ci_section(tmp_path, synthetic_recipe):
    """Phase defaults apply; recipe ci.<phase> overrides them; ci: block preserved for downstream consumers."""
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": "t1"}
    _run_resolver(["--base", str(synthetic_recipe), "--phase", "nightly", "--output", str(out)], env=env)

    resolved = yaml.load(out.open())
    # Phase default (ckpt/val_every_steps) survives
    assert resolved["step_scheduler"]["ckpt_every_steps"] == 50
    assert resolved["step_scheduler"]["val_every_steps"] == 50
    # Recipe ci.nightly wins over phase default for max_steps (7, not 50)
    assert resolved["step_scheduler"]["max_steps"] == 7
    # Computed override applied
    assert resolved["checkpoint"]["checkpoint_dir"] == f"{tmp_path}/t1/checkpoint"


def test_end_to_end_env_overrides_ci_section(tmp_path, synthetic_recipe):
    """Env overrides win over recipe ci.<phase> (explicit user override beats persisted recipe config)."""
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": "t1", "MAX_STEPS": "999"}
    _run_resolver(["--base", str(synthetic_recipe), "--phase", "nightly", "--output", str(out)], env=env)

    resolved = yaml.load(out.open())
    assert resolved["step_scheduler"]["max_steps"] == 999  # env wins over ci.nightly's 7


def test_end_to_end_robustness_ignores_max_steps_env(tmp_path, synthetic_recipe):
    """ci_config.yaml's env entry restricts MAX_STEPS to non-robustness phases, so it must not leak in."""
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": "t1", "MAX_STEPS": "999"}
    _run_resolver(["--base", str(synthetic_recipe), "--phase", "checkpoint_robustness", "--output", str(out)], env=env)

    resolved = yaml.load(out.open())
    assert resolved["step_scheduler"]["max_steps"] == 5  # robustness phase default holds
    assert resolved["checkpoint"]["checkpoint_dir"] == f"{tmp_path}/t1/robustness_checkpoint"


@pytest.mark.parametrize("phase", ["release", "checkpoint_robustness"])
def test_glm51_lora_saves_within_each_ci_run(tmp_path: Path, phase: str) -> None:
    recipe = REPO_ROOT / "examples/llm_finetune/glm/glm_5.1_lora.yaml"
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": "glm_5.1_lora"}
    _run_resolver(["--base", str(recipe), "--phase", phase, "--output", str(out)], env=env)

    resolved = yaml.load(out)
    assert resolved["checkpoint"]["enabled"] is True
    assert resolved["step_scheduler"]["ckpt_every_steps"] <= resolved["step_scheduler"]["max_steps"] == 2
    assert resolved["step_scheduler"]["global_batch_size"] == 512
    assert resolved["step_scheduler"]["local_batch_size"] == 8
    assert resolved["dataset"]["limit_dataset_samples"] == 4096
    assert resolved["model"]["moe_overrides"]["gate_bias_update_factor"] == 0.0
    assert resolved["peft"]["use_triton"] is True
    assert resolved["ci"]["checkpoint_robustness"]["tokenizer_name"] == "zai-org/GLM-5.1"


def test_end_to_end_customizer_chat_path_wins(tmp_path):
    """A recipe whose stem contains both 'customizer_' and 'chat' picks up the chat dataset paths."""
    recipe = tmp_path / "customizer_nano_chat.yaml"
    recipe.write_text("step_scheduler: {global_batch_size: 8}\nci: {recipe_owner: t}\n")
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": "t1", "NEMO_CI_PATH": "/mnt/nci"}
    _run_resolver(["--base", str(recipe), "--phase", "nightly", "--output", str(out)], env=env)

    resolved = yaml.load(out.open())
    assert resolved["dataset"]["path_or_dataset_id"] == "/mnt/nci/datasets/customizer/sample-datasets/chat/train.jsonl"
    assert (
        resolved["validation_dataset"]["path_or_dataset_id"]
        == "/mnt/nci/datasets/customizer/sample-datasets/chat/validation.jsonl"
    )


@pytest.mark.parametrize("use_triton", [False, True])
def test_end_to_end_robustness_preserves_peft_triton(tmp_path: Path, use_triton: bool) -> None:
    """Robustness uses the same LoRA backend as the recipe."""
    recipe = tmp_path / "llama_peft.yaml"
    recipe.write_text(
        f"step_scheduler: {{global_batch_size: 8}}\npeft: {{use_triton: {str(use_triton).lower()}}}\nci: {{recipe_owner: t}}\n"
    )
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": "t1"}
    _run_resolver(["--base", str(recipe), "--phase", "checkpoint_robustness", "--output", str(out)], env=env)

    resolved = yaml.load(out.open())
    assert resolved["peft"]["use_triton"] is use_triton


def test_nemotron_flash_peft_robustness_keeps_supported_tp_topology(tmp_path):
    """Flash checkpoint reload must not opt into unsupported TP and numerical resume drift."""
    recipe_path = REPO_ROOT / "examples/llm_finetune/nemotron_flash/nemotron_flash_1b_squad_peft.yaml"
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": recipe_path.stem}
    _run_resolver(
        ["--base", str(recipe_path), "--phase", "checkpoint_robustness", "--output", str(out)],
        env=env,
    )

    resolved = yaml.load(out.open())
    assert resolved["distributed"]["tp_size"] == 1
    assert "resume_first_loss_threshold" not in resolved["ci"]["checkpoint_robustness"]


def test_glm_4_7_flash_uses_hf_aligned_router_precision(tmp_path):
    """GLM 4.7 Flash keeps aligned router precision and calibrated HF parity profiles."""
    recipe_path = REPO_ROOT / "examples/llm_finetune/glm/glm_4.7_flash_te_deepep.yaml"
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": recipe_path.stem}
    _run_resolver(["--base", str(recipe_path), "--phase", "checkpoint_robustness", "--output", str(out)], env=env)

    resolved = yaml.load(out.open())
    assert resolved["model"]["backend"]["gate_precision"] == "float32"
    assert resolved["ci"]["checkpoint_robustness"]["parity_tolerance_profile_overrides"] == {
        "source_load": "relaxed",
        "hf_reload": "relaxed",
    }


def test_glm_5_2_checkpoint_robustness_preserves_pipeline_batch_geometry(tmp_path):
    """GLM 5.2 robustness keeps batch sizes valid for its DP64/PP4 topology."""
    recipe_path = REPO_ROOT / "examples/llm_finetune/glm/glm_5.2_hellaswag_pp.yaml"
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": recipe_path.stem}
    _run_resolver(["--base", str(recipe_path), "--phase", "checkpoint_robustness", "--output", str(out)], env=env)

    resolved = yaml.load(out.open())
    assert resolved["step_scheduler"]["global_batch_size"] == 512
    assert resolved["step_scheduler"]["local_batch_size"] == 4
    pp_size = resolved["distributed"]["pp_size"]
    pp_microbatch_size = resolved["distributed"]["pipeline"]["pp_microbatch_size"]
    assert resolved["step_scheduler"]["local_batch_size"] // pp_microbatch_size >= pp_size
    robustness = resolved["ci"]["checkpoint_robustness"]
    assert robustness["parity_tolerance_profile_overrides"] == {"automodel_reload": "relaxed"}
    assert robustness["parity_threshold_overrides"] == {"automodel_reload": {"cosine_similarity": 0.985}}


@pytest.mark.cpu_only
@pytest.mark.parametrize("rank", [0, 63])
def test_nemotron_super_lora_checkpoint_phase_has_five_complete_updates(tmp_path: Path, rank: int) -> None:
    """Resolved checkpoint settings must sustain five complete updates on DP64."""
    from nemo_automodel.components.datasets.loader import ParallelAwareDataloader
    from nemo_automodel.components.training.step_scheduler import StepScheduler

    recipe_path = REPO_ROOT / "examples/llm_finetune/nemotron/nemotron_super_v3_hellaswag_peft.yaml"
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": recipe_path.stem}
    _run_resolver(["--base", str(recipe_path), "--phase", "checkpoint_robustness", "--output", str(out)], env=env)
    resolved = yaml.load(out)
    schedule = resolved["step_scheduler"]
    parallel = resolved["distributed"]
    dp_size = resolved["ci"]["nodes"] * 8 // (parallel["tp_size"] * parallel["pp_size"] * parallel["cp_size"])
    loader = ParallelAwareDataloader(
        list(range(resolved["packed_sequence"]["max_packs"])),
        dp_rank=rank,
        dp_world_size=dp_size,
        batch_size=schedule["local_batch_size"],
        shuffle=False,
    )
    scheduler = StepScheduler(
        global_batch_size=schedule["global_batch_size"],
        local_batch_size=schedule["local_batch_size"],
        dp_size=dp_size,
        dataloader=loader,
        max_steps=schedule["max_steps"],
        num_epochs=schedule["num_epochs"],
        preemption_signal=None,
    )
    updates = list(scheduler)
    assert scheduler.step == len(updates) == schedule["max_steps"] == 5
    assert all(
        len(update) == scheduler.grad_acc_steps
        and all(batch.numel() == schedule["local_batch_size"] for batch in update)
        for update in updates
    )


def test_nemotron_nano_full_sft_scopes_calibration_to_reload_mean_kl(tmp_path):
    """Nemotron Nano keeps standard p95/cosine gates while calibrating reload mean KL."""
    recipe_path = REPO_ROOT / "examples/llm_finetune/nemotron/customizer_nemotron_nano_full_sft.yaml"
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": recipe_path.stem, "NEMO_CI_PATH": "/mnt/nci"}
    _run_resolver(
        ["--base", str(recipe_path), "--phase", "checkpoint_robustness", "--output", str(out)],
        env=env,
    )

    robustness = yaml.load(out.open())["ci"]["checkpoint_robustness"]
    assert robustness["parity_threshold_overrides"] == {"automodel_reload": {"mean_kl": 0.004}}
    assert "parity_tolerance_profile" not in robustness
    assert "parity_tolerance_profile_overrides" not in robustness


@pytest.mark.parametrize(
    "recipe_path",
    [
        "examples/llm_finetune/deepseek_v4/deepseek_v4_flash_hellaswag_lora.yaml",
        "examples/llm_finetune/ernie4_5/ernie4_5_21b_a3b_hellaswag.yaml",
        "examples/llm_finetune/glm/glm_4.7_flash_te_deepep.yaml",
        "examples/llm_finetune/kimi/kimi_linear_48b_a3b_hellaswag.yaml",
        "examples/llm_finetune/llama3_1/customizer_llama_3_1_8b_full_sft_tp.yaml",
        "examples/llm_finetune/llama3_2/llama3_2_1b_hellaswag.yaml",
        "examples/llm_finetune/minimax_m2/minimax_m2.7_hellaswag_lora.yaml",
        "examples/llm_finetune/mistral/mistral_7b_hellaswag_fp8.yaml",
        "examples/llm_finetune/nemotron/nemotron_nano_v3_hellaswag.yaml",
        "examples/llm_finetune/nemotron/nemotron_super_v3_hellaswag.yaml",
        "examples/llm_finetune/nemotron_flash/nemotron_flash_1b_squad.yaml",
        "examples/vlm_finetune/gemma4/gemma4_26b_a4b_moe.yaml",
        "examples/vlm_finetune/mistral4/mistral4_medpix.yaml",
        "examples/vlm_finetune/qwen3/qwen3_vl_moe_30b_te_deepep.yaml",
        "examples/vlm_finetune/qwen3_5_moe/qwen3_5_35b.yaml",
        "examples/vlm_finetune/qwen3_8/qwen3_8_27b.yaml",
        "examples/vlm_finetune/stepfun/step3p7_medpix_200b_lora_pp8ep8_8node.yaml",
    ],
)
def test_calibration_recipes_enable_all_checkpoint_gates(tmp_path, recipe_path):
    """The calibration cohort runs every phase and documents any informational logit gate."""
    recipe_path = REPO_ROOT / recipe_path
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": recipe_path.stem, "NEMO_CI_PATH": "/mnt/nci"}
    _run_resolver(
        ["--base", str(recipe_path), "--phase", "checkpoint_robustness", "--output", str(out)],
        env=env,
    )

    # The checkpoint harness consumes the resolver output with PyYAML, whose YAML 1.1 scalar rules differ from ruamel.
    robustness = pyyaml.safe_load(out.read_text())["ci"]["checkpoint_robustness"]
    assert "check_source_load_parity" not in robustness
    assert "skip_source_load_parity" not in robustness
    if recipe_path.stem == "step3p7_medpix_200b_lora_pp8ep8_8node":
        assert robustness["parity_tolerance_profile"] == "relaxed"
        assert robustness["parity_threshold_overrides"] == {
            "automodel_reload": {"mean_kl": 4e-2, "cosine_similarity": 0.99}
        }
        assert robustness["resume_tolerance_profile"] == "relaxed"
    assert "skip_automodel_reload_logit_parity" not in robustness
    informational_source_and_hf = {
        "gemma4_26b_a4b_moe",
        "step3p7_medpix_200b_lora_pp8ep8_8node",
    }
    if recipe_path.stem in informational_source_and_hf:
        assert robustness["skip_source_load_logit_parity"] is True
        assert robustness["skip_hf_reload_logit_parity"] is True
    else:
        assert "skip_source_load_logit_parity" not in robustness
        assert "skip_hf_reload_logit_parity" not in robustness
    assert "skip_hf_reload" not in robustness
    assert "skip_resume" not in robustness


@pytest.mark.parametrize(
    "recipe_name",
    [
        "customizer_gpt_oss_full_sft.yaml",
        "customizer_gpt_oss_full_sft_chat.yaml",
        "customizer_gpt_oss_peft.yaml",
        "customizer_gpt_oss_peft_packing.yaml",
    ],
)
def test_gpt_oss_customizers_use_routed_moe_parity_profile(tmp_path, recipe_name):
    """GPT-OSS Customizer variants retain parity gates with the routed-MoE profile."""
    recipe_path = REPO_ROOT / "examples/llm_finetune/gpt_oss" / recipe_name
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": recipe_path.stem, "NEMO_CI_PATH": "/mnt/nci"}
    _run_resolver(
        ["--base", str(recipe_path), "--phase", "checkpoint_robustness", "--output", str(out)],
        env=env,
    )

    robustness = yaml.load(out.open())["ci"]["checkpoint_robustness"]
    assert robustness["parity_tolerance_profile"] == "relaxed"
    assert "skip_source_load_logit_parity" not in robustness
    assert "skip_hf_reload_logit_parity" not in robustness
    assert "skip_resume" not in robustness


@pytest.mark.parametrize(
    ("recipe_path", "expected_resume_profile"),
    [
        ("examples/llm_finetune/nemotron/customizer_nemotron_nano_full_sft.yaml", None),
        ("examples/llm_finetune/nemotron/customizer_nemotron_nano_full_sft_chat.yaml", "relaxed"),
        ("examples/llm_finetune/qwen/qwen3_moe_30b_hellaswag.yaml", None),
    ],
)
def test_additional_routed_moe_configs_enable_resume(tmp_path, recipe_path, expected_resume_profile):
    """Expanded routed-MoE coverage keeps resume active with narrowly calibrated loss drift."""
    recipe_path = REPO_ROOT / recipe_path
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": recipe_path.stem, "NEMO_CI_PATH": "/mnt/nci"}
    _run_resolver(
        ["--base", str(recipe_path), "--phase", "checkpoint_robustness", "--output", str(out)],
        env=env,
    )

    robustness = yaml.load(out.open())["ci"]["checkpoint_robustness"]
    assert "skip_resume" not in robustness
    if expected_resume_profile is None:
        assert "resume_tolerance_profile" not in robustness
    else:
        assert robustness["resume_tolerance_profile"] == expected_resume_profile
    assert "parity_tolerance_profile" not in robustness
    assert "resume_first_loss_threshold" not in robustness
    assert "resume_loss_threshold" not in robustness


def test_nemotron_nano_4b_peft_uses_cached_family_tokenizer(tmp_path):
    """The offline recipe uses one complete family tokenizer for training and parity."""
    recipe_path = REPO_ROOT / "examples/llm_finetune/nemotron/nemotron_nano_4b_squad_peft.yaml"
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": recipe_path.stem, "NEMO_CI_PATH": "/mnt/nci"}
    _run_resolver(
        ["--base", str(recipe_path), "--phase", "checkpoint_robustness", "--output", str(out)],
        env=env,
    )

    resolved = yaml.load(out.open())
    tokenizer_name = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    assert resolved["dataset"]["tokenizer"]["pretrained_model_name_or_path"] == tokenizer_name
    assert resolved["ci"]["checkpoint_robustness"]["tokenizer_name"] == tokenizer_name


def test_end_to_end_fixture_keys_not_applied_as_overrides(tmp_path):
    """Non-config fixture-arg keys in ci.checkpoint_robustness must not leak into the top-level config."""
    recipe = tmp_path / "llama_squad.yaml"
    recipe.write_text(
        "step_scheduler: {global_batch_size: 8}\n"
        "ci:\n"
        "  checkpoint_robustness:\n"
        "    skip_source_load_parity: true               # fixture arg, must NOT become top-level\n"
        "    skip_source_load_logit_parity: true         # fixture arg, must NOT become top-level\n"
        "    skip_automodel_reload_logit_parity: true    # fixture arg, must NOT become top-level\n"
        "    skip_hf_reload_logit_parity: true           # fixture arg, must NOT become top-level\n"
        "    hf_adapter_ignored_key_prefix: base_model.model.mtp.  # fixture arg, must NOT become top-level\n"
        "    capture_router_diagnostics: true           # fixture arg, must NOT become top-level\n"
        "    deterministic_algorithms: true             # fixture arg, must NOT become top-level\n"
        "    shape_diagnostic:                          # fixture arg, must NOT become top-level\n"
        "      sweep_lengths: [128, 512]\n"
        "    parity_threshold_overrides:                 # fixture arg, must NOT become top-level\n"
        "      source_load: {mean_kl: 1e-2}\n"
        "      automodel_reload: {p95_kl: 2e-2, cosine_similarity: 0.998}\n"
        "      hf_reload: {mean_kl: 3e-2}\n"
        "      cross_tp: {cosine_similarity: 0.997}\n"
        "    training_reproducibility_loss_threshold: 1e-2  # fixture arg, must NOT become top-level\n"
        "    resume_tolerance_profile: relaxed             # fixture arg, must NOT become top-level\n"
        "    resume_first_loss_threshold: 1e-6           # fixture arg, must NOT become top-level\n"
        "    parity_sequence_length: 1024                # fixture arg, must NOT become top-level\n"
        "    cross_framework_gate_sequence_length: 256   # fixture arg, must NOT become top-level\n"
        "    parity_tolerance_profile: strict            # fixture arg, must NOT become top-level\n"
        "    parity_tolerance_profile_overrides:         # fixture arg, must NOT become top-level\n"
        "      hf_reload: relaxed\n"
        "    tokenizer_name: nvidia/Test                 # fixture arg, must NOT become top-level\n"
        "    step_scheduler.max_steps: 3                # allowed scheduling override\n"
        "    hf_reference_compute_fp32: true            # fixture arg, must NOT become top-level\n"
        "    vllm_merge_lora: true                       # fixture arg, must NOT become top-level\n"
    )
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": "t1"}
    _run_resolver(["--base", str(recipe), "--phase", "checkpoint_robustness", "--output", str(out)], env=env)

    resolved = yaml.load(out.open())
    # Allowed dotted scheduling key is applied as a normal override.
    assert resolved["step_scheduler"]["max_steps"] == 3
    assert "hf_reference_compute_fp32" not in resolved
    assert "vllm_merge_lora" not in resolved
    # Fixture args stay under ci.checkpoint_robustness for the consumer (pytest) to read,
    # and do NOT pollute the top level.
    assert "parity_threshold_overrides" not in resolved
    assert "skip_source_load_parity" not in resolved
    assert "skip_source_load_logit_parity" not in resolved
    assert "skip_automodel_reload_logit_parity" not in resolved
    assert "skip_hf_reload_logit_parity" not in resolved
    assert "hf_adapter_ignored_key_prefix" not in resolved
    assert "capture_router_diagnostics" not in resolved
    assert "deterministic_algorithms" not in resolved
    assert "shape_diagnostic" not in resolved
    assert "training_reproducibility_loss_threshold" not in resolved
    assert "resume_tolerance_profile" not in resolved
    assert "resume_first_loss_threshold" not in resolved
    assert "parity_sequence_length" not in resolved
    assert "cross_framework_gate_sequence_length" not in resolved
    assert "parity_tolerance_profile" not in resolved
    assert "parity_tolerance_profile_overrides" not in resolved
    assert "tokenizer_name" not in resolved
    assert resolved["ci"]["checkpoint_robustness"]["parity_threshold_overrides"] == {
        "source_load": {"mean_kl": 1e-2},
        "automodel_reload": {"p95_kl": 2e-2, "cosine_similarity": 0.998},
        "hf_reload": {"mean_kl": 3e-2},
        "cross_tp": {"cosine_similarity": 0.997},
    }
    assert resolved["ci"]["checkpoint_robustness"]["skip_source_load_parity"] is True
    assert resolved["ci"]["checkpoint_robustness"]["skip_source_load_logit_parity"] is True
    assert resolved["ci"]["checkpoint_robustness"]["skip_automodel_reload_logit_parity"] is True
    assert resolved["ci"]["checkpoint_robustness"]["skip_hf_reload_logit_parity"] is True
    assert resolved["ci"]["checkpoint_robustness"]["hf_adapter_ignored_key_prefix"] == "base_model.model.mtp."
    assert resolved["ci"]["checkpoint_robustness"]["capture_router_diagnostics"] is True
    assert resolved["ci"]["checkpoint_robustness"]["deterministic_algorithms"] is True
    assert resolved["ci"]["checkpoint_robustness"]["shape_diagnostic"] == {
        "sweep_lengths": [128, 512],
    }
    assert resolved["ci"]["checkpoint_robustness"]["training_reproducibility_loss_threshold"] == 1e-2
    assert resolved["ci"]["checkpoint_robustness"]["resume_tolerance_profile"] == "relaxed"
    assert resolved["ci"]["checkpoint_robustness"]["resume_first_loss_threshold"] == 1e-6
    assert resolved["ci"]["checkpoint_robustness"]["parity_sequence_length"] == 1024
    assert resolved["ci"]["checkpoint_robustness"]["cross_framework_gate_sequence_length"] == 256
    assert resolved["ci"]["checkpoint_robustness"]["parity_tolerance_profile"] == "strict"
    assert resolved["ci"]["checkpoint_robustness"]["parity_tolerance_profile_overrides"] == {"hf_reload": "relaxed"}


@pytest.mark.parametrize(
    "recipe_path",
    [
        "examples/vlm_finetune/gemma4/gemma4_2b.yaml",
        "examples/vlm_finetune/gemma4/gemma4_26b_a4b_moe.yaml",
        "examples/vlm_finetune/mistral/ministral3_3b_medpix.yaml",
        "examples/vlm_finetune/mistral4/mistral4_medpix.yaml",
        "examples/vlm_finetune/qwen3/qwen3_vl_moe_30b_te_deepep.yaml",
        "examples/vlm_finetune/qwen3_5_moe/qwen3_5_35b.yaml",
    ],
)
def test_vlm_checkpoint_robustness_recipes_resolve(tmp_path, recipe_path):
    """VLM robustness opt-ins retain fixture settings and receive checkpoint phase defaults."""
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": Path(recipe_path).stem}
    _run_resolver(
        ["--base", str(REPO_ROOT / recipe_path), "--phase", "checkpoint_robustness", "--output", str(out)],
        env=env,
    )

    resolved = yaml.load(out.open())
    robustness = resolved["ci"]["checkpoint_robustness"]
    assert resolved["checkpoint"]["enabled"] is True
    assert resolved["checkpoint"]["model_save_format"] == "safetensors"
    assert resolved["checkpoint"]["save_consolidated"] is True
    assert "skip_source_load_parity" not in robustness
    assert "check_source_load_parity" not in robustness
    assert robustness["tokenizer_name"] == resolved["model"]["pretrained_model_name_or_path"]
    if Path(recipe_path).stem == "gemma4_26b_a4b_moe":
        assert resolved["distributed"]["multimodal"]["frozen_sharding"] == "replicate"
    pp_size = resolved["distributed"].get("pp_size", 1)
    pp_microbatch_size = resolved["distributed"].get("pipeline", {}).get("pp_microbatch_size", 1)
    assert resolved["step_scheduler"]["local_batch_size"] // pp_microbatch_size >= pp_size
    if "/qwen" in recipe_path or "/mistral4/" in recipe_path:
        assert robustness["hf_device_map_auto"] is True
    if "/mistral4/" in recipe_path:
        assert robustness["hf_source_post_load_dequantize"] is True
        assert robustness["hf_reference_compute_fp32"] is True
        assert "parity_tolerance_profile" not in robustness
        assert robustness["parity_tolerance_profile_overrides"] == {
            "source_load": "relaxed",
            "hf_reload": "relaxed",
        }
        for key in (
            "kl_threshold",
            "source_load_kl_threshold",
            "source_load_mean_kl_threshold",
            "source_load_cosine_threshold",
            "hf_kl_threshold",
        ):
            assert key not in robustness
    if Path(recipe_path).stem == "qwen3_vl_moe_30b_te_deepep":
        assert "resume_loss_threshold" not in robustness
        assert robustness["training_reproducibility_loss_threshold"] == 2e-2
        for key in (
            "hf_kl_threshold",
            "source_load_kl_threshold",
            "source_load_mean_kl_threshold",
            "source_load_cosine_threshold",
        ):
            assert key not in robustness
    if Path(recipe_path).stem == "qwen3_5_35b":
        assert robustness["experts_implementation"] == "grouped_mm"
        for key in (
            "hf_keep_in_fp32_modules",
            "resume_loss_threshold",
            "hf_kl_threshold",
            "source_load_cosine_threshold",
            "source_load_kl_threshold",
            "source_load_mean_kl_threshold",
        ):
            assert key not in robustness
        assert resolved["loss_fn"]["_target_"] == ("nemo_automodel.components.loss.chunked_ce.ChunkedCrossEntropy")
        assert resolved["model"]["backend"]["experts"] == "torch_mm"
        assert resolved["step_scheduler"]["global_batch_size"] == 16
        assert resolved["step_scheduler"]["local_batch_size"] == 1
    assert "known_issue_id" not in resolved["ci"]
    assert "allow_failure" not in resolved["ci"]
    assert "check_source_load_parity" not in resolved
    assert "hf_device_map_auto" not in resolved
    assert "hf_source_post_load_dequantize" not in resolved
    assert "tokenizer_name" not in resolved


def test_retrieval_checkpoint_robustness_retains_calibrated_resume_threshold(tmp_path):
    """Retrieval robustness keeps its shared-trajectory and independent-run envelopes distinct."""
    recipe_path = "examples/retrieval/bi_encoder/nemotron_vl_1b/nemotron_vl_1b_example.yaml"
    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": Path(recipe_path).stem}
    _run_resolver(
        ["--base", str(REPO_ROOT / recipe_path), "--phase", "checkpoint_robustness", "--output", str(out)],
        env=env,
    )

    robustness = yaml.load(out.open())["ci"]["checkpoint_robustness"]
    assert robustness["parity_tolerance_profile"] == "standard"
    for removed_key in ("check_hf_reload", "check_resume", "cosine_threshold", "hf_cosine_threshold"):
        assert removed_key not in robustness
    assert robustness["resume_loss_threshold"] == 5e-2
    assert robustness["training_reproducibility_loss_threshold"] == 5e-2


@pytest.mark.parametrize(
    "recipe_path",
    [
        "examples/long_context_validation/gemma4_31B/gemma4_31b_base_coderforge_cp8_64k_1e5_800steps.yaml",
        "examples/vlm_finetune/gemma4/gemma4_31b_tulu3_text_cp8_16k.yaml",
        "examples/vlm_finetune/gemma4/gemma4_e4b_tulu3_text_cp16_64k.yaml",
        "examples/vlm_finetune/gemma4_joint_drafter/gemma4_4b_joint_drafter_tulu_magicoder_mix.yaml",
        "examples/vlm_finetune/gemma4_joint_drafter/gemma4_31b_joint_drafter_tulu_magicoder_mix.yaml",
    ],
)
def test_rank_uniform_text_only_vlm_recipes_opt_into_per_layer(recipe_path):
    """Text-only recipes may retain the faster legacy sharding when every rank skips the frozen tower."""
    resolved = yaml.load((REPO_ROOT / recipe_path).read_text())

    assert resolved["freeze_config"]["freeze_vision_tower"] is True
    assert resolved["distributed"]["multimodal"]["frozen_sharding"] == "per_layer"


def test_end_to_end_dry_run_does_not_write(tmp_path, synthetic_recipe):
    out = tmp_path / "should_not_exist.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": "t1"}
    result = _run_resolver(["--base", str(synthetic_recipe), "--phase", "nightly", "--dry-run"], env=env)

    assert not out.exists()
    assert "Resolution stack" in result.stdout
    assert "[phase_defaults]" in result.stdout
    assert "[recipe.ci.nightly]" in result.stdout
    assert "[env]" in result.stdout
    assert "[computed]" in result.stdout
    # Resolved YAML body included
    resolved = yaml.load(io.StringIO(result.stdout.split("--- resolved config ---", 1)[1]))
    assert resolved["step_scheduler"]["max_steps"] == 7


_LIGHTNING_CP8_RECIPE = (
    REPO_ROOT / "examples/llm_finetune/nemotron/nemotron_nano_v3_5_lightning_tulu3_packed_cp8_64k.yaml"
)


def test_lightning_cp8_release_warmup_is_shorter_than_decay(tmp_path: Path) -> None:
    """The two-step release smoke run builds a scheduler whose warmup is shorter than its decay."""
    import torch

    from nemo_automodel.components.optim.optimizer import LRSchedulerConfig

    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": "lightning_cp8", "MAX_STEPS": "2"}
    _run_resolver(["--base", str(_LIGHTNING_CP8_RECIPE), "--phase", "release", "--output", str(out)], env=env)

    resolved = yaml.load(out)
    max_steps = resolved["step_scheduler"]["max_steps"]
    lr_cfg = resolved["lr_scheduler"]
    assert max_steps == 2
    assert lr_cfg["lr_warmup_steps"] == 1

    step_scheduler = type("StepScheduler", (), {"epoch_len": None, "num_epochs": 1, "max_steps": max_steps})()
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.01)
    scheduler = LRSchedulerConfig(lr_warmup_steps=lr_cfg["lr_warmup_steps"]).build(optimizer, step_scheduler)[0]
    assert scheduler.lr_warmup_steps < scheduler.lr_decay_steps == 2


def test_lightning_cp8_nonrelease_keeps_default_warmup(tmp_path: Path) -> None:
    """Only the release phase shortens warmup; the recipe and other phases keep 10 warmup steps over 100 steps."""
    base = yaml.load(_LIGHTNING_CP8_RECIPE)
    assert base["step_scheduler"]["max_steps"] == 100
    assert base["lr_scheduler"]["lr_warmup_steps"] == 10

    out = tmp_path / "resolved.yaml"
    env = {"PIPELINE_DIR": str(tmp_path), "TEST_NAME": "lightning_cp8"}
    _run_resolver(["--base", str(_LIGHTNING_CP8_RECIPE), "--phase", "nightly", "--output", str(out)], env=env)
    assert yaml.load(out)["lr_scheduler"]["lr_warmup_steps"] == 10
