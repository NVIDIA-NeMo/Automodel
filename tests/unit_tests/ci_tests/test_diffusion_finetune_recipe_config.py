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

"""Exercise the Bash recipe dispatcher and launcher command boundary.

Regression failures: the single-GPU LoRA recipe inherits the full-training
pixel budget; its configured process count is ignored by training or cache
preparation; an unset/empty process override changes existing full-training
defaults; a scheduled FLUX.3, HunyuanImage-3.0 or Qwen-Image-2.1 recipe has no
launcher case, or prepares its cache without the checkpoint, prompt limit, or
resolution its encoder and dataloader require; a FLUX.3 full fine-tune saves a
checkpoint that the inference step cannot reload; a multi-node job sizes its
data-parallel group to one node, has its nodes write the same cache files, or
samples on every node; or sampling starts fewer ranks than the generate config
shards the transformer over. The launcher tests record their actual uv
arguments, and the uv stub stands in for training and sampling.
"""

import os
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

from nemo_automodel.components.datasets.diffusion.multi_tier_bucketing import MultiTierBucketCalculator
from nemo_automodel.components.models.flux3.text_encoding import MAX_SEQUENCE_LENGTH

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_SCRIPT = REPO_ROOT / "tests/ci_tests/scripts/diffusion_finetune_recipe_config.sh"
LAUNCHER_SCRIPT = REPO_ROOT / "tests/ci_tests/scripts/diffusion_finetune_launcher.sh"
PREPROCESS_MODULE = "tools.diffusion.preprocessing_multiprocess"
TRAIN_SCRIPT = "examples/diffusion/finetune/finetune.py"
GENERATE_SCRIPT = "examples/diffusion/generate/generate.py"
TEST_NAME = "diffusion-launcher"


def resolve_recipe(recipe_name: str) -> subprocess.CompletedProcess[str]:
    command = """
source "$1"
configure_diffusion_finetune_recipe "$2" || exit $?
printf '%s|%s|%s|%s|%s|%s' \
    "$MEDIA_TYPE" "$PROCESSOR" "$GENERATE_CONFIG" "$MODEL_NAME" \
    "${INFER_NUM_FRAMES:-}" "$PREPROCESS_EXTRA_ARGS"
"""
    return subprocess.run(
        ["bash", "-c", command, "bash", str(CONFIG_SCRIPT), recipe_name],
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("recipe_name", ["ltx2_3_t2v_flow", "ltx2_3_t2v_flow_lora"])
def test_ltx2_recipe_configuration(recipe_name: str) -> None:
    result = resolve_recipe(recipe_name)

    assert result.returncode == 0, result.stderr
    assert result.stdout == (
        "video|ltx2|examples/diffusion/generate/configs/generate_ltx2.yaml|"
        "diffusers/LTX-2.3-Diffusers|9|--num_frames 9 --output_format pt"
    )


@pytest.mark.parametrize(
    ("recipe_name", "expected_prefix"),
    [
        (
            "wan2_1_t2v_flow",
            "video|wan|examples/diffusion/generate/configs/generate_wan.yaml|"
            "Wan-AI/Wan2.1-T2V-14B-Diffusers|9|--target_frames 9",
        ),
        ("hunyuan_t2v_flow", "video|hunyuan|examples/diffusion/generate/configs/generate_hunyuan.yaml|"),
        ("flux_t2i_flow", "image|flux|examples/diffusion/generate/configs/generate_flux.yaml|"),
        (
            "qwen_image_t2i_flow",
            "image|qwen_image|examples/diffusion/generate/configs/generate_qwen_image.yaml|",
        ),
    ],
)
def test_existing_recipe_configuration_is_preserved(recipe_name: str, expected_prefix: str) -> None:
    result = resolve_recipe(recipe_name)

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith(expected_prefix)


def test_unknown_diffusion_recipe_is_rejected() -> None:
    result = resolve_recipe("unknown_t2v_flow")

    assert result.returncode == 1
    assert "Unknown recipe 'unknown_t2v_flow'" in result.stderr


@pytest.mark.parametrize(
    ("recipe_name", "resolution_option", "resolution_value"),
    [
        ("qwen_image_edit_2511_flow", "--max_pixels", "1048576"),
        ("qwen_image_edit_2511_flow_lora", "--resolution_preset", "256p"),
    ],
)
def test_qwen_edit_cache_matches_recipe_resolution(
    recipe_name: str, resolution_option: str, resolution_value: str
) -> None:
    result = resolve_recipe(recipe_name)

    assert result.returncode == 0, result.stderr
    media_type, processor, _, model_name, _, preprocess = result.stdout.split("|")
    assert (media_type, processor, model_name) == (
        "image_edit",
        "qwen_image_edit",
        "Qwen/Qwen-Image-Edit-2511",
    )
    args = shlex.split(preprocess)
    assert args[args.index("--dataset_name") + 1] == "osunlp/MagicBrush"
    assert resolution_option in args, f"wrong cache resolution: {args}"
    assert args[args.index(resolution_option) + 1] == resolution_value
    other_option = "--max_pixels" if resolution_option == "--resolution_preset" else "--resolution_preset"
    assert other_option not in args, "resolution options are mutually exclusive"


def run_launcher(
    tmp_path: Path,
    recipe_name: str,
    strategy: str,
    *,
    process_override: str | None = None,
    node_id: int = 0,
    node_count: int = 1,
    through_inference: bool = False,
) -> list[list[str]]:
    """Run the real launcher with only the container mount and uv boundary replaced.

    The uv stub records its arguments. By default it fails the training call,
    so the launcher stops before training. With ``through_inference`` the
    training call writes a checkpoint step directory and the sampling call
    writes a sample image, so the launcher runs to completion.

    Args:
        tmp_path: Directory standing in for the /opt/Automodel checkout; the
            pipeline directory is ``tmp_path / "pipeline"``. Calls for several
            nodes of one job share it.
        recipe_name: Recipe stem under examples/diffusion/finetune.
        strategy: Top-level distributed section ("fsdp" or "ddp") of the fixture recipe.
        process_override: CONFIG_NPROC_PER_NODE value; None leaves it unset.
        node_id: SLURM_NODEID of the node this call stands for.
        node_count: TEST_NODE_COUNT of the job.
        through_inference: Run training and sampling instead of stopping at training.

    Returns:
        The argument vector of every uv call, in call order.
    """
    config_path = Path("examples/diffusion/finetune") / f"{recipe_name}.yaml"
    fixture_config = tmp_path / config_path
    fixture_config.parent.mkdir(parents=True, exist_ok=True)
    fixture_config.write_text(f"{strategy}: {{}}\n")
    trace = tmp_path / f"uv-arguments-node{node_id}.bin"
    command = r"""
cd() {
    if [[ "$1" == /opt/Automodel ]]; then
        builtin cd "$CI_TEST_REPO"
    else
        builtin cd "$@"
    fi
}
grep() {
    local args=("$@")
    local index
    for index in "${!args[@]}"; do
        args[$index]="${args[$index]/#\/opt\/Automodel/$CI_TEST_REPO}"
    done
    command grep "${args[@]}"
}
uv() {
    printf '%s\0' "$@" >> "$CI_TEST_TRACE"
    printf '\n' >> "$CI_TEST_TRACE"
    case " $* " in
        *" examples/diffusion/finetune/finetune.py "*)
            [[ -n "$CI_TEST_THROUGH_INFERENCE" ]] || return 73
            mkdir -p "$PIPELINE_DIR/$TEST_NAME/checkpoint/epoch_0_step_100/model"
            ;;
        *" examples/diffusion/generate/generate.py "*)
            mkdir -p "$PIPELINE_DIR/$TEST_NAME/inference_output"
            : > "$PIPELINE_DIR/$TEST_NAME/inference_output/sample_0.png"
            ;;
    esac
}
source "$1"
"""
    env = {
        **os.environ,
        "CI_TEST_REPO": str(tmp_path),
        "CI_TEST_TRACE": str(trace),
        "CI_TEST_THROUGH_INFERENCE": "1" if through_inference else "",
        "CONFIG_PATH": str(config_path),
        "NPROC_PER_NODE": "8",
        "TEST_NODE_COUNT": str(node_count),
        "SLURM_NODEID": str(node_id),
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29500",
        "SLURM_JOB_ID": "test",
        "PIPELINE_DIR": str(tmp_path / "pipeline"),
        "TEST_NAME": TEST_NAME,
    }
    env.pop("CONFIG_NPROC_PER_NODE", None)
    if process_override is not None:
        env["CONFIG_NPROC_PER_NODE"] = process_override
    result = subprocess.run(
        ["bash", "-c", command, "bash", str(LAUNCHER_SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert result.returncode == (0 if through_inference else 73), result.stdout + result.stderr
    # Each call is its NUL-terminated arguments plus a newline; arguments may contain newlines.
    return [call.split("\0") for call in trace.read_text().split("\0\n") if call]


@pytest.mark.parametrize(
    ("recipe_name", "process_override", "expected_processes", "strategy"),
    [
        ("qwen_image_edit_2511_flow", None, 8, "fsdp"),
        ("qwen_image_edit_2511_flow", "", 8, "fsdp"),
        ("qwen_image_edit_2511_flow_lora", "1", 1, "ddp"),
    ],
)
def test_diffusion_launcher_uses_recipe_process_count(
    tmp_path: Path, recipe_name: str, process_override: str | None, expected_processes: int, strategy: str
) -> None:
    calls = run_launcher(tmp_path, recipe_name, strategy, process_override=process_override)
    train_args = next(args for args in calls if "torchrun" in args)
    assert f"--nproc-per-node={expected_processes}" in train_args
    preprocess_args = next(args for args in calls if PREPROCESS_MODULE in args)
    assert "--num_gpus" in preprocess_args, "cache preparation must respect the configured GPU count"
    assert preprocess_args[preprocess_args.index("--num_gpus") + 1] == str(expected_processes)
    if strategy == "ddp":
        assert "--fsdp.dp_size" not in train_args
    else:
        assert train_args[train_args.index("--fsdp.dp_size") + 1] == str(expected_processes)


def option_values(args: list[str], option: str) -> list[str]:
    """Return the value after every occurrence of ``option`` in an argument vector."""
    return [args[index + 1] for index, arg in enumerate(args) if arg == option]


def recipe_checkpoint_and_pixels(recipe_name: str) -> tuple[str, int]:
    """Return a diffusion recipe's checkpoint id and its dataloader's base pixel count."""
    recipe = yaml.safe_load((REPO_ROOT / "examples/diffusion/finetune" / f"{recipe_name}.yaml").read_text())
    height, width = recipe["data"]["dataloader"]["base_resolution"]
    return recipe["model"]["pretrained_model_name_or_path"], height * width


@pytest.mark.parametrize(
    ("recipe_name", "media_type", "processor"),
    [
        ("flux3_t2i_flow", "image", "flux3"),
        ("flux3_t2i_flow_lora", "image", "flux3"),
        ("flux3_i2i_flow", "image_edit", "flux3_image_edit"),
        ("hunyuan_image3_t2i_flow", "image", "hunyuan_image3"),
        ("hunyuan_image3_t2i_flow_lora", "image", "hunyuan_image3"),
        ("qwen_image_21_t2i_flow", "image", "qwen_image_21"),
        ("qwen_image_21_t2i_flow_lora", "image", "qwen_image_21"),
    ],
)
def test_image_recipes_resolve_to_recipe_checkpoint(recipe_name: str, media_type: str, processor: str) -> None:
    result = resolve_recipe(recipe_name)

    assert result.returncode == 0, result.stderr
    resolved_media, resolved_processor, generate_config, model_name, _, _ = result.stdout.split("|")
    assert (resolved_media, resolved_processor) == (media_type, processor)
    assert model_name == recipe_checkpoint_and_pixels(recipe_name)[0]
    generate = yaml.safe_load((REPO_ROOT / generate_config).read_text())
    assert generate["model"]["pretrained_model_name_or_path"] == model_name


@pytest.mark.parametrize(
    ("recipe_name", "strategy"),
    [
        ("flux3_t2i_flow", "fsdp"),
        ("flux3_t2i_flow_lora", "fsdp"),
        ("hunyuan_image3_t2i_flow", "fsdp"),
        ("hunyuan_image3_t2i_flow_lora", "fsdp"),
        ("qwen_image_21_t2i_flow", "fsdp"),
        ("qwen_image_21_t2i_flow_lora", "ddp"),
    ],
)
def test_t2i_cache_names_checkpoint_at_recipe_resolution(tmp_path: Path, recipe_name: str, strategy: str) -> None:
    model_name, recipe_pixels = recipe_checkpoint_and_pixels(recipe_name)

    calls = run_launcher(tmp_path, recipe_name, strategy)

    preprocess_args = next(args for args in calls if PREPROCESS_MODULE in args)
    assert preprocess_args[preprocess_args.index(PREPROCESS_MODULE) + 1] == "image"
    # The cache must come from the checkpoint the recipe trains (the flux3
    # processor has no default checkpoint to fall back on).
    assert option_values(preprocess_args, "--model_name") == [model_name]
    (preset,) = option_values(preprocess_args, "--resolution_preset")
    assert MultiTierBucketCalculator.RESOLUTION_PRESETS[preset] == recipe_pixels


def test_flux3_edit_cache_matches_encoder_contract(tmp_path: Path) -> None:
    model_name, recipe_pixels = recipe_checkpoint_and_pixels("flux3_i2i_flow")

    calls = run_launcher(tmp_path, "flux3_i2i_flow", "fsdp")

    preprocess_args = next(args for args in calls if PREPROCESS_MODULE in args)
    assert preprocess_args[preprocess_args.index(PREPROCESS_MODULE) + 1] == "image-edit"
    assert option_values(preprocess_args, "--model_name") == [model_name]
    assert option_values(preprocess_args, "--max_pixels") == [str(recipe_pixels)]
    # The encoder rejects any other prompt limit and any role besides target and context.
    assert option_values(preprocess_args, "--max_sequence_length") == [str(MAX_SEQUENCE_LENGTH)]
    roles = {mapping.split("=", 1)[0] for mapping in option_values(preprocess_args, "--dataset_media_mapping")}
    assert roles == {"target", "context"}


@pytest.mark.parametrize("recipe_name", ["flux3_t2i_flow", "flux3_i2i_flow"])
def test_flux3_full_finetune_saves_diffusers_index(recipe_name: str) -> None:
    # The inference step reloads the consolidated checkpoint with the diffusers
    # transformer's from_pretrained, which finds sharded weights only through the
    # diffusers index name; without the flag the index keeps the transformers name.
    recipe = yaml.safe_load((REPO_ROOT / "examples/diffusion/finetune" / f"{recipe_name}.yaml").read_text())
    assert recipe["checkpoint"]["diffusers_compatible"] is True


def sampling_calls(calls: list[list[str]]) -> list[list[str]]:
    """Return the uv calls that run the generate script."""
    return [args for args in calls if GENERATE_SCRIPT in args]


def test_multi_node_job_prepares_data_per_node_and_samples_once(tmp_path: Path) -> None:
    # hunyuan_image3_t2i_flow trains on 4 nodes of 8 GPUs, and Slurm runs the launcher on every node.
    node_count = 4
    pipeline_dir = tmp_path / "pipeline" / TEST_NAME

    calls_by_node = [
        run_launcher(
            tmp_path, "hunyuan_image3_t2i_flow", "fsdp", node_id=node_id, node_count=node_count, through_inference=True
        )
        for node_id in (0, 1)
    ]

    for node_id, calls in enumerate(calls_by_node):
        node_data = pipeline_dir / "data" / f"node{node_id}"
        preprocess_args = next(args for args in calls if PREPROCESS_MODULE in args)
        assert option_values(preprocess_args, "--image_dir") == [str(node_data / "raw")]
        assert option_values(preprocess_args, "--output_dir") == [str(node_data / "cache")]
        train_args = next(args for args in calls if TRAIN_SCRIPT in args)
        assert f"--nnodes={node_count}" in train_args
        assert option_values(train_args, "--data.dataloader.cache_dir") == [str(node_data / "cache")]
        # One data-parallel group spans the ranks of all nodes, which share the checkpoint.
        assert option_values(train_args, "--fsdp.dp_size") == [str(8 * node_count)]
        assert option_values(train_args, "--checkpoint.checkpoint_dir") == [str(pipeline_dir / "checkpoint")]
    node_zero, node_one = calls_by_node
    assert len(sampling_calls(node_zero)) == 1
    assert sampling_calls(node_one) == []


@pytest.mark.parametrize(
    ("recipe_name", "node_count"),
    [("hunyuan_image3_t2i_flow", 4), ("hunyuan_image3_t2i_flow_lora", 1)],
)
def test_hunyuan_image3_samples_with_a_process_per_rank(tmp_path: Path, recipe_name: str, node_count: int) -> None:
    # The generate config shards the 80B MoE over its expert-parallel ranks, as training does.
    generate = yaml.safe_load(
        (REPO_ROOT / "examples/diffusion/generate/configs/generate_hunyuan_image3.yaml").read_text()
    )
    ranks = generate["distributed"]["parallelism"]["ep_size"]

    calls = run_launcher(tmp_path, recipe_name, "fsdp", node_count=node_count, through_inference=True)

    (sample_args,) = sampling_calls(calls)
    runner = sample_args[: sample_args.index(GENERATE_SCRIPT)]
    assert runner[-3:] == ["torchrun", "--standalone", f"--nproc-per-node={ranks}"]


def test_unsharded_generate_config_samples_in_one_process(tmp_path: Path) -> None:
    calls = run_launcher(tmp_path, "qwen_image_21_t2i_flow_lora", "ddp", through_inference=True)

    (sample_args,) = sampling_calls(calls)
    runner = sample_args[: sample_args.index(GENERATE_SCRIPT)]
    assert runner[-1] == "python"
    assert "torchrun" not in runner
