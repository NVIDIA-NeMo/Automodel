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

"""Tests for .github/scripts/recipe-yaml-only.sh and the pre-flight that runs it.

Each test builds a real origin repository with a target branch and a
``pull-request/<N>`` mirror, clones it with full history like the pre-flight
job, and runs the script. ``gh`` is replaced by a stub that answers the PR's
target branch.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / ".github/scripts/recipe-yaml-only.sh"
WORKFLOWS = ROOT / ".github/workflows"
PR = 7
MIRROR = f"refs/heads/pull-request/{PR}"
BASE_FILES = {
    "nemo_automodel/model.py": "x = 1\n",
    "examples/llm/recipe.yaml": "lr: 1\n",
    "examples/llm/train.py": "y = 1\n",
    "tests/ci_tests/configs/nightly.yaml": "recipes: []\n",
}

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="requires git")


def _git(cwd: Path, *args: str) -> str:
    # Ignore the developer's own hooks, which may reject the unusual file names committed here.
    identity = ["-c", "user.name=ci", "-c", "user.email=ci@example.com"]
    return subprocess.run(
        ["git", *identity, "-c", "init.defaultBranch=main", "-c", "core.hooksPath=/dev/null", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit(work: Path, files: dict[str, str | None]) -> str:
    """Commit ``files`` (path -> content, or None to delete) and return the new commit."""
    for path, text in files.items():
        if text is None:
            (work / path).unlink()
        else:
            (work / path).parent.mkdir(parents=True, exist_ok=True)
            (work / path).write_text(text)
    _git(work, "add", "-A")
    _git(work, "commit", "-q", "--allow-empty", "-m", "change")
    return _git(work, "rev-parse", "HEAD")


@pytest.fixture
def work(tmp_path: Path) -> Path:
    """A work tree on the fork point, whose origin has that commit as ``main``."""
    origin = tmp_path / "origin.git"
    work = tmp_path / "work"
    _git(tmp_path, "init", "-q", "--bare", str(origin))
    _git(tmp_path, "init", "-q", str(work))
    _git(work, "remote", "add", "origin", origin.as_uri())
    _commit(work, BASE_FILES)
    _git(work, "push", "-q", "origin", "HEAD:refs/heads/main")
    return work


def _classify(tmp_path: Path, work: Path, head: str, *, target: str = "main", ref: str = MIRROR) -> tuple[str, str]:
    """Mirror ``head`` as the PR, run the script, and return its answer and log."""
    _git(work, "push", "-q", "-f", "origin", f"{head}:{MIRROR}")
    runner = tmp_path / "runner"
    _git(tmp_path, "clone", "-q", "--branch", f"pull-request/{PR}", (tmp_path / "origin.git").as_uri(), str(runner))

    fake = tmp_path / "fake_gh"
    fake.mkdir()
    gh = fake / "gh"
    gh.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$FAKE_GH_DIR/calls"\nprintf "%s\\n" "$FAKE_TARGET"\n')
    gh.chmod(0o755)
    output = tmp_path / "output"
    env = {
        **os.environ,
        "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}",
        "FAKE_GH_DIR": str(fake),
        "FAKE_TARGET": target,
        "GITHUB_OUTPUT": str(output),
        "GITHUB_REF": ref,
        "GITHUB_SHA": head,
        "GITHUB_REPOSITORY": "NVIDIA-NeMo/Automodel",
    }
    proc = subprocess.run(["bash", str(SCRIPT)], cwd=runner, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    calls = fake / "calls"
    if ref == MIRROR:
        assert calls.read_text().splitlines() == [f"api repos/NVIDIA-NeMo/Automodel/pulls/{PR} --jq .base.ref"]
    else:
        assert not calls.exists()
    (line,) = output.read_text().splitlines()
    key, _, value = line.partition("=")
    assert key == "recipe_yaml_only"
    return value, proc.stdout


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        pytest.param({"examples/llm/recipe.yaml": "lr: 2\n"}, "true", id="edit-recipe"),
        pytest.param({"examples/vlm/new/recipe.yml": "lr: 1\n"}, "true", id="add-yml-recipe"),
        pytest.param({"examples/llm/recipe.yaml": None}, "true", id="delete-recipe"),
        pytest.param(
            {"examples/llm/recipe.yaml": "lr: 2\n", "nemo_automodel/model.py": "x = 2\n"}, "false", id="recipe-and-code"
        ),
        pytest.param(
            {"examples/llm/recipe.yaml": "lr: 2\n", "nemo_automodel/model.py": None},
            "false",
            id="recipe-and-deleted-code",
        ),
        pytest.param({"examples/llm/train.py": "y = 2\n"}, "false", id="python-under-examples"),
        pytest.param({"tests/ci_tests/configs/nightly.yaml": "recipes: [a]\n"}, "false", id="yaml-outside-examples"),
        pytest.param({"examples/llm/recipe.yaml.py": "z = 1\n"}, "false", id="yaml-in-the-middle-of-the-name"),
        pytest.param({"examples/llm/evil.py\nexamples/llm/recipe.yaml": "z = 1\n"}, "false", id="newline-in-name"),
        pytest.param({}, "false", id="no-changes"),
    ],
)
def test_only_recipe_yaml_changes_skip_code_ci(
    tmp_path: Path, work: Path, files: dict[str, str | None], expected: str
) -> None:
    answer, _ = _classify(tmp_path, work, _commit(work, files))

    assert answer == expected


def test_code_moved_into_a_recipe_path_is_a_code_change(tmp_path: Path, work: Path) -> None:
    """Git reports this move as a rename to the YAML path; the removed module must still count."""
    _git(work, "mv", "nemo_automodel/model.py", "examples/llm/model.yaml")
    head = _commit(work, {})
    assert _git(work, "diff", "--name-only", "HEAD~1", "HEAD") == "examples/llm/model.yaml"

    answer, log = _classify(tmp_path, work, head)

    assert answer == "false"
    assert "- nemo_automodel/model.py" in log


def test_changes_that_landed_on_the_target_branch_are_not_the_prs(tmp_path: Path, work: Path) -> None:
    """Code merged to main after the PR branched must not turn a recipe PR into a code PR."""
    fork_point = _git(work, "rev-parse", "HEAD")
    head = _commit(work, {"examples/llm/recipe.yaml": "lr: 2\n"})
    _git(work, "checkout", "-q", "--detach", fork_point)
    _commit(work, {"nemo_automodel/model.py": "x = 2\n"})
    _git(work, "push", "-q", "origin", "HEAD:refs/heads/main")

    answer, _ = _classify(tmp_path, work, head)

    assert answer == "true"


@pytest.mark.parametrize(
    ("target", "expected"),
    [("r0.8.0", "true"), ("pull-request/3", "false"), ("r0.8.0-changelog", "false")],
)
def test_only_main_and_release_branches_are_trusted_bases(
    tmp_path: Path, work: Path, target: str, expected: str
) -> None:
    """A recipe edit stacked on an unreviewed branch still carries that branch's code."""
    base = _commit(work, {"nemo_automodel/model.py": "x = 2\n"})
    _git(work, "push", "-q", "origin", f"{base}:refs/heads/{target}")
    head = _commit(work, {"examples/llm/recipe.yaml": "lr: 2\n"})

    answer, _ = _classify(tmp_path, work, head, target=target)

    assert answer == expected


@pytest.mark.parametrize("ref", ["refs/heads/main", "refs/heads/deploy-release/abc", "refs/heads/pull-request/7x"])
def test_only_pr_mirrors_are_classified(tmp_path: Path, work: Path, ref: str) -> None:
    """Pushes to main, schedules, and deployments always run code CI, without a PR lookup."""
    answer, _ = _classify(tmp_path, work, _commit(work, {"examples/llm/recipe.yaml": "lr: 2\n"}), ref=ref)

    assert answer == "false"


def test_recipe_checks_run_for_every_pr_that_skips_code_ci() -> None:
    """A recipe-only PR skips code CI, so the recipe checks must cover the same paths on every target branch."""
    workflow = yaml.safe_load((WORKFLOWS / "validate-recipe-configs.yml").read_text())
    # PyYAML reads the bare `on` key as a boolean. Only `paths` may narrow the trigger.
    (paths,) = workflow[True]["pull_request"].values()
    assert {"examples/**/*.yaml", "examples/**/*.yml"} <= set(paths)
    (job,) = workflow["jobs"].values()
    assert "if" not in job
    assert "needs" not in job
    commands = [step["run"] for step in job["steps"] if "run" in step and "if" not in step]
    assert any("tools/recipes/check_recipes.py" in command for command in commands)


def test_every_docs_only_consumer_gets_the_widened_answer() -> None:
    """A workflow that skips code CI on ``docs_only`` must take it from the pre-flight that checks recipe YAML."""
    wrapper = yaml.safe_load((WORKFLOWS / "_pre-flight.yml").read_text())
    # PyYAML reads the bare `on` key as a boolean.
    docs_only = wrapper[True]["workflow_call"]["outputs"]["docs_only"]["value"]
    assert docs_only == (
        "${{ jobs.template.outputs.docs_only == 'true' || jobs.recipe-yaml-only.outputs.main == 'true' }}"
    )
    job = wrapper["jobs"]["recipe-yaml-only"]
    assert job["outputs"]["main"] == "${{ steps.classify.outputs.recipe_yaml_only }}"
    checkout, classify = job["steps"]
    assert checkout["with"]["fetch-depth"] == 0
    assert classify["id"] == "classify"
    assert classify["run"] == "bash .github/scripts/recipe-yaml-only.sh"

    consumers = [
        file.name for file in WORKFLOWS.glob("*.y*ml") if "needs.pre-flight.outputs.docs_only" in file.read_text()
    ]
    assert sorted(consumers) == ["cicd-main.yml", "copyright-check.yml", "install-test.yml", "release.yml"]
    for name in consumers:
        workflow = yaml.safe_load((WORKFLOWS / name).read_text())
        assert workflow["jobs"]["pre-flight"]["uses"] == "./.github/workflows/_pre-flight.yml", name
