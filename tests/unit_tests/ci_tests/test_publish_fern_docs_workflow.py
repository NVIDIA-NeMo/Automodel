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

"""Exercise the docs tag guard of the Fern publish workflow without network access."""

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[3] / ".github/workflows/publish-fern-docs.yml"
JOB = yaml.safe_load(WORKFLOW.read_text())["jobs"]["publish"]
STEPS = JOB["steps"]
GUARD = next(step for step in STEPS if step.get("id") == "tag")
REPOSITORY = "example/repo"
TAG = "refs/tags/docs/v1.2.0"
TAG_SHA = "a" * 40
MAIN_SHA = "b" * 40
RELEASE_SHA = "c" * 40
OTHER_SHA = "d" * 40
GH_FIXTURE = """
gh() {
    [[ $1 == api ]] || return 1
    shift
    [[ $1 == --paginate ]] && shift
    local key="REPLY_${1//[^A-Za-z0-9]/_}"
    local status="STATUS_${1//[^A-Za-z0-9]/_}"
    [[ -v $key ]] || { echo "gh: Not Found for $1 (HTTP 404)" >&2; return 1; }
    printf '%s\\n' "${!key}"
    [[ ${!status:-0} == 0 ]] || { echo "gh: No commit found for $1 (HTTP 422)" >&2; return 1; }
}
"""


def _reply_name(endpoint: str, prefix: str = "REPLY") -> str:
    """Return the environment variable that holds the fixture's reply for an endpoint."""
    return f"{prefix}_{re.sub(r'[^A-Za-z0-9]', '_', endpoint)}"


def _run_guard(
    tmp_path: Path, tag: str, replies: dict[str, str], failures: tuple[str, ...] = ()
) -> tuple[subprocess.CompletedProcess[str], str]:
    """Run the guard step against canned ``gh api`` replies, as Actions runs a bash step."""
    output = tmp_path / "output"
    output.touch()
    env = dict(os.environ, GITHUB_REPOSITORY=REPOSITORY, GITHUB_OUTPUT=str(output), TAG=tag)
    for endpoint, reply in replies.items():
        env[_reply_name(f"repos/{REPOSITORY}/{endpoint}")] = reply
    for endpoint in failures:
        env[_reply_name(f"repos/{REPOSITORY}/{endpoint}", "STATUS")] = "1"
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail"],
        input=GH_FIXTURE + GUARD["run"],
        text=True,
        env=env,
        capture_output=True,
    )
    return result, output.read_text()


def _replies(
    main: str = "diverged",
    release: str = "diverged",
    other: str = "diverged",
    other_name: str = "nemo-rl-bump-x",
    release_name: str = "r0.8.0",
    main_protected: bool = True,
) -> dict[str, str]:
    """Build replies for a tag commit compared with main, one release branch and one other protected branch."""
    protected = [f"{release_name} {RELEASE_SHA}", f"{other_name} {OTHER_SHA}"]
    if main_protected:
        protected.insert(0, f"main {MAIN_SHA}")
    return {
        f"commits/{TAG}": TAG_SHA,
        "branches/main": MAIN_SHA if main_protected else "",
        "branches?protected=true": "\n".join(protected),
        f"compare/{TAG_SHA}...{MAIN_SHA}": main,
        f"compare/{TAG_SHA}...{RELEASE_SHA}": release,
        f"compare/{TAG_SHA}...{OTHER_SHA}": other,
    }


@pytest.mark.parametrize(
    ("replies", "accepts"),
    [
        (_replies(main="identical"), True),
        (_replies(main="ahead"), True),
        (_replies(release="ahead"), True),
        (_replies(release="ahead", release_name="r0.10.0"), True),
        (_replies(release="identical", main_protected=False), True),
        (_replies(main="behind", release="diverged"), False),
        (_replies(), False),
        ({f"commits/{TAG}": TAG_SHA, "branches/main": MAIN_SHA}, False),
    ],
)
def test_docs_tag_publishes_only_commits_on_main_or_release_branches(
    tmp_path: Path, replies: dict[str, str], accepts: bool
) -> None:
    """A docs tag publishes its commit only when protected main or a protected release branch contains it."""
    result, output = _run_guard(tmp_path, TAG, replies)
    assert (result.returncode == 0) == accepts, result.stdout + result.stderr
    assert output == (f"sha={TAG_SHA}\n" if accepts else "")


@pytest.mark.parametrize("other_name", ["nemo-rl-bump-x", "deploy-release/x", "fake-release/x", "r0.8.0-preview"])
def test_docs_tag_refuses_commits_only_on_other_protected_branches(tmp_path: Path, other_name: str) -> None:
    """A protected automation branch is no release branch, even when it holds the tag commit."""
    result, output = _run_guard(tmp_path, TAG, _replies(other="identical", other_name=other_name))
    assert result.returncode != 0
    assert output == ""
    assert "::error::" in result.stdout


@pytest.mark.parametrize(
    ("tag", "replies", "failures"),
    [
        ("refs/heads/main", _replies(main="identical"), ()),
        ("refs/tags/v1.2.0", _replies(main="identical"), ()),
        (TAG, {**_replies(main="identical"), f"commits/{TAG}": '{"message":"No commit found"}'}, (f"commits/{TAG}",)),
        (TAG, {**_replies(main="identical"), f"commits/{TAG}": TAG_SHA[:12]}, ()),
    ],
)
def test_docs_tag_guard_rejects_without_echoing_the_input(
    tmp_path: Path, tag: str, replies: dict[str, str], failures: tuple[str, ...]
) -> None:
    """Refuse other refs and unresolved tags with an error that does not repeat the input."""
    result, output = _run_guard(tmp_path, tag, replies, failures)
    assert result.returncode != 0
    assert output == ""
    assert "::error::" in result.stdout
    assert tag not in result.stdout + result.stderr


def test_publish_checks_out_only_the_verified_commit() -> None:
    """The guard runs for a tag before any checkout, which then uses the verified SHA, not the tag."""
    checkouts = [index for index, step in enumerate(STEPS) if step.get("uses", "").startswith("actions/checkout@")]
    assert GUARD["if"] == "inputs.tag != ''"
    assert STEPS.index(GUARD) < min(checkouts)
    assert [STEPS[index]["with"]["ref"] for index in checkouts] == ["${{ steps.tag.outputs.sha }}"]
    assert "inputs.tag" not in str([step for step in STEPS if step is not GUARD])
    assert JOB["permissions"] == {"contents": "read", "id-token": "write"}
