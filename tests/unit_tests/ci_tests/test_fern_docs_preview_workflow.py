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

"""Exercise the commit status that reports a dispatched Fern preview on the pull request commit."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = yaml.safe_load(
    (Path(__file__).resolve().parents[3] / ".github/workflows/fern-docs-preview.yml").read_text()
)
REPORT = WORKFLOW["jobs"]["report"]
STEP = REPORT["steps"][0]
PR_SHA = "a" * 40
TARGET_URL = "https://github.com/example/repo/actions/runs/1"
GH_FIXTURE = """
gh() {
    printf '%s\\n' "$@" > "$GH_ARGS"
}
"""


def test_report_waits_for_every_job_and_needs_only_statuses() -> None:
    """The report runs after all preview jobs, even failed ones, unless the inputs were invalid."""
    assert set(REPORT["needs"]) == set(WORKFLOW["jobs"]) - {"report"}
    assert REPORT["if"] == "always() && needs.validate-inputs.result == 'success'"
    assert REPORT["permissions"] == {"statuses": "write"}
    assert STEP["env"]["PR_SHA"] == "${{ inputs.sha }}"
    assert STEP["env"]["RESULTS"] == "${{ join(needs.*.result, ' ') }}"
    assert STEP["env"]["CONTEXT"] == "${{ github.workflow }}"
    assert "${{" not in STEP["run"]


@pytest.mark.parametrize(
    ("results", "state"),
    [
        ("success success success skipped", "success"),
        ("success success skipped success", "success"),
        ("success success skipped skipped", "success"),
        ("success failure skipped skipped", "failure"),
        ("success success failure skipped", "failure"),
        ("success success skipped failure", "failure"),
        ("success success cancelled skipped", "error"),
        ("success cancelled skipped skipped", "error"),
    ],
)
def test_report_posts_the_preview_state_on_the_pull_request_commit(tmp_path: Path, results: str, state: str) -> None:
    """Post one status for the dispatched SHA, named like the workflow and linked to this run."""
    args = tmp_path / "gh-args"
    env = dict(
        os.environ,
        GH_ARGS=str(args),
        GITHUB_REPOSITORY="example/repo",
        PR_SHA=PR_SHA,
        RESULTS=results,
        CONTEXT="Preview Fern Docs",
        TARGET_URL=TARGET_URL,
    )
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail"],
        input=GH_FIXTURE + STEP["run"],
        text=True,
        env=env,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert args.read_text().splitlines() == [
        "api",
        f"repos/example/repo/statuses/{PR_SHA}",
        "-f",
        f"state={state}",
        "-f",
        "context=Preview Fern Docs",
        "-f",
        f"target_url={TARGET_URL}",
    ]
