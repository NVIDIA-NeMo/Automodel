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

"""Run the release-label workflow step against a stand-in GitHub CLI."""

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

WORKFLOW = yaml.safe_load((Path(__file__).resolve().parents[3] / ".github/workflows/cherrypick-label.yml").read_text())
JOB = WORKFLOW["jobs"]["cherrypick-command"]
OWNER = "token-owner"
TEAMMATE = "teammate"
OUTSIDER = "outsider"
COMMAND = "/cherrypick to=r0.8.0"
COMMENTS = "POST repos/example/model/issues/17/comments"

# Logs each call with the token it used, and answers the reads the step makes as `gh --jq` would.
GH_STUB = """
import json, os, sys
args, token = sys.argv[1:], os.environ["GH_TOKEN"]
with open(os.environ["GH_LOG"], "a") as log:
    log.write(json.dumps({"token": token, "args": args}) + "\\n")
if args[:2] == ["api", "user"]:
    if token not in ("owner-token", "no-members-token"):
        sys.exit(1)
    print(os.environ["GH_OWNER"])
elif "orgs/example/teams/core-am/members" in args:
    if token != "owner-token":
        sys.exit(1)
    print(os.environ["GH_MEMBERS"])
elif "--paginate" in args:
    print(os.environ["GH_COMMENTS"])
"""


@dataclass(frozen=True)
class Outcome:
    """What one run of the step did on GitHub."""

    returncode: int
    writes: list[tuple[str, str, str]]
    calls: int


def comment(comment_id: int, login: str, body: str) -> dict[str, object]:
    """Build an issue comment as the REST API returns it."""
    return {"id": comment_id, "user": {"login": login}, "body": body}


def run_step(
    tmp_path: Path,
    action: str,
    *,
    sender: str = OWNER,
    label: str = "r0.8.0",
    merged: bool = False,
    owner_token: str = "owner-token",
    comments: tuple[dict[str, object], ...] = (),
) -> Outcome:
    """Run the step for one label event and return its writes as (token, request, body)."""
    gh = tmp_path / "gh"
    gh.write_text(f"#!{sys.executable}\n{GH_STUB}")
    gh.chmod(0o755)
    log = tmp_path / "calls.jsonl"
    env = {
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "GH_LOG": str(log),
        "GH_OWNER": OWNER,
        "GH_MEMBERS": f"{OWNER}\n{TEAMMATE}",
        "GH_COMMENTS": json.dumps(list(comments)),
        "ACTION": action,
        "LABEL": label,
        "SENDER": sender,
        "PR_NUMBER": "17",
        "MERGED": json.dumps(merged),
        "REPO": "example/model",
        "TEAM": "core-am",
        "GH_TOKEN": "workflow-token",
        "OWNER_TOKEN": owner_token,
    }
    (step,) = JOB["steps"]
    result = subprocess.run(["bash", "-c", step["run"]], env=env, capture_output=True, text=True, check=False)
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    writes = []
    for call in calls:
        args = call["args"]
        if "-f" in args:
            body = args[args.index("-f") + 1].removeprefix("body=")
            writes.append((call["token"], f"POST {args[1]}", body))
        elif "DELETE" in args:
            writes.append((call["token"], f"DELETE {args[3]}", ""))
    return Outcome(result.returncode, writes, len(calls))


def test_workflow_runs_only_trusted_code_with_least_privilege() -> None:
    """Keep the job on main's code, the token in one environment, and event inputs out of the script."""
    assert WORKFLOW[True] == {"pull_request_target": {"types": ["labeled", "unlabeled"]}}  # YAML reads `on` as True
    assert WORKFLOW["permissions"] == {}
    assert JOB["permissions"] == {"pull-requests": "write"}
    assert JOB["environment"] == {"name": "cherrypick-label", "deployment": False}
    for condition in ("github.event.pull_request.base.ref == 'main'", "github.event.sender.type == 'User'"):
        assert condition in JOB["if"]
    (step,) = JOB["steps"]
    assert "uses" not in step
    assert "${{" not in step["run"]
    assert step["env"]["TEAM"] == "core-am"
    assert step["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert step["env"]["OWNER_TOKEN"] == "${{ secrets.CHERRYPICK_LABEL_PAT }}"


@pytest.mark.parametrize("sender", [OWNER, TEAMMATE])
def test_team_label_posts_command_with_owner_token(tmp_path: Path, sender: str) -> None:
    """A core-am member's label becomes a /cherrypick comment by the token owner."""
    outcome = run_step(tmp_path, "labeled", sender=sender)
    assert outcome.returncode == 0
    assert outcome.writes == [("owner-token", COMMENTS, COMMAND)]


@pytest.mark.parametrize(("author", "posts"), [(OWNER, False), (TEAMMATE, True)])
def test_team_label_does_not_repeat_owner_command(tmp_path: Path, author: str, posts: bool) -> None:
    """An existing command by the owner, even with trailing whitespace, is not posted again."""
    outcome = run_step(tmp_path, "labeled", comments=(comment(5, author, f"{COMMAND}\r\n"),))
    assert outcome.returncode == 0
    assert outcome.writes == ([("owner-token", COMMENTS, COMMAND)] if posts else [])


def test_team_unlabel_deletes_only_owner_command_before_merge(tmp_path: Path) -> None:
    """Removing the label withdraws the owner's command for that branch and nothing else."""
    comments = (
        comment(1, OWNER, COMMAND),
        comment(2, OWNER, "LGTM"),
        comment(3, TEAMMATE, COMMAND),
        comment(4, OWNER, "/cherrypick to=r0.7.0"),
    )
    outcome = run_step(tmp_path, "unlabeled", sender=TEAMMATE, comments=comments)
    assert outcome.returncode == 0
    assert outcome.writes == [("owner-token", "DELETE repos/example/model/issues/comments/1", "")]


def test_unlabel_after_merge_keeps_command(tmp_path: Path) -> None:
    """After merge the backport has started, so the command stays."""
    outcome = run_step(tmp_path, "unlabeled", merged=True, comments=(comment(1, OWNER, COMMAND),))
    assert outcome.returncode == 0
    assert outcome.writes == []


@pytest.mark.parametrize(
    ("sender", "owner_token", "returncode"),
    [
        (OUTSIDER, "owner-token", 0),
        (TEAMMATE, "", 0),
        (TEAMMATE, "expired-token", 1),
        (TEAMMATE, "no-members-token", 1),
    ],
)
def test_labeler_without_working_token_is_told_the_command(
    tmp_path: Path, sender: str, owner_token: str, returncode: int
) -> None:
    """Outsiders, and members when the token is missing or fails, get the command to post themselves."""
    outcome = run_step(tmp_path, "labeled", sender=sender, owner_token=owner_token)
    assert outcome.returncode == returncode
    ((token, request, body),) = outcome.writes
    assert (token, request) == ("workflow-token", COMMENTS)
    assert body.startswith(f"@{sender} ")  # Autobot reads a command only at the start of a comment.
    assert f"```\n{COMMAND}\n```" in body


def test_outsider_unlabel_does_nothing(tmp_path: Path) -> None:
    """Only core-am members' label changes act on the owner's comments."""
    outcome = run_step(tmp_path, "unlabeled", sender=OUTSIDER, comments=(comment(1, OWNER, COMMAND),))
    assert outcome.returncode == 0
    assert outcome.writes == []


@pytest.mark.parametrize("label", ["r0.8", "r0.8.0-rc1", "r0.8.0 ", "release-0.8.0"])
def test_non_release_labels_are_ignored(tmp_path: Path, label: str) -> None:
    """Labels that do not name an rX.Y.Z branch cause no GitHub calls."""
    outcome = run_step(tmp_path, "labeled", label=label)
    assert outcome == Outcome(0, [], 0)
