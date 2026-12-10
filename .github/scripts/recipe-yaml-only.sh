#!/usr/bin/env bash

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

# Report whether a PR only edits recipe YAML under examples/.
#
# copy-pr-bot pushes the vetted PR head to `pull-request/<N>`. For such a PR the
# caller skips code CI (container build, linters, unit and functional tests);
# the recipe checks in validate-recipe-configs.yml still run.
#
# Writes `recipe_yaml_only=true|false` to $GITHUB_OUTPUT. Every doubt answers
# `false`, which runs the full pipeline:
#   - the ref is not a `pull-request/<N>` mirror (main, schedules, deployments);
#   - the PR targets a branch other than main or a release branch. A diff
#     against an unreviewed base, such as another PR's mirror, would hide code
#     that the PR still carries once it is retargeted;
#   - any changed path is not a .yaml/.yml file under examples/. A rename
#     counts as its old and its new path, and a deletion as the deleted path.
#
# The diff runs from the merge base with the target branch to the vetted commit
# ($GITHUB_SHA), so pushes that reach the PR after the mirror do not change the
# answer. Requires a checkout with full history.

set -euo pipefail

answer() {
  echo "$2"
  printf 'recipe_yaml_only=%s\n' "$1" >>"$GITHUB_OUTPUT"
  exit 0
}

if [[ ! "${GITHUB_REF:-}" =~ ^refs/heads/pull-request/([1-9][0-9]*)$ ]]; then
  answer false "'${GITHUB_REF:-}' is not a pull-request/<N> mirror; code CI runs."
fi
pr_number=${BASH_REMATCH[1]}

base_ref=$(gh api "repos/$GITHUB_REPOSITORY/pulls/$pr_number" --jq .base.ref)
if [[ ! "$base_ref" =~ ^(main|r[0-9]+\.[0-9]+\.[0-9]+)$ ]]; then
  answer false "PR #$pr_number targets '$base_ref', not main or a release branch; code CI runs."
fi

merge_base=$(git merge-base "refs/remotes/origin/$base_ref" "$GITHUB_SHA")
# Without rename detection a move out of code and into examples/ still lists the
# code path. Git prints one path per line and quotes unusual ones (newlines,
# non-ASCII bytes); a quoted path fails the match below.
changed=$(git diff --name-only --no-renames "$merge_base" "$GITHUB_SHA")
[[ -n "$changed" ]] || answer false "PR #$pr_number changes no files; code CI runs."

total=0
other=()
while IFS= read -r path; do
  total=$((total + 1))
  [[ "$path" == examples/*.yaml || "$path" == examples/*.yml ]] || other+=("$path")
done <<<"$changed"

if ((${#other[@]})); then
  # The prefix keeps a crafted file name from being read as a workflow command.
  printf -- '- %s\n' "${other[@]:0:20}"
  answer false "PR #$pr_number changes ${#other[@]} of $total path(s) outside recipe YAML under examples/; code CI runs."
fi
answer true "::notice title=Code CI skipped::PR #$pr_number only edits recipe YAML under examples/ ($total file(s)); only the recipe checks run."
