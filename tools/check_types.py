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

"""Run annotation policy, signature completeness, and global and opt-in ty checks.

Usage: uv run --group linting python tools/check_types.py
Run from the repository root. No training modules are imported by this runner.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import tomllib
from pathlib import Path


def main() -> int:
    """Check global rules across source files and full typing in opted-in modules."""
    import torch.distributed as dist

    if not dist.is_available():
        raise RuntimeError("Type checking requires a PyTorch build with distributed support (USE_DISTRIBUTED=1)")
    config = tomllib.loads(Path("ty.toml").read_text())
    targets = sorted({pattern.removesuffix("/**") for entry in config["overrides"] for pattern in entry["include"]})
    if not targets or any(not Path(target).exists() or any(c in target for c in "*?[") for target in targets):
        raise ValueError("ty overrides must name existing files or directories (optionally ending in /**)")
    policy = subprocess.run([sys.executable, "tools/check_annotation_policy.py"], check=False)
    logging.getLogger(__name__).info("Annotation and ty check targets: %s", " ".join(targets))
    excludes = config.get("src", {}).get("exclude", [])
    annotations = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--isolated",
            "--ignore-noqa",
            "--select",
            "ANN001,ANN002,ANN003,ANN201,ANN202,ANN204,ANN205,ANN206",
            "--force-exclude",
            *(["--exclude", ",".join(excludes)] if excludes else []),
            *targets,
        ],
        check=False,
    )
    checker = subprocess.run([sys.executable, "-m", "ty", "check", "--verbose", *targets], check=False)
    failed = policy.returncode or annotations.returncode or checker.returncode
    global_rules = {rule for rule, level in config.get("rules", {}).items() if level == "error"}
    if not global_rules:
        return int(bool(failed))

    # Keep all diagnostics active so valid ignores for other rules still match.
    # The opt-in check above continues to enforce every default error.
    report = subprocess.run(
        [sys.executable, "-m", "ty", "check", "--output-format", "gitlab"],
        stdout=subprocess.PIPE,
        text=True,
        check=False,
    )
    if report.returncode not in (0, 1):
        return report.returncode
    failures = 0
    for diagnostic in json.loads(report.stdout):
        if diagnostic["check_name"] not in global_rules:
            continue
        location = diagnostic["location"]
        start = location["positions"]["begin"]
        logging.error("%s:%s:%s: %s", location["path"], start["line"], start["column"], diagnostic["description"])
        failures += 1
    logging.info("Global ty rules: %d violations", failures)
    return int(bool(failed or failures))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
