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

"""Verify the distributed typing overlay preserves concrete Torch contracts."""

import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.check_types import main

_ROOT = Path(__file__).resolve().parents[3]


class TestDistributedTyping(unittest.TestCase):
    def _check(self, source: str) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.py"
            path.write_text(textwrap.dedent(source))
            return subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ty",
                    "check",
                    "--exit-zero-on-warning",
                    "--config-file",
                    str(_ROOT / "ty.toml"),
                    "--python",
                    sys.executable,
                    str(path),
                ],
                cwd=_ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )

    def test_collective_signatures_and_default_group(self) -> None:
        result = self._check("""
            import torch
            import torch.distributed as dist

            def collect(tensor: torch.Tensor, group: dist.ProcessGroup) -> None:
                dist.get_rank()
                dist.get_rank(group=None)
                dist.get_rank(group=group)
                dist.all_reduce(tensor)
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
                tensor.sin()
        """)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_invalid_collectives_and_attributes_still_fail(self) -> None:
        result = self._check("""
            import torch
            import torch.distributed as dist

            dist.all_reduce()
            dist.get_rank(unexpected=True)
            dist.nonexistent_collective()

            class Example:
                if __name__ == "__main__":
                    value = 1

            Example.value

            def invalid(tensor: torch.Tensor) -> None:
                tensor.sin(1)
        """)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        for diagnostic in (
            "missing-argument",
            "unknown-argument",
            "possibly-missing-attribute",
            "too-many-positional-arguments",
        ):
            self.assertIn(f"error[{diagnostic}]", result.stdout)
        self.assertRegex(result.stdout, r"error\[(?:unresolved-attribute|missing-attribute)\]")

    def test_type_checking_requires_distributed_build(self) -> None:
        with patch("torch.distributed.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "USE_DISTRIBUTED=1"):
                main()


if __name__ == "__main__":
    unittest.main()
