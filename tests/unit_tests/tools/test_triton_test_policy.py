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

"""Exercise native Triton config selection without requiring a GPU."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def check_selection(benchmark: bool) -> None:
    import triton
    from triton.runtime.autotuner import Autotuner

    configs = [triton.Config({"TILE": tile}) for tile in (1, 2, 4)]
    fn = SimpleNamespace(fn=lambda: None, run=lambda size, **config: config["TILE"])
    # The size-one tile is invalid for this input. Native timing favors tile four.
    bench = Mock(side_effect=[[2.0] * 3, [1.0] * 3])
    kernel = Autotuner(
        fn,
        ["size"],
        configs,
        ["size"],
        reset_to_zero=None,
        restore_value=None,
        prune_configs_by={
            "early_config_prune": lambda candidates, args: candidates[1:] if args["size"] == 8 else candidates
        },
        do_bench=bench,
    )
    assert kernel.run(8) == (4 if benchmark else 2)
    assert bench.call_count == (2 if benchmark else 0)
    assert kernel.configs == configs
    if not benchmark:
        assert kernel.cache == {}


def check_parent_and_worker(benchmark: bool) -> None:
    pytest.importorskip("triton")
    check_selection(benchmark)
    subprocess.run([sys.executable, str(Path(__file__)), str(int(benchmark))], check=True)


@pytest.mark.triton_autotune
def test_marked_test_benchmarks_candidates() -> None:
    check_parent_and_worker(True)


def test_unmarked_test_uses_invocation_default(pytestconfig: pytest.Config) -> None:
    check_parent_and_worker(pytestconfig.getoption("--triton-autotune"))


if __name__ == "__main__":
    check_selection(bool(int(sys.argv[1])))
