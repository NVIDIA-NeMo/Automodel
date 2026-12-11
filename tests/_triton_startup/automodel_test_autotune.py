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

"""Select a launch configuration without timing candidates in parity and unit tests."""

import os
from collections.abc import Callable
from contextlib import suppress
from copy import copy
from functools import partial, wraps
from importlib.util import find_spec
from typing import Any


def install() -> Callable[[], None] | None:
    """Install the test launch policy and return the callback that restores Triton."""
    if os.environ.get("AUTOMODEL_TEST_TRITON_AUTOTUNE") != "0" or find_spec("triton") is None:
        return None
    from triton.compiler.errors import CompileTimeAssertionFailure
    from triton.runtime.autotuner import Autotuner, Config
    from triton.runtime.errors import OutOfResources, PTXASError

    run = Autotuner.run
    # Triton's benchmark (Autotuner._bench) scores a candidate raising one of these as
    # unusable on this device, e.g. one needing more shared memory than the GPU has.
    unlaunchable = (OutOfResources, CompileTimeAssertionFailure, PTXASError)

    @wraps(run)
    def run_kernel(tuner: Autotuner, *args: Any, **kwargs: Any) -> Any:
        if len(tuner.configs) == 1 or os.environ.get("AUTOMODEL_TEST_TRITON_AUTOTUNE") != "0":
            return run(tuner, *args, **kwargs)
        # Pruning can depend on the inputs. Use Triton's single-config launch path
        # without populating the real tuner's cache with an unbenchmarked choice.
        launch = copy(tuner)
        launch.nargs = dict(zip(launch.arg_names, args))

        def launch_with(config: Config) -> Any:
            launch.configs = [config]
            result = run(launch, *args, **kwargs)
            tuner.best_config = launch.best_config
            return result

        # Launch the first candidate this device can run. These errors are raised while
        # the kernel compiles or loads, before it launches.
        *preferred, last = launch.prune_configs(kwargs)
        for config in preferred:
            with suppress(*unlaunchable):
                return launch_with(config)
        return launch_with(last)

    Autotuner.run = run_kernel
    return partial(setattr, Autotuner, "run", run)
