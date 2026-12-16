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

"""Cold compiler caches and opt-in Triton candidate benchmarking for repository tests."""

import os
from collections.abc import Generator
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

_STARTUP = Path(__file__).parent / "_triton_startup"
_AUTOTUNE = "AUTOMODEL_TEST_TRITON_AUTOTUNE"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--triton-autotune",
        action="store_true",
        default=os.environ.get(_AUTOTUNE) == "1",
        help="Benchmark Triton kernel candidates during tests.",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "triton_autotune: run this test with native Triton candidate benchmarking")
    env = pytest.MonkeyPatch()
    config.add_cleanup(env.undo)
    # Nested pytest and xdist workers inherit their parent's scratch directories.
    if "AUTOMODEL_PYTEST_CACHE_ROOT" not in os.environ:
        cache = TemporaryDirectory(prefix="automodel-pytest-")
        config.add_cleanup(cache.cleanup)
        env.setenv("AUTOMODEL_PYTEST_CACHE_ROOT", cache.name)
        for name, subdir in (
            ("TRITON_CACHE_DIR", "triton"),
            ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
            ("CUDA_CACHE_PATH", "cuda"),
        ):
            directory = Path(cache.name) / subdir
            directory.mkdir()
            env.setenv(name, str(directory))

    enabled = config.getoption("--triton-autotune")
    env.setenv(_AUTOTUNE, "1" if enabled else "0")
    # A conftest patch alone does not reach torchrun, mp.spawn, or nested Python commands.
    env.setenv("PYTHONPATH", str(_STARTUP), prepend=os.pathsep)
    env.syspath_prepend(str(_STARTUP))
    from automodel_test_autotune import install

    restore = install()
    if restore is not None:
        config.add_cleanup(restore)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_protocol(item: pytest.Item) -> Generator[None, bool | None, bool | None]:
    with pytest.MonkeyPatch.context() as env:
        if item.get_closest_marker("triton_autotune") is not None:
            env.setenv(_AUTOTUNE, "1")
        return (yield)
