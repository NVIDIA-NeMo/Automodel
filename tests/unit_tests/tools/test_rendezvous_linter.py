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

"""Regression tests for the port-free test rendezvous lint."""

import subprocess
import sys
from pathlib import Path

import pytest

from tools.lint_test_rendezvous import lint_source, main


@pytest.mark.parametrize(
    "call",
    [
        'dist.init_process_group("nccl", rank=rank, world_size=2)',
        'torch.distributed.init_process_group(backend="gloo", world_size=2, rank=rank, timeout=timeout)',
        'dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)',
        'dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29500", rank=0, world_size=1)',
        'dist.init_process_group("gloo", init_method="tcp://" + host, rank=0, world_size=1)',
        'dist.init_process_group("gloo", init_method="env://", rank=0, world_size=1)',
        'dist.init_process_group("gloo", "tcp://127.0.0.1:29500")',
        'init_process_group("gloo", "env://", None, 2, rank)',
        'c10d.init_process_group("gloo", None, None, 2, 0)',
    ],
)
def test_rejects_rendezvous_on_a_preselected_port(call):
    errors = lint_source(f"import torch.distributed as dist\n{call}\n", Path("sample.py"))
    assert len(errors) == 1
    assert errors[0].startswith("sample.py:2:1:")
    assert "init_process_group uses" in errors[0]


@pytest.mark.parametrize(
    "setter",
    [
        'os.environ["MASTER_PORT"] = str(port)',
        'os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))',
        'os.environ.setdefault("MASTER_PORT", "29500")',
        'monkeypatch.setenv("MASTER_PORT", "29500")',
        'env = {"MASTER_PORT": str(port)}',
    ],
)
def test_rejects_default_env_rendezvous_when_module_sets_master_port(setter):
    errors = lint_source(f"{setter}\ndist.init_process_group('nccl')\n", Path("sample.py"))
    assert len(errors) == 1
    assert "default env:// rendezvous (MASTER_PORT)" in errors[0]


@pytest.mark.parametrize(
    "source",
    [
        'dist.init_process_group("nccl", init_method=f"file://{rendezvous}", rank=rank, world_size=2)',
        'dist.init_process_group("gloo", init_method="file:///tmp/rendezvous", rank=0, world_size=1)',
        'dist.init_process_group("gloo", init_method=(tmp_path / "rdzv").as_uri(), rank=0, world_size=1)',
        'dist.init_process_group("gloo", init_method="file://" + str(path), rank=rank, world_size=2)',
        'dist.init_process_group("gloo", "file:///tmp/rendezvous", None, 2, rank)',
        'dist.init_process_group("nccl", store=dist.HashStore(), rank=0, world_size=1)',
        'dist.init_process_group("gloo", None, None, 2, rank, store)',
        'dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2)',
        'dist.init_process_group("nccl")',
        'port = os.environ.get("MASTER_PORT")\ndist.init_process_group("nccl", timeout=timeout)',
        "mock_init.assert_called_once_with(backend='nccl', rank=0, world_size=1)",
        "# dist.init_process_group('nccl', rank=0, world_size=2)\ntext = 'init_process_group(rank=0)'",
    ],
)
def test_accepts_file_or_store_rendezvous_and_launcher_managed_calls(source):
    assert lint_source(source, Path("sample.py")) == []


def test_checks_calls_inside_functions():
    source = "def worker(rank, port):\n    dist.init_process_group('nccl', rank=rank, world_size=2)\n"
    errors = lint_source(source, Path("sample.py"))
    assert len(errors) == 1
    assert errors[0].startswith("sample.py:2:5:")


def test_syntax_errors_fail_closed():
    assert "cannot parse file" in lint_source("dist.init_process_group(", Path("sample.py"))[0]


def test_cli_checks_directories_and_reports_locations(tmp_path, capsys):
    nested = tmp_path / "nested"
    nested.mkdir()
    source = nested / "sample.py"
    source.write_text("dist.init_process_group('nccl', rank=rank, world_size=2)\n")
    assert main([str(tmp_path)]) == 1
    assert f"{source}:1:1:" in capsys.readouterr().err
    source.write_text("dist.init_process_group('nccl', init_method=f'file://{path}', rank=rank, world_size=2)\n")
    assert main([str(tmp_path)]) == 0


def test_cli_rejects_missing_or_empty_paths(tmp_path):
    assert main([str(tmp_path / "missing.py")]) == 2
    assert main([str(tmp_path)]) == 2


def test_script_exit_status(tmp_path):
    source = tmp_path / "bad.py"
    source.write_text("dist.init_process_group('gloo', init_method='tcp://127.0.0.1:1', rank=0, world_size=1)\n")
    script = Path(__file__).resolve().parents[3] / "tools" / "lint_test_rendezvous.py"
    result = subprocess.run([sys.executable, str(script), str(source)], capture_output=True, text=True)
    assert result.returncode == 1
    assert "init_process_group uses tcp:// rendezvous" in result.stderr
