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

"""Tests for the lint that requires ``batch_invariant`` on every ``torch.compile`` call."""

import subprocess
import sys
from pathlib import Path

import pytest

from tools.lint_torch_compile import UNCHECKED_FILES, lint_source, main

_REPO_ROOT = Path(__file__).resolve().parents[3]
_REQUIREMENT = 'torch.compile requires options={..., "batch_invariant": True}'


@pytest.mark.parametrize(
    "statement,function",
    [
        ("import torch", "torch.compile"),
        ("import torch as th", "th.compile"),
        ("import torch._inductor", "torch.compile"),
        ("from torch import compile", "compile"),
        ("from torch import compile as torch_compile", "torch_compile"),
    ],
)
@pytest.mark.parametrize(
    "arguments",
    [
        "fn",
        "fn, dynamic=True",
        'fn, mode="max-autotune"',
        'fn, options={"emulate_precision_casts": True}',
        'fn, options={"batch_invariant": False}',
        'fn, options={"batch_invariant": flag}',
        "fn, options=options",
        "fn, options=dict(batch_invariant=True)",
        'fn, options={"batch_invariant": True, **options}',
        "fn, **kwargs",
    ],
)
def test_rejects_calls_without_the_literal_option(statement, function, arguments):
    errors = lint_source(f"{statement}\ncompiled = {function}({arguments})\n", Path("sample.py"))
    assert errors == [f"sample.py:2:12: {_REQUIREMENT}"]


@pytest.mark.parametrize(
    "source",
    [
        "import torch\n@torch.compile\ndef fn(x):\n    return x\n",
        "import torch\n@torch.compile(dynamic=True)\ndef fn(x):\n    return x\n",
        "import torch\ncompile_function = torch.compile\n",
        "import torch\nfrom functools import partial\ncompile_function = partial(torch.compile, dynamic=True)\n",
        "from torch import compile\ncompile_function = compile\n",
    ],
)
def test_rejects_decorators_and_references_that_pass_no_options(source):
    errors = lint_source(source, Path("sample.py"))
    assert len(errors) == 1
    assert _REQUIREMENT in errors[0]


@pytest.mark.parametrize(
    "source",
    [
        'import torch\ncompiled = torch.compile(fn, options={"batch_invariant": True})',
        'import torch\ncompiled = torch.compile(fn, dynamic=True, options={"max_autotune": True, "batch_invariant": True})',
        'import torch\ncompiled = torch.compile(fn, options={**options, "batch_invariant": True})',
        'import torch\ncompiled = torch.compile(\n    fn,\n    options={\n        "batch_invariant": True,\n    },\n)',
        'import torch\n@torch.compile(fullgraph=True, options={"batch_invariant": True})\ndef fn(x):\n    return x\n',
        'import torch as th\ncompiled = th.compile(fn, options={"batch_invariant": True})',
        'from torch import compile as torch_compile\ncompiled = torch_compile(fn, options={"batch_invariant": True})',
        "import re\npattern = re.compile('a+')",
        "import torch\nmodule.compile()\nkernel = cute.compile(fn)",
        "import torch\n@torch.compiler.disable\ndef fn(x):\n    return x\n",
        "def compile(fn):\n    return fn\ncompiled = compile(fn)",
        "# torch.compile(fn)\ntext = 'torch.compile(fn)'",
    ],
)
def test_accepts_the_literal_option_and_unrelated_calls(source):
    assert lint_source(source, Path("sample.py")) == []


def test_checks_function_local_imports():
    errors = lint_source("def build(fn):\n    import torch as t\n    return t.compile(fn)", Path("sample.py"))
    assert errors == [f"sample.py:3:12: {_REQUIREMENT}"]


def test_syntax_errors_fail_closed():
    assert "cannot parse file" in lint_source("torch.compile(", Path("sample.py"))[0]


def test_cli_checks_directories_and_reports_locations(tmp_path, capsys):
    nested = tmp_path / "nested"
    nested.mkdir()
    source = nested / "sample.py"
    source.write_text("import torch\ncompiled = torch.compile(fn, dynamic=True)\n")
    assert main([str(tmp_path)]) == 1
    assert f"{source}:2:12:" in capsys.readouterr().err
    source.write_text('import torch\ncompiled = torch.compile(fn, dynamic=True, options={"batch_invariant": True})\n')
    assert main([str(tmp_path)]) == 0


def test_cli_rejects_missing_or_empty_paths(tmp_path):
    assert main([str(tmp_path / "missing.py")]) == 2
    assert main([str(tmp_path)]) == 2


def test_script_exit_status(tmp_path):
    source = tmp_path / "bad.py"
    source.write_text("import torch\n@torch.compile\ndef fn(x):\n    return x\n")
    script = _REPO_ROOT / "tools" / "lint_torch_compile.py"
    result = subprocess.run([sys.executable, str(script), str(source)], capture_output=True, text=True)
    assert result.returncode == 1
    assert _REQUIREMENT in result.stderr


def test_unchecked_files_exist():
    assert all((_REPO_ROOT / file).is_file() for file in UNCHECKED_FILES)


@pytest.mark.parametrize("unchecked", sorted(UNCHECKED_FILES))
def test_unchecked_files_are_skipped_by_relative_and_absolute_path(unchecked, monkeypatch):
    monkeypatch.chdir(_REPO_ROOT)
    assert main([unchecked]) == 0
    assert main([str(_REPO_ROOT / unchecked)]) == 0


def test_repository_calls_pass_the_option():
    """The CI lint step runs the same command; this keeps the check in local unit-test runs as well."""
    script = _REPO_ROOT / "tools" / "lint_torch_compile.py"
    result = subprocess.run([sys.executable, str(script)], cwd=_REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
