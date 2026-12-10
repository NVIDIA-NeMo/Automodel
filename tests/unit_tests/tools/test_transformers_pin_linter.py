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

"""Regression tests for the lint that resolves Transformers references against the installed release.

The rejected references name things no Transformers release has, and the accepted ones name long-standing API, so
the cases hold across Transformers upgrades.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from tools.lint_transformers_pin import ABSENT_BY_DESIGN, UNCHECKED_FILES, lint_source, main

_REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    ("source", "missing"),
    [
        ("import transformers.models.no_such_model", "transformers.models.no_such_model"),
        ("from transformers.models.no_such_model import NoSuchConfig", "transformers.models.no_such_model"),
        (
            "from transformers.models.no_such_model.modeling_no_such_model import NoSuchModel",
            "transformers.models.no_such_model",
        ),
        ("from transformers.models import no_such_model", "transformers.models.no_such_model"),
        ("from transformers import NoSuchModelConfig", "transformers.NoSuchModelConfig"),
        ("from transformers.models.llama import NoSuchLlamaConfig", "transformers.models.llama.NoSuchLlamaConfig"),
        (
            "from transformers.models.llama.modeling_llama import NoSuchLlamaLayer",
            "transformers.models.llama.modeling_llama.NoSuchLlamaLayer",
        ),
        ("from transformers.modeling_outputs import NoSuchOutput", "transformers.modeling_outputs.NoSuchOutput"),
        ('pytest.importorskip("transformers.models.no_such_model")', "transformers.models.no_such_model"),
        (
            'importlib.import_module("transformers.models.no_such_model.configuration_no_such_model")',
            "transformers.models.no_such_model",
        ),
        (
            'NEEDS_MODULE = {"NoSuchForCausalLM": "transformers.models.no_such_model"}',
            "transformers.models.no_such_model",
        ),
        (
            'monkeypatch.setattr("transformers.models.llama.NoSuchLlamaModel.forward", forward)',
            "transformers.models.llama.NoSuchLlamaModel",
        ),
    ],
)
def test_rejects_reference_missing_from_installed_release(source, missing):
    errors = lint_source(f"{source}\n", Path("sample.py"))
    assert len(errors) == 1
    assert errors[0].startswith("sample.py:1:")
    assert f": `{missing}` does not exist in the installed Transformers" in errors[0]


@pytest.mark.parametrize(
    ("source", "location"),
    [
        (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    from transformers.models.no_such_model import NoSuchConfig\n",
            "sample.py:3:5:",
        ),
        (
            "def build():\n"
            "    try:\n"
            "        from transformers.models.no_such_model import NoSuchConfig\n"
            "    except ImportError:\n"
            "        NoSuchConfig = None\n",
            "sample.py:3:9:",
        ),
        (
            'def test_parity():\n    pytest.importorskip("transformers.models.no_such_model.modeling_no_such_model")\n',
            "sample.py:2:25:",
        ),
    ],
)
def test_checks_references_that_never_fail_at_import(source, location):
    errors = lint_source(source, Path("sample.py"))
    assert len(errors) == 1
    assert errors[0].startswith(f"{location} `transformers.models.no_such_model`")


@pytest.mark.parametrize(
    "source",
    [
        "import transformers",
        "from transformers import AutoConfig, PretrainedConfig, __version__",
        "from transformers.models import llama",
        "from transformers.models.llama import LlamaConfig",
        "from transformers.models.llama.modeling_llama import LlamaModel",
        "import transformers.models.llama.configuration_llama as configuration",
        "from transformers.modeling_outputs import CausalLMOutputWithPast",
        "from transformers.utils import logging",
        'pytest.importorskip("transformers.models.llama.modeling_llama")',
        # Only the first attribute after the module path is resolved.
        'monkeypatch.setattr("transformers.AutoConfig.no_such_method", stub)',
        # Other packages, relative imports and prose are not references to Transformers.
        "from transformers_stream_generator import init_stream_support",
        "from .transformers.no_such_model import NoSuchConfig",
        'MESSAGE = "transformers.models.no_such_model is not installed"',
        "# from transformers.models.no_such_model import NoSuchConfig",
    ],
)
def test_accepts_reference_in_installed_release(source):
    assert lint_source(f"{source}\n", Path("sample.py")) == []


def test_reports_each_missing_name_of_one_import():
    errors = lint_source("from transformers import AutoConfig, NoSuchConfig, NoSuchModel\n", Path("sample.py"))
    assert [error.split("`")[1] for error in errors] == ["transformers.NoSuchConfig", "transformers.NoSuchModel"]


@pytest.mark.parametrize("reference", sorted(ABSENT_BY_DESIGN))
def test_accepts_reference_listed_as_absent_by_design(reference):
    module, _, name = reference.rpartition(".")
    assert lint_source(f"from {module} import {name}\n", Path("sample.py")) == []
    assert lint_source(f'TARGET = "{reference}"\n', Path("sample.py")) == []


def test_syntax_errors_fail_closed():
    assert "cannot parse file" in lint_source("from transformers import (", Path("sample.py"))[0]


def test_cli_checks_directories_and_reports_locations(tmp_path, capsys):
    nested = tmp_path / "nested"
    nested.mkdir()
    source = nested / "sample.py"
    source.write_text("from transformers.models.no_such_model import NoSuchConfig\n")
    assert main([str(tmp_path)]) == 1
    assert f"{source}:1:1: `transformers.models.no_such_model`" in capsys.readouterr().err
    source.write_text("from transformers import AutoConfig\n")
    assert main([str(tmp_path)]) == 0


def test_cli_rejects_missing_or_empty_paths(tmp_path):
    assert main([str(tmp_path / "missing.py")]) == 2
    assert main([str(tmp_path)]) == 2


def test_unchecked_files_exist():
    assert all((_REPO_ROOT / file).is_file() for file in UNCHECKED_FILES)


@pytest.mark.parametrize("unchecked", sorted(UNCHECKED_FILES))
def test_unchecked_files_are_skipped_by_relative_and_absolute_path(unchecked, monkeypatch):
    monkeypatch.chdir(_REPO_ROOT)
    assert main([unchecked]) == 0
    assert main([str(_REPO_ROOT / unchecked)]) == 0


def test_repository_references_resolve_on_installed_release():
    """The CI lint step runs the same command; this keeps the check in local unit-test runs as well."""
    script = _REPO_ROOT / "tools" / "lint_transformers_pin.py"
    result = subprocess.run([sys.executable, str(script)], cwd=_REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
