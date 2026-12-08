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

"""Require every reference to Hugging Face Transformers to exist in the installed release.

The repository pins one Transformers release, and model support must run on it: onboarding a model may not need a
newer release. A reference that the pinned release lacks fails only when its line runs. Under ``TYPE_CHECKING`` it
never runs, and inside ``pytest.importorskip`` it skips the tests instead of failing them, so the gap shows up only
when a recipe loads the model.

This lint checks two kinds of reference against the installed Transformers:

- ``import transformers.x`` and ``from transformers.x import name`` statements at any nesting level, including
  ``TYPE_CHECKING`` blocks, function bodies and ``try`` blocks;
- string literals that spell a dotted ``transformers.x.y`` path, such as ``pytest.importorskip`` and
  ``importlib.import_module`` targets, ``monkeypatch`` targets and module lookup tables.

A model whose ``model_type`` the pinned release does not ship needs its own config class, registered in
``_CUSTOM_CONFIG_REGISTRATIONS`` (``nemo_automodel/_transformers/registry.py``), and tests that do not import the
upstream implementation. Two lists hold the exceptions: ``UNCHECKED_FILES`` names files that refer to another
release on purpose, and ``ABSENT_BY_DESIGN`` names references that the installed release is not meant to provide.

No model module is imported, so the lint needs none of their optional dependencies. The names of a module come from
its source, and a lazy package adds ``dir()`` of the package, whose import only builds its table of lazy names. A
module that defines ``__getattr__`` is taken to provide any name. In a string literal only the first attribute after
the module path is resolved.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.metadata
import importlib.util
import re
import sys
from functools import cache
from pathlib import Path

DEFAULT_PATHS = ("nemo_automodel", "tests")
# Files that refer to another Transformers release on purpose, as paths from the repository root.
UNCHECKED_FILES = frozenset(
    {
        # Runs outside the test suite on a newer release to generate the checked-in reference data.
        "tests/unit_tests/models/lfm3/fixtures/generate_reference.py",
        # Spells references that no release has, as cases for this lint.
        "tests/unit_tests/tools/test_transformers_pin_linter.py",
    }
)
# References the installed release is not meant to provide.
ABSENT_BY_DESIGN = frozenset(
    {
        # Added to Transformers at runtime by nemo_automodel's compatibility patches, and imported by their tests.
        "transformers.utils.import_utils.is_torch_fx_available",
        "transformers.utils.generic.OutputRecorder",
        "transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5DynamicCache",
        # A made-up upstream module that a test names as the home of its stand-in layer.
        "transformers.models.test_fsdp2",
    }
)
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PACKAGE = "transformers"
_DOTTED_PATH = re.compile(rf"{_PACKAGE}(\.[A-Za-z_][A-Za-z0-9_]*)+")
# Statements whose bodies run at module import time.
_BLOCKS = (ast.If, ast.Try, ast.TryStar, ast.With, ast.For, ast.While)


@cache
def _package_root() -> Path:
    """Return the directory of the installed Transformers package."""
    spec = importlib.util.find_spec(_PACKAGE)
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError(f"{_PACKAGE} is not installed; run this lint in the project environment")
    return Path(spec.origin).parent


@cache
def _legacy_module_alias(module: str) -> str | None:
    """Return the module that Transformers serves a deprecated module path from, if any.

    Transformers resolves deprecated module paths through a meta-path finder, which records the replacement module
    in the spec. Importing the top-level package installs the finder.
    """
    importlib.import_module(_PACKAGE)
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        return None
    replacement = getattr(spec, "loader_state", None)
    return replacement if isinstance(replacement, str) else None


@cache
def _module_file(module: str) -> Path | None:
    """Return the source file of a Transformers module, or None when the installed release has no such module."""
    relative = Path(*module.split(".")[1:])
    for candidate in (_package_root() / relative / "__init__.py", (_package_root() / relative).with_suffix(".py")):
        if candidate.is_file():
            return candidate
    # Only a package can hold a deprecated module path. Asking the finder about a name under a plain module would
    # import that module.
    parent = _module_file(module.rpartition(".")[0])
    if parent is None or parent.name != "__init__.py":
        return None
    replacement = _legacy_module_alias(module)
    return _module_file(replacement) if replacement is not None else None


def _is_lazy_package(path: Path) -> bool:
    """Return whether a module file is a package ``__init__`` that loads its names through ``_LazyModule``."""
    return path.name == "__init__.py" and b"_LazyModule" in path.read_bytes()


def _import_time_statements(body: list[ast.stmt]) -> list[ast.stmt]:
    """Flatten the statements that run when a module is imported; function and class bodies are left out."""
    statements: list[ast.stmt] = []
    for node in body:
        statements.append(node)
        if isinstance(node, _BLOCKS):
            for field in ("body", "orelse", "finalbody"):
                statements.extend(_import_time_statements(getattr(node, field, [])))
            for handler in getattr(node, "handlers", []):
                statements.extend(_import_time_statements(handler.body))
    return statements


def _target_names(target: ast.expr) -> list[str]:
    """Return the names an assignment target binds."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [name for item in target.elts for name in _target_names(item)]
    return []


@cache
def _names(module: str) -> frozenset[str] | None:
    """Return the names an existing Transformers module provides, or None when it defines ``__getattr__``."""
    path = _module_file(module)
    # A lazy package lists the names it loads on first access in dir(), which covers its star imports; its source
    # binds the rest, such as ``__version__``.
    lazy = _is_lazy_package(path)
    names = set(dir(importlib.import_module(module))) if lazy else set()
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    for node in _import_time_statements(ast.parse(path.read_bytes(), filename=str(path)).body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == "__getattr__":
                return None
            names.add(node.name)
        elif isinstance(node, ast.Import):
            names.update(alias.asname or alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
                    continue
                if lazy:
                    continue
                base = package.rsplit(".", node.level - 1)[0] if node.level > 1 else package
                source = ".".join(part for part in (base if node.level else "", node.module or "") if part)
                exported = _star_exports(source) if source.split(".")[0] == _PACKAGE else frozenset()
                if exported is None:
                    return None
                names.update(exported)
        elif isinstance(node, ast.Assign):
            names.update(name for target in node.targets for name in _target_names(target))
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            names.update(_target_names(node.target))
    return frozenset(names)


def _star_exports(module: str) -> frozenset[str] | None:
    """Return what ``from module import *`` binds: the literal ``__all__`` if there is one, else the public names."""
    path = _module_file(module)
    if path is None:
        return frozenset()
    if not _is_lazy_package(path):
        for node in _import_time_statements(ast.parse(path.read_bytes(), filename=str(path)).body):
            if (
                isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets)
                and isinstance(node.value, (ast.List, ast.Tuple))
            ):
                return frozenset(item.value for item in node.value.elts if isinstance(item, ast.Constant))
    names = _names(module)
    return None if names is None else frozenset(name for name in names if not name.startswith("_"))


def _missing_module(module: str) -> str | None:
    """Return the shortest prefix of a ``transformers...`` module path that is not a module, if any."""
    parts = module.split(".")
    prefixes = (".".join(parts[:end]) for end in range(1, len(parts) + 1))
    return next((prefix for prefix in prefixes if _module_file(prefix) is None), None)


def _missing_name(module: str, name: str) -> str | None:
    """Return ``module.name`` when an existing module has neither a submodule nor a name ``name``."""
    if _module_file(f"{module}.{name}") is not None:
        return None
    names = _names(module)
    return None if names is None or name in names else f"{module}.{name}"


def _missing_in_literal(dotted: str) -> str | None:
    """Return the first part of a dotted path in a string literal that the installed release lacks, if any.

    The path may name a module or an attribute, so the first part that is not a module must be a name of the last
    module. Deeper attributes, such as a method of a class, are not resolved.
    """
    parts = dotted.split(".")
    module = parts[0]
    for part in parts[1:]:
        if _module_file(f"{module}.{part}") is None:
            return _missing_name(module, part)
        module = f"{module}.{part}"
    return None


def lint_source(source: str | bytes, path: Path) -> list[str]:
    """Return location-bearing diagnostics for Transformers references the installed release lacks."""
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [f"{path}:{exc.lineno or 1}:{exc.offset or 1}: cannot parse file: {exc.msg}"]
    except ValueError as exc:
        return [f"{path}:1:1: cannot parse file: {exc}"]

    missing: set[tuple[int, int, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            absent = [_missing_module(alias.name) for alias in node.names if alias.name.split(".")[0] == _PACKAGE]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == _PACKAGE:
            absent = [_missing_module(node.module)]
            if absent == [None]:
                absent = [_missing_name(node.module, alias.name) for alias in node.names if alias.name != "*"]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and _DOTTED_PATH.fullmatch(node.value):
            absent = [_missing_in_literal(node.value)]
        else:
            continue
        missing.update(
            (node.lineno, node.col_offset + 1, reference)
            for reference in absent
            if reference is not None and reference not in ABSENT_BY_DESIGN
        )
    release = importlib.metadata.version(_PACKAGE)
    return [
        f"{path}:{line}:{column}: `{reference}` does not exist in the installed Transformers {release}. Code and "
        "tests must run on the pinned release: for a model it does not ship, register a local config in "
        "_CUSTOM_CONFIG_REGISTRATIONS, and do not import or importorskip the upstream model module"
        for line, column, reference in sorted(missing)
    ]


def _is_unchecked(path: Path) -> bool:
    """Whether ``path``, however it was spelled on the command line, is one of ``UNCHECKED_FILES``."""
    resolved = path.resolve()
    return resolved.is_relative_to(_REPO_ROOT) and resolved.relative_to(_REPO_ROOT).as_posix() in UNCHECKED_FILES


def main(argv: list[str] | None = None) -> int:
    """Lint Python paths; return 1 for violations and 2 for invalid input paths."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", type=Path, help=f"Python files or directories to check ({DEFAULT_PATHS}).")
    args = parser.parse_args(argv)
    paths = args.paths or [Path(name) for name in DEFAULT_PATHS if Path(name).exists()]
    files: set[Path] = set()
    for path in paths:
        if not path.exists():
            print(f"error: no such path: {path}", file=sys.stderr)
            return 2
        if path.is_dir():
            files.update(path.rglob("*.py"))
        elif path.suffix == ".py":
            files.add(path)
    if not files:
        print("error: no Python files to lint", file=sys.stderr)
        return 2
    errors: list[str] = []
    for path in sorted(files):
        if _is_unchecked(path):
            continue
        source = path.read_bytes()
        # Parsing dominates the run time, so a file that never mentions the package is not parsed.
        if _PACKAGE.encode() in source:
            errors.extend(lint_source(source, path))
    if errors:
        print("\n".join(errors), file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
