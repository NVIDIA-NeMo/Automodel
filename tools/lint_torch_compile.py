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

"""Require ``options={"batch_invariant": True}`` on every ``torch.compile`` call.

On first use, on each GPU, Inductor times the candidate launch configurations of a reduction kernel and keeps the
fastest. The candidates sum in different orders, so two ranks, or two runs, can execute the same compiled function
with different floating-point rounding. With ``batch_invariant`` Inductor keeps one configuration per reduction
kernel, chosen without timing.

The option has to be passed at the call. A process-wide Inductor setting made on the main thread is not seen by the
autograd thread, which compiles a backward graph on its first use, while ``options`` are applied on every compile of
the function they were passed with.

This lint requires the ``options`` argument of each ``torch.compile`` call to be a dict display in which the literal
entry ``"batch_invariant": True`` comes after any ``**mapping``, as in ``options={**options, "batch_invariant": True}``.
``torch.compile`` takes ``mode`` or ``options``, not both: spell a mode as
``options={**torch._inductor.list_mode_options(mode), "batch_invariant": True}``. A reference to ``torch.compile``
that is not called, such as a bare ``@torch.compile`` decorator, is rejected because it passes no options.

Recognizes ``import torch`` (including aliases) and ``from torch import compile``. This is a syntax check:
``nn.Module.compile()`` forwards to ``torch.compile`` and takes the same option, but reads like any other ``.compile()``
method and is not checked. Tests are not checked either: they compile their own functions, mostly with backends that
take no Inductor options. ``UNCHECKED_FILES`` names the files that are exempt on purpose.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

DEFAULT_PATHS = ("app.py", "nemo_automodel", "examples", "scripts", "tools", "tutorials")
# Files whose torch.compile calls cannot carry the literal option, as paths from the repository root.
UNCHECKED_FILES = frozenset(
    {
        # Compiles with the backend, mode and options of a user's CompileConfig. _resolve_compile_kwargs adds the
        # option for Inductor; other backends take no Inductor options.
        "nemo_automodel/components/utils/compile_utils.py",
    }
)
_REPO_ROOT = Path(__file__).resolve().parent.parent
_OPTION = "batch_invariant"


def _sets_option(options: ast.expr) -> bool:
    """Return whether ``options`` is a dict display whose last word on the option is the literal ``True``."""
    if not isinstance(options, ast.Dict):
        return False
    is_set = False
    for key, value in zip(options.keys, options.values):
        if key is None:
            # ``**mapping`` can override an entry written before it.
            is_set = False
        elif isinstance(key, ast.Constant) and key.value == _OPTION:
            is_set = isinstance(value, ast.Constant) and value.value is True
    return is_set


def lint_source(source: str | bytes, path: Path) -> list[str]:
    """Return location-bearing diagnostics for ``torch.compile`` uses without the option, or for invalid syntax."""
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [f"{path}:{exc.lineno or 1}:{exc.offset or 1}: cannot parse file: {exc.msg}"]
    except ValueError as exc:
        return [f"{path}:1:1: cannot parse file: {exc}"]

    # Conservatively retain every torch import spelling in the file, including conditional and function-local
    # imports; rebinding cannot silence the rule.
    modules: set[str] = set()
    functions: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch":
                    modules.add(alias.asname or alias.name)
                elif alias.name.startswith("torch.") and alias.asname is None:
                    modules.add("torch")
        elif isinstance(node, ast.ImportFrom) and node.module == "torch" and node.level == 0:
            functions.update(alias.asname or alias.name for alias in node.names if alias.name == "compile")

    calls = {id(node.func): node for node in ast.walk(tree) if isinstance(node, ast.Call)}
    errors: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            is_reference = node.attr == "compile" and isinstance(node.value, ast.Name) and node.value.id in modules
        else:
            is_reference = isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in functions
        if not is_reference:
            continue
        call = calls.get(id(node))
        if call is None or not any(
            keyword.arg == "options" and _sets_option(keyword.value) for keyword in call.keywords
        ):
            errors.append(
                f'{path}:{node.lineno}:{node.col_offset + 1}: torch.compile requires options={{..., "{_OPTION}": True}}'
            )
    return errors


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
        # Parsing dominates the run time, so a file that never mentions compile is not parsed.
        if b"compile" in source:
            errors.extend(lint_source(source, path))
    if errors:
        print("\n".join(errors), file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
