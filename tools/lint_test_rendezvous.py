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

"""Require a port-free rendezvous when a test creates its own process group.

Handing the ranks a TCP port picked in advance, through ``MASTER_PORT`` (the
default ``env://``) or a ``tcp://`` URL, races: another socket can take the port
before rank 0 binds it, and ``init_process_group`` fails with ``EADDRINUSE``. Such
calls must pass ``init_method`` as a ``file://`` URL, for example
``f"file://{tmp_path}/rendezvous"`` or ``path.as_uri()``, or pass a ``store``.

A literal ``init_method`` must use ``file://``. A call without ``init_method``
uses ``env://`` and is flagged when it passes ``rank`` or ``world_size`` or when
its module sets ``MASTER_PORT``; otherwise it takes its rendezvous from a launcher
such as torchrun and is not checked.

This is a syntax check, not data-flow analysis: an ``init_method`` passed through
a variable is not resolved and is accepted.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

DEFAULT_PATHS = ("tests",)
# Positional order of torch.distributed.init_process_group parameters.
_POSITIONS = {"init_method": 1, "world_size": 3, "rank": 4, "store": 5}


def _argument(call: ast.Call, name: str) -> ast.expr | None:
    """Return the expression passed for ``name`` by keyword or position; a literal ``None`` counts as absent."""
    position = _POSITIONS[name]
    value = next((keyword.value for keyword in call.keywords if keyword.arg == name), None)
    if value is None and len(call.args) > position:
        value = call.args[position]
    if isinstance(value, ast.Constant) and value.value is None:
        return None
    return value


def _literal_prefix(node: ast.expr) -> str | None:
    """Return the leading literal text of a URL expression, or None when it is not static."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr) and node.values and isinstance(node.values[0], ast.Constant):
        return str(node.values[0].value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _literal_prefix(node.left)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "as_uri":
        return "file://"
    return None


def _sets_master_port(tree: ast.AST) -> bool:
    """Return whether the module assigns ``MASTER_PORT`` (subscript, keyword, setdefault/setenv, or dict key)."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(
                isinstance(target, ast.Subscript)
                and isinstance(target.slice, ast.Constant)
                and target.slice.value == "MASTER_PORT"
                for target in targets
            ):
                return True
        elif isinstance(node, ast.keyword) and node.arg == "MASTER_PORT":
            return True
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"setdefault", "setenv", "putenv"}
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "MASTER_PORT"
        ):
            return True
        elif isinstance(node, ast.Dict) and any(
            isinstance(key, ast.Constant) and key.value == "MASTER_PORT" for key in node.keys
        ):
            return True
    return False


def lint_source(source: str | bytes, path: Path) -> list[str]:
    """Return location-bearing diagnostics for port-based test rendezvous or invalid syntax."""
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [f"{path}:{exc.lineno or 1}:{exc.offset or 1}: cannot parse file: {exc.msg}"]
    except ValueError as exc:
        return [f"{path}:1:1: cannot parse file: {exc}"]

    sets_master_port = _sets_master_port(tree)
    errors: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if isinstance(function, ast.Attribute):
            name = function.attr
        elif isinstance(function, ast.Name):
            name = function.id
        else:
            continue
        if name != "init_process_group" or _argument(node, "store") is not None:
            continue
        init_method = _argument(node, "init_method")
        if init_method is None:
            owns_rendezvous = _argument(node, "rank") is not None or _argument(node, "world_size") is not None
            if not owns_rendezvous and not sets_master_port:
                continue
            used = "the default env:// rendezvous (MASTER_PORT)"
        else:
            prefix = _literal_prefix(init_method)
            if prefix is None or prefix.startswith("file://"):
                continue
            used = f"{prefix.split('//', 1)[0]}// rendezvous" if "//" in prefix else f"init_method {prefix!r}"
        errors.append(
            f"{path}:{node.lineno}:{node.col_offset + 1}: init_process_group uses {used}; pass "
            'init_method=f"file://{tmp_path}/rendezvous" or store= so no TCP port is picked in advance'
        )
    return errors


def main(argv: list[str] | None = None) -> int:
    """Lint Python paths; return 1 for violations and 2 for invalid input paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="Python files or directories to check.")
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
    errors = [error for path in sorted(files) for error in lint_source(path.read_bytes(), path)]
    if errors:
        print("\n".join(errors), file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
