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

"""Reject ``typing.Any`` unless the line opts out with ``# noqa: ANN401``.

``Any`` turns type checking off for every value it touches, and the gap spreads
silently: a type checker accepts any operation on an ``Any`` value and any
argument passed where ``Any`` is expected. Spell the contract instead, with a
concrete type, a ``Protocol``, a ``TypedDict``, a ``TypeVar`` or a union.

Every reference to ``typing.Any`` or ``typing_extensions.Any`` is reported:
parameter, return, variable and attribute annotations, nested arguments such as
``dict[str, Any]``, quoted annotations, type comments, aliases, ``cast`` and
``TypeVar`` bounds. Ruff's ``ANN401`` covers only a bare ``Any`` parameter or
return annotation, hence this checker.

The one exemption is a bare ``Any`` annotation on ``*args`` or ``**kwargs``, as
with Ruff's ``allow-star-arg-any``: arguments forwarded unchanged to another
callable could only be typed with a ``TypedDict`` and ``Unpack`` per callee.
``*args: list[Any]`` or ``**kwargs: Any | None`` is still reported.

When a value is genuinely opaque, opt the line out, optionally with a reason::

    def forward(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - mirrors the wrapped module

The opt-out covers only the physical line that contains ``Any``; there is no
file-level form. It reuses Ruff's code for the same rule, so one comment
satisfies both tools, and is parsed the way Ruff parses ``# noqa`` codes. An
opt-out on a line with no reported ``Any`` is itself reported as unused.
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATHS = ("app.py", "nemo_automodel", "examples", "scripts", "tools", "tutorials")
NOQA_CODE = "ANN401"
ANY_MESSAGE = "typing.Any is not allowed"
UNUSED_MESSAGE = f"unused `# noqa: {NOQA_CODE}`: this line has no reported typing.Any"

HINT = (
    "typing.Any disables type checking for every value it reaches. Use a precise type, "
    "a Protocol, a TypedDict, a TypeVar or a union. If the value is genuinely opaque, "
    f"append `# noqa: {NOQA_CODE}` to the line that contains Any."
)

_TYPING_MODULES = frozenset({"typing", "typing_extensions"})
_NOQA = re.compile(r"#\s*noqa\s*:(?P<codes>[^#]*)", re.IGNORECASE)
_RULE_CODE = re.compile(r"[A-Z]+[0-9]+")


@dataclass(frozen=True)
class LintError:
    """A lint failure with source location."""

    path: Path
    line: int
    col: int
    message: str


def _noqa_lines(source: bytes) -> set[int]:
    """Return the lines whose comments list ``ANN401`` in a ``# noqa:`` directive.

    Like Ruff, codes are read up to the first token that is not an uppercase rule
    code, so ``# noqa: ANN401 - reason`` lists ``ANN401`` and ``# noqa: ANN401:`` lists nothing.
    """
    lines: set[int] = set()
    for token in tokenize.tokenize(io.BytesIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        for match in _NOQA.finditer(token.string):
            for code in re.split(r"[\s,]+", match["codes"].strip()):
                if not _RULE_CODE.fullmatch(code):
                    break
                if code == NOQA_CODE:
                    lines.add(token.start[0])
    return lines


def _typing_bindings(tree: ast.Module) -> tuple[frozenset[str], frozenset[str]]:
    """Return the local names bound to ``Any`` and to the typing modules by imports in any scope."""
    any_names: set[str] = set()
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in _TYPING_MODULES and node.level == 0:
            for alias in node.names:
                if alias.name in ("Any", "*"):
                    any_names.add(alias.asname or "Any")
        elif isinstance(node, ast.Import):
            modules.update(alias.asname or alias.name for alias in node.names if alias.name in _TYPING_MODULES)
    return frozenset(any_names), frozenset(modules)


class _AnyVisitor(ast.NodeVisitor):
    """Collect the positions of ``typing.Any`` references, including quoted type expressions."""

    def __init__(self, any_names: frozenset[str], modules: frozenset[str]) -> None:
        self.any_names = any_names
        self.modules = modules
        self.positions: set[tuple[int, int]] = set()

    def _is_any(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id in self.any_names
        return (
            isinstance(node, ast.Attribute)
            and node.attr == "Any"
            and isinstance(node.value, ast.Name)
            and node.value.id in self.modules
        )

    def _is_typing_call(self, node: ast.Call, name: str) -> bool:
        func = node.func
        if isinstance(func, ast.Name):
            return func.id == name
        return (
            isinstance(func, ast.Attribute)
            and func.attr == name
            and isinstance(func.value, ast.Name)
            and func.value.id in self.modules
        )

    def visit_Name(self, node: ast.Name) -> None:
        """Record a name bound to ``Any`` by ``from typing import Any``."""
        if self._is_any(node):
            self.positions.add((node.lineno, node.col_offset))

    def visit_Attribute(self, node: ast.Attribute) -> None:
        """Record ``typing.Any`` spelled through a module import."""
        if self._is_any(node):
            self.positions.add((node.lineno, node.col_offset))
        else:
            self.generic_visit(node)

    def _visit_type(self, node: ast.expr | None) -> None:
        """Visit a type expression, including the quoted forward references inside it."""
        if node is not None:
            self._scan_quoted(node, None)
            self.visit(node)

    def _scan_quoted(self, node: ast.AST, at: tuple[int, int] | None) -> None:
        """Record ``Any`` in the quoted parts of a type expression.

        ``at`` is the position of the enclosing quoted text, or ``None`` for source code, whose
        names the regular visit records at their own positions. ``Literal`` values and
        ``Annotated`` metadata are values, not types, so their strings are not parsed.
        """
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            self._visit_text(node.value, at or (node.lineno, node.col_offset), mode="eval")
            return
        if at is not None and self._is_any(node):
            self.positions.add(at)
            return
        children: list[ast.AST] = list(ast.iter_child_nodes(node))
        if isinstance(node, ast.Subscript):
            container = ""
            if isinstance(node.value, ast.Name):
                container = node.value.id
            elif isinstance(node.value, ast.Attribute):
                container = node.value.attr
            elements = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
            if container == "Literal":
                elements = []
            elif container == "Annotated":
                elements = elements[:1]
            children = [node.value, *elements]
        for child in children:
            self._scan_quoted(child, at)

    def _visit_text(self, text: str, at: tuple[int, int], *, mode: str) -> None:
        """Record ``Any`` inside a quoted annotation or type comment at the position of its text."""
        try:
            parsed = ast.parse(text.strip(), mode=mode)
        except SyntaxError:
            return  # Not a type expression; ty reports invalid forward references.
        self._scan_quoted(parsed, at)

    def _visit_type_comment(self, comment: str | None, line: int, *, mode: str = "eval") -> None:
        if comment and not comment.strip().startswith("ignore"):
            self._visit_text(comment, (line, 0), mode=mode)

    def _is_bare_any(self, node: ast.expr | None) -> bool:
        """Return whether an annotation is exactly ``Any``, quoted or not."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                node = ast.parse(node.value.strip(), mode="eval").body
            except SyntaxError:
                return False
        return node is not None and self._is_any(node)

    def visit_arg(self, node: ast.arg) -> None:
        """Check a parameter annotation and its type comment."""
        self._visit_type(node.annotation)
        self._visit_type_comment(node.type_comment, node.lineno)

    def visit_arguments(self, node: ast.arguments) -> None:
        """Check every parameter, except a bare ``Any`` annotation on ``*args`` or ``**kwargs``."""
        for arg in (*node.posonlyargs, *node.args, *node.kwonlyargs):
            self.visit(arg)
        for arg in (node.vararg, node.kwarg):
            if arg is None:
                continue
            if self._is_bare_any(arg.annotation):
                self._visit_type_comment(arg.type_comment, arg.lineno)
            else:
                self.visit(arg)
        for default in (*node.defaults, *node.kw_defaults):
            if default is not None:
                self.visit(default)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        """Check the return annotation and the signature type comment, then the rest of the function."""
        self._visit_type(node.returns)
        self._visit_type_comment(node.type_comment, node.lineno, mode="func_type")
        for child in (*node.decorator_list, node.args, *node.body):
            self.visit(child)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        """Check a variable annotation; the value of an explicit ``TypeAlias`` is a type expression too."""
        self._visit_type(node.annotation)
        self.visit(node.target)
        annotation = node.annotation
        is_alias = (isinstance(annotation, ast.Name) and annotation.id == "TypeAlias") or (
            isinstance(annotation, ast.Attribute) and annotation.attr == "TypeAlias"
        )
        if is_alias:
            self._visit_type(node.value)
        elif node.value is not None:
            self.visit(node.value)

    def visit_Assign(self, node: ast.Assign) -> None:
        """Check the type comment of an assignment."""
        self._visit_type_comment(node.type_comment, node.lineno)
        self.generic_visit(node)

    def visit_For(self, node: ast.For | ast.AsyncFor | ast.With | ast.AsyncWith) -> None:
        """Check the type comment of a loop or ``with`` statement."""
        self._visit_type_comment(node.type_comment, node.lineno)
        self.generic_visit(node)

    visit_AsyncFor = visit_For
    visit_With = visit_For
    visit_AsyncWith = visit_For

    def visit_Call(self, node: ast.Call) -> None:
        """Parse quoted types passed to ``cast`` and to ``TypeVar`` bounds and constraints."""
        if self._is_typing_call(node, "cast") and node.args:
            self._visit_type(node.args[0])
            for child in (*node.args[1:], *node.keywords):
                self.visit(child)
        elif self._is_typing_call(node, "TypeVar"):
            for argument in node.args[1:]:
                self._visit_type(argument)
            for keyword in node.keywords:
                if keyword.arg == "bound":
                    self._visit_type(keyword.value)
                else:
                    self.visit(keyword)
        else:
            self.generic_visit(node)


def lint_source(source: str | bytes, path: Path) -> list[LintError]:
    """Lint Python source as if it came from ``path``.

    Pass ``bytes`` when reading from disk so ``ast`` and ``tokenize`` honor BOMs and
    ``# -*- coding -*-`` cookies. A file that does not parse is reported, not skipped.
    """
    data = source.encode() if isinstance(source, str) else source
    try:
        tree = ast.parse(data, filename=str(path), type_comments=True)
        suppressed = _noqa_lines(data)
    except (SyntaxError, ValueError, tokenize.TokenError) as exc:  # ValueError: null bytes on Python < 3.12
        line = getattr(exc, "lineno", None) or 1
        return [LintError(path, line, 0, f"cannot parse file: {exc.__class__.__name__}: {exc}")]
    visitor = _AnyVisitor(*_typing_bindings(tree))
    visitor.visit(tree)
    errors = [LintError(path, line, col, ANY_MESSAGE) for line, col in visitor.positions if line not in suppressed]
    used = {line for line, _ in visitor.positions}
    errors += [LintError(path, line, 0, UNUSED_MESSAGE) for line in suppressed - used]
    return sorted(errors, key=lambda error: (error.line, error.col))


def lint_file(path: Path) -> list[LintError]:
    """Lint a single Python file."""
    return lint_source(path.read_bytes(), path)


def collect_python_files(paths: list[Path]) -> list[Path]:
    """Expand files and directories into the Python files to lint."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(p for p in path.rglob("*.py") if p.is_file()))
        elif path.suffix == ".py":
            files.append(path)
    return files


def format_errors(errors: list[LintError], automodel_dir: Path) -> str:
    """Format lint errors for CLI output."""
    lines = [f"{_relative_path(e.path, automodel_dir)}:{e.line}:{e.col + 1}: {e.message}" for e in errors]
    if any(e.message == ANY_MESSAGE for e in errors):
        lines += ["", HINT]
    return "\n".join(lines)


def _relative_path(path: Path, automodel_dir: Path) -> Path:
    try:
        return path.resolve().relative_to(automodel_dir.resolve())
    except ValueError:
        return path


def main(argv: list[str] | None = None) -> int:
    """Run the linter. Exit 1 on violations, 2 when there was nothing valid to lint."""
    parser = argparse.ArgumentParser(description=f"Reject typing.Any unless the line carries `# noqa: {NOQA_CODE}`.")
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help=f"Files or directories to lint. Defaults to: {', '.join(DEFAULT_PATHS)}.",
    )
    parser.add_argument("--automodel-dir", type=Path, default=Path.cwd(), help="Path to the AutoModel repository root.")
    args = parser.parse_args(argv)

    automodel_dir = args.automodel_dir.resolve()
    if args.paths:
        paths = [path.resolve() for path in args.paths]
        missing = [path for path in paths if not path.exists()]
        if missing:
            print("error: no such path(s): " + ", ".join(str(path) for path in missing), file=sys.stderr)
            return 2
    else:
        if not (automodel_dir / "nemo_automodel").is_dir():
            print(
                f"error: {automodel_dir} is not an AutoModel checkout (no nemo_automodel/); pass --automodel-dir",
                file=sys.stderr,
            )
            return 2
        paths = [automodel_dir / name for name in DEFAULT_PATHS if (automodel_dir / name).exists()]

    files = collect_python_files(paths)
    if not files:
        print("error: no Python files to lint under " + ", ".join(str(path) for path in paths), file=sys.stderr)
        return 2

    errors = [error for path in files for error in lint_file(path)]
    if errors:
        print(format_errors(errors, automodel_dir), file=sys.stderr)
        return 1

    print(f"Linted {len(files)} Python file(s) for typing.Any.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
