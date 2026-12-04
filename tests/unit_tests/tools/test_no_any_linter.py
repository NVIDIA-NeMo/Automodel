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
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from tools.lint_no_any import (
    ANY_MESSAGE,
    DEFAULT_PATHS,
    UNUSED_MESSAGE,
    collect_python_files,
    lint_file,
    lint_source,
    main,
)

MODULE = Path("nemo_automodel/components/example.py")


def _lint(source: str | bytes) -> list[tuple[int, str]]:
    if isinstance(source, str):
        source = textwrap.dedent(source)
    return [(error.line, error.message) for error in lint_source(source, MODULE)]


def _lines(source: str | bytes) -> list[int]:
    return [line for line, message in _lint(source) if message == ANY_MESSAGE]


# ------------------------------------------------------------------ what is reported


def test_rejects_parameter_and_return_annotations():
    assert _lines(
        """
        from typing import Any

        def f(x: Any, /, y: Any = None, *, z: Any) -> Any:
            return x
        """
    ) == [4, 4, 4, 4]


def test_allows_bare_any_on_star_args():
    """Like Ruff's ``allow-star-arg-any``: forwarded arguments would need a TypedDict and Unpack per callee."""
    source = """
        import typing
        from typing import Any

        def f(*args: Any, **kwargs: typing.Any) -> None:
            pass

        async def g(*args: "Any", **kwargs: "typing.Any") -> None:
            pass
        """
    assert _lint(source) == []


def test_rejects_any_nested_in_star_args():
    assert _lines(
        """
        from typing import Any

        def f(*args: list[Any], **kwargs: Any | None) -> None:
            pass

        def g(**kwargs: "dict[str, Any]") -> None:
            pass
        """
    ) == [4, 4, 7]


def test_opt_out_on_exempt_star_args_is_unused():
    assert _lint("from typing import Any\n\ndef f(*args: Any) -> None:  # noqa: ANN401\n    pass\n") == [
        (3, UNUSED_MESSAGE)
    ]


def test_rejects_nested_any():
    """Ruff's ANN401 misses these; they are most of the Any in practice."""
    assert _lines(
        """
        from typing import Any

        def f(batch: dict[str, Any], items: list[tuple[int, Any]]) -> Any | None:
            pass
        """
    ) == [4, 4, 4]


def test_rejects_variable_and_class_attribute_annotations():
    assert _lines(
        """
        from typing import Any

        state: dict[str, Any] = {}

        class Config:
            extra: Any = None

            def method(self):
                local: list[Any] = []
        """
    ) == [4, 7, 10]


def test_rejects_aliases_casts_and_typevar_bounds():
    assert _lines(
        """
        from typing import Any, TypeAlias, TypeVar, cast

        Implicit = dict[str, Any]
        Explicit: TypeAlias = "dict[str, Any]"
        T = TypeVar("T", bound="Any")
        value = cast("list[Any]", None)
        other = cast(Any, None)
        """
    ) == [4, 5, 6, 7, 8]


def test_rejects_quoted_annotations_at_the_string_position():
    source = 'from typing import Any\n\ndef f(x: "Any", y: list["dict[str, Any]"]) -> "Any":\n    pass\n'
    assert [(error.line, error.col) for error in lint_source(source, MODULE)] == [(3, 9), (3, 24), (3, 46)]


def test_rejects_any_in_type_comments():
    assert _lines(
        """
        from typing import Any

        x = None  # type: Any

        def f(a, b):
            # type: (int, Any) -> None
            pass
        """
    ) == [4, 6]


@pytest.mark.parametrize(
    "imports, spelling",
    [
        ("from typing import Any as Anything", "Anything"),
        ("from typing_extensions import Any", "Any"),
        ("import typing", "typing.Any"),
        ("import typing as t", "t.Any"),
        ("import typing_extensions as te", "te.Any"),
        ("from typing import *", "Any"),
    ],
)
def test_resolves_every_import_spelling(imports, spelling):
    assert _lines(f"{imports}\n\ndef f(x: {spelling}) -> None:\n    pass\n") == [3]


def test_rejects_any_imported_inside_a_function():
    assert _lines(
        """
        def f(x):
            from typing import Any

            y: Any = x
            return y
        """
    ) == [5]


# -------------------------------------------------------------- what is not reported


def test_ignores_the_import_and_unrelated_text():
    assert (
        _lint(
            '''
            """Any value is accepted."""
            from typing import Any, Literal

            def f(mode: Literal["Any"], label: str = "Any") -> None:
                """Any docstring."""
                # Any comment
                print("Any")
            '''
        )
        == []
    )


def test_ignores_annotated_metadata_and_unrelated_any_names():
    assert (
        _lint(
            """
            from typing import Annotated

            from mylib import Any

            def f(x: Annotated[int, "Any"], y: Any) -> None:
                pass
            """
        )
        == []
    )


# -------------------------------------------------------------------- opting out


@pytest.mark.parametrize(
    "comment",
    [
        "# noqa: ANN401",
        "# noqa: ANN401 - forwarded to an untyped third-party API",
        "# noqa:ANN401",
        "# NOQA: ANN401",
        "# noqa: E501, ANN401",
        "# noqa: E501 ANN401 reason",
        "# type: ignore[misc]  # noqa: ANN401",
        "# noqa: E501  # noqa: ANN401",
    ],
)
def test_noqa_ann401_opts_out_the_line(comment):
    assert _lint(f"from typing import Any\n\ndef f(**kwargs: Any) -> Any:  {comment}\n    pass\n") == []


@pytest.mark.parametrize(
    "comment",
    [
        "# noqa",
        "# noqa: E501",
        "# noqa: ANN401: reason",  # Ruff rejects this directive too.
        "# noqa: ann401",
        "# ruff: noqa: ANN401",
        "# ANN401",
    ],
)
def test_other_comments_do_not_opt_out(comment):
    assert _lines(f"from typing import Any\n\ndef f(x: Any) -> None:  {comment}\n    pass\n") == [3]


def test_opt_out_covers_only_its_physical_line():
    assert _lint(
        """
        from typing import Any

        def f(
            x: Any,  # noqa: ANN401 - opaque
            y: Any,
        ) -> None:
            pass
        """
    ) == [(6, ANY_MESSAGE)]


def test_file_level_opt_out_is_not_supported():
    assert _lines("# ruff: noqa: ANN401\nfrom typing import Any\n\nx: Any = None\n") == [4]


def test_reports_unused_opt_out():
    assert _lint("from typing import Any\n\nx: int = 0  # noqa: ANN401\n") == [(3, UNUSED_MESSAGE)]


def test_quoted_any_is_opted_out_on_the_string_line():
    assert _lint('from typing import Any\n\nx: "Any" = None  # noqa: ANN401\n') == []


# -------------------------------------------------------------------- robustness


def test_utf8_bom_is_linted_not_skipped():
    assert _lines(b"\xef\xbb\xbffrom typing import Any\nx: Any = 1\n") == [2]


@pytest.mark.parametrize("source", [b"x = 1\x00\n", b"def (:\n"])
def test_unparseable_source_is_reported(source):
    errors = lint_source(source, MODULE)
    assert len(errors) == 1
    assert errors[0].message.startswith("cannot parse file")


# ------------------------------------------------------------------------- main()


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_main_fails_on_missing_explicit_path(tmp_path):
    assert main([str(tmp_path / "nope.py")]) == 2


def test_main_fails_outside_a_checkout(tmp_path):
    """A wrong cwd must not turn the CI step into a silent no-op."""
    assert main(["--automodel-dir", str(tmp_path)]) == 2


def test_main_fails_when_nothing_to_lint(tmp_path):
    (tmp_path / "nemo_automodel").mkdir()
    assert main(["--automodel-dir", str(tmp_path)]) == 2


def test_main_exit_codes(tmp_path, capsys):
    clean = _write(tmp_path / "nemo_automodel" / "clean.py", "x: int = 1\n")
    assert main(["--automodel-dir", str(tmp_path)]) == 0

    bad = _write(tmp_path / "nemo_automodel" / "bad.py", "from typing import Any\nx: Any = 1\n")
    assert main(["--automodel-dir", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "nemo_automodel/bad.py:2:4: typing.Any is not allowed" in err
    assert "# noqa: ANN401" in err

    assert main([str(clean)]) == 0
    assert main([str(bad), str(clean)]) == 1


def test_shipped_tree_is_clean():
    """Guards the real tree, so a reintroduced Any fails unit tests too."""
    repo_root = Path(__file__).resolve().parents[3]
    paths = [repo_root / name for name in DEFAULT_PATHS]
    errors = [e for path in collect_python_files([p for p in paths if p.exists()]) for e in lint_file(path)]

    assert errors == []
