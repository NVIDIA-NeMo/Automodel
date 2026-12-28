# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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


import base64
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

_WORKFLOWS = Path(__file__).resolve().parents[4] / ".github/workflows"
# RecursiveSI's generated 20x20 logo from PR #4461, absent from trusted navigation.
_PROVIDER_WEBP = (
    "UklGRg4BAABXRUJQVlA4TAIBAAAvE8AEEHU4biRJkc5/d+97UhwNeVC9GAHHtrVjz2/bZmfbtm3/HWJO"  # pragma: allowlist secret
    "IaVtjiFtViagWaRN9edV4LaNkvEx/CJJQMEyll82TCpPNjdEqvp5CSsyvNrMyd1LIOLJO024tcgTsB6O"  # pragma: allowlist secret
    "Af9OsSBlFdA6yR7nFsDp19qNrSkA+Z3UOmdez9PXFSot+tY5BEzA7fkETh+0UDwGKKD1jzkWA4Rdf94o"  # pragma: allowlist secret
    "EDjtflKwf0wx2HGlOB8QZk0COsYWM8RNGJNcmwGWVxUZtFoniqokDEel2R1ihmRTDANPVRAqoA32Lazv"  # pragma: allowlist secret
    "xIgS8ujdt3INmILzaPTf9Abl8+NWgnXw9qkg8P7+aP0vkwJPXwI="  # pragma: allowlist secret
)
_PROVIDER_ICON = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20">'
    f'<image width="20" height="20" href="data:image/webp;base64,{_PROVIDER_WEBP}"/></svg>'
)


def _run_pr_navigation(workspace: Path) -> subprocess.CompletedProcess[str]:
    workflow = yaml.safe_load((_WORKFLOWS / "fern-docs-preview.yml").read_text())
    step = next(
        step for step in workflow["jobs"]["preview"]["steps"] if step["name"] == "Use validated PR nightly navigation"
    )
    script = step["run"].split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    return subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=workspace,
        env={"RUNNER_TEMP": str(workspace / "runner")},
        capture_output=True,
        text=True,
    )


def test_preview_preserves_trusted_navigation_targets(tmp_path: Path) -> None:
    """PR navigation is used while trusted config and fallback content are retained."""
    trusted = {
        "fern/versions/nightly.yml": (
            "navigation:\n  - page: Old\n    path: ../../old/page.mdx\n  - folder: ../product-docs/reference\n"
        ),
        "fern/versions/v0.5.yml": "trusted archived navigation",
        "fern/docs.yml": "trusted site configuration",
        "fern/components/Badge.tsx": "trusted component",
        "old/page.mdx": "![diagram](./diagram.png)",
        "old/diagram.png": "trusted image",
        "deleted.mdx": "deleted in PR",
        "unchanged.mdx": "original text",
    }
    proposed = {
        "fern/versions/nightly.yml": (
            "navigation:\n  - section: Tutorials\n    skip-slug: true\n    contents:\n"
            "      - page: New\n        path: ../../new/page.mdx\n        slug: recipes-e2e-examples/new\n"
            "  - folder: ../product-docs/reference\n"
        ),
        "fern/versions/v0.5.yml": "PR archived navigation must not be used",
        "fern/components/Badge.tsx": "PR component must not be used",
        "fern/docs.yml": "PR configuration must not be used",
        "new/page.mdx": "moved page",
        "unchanged.mdx": "updated text",
        "injected.py": "PR code must not be copied",
        ".hidden.mdx": "hidden content must not be copied",
    }
    for source, files in (("trusted-source", trusted), ("pr-source", proposed)):
        for name, content in files.items():
            path = tmp_path / source / "docs" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
    # Record a base and a PR commit so the historical deletion logic can be
    # exercised against this fixture as well as the fixed workflow.
    pr = tmp_path / "pr-source"
    shutil.rmtree(pr / "docs")
    shutil.copytree(tmp_path / "trusted-source/docs", pr / "docs")
    git = ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Test", "-c", "user.email=test@example.com"]
    for args in (
        ["init", "-q"],
        ["add", "."],
        ["commit", "-qm", "base"],
        ["update-ref", "refs/remotes/origin/main", "HEAD"],
    ):
        subprocess.run([*git, *args], cwd=pr, check=True, capture_output=True)
    shutil.rmtree(pr / "docs")
    for name, content in proposed.items():
        path = pr / "docs" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    for args in (["add", "-A"], ["commit", "-qm", "move docs"]):
        subprocess.run([*git, *args], cwd=pr, check=True, capture_output=True)
    workflow = yaml.safe_load((_WORKFLOWS / "fern-docs-preview.yml").read_text())
    step = next(step for step in workflow["jobs"]["preview"]["steps"] if step["name"] == "Prepare preview docs")
    subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=tmp_path,
        env={**os.environ, "RUNNER_TEMP": str(tmp_path / "runner")},
        check=True,
        capture_output=True,
        text=True,
    )
    preview = tmp_path / "runner/fern-preview/docs"
    for name, content in trusted.items():
        assert (preview / name).read_text() == ("updated text" if name == "unchanged.mdx" else content)
    assert (preview / "new/page.mdx").read_text() == "moved page"
    for excluded in ("injected.py", ".hidden.mdx"):
        assert not (preview / excluded).exists()

    result = _run_pr_navigation(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert yaml.safe_load((preview / "fern/versions/nightly.yml").read_text()) == yaml.safe_load(
        proposed["fern/versions/nightly.yml"]
    )
    for name in ("fern/docs.yml", "fern/versions/v0.5.yml", "fern/components/Badge.tsx"):
        assert (preview / name).read_text() == trusted[name]


def test_preview_drops_legacy_redirects_that_shadow_new_pages(tmp_path: Path) -> None:
    preview = tmp_path / "runner/fern-preview/docs"
    destination = preview / "fern/versions/nightly.yml"
    destination.parent.mkdir(parents=True)
    navigation = "navigation:\n  - page: BF16\n    path: ../../model.mdx\n"
    destination.write_text(navigation)
    (preview / "model.mdx").write_text("---\nslug: model-coverage/org/Model-BF16\n---\nBF16 page\n")
    stale = {"source": "/nemo/automodel/nightly/model-coverage/org/Model-BF16", "destination": "/old"}
    retained = {"source": "/nemo/automodel/nightly/old-guide", "destination": "/guide"}
    trusted = {"title": "Trusted", "js": ["./trusted.js"], "redirects": [stale, retained]}
    (preview / "fern/docs.yml").write_text(yaml.safe_dump(trusted))
    source = tmp_path / "pr-source/docs/fern/versions/nightly.yml"
    source.parent.mkdir(parents=True)
    source.write_text(navigation)
    (source.parent.parent / "docs.yml").write_text("js: ['https://untrusted.example/code.js']\n")

    result = _run_pr_navigation(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert yaml.safe_load((preview / "fern/docs.yml").read_text()) == {**trusted, "redirects": [retained]}


@pytest.mark.parametrize("icon", [_PROVIDER_ICON, "fa-solid fa-book"])
def test_preview_preserves_new_provider_logos_and_trusted_icons(tmp_path: Path, icon: str) -> None:
    preview = tmp_path / "runner/fern-preview/docs"
    destination = preview / "fern/versions/nightly.yml"
    destination.parent.mkdir(parents=True)
    destination.write_text('navigation:\n  - section: Existing\n    icon: "fa-solid fa-book"\n')
    (preview / "fern/docs.yml").write_text("trusted site configuration")
    proposed = {"navigation": [{"section": "RecursiveSI", "slug": "recursivesi", "icon": icon}]}
    source = tmp_path / "pr-source/docs/fern/versions/nightly.yml"
    source.parent.mkdir(parents=True)
    source.write_text(yaml.safe_dump(proposed))

    result = _run_pr_navigation(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert yaml.safe_load(destination.read_text()) == proposed
    assert (preview / "fern/docs.yml").read_text() == "trusted site configuration"


@pytest.mark.parametrize(
    "proposed",
    [
        "navigation:\n  - page: Private\n    path: ../../../../private.mdx\n",
        "navigation:\n  - page: Private\n    path: /proc/self/environ\n",
        "navigation:\n  - page: Remote\n    path: https://example.com/page.mdx\n",
        "navigation:\n  - page: Config\n    path: ../docs.yml\n",
        "navigation:\n  - page: Symlink\n    path: ../../link.mdx\n",
        "navigation:\n  - folder: /proc/self\n",
        "navigation:\n  - section: Unsafe\n    icon: ../../../../private.svg\n",
        "navigation: []\njs: ../../../../private.js\n",
        "navigation:\n  - page: Safe\n    path: ../../safe.mdx\n    api: malicious\n",
        "navigation: &cycle\n  - section: Recursive\n    contents: *cycle\n",
        "!!python/object/apply:os.system ['touch injected']",
    ]
    + [
        pytest.param(yaml.safe_dump({"navigation": [{"section": "Unsafe", "icon": icon}]}), id=name)
        for name, icon in [
            ("non-string", 123),
            ("remote-svg", "https://example.com/icon.svg"),
            ("event-handler", _PROVIDER_ICON.replace('<image width="20"', '<image onload="alert(1)" width="20"')),
            ("script-element", _PROVIDER_ICON.replace("</svg>", "<script>alert(1)</script></svg>")),
            ("svg-data-uri", _PROVIDER_ICON.replace("data:image/webp", "data:image/svg+xml")),
            (
                "remote-image",
                _PROVIDER_ICON.replace(f"data:image/webp;base64,{_PROVIDER_WEBP}", "https://example.com/icon.webp"),
            ),
            ("invalid-base64", _PROVIDER_ICON.replace(_PROVIDER_WEBP, "a")),
            ("excess-padding", _PROVIDER_ICON.replace(_PROVIDER_WEBP, _PROVIDER_WEBP + "=")),
            (
                "svg-disguised-as-webp",
                _PROVIDER_ICON.replace(_PROVIDER_WEBP, base64.b64encode(b"<svg onload='alert(1)'/>").decode()),
            ),
            (
                "truncated-webp",
                _PROVIDER_ICON.replace(
                    _PROVIDER_WEBP, base64.b64encode(base64.b64decode(_PROVIDER_WEBP)[:-2]).decode()
                ),
            ),
            ("oversized", _PROVIDER_ICON.replace(_PROVIDER_WEBP, "A" * (16 * 1024))),
        ]
    ],
)
def test_preview_rejects_unsafe_navigation(tmp_path: Path, proposed: str) -> None:
    preview = tmp_path / "runner/fern-preview/docs"
    destination = preview / "fern/versions/nightly.yml"
    destination.parent.mkdir(parents=True)
    original = "navigation:\n  - page: Safe\n    path: ../../safe.mdx\n"
    destination.write_text(original)
    (preview / "safe.mdx").write_text("safe page")
    (preview / "fern/docs.yml").write_text("trusted config")
    private = tmp_path / "runner/private.mdx"
    private.write_text("SENTINEL_SECRET")
    (preview / "link.mdx").symlink_to(private)
    source = tmp_path / "pr-source/docs/fern/versions/nightly.yml"
    source.parent.mkdir(parents=True)
    source.write_text(proposed)

    result = _run_pr_navigation(tmp_path)

    assert result.returncode != 0
    assert destination.read_text() == original
    assert "SENTINEL_SECRET" not in result.stdout + result.stderr
    assert not (tmp_path / "injected").exists()


def test_docs_check_runs_on_every_pr_mirror_regardless_of_the_code_ci_skip() -> None:
    """A docs-only PR skips code CI, so the docs tool must run with no path filter, condition, or dependency."""
    workflow = yaml.safe_load((_WORKFLOWS / "fern-docs-ci.yml").read_text())
    # PyYAML reads the bare `on` key as a boolean.
    assert workflow[True] == {"push": {"branches": ["pull-request/[0-9]+"]}}
    job = workflow["jobs"]["check"]
    assert "if" not in job
    assert "needs" not in job
    commands = [step["run"] for step in job["steps"] if "run" in step and "if" not in step]
    assert "uv run --script tools/docs/check_docs.py" in commands


@pytest.mark.parametrize("job", ["linting", "import_linting", "type_checking"])
def test_code_lint_jobs_use_docs_only_preflight(job: str) -> None:
    """All code lint jobs honor the same docs-only decision as training CI."""
    workflow = yaml.safe_load((_WORKFLOWS / "cicd-main.yml").read_text())
    assert "pre-flight" in workflow["jobs"][job]["needs"]
    assert workflow["jobs"][job]["if"] == "needs.pre-flight.outputs.docs_only != 'true'"


@pytest.mark.parametrize(
    ("docs_only", "preflight", "results", "expected"),
    [
        ("true", "success", ("skipped", "skipped", "skipped"), 0),
        ("false", "success", ("success", "success", "success"), 0),
        ("false", "success", ("skipped", "skipped", "skipped"), 1),
        ("", "failure", ("skipped", "skipped", "skipped"), 1),
        ("true", "cancelled", ("skipped", "skipped", "skipped"), 1),
        ("true", "success", ("failure", "skipped", "skipped"), 1),
        ("true", "success", ("skipped", "cancelled", "skipped"), 1),
        ("false", "success", ("success", "success", "failure"), 1),
    ],
)
def test_lint_gate_accepts_only_success_or_intentional_docs_skip(
    docs_only: str, preflight: str, results: tuple[str, str, str], expected: int
) -> None:
    """Run the actual aggregate gate with passing, skipped, and failed jobs."""
    workflow = yaml.safe_load((_WORKFLOWS / "cicd-main.yml").read_text())
    job = workflow["jobs"]["Nemo_Linting_Test"]
    assert "pre-flight" in job["needs"]
    assert job["if"] == "always()"
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", job["steps"][0]["run"]],
        env={
            **os.environ,
            "PRE_FLIGHT_RESULT": preflight,
            "DOCS_ONLY": docs_only,
            "LINTING_RESULT": json.dumps({"result": results[0]}),
            "IMPORT_LINTING_RESULT": json.dumps({"result": results[1]}),
            "TYPE_CHECKING_RESULT": json.dumps({"result": results[2]}),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == expected, result.stdout + result.stderr


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("symlink", [None, "tools", "tools/docs", "tools/docs/build/coverage_tables.py"])
def test_preview_generator_uses_trusted_docs_tool_and_rejects_symlinks(
    tmp_path: Path, symlink: str | None, legacy: bool
) -> None:
    relative = "tests/ci_tests/utils/sync_model_coverage_tables.py" if legacy else "tools/docs/build/coverage_tables.py"
    trusted = tmp_path / f"trusted-source/{relative}"
    trusted.parent.mkdir(parents=True)
    trusted.write_text(
        "def _sync_tables(root, *, check):\n"
        "    assert check is False\n"
        "    (root / 'generated').write_text('trusted generator')\n"
    )
    pr = tmp_path / "pr-source"
    for directory in ("tests", "examples", "nemo_automodel/_transformers", "docs"):
        (pr / directory).mkdir(parents=True)
    if not symlink:
        catalog = pr / "tools/docs/catalog.py"
        catalog.parent.mkdir(parents=True, exist_ok=True)
        catalog.write_text('_DOC_ARCH_ALIASES = {"Example": "ExampleArchitecture"}\n')
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "sync_model_coverage_tables.py"
    sentinel.write_text("original outside file")
    if symlink:
        link = pr / symlink
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(sentinel if link.suffix == ".py" else outside)
    else:
        proposed = pr / "tools/docs/build/coverage_tables.py"
        proposed.parent.mkdir(parents=True, exist_ok=True)
        proposed.write_text("raise RuntimeError('untrusted generator must not execute')\n")

    workflow = yaml.safe_load((_WORKFLOWS / "fern-docs-preview.yml").read_text())
    step = next(
        step
        for step in workflow["jobs"]["preview"]["steps"]
        if step["name"] == "Generate model coverage tables with trusted tooling"
    )
    result = subprocess.run(["bash", "-e", "-c", step["run"]], cwd=tmp_path, capture_output=True, text=True)

    assert sentinel.read_text() == "original outside file"
    if symlink:
        assert result.returncode != 0
        assert not (pr / "generated").exists()
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert (pr / "generated").read_text() == "trusted generator"
        if legacy:
            assert (pr / "tests/unit_tests/_transformers/test_doc_coverage.py").read_text() == catalog.read_text()


@pytest.mark.parametrize("legacy", [True, False])
def test_preview_styles_use_trusted_tool_across_directory_migration(tmp_path: Path, legacy: bool) -> None:
    relative = "tools/apply_fern_code_styles.py" if legacy else "tools/docs/build/code_styles.py"
    trusted = tmp_path / f"trusted-source/{relative}"
    trusted.parent.mkdir(parents=True)
    trusted.write_text(
        "import sys\nfrom pathlib import Path\n"
        "assert sys.argv[1] == '--repo-root'\n"
        "(Path(sys.argv[2]) / 'styled').write_text('trusted styles')\n"
    )
    preview = tmp_path / "runner/fern-preview"
    preview.mkdir(parents=True)
    workflow = yaml.safe_load((_WORKFLOWS / "fern-docs-preview.yml").read_text())
    step = next(
        step
        for step in workflow["jobs"]["preview"]["steps"]
        if step["name"] == "Style generated pages with trusted tooling"
    )
    result = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=tmp_path,
        env={**os.environ, "RUNNER_TEMP": str(tmp_path / "runner")},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert (preview / "styled").read_text() == "trusted styles"
