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


# Over the default 5s budget on purpose: this module drives git through subprocesses over throwaway repositories.
# Shrink the work or the process count before raising this further.

import os
import shutil
from pathlib import Path

import pytest

from tools.docs.build.coverage_tables import _load_model_doc_catalog
from tools.docs.checks.navigation import (
    _validate_internal_links,
    _validate_provider_sections,
    _validate_published_training_routes,
    _validate_recipe_routes,
    _validate_redirects,
    _validate_release_navigation,
)

pytestmark = pytest.mark.timeout(70)


def test_regrouped_training_pages_preserve_published_urls():
    _validate_published_training_routes(Path(__file__).resolve().parents[5])


def test_model_release_docs_pages_exist_in_nightly_navigation():
    _validate_release_navigation(Path(__file__).resolve().parents[5])


def test_model_coverage_pages_use_provider_sections_and_checkpoint_slugs():
    _validate_provider_sections(Path(__file__).resolve().parents[5])


@pytest.mark.parametrize("checkpoint_slug", ["FLUX.1-dev", "Wrong-Checkpoint"])
def test_checkpoint_route_uses_metadata_while_preserving_the_source_path(tmp_path: Path, checkpoint_slug: str):
    repo_root = Path(__file__).resolve().parents[5]
    shutil.copytree(repo_root / "docs/model-coverage", tmp_path / "docs/model-coverage")
    for relative in ("docs/fern/docs.yml", "docs/fern/versions/nightly.yml"):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo_root / relative, destination)
    source_path = "docs/model-coverage/diffusion/black-forest-labs/flux.mdx"
    card = tmp_path / source_path
    old_slug = "slug: model-coverage/diffusion/black-forest-labs/FLUX.1-dev"
    document = card.read_text()
    assert old_slug in document
    card.write_text(
        document.replace(old_slug, f"slug: model-coverage/diffusion/black-forest-labs/{checkpoint_slug}", 1)
    )

    if checkpoint_slug == "FLUX.1-dev":
        _validate_provider_sections(tmp_path)
        _, _, catalog = _load_model_doc_catalog(tmp_path / "docs")
        model = next(model for model in catalog if model.source_path == source_path)
        assert model.title == "FLUX.1-dev"
        assert model.docs_page == "/model-coverage/diffusion/black-forest-labs/FLUX.1-dev"
        assert card.is_file()
    else:
        with pytest.raises(ValueError, match="page title 'FLUX.1-dev' does not match 'Wrong-Checkpoint'"):
            _validate_provider_sections(tmp_path)


def test_recipe_backed_model_sizes_have_exact_index_routes_and_one_card():
    _validate_recipe_routes(Path(__file__).resolve().parents[5])


def test_retired_model_routes_redirect_to_provider_indexes():
    _validate_redirects(Path(__file__).resolve().parents[5])


def test_docs_links_resolve_on_github_and_the_docs_site():
    _validate_internal_links(Path(__file__).resolve().parents[5])


def _write_link_fixture(root: Path, page_text: str) -> None:
    pages = {
        "index.mdx": page_text,
        "guides/install.mdx": "## Setup\n",
        "guides/github-only.md": "[Recipe](../../examples/recipe.yaml)\n",
        "orphan.mdx": "",
    }
    for relative, text in pages.items():
        path = root / "docs" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (root / "examples").mkdir()
    (root / "examples/recipe.yaml").write_text("")
    config = root / "docs/fern/versions/nightly.yml"
    config.parent.mkdir(parents=True)
    config.write_text(
        "navigation:\n"
        "  - page: Home\n    path: ../../index.mdx\n"
        "  - section: Guides\n    contents:\n      - page: Install\n        path: ../../guides/install.mdx\n"
    )


def test_relative_page_links_resolve_on_github_and_the_docs_site(tmp_path: Path) -> None:
    _write_link_fixture(
        tmp_path,
        "[Install](./guides/install.mdx#setup) [Recipe](https://github.com/NVIDIA-NeMo/Automodel)\n"
        '[Section](#setup) [Index](/get-started/llms.txt) <Card href="./guides/install.mdx" />\n'
        "`[Inline](/get-started/installation)`\n"
        "```md\n[Fenced](/get-started/installation)\n```\n",
    )

    _validate_internal_links(tmp_path)


@pytest.mark.parametrize(
    ("link", "error"),
    [
        ("/get-started/installation", "is a site path; link the page's source file instead"),
        ('<Card href="/get-started/installation" />', "is a site path"),
        ("./guides/missing.mdx", "does not resolve to a file"),
        ("./orphan.mdx", "is not a page in nightly navigation"),
        ("../examples/recipe.yaml", "leaves docs/; link repository files with a GitHub URL"),
    ],
)
def test_page_links_that_break_on_github_or_the_docs_site_are_rejected(tmp_path: Path, link: str, error: str) -> None:
    _write_link_fixture(tmp_path, link if link.startswith("<") else f"[Page]({link})\n")

    with pytest.raises(ValueError, match=error):
        _validate_internal_links(tmp_path)


def test_provider_index_links_must_reach_a_model_card(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[5]
    shutil.copytree(repo_root / "docs/model-coverage", tmp_path / "docs/model-coverage")
    for relative in ("docs/fern/docs.yml", "docs/fern/versions/nightly.yml"):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo_root / relative, destination)
    index = tmp_path / "docs/model-coverage/diffusion/black-forest-labs/index.mdx"
    index.write_text(index.read_text().replace("(./flux.mdx)", "(./flux-1-dev.mdx)", 1))

    with pytest.raises(ValueError, match="provider index link './flux-1-dev.mdx' does not reach a model card"):
        _validate_provider_sections(tmp_path)


@pytest.mark.parametrize(
    "source",
    [
        "docs/model-coverage/llm/wrong-provider/deep/preview.mdx",
        "docs/guides/shared-announcement.mdx",
    ],
)
def test_navigation_accepts_a_card_at_a_previously_shared_source_location(tmp_path: Path, source: str):
    repo_root = Path(__file__).resolve().parents[5]
    shutil.copytree(repo_root / "docs/model-coverage", tmp_path / "docs/model-coverage")
    for relative in ("docs/fern/docs.yml", "docs/fern/versions/nightly.yml"):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo_root / relative, target)
    current = "docs/model-coverage/diffusion/black-forest-labs/flux.mdx"
    card = tmp_path / current
    document = card.read_bytes()
    shared = tmp_path / source
    shared.parent.mkdir(parents=True, exist_ok=True)
    card.rename(shared)
    config = tmp_path / "docs/fern/versions/nightly.yml"
    config.write_text(
        config.read_text().replace("../../" + current.removeprefix("docs/"), "../../" + source.removeprefix("docs/"))
    )
    index = card.parent / "index.mdx"
    index.write_text(index.read_text().replace("(./flux.mdx)", f"({os.path.relpath(shared, index.parent)})", 1))

    _validate_provider_sections(tmp_path)
    _, _, catalog = _load_model_doc_catalog(tmp_path / "docs")

    model = next(model for model in catalog if model.source_path == source)
    assert model.model_type == "Diffusion"
    assert model.docs_page == "/model-coverage/diffusion/black-forest-labs/FLUX.1-dev"
    assert shared.read_bytes() == document
    assert not card.exists()


def test_local_checkpoint_card_cannot_claim_a_different_provider(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[5]
    shutil.copytree(repo_root / "docs/model-coverage", tmp_path / "docs/model-coverage")
    for relative in ("docs/fern/docs.yml", "docs/fern/versions/nightly.yml"):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo_root / relative, destination)
    card = tmp_path / "docs/model-coverage/llm/amazon/ergo.mdx"
    card.write_text(card.read_text().replace("checkpoint_publisher: amazon", "checkpoint_publisher: nvidia"))
    with pytest.raises(ValueError, match="does not match provider 'amazon'"):
        _validate_provider_sections(tmp_path)
