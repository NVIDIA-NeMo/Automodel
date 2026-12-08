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

#!/usr/bin/env python3
"""Check whether every HF model and dataset referenced by a recipe YAML is
already present in the local Hugging Face caches: models in ``$HF_HOME/hub/``,
prepared datasets in ``$HF_HOME/datasets/``.

Pure inspection — never downloads, never modifies the cache. Answers one
yes/no question via exit code: "should the caller flip HF_HUB_OFFLINE=0?"

Exit codes:
    0   YES  a cache miss was affirmatively detected (at least one referenced
             model or dataset is not cached); caller should go online
    1   NO   everything else — all repos cached, HF_HOME unset, recipe file
             missing, unexpected exception, ... — caller preserves default

The inversion (0 = "please act") lets the caller shell reduce to::

    python3 hf_cache_check.py --config <recipe> && export HF_HUB_OFFLINE=0
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Iterable

import yaml

# Keys under which recipe YAMLs declare HF repo IDs. Covers:
#   - model.pretrained_model_name_or_path
#   - processor.pretrained_model_name_or_path (VLM)
#   - ci.checkpoint_robustness.model.pretrained_model_name_or_path
#   - ci.checkpoint_robustness.tokenizer_name
#   - any future nested block using the same keys
REPO_ID_KEYS = ("pretrained_model_name_or_path", "tokenizer_name")

# Keys under which recipe YAMLs pass HF dataset IDs to ``datasets.load_dataset``:
#   - dataset.dataset_name (LLM builders, e.g. make_squad_dataset)
#   - dataset.path_or_dataset (VLM builders), dataset.path_or_dataset_id
#   - dataset.schema_dataset (make_spider_dataset's schema table)
#   - the same keys under validation_dataset and other blocks
DATASET_ID_KEYS = ("dataset_name", "path_or_dataset", "path_or_dataset_id", "schema_dataset")

# Builders load values with these suffixes as local data files (e.g. ``data/tulu3_sft.jsonl``).
DATA_FILE_SUFFIXES = (".json", ".jsonl", ".parquet", ".csv", ".tsv", ".txt", ".arrow")


def _walk_repo_ids(node: Any, keys: tuple[str, ...]) -> Iterable[str]:
    """Yield every string value in ``node`` reached via one of ``keys``."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in keys and isinstance(value, str):
                yield value
            else:
                yield from _walk_repo_ids(value, keys)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_repo_ids(item, keys)


def _is_hf_repo_id(value: str) -> bool:
    """Heuristic: exactly one ``/``, no leading ``/`` or ``.``, no whitespace."""
    if not value or value.startswith("/") or value.startswith("."):
        return False
    if any(ch.isspace() for ch in value):
        return False
    return value.count("/") == 1


def _load_recipe(recipe_path: Path) -> Any:
    """Parsed YAML of ``recipe_path`` (an empty mapping for an empty file)."""
    with recipe_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _extract_repo_ids(recipe_path: Path) -> list[str]:
    """Deduplicated, ordered list of HF-form model repo IDs referenced by ``recipe_path``."""
    values = _walk_repo_ids(_load_recipe(recipe_path), REPO_ID_KEYS)
    return list(dict.fromkeys(value for value in values if _is_hf_repo_id(value)))


def _extract_dataset_ids(recipe_path: Path) -> list[str]:
    """Deduplicated, ordered list of HF dataset IDs referenced by ``recipe_path``.

    Values naming a local data file (see ``DATA_FILE_SUFFIXES``) are not Hub IDs.
    """
    values = _walk_repo_ids(_load_recipe(recipe_path), DATASET_ID_KEYS)
    return list(
        dict.fromkeys(
            value for value in values if _is_hf_repo_id(value) and not value.lower().endswith(DATA_FILE_SUFFIXES)
        )
    )


def _repo_folder(repo_id: str) -> str:
    """Deterministic cache folder name (``models--<org>--<name>``).

    Prefers ``huggingface_hub.file_download.repo_folder_name`` when available so
    we stay locked to upstream's convention; falls back to the documented
    ``models--{org}--{name}`` form otherwise.
    """
    try:
        from huggingface_hub.file_download import repo_folder_name

        return repo_folder_name(repo_id=repo_id, repo_type="model")
    except Exception:
        return "models--" + repo_id.replace("/", "--")


def _has_snapshot(repo_dir: Path) -> bool:
    """A cache entry is usable iff ``snapshots/<rev>/`` holds tokenizer assets."""
    snapshots = repo_dir / "snapshots"
    if not snapshots.is_dir():
        return False
    for rev in snapshots.iterdir():
        if rev.is_dir() and any(next(rev.glob(p), None) for p in ("tokenizer*", "tekken.json", "vocab.*", "*.model")):
            return True
    return False


def _dataset_folder(dataset_id: str) -> str:
    """Folder of a dataset's prepared builders in the datasets cache (``<org>___<snake_case name>``).

    Uses the naming of ``datasets.load.CachedDatasetModuleFactory``, which is how
    ``load_dataset`` finds a Hub dataset when the Hub is offline.
    """
    from datasets.naming import camelcase_to_snakecase

    namespace, name = dataset_id.split("/")
    return f"{namespace}___{camelcase_to_snakecase(name)}"


def _has_prepared_dataset(dataset_dir: Path) -> bool:
    """A dataset loads offline iff its cache holds a ``<config>/<version>/<hash>/`` builder directory.

    The Hub cache's raw dataset files are not enough: offline ``load_dataset``
    reads only prepared builders, whatever revision the recipe requests.
    """
    return any(path.is_dir() for path in dataset_dir.glob("*/*/*"))


def check_cache(recipe_path: Path, hf_home: Path) -> tuple[list[str], list[str]]:
    """Return ``(cached, missing)`` for the recipe's model and dataset IDs.

    Model entries are repo IDs; dataset entries are ``datasets/<repo id>``.
    """
    hub_dir = hf_home / "hub"
    datasets_dir = hf_home / "datasets"
    cached: list[str] = []
    missing: list[str] = []
    for repo_id in _extract_repo_ids(recipe_path):
        repo_dir = hub_dir / _repo_folder(repo_id)
        (cached if _has_snapshot(repo_dir) else missing).append(repo_id)
    for dataset_id in _extract_dataset_ids(recipe_path):
        dataset_dir = datasets_dir / _dataset_folder(dataset_id)
        (cached if _has_prepared_dataset(dataset_dir) else missing).append(f"datasets/{dataset_id}")
    return cached, missing


EXIT_MISS_DETECTED = 0
EXIT_DO_NOTHING = 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="Recipe YAML path")
    args = parser.parse_args()

    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        print("[hf_cache_check] HF_HOME is not set; cannot verify cache", file=sys.stderr)
        return EXIT_DO_NOTHING
    if not args.config.is_file():
        print(f"[hf_cache_check] recipe not found: {args.config}", file=sys.stderr)
        return EXIT_DO_NOTHING

    cached, missing = check_cache(args.config, Path(hf_home))
    if missing:
        print(f"[hf_cache_check] miss in {hf_home}: {' '.join(missing)}")
        return EXIT_MISS_DETECTED
    print(f"[hf_cache_check] all {len(cached)} required models and datasets cached in {hf_home}")
    return EXIT_DO_NOTHING


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 - preflight must never leak a traceback as a "miss" signal
        print(f"[hf_cache_check] unexpected exception: {exc!r}", file=sys.stderr)
        sys.exit(EXIT_DO_NOTHING)
