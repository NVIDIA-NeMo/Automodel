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

"""Write retrieval datasets without changing the corpus they reference."""

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypeAlias

JSONValue: TypeAlias = str | int | float | bool | None | Sequence["JSONValue"] | Mapping[str, "JSONValue"]
JSONObject: TypeAlias = Mapping[str, JSONValue]


def get_doc_id(doc: JSONValue) -> str:
    """Read a document ID from a retrieval record.

    Args:
        doc: A raw ID or an object with an ID and optional metadata.

    Returns:
        The document ID as a string.

    Raises:
        ValueError: The document ID is missing.
    """
    raw_id = doc.get("id") if isinstance(doc, dict) else doc
    if raw_id is None:
        raise ValueError(f"Document entry is missing an id: {doc!r}")
    return str(raw_id)


def write_training_json(data: JSONObject, input_path: Path, output_path: Path) -> None:
    """Write training JSON atomically, rebasing local paths for the destination.

    Args:
        data: Training JSON containing the processed records.
        input_path: Original training JSON that owns the corpus references.
        output_path: Destination for the processed records.
    """
    # Match load_datasets: normalize ".." relative to the JSON path as supplied,
    # even if one of its parent directories is a symlink.
    source_dir = Path(os.path.abspath(input_path)).parent
    target_dir = Path(os.path.abspath(output_path)).parent
    if target_dir != source_dir and "corpus" in data:
        corpus = data["corpus"]
        entries = [corpus] if isinstance(corpus, dict) else corpus
        if not isinstance(entries, list):
            raise ValueError("corpus must be an object or a list of objects")
        relocated = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("Each corpus entry must be an object")
            path = entry.get("path")
            if path is not None and not isinstance(path, str):
                raise ValueError("Corpus path must be a string")
            if path and not Path(path).is_absolute() and "://" not in path:
                entry = {**entry, "path": os.path.relpath(source_dir / path, target_dir)}
            relocated.append(entry)
        data = {**data, "corpus": relocated[0] if isinstance(corpus, dict) else relocated}

    # A private staging directory lets ordinary file creation respect the
    # caller's umask without exposing a partially written dataset.
    with tempfile.TemporaryDirectory(dir=output_path.parent, prefix=f".{output_path.name}.") as staging:
        temporary_path = Path(staging) / output_path.name
        with temporary_path.open("x") as f:
            json.dump(data, f, indent=2)
        if output_path.is_file() and not output_path.is_symlink():
            temporary_path.chmod(output_path.stat().st_mode & 0o777)
        temporary_path.replace(output_path)
