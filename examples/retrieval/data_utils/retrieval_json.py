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
from pathlib import Path
from typing import Any


def write_training_json(data: dict[str, Any], input_path: Path, output_path: Path) -> None:
    """Write training JSON atomically, rebasing local paths for the destination.

    Args:
        data: Training JSON containing the processed records.
        input_path: Original training JSON that owns the corpus references.
        output_path: Destination for the processed records.
    """
    source_dir = input_path.parent.resolve()
    target_dir = output_path.parent.resolve()
    if target_dir != source_dir and "corpus" in data:
        corpus = data["corpus"]
        entries = [corpus] if isinstance(corpus, dict) else corpus
        relocated = []
        for entry in entries:
            path = entry.get("path")
            if path and not Path(path).is_absolute() and "://" not in path:
                entry = {**entry, "path": os.path.relpath(source_dir / path, target_dir)}
            relocated.append(entry)
        data = {**data, "corpus": relocated[0] if isinstance(corpus, dict) else relocated}

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=target_dir, prefix=f".{output_path.name}.", delete=False) as f:
            temporary_path = Path(f.name)
            json.dump(data, f, indent=2)
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
