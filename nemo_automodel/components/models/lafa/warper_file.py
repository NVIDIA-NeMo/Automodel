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
#
# Provenance: adapted from large-flow-lms (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0:
#   src/lafa/modeling_lafa.py (loading time_warper.pt beside the weights, lines 79-83)
#   src/lafa/flow_model.py (`time_warp_init_path`, a file or a directory, lines 319-327)
# Changes: one location per kind of model, with no fallback between them; a missing file raises where one is expected.

"""Find the time warper a Lafa training run starts from."""

from __future__ import annotations

import os
from pathlib import Path

from transformers.utils import cached_file

WARPER_FILE = "time_warper.pt"


def find_starting_warper(
    model_path: str | None,
    *,
    init_path: str | None,
    exported: bool,
    revision: str | None = None,
    cache_dir: str | None = None,
) -> str | None:
    """Return the one `time_warper.pt` a run starts from.

    Exactly one location is read:

    - `init_path`, if set: the file, or the file in that directory;
    - else, for the weights of a NeMo training checkpoint (`.../model/consolidated`): the checkpoint's own file, two
      levels up;
    - else beside the weights, in a local directory or a Hub repository, as for released and exported models.

    Args:
        model_path: The `pretrained_model_name_or_path` of the starting model, or None for a model built from a config.
        init_path: `dllm.time_warp_init_path`, or None.
        exported: Whether the model's config has export `provenance`, as released models do; such a model ships with a
            warper. A converted autoregressive model has none.
        revision: The Hub revision, or None.
        cache_dir: The Hub cache directory, or None for the default.

    Returns:
        The file's path, or None when the run starts with an empty warper.

    Raises:
        FileNotFoundError: If a file is expected and is not there: at `init_path`, in a NeMo checkpoint, or beside an
            exported model.
    """
    if init_path is not None:
        path = Path(init_path)
        if path.is_dir():
            path = path / WARPER_FILE
        if not path.is_file():
            raise FileNotFoundError(f"`dllm.time_warp_init_path` names no time warper: {path} is not a file.")
        return str(path)
    if model_path is None:
        return None
    if os.path.isdir(model_path):
        weights = Path(os.path.abspath(model_path))
        if weights.parts[-2:] == ("model", "consolidated"):
            path = weights.parents[1] / WARPER_FILE
            if not path.is_file():
                raise FileNotFoundError(
                    f"{model_path} holds the weights of a NeMo checkpoint, but {path} is missing. Set "
                    "`dllm.time_warp_init_path` to the time warper to start from."
                )
            return str(path)
        path = weights / WARPER_FILE
        found = str(path) if path.is_file() else None
    else:
        found = cached_file(
            model_path,
            WARPER_FILE,
            revision=revision,
            cache_dir=cache_dir,
            _raise_exceptions_for_missing_entries=False,
        )
    if found is None and exported:
        raise FileNotFoundError(
            f"{model_path} is an exported Lafa model, but it has no {WARPER_FILE} beside its weights. Set "
            "`dllm.time_warp_init_path` to the time warper to start from."
        )
    return found
