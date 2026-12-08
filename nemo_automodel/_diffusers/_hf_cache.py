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

"""HF cache resolution helpers for the diffusers bridge.

Diffusers' ``from_pretrained`` resolves a bare repo id in *online* mode by
default: it issues per-file network requests to the Hub to revalidate ETags
before deciding whether to reuse the cache. Even a warm ``HF_HOME`` is then
re-validated over the network, and any ETag drift or partial cache turns into a
fresh download. The transformers bridge avoids this by pre-resolving the repo
to a local snapshot directory (see ``_resolve_model_dir`` in
``nemo_automodel/_transformers/model_init.py``) and handing that directory to
HF, which then does zero network I/O. This module ports the same discipline to
the diffusion path.
"""

import os
from pathlib import Path

from nemo_automodel.shared.import_utils import safe_import

HF_HUB_AVAILABLE, _ = safe_import("huggingface_hub")

if HF_HUB_AVAILABLE:
    from huggingface_hub import snapshot_download
else:
    snapshot_download = None


def resolve_diffusion_model_dir(
    model_id: str,
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
    force_download: bool = False,
) -> str:
    """Resolve a Hub revision once so all pipeline components use the same snapshot.

    Args:
        model_id: A Hugging Face repo ID or a local directory.
        revision: Branch, tag, or commit to load. Defaults to the Hub default branch.
        cache_dir: Hub cache directory.
        local_files_only: Only look in the cache. Hub offline mode also enforces this.
        token: Authentication for the Hub request.
        force_download: Refresh cached files when downloading from the Hub.

    Returns:
        The local snapshot directory, or the original input for local paths and
        installations without huggingface_hub.
    """
    if os.path.isdir(model_id) or not HF_HUB_AVAILABLE or snapshot_download is None:
        return model_id

    return snapshot_download(
        model_id,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only or os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"},
        token=token,
        force_download=force_download,
    )
