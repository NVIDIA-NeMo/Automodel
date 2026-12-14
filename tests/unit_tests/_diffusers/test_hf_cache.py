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

import json
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from nemo_automodel._diffusers import _hf_cache
from nemo_automodel._diffusers._hf_cache import resolve_diffusion_model_dir

MODULE = "nemo_automodel._diffusers._hf_cache"
pytestmark = pytest.mark.cpu_only


def test_resolve_returns_local_path_unchanged(tmp_path):
    # A directory that already exists should be returned verbatim without any
    # Hub interaction.
    with patch(f"{MODULE}.snapshot_download") as mock_sd:
        assert resolve_diffusion_model_dir(str(tmp_path)) == str(tmp_path)
    mock_sd.assert_not_called()


@pytest.mark.parametrize("offline_value", ["1", "true"])
def test_resolve_offline_uses_cache_only(monkeypatch, offline_value):
    monkeypatch.setenv("HF_HUB_OFFLINE", offline_value)
    monkeypatch.setattr(_hf_cache, "HF_HUB_AVAILABLE", True)

    with patch(f"{MODULE}.snapshot_download", return_value="/cache/snapshot") as mock_sd:
        resolved = resolve_diffusion_model_dir("some/repo-id")

    # Offline: no cold-cache download, single cache-only resolution.
    assert resolved == "/cache/snapshot"
    assert mock_sd.call_args.kwargs["local_files_only"] is True
    mock_sd.assert_called_once()


@pytest.mark.parametrize("cache_only", [False, True])
def test_resolve_returns_the_snapshot_from_one_hub_lookup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cache_only: bool
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(_hf_cache, "HF_HUB_AVAILABLE", True)

    with patch(f"{MODULE}.snapshot_download", return_value="/cache/pinned-commit") as download:
        assert (
            resolve_diffusion_model_dir(
                "some/repo-id", revision="release", cache_dir=tmp_path, local_files_only=cache_only, token=True
            )
            == "/cache/pinned-commit"
        )
    download.assert_called_once_with(
        "some/repo-id",
        revision="release",
        cache_dir=tmp_path,
        local_files_only=cache_only,
        token=True,
        force_download=False,
    )


def test_resolve_passthrough_when_hub_unavailable(monkeypatch):
    monkeypatch.setattr(_hf_cache, "HF_HUB_AVAILABLE", False)
    assert resolve_diffusion_model_dir("some/repo-id") == "some/repo-id"


def test_pipeline_loads_weights_from_requested_cached_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Modular inference, training, and from_config must honor the requested snapshot."""
    diffusers = pytest.importorskip("diffusers", reason="The tiny Wan checkpoint uses the diffusion extra")
    from huggingface_hub import constants
    from huggingface_hub.errors import LocalEntryNotFoundError

    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    wan = diffusers.WanTransformer3DModel
    vae_cls = diffusers.AutoencoderKLWan
    repo_id = "test/tiny-wan"
    cache_dir = tmp_path / "hub"

    # External standalone VAE repo (root subfolder, unpinned): guards against parent revision leakage and local pinning.
    vae_cache = cache_dir / "models--external--tiny-vae"
    (vae_cache / "refs").mkdir(parents=True)
    (vae_cache / "refs/main").write_text("9" * 40)
    vae = vae_cls(base_dim=4, z_dim=2, dim_mult=[1], num_res_blocks=1, temperal_downsample=[])
    with torch.no_grad():
        vae.encoder.conv_in.weight.fill_(9)
    vae.save_pretrained(vae_cache / "snapshots" / ("9" * 40))

    def _modular_index(transformer_revision: str | None = None) -> str:
        specs = {
            "transformer": (wan.__name__, repo_id, "transformer", transformer_revision),
            "vae": (vae_cls.__name__, "external/tiny-vae", "", None),
        }
        return json.dumps(
            {
                "_class_name": "WanModularPipeline",
                "_blocks_class_name": "WanBlocks",
                **{
                    name: [
                        "diffusers",
                        cls,
                        {
                            "pretrained_model_name_or_path": repo,
                            "subfolder": sub,
                            "revision": rev,
                            "type_hint": ["diffusers", cls],
                        },
                    ]
                    for name, (cls, repo, sub, rev) in specs.items()
                },
            }
        )

    # Same-repo modular snapshots: refs/main -> 1, requested revision -> 2.
    repo_cache = cache_dir / "models--test--tiny-wan"
    (repo_cache / "refs").mkdir(parents=True)
    (repo_cache / "refs/main").write_text("1" * 40)
    for marker in (1, 2):
        snapshot = repo_cache / "snapshots" / (str(marker) * 40)
        transformer = wan(
            num_attention_heads=2,
            attention_head_dim=16,
            in_channels=4,
            out_channels=marker,
            text_dim=32,
            freq_dim=16,
            ffn_dim=32,
            num_layers=1,
        )
        with torch.no_grad():
            transformer.patch_embedding.weight.fill_(marker)
        transformer.save_pretrained(snapshot / "transformer")
        (snapshot / "modular_model_index.json").write_text(_modular_index())

    # Root weight files of the parent (FLUX.3 klein-base keeps BFL-format ones there) must not capture
    # the external root VAE: diffusers>=0.41 checks model_dir's root for a component with no subfolder.
    from safetensors.torch import save_file

    save_file({"weight": torch.zeros(1)}, repo_cache / "snapshots" / ("2" * 40) / "model.safetensors")

    # Snapshot 4 explicitly pins transformer back to revision 1 alongside an empty local dir.
    snapshot4 = repo_cache / "snapshots" / ("4" * 40)
    (snapshot4 / "transformer").mkdir(parents=True)
    (snapshot4 / "modular_model_index.json").write_text(_modular_index(transformer_revision="1" * 40))

    def _assert_weights(pipe, *, transformer: int, vae: int = 9) -> None:
        assert torch.all(pipe.transformer.patch_embedding.weight == transformer)
        assert torch.all(pipe.vae.encoder.conv_in.weight == vae)

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache_dir))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    infer_opts = dict(device=torch.device("cpu"), torch_dtype=torch.bfloat16, local_files_only=True)

    # Default cache + explicit None Hub kwargs fall back to defaults (refs/main -> 1).
    none_hub = dict.fromkeys(("revision", "cache_dir", "local_files_only", "token", "force_download"))
    default = NeMoAutoDiffusionPipeline.from_pretrained(repo_id, **{**infer_opts, **none_hub})
    _assert_weights(default, transformer=1)

    # Empty default cache: explicit cache_dir + revision loads same-repo 2 (bf16) and external pinned VAE 9 (fp32).
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "empty"))
    cache_opts = {**infer_opts, "cache_dir": cache_dir}
    rev_opts = {**cache_opts, "revision": "2" * 40}
    cached = NeMoAutoDiffusionPipeline.from_pretrained(repo_id, **rev_opts)
    _assert_weights(cached, transformer=2)
    assert cached.transformer.config.out_channels == 2
    assert cached.transformer.patch_embedding.weight.dtype == torch.bfloat16
    assert cached.vae.encoder.conv_in.weight.dtype == torch.float32

    # Pre-resolved snapshot directory and plain local copy both pin local components to 2.
    from_snapshot = NeMoAutoDiffusionPipeline.from_pretrained(str(repo_cache / "snapshots" / ("2" * 40)), **cache_opts)
    _assert_weights(from_snapshot, transformer=2)

    local_copy = tmp_path / "local_copy"
    shutil.copytree(repo_cache / "snapshots" / ("2" * 40), local_copy)
    _assert_weights(NeMoAutoDiffusionPipeline.from_pretrained(str(local_copy), **cache_opts), transformer=2)

    # Explicit same-repo component revision pin is preserved instead of overridden with model_dir.
    pinned = NeMoAutoDiffusionPipeline.from_pretrained(repo_id, revision="4" * 40, **cache_opts)
    _assert_weights(pinned, transformer=1)

    with pytest.raises(LocalEntryNotFoundError):
        NeMoAutoDiffusionPipeline.from_pretrained(repo_id, revision="3" * 40, **cache_opts)

    # Training (transformer-only) and from_config paths also honor the requested revision.
    training = NeMoAutoDiffusionPipeline.from_pretrained(repo_id, load_for_training=True, **rev_opts).transformer
    assert training.config.out_channels == 2 and torch.all(training.patch_embedding.weight == 2)

    initialized = NeMoAutoDiffusionPipeline.from_config(
        repo_id, {"transformer_cls": wan.__name__, "subfolder": "transformer"}, **rev_opts
    ).transformer
    assert initialized.config.out_channels == 2


def test_classic_pipeline_loads_requested_cached_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Classic model_index.json pipelines must also load weights from the requested revision."""
    diffusers = pytest.importorskip("diffusers", reason="The tiny DDPM checkpoint uses the diffusion extra")
    from huggingface_hub import constants

    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    cache_dir = tmp_path / "hub"
    repo_cache = cache_dir / "models--test--tiny-ddpm"
    (repo_cache / "refs").mkdir(parents=True)
    (repo_cache / "refs/main").write_text("1" * 40)
    for marker in (1, 2):
        unet = diffusers.UNet2DModel(
            sample_size=8,
            in_channels=4,
            out_channels=4,
            layers_per_block=1,
            block_out_channels=(8,),
            down_block_types=("DownBlock2D",),
            up_block_types=("UpBlock2D",),
            norm_num_groups=4,
        )
        with torch.no_grad():
            unet.conv_in.weight.fill_(marker)
        diffusers.DDPMPipeline(unet=unet, scheduler=diffusers.DDPMScheduler(num_train_timesteps=10)).save_pretrained(
            repo_cache / "snapshots" / (str(marker) * 40)
        )

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "empty"))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    pipe = NeMoAutoDiffusionPipeline.from_pretrained(
        "test/tiny-ddpm",
        cache_dir=cache_dir,
        revision="2" * 40,
        device=torch.device("cpu"),
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    assert torch.all(pipe.unet.conv_in.weight == 2)
