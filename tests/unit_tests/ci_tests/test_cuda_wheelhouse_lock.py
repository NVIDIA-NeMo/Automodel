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

from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib  # ty: ignore[unresolved-import]

from scripts.cuda_wheelhouse_lock import cache_fingerprint, load_locked_inputs

_BUILD_SCRIPT = Path(".github/scripts/build-cuda-wheelhouse.sh")
_CUDA_IMAGE = "nvcr.io/nvidia/cuda-dl-base:26.08-cuda13.4-devel-ubuntu24.04@sha256:" + "a" * 64
_TORCH_INDEX = "https://download.pytorch.org/whl/cu130"


def _lock_contents(
    *,
    unrelated_version: str = "1.0.0",
    torch_version: str = "2.10.0+cu130",
    torchvision_version: str = "0.25.0+cu130",
    causal_conv1d_version: str = "1.6.0",
    packaging_version: str = "25.0",
    flash_revision: str | None = None,
) -> str:
    versions = {
        "causal-conv1d": causal_conv1d_version,
        "flash-attn": "2.8.3",
        "mamba-ssm": "2.3.0",
        "numpy": "1.26.4",
        "packaging": packaging_version,
        "psutil": "7.1.1",
        "pybind11": "3.0.1",
        "setuptools": "80.10.2",
        "torch": torch_version,
        "torchvision": torchvision_version,
        "transformer-engine": "2.19.0",
        "transformer-engine-cu13": "2.19.0",
        "transformer-engine-torch": "2.19.0",
        "unrelated-package": unrelated_version,
    }
    packages = []
    for name, version in versions.items():
        registry = _TORCH_INDEX if name in {"torch", "torchvision"} else "https://pypi.org/simple"
        source = f'source = {{ registry = "{registry}" }}'
        if name == "flash-attn" and flash_revision is not None:
            url = "https://github.com/Dao-AILab/flash-attention.git"
            source = f'source = {{ git = "{url}?rev={flash_revision}#{flash_revision}" }}'
        packages.append(
            "\n".join(
                (
                    "[[package]]",
                    f'name = "{name}"',
                    f'version = "{version}"',
                    source,
                )
            )
        )
    return "\n\n".join(packages)


def _fingerprint(tmp_path: Path, *, uv_settings: str = "", image: str = _CUDA_IMAGE, **lock_versions: str) -> str:
    lock_path = tmp_path / "uv.lock"
    lock_path.write_text(_lock_contents(**lock_versions))
    locked_inputs = load_locked_inputs(
        lock_path,
        torch_index=_TORCH_INDEX,
        python_version="3.12",
        platform_machine="x86_64",
        sys_platform="linux",
    )
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text("[tool.uv]\n" + uv_settings)
    return cache_fingerprint(
        locked_inputs,
        runner_os="Linux",
        python_version="3.12",
        cuda_container_image=image,
        torch_index=_TORCH_INDEX,
        torch_cuda_arch_list="9.0 10.0 12.0",
        build_script=_BUILD_SCRIPT,
        pyproject=pyproject,
    )


def test_lock_manifest_pins_build_and_runtime_requirements(tmp_path):
    lock_path = tmp_path / "uv.lock"
    lock_path.write_text(_lock_contents())
    locked_inputs = load_locked_inputs(
        lock_path,
        torch_index=_TORCH_INDEX,
        python_version="3.12",
        platform_machine="x86_64",
        sys_platform="linux",
    )

    assert locked_inputs["torch"] == "torch==2.10.0+cu130"
    assert locked_inputs["torchvision"] == "torchvision==0.25.0+cu130"
    assert "causal-conv1d==1.6.0" in locked_inputs["wheels"]
    assert "numpy==1.26.4" in locked_inputs["build_tools"]
    assert set(locked_inputs["build_tools"]) <= set(locked_inputs["constraints"])
    assert "torch==2.10.0+cu130" in locked_inputs["constraints"]
    assert "torchvision==0.25.0+cu130" in locked_inputs["constraints"]
    assert "transformer-engine-torch==2.19.0" in locked_inputs["wheels"]


def test_build_uses_locked_git_revision_and_consumers_install_by_version(tmp_path: Path) -> None:
    revision = "a" * 40
    lock = tmp_path / "uv.lock"
    lock.write_text(_lock_contents(flash_revision=revision))
    inputs = load_locked_inputs(
        lock, torch_index=_TORCH_INDEX, python_version="3.12", platform_machine="x86_64", sys_platform="linux"
    )

    assert f"flash-attn @ git+https://github.com/Dao-AILab/flash-attention.git@{revision}" in inputs["wheel_sources"]
    assert "transformer-engine[pytorch]==2.19.0" in inputs["wheel_sources"]
    assert "flash-attn==2.8.3" in inputs["wheels"]
    assert "flash-attn==2.8.3" in inputs["constraints"]
    assert _fingerprint(tmp_path, flash_revision=revision) != _fingerprint(tmp_path, flash_revision="b" * 40)


def test_build_rejects_unpinned_git_source(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="flash-attn"):
        _fingerprint(tmp_path, flash_revision="main")


def test_te_wheel_build_disables_optional_nccl_ep():
    assert "export NVTE_WITH_NCCL_EP=0" in _BUILD_SCRIPT.read_text()
    assert 'NVTE_WITH_NCCL_EP: "0"' in Path(".github/workflows/install-test.yml").read_text()


def test_uv_cuda_builds_use_required_headers_without_nccl_ep():
    build_variables = tomllib.loads(Path("pyproject.toml").read_text())["tool"]["uv"]["extra-build-variables"]

    assert build_variables["deep-ep"] == {
        "CPLUS_INCLUDE_PATH": "/usr/local/cuda/include/cccl",
    }
    assert build_variables["transformer-engine-torch"] == {
        "CPLUS_INCLUDE_PATH": "/usr/local/cuda/include:/usr/local/cuda/include/cccl",
        "NVTE_BUILD_USE_NVIDIA_WHEELS": "1",
        "NVTE_WITH_NCCL_EP": "0",
    }


def test_unrelated_lock_change_preserves_cache_fingerprint(tmp_path):
    baseline = _fingerprint(tmp_path, unrelated_version="1.0.0")
    updated = _fingerprint(tmp_path, unrelated_version="2.0.0")

    assert updated == baseline


def test_torch_lock_change_invalidates_cache_fingerprint(tmp_path):
    baseline = _fingerprint(tmp_path, torch_version="2.10.0+cu130")
    updated = _fingerprint(tmp_path, torch_version="2.11.0+cu130")

    assert updated != baseline


def test_torchvision_lock_change_invalidates_cache_fingerprint(tmp_path):
    baseline = _fingerprint(tmp_path, torchvision_version="0.25.0+cu130")
    updated = _fingerprint(tmp_path, torchvision_version="0.26.0+cu130")

    assert updated != baseline


def test_cached_wheel_lock_change_invalidates_cache_fingerprint(tmp_path):
    baseline = _fingerprint(tmp_path, causal_conv1d_version="1.6.0")
    updated = _fingerprint(tmp_path, causal_conv1d_version="1.6.1")

    assert updated != baseline


def test_build_tool_lock_change_invalidates_cache_fingerprint(tmp_path):
    baseline = _fingerprint(tmp_path, packaging_version="25.0")
    updated = _fingerprint(tmp_path, packaging_version="26.0")

    assert updated != baseline


@pytest.mark.parametrize(
    "settings",
    [
        'no-build-isolation-package = ["mamba-ssm"]',
        '[tool.uv.extra-build-variables.transformer-engine-torch]\nNVTE_WITH_NCCL_EP = "0"',
        '[tool.uv.extra-build-dependencies]\ntransformer-engine-torch = ["torch"]',
        '[tool.uv.config-settings]\nflag = "changed"',
    ],
)
def test_uv_build_settings_invalidate_fingerprint(tmp_path: Path, settings: str) -> None:
    baseline = _fingerprint(tmp_path)
    assert _fingerprint(tmp_path, uv_settings=settings) != baseline


def test_image_digest_invalidates_fingerprint(tmp_path: Path) -> None:
    baseline = _fingerprint(tmp_path)
    assert _fingerprint(tmp_path, image=_CUDA_IMAGE[:-64] + "b" * 64) != baseline


def test_mutable_image_tag_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="pinned by sha256 digest"):
        _fingerprint(tmp_path, image=_CUDA_IMAGE.split("@")[0])
