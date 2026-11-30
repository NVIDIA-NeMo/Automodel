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

"""Verify native-extension compatibility while building the container image."""

import argparse
import ctypes
import importlib
import os
import tempfile
from importlib.metadata import version
from pathlib import Path

import torch
from packaging.version import Version
from torch.utils.cpp_extension import load_inline


def _verify_single_cudnn() -> None:
    """Require PyTorch and Transformer Engine to share one cuDNN, at the version the image pins or later.

    docker/common/install_cudnn.sh replaces the PyTorch base image's cuDNN in place. A process maps a single
    libcudnn.so.9, so a second copy on the loader path would let whichever library loads first choose the version
    for every other consumer.
    """
    tex = importlib.import_module("transformer_engine_torch")
    torch_cudnn = torch.backends.cudnn.version()
    te_cudnn = tex.get_cudnn_version()
    if torch_cudnn != te_cudnn:
        raise RuntimeError(f"PyTorch loads cuDNN {torch_cudnn} but Transformer Engine loads cuDNN {te_cudnn}")
    if te_cudnn < 92900:
        raise RuntimeError(f"cuDNN 9.29 or later is required, found {te_cudnn}")
    mapped = {
        Path(line.split()[-1]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "/libcudnn.so" in line
    }
    if len(mapped) != 1:
        raise RuntimeError(f"Expected one mapped libcudnn.so, found {sorted(str(path) for path in mapped)}")


def main() -> None:
    """Compile a C++20 PyTorch extension and load required native modules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-image", choices=("cuda", "pytorch"), default="cuda")
    parser.add_argument("--nccl-ep", choices=("0", "1"), default="0")
    args = parser.parse_args()

    if not hasattr(torch, "_grouped_mm"):
        raise RuntimeError("The installed PyTorch build does not provide torch._grouped_mm")

    cpp_source = """
        #include <torch/extension.h>

        static_assert(__cplusplus >= 202002L, "C++20 or later is required");

        long cxx_standard() {
            return __cplusplus;
        }
    """
    with tempfile.TemporaryDirectory(prefix="automodel-cxx20-") as build_directory:
        probe = load_inline(
            name="automodel_cxx20_probe",
            cpp_sources=cpp_source,
            functions=["cxx_standard"],
            extra_cflags=["-std=c++20"],
            build_directory=build_directory,
            with_cuda=False,
            verbose=True,
            keep_intermediates=False,
        )
        if probe.cxx_standard() < 202002:
            raise RuntimeError("The PyTorch extension was not compiled with C++20 or later")

    installed_te_version = Version(version("transformer-engine"))
    # The PyTorch image uses the upgraded native stack. The CUDA image keeps
    # the package minimum from pyproject.toml and its separate dependency lock.
    minimum_te_version = Version("2.21.0" if args.base_image == "pytorch" else "2.19.0")
    if installed_te_version < minimum_te_version:
        raise RuntimeError(
            f"Transformer Engine {minimum_te_version} or later is required, found {installed_te_version}"
        )

    if installed_te_version >= Version("2.20.2"):
        installed_frontend_version = Version(version("nvidia-cudnn-frontend"))
        if installed_frontend_version < Version("1.29.0"):
            raise RuntimeError(
                f"Transformer Engine 2.20.2 requires cuDNN Frontend 1.29.0 or later, found {installed_frontend_version}"
            )
        importlib.import_module("cudnn")

    # Importing the framework binding eagerly catches stale extensions whose
    # PyTorch or CUDA symbols cannot be resolved by the final image runtime.
    importlib.import_module("transformer_engine.pytorch")

    if args.base_image == "pytorch":
        _verify_single_cudnn()

    if args.nccl_ep == "1":
        if torch.cuda.nccl.version() < (2, 30, 4):
            raise RuntimeError("NCCL-EP requires NCCL >= 2.30.4 in the final image")
        ep = importlib.import_module("transformer_engine.pytorch.ep")
        tex = importlib.import_module("transformer_engine_torch")
        if not callable(getattr(tex, "ep_initialize", None)):
            raise RuntimeError("Transformer Engine PyTorch bindings were built without NCCL-EP")
        for name in ("EpBuffer", "ep_bootstrap", "is_ep_bootstrapped", "ep_dispatch", "ep_combine", "ep_finalize"):
            if not callable(getattr(ep, name, None)):
                raise RuntimeError(f"Transformer Engine NCCL-EP API is missing {name}")
        te = importlib.import_module("transformer_engine")
        package_dir = Path(te.__file__).parent
        # Import alone can succeed with EP disabled. Load the packaged library
        # and check the JIT headers while still on the container builder.
        ctypes.CDLL(str(package_dir / "libnccl_ep.so"))
        include_dir = package_dir / "nccl_ep/include"
        if not (include_dir / "nccl_ep.h").is_file() or not (include_dir / "nccl_ep").is_dir():
            raise RuntimeError("Transformer Engine is missing packaged NCCL-EP JIT headers")

    flash_mla_version = version("flash-mla")
    if flash_mla_version != "1.0.0+b7643bd":
        raise RuntimeError(f"FlashMLA 1.0.0+b7643bd is required, found {flash_mla_version}")
    flash_mla = importlib.import_module("flash_mla")
    if not callable(getattr(flash_mla, "flash_mla_sparse_fwd", None)):
        raise RuntimeError("FlashMLA does not provide the required flash_mla_sparse_fwd kernel")

    # FlashAttention 4 (flash_attn.cute) backs BackendConfig.attn="fa4". It is installed outside the uv lock, so
    # check it survived uv sync here instead of failing at a model's first forward. INSTALL_FA4 is the Docker build arg.
    if os.environ.get("INSTALL_FA4", "true") == "true":
        fa4 = importlib.import_module("flash_attn.cute.interface")
        for entry_point in ("flash_attn_func", "flash_attn_varlen_func"):
            if not callable(getattr(fa4, entry_point, None)):
                raise RuntimeError(f"FlashAttention 4 (flash_attn.cute) does not provide {entry_point}")
        cutlass_dsl_version = Version(version("nvidia-cutlass-dsl"))
        if cutlass_dsl_version < Version("4.6.2"):
            raise RuntimeError(
                f"FlashAttention 4 requires nvidia-cutlass-dsl 4.6.2 or later, found {cutlass_dsl_version}"
            )
    # MoK recipes import both modules; loading them also checks the compiled
    # mok._C extension against the final image's PyTorch/CUDA libraries.
    importlib.import_module("mok.functional")
    importlib.import_module("mok.ops")


if __name__ == "__main__":
    main()
