# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local-buffer binding to DeepEP's native TOKEN_TOPK combine arithmetic.

The installed headers are from sgl-deep-ep 0.1.3 (MIT), distributed at
https://pypi.org/project/sgl-deep-ep/0.1.3/ . The cp312 ARM64 wheel SHA256 is
1be8595dab665bd1b90a44aba4097c90a0ad5e2c259ca0d3883cd6c2c58e6375.
No engine arithmetic is reimplemented. This adapter supplies already computed
EP16 rank subtotals to the native deduplication and reduction device functions.
It qualifies one scale-up domain with TOKEN_TOPK layout and no combine bias.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
from pathlib import Path
from typing import Protocol, cast

import torch


class _CombineExtension(Protocol):
    def combine(self, partials: torch.Tensor, ids: torch.Tensor, num_experts: int) -> torch.Tensor: ...


class DeepEPCombine:
    """Own one lazily compiled binding; build/cache placement is caller controlled."""

    def __init__(self) -> None:
        self._extension: _CombineExtension | None = None

    def __call__(self, partials: torch.Tensor, ids: torch.Tensor, num_experts: int) -> torch.Tensor:
        """Combine BF16 [16,T,H] subtotals selected by integer [T,8] expert IDs.

        Inputs must be contiguous CUDA SM100 tensors, with H divisible by 256.
        IDs must be valid global expert indices. Returns BF16 [T,H]; forward only.
        The slot order is the engine's last-occurrence deduplication order, not
        expert-rank order. Runtime compiler caches should use node-local storage.
        """
        if torch.is_grad_enabled():
            raise RuntimeError("DeepEP reference combine is forward-only")
        if partials.device.type != "cuda" or torch.cuda.get_device_capability(partials.device) != (10, 0):
            raise ValueError("DeepEP reference combine requires CUDA SM100")
        if ids.dtype not in (torch.int32, torch.int64) or bool(((ids < 0) | (ids >= num_experts)).any()):
            raise ValueError("DeepEP reference combine requires valid integer expert IDs")
        if self._extension is None:
            from torch.utils.cpp_extension import load

            distribution = importlib.metadata.distribution("sgl-deep-ep")
            if distribution.version != "0.1.3":
                raise ImportError("Ergo reference combine requires sgl-deep-ep 0.1.3")
            include = Path(distribution.locate_file("deep_ep/include"))
            for relative, expected in _HEADER_HASHES.items():
                if hashlib.sha256((include / relative).read_bytes()).hexdigest() != expected:
                    raise ImportError(f"DeepEP reference header differs from pinned source: {relative}")
            self._extension = cast(
                _CombineExtension,
                load(
                    name="ergo_sglang_deepep_combine",
                    sources=[str(Path(__file__).with_suffix(".cu"))],
                    extra_include_paths=[str(include)],
                    extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_100a,code=sm_100a"],
                    verbose=False,
                ),
            )
        return self._extension.combine(partials, ids.to(torch.int64).contiguous(), num_experts)


_HEADER_HASHES = {
    "deep_ep/common/compiled.cuh": "3833f2556673bfacc4017bead12bcb2f1f543d3ab8731a8749361e0997859f07",  # pragma: allowlist secret
    "deep_ep/common/ptx.cuh": "d4d156a933f852d37e52f7f44d7bc9f4ab49dcc7911c3b88a5a52757fb2fb087",  # pragma: allowlist secret
    "deep_ep/common/exception.cuh": "489616d28c7eaf2d7a6619841fd722da5570ec91d709cb386d2a1d6f086b0e7a",  # pragma: allowlist secret
    "deep_ep/impls/combine_utils.cuh": "1a9e35956e7f0978bd84ad6a5f571cc58ded7c763cd2e598e7b5a3262cb3d916",  # pragma: allowlist secret
}
