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

"""Autotuned Triton kernels keep their timings in the Triton cache directory and reuse them."""

from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("triton")

from nemo_automodel.components._peft import lora_kernel  # noqa: E402
from nemo_automodel.components.models.kimi_k3 import attn_res_triton, situ_triton  # noqa: E402

_AUTOTUNED_KERNELS = [
    lora_kernel.lora_forward_kernel,
    lora_kernel.lora_da_dx_kernel,
    lora_kernel.lora_db_kernel,
    attn_res_triton._attn_res_fwd_kernel,
    attn_res_triton._attn_res_bwd_coef_kernel,
    attn_res_triton._attn_res_bwd_grad_kernel,
    situ_triton._situ_fwd_kernel,
    situ_triton._situ_bwd_kernel,
]


@pytest.mark.parametrize("kernel", _AUTOTUNED_KERNELS, ids=lambda kernel: kernel.base_fn.__name__)
def test_autotuned_kernel_stores_its_timings(kernel):
    assert kernel.cache_results


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Autotuning a Triton kernel needs a GPU")
@pytest.mark.triton_autotune
def test_stored_timings_replace_benchmarking(monkeypatch, tmp_path):
    """A kernel that has not autotuned in this process launches from the stored timings."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    kernel = situ_triton._situ_fwd_kernel
    monkeypatch.setattr(kernel, "configs", kernel.configs[:2])  # Two candidates are enough to benchmark.
    gate_up = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)

    monkeypatch.setattr(kernel, "cache", {})
    expected = situ_triton.situ_fwd_triton(gate_up, None, 4.0, None)
    assert list(tmp_path.rglob("*.autotune.json"))

    monkeypatch.setattr(kernel, "cache", {})  # A new process starts without in-memory choices.
    monkeypatch.setattr(type(kernel), "_bench", Mock(side_effect=AssertionError("benchmarked again")))
    torch.testing.assert_close(situ_triton.situ_fwd_triton(gate_up, None, 4.0, None), expected)
