// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Adapter for installed sgl-deep-ep 0.1.3 (MIT), not a copy of its arithmetic.
// Native contracts: deep_ep/include/deep_ep/{common/ptx,impls/combine_utils,
// impls/combine_reduce_epilogue}.cuh. Wheel provenance is pinned in sglang_combine.py.
#include <deep_ep/common/compiled.cuh>
#include <deep_ep/common/ptx.cuh>
#include <deep_ep/impls/combine_utils.cuh>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

namespace {
// One warp handles a 256-channel tile. Tiling does not change the native
// per-channel reduction order, intermediate precision, or BF16 store.
__global__ void combine_local(const nv_bfloat16* partials, const int64_t* ids,
                              nv_bfloat16* output, int tokens, int hidden,
                              int experts_per_rank) {
    using namespace deep_ep::elastic;
    int lane = threadIdx.x;
    int token = blockIdx.x;
    int offset = blockIdx.y * 256;
    int owner = lane < 8 ? static_cast<int>(ids[token * 8 + lane]) / experts_per_rank : -1;
    auto mask = ptx::gather(ptx::deduplicate(owner, lane) && owner >= 0);
    int slots[8];
    compute_topk_slots(slots, mask, [=](const int& slot) { return ptx::exchange(owner, slot); });
    combine_reduce<32, 1, 8>(
        lane, slots, reinterpret_cast<int4*>(output + token * hidden + offset),
        [=](const int& rank) {
            // Native predicated loads ignore invalid slots; keep the pointer valid too.
            int safe_rank = rank < 0 ? 0 : rank;
            return reinterpret_cast<const int4*>(partials + (safe_rank * tokens + token) * hidden + offset);
        }, []() {});
}
}  // namespace

torch::Tensor ergo_combine(torch::Tensor partials, torch::Tensor ids, int64_t num_experts) {
    TORCH_CHECK(partials.is_cuda() && ids.is_cuda() && partials.device() == ids.device(), "CUDA device mismatch");
    TORCH_CHECK(partials.scalar_type() == at::kBFloat16 && ids.scalar_type() == at::kLong, "Expected BF16 partials/int64 IDs");
    TORCH_CHECK(partials.is_contiguous() && ids.is_contiguous(), "Expected contiguous tensors");
    TORCH_CHECK(partials.dim() == 3 && partials.size(0) == 16 && partials.size(1) > 0 && partials.size(1) <= 1024 &&
                partials.size(2) > 0 && partials.size(2) % 256 == 0, "Expected [16, tokens<=1024, hidden%256=0]");
    TORCH_CHECK(ids.dim() == 2 && ids.size(0) == partials.size(1) && ids.size(1) == 8, "Expected [tokens,8] IDs");
    TORCH_CHECK(num_experts > 0 && num_experts % 16 == 0, "Experts must be divisible by EP16");
    const c10::cuda::CUDAGuard guard(partials.device());
    auto output = torch::empty({partials.size(1), partials.size(2)}, partials.options());
    dim3 grid(partials.size(1), partials.size(2) / 256);
    combine_local<<<grid, 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const nv_bfloat16*>(partials.data_ptr()), ids.data_ptr<int64_t>(),
        reinterpret_cast<nv_bfloat16*>(output.data_ptr()), partials.size(1), partials.size(2), num_experts / 16);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("combine", &ergo_combine); }
