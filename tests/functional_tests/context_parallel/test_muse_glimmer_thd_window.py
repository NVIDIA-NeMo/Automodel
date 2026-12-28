# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Muse Glimmer's packed sliding window across two context ranks."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nemo_automodel.components.attention.utils import (
    initialize_attn_module_and_func,
    preprocess_args_and_kwargs_for_attn,
)


def _compare_window(rank: int, rendezvous: str) -> None:
    import transformer_engine.pytorch
    import transformer_engine_torch as tex

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, init_method=f"file://{rendezvous}")
    try:
        # Each physical document is split across both ranks and padded at its own end.
        offsets = torch.tensor([0, 128, 192], dtype=torch.int32, device="cuda")
        positions = tex.thd_get_partitioned_indices(offsets, 192, 2, rank).long()
        torch.manual_seed(11)
        inputs = [torch.randn(192, h, 64, device="cuda", dtype=torch.bfloat16) for h in (4, 2, 2)]
        local = [value[positions].requires_grad_() for value in inputs]
        reference = [value.double().requires_grad_() for value in inputs]
        module, _ = initialize_attn_module_and_func(
            "te", 4, 64, 64, 1 / 8, qkv_format="thd", num_gqa_groups=2, attention_dropout=0.0
        )
        module.set_context_parallel_group(dist.group.WORLD, [0, 1], torch.cuda.Stream(), cp_comm_type="all_gather")
        q, k, v, metadata = preprocess_args_and_kwargs_for_attn(
            *local,
            None,
            "te",
            qkv_format="thd",
            cu_seqlens=offsets,
            cu_seqlens_padded=offsets,
            max_seqlen=128,
            window_size=(31, 0),
            pad_between_seqs=False,
        )
        actual = module(q, k, v, **metadata).reshape(-1, 4, 64)
        grad = torch.randn_like(inputs[0])
        documents = []
        for start, length, padded_length in ((0, 123, 128), (128, 57, 64)):
            query, key, value = [x[start : start + length].transpose(0, 1) for x in reference]
            index = torch.arange(length, device="cuda")
            distance = index[:, None] - index
            mask = (distance >= 0) & (distance < 32)
            scores = query @ key.repeat_interleave(2, dim=0).transpose(-1, -2) / 8
            output = scores.masked_fill(~mask, -torch.inf).softmax(-1) @ value.repeat_interleave(2, dim=0)
            documents.extend([output.transpose(0, 1), output.new_zeros(padded_length - length, 4, 64)])
            grad[start + length : start + padded_length] = 0
        expected = torch.cat(documents)
        valid = grad[positions].abs().sum((1, 2)) != 0
        torch.testing.assert_close(actual[valid].double(), expected[positions][valid], atol=0.02, rtol=0.02)
        actual.backward(grad[positions])
        expected.backward(grad.double())
        for a, b in zip(local, reference):
            torch.testing.assert_close(a.grad.double(), b.grad[positions], atol=0.035, rtol=0.035)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Packed context parallelism requires two CUDA devices")
def test_packed_sliding_window_forward_backward(tmp_path: Path) -> None:
    pytest.importorskip("transformer_engine.pytorch")
    mp.spawn(_compare_window, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True)
