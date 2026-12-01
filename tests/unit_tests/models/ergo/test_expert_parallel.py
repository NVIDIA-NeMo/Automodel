# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real two-process Gloo EP checks for Ergo's expert-owned normalization."""

import copy
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import parallelize_module

from nemo_automodel.components._peft.lora import patch_moe_module
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.ergo.config import ErgoConfig
from nemo_automodel.components.models.ergo.layers import ErgoExpertOutputNorm
from nemo_automodel.components.moe.experts import GroupedExperts
from nemo_automodel.components.moe.parallelizer import ExpertParallel
from tests.unit_tests.models.ergo.test_model import use_cpu_grouped_mm


def _worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    use_cpu_grouped_mm()
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("ep",))
        for lora in (False, True):
            for counts in ((3, 2), (3, 0)):
                torch.manual_seed(312)
                config = ErgoConfig(
                    hidden_size=16,
                    num_hidden_layers=4,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=4,
                    num_experts=4,
                    num_experts_per_tok=2,
                    moe_intermediate_size=8,
                    first_dense_intermediate_size=32,
                    shared_intermediate_size=16,
                )
                original = GroupedExperts(
                    config.build_moe_config(torch.float32), BackendConfig(experts="torch_mm", dispatcher="torch")
                )
                original.output_transform = ErgoExpertOutputNorm(4, 16, 1e-12)
                with torch.no_grad():
                    for parameter in original.parameters():
                        parameter.normal_(0.1, 0.02)
                reference = original
                if lora:
                    reference = patch_moe_module(original, dim=2)
                    reference.output_transform = original.output_transform.requires_grad_(False)
                sharded = copy.deepcopy(reference)
                parallelize_module(sharded, mesh, ExpertParallel())
                all_values = torch.randn(sum(counts), 16, requires_grad=True)
                all_weights = torch.full((sum(counts), 2), 0.5, requires_grad=True)
                # Both selected experts are owned by rank zero. Rank one must
                # participate in every backward collective with zero local work.
                indices = torch.tensor([[0, 1]]).expand(sum(counts), 2)
                start, count = sum(counts[:rank]), counts[rank]
                values = all_values.detach()[start : start + count].clone().requires_grad_()
                weights = all_weights.detach()[start : start + count].clone().requires_grad_()
                actual = sharded(
                    values,
                    torch.ones(count, dtype=torch.bool),
                    weights,
                    indices[start : start + count],
                    post_expert_output=sharded.output_transform,
                )
                expected = reference(
                    all_values,
                    torch.ones(sum(counts), dtype=torch.bool),
                    all_weights,
                    indices,
                    post_expert_output=reference.output_transform,
                )
                torch.testing.assert_close(actual, expected[start : start + count], rtol=1e-5, atol=1e-5)
                actual.square().sum().backward()
                expected.square().sum().backward()
                torch.testing.assert_close(values.grad, all_values.grad[start : start + count], rtol=2e-4, atol=2e-5)
                torch.testing.assert_close(weights.grad, all_weights.grad[start : start + count], rtol=2e-4, atol=2e-5)
                for name, param in sharded.named_parameters():
                    assert param.to_local().shape[0] == 2, name
                    if param.requires_grad:
                        torch.testing.assert_close(
                            param.grad.full_tensor(), reference.get_parameter(name).grad, rtol=2e-4, atol=2e-5, msg=name
                        )
    finally:
        dist.destroy_process_group()


@pytest.mark.timeout(180)
def test_ep_norm_ownership_ragged_empty_ranks_and_lora(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True)
