# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real two-process Gloo EP checks for Ergo's expert-owned normalization."""

import copy
from datetime import timedelta
from pathlib import Path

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
from tests.unit_tests.models.ergo.test_model import make_model, prepare_spawned_worker


def _worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    prepare_spawned_worker()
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
                    per_expert_output=sharded.output_transform,
                )
                expected = reference(
                    all_values,
                    torch.ones(sum(counts), dtype=torch.bool),
                    all_weights,
                    indices,
                    per_expert_output=reference.output_transform,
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
def test_ep_norm_ownership_ragged_empty_ranks_and_lora(tmp_path: Path) -> None:
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True)


def _checkpoint_destination_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("ep",))
        model = make_model()
        experts = model.model.layers["1"].feed_forward.experts
        parallelize_module(experts, mesh, ExpertParallel())
        destinations = model.state_dict_adapter.to_hf(model.state_dict(), for_checkpoint_load=True)
        # Each published expert tensor is one destination with all four experts, of which this rank holds two.
        for name, shape in (("up_proj", (4, 16, 8)), ("down_proj", (4, 8, 16)), ("expert_output_norm.scale", (4, 16))):
            destination = destinations[f"layers.1.feed_forward.{name}"]
            assert tuple(destination.shape) == shape, name
            assert tuple(destination.to_local().shape) == (2, *shape[1:]), name
            destination.to_local().fill_(rank + 1.0)
            # Rank 0 fills experts 0 and 1 and rank 1 fills experts 2 and 3.
            rows = destination.full_tensor().flatten(1)
            torch.testing.assert_close(rows, torch.tensor([1.0, 1.0, 2.0, 2.0])[:, None].expand_as(rows))
        # What was written to the destinations is in the model's own expert rows.
        native = model.state_dict_adapter.from_hf(destinations)
        for name in ("gate_and_up_projs", "down_projs", "output_transform.scale"):
            loaded = native[f"model.layers.1.feed_forward.experts.{name}"].to_local()
            owned = experts.get_parameter(name).to_local()
            assert torch.count_nonzero(loaded - (rank + 1.0)) == 0, name
            assert torch.count_nonzero(owned - (rank + 1.0)) == 0, name
    finally:
        dist.destroy_process_group()


@pytest.mark.timeout(180)
def test_published_expert_tensors_fill_the_experts_each_rank_owns(tmp_path: Path) -> None:
    mp.spawn(_checkpoint_destination_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True)
