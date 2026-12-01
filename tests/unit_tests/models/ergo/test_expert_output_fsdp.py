# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FSDP collectives must remain aligned when ranks activate different experts."""

import copy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.utils.checkpoint import checkpoint

from nemo_automodel.components._peft.lora import patch_moe_module
from nemo_automodel.components.models.ergo.layers import ErgoExpertOutputNorm
from nemo_automodel.components.models.ergo.parallelization import ErgoParallelizer
from nemo_automodel.components.moe.experts import GroupedExperts
from tests.unit_tests.models.ergo.test_model import backend, prepare_spawned_worker, tiny_config

pytestmark = pytest.mark.cpu_only


def _worker(rank: int, rendezvous: str, lora: bool, activation_checkpointing: bool) -> None:
    torch.set_num_threads(1)
    prepare_spawned_worker()
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=20)
    )
    try:
        torch.manual_seed(51)
        config = tiny_config()
        model = GroupedExperts(config.build_moe_config(torch.float32), backend())
        model.output_transform = ErgoExpertOutputNorm(4, config.hidden_size, config.rms_norm_eps)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(0.3, 0.1)
        if lora:
            norm = model.output_transform
            model = patch_moe_module(model, dim=2, lora_dtype="float32")
            model.output_transform = norm.requires_grad_(False)
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if "lora_" in name:
                        parameter.normal_(0.0, 0.1)
        reference = copy.deepcopy(model)
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp_shard",))
        ErgoParallelizer()._fully_shard_module(
            model, mesh=mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
        )
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            count = 2
            values = torch.randn(count, config.hidden_size, requires_grad=True)
            expected_values = values.detach().clone().requires_grad_()
            weights = torch.full((count, 2), 0.5, requires_grad=True)
            expected_weights = weights.detach().clone().requires_grad_()
            indices = torch.tensor([[0, 1], [2, 3]] if rank == 0 else [[0, 1], [0, 1]])[:count]
            valid = torch.ones(count, dtype=torch.bool)
            actual = (
                checkpoint(model, values, valid, weights, indices, None, model.output_transform, use_reentrant=False)
                if activation_checkpointing
                else model(values, valid, weights, indices, per_expert_output=model.output_transform)
            )
            expected = reference(
                expected_values, valid, expected_weights, indices, per_expert_output=reference.output_transform
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            actual.square().sum().backward()
            expected.square().sum().backward()
            torch.testing.assert_close(values.grad, expected_values.grad, rtol=2e-4, atol=2e-5)
            torch.testing.assert_close(weights.grad, expected_weights.grad, rtol=2e-4, atol=2e-5)
            for name, parameter in model.named_parameters():
                if not parameter.requires_grad:
                    continue
                wanted = reference.get_parameter(name).grad
                assert wanted is not None, name
                dist.all_reduce(wanted)
                wanted.div_(2)
                torch.testing.assert_close(parameter.grad.full_tensor(), wanted, rtol=2e-4, atol=2e-5, msg=name)
    finally:
        dist.destroy_process_group()


@pytest.mark.timeout(120)
@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("activation_checkpointing", [False, True])
def test_different_expert_sets_and_empty_peer(tmp_path: Path, lora: bool, activation_checkpointing: bool) -> None:
    """Unequal active-expert counts preserve outputs and all reduced gradients."""
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"), lora, activation_checkpointing), nprocs=2, join=True)
