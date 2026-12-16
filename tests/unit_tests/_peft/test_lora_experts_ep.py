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

"""Two CPU ranks: the per-expert loop of ``GroupedExpertsLoRA`` with expert biases under expert parallelism.

Every parameter is sharded over the experts, so each rank must index the local shard of a bias with the local
expert index. Rank 1 holds experts 4 to 7 and receives every routed row, in uneven numbers per expert; rank 0
receives none and runs the placeholder. One forward, backward and SGD step is compared with a single process
that holds all experts and all tokens.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from nemo_automodel.components._peft.lora_experts import GroupedExpertsLoRA
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.experts import GroupedExperts

pytestmark = pytest.mark.cpu_only

_WORLD_SIZE = 2
_N_EXPERTS = 8
_TOP_K = 2
_DIM = 16
_INTER_DIM = 32
_LORA_NAMES = ("lora_gate_and_up_A", "lora_gate_and_up_B", "lora_down_A", "lora_down_B")
# Rank 0 feeds 3 tokens and rank 1 feeds 2. Expert 4 gets 5 rows, experts 5 and 6 get 2, expert 7 gets 1.
_TOKENS_PER_RANK = (3, 2)
_INDICES = ((4, 5), (4, 6), (4, 7), (5, 4), (6, 4))


def _build_experts() -> GroupedExpertsLoRA:
    """Return LoRA experts whose projections, biases and adapters are all nonzero, from a fixed seed."""
    config = MoEConfig(
        n_routed_experts=_N_EXPERTS,
        n_shared_experts=0,
        n_activated_experts=_TOP_K,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="softmax",
        route_scale=1.0,
        dim=_DIM,
        inter_dim=_INTER_DIM,
        moe_inter_dim=_INTER_DIM,
        norm_topk_prob=False,
        expert_bias=True,
        expert_activation="swiglu",
        dtype=torch.float32,
    )
    experts = GroupedExpertsLoRA(GroupedExperts(config), lora_dim=4, alpha=8)
    generator = torch.Generator().manual_seed(4321)
    with torch.no_grad():
        for param in experts.parameters():
            param.copy_(torch.randn(param.shape, generator=generator) * 0.05)
    return experts


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _step(experts: GroupedExpertsLoRA, tokens: slice) -> dict[str, torch.Tensor]:
    """Run one forward, backward and SGD step on the tokens in ``tokens``.

    Returns:
        The output [tokens, dim], the gradients of the input [tokens, dim] and of the router weights
        [tokens, top_k], and per adapter its gradient and its updated value, each [local_experts, ...].
    """
    generator = torch.Generator().manual_seed(2468)
    num_tokens = sum(_TOKENS_PER_RANK)
    x = torch.randn(num_tokens, _DIM, generator=generator)[tokens].requires_grad_(True)
    weights = torch.rand(num_tokens, _TOP_K, generator=generator)[tokens].requires_grad_(True)
    output_grad = torch.randn(num_tokens, _DIM, generator=generator)[tokens]
    indices = torch.tensor(_INDICES)[tokens]
    token_mask = torch.ones(indices.shape[0], dtype=torch.bool)

    optimizer = torch.optim.SGD([getattr(experts, name) for name in _LORA_NAMES], lr=0.1)
    output = experts(x, token_mask, weights, indices)
    output.backward(output_grad)
    result = {"output": output.detach(), "x.grad": x.grad, "weights.grad": weights.grad}
    for name in _LORA_NAMES:
        result[f"{name}.grad"] = _local(getattr(experts, name).grad).clone()
    optimizer.step()
    for name in _LORA_NAMES:
        result[f"{name}.updated"] = _local(getattr(experts, name)).detach()
    return result


def _worker(rank: int, rendezvous: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=_WORLD_SIZE, timeout=timedelta(seconds=60)
    )
    try:
        reference = _step(_build_experts(), slice(None))
        # Guard against a vacuous pass: the routed experts train, the experts of rank 0 see no row.
        assert torch.count_nonzero(reference["lora_down_B.grad"][_N_EXPERTS // _WORLD_SIZE :]) > 0
        assert torch.count_nonzero(reference["lora_down_B.grad"][: _N_EXPERTS // _WORLD_SIZE]) == 0

        mesh = init_device_mesh("cpu", (_WORLD_SIZE,), mesh_dim_names=("ep",))
        experts = _build_experts()
        for name, param in list(experts.named_parameters(recurse=False)):
            sharded = nn.Parameter(distribute_tensor(param.detach(), mesh, [Shard(0)]))
            sharded.requires_grad = param.requires_grad
            experts.register_parameter(name, sharded)
        assert isinstance(experts.gate_up_proj_bias, DTensor) and isinstance(experts.down_proj_bias, DTensor)

        tokens = slice(sum(_TOKENS_PER_RANK[:rank]), sum(_TOKENS_PER_RANK[: rank + 1]))
        local_experts = slice(rank * _N_EXPERTS // _WORLD_SIZE, (rank + 1) * _N_EXPERTS // _WORLD_SIZE)
        for key, value in _step(experts, tokens).items():
            expected = reference[key][local_experts if key.startswith("lora_") else tokens]
            torch.testing.assert_close(value, expected, rtol=1e-5, atol=1e-6, msg=f"rank {rank}: {key}")
    finally:
        dist.destroy_process_group()


def test_lora_loop_with_expert_biases_matches_single_process_on_two_ranks(tmp_path) -> None:
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"),), nprocs=_WORLD_SIZE, join=True)
