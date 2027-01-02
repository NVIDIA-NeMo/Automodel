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

"""Test per-visit EPLB history and optimizer step boundaries using two Gloo ranks."""

from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from nemo_automodel.components.models.common.utils import BackendConfig
from nemo_automodel.components.moe import eplb_deepep as lb
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.experts import GroupedExpertsDeepEP, _update_eplb_layers
from nemo_automodel.components.moe.parallelizer import _replay_eplb_placement_on_recompute
from nemo_automodel.components.training.utils import prepare_for_grad_accumulation
from nemo_automodel.shared.training_step import begin_step, register_step_hook, reset_step_history

pytestmark = pytest.mark.cpu_only


class _EmptyDispatch:
    """Count executions of a fully masked visit, including checkpoint recomputation."""

    def __init__(self) -> None:
        self.calls = 0

    def token_permutation2(
        self, hidden_states: torch.Tensor, num_local_tokens: int, token_probs: torch.Tensor, token_indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert num_local_tokens == token_indices.shape[0]
        assert token_indices.eq(-1).all()
        self.calls += 1
        return hidden_states[:0], torch.zeros(2, dtype=torch.long), token_probs[:0, 0]

    @staticmethod
    def token_unpermutation(rows: torch.Tensor) -> torch.Tensor:
        return rows


def _layer(group: dist.ProcessGroup) -> GroupedExpertsDeepEP:
    config = MoEConfig(
        n_routed_experts=4,
        n_shared_experts=0,
        n_activated_experts=1,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="softmax",
        route_scale=1.0,
        dim=4,
        inter_dim=4,
        moe_inter_dim=4,
        dtype=torch.float32,
        norm_topk_prob=False,
    )
    backend = BackendConfig(
        experts="torch_mm", dispatcher="hybridep", eplb_replicas=1, eplb_trigger="history", eplb_planner="deepep"
    )
    layer = GroupedExpertsDeepEP(config, backend=backend, dispatcher_backend="hybridep")
    # Only the GPU transport is substituted. Visit accounting and the per-group step hook are real.
    layer.balancer = lb.VisitBalancer(
        group, 2, 1, (4, 8), (4, 4), compact_idle=True, alignment=1, planner=backend.eplb_planner, use_history=True
    )
    register_step_hook(layer, _update_eplb_layers)
    return layer


def _check_eval_and_recompute(layer: GroupedExpertsDeepEP, group: dist.ProcessGroup) -> None:
    mesh = DeviceMesh.from_group(group, device_type="cpu")
    layer.ep_size = group.size()
    layer.n_routed_experts = layer.config.n_routed_experts
    dispatch = _EmptyDispatch()
    layer.token_dispatcher = dispatch
    for name in ("gate_and_up_projs", "down_projs"):
        local = torch.ones_like(getattr(layer, name)[:2])
        setattr(layer, name, nn.Parameter(DTensor.from_local(local, mesh, [Shard(0)])))
    layer.expert_activation = lambda x, p: x.chunk(2, dim=-1)[0] * p
    x = torch.ones(3, 4, requires_grad=True)
    mask = torch.zeros(3, dtype=torch.bool)
    scores = torch.ones(3, 1, requires_grad=True)
    ids = torch.zeros(3, 1, dtype=torch.long)

    def forward(inputs: torch.Tensor) -> torch.Tensor:
        # The input term forces recompute even though the local expert receives no rows.
        return layer(inputs, mask, scores, ids).sum() + inputs.sin().sum()

    assert layer.balancer is not None
    layer.eval()
    with torch.no_grad():
        forward(x)
    assert dispatch.calls == 1 and layer.balancer.history == []
    layer.train()
    with set_checkpoint_early_stop(False):
        loss = checkpoint(
            forward,
            x,
            use_reentrant=False,
            context_fn=_replay_eplb_placement_on_recompute(layer, lambda: (nullcontext(), nullcontext())),
        )
    assert dispatch.calls == 2 and layer.balancer.history == [[0, 0]]
    loss.backward()
    assert dispatch.calls == 3 and layer.balancer.history == [[0, 0]]


def _worker(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    group = dist.group.WORLD
    second_group = dist.new_group([0, 1], backend="gloo")
    mapping = torch.tensor([[-1], [0]], dtype=torch.int32)
    pool = SimpleNamespace(domain=2, rank=rank, group_rank=rank, weights=(torch.empty(0),), host=mapping, ready=Mock())
    props = SimpleNamespace(shared_memory_per_block_optin=232448)
    try:
        with (
            patch.object(lb, "ReplicaPool", return_value=pool),
            patch.object(torch.cuda, "get_device_properties", return_value=props),
        ):
            first = _layer(group)
            second = _layer(group)
            separate = _layer(second_group)
        root = nn.ModuleList([first, second, first, separate])
        a, b, c = first.balancer, second.balancer, separate.balancer
        assert a is not None and b is not None and c is not None
        begin_step([root])

        # Dispatch delivered 20k rows to BOTH ranks, including 16k copies of rank 0's expert on rank 1.
        # The logical load for this visit is [36k, 4k]; the second visit of this same layer is balanced.
        counts = torch.tensor([20000, 0, 0] if rank == 0 else [4000, 0, 16000])
        placement = lb.Placement(pool, mapping)
        a.observe(20000, counts, placement, 20000)
        assert a.history == ([[20000, 0]] if rank == 0 else [[16000, 4000]])
        assert placement.rows == (20000 if rank == 0 else 4000)
        balanced = torch.tensor([10000, 10000])
        a.observe(20000, balanced, None, 20000)
        received = (0, 40000)[rank]
        b.observe(received, torch.tensor([received, 0]), None, 20000)
        c.observe(20000, balanced, None, 20000)
        assert a.enabled == b.enabled == c.enabled == []

        with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
            prepare_for_grad_accumulation([root], pp_enabled=True)
            assert [(call.kwargs["group"], tuple(call.args[0].shape)) for call in reduce.call_args_list] == [
                (group, (3, 2)),
                (second_group, (1, 2)),
            ]
        assert a.enabled == [True, False] and b.enabled == [True] and c.enabled == [False]
        assert a.history == b.history == c.history == []

        a.observe(20000, balanced, None, 20000)
        a.observe(20000, balanced, None, 20000)
        assert a.enabled == [True, False] and b.enabled == [True]
        begin_step([root])
        assert a.enabled == [False, False] and b.enabled == c.enabled == []
        a.observe(received, torch.tensor([received, 0]), None, 20000)
        reset_step_history([root])
        assert a.history == a.enabled == []
        begin_step([root])
        assert a.enabled == []
        _check_eval_and_recompute(first, group)
    finally:
        lb._pools.clear()
        dist.destroy_process_group(second_group)
        dist.destroy_process_group()


def test_per_visit_owner_loads_and_checkpoint_history(tmp_path: Path) -> None:
    """Group reductions preserve loop visit order and count only original training forwards."""
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "init").as_uri(),), nprocs=2)


def test_switching_model_parts_only_advances_the_selected_optimizer():
    """Two models in one process keep independent step boundaries and reuse discovery results."""
    left, right = nn.Linear(2, 2), nn.Linear(2, 2)
    model_a, model_b = nn.ModuleList([left, left]), nn.ModuleList([right])
    updates = []

    def hook(modules, reset):
        updates.append((tuple(modules), reset))

    register_step_hook(left, hook)
    register_step_hook(right, hook)
    begin_step([model_a, model_a])
    begin_step([model_b])
    with patch.object(model_a, "modules", side_effect=AssertionError("rescan")):
        prepare_for_grad_accumulation([model_a], pp_enabled=True)
    assert updates == [((left,), False), ((right,), False), ((left,), False)]
