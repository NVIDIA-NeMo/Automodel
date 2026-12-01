# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

import time
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate

from nemo_automodel.components.loss.masked_ce import MaskedCrossEntropy
from nemo_automodel.components.moe.megatron.moe_utils import MoEAuxLossAutoScaler
from nemo_automodel.recipes.llm import kd as llm_kd


class _MixedMeshModel(nn.Module):
    """Two scalar parameters that live on different device meshes.

    Args:
        expert_mesh: Mesh carrying the expert-parallel axis; the ``expert``
            parameter is a replicated ``DTensor`` of shape [1] on it.
        dense_mesh: Mesh carrying the data-parallel axis; the ``dense``
            parameter is a replicated ``DTensor`` of shape [1] on it.
    """

    def __init__(self, expert_mesh: DeviceMesh, dense_mesh: DeviceMesh) -> None:
        super().__init__()
        self.register_parameter(
            "expert",
            nn.Parameter(
                DTensor.from_local(
                    torch.tensor([10.0]),
                    expert_mesh,
                    (Replicate(),),
                    run_check=False,
                )
            ),
        )
        self.register_parameter(
            "dense",
            nn.Parameter(
                DTensor.from_local(
                    torch.tensor([20.0]),
                    dense_mesh,
                    (Replicate(),),
                    run_check=False,
                )
            ),
        )


def _set_grads(model: _MixedMeshModel, expert_grad: float, dense_grad: float) -> None:
    """Attach replicated scalar gradients, each of shape [1], on the parameter's own mesh."""
    model.expert.grad = DTensor.from_local(
        torch.tensor([expert_grad]),
        model.expert.device_mesh,
        (Replicate(),),
        run_check=False,
    )
    model.dense.grad = DTensor.from_local(
        torch.tensor([dense_grad]),
        model.dense.device_mesh,
        (Replicate(),),
        run_check=False,
    )


def _make_recipe(model, device_mesh, moe_mesh):
    """Build a bare KD recipe carrying only the state the optimizer step touches."""
    recipe = object.__new__(llm_kd.KnowledgeDistillationRecipeForNextTokenPrediction)
    recipe.model_parts = [model]
    recipe.pp_enabled = False
    recipe.device_mesh = device_mesh
    recipe.moe_mesh = moe_mesh
    recipe.optimizer = [torch.optim.SGD(model.parameters(), lr=0.1)]
    recipe.lr_scheduler = None
    recipe.checkpointer = SimpleNamespace(maybe_wait_for_staging=lambda: None)
    recipe.cfg = {}
    recipe.timestamp = time.perf_counter() - 1.0
    recipe.step_scheduler = SimpleNamespace(step=1, epoch=0)
    recipe.loss_fn = MaskedCrossEntropy(ignore_index=0)
    recipe.kd_ratio = 0.5
    recipe.kd_loss_fn = SimpleNamespace(temperature=1.0)
    recipe._ce_loss_buffer = []
    recipe._kd_loss_buffer = []
    recipe._dp_allreduce = lambda tensor, include_cp=False: tensor
    recipe._get_dp_group_size = lambda include_cp=False: 1
    recipe._get_cp_group_size = lambda: 1
    return recipe


def _tp_only_mesh(tp_size: int):
    """Mock a world mesh whose only queried axis is ``tp`` of the requested size."""
    mesh = Mock()
    mesh.mesh_dim_names = ("dp_shard_cp", "tp")
    mesh.mesh = torch.tensor([0])
    mesh.__getitem__ = Mock(return_value=Mock(size=Mock(return_value=tp_size)))
    return mesh


@pytest.fixture
def single_rank_gloo():
    """Single-rank gloo process group so DTensor collectives resolve locally."""
    assert not dist.is_initialized()
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    try:
        yield
    finally:
        dist.destroy_process_group()


def test_llm_kd_non_pp_step_clips_gradients_across_device_meshes(single_rank_gloo):
    """The non-PP KD step clips mixed EP and DP DTensor gradients together."""
    expert_mesh = DeviceMesh("cpu", torch.tensor([0]), mesh_dim_names=("ep",))
    dense_mesh = DeviceMesh("cpu", torch.tensor([0]), mesh_dim_names=("dp_shard_cp",))
    device_mesh = DeviceMesh("cpu", torch.tensor([0]), mesh_dim_names=("tp",))

    model = _MixedMeshModel(expert_mesh, dense_mesh)
    _set_grads(model, expert_grad=3.0, dense_grad=4.0)

    recipe = _make_recipe(model, device_mesh, expert_mesh)
    recipe._forward_backward_step = Mock(return_value=(torch.tensor(1.0), torch.tensor(0.75), torch.tensor(0.25)))

    metrics = recipe._run_train_optim_step(
        [{"labels": torch.tensor([[0, 1], [0, 2]])}],
        max_grad_norm=2.5,
    )

    assert metrics.metrics["grad_norm"] == pytest.approx(5.0)
    assert metrics.metrics["num_label_tokens"] == 2
    assert MoEAuxLossAutoScaler.main_loss_backward_scale.item() == pytest.approx(1.0)
    torch.testing.assert_close(model.expert.to_local().detach(), torch.tensor([9.85]))
    torch.testing.assert_close(model.dense.to_local().detach(), torch.tensor([19.8]))
    assert model.expert.grad is None
    assert model.dense.grad is None


def test_llm_kd_non_pp_step_undoes_expert_tp_replication(single_rank_gloo):
    """Custom-MoE TP replicas are divided out of expert grads before clipping."""
    expert_mesh = DeviceMesh("cpu", torch.tensor([0]), mesh_dim_names=("ep",))
    dense_mesh = DeviceMesh("cpu", torch.tensor([0]), mesh_dim_names=("dp_shard_cp",))

    model = _MixedMeshModel(expert_mesh, dense_mesh)
    # The custom-MoE TP path marks the model when it replicates the token path,
    # which accumulates every expert gradient tp_size times.
    model._nemo_moe_tp_requires_replica_sync = True
    _set_grads(model, expert_grad=6.0, dense_grad=4.0)

    recipe = _make_recipe(model, _tp_only_mesh(tp_size=2), expert_mesh)
    recipe._forward_backward_step = Mock(return_value=(torch.tensor(1.0), torch.tensor(0.75), torch.tensor(0.25)))

    metrics = recipe._run_train_optim_step(
        [{"labels": torch.tensor([[1, 2]])}],
        max_grad_norm=2.5,
    )

    # Expert grad 6.0 is divided by the tp_size=2 replication factor to 3.0,
    # the dense grad is untouched, so the global norm is √(3²+4²)=5.0.
    assert metrics.metrics["grad_norm"] == pytest.approx(5.0)
    assert MoEAuxLossAutoScaler.main_loss_backward_scale.item() == pytest.approx(1.0)
    # Clipping halves both grads (2.5/5.0), then SGD(lr=0.1) applies them.
    torch.testing.assert_close(model.expert.to_local().detach(), torch.tensor([9.85]))
    torch.testing.assert_close(model.dense.to_local().detach(), torch.tensor([19.8]))


def test_llm_kd_pp_step_undoes_expert_tp_replication(single_rank_gloo):
    """The PP KD step applies the same expert TP replication correction."""
    expert_mesh = DeviceMesh("cpu", torch.tensor([0]), mesh_dim_names=("ep",))
    dense_mesh = DeviceMesh("cpu", torch.tensor([0]), mesh_dim_names=("dp_shard_cp",))
    pp_mesh = DeviceMesh("cpu", torch.tensor([0]), mesh_dim_names=("pp",))

    model = _MixedMeshModel(expert_mesh, dense_mesh)
    model._nemo_moe_tp_requires_replica_sync = True
    _set_grads(model, expert_grad=6.0, dense_grad=4.0)

    device_mesh = Mock()
    device_mesh.mesh_dim_names = ("pp", "tp")
    device_mesh.mesh = torch.tensor([0])
    device_mesh.__getitem__ = Mock(
        side_effect=lambda axis: pp_mesh if axis == "pp" else Mock(size=Mock(return_value=2))
    )

    recipe = _make_recipe(model, device_mesh, expert_mesh)
    recipe.pp_enabled = True
    recipe.pp = SimpleNamespace(pp_batch_size=2, pp_microbatch_size=1)
    recipe.dist_env = SimpleNamespace(device=torch.device("cpu"), rank=0, is_main=True)
    recipe._forward_backward_step_pp = Mock(
        side_effect=lambda i, batch, loss_buffer, num_label_tokens, num_batches: loss_buffer.append(torch.tensor(1.0))
    )

    metrics = recipe._run_train_optim_step(
        [{"labels": torch.tensor([[0, 1], [0, 2]])}],
        max_grad_norm=1.25,
    )

    # PP first divides every grad by num_label_tokens/dp_group_size = 2 (6→3, 4→2),
    # then the tp_size=2 replication factor halves the expert grad (3→1.5),
    # so the global norm is √(1.5²+2²)=2.5.
    assert metrics.metrics["grad_norm"] == pytest.approx(2.5)
    assert metrics.metrics["num_label_tokens"] == 2
    assert MoEAuxLossAutoScaler.main_loss_backward_scale.item() == pytest.approx(1.0)
    # Clipping halves both grads (1.25/2.5), then SGD(lr=0.1) applies them.
    torch.testing.assert_close(model.expert.to_local().detach(), torch.tensor([9.925]))
    torch.testing.assert_close(model.dense.to_local().detach(), torch.tensor([19.9]))


def test_llm_kd_validation_uses_loss_ignore_index(monkeypatch):
    monkeypatch.setattr(llm_kd, "ScopedRNG", lambda **kwargs: nullcontext())
    monkeypatch.setattr(llm_kd.torch.cuda, "max_memory_allocated", lambda: 0)
    recipe = object.__new__(llm_kd.KnowledgeDistillationRecipeForNextTokenPrediction)
    recipe.pp_enabled = False
    recipe.model_parts = [nn.Linear(1, 1)]
    recipe.loss_fn = MaskedCrossEntropy(ignore_index=0)
    recipe.dist_env = SimpleNamespace(device=torch.device("cpu"))
    recipe.step_scheduler = SimpleNamespace(step=1, epoch=0)
    recipe.optimizer = [SimpleNamespace(param_groups=[{"lr": 0.1}])]
    recipe._dp_allreduce = lambda tensor, include_cp=False: tensor
    seen_num_label_tokens = []

    def _forward_backward_step(idx, batch, *, num_label_tokens, num_batches, is_train=True):
        seen_num_label_tokens.append(num_label_tokens)
        return torch.tensor(1.0), torch.tensor(0.75), torch.tensor(0.25)

    recipe._forward_backward_step = _forward_backward_step

    metrics = recipe._run_validation_epoch([{"labels": torch.tensor([[0, 1], [0, 2]])}])

    assert seen_num_label_tokens == [2]
    assert metrics.metrics["num_label_tokens"] == 2
    assert metrics.metrics["val_loss"] == pytest.approx(1.0)


class _HookedModel(_MixedMeshModel):
    """Records the optional model training hooks the recipe calls around the optimizer step."""

    def __init__(self, expert_mesh: DeviceMesh, dense_mesh: DeviceMesh) -> None:
        """Create the parameters (see :class:`_MixedMeshModel`) and an empty event log.

        Args:
            expert_mesh: Mesh of the ``expert`` parameter.
            dense_mesh: Mesh of the ``dense`` parameter.
        """
        super().__init__(expert_mesh, dense_mesh)
        self.events = []

    def on_train_step_start(self, step, dp_group):
        """Record the step-start hook.

        Args:
            step: Training step passed by the recipe.
            dp_group: Data-parallel process group passed by the recipe.

        Returns:
            The metrics ``{"num_loops": 2.0}``.
        """
        self.events.append(("step_start", step, dp_group))
        return {"num_loops": 2.0}

    def on_optimizer_step(self, optimizer):
        """Record the optimizer-step hook with the value of the ``dense`` parameter (a replicated ``[1]`` DTensor).

        Args:
            optimizer: The optimizer that stepped.
        """
        # Called after the update: the parameter already holds the stepped value.
        self.events.append(("optimizer_step", optimizer, self.dense.to_local().item()))


@pytest.mark.parametrize("pp_enabled", [False, True])
def test_llm_kd_step_calls_model_training_hooks(single_rank_gloo, pp_enabled):
    """KD calls the student's step-start hook before the forward and its optimizer hook after the update."""
    expert_mesh = DeviceMesh("cpu", torch.tensor([0]), mesh_dim_names=("ep",))
    dense_mesh = DeviceMesh("cpu", torch.tensor([0]), mesh_dim_names=("dp_shard_cp",))
    model = _HookedModel(expert_mesh, dense_mesh)
    _set_grads(model, expert_grad=0.0, dense_grad=1.0)

    if pp_enabled:
        pp_mesh = DeviceMesh("cpu", torch.tensor([0]), mesh_dim_names=("pp",))
        device_mesh = Mock()
        device_mesh.mesh_dim_names = ("pp", "tp")
        device_mesh.mesh = torch.tensor([0])
        device_mesh.__getitem__ = Mock(
            side_effect=lambda axis: pp_mesh if axis == "pp" else Mock(size=Mock(return_value=1))
        )
    else:
        device_mesh = DeviceMesh("cpu", torch.tensor([0]), mesh_dim_names=("tp",))
    recipe = _make_recipe(model, device_mesh, expert_mesh)
    recipe._get_dp_process_group = lambda include_cp=True: None

    def forward(*args, **kwargs):
        """Stand-in for the recipe's forward/backward step that records the call.

        Args:
            *args: The recipe's positional arguments (micro-batch index and batch dict with a ``labels`` tensor
                ``[1, 2]``); ignored.
            **kwargs: The recipe's keyword arguments. With pipeline parallelism, ``loss_buffer`` (a list) is
                appended to in place with a 0-d fp32 ``1.0``.

        Returns:
            ``None`` with pipeline parallelism, else the 0-d fp32 ``(local_loss, kd_loss, ce_loss)`` that
            ``_forward_backward_step`` returns.
        """
        model.events.append("forward")
        if pp_enabled:
            kwargs["loss_buffer"].append(torch.tensor(1.0))
            return None
        return torch.tensor(1.0), torch.tensor(0.75), torch.tensor(0.25)

    if pp_enabled:
        recipe.pp_enabled = True
        recipe.pp = SimpleNamespace(pp_batch_size=1, pp_microbatch_size=1)
        recipe.dist_env = SimpleNamespace(device=torch.device("cpu"), rank=0, is_main=True)
        recipe._forward_backward_step_pp = Mock(
            side_effect=lambda i, batch, loss_buffer, num_label_tokens, num_batches: forward(loss_buffer=loss_buffer)
        )
    else:
        recipe._forward_backward_step = Mock(side_effect=forward)

    metrics = recipe._run_train_optim_step([{"labels": torch.tensor([[1, 2]])}], max_grad_norm=None)

    assert [e if isinstance(e, str) else e[0] for e in model.events] == ["step_start", "forward", "optimizer_step"]
    assert model.events[0][1:] == (1, None)
    assert model.events[2][1] is recipe.optimizer[0]
    assert model.events[2][2] < 20.0  # the hook saw the updated parameter
    assert metrics.metrics["num_loops"] == 2.0
