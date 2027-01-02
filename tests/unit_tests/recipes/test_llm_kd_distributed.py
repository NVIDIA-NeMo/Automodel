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
from transformers.models.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config

from nemo_automodel.components.distributed import ParallelismSizes
from nemo_automodel.components.loss.kd_loss import KDLoss
from nemo_automodel.components.loss.masked_ce import MaskedCrossEntropy
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.deepseek_v3.model import DeepseekV3ForCausalLM
from nemo_automodel.components.moe.megatron.moe_utils import MoEAuxLossAutoScaler
from nemo_automodel.components.training.loop_schedule import LoopScheduled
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


def test_non_pp_kd_commits_step_history_once_before_microbatches(single_rank_gloo):
    """The same student observes the previous step only after both microbatches."""
    from nemo_automodel.shared.training_step import register_step_hook

    model = nn.Linear(1, 1)
    device_mesh = DeviceMesh("cpu", torch.tensor([0]), mesh_dim_names=("tp",))
    recipe = _make_recipe(model, device_mesh, None)
    history = []
    steps = []

    def commit(modules, reset):
        assert modules == [model] and not reset
        steps.append(tuple(history))
        history.clear()

    def train_microbatch(i, batch, **kwargs):
        history.append(i)
        return torch.tensor(1.0), torch.tensor(0.75), torch.tensor(0.25)

    register_step_hook(model, commit)
    recipe._forward_backward_step = train_microbatch
    for _ in range(3):
        recipe._run_train_optim_step([{"labels": torch.tensor([[1, 2]])}] * 2, max_grad_norm=None)
    assert steps == [(), (0, 1), (0, 1)]
    assert history == [0, 1]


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


class _LoopedModel(_MixedMeshModel, LoopScheduled):
    """A looped student whose loop schedule draws 2 loops at every step."""

    def __init__(self, expert_mesh: DeviceMesh, dense_mesh: DeviceMesh) -> None:
        """Create the parameters (see :class:`_MixedMeshModel`) and the schedule.

        Args:
            expert_mesh: Mesh of the ``expert`` parameter.
            dense_mesh: Mesh of the ``dense`` parameter.
        """
        super().__init__(expert_mesh, dense_mesh)
        self.draws = []
        self.loop_schedule = self._draw

    def _draw(self, step: int, dp_rank: int, dp_size: int) -> int:
        """Record the draw.

        Args:
            step: Training step passed by the recipe.
            dp_rank: Data-parallel rank passed by the recipe.
            dp_size: Data-parallel size passed by the recipe.

        Returns:
            2 loops.
        """
        self.draws.append((step, dp_rank, dp_size))
        return 2


def test_llm_kd_step_passes_the_students_drawn_loop_count(single_rank_gloo):
    """KD draws a looped student's loop count once per step, passes it to every student forward and logs it."""
    expert_mesh = DeviceMesh("cpu", torch.tensor([0]), mesh_dim_names=("ep",))
    dense_mesh = DeviceMesh("cpu", torch.tensor([0]), mesh_dim_names=("dp_shard_cp",))
    model = _LoopedModel(expert_mesh, dense_mesh)
    _set_grads(model, expert_grad=0.0, dense_grad=1.0)
    recipe = _make_recipe(model, DeviceMesh("cpu", torch.tensor([0]), mesh_dim_names=("tp",)), expert_mesh)
    recipe._get_dp_process_group = lambda include_cp=False: None
    recipe._forward_backward_step = Mock(return_value=(torch.tensor(1.0), torch.tensor(0.75), torch.tensor(0.25)))

    metrics = recipe._run_train_optim_step([{"labels": torch.tensor([[1, 2]])}] * 2, max_grad_norm=None)

    assert model.draws == [(1, 0, 1)]  # once per step: the recipe's step, one rank
    assert [call.kwargs["num_loops"] for call in recipe._forward_backward_step.call_args_list] == [2, 2]
    assert metrics.metrics["num_loops"] == 2.0


def _make_deepseek_v3(*, num_layers: int = 1) -> DeepseekV3ForCausalLM:
    """Build a tiny DeepSeek-V3 in float32 on CPU, with four routed experts and two active per token."""
    config = DeepseekV3Config(
        vocab_size=32,
        hidden_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=128,
        moe_intermediate_size=32,
        n_routed_experts=4,
        n_shared_experts=0,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=1.0,
        norm_topk_prob=False,
        max_position_embeddings=32,
        q_lora_rank=32,
        kv_lora_rank=16,
        qk_head_dim=16,
        qk_nope_head_dim=12,
        qk_rope_head_dim=4,
        v_head_dim=16,
        first_k_dense_replace=0,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        torch_dtype="float32",
    )
    backend = BackendConfig(
        linear="torch",
        attn="sdpa",
        rms_norm="torch",
        rope_fusion=False,
        experts="torch_mm",
        dispatcher="torch",
        fake_balanced_gate=False,
    )
    model = DeepseekV3ForCausalLM(config, backend=backend)
    model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.float32)
    return model


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("sizes", "rank", "case", "warning_count"),
    [
        (ParallelismSizes(dp_size=2), 0, "moe", 1),
        (ParallelismSizes(cp_size=2), 0, "moe", 1),
        (ParallelismSizes(dp_size=2), 1, "moe", 0),
        (ParallelismSizes(), 0, "moe", 0),
        (ParallelismSizes(), 0, "separate_teacher", 0),
        (ParallelismSizes(tp_size=2), 0, "moe", 0),
        (ParallelismSizes(dp_size=2, ep_size=2), 0, "moe", 0),
        (ParallelismSizes(dp_size=2, pp_size=2), 0, "moe", 0),
        (ParallelismSizes(dp_size=2), 0, "dense", 0),
        (ParallelismSizes(dp_size=2), 0, "fixed_bias", 0),
    ],
)
def test_llm_kd_setup_warns_once_for_local_gate_bias(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    sizes: ParallelismSizes,
    rank: int,
    case: str,
    warning_count: int,
) -> None:
    """Only the first student rank warns, once even with two gates."""
    monkeypatch.setattr(llm_kd, "_verify_tokenizer_compatibility", Mock())
    monkeypatch.setattr(llm_kd.TrainFinetuneRecipeForNextTokenPrediction, "setup", Mock())
    monkeypatch.setattr(llm_kd, "_build_teacher_model", Mock(return_value=nn.Identity()))
    monkeypatch.setattr(llm_kd, "_build_teacher_model_with_pp", Mock())
    student = nn.Linear(1, 1) if case == "dense" else _make_deepseek_v3(num_layers=2)
    if case == "fixed_bias":
        for block in student.model.layers.values():
            block.mlp.gate.bias_update_factor = 0.0

    dp_size = sizes.dp_size or 1
    student_size = dp_size * sizes.cp_size * sizes.tp_size * sizes.pp_size
    recipe = _make_recipe(student, None, None)
    recipe.cfg = SimpleNamespace(dataloader=None, get={}.get, checkpoint=SimpleNamespace(load_metadata_with_gloo=False))
    recipe.separate_meshes = case == "separate_teacher"
    recipe.kd_mesh_bridge = Mock(is_teacher=False)
    recipe.kd_distributed_setups = SimpleNamespace(student_ranks=tuple(range(student_size)))
    recipe.dist_env = SimpleNamespace(rank=rank, world_size=student_size + int(recipe.separate_meshes), device="cpu")
    recipe.mesh_context = sizes
    recipe.distributed_setup = None
    recipe.pp_enabled = sizes.pp_size > 1
    recipe.pp = Mock()
    recipe.pipeline_config = None
    recipe.activation_checkpointing = False
    recipe._get_dp_group_size = lambda include_cp=False: dp_size * sizes.cp_size if include_cp else dp_size

    recipe.setup()

    warnings = [record for record in caplog.records if record.name == llm_kd.__name__ and record.levelname == "WARNING"]
    assert len(warnings) == warning_count
    if warnings:
        assert "local expert counts" in warnings[0].message
        assert "expert parallelism" in warnings[0].message


@pytest.mark.cpu_only
def test_llm_kd_non_pp_step_balances_the_experts_of_a_moe_student() -> None:
    """Each non-PP KD step moves the student's gate correction bias toward the experts it used least."""
    torch.manual_seed(0)
    student = _make_deepseek_v3().train()
    gate = student.model.layers["0"].mlp.gate
    routed_experts = []
    gate.register_forward_hook(lambda _module, _args, output: routed_experts.append(output[1]))

    recipe = _make_recipe(student, None, None)
    recipe.teacher_model = _make_deepseek_v3().eval()
    recipe._offload_teacher_model = False
    recipe.te_quantization = None
    recipe.distributed_config = None
    recipe.dist_env = SimpleNamespace(device=torch.device("cpu"))
    recipe.kd_loss_fn = KDLoss()

    bias_before = gate.e_score_correction_bias.clone()
    tokens = torch.randint(1, 32, (2, 8))
    recipe._run_train_optim_step([{"input_ids": tokens, "labels": tokens}], max_grad_norm=None)

    (expert_ids,) = routed_experts
    load = torch.bincount(expert_ids.flatten(), minlength=4).float()
    assert load.min() < load.max()
    torch.testing.assert_close(
        gate.e_score_correction_bias, bias_before + gate.bias_update_factor * torch.sign(load.mean() - load)
    )
