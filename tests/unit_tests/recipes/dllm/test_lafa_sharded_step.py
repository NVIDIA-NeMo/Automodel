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
#
# Provenance: the parity tests use fixtures/reference.npz and fixtures/reference_self_cond.npz of
# tests/unit_tests/models/lafa: training forwards of the original FlowModelWrapper from large-flow-lms
# (https://github.com/lafa-gh/large-flow-lms) at commit 40885e933dd2798e4589e57a8cf1883839c76f0f,
# Apache License 2.0, at global steps 0 and 1 (see that directory's tests). The checks mirror src/lafa/flow_model.py
# (the time draws of _prepare_flow_input lines 614-628, _use_self_cond_this_step lines 854-866).

"""One Lafa optimizer step on two FSDP2 ranks against one process on the same samples.

The step has two micro-batches, self-conditioning, and a time-warper estimation forward after each backward, which
also feeds the second micro-batch's flow times. The gradients and their norm are read right after the micro-batches,
where the recipe clips: nothing may reshard the model in between.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

from nemo_automodel.components.training.utils import scale_grads_and_clip_grad_norm
from nemo_automodel.recipes.dllm.train_lafa import LafaSFTRecipe
from tests.unit_tests.recipes.dllm.test_lafa import (
    DLLM_CFG,
    SELF_COND,
    SELF_COND_METADATA,
    _batch,
    _fixed_draw,
    _model,
    _recipe,
)

pytestmark = pytest.mark.cpu_only

WORLD_SIZE = 2
MICRO_BATCHES = 2
STEP = SELF_COND_METADATA["global_step"]
# The warper shapes the flow times from the first step, and learns from extra estimation forwards on every step.
DLLM = {**DLLM_CFG, "time_warp_start_step": 0, "warp_uniform_est": True, "warp_est_every": 1}


def _step(recipe, batch: dict[str, torch.Tensor], counts: tuple[int, int]) -> None:
    """``batch`` holds Tensors of shape [batch, sequence]."""
    for index in range(MICRO_BATCHES):
        recipe.dllm_strategy.forward_backward(
            recipe,
            index,
            batch,
            loss_buffer=[],
            num_diffusion_tokens=counts[0],
            num_ar_tokens=counts[1],
            num_batches=MICRO_BATCHES,
        )


def _worker(rank: int, init_file: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD_SIZE)
    torch.set_num_threads(1)
    try:
        whole_batch = _batch(SELF_COND)
        assert whole_batch["input_ids"].shape[0] == WORLD_SIZE, "one row per rank"

        single_model = _model(SELF_COND)
        single = _recipe(single_model, step=STEP, grad_acc_steps=MICRO_BATCHES, dllm_cfg=DLLM)
        micro_counts = single.dllm_strategy.pre_step(single, [whole_batch])
        counts = (MICRO_BATCHES * micro_counts[0], MICRO_BATCHES * micro_counts[1])
        _step(single, whole_batch, counts)

        model = _model(SELF_COND)
        recipe = _recipe(model, step=STEP, grad_acc_steps=MICRO_BATCHES, dllm_cfg=DLLM)
        recipe._get_dp_rank = lambda: rank
        recipe._get_dp_group_size = lambda include_cp=False: WORLD_SIZE
        recipe._get_dp_process_group = lambda include_cp=True: dist.group.WORLD
        mesh = init_device_mesh("cpu", (WORLD_SIZE,), mesh_dim_names=("dp_shard",))
        # As NeMo does: the embedding and each decoder layer in their own FSDP2 units, then the root.
        for module in [model.backbone.model.embed_tokens, *model.backbone.model.layers, model]:
            fully_shard(module, mesh=mesh)
        _step(recipe, {name: value[rank : rank + 1] for name, value in whole_batch.items()}, counts)

        expected = dict(single_model.named_parameters())
        for name, parameter in model.named_parameters():
            assert isinstance(parameter, DTensor), name
            gradient, reference = parameter.grad, expected[name].grad
            assert (gradient is None) == (reference is None), name
            if gradient is not None and reference is not None:
                torch.testing.assert_close(gradient.full_tensor(), reference, atol=1e-6, rtol=1e-4, msg=name)
        # A limit far above the norm, so the call only measures it.
        norm = scale_grads_and_clip_grad_norm(1e9, [model])
        single_norm = scale_grads_and_clip_grad_norm(1e9, [single_model])
        assert float(norm) == pytest.approx(float(single_norm), rel=1e-4)
        torch.testing.assert_close(recipe.time_warper.loss_ema, single.time_warper.loss_ema, atol=1e-5, rtol=1e-5)
        assert not torch.equal(single.time_warper.loss_ema, torch.ones_like(single.time_warper.loss_ema))

        # Validation where one rank has no complete answer block scores as one process with both rows.
        short = torch.zeros_like(whole_batch["loss_mask"][:1])
        short[:, 4:6] = 1
        validation = {**whole_batch, "loss_mask": torch.cat([short, whole_batch["loss_mask"][1:]])}
        torch.cuda.max_memory_allocated = lambda *args, **kwargs: 0
        losses = []
        for each, batch in ((single, validation), (recipe, {k: v[rank : rank + 1] for k, v in validation.items()})):
            each.step_scheduler.epoch = 0
            each.optimizer = [SimpleNamespace(param_groups=[{"lr": 0.0}])]
            each.dllm_strategy.sample_flow = _fixed_draw
            each._dp_allreduce = (
                (lambda tensor, include_cp=False: tensor)
                if each is single
                else (lambda tensor, include_cp=False: dist.all_reduce(tensor) or tensor)
            )
            losses.append(LafaSFTRecipe._run_validation_epoch(each, [batch]).metrics["val_loss"])
        assert losses[1] == pytest.approx(losses[0], rel=1e-5) and losses[0] > 0
    finally:
        dist.destroy_process_group()


def test_two_rank_step_matches_one_process(tmp_path: Path):
    mp.spawn(_worker, args=(str(tmp_path / "init"),), nprocs=WORLD_SIZE, join=True)
