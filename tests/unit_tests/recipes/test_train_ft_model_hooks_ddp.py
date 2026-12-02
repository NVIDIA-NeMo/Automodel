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

"""The fine-tuning recipe finds a model's optional training hooks when the model is wrapped in DDP."""

from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from nemo_automodel.components.models.dory.config import DoryConfig
from nemo_automodel.components.models.dory.model import DoryForCausalLM, LoopSchedule
from nemo_automodel.recipes.llm.train_ft import TrainFinetuneRecipeForNextTokenPrediction


def _tiny_dory() -> DoryForCausalLM:
    """Small 8-block Dory with a loop schedule and the recurrent block (layers 2-5) in the root FSDP unit.

    Returns:
        The fp32 model on CPU.
    """
    config = DoryConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=8,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        n_input_layers=2,
        n_recurrent_layers=4,
        n_output_layers=2,
        n_recurrent_loops=2,
        sliding_window=5,
        layer_types=["sliding_attention", "mlp", "full_attention", "mlp"] * 2,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "default", "rope_theta": 1e6},
        },
        initializer_range=0.02,
    )
    # One loop on half the data-parallel ranks; the recurrent block stays in the root unit (layers 2-5).
    return DoryForCausalLM(
        config, loop_schedule=LoopSchedule(max_loops=3, one_loop_rank_fraction=0.5), fsdp_root_layers="2-5"
    )


def _run(rank: int, world_size: int, init_file: str) -> None:
    """One gloo rank: run the recipe's training hooks on a DDP-wrapped Dory around one Adam step.

    Args:
        rank: Global rank.
        world_size: Number of ranks.
        init_file: Path of the file used for the process-group rendezvous.

    Raises:
        AssertionError: If the step-start hook did not see the data-parallel group or the nGPT weights are not
            back on the unit sphere after the optimizer-step hook.
    """
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(0)
        model = _tiny_dory().train()
        ddp = nn.parallel.DistributedDataParallel(model)
        optimizer = torch.optim.Adam(ddp.parameters(), lr=1e-2)
        recipe = object.__new__(TrainFinetuneRecipeForNextTokenPrediction)
        recipe.model_parts = [ddp]
        recipe.optimizer = [optimizer]
        recipe.step_scheduler = SimpleNamespace(step=4)
        recipe._get_dp_process_group = lambda include_cp=False: dist.group.WORLD

        metrics = recipe._run_train_step_start_hooks()
        assert metrics.get("num_loops") == float(model._train_num_loops)
        draws = [None] * world_size
        dist.all_gather_object(draws, model._train_num_loops)
        assert 1 in draws  # the rotating one-loop rank: the schedule saw the data-parallel group

        ids = torch.randint(0, 128, (2, 9), generator=torch.Generator().manual_seed(rank))
        ddp(input_ids=ids, labels=ids).loss.backward()
        optimizer.step()
        recipe._run_optimizer_step_hooks()
        for name, weight, axis in model.ngpt_weight_specs():
            norms = weight.detach().float().norm(dim=axis)
            torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=0, msg=name)
    finally:
        dist.destroy_process_group()


def test_model_training_hooks_run_under_ddp(tmp_path):
    mp.spawn(_run, args=(2, str(tmp_path / "init")), nprocs=2, join=True)
