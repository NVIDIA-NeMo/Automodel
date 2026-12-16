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

"""The fine-tuning recipe draws a looped model's loop count when the model is wrapped in DDP."""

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
    """One gloo rank: draw the step's loop count of a DDP-wrapped Dory and train one step with it.

    Args:
        rank: Global rank.
        world_size: Number of ranks.
        init_file: Path of the file used for the process-group rendezvous.

    Raises:
        AssertionError: If the recipe's draw is not the schedule's count of this rank of the data-parallel group.
    """
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(0)
        model = _tiny_dory().train()
        ddp = nn.parallel.DistributedDataParallel(model)
        recipe = object.__new__(TrainFinetuneRecipeForNextTokenPrediction)
        recipe.model_parts = [ddp]
        recipe.step_scheduler = SimpleNamespace(step=4)
        recipe._get_dp_process_group = lambda include_cp=False: dist.group.WORLD

        num_loops = recipe._draw_num_loops()

        assert num_loops == model.loop_schedule(4, rank, world_size)
        draws = [None] * world_size
        dist.all_gather_object(draws, num_loops)
        assert 1 in draws  # the rotating one-loop rank: the schedule saw the data-parallel group
        ids = torch.randint(0, 128, (2, 9), generator=torch.Generator().manual_seed(rank))
        ddp(input_ids=ids, labels=ids, num_loops=num_loops).loss.backward()  # different loop counts per rank
    finally:
        dist.destroy_process_group()


def test_the_recipe_draws_a_ddp_wrapped_models_loop_count(tmp_path):
    mp.spawn(_run, args=(2, str(tmp_path / "init")), nprocs=2, join=True)
