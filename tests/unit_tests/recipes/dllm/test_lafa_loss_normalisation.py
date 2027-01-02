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

"""Lafa's loss normalisation over two data-parallel ranks.

The recipe divides every micro-batch's loss sums by the step's token counts summed over all micro-batches and ranks
(``DiffusionLMSFTRecipe._run_train_optim_step``, ``self._dp_allreduce`` of ``pre_step``'s counts). So two ranks holding
one row each give the loss and gradients of one rank holding both rows. The original instead averages per-micro-batch
means, which differs whenever the micro-batches hold different token counts. This is a deliberate departure, noted in
the PR.

Run on two gloo CPU ranks; set ``GLOO_SOCKET_IFNAME=lo0`` on macOS.
"""

import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.cpu_only

WORLD_SIZE = 2
HELPERS = Path(__file__).parent


def _worker(rank: int, init_file: str) -> None:
    sys.path.insert(0, str(HELPERS))
    import test_lafa as helpers

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD_SIZE)
    torch.set_num_threads(1)
    step = helpers.SELF_COND_METADATA["global_step"]
    whole_batch = helpers._batch(helpers.SELF_COND)

    whole_model = helpers._model(helpers.SELF_COND)
    (whole,) = helpers._train_step(helpers._recipe(whole_model, step=step), [whole_batch])

    model = helpers._model(helpers.SELF_COND)
    recipe = helpers._recipe(model, step=step)
    recipe._get_dp_rank = lambda: rank
    recipe._get_dp_group_size = lambda include_cp=False: WORLD_SIZE
    recipe._get_dp_process_group = lambda include_cp=True: dist.group.WORLD
    batch = {key: value[rank : rank + 1] for key, value in whole_batch.items()}
    strategy = recipe.dllm_strategy
    local = torch.tensor(strategy.pre_step(recipe, [batch]), dtype=torch.long)
    counts = local.clone()
    dist.all_reduce(counts)
    num_flow_tokens, num_ar_tokens = (int(count) for count in counts)
    losses: list[torch.Tensor] = []
    strategy.forward_backward(
        recipe,
        0,
        batch,
        loss_buffer=losses,
        num_diffusion_tokens=num_flow_tokens,
        num_ar_tokens=num_ar_tokens,
        num_batches=1,
    )

    # The two rows hold 12 and 4 flow tokens, so the counts the strategy divides by are the global 16 on both ranks.
    expected_local = {0: 12, 1: 4}[rank]
    assert int(local[0]) == expected_local, (rank, local.tolist())
    assert num_flow_tokens == 16, (rank, counts.tolist())

    total = losses[0].detach().clone()
    dist.all_reduce(total)
    torch.testing.assert_close(total, whole.detach(), atol=1e-5, rtol=1e-5)
    for (name, whole_parameter), parameter in zip(whole_model.named_parameters(), model.parameters()):
        if parameter.grad is None:
            assert whole_parameter.grad is None, name
            continue
        # The strategy scales each rank's loss by the data-parallel size, because DDP and FSDP average gradients.
        grad = parameter.grad.detach().clone()
        dist.all_reduce(grad)
        torch.testing.assert_close(grad / WORLD_SIZE, whole_parameter.grad, atol=1e-6, rtol=1e-5, msg=name)

    # Normalising by the rank's own counts, as a per-rank mean would, gives another loss.
    own = losses[0].detach() * num_flow_tokens / int(local[0])
    own_mean = own.clone()
    dist.all_reduce(own_mean)
    assert not torch.allclose(own_mean / WORLD_SIZE, whole.detach(), rtol=1e-3, atol=0.0)
    dist.destroy_process_group()


def test_two_ranks_normalise_by_the_global_token_counts(tmp_path: Path):
    mp.spawn(_worker, args=(str(tmp_path / "init"),), nprocs=WORLD_SIZE, join=True)
