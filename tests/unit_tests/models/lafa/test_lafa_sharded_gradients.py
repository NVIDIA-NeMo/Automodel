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

"""Lafa's training gradients over two FSDP2 ranks against one process on the same batch."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from nemo_automodel.components.models.lafa.loss import LafaLoss, count_lafa_tokens, lafa_flow_mask
from nemo_automodel.components.models.lafa.model import LafaForCausalLM
from tests.unit_tests.models.lafa.test_lafa_model import SELF_COND, _inputs, _reference_model

pytestmark = pytest.mark.cpu_only

WORLD_SIZE = 2


def _backward(model: LafaForCausalLM, batch: dict[str, torch.Tensor], counts: tuple[int, int]) -> None:
    """Backpropagate the training loss of ``batch``, divided by the token counts of the whole step.

    ``batch`` holds Tensors of shape [batch, sequence], and ``noise`` of shape [batch, sequence, hidden].
    """
    flow = model.flow
    output = model(**batch, self_condition=True, expected_embeddings=True)
    loss = LafaLoss(ar_loss=True, ar_loss_weight=flow.ar_loss_weight, denoise_mse_weight=1.0)
    loss(
        output.logits,
        target_ids=batch["input_ids"],
        answer_mask=batch["answer_mask"],
        flow_mask=lafa_flow_mask(batch["answer_mask"], flow.bd_size),
        clean_embeddings=output.clean_embeddings,
        expected_embeddings=output.expected_embeddings,
        num_flow_tokens=counts[0],
        num_ar_tokens=counts[1],
    ).total_loss.backward()


def _worker(rank: int, init_file: str, mesh_shape: tuple[int, ...]) -> None:
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD_SIZE)
    torch.set_num_threads(1)
    try:
        names = ("dp_shard",) if len(mesh_shape) == 1 else ("dp_replicate", "dp_shard")
        mesh = init_device_mesh("cpu", mesh_shape, mesh_dim_names=names)
        batch = _inputs(SELF_COND)
        assert batch["input_ids"].shape[0] == WORLD_SIZE, "one row per rank"
        counts = count_lafa_tokens([{"loss_mask": batch["answer_mask"]}], _reference_model(SELF_COND).flow.bd_size)

        single = _reference_model(SELF_COND)
        _backward(single, batch, counts)

        sharded = _reference_model(SELF_COND)
        # As NeMo does: the embedding in its own FSDP2 unit, then the rest of the model.
        fully_shard(sharded.backbone.model.embed_tokens, mesh=mesh)
        fully_shard(sharded, mesh=mesh)
        _backward(sharded, {name: value[rank : rank + 1] for name, value in batch.items()}, counts)

        expected = dict(single.named_parameters())
        for name, parameter in sharded.named_parameters():
            gradient, reference = parameter.grad, expected[name].grad
            assert (gradient is None) == (reference is None), name
            if gradient is not None and reference is not None:
                # FSDP2 averages gradients over ranks; the single process holds their sum.
                torch.testing.assert_close(
                    gradient.full_tensor(), reference / WORLD_SIZE, atol=1e-6, rtol=1e-4, msg=name
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("mesh_shape", [(2,), (2, 1)], ids=["fsdp", "hsdp"])
def test_two_rank_gradients_match_one_process(tmp_path: Path, mesh_shape):
    mp.spawn(_worker, args=(str(tmp_path / "init"), mesh_shape), nprocs=WORLD_SIZE, join=True)
