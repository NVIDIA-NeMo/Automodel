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

"""Real two-rank FSDP2 coverage for data-dependent DSA indexer execution.

A dense selection skips the frozen indexer, so whether the indexer runs differs across
data-parallel ranks. FSDP2 all-gathers a unit when its forward starts, so a unit inside
the indexer would make the ranks' collective order diverge and hang. Both FSDP entry
points are covered: dense blocks (EP1) and the MoE flow (EP2), which groups by the
model's strict FP32 modules.
"""

from __future__ import annotations

import copy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import FSDPModule
from torch.nn import functional as F

from nemo_automodel.components.distributed import FSDP2Config, MeshContext, MoEParallelizerConfig
from nemo_automodel.components.distributed.mesh import ParallelismSizes
from nemo_automodel.components.distributed.model_parallelizer import parallelize_model
from nemo_automodel.components.models.mistral_large4.model import MistralLarge4ForCausalLM
from tests.unit_tests.models.mistral_large4.test_model import make_model

# Over the default budget on purpose: every spawned rank re-imports torch.
pytestmark = [pytest.mark.timeout(120), pytest.mark.cpu_only]

_WORLD_SIZE = 2
# index_topk is 3: three tokens select densely and skip the indexer, seven tokens run it.
_TOKENS_PER_RANK = (3, 7)


def _loss(model: MistralLarge4ForCausalLM, ids: torch.Tensor) -> torch.Tensor:
    """Next-token cross entropy of one unpadded sequence.

    Args:
        model: Sharded or unsharded tiny model.
        ids: Token IDs of shape [tokens].

    Returns:
        Scalar FP32 loss.
    """
    logits = model(ids[None]).logits[0]
    return F.cross_entropy(logits[:-1].float(), ids[1:])


def _check_rank_dependent_indexer(rank: int, rendezvous: str, ep_size: int) -> None:
    """Train one step where only rank 1 runs the indexer; compare with one process."""
    torch.set_num_threads(1)
    # A diverged collective order hangs; fail within the test budget instead.
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=_WORLD_SIZE, timeout=timedelta(seconds=60)
    )
    try:
        # Four experts split evenly over two EP ranks.
        reference = make_model(dtype=torch.bfloat16, n_routed_experts=4)
        with torch.no_grad():
            for name, param in reference.named_parameters():
                if "k_norm" in name:
                    # The released checkpoint stores this FP32-computing norm in BF16.
                    param.copy_(torch.randn_like(param).bfloat16())
        mesh = MeshContext.build(
            FSDP2Config(activation_checkpointing=False),
            ParallelismSizes(dp_size=_WORLD_SIZE, ep_size=ep_size),
            activation_checkpointing=False,
            world_size=_WORLD_SIZE,
            timeout_minutes=1,
            moe_parallel_config=MoEParallelizerConfig(),
        )
        model = parallelize_model(copy.deepcopy(reference), mesh)
        assert [
            name for name, module in model.named_modules() if ".indexer" in name and isinstance(module, FSDPModule)
        ] == []

        indexer_calls = []
        for layer in model.model.layers:
            if layer.self_attn.indexer is not None:
                layer.self_attn.indexer.register_forward_hook(lambda *_: indexer_calls.append(rank))
        generator = torch.Generator().manual_seed(0)
        batches = [
            torch.randint(0, reference.config.vocab_size, (tokens,), generator=generator) for tokens in _TOKENS_PER_RANK
        ]
        loss = _loss(model, batches[rank])
        loss.backward()
        assert bool(indexer_calls) == (rank == 1)

        grad_sums: dict[str, torch.Tensor] = {}
        for index, ids in enumerate(batches):
            reference.zero_grad(set_to_none=True)
            expected_loss = _loss(reference, ids)
            expected_loss.backward()
            if index == rank:
                torch.testing.assert_close(loss, expected_loss, atol=0, rtol=0)
            for name, param in reference.named_parameters():
                if param.grad is not None:
                    grad_sums[name] = grad_sums.get(name, 0) + param.grad.float()
        actual_grads = {name: param.grad for name, param in model.named_parameters() if param.grad is not None}
        assert actual_grads.keys() == grad_sums.keys()
        for name, grad in actual_grads.items():
            actual = grad.full_tensor()
            assert actual.isfinite().all(), name
            if ep_size > 1 and ".mlp.experts." in name:
                # EP experts sum over data-parallel ranks; the step's EP grad scaling divides later.
                # Both ranks' tokens meet in one grouped GEMM, which changes only the reduction order.
                torch.testing.assert_close(actual, grad_sums[name].to(actual.dtype), msg=name)
            else:
                # FSDP averages FP32 gradients over the data-parallel ranks.
                expected = (grad_sums[name] / _WORLD_SIZE).to(actual.dtype)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0, msg=name)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("ep_size", [1, 2])
def test_rank_dependent_indexer_keeps_fsdp_collectives_aligned(tmp_path: Path, ep_size: int) -> None:
    """Only one rank runs the indexer; both finish the step with unsharded gradients."""
    rendezvous = str(tmp_path / "rendezvous")
    mp.spawn(_check_rank_dependent_indexer, args=(rendezvous, ep_size), nprocs=_WORLD_SIZE, join=True)
