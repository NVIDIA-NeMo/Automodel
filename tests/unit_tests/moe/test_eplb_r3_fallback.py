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

"""Check logical replay through the planner capacity fallback and an optimizer update."""

from unittest.mock import Mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from nemo_automodel.components.moe import eplb_deepep
from nemo_automodel.components.moe.router_replay import RouterReplay, replay_and_gather


@pytest.mark.usefixtures("clean_router_replay_registry")
def test_replayed_fallback_matches_owner_adamw(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replay different logical IDs, score them live, and update only canonical weights."""
    handle = RouterReplay()
    target = torch.tensor([[3, 2], [1, 0], [2, 1], [0, 3], [1, 3], [2, 0]])
    scores = torch.arange(24, dtype=torch.float32).reshape(6, 4).div(24).requires_grad_()
    owner = torch.nn.Parameter(torch.tensor([1.0, 3.0, 7.0, 9.0]))
    ref_scores = scores.detach().clone().requires_grad_()
    ref_owner = torch.nn.Parameter(owner.detach().clone())
    # Two ranks, two owners and one replica slot each. Expert 1 is replicated on rank 1.
    inverse = torch.tensor([0, 1, -1, 2, 3, 1])
    move = torch.tensor([0, 5, 3, 4])
    planner = Mock()
    planner.lb_get_redundancy_mapping.side_effect = lambda ids, *args, **kwargs: (move[ids], torch.tensor([[-1], [1]]))
    monkeypatch.setattr(eplb_deepep, "_MAX_ROUTES", 4)
    visits = []

    def compute(logits: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        live = logits.softmax(-1)
        probs, logical = replay_and_gather(handle, live, live.topk(2).indices)
        physical, _ = eplb_deepep.plan_routes(planner, logical, 2, 2, 1)
        decoded = inverse[physical]
        visits.append((logical.detach().clone(), decoded, probs.detach().clone()))
        return (probs * weights[decoded]).sum()

    with RouterReplay.replay([target]), set_checkpoint_early_stop(False):
        loss = checkpoint(compute, scores, owner, use_reentrant=False)
        loss.backward()
    expected_probs = ref_scores.softmax(-1).gather(1, target)
    expected = (expected_probs * ref_owner[target]).sum()
    expected.backward()
    assert len(visits) == 2
    for ids, decoded, probs in visits:
        torch.testing.assert_close(ids, target)
        torch.testing.assert_close(decoded, target)
        torch.testing.assert_close(probs, expected_probs)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(scores.grad, ref_scores.grad)
    torch.testing.assert_close(owner.grad, ref_owner.grad)
    torch.optim.AdamW([owner], lr=0.01).step()
    torch.optim.AdamW([ref_owner], lr=0.01).step()
    torch.testing.assert_close(owner, ref_owner)
    assert not torch.equal(target, scores.topk(2).indices)
