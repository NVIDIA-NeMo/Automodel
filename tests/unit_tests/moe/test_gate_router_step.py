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

"""Router losses a gate attaches for backward and the per-step state it records."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import Gate, sequence_count
from nemo_automodel.components.moe.megatron.moe_utils import MoEAuxLossAutoScaler
from nemo_automodel.components.moe.router_stats import (
    RouterRecording,
    RoutingTraceRequest,
    global_aux_loss,
    normalized_router_probs,
    router_z_loss,
    sequence_aux_loss,
    topk_indicator,
)

pytestmark = pytest.mark.cpu_only

DIM = 8
NUM_EXPERTS = 4
TOPK = 2


def _config(**overrides: float | str | bool) -> MoEConfig:
    config = MoEConfig(
        n_routed_experts=NUM_EXPERTS,
        n_shared_experts=0,
        n_activated_experts=TOPK,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="softmax",
        route_scale=1.0,
        dim=DIM,
        inter_dim=16,
        moe_inter_dim=16,
        norm_topk_prob=False,
        dtype=torch.float32,
    )
    return replace(config, **overrides)


def _gate(**overrides: float | str | bool) -> Gate:
    torch.manual_seed(0)
    gate = Gate(_config(**overrides))
    with torch.no_grad():
        gate.weight.normal_(std=0.5)
    return gate.train()


@pytest.fixture(autouse=True)
def _backward_scale() -> Iterator[None]:
    MoEAuxLossAutoScaler.main_loss_backward_scale = torch.tensor(0.5)
    yield
    MoEAuxLossAutoScaler.main_loss_backward_scale = None


def _tokens(num_sequences: int = 2, tokens_per_sequence: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(num_sequences * tokens_per_sequence, DIM, generator=torch.Generator().manual_seed(1))
    token_mask = torch.ones(x.shape[0], dtype=torch.bool)
    token_mask[tokens_per_sequence - 1] = False
    return x, token_mask


def test_sequence_count_flattens_leading_dimensions() -> None:
    assert sequence_count(torch.Size([3, 7, DIM])) == 3
    assert sequence_count(torch.Size([2, 3, 7, DIM])) == 6
    assert sequence_count(torch.Size([7, DIM])) == 1


@pytest.mark.parametrize("score_func", ["softmax", "sigmoid"])
def test_router_losses_reach_the_router_weight_through_the_aux_loss_scale(score_func: str) -> None:
    """Router gradient = backward scale * sum(coeff * d loss / d weight); the routing weights are unchanged."""
    coefficients = {"seq_aux_loss_coeff": 0.1, "global_aux_loss_coeff": 0.01, "z_loss_coeff": 1e-3}
    gate = _gate(score_func=score_func, **coefficients)
    x, token_mask = _tokens()
    valid = token_mask.float()
    gate.start_router_step(RouterRecording())

    weights, indices, _ = gate(x, token_mask, None, num_sequences=2)
    (weights * 0).sum().backward()

    reference = _gate(score_func=score_func)
    reference_weights, reference_indices, _ = reference(x, token_mask, None)
    torch.testing.assert_close(weights, reference_weights)
    torch.testing.assert_close(indices, reference_indices)

    logits = F.linear(x, reference.weight)
    probs = normalized_router_probs(logits, score_func)
    aux_map = topk_indicator(probs.detach().topk(TOPK, dim=-1).indices, NUM_EXPERTS, valid)
    fraction = aux_map.sum(dim=0) / (TOPK * valid.sum())
    expected_loss = (
        coefficients["seq_aux_loss_coeff"] * sequence_aux_loss(probs, aux_map, valid, 2, TOPK, None)
        + coefficients["global_aux_loss_coeff"] * global_aux_loss(probs, valid, fraction, None)
        + coefficients["z_loss_coeff"] * router_z_loss(logits, valid, None)
    )
    (expected_gradient,) = torch.autograd.grad(0.5 * expected_loss, reference.weight)
    torch.testing.assert_close(gate.weight.grad, expected_gradient)


def test_step_state_accumulates_every_training_microbatch() -> None:
    gate = _gate(aux_loss_coeff=0.01, seq_aux_loss_coeff=0.1, z_loss_coeff=1e-3)
    gate.start_router_step(RouterRecording(loads=True, microbatch_loads=True))
    loads, losses = [], []
    for seed in range(3):
        x = torch.randn(6, DIM, generator=torch.Generator().manual_seed(seed))
        token_mask = torch.tensor([True] * (6 - seed) + [False] * seed)
        _, indices, aux_loss = gate(x, token_mask, None, num_sequences=2)
        loads.append(torch.bincount(indices[token_mask].flatten(), minlength=NUM_EXPERTS))
        losses.append((aux_loss.detach(), token_mask.sum()))

    state = gate.router_step_state
    assert state.valid_tokens.item() == 6 + 5 + 4
    torch.testing.assert_close(state.expert_load, torch.stack(loads).sum(dim=0))
    torch.testing.assert_close(torch.stack(state.microbatch_loads), torch.stack(loads))
    assert set(state.loss_sums) == {"aux_loss", "seq_aux_loss", "z_loss"}
    torch.testing.assert_close(state.loss_sums["aux_loss"], sum(loss * tokens for loss, tokens in losses))


def test_eval_and_no_grad_forwards_record_nothing() -> None:
    gate = _gate(seq_aux_loss_coeff=0.1)
    x, token_mask = _tokens()
    gate.start_router_step(RouterRecording(loads=True))
    with torch.no_grad():
        gate(x, token_mask, None, num_sequences=2)
    gate.eval()
    gate(x, token_mask, None, num_sequences=2)
    assert gate.router_step_state.valid_tokens is None
    assert gate.router_step_state.expert_load is None


def test_step_state_is_replaced_not_modified() -> None:
    gate = _gate()
    gate.start_router_step(RouterRecording(loads=True, diagnostics=True, trace=RoutingTraceRequest(max_tokens=3)))
    x, token_mask = _tokens()
    gate(x, token_mask, None, num_sequences=2)
    snapshot = gate.checkpoint_step_state()
    load = snapshot.router_step_state.expert_load.clone()

    gate(x, token_mask, None, num_sequences=2)

    assert gate.router_step_state is not snapshot.router_step_state
    torch.testing.assert_close(snapshot.router_step_state.expert_load, load)
    assert len(snapshot.router_step_state.captures) == 1 and len(gate.router_step_state.captures) == 2
    gate.restore_step_state(snapshot)
    assert gate.router_step_state is snapshot.router_step_state


def test_trace_captures_the_leading_tokens_on_the_cpu() -> None:
    gate = _gate()
    gate.start_router_step(
        RouterRecording(trace=RoutingTraceRequest(max_tokens=3, save_logits=True, save_hidden_states=True))
    )
    x, token_mask = _tokens(num_sequences=1, tokens_per_sequence=4)
    _, indices, _ = gate(x, token_mask, None)

    (capture,) = gate.router_step_state.captures
    assert capture.num_tokens == 4
    torch.testing.assert_close(capture.indices, indices[:3])
    torch.testing.assert_close(capture.token_mask, token_mask[:3])
    torch.testing.assert_close(capture.logits, F.linear(x[:3], gate.weight).detach())
    torch.testing.assert_close(capture.hidden_states, x[:3])


def test_global_aux_loss_needs_a_started_step() -> None:
    gate = _gate(global_aux_loss_coeff=0.01)
    x, token_mask = _tokens()
    with pytest.raises(RuntimeError, match="start_step"):
        gate(x, token_mask, None, num_sequences=2)


def test_sequences_must_split_the_tokens_evenly() -> None:
    gate = _gate(seq_aux_loss_coeff=0.1)
    x, token_mask = _tokens()
    with pytest.raises(ValueError, match="equal sequences"):
        gate(x, token_mask, None, num_sequences=3)


@pytest.mark.parametrize(
    ("field", "value"), [("seq_aux_loss_coeff", -0.1), ("global_aux_loss_coeff", -1.0), ("z_loss_coeff", -1e-3)]
)
def test_negative_loss_coefficients_are_rejected(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        _config(**{field: value})
