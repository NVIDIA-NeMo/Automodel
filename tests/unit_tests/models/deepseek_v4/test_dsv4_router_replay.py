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

"""Rollout Routing Replay (R3) through the DeepSeek-V4 hash and vision gates."""

from __future__ import annotations

import pytest
import torch

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.deepseek_v4.config import DeepseekV4Config
from nemo_automodel.components.models.deepseek_v4.model import (
    DeepseekV4ForCausalLM,
    DeepseekV4HashGate,
    DeepseekV4VisionGate,
)
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.router_replay import RouterReplay

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def clean_router_replay_registry():
    """Isolate the process-global RouterReplay registry and the compiled expert kernels' recompile
    budget around each test, so the outcome does not depend on which tests ran before in the process."""
    RouterReplay.clear_registry()
    torch.compiler.reset()
    yield
    RouterReplay.clear_registry()
    torch.compiler.reset()


def _gate_config() -> DeepseekV4Config:
    return DeepseekV4Config(vocab_size=32, hidden_size=16, n_routed_experts=8, num_experts_per_tok=2)


def _moe_config(enable_routing_replay: bool = True) -> MoEConfig:
    return MoEConfig(
        dim=16,
        inter_dim=8,
        moe_inter_dim=8,
        n_routed_experts=8,
        n_shared_experts=0,
        n_activated_experts=2,
        n_expert_groups=0,
        n_limited_groups=0,
        train_gate=True,
        gate_bias_update_factor=0.0,
        score_func="sqrtsoftplus",
        route_scale=1.0,
        aux_loss_coeff=0.0,
        norm_topk_prob=True,
        force_e_score_correction_bias=True,
        enable_routing_replay=enable_routing_replay,
        dtype=torch.float32,
    )


def _build_gate(kind: str, enable_routing_replay: bool = True) -> DeepseekV4HashGate | DeepseekV4VisionGate:
    torch.manual_seed(0)
    config, moe_config = _gate_config(), _moe_config(enable_routing_replay)
    if kind == "hash":
        gate = DeepseekV4HashGate(config, moe_config)
    else:
        gate = DeepseekV4VisionGate(
            config, moe_config, gate_precision=torch.float32, hash_routing=kind == "vision_hash"
        )
    gate.init_weights() if kind == "hash" else gate.init_dsv4_weights()
    with torch.no_grad():
        gate.weight.normal_()
    return gate


def _route(gate: DeepseekV4HashGate | DeepseekV4VisionGate, x: torch.Tensor, input_ids: torch.Tensor):
    if isinstance(gate, DeepseekV4VisionGate):
        gate.set_routing_context(input_ids, None)
    else:
        gate.set_input_ids(input_ids)
    return gate(x, torch.ones(x.shape[0], dtype=torch.bool), None)


@pytest.mark.parametrize("kind", ["hash", "vision", "vision_hash"])
def test_gate_without_routing_replay_has_no_handle(kind):
    gate = _build_gate(kind, enable_routing_replay=False)
    assert gate.router_replay is None
    assert RouterReplay.instances() == []


@pytest.mark.parametrize("kind", ["hash", "vision", "vision_hash"])
def test_gate_records_live_selection(kind):
    gate = _build_gate(kind)
    x, input_ids = torch.randn(5, 16), torch.randint(0, 32, (1, 5))
    _, live_indices, _ = _route(gate, x, input_ids)

    with RouterReplay.record():
        _route(gate, x, input_ids)

    assert RouterReplay.instances() == [gate.router_replay]
    assert torch.equal(RouterReplay.collect()[0], live_indices)


@pytest.mark.parametrize("kind", ["hash", "vision", "vision_hash"])
def test_gate_replays_selection_with_live_weights(kind):
    gate = _build_gate(kind)
    x, input_ids = torch.randn(5, 16), torch.randint(0, 32, (1, 5))
    _, live_indices, _ = _route(gate, x, input_ids)
    target = (live_indices + 3) % 8
    assert not torch.equal(target, live_indices)

    with RouterReplay.replay([target]):
        weights, indices, _ = _route(gate, x, input_ids)
        weights.sum().backward()

    assert torch.equal(indices, target)
    # The replayed experts are weighted with the live, recomputed router scores.
    scores = torch.nn.functional.softplus(x @ gate.weight.detach().T).sqrt()
    expected = scores.gather(1, target)
    expected = expected / expected.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(weights.detach(), expected)
    assert gate.weight.grad is not None


@pytest.mark.parametrize("score_func", ["sqrtsoftplus", "sigmoid", "softmax"])
def test_hash_gate_weights_and_gradients_match_dense_scores(score_func: str) -> None:
    """Repeated IDs accumulate gradients and softmax retains its full denominator."""
    gate = _build_gate("hash", enable_routing_replay=False)
    gate.score_func = score_func
    gate.tid2eid[:2] = torch.tensor([[4, 4], [2, 7]])
    x = torch.randn(2, 16, requires_grad=True)
    weights, ids, _ = _route(gate, x, torch.tensor([[0, 1]]))
    assert torch.equal(ids, gate.tid2eid[:2])

    logits = x @ gate.weight.T
    if score_func == "sqrtsoftplus":
        scores = torch.nn.functional.softplus(logits).sqrt()
    elif score_func == "sigmoid":
        scores = logits.sigmoid()
    else:
        scores = logits.softmax(dim=-1)
    reference = scores.gather(1, ids)
    if score_func != "softmax":
        reference = reference / (reference.sum(dim=-1, keepdim=True) + 1e-20)
    torch.testing.assert_close(weights, reference)
    upstream = torch.tensor([[1.0, -0.5], [0.25, -1.0]])
    actual_grads = torch.autograd.grad(weights, (x, gate.weight), upstream)
    reference_grads = torch.autograd.grad(reference, (x, gate.weight), upstream)
    torch.testing.assert_close(actual_grads, reference_grads)


def _tiny_model(**config_overrides) -> DeepseekV4ForCausalLM:
    torch.manual_seed(0)
    fields = dict(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        qk_rope_head_dim=4,
        q_lora_rank=8,
        o_lora_rank=8,
        o_groups=1,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        compress_ratios=[0, 0, 0],
        num_hash_layers=1,
        index_n_heads=2,
        index_head_dim=8,
        index_topk=2,
        max_position_embeddings=32,
        num_nextn_predict_layers=0,
        torch_dtype="float32",
    )
    fields.update(config_overrides)
    model = DeepseekV4ForCausalLM(
        DeepseekV4Config(**fields),
        backend=BackendConfig(
            attn="sdpa", linear="torch", rms_norm="torch", rope_fusion=False, dispatcher="torch", experts="torch_mm"
        ),
        moe_overrides={"enable_routing_replay": True},
    )
    model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.float32)
    return model


def test_model_registers_one_handle_per_moe_layer_and_round_trips():
    model = _tiny_model()
    gates = [layer.mlp.gate for layer in model.model.layers.values()]
    assert [type(gate) for gate in gates] == [DeepseekV4HashGate, *([type(gates[1])] * 2)]

    # The generic gates MoE built before the hash gate replaced one are not left registered.
    assert RouterReplay.instances() == [gate.router_replay for gate in gates]

    tokens = torch.randint(0, 64, (1, 8))
    with torch.no_grad(), RouterReplay.record():
        reference = model(tokens).logits
    recorded = RouterReplay.collect()
    assert [tuple(indices.shape) for indices in recorded] == [(8, 2)] * len(gates)

    with torch.no_grad(), RouterReplay.replay(recorded):
        replayed = model(tokens).logits
    torch.testing.assert_close(replayed, reference, rtol=0, atol=0)
