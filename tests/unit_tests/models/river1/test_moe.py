# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""River-1 routing, expert computation, and native PEFT coverage."""

import pytest
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from nemo_automodel.components._peft.lora import apply_lora_to_linear_modules
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.moe import River1Gate, River1MLP
from nemo_automodel.components.moe.router_replay import RouterReplay
from nemo_automodel.shared.peft_config import PeftConfig

pytestmark = pytest.mark.cpu_only


def _config(*, enable_routing_replay: bool = False) -> River1Config:
    return River1Config(
        hidden_size=16,
        num_attention_heads=2,
        head_dim=8,
        local_kv_heads=1,
        global_kv_heads=1,
        global_mla_head_dim=8,
        global_mla_latent_dim=8,
        global_mla_kv_heads=1,
        rotary_dim=4,
        num_experts=4,
        num_experts_per_token=2,
        expert_intermediate_size=8,
        latent_dim=4,
        gated_norm_sites=[],
        gated_norm_rank=4,
        enable_routing_replay=enable_routing_replay,
    )


@pytest.mark.parametrize("layer_idx", [0, 1])
def test_gate_selection_and_live_weights(layer_idx: int) -> None:
    gate = River1Gate(_config(), layer_idx)
    x = torch.ones(3, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        gate.router.zero_()
        gate.router[0].copy_(torch.tensor([1, -1, 2, 2]))
        gate.router_bias.copy_(torch.tensor([4, 5, -8, -8]))
    weights, ids, _ = gate(x, torch.ones(3, dtype=torch.bool))
    assert ids.is_contiguous()  # NCCL gathers the selected IDs on the expert mesh.
    torch.testing.assert_close(ids, torch.tensor([[0, 1]]).expand(3, -1))
    probs = torch.tensor([1.0, -1.0]).sigmoid()
    expected = (2.5 * probs / probs.sum()).to(x.dtype)
    torch.testing.assert_close(weights, expected.expand_as(weights))


def test_recompute_replays_ids_and_differentiates_live_logits() -> None:
    RouterReplay.clear_registry()
    try:
        gate = River1Gate(_config(enable_routing_replay=True), 0)
        values = torch.tensor([0.3, -0.5, 0.7, 0.2])
        with torch.no_grad():
            gate.router.zero_()
            gate.router[0].copy_(values)
            gate.router_bias.copy_(torch.tensor([-100, -100, 100, 100]))
        x = torch.ones(2, 16, requires_grad=True)
        mask = torch.ones(2, dtype=torch.bool)
        with RouterReplay.record():
            gate(x, mask)
        rollout = RouterReplay.collect()
        torch.testing.assert_close(rollout[0], torch.tensor([[2, 3], [2, 3]]))
        with torch.no_grad():
            gate.router_bias.neg_()
            gate.router[0, 2] += 0.5
        assert gate(x, mask)[1][0].tolist() == [0, 1]
        observed = []

        def route(tokens: torch.Tensor) -> torch.Tensor:
            """Capture dispatch IDs in both checkpoint passes.

            Args:
                tokens: Tensor of shape [tokens, hidden].

            Returns:
                Scalar tensor summing the first replayed expert's weight over tokens.
            """
            probs, ids, _ = gate(tokens, mask)
            observed.append(ids.detach().clone())
            return probs[:, 0].sum()

        with RouterReplay.replay(rollout), set_checkpoint_early_stop(False):
            loss = checkpoint(route, x, use_reentrant=False)
            loss.backward()
        assert len(observed) == 2
        for ids in observed:
            torch.testing.assert_close(ids, rollout[0])
        current = torch.tensor([1.2, 0.2], requires_grad=True)
        p = current.sigmoid()
        expected = 2 * 2.5 * p[0] / (p.sum() + gate.eps)
        expected.backward()
        torch.testing.assert_close(loss.detach(), expected.detach())
        torch.testing.assert_close(gate.router.grad[:, 2:], current.grad.expand(16, -1))
        assert torch.count_nonzero(gate.router.grad[:, :2]) == 0
    finally:
        RouterReplay.clear_registry()


def test_routed_expert_forward_and_lora_update() -> None:
    torch.manual_seed(17)
    cfg = _config()
    mlp = River1MLP(cfg, 0, BackendConfig(linear="torch", dispatcher="torch", experts="torch")).float()
    moe = mlp.moe
    with torch.no_grad():
        moe.gate.router.normal_(std=0.2)
        moe.experts.gate_and_up_projs.normal_(std=0.3)
        moe.experts.down_projs.normal_(std=0.3)
        mlp.norm.weight.fill_(1)
        moe.fc1_latent_proj[1].weight.fill_(1)
    read = torch.randn(2, 3, cfg.hidden_size)
    actual, h = mlp(read)
    norm = F.rms_norm(read, (cfg.hidden_size,), eps=cfg.layer_norm_eps)
    torch.testing.assert_close(h, norm)
    latent = F.rms_norm(norm @ moe.fc1_latent_proj[0].weight.T, (cfg.latent_dim,), eps=cfg.layer_norm_eps)
    scores = norm @ moe.gate.router
    chosen = scores.topk(2, dim=-1).indices
    probs = scores.gather(-1, chosen).sigmoid()
    probs = cfg.router_combine_sum * probs / (probs.sum(-1, keepdim=True) + cfg.router_combine_eps)
    expert_outputs = []
    for expert in range(cfg.num_experts):
        gate_w, up_w = moe.experts.gate_and_up_projs[expert].chunk(2, dim=-1)
        expert_outputs.append((F.silu(latent @ gate_w) * (latent @ up_w)) @ moe.experts.down_projs[expert])
    all_outputs = torch.stack(expert_outputs, dim=-2)
    selected = all_outputs.gather(-2, chosen.unsqueeze(-1).expand(-1, -1, -1, cfg.latent_dim))
    expected = (selected * probs.unsqueeze(-1)).sum(-2) @ moe.fc2_latent_proj.weight.T
    torch.testing.assert_close(actual, expected)

    peft = PeftConfig(target_modules=["experts"], dim=2, alpha=4, use_memory_efficient_lora=False)
    assert apply_lora_to_linear_modules(mlp, peft) == 1
    trainable = {k: v for k, v in moe.experts.named_parameters() if v.requires_grad}
    assert set(trainable) == {"lora_gate_and_up_A", "lora_gate_and_up_B", "lora_down_A", "lora_down_B"}
    optimizer = torch.optim.SGD(trainable.values(), lr=0.1)
    before = {k: v.detach().clone() for k, v in trainable.items()}
    for _ in range(2):
        optimizer.zero_grad()
        mlp(read)[0].square().sum().backward()
        optimizer.step()
    for k, param in trainable.items():
        assert param.grad is not None and param.grad.abs().sum() > 0
        assert not torch.equal(param, before[k])
