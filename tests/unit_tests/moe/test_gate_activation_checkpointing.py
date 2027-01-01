# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression coverage for MoE gate accounting and routing under activation checkpointing."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from dataclasses import replace

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import create_selective_checkpoint_contexts, set_checkpoint_early_stop
from torch.utils.flop_counter import FlopCounterMode

from nemo_automodel.components.distributed.activation_checkpointing import unwrap_checkpoint_wrapper
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import FakeBalancedGate, Gate, MoE, _shuffled_expert_indices
from nemo_automodel.components.moe.parallelizer import apply_ac


class _TinyMoEBlock(nn.Module):
    def __init__(self, config: MoEConfig):
        super().__init__()
        backend = BackendConfig(
            linear="torch",
            attn="sdpa",
            rms_norm="torch",
            experts="torch",
            dispatcher="torch",
            enable_hf_state_dict_adapter=False,
        )
        self.mlp = MoE(config, backend)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run the tiny MoE block.

        Args:
            hidden_states: Tensor of shape [batch, sequence, hidden].

        Returns:
            Tensor of shape [batch, sequence, hidden].
        """
        return self.mlp(hidden_states)


class _TinyMoEDecoder(nn.Module):
    def __init__(self, config: MoEConfig):
        super().__init__()
        self.layers = nn.ModuleDict({"0": _TinyMoEBlock(config)})
        self.moe_config = config

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run the decoder block.

        Args:
            hidden_states: Tensor of shape [batch, sequence, hidden].

        Returns:
            Tensor of shape [batch, sequence, hidden].
        """
        return self.layers["0"](hidden_states)


class _TinyMoEModel(nn.Module):
    def __init__(self, config: MoEConfig):
        super().__init__()
        self.model = _TinyMoEDecoder(config)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run the tiny MoE model.

        Args:
            hidden_states: Tensor of shape [batch, sequence, hidden].

        Returns:
            Tensor of shape [batch, sequence, hidden].
        """
        return self.model(hidden_states)


def _tiny_moe_config() -> MoEConfig:
    return MoEConfig(
        n_routed_experts=4,
        n_shared_experts=0,
        n_activated_experts=2,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=1e-3,
        aux_loss_coeff=0.0,
        score_func="softmax",
        route_scale=1.0,
        dim=8,
        inter_dim=16,
        moe_inter_dim=16,
        norm_topk_prob=False,
        dtype=torch.float32,
    )


def _get_gate(model: _TinyMoEModel) -> Gate:
    block = unwrap_checkpoint_wrapper(model.model.layers["0"])
    assert isinstance(block.mlp.gate, Gate)
    return block.mlp.gate


def _forward_backward(
    model: _TinyMoEModel,
    hidden_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Run one forward/backward step and capture numerical results.

    Args:
        model: Tiny MoE model under test.
        hidden_states: Tensor of shape [batch, sequence, hidden].

    Returns:
        Output tensor of shape [batch, sequence, hidden], input gradient tensor
        of the same shape, parameter gradients keyed by parameter name, and
        cumulative expert-load tensors of shape [experts] captured after the
        forward and backward passes.
    """
    with set_checkpoint_early_stop(False):
        output = model(hidden_states)
    load_after_forward = _get_gate(model)._cumulative_expert_load
    assert load_after_forward is not None
    load_after_forward = load_after_forward.clone()

    output.float().square().mean().backward()
    assert hidden_states.grad is not None
    parameter_grads = {
        name.replace("._checkpoint_wrapped_module", ""): parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }

    load_after_backward = _get_gate(model)._cumulative_expert_load
    assert load_after_backward is not None
    return (
        output.detach(),
        hidden_states.grad.detach().clone(),
        parameter_grads,
        load_after_forward,
        load_after_backward.clone(),
    )


def _assert_gate_load_and_gradient_parity(device: torch.device, checkpoint_kwargs: dict[str, bool]) -> None:
    torch.manual_seed(1234)
    reference_model = _TinyMoEModel(_tiny_moe_config()).to(device).train()
    with torch.no_grad():
        for parameter in reference_model.parameters():
            parameter.normal_(mean=0.0, std=0.02)
    checkpointed_model = copy.deepcopy(reference_model)
    apply_ac(checkpointed_model, hidden_size=8, num_experts=4, **checkpoint_kwargs)

    inputs = torch.randn(2, 3, 8, device=device)
    reference = _forward_backward(reference_model, inputs.clone().requires_grad_(True))
    checkpointed = _forward_backward(checkpointed_model, inputs.clone().requires_grad_(True))

    (
        reference_output,
        reference_input_grad,
        reference_parameter_grads,
        reference_forward_load,
        reference_backward_load,
    ) = reference
    (
        checkpointed_output,
        checkpointed_input_grad,
        checkpointed_parameter_grads,
        checkpointed_forward_load,
        checkpointed_backward_load,
    ) = checkpointed

    torch.testing.assert_close(checkpointed_output, reference_output)
    torch.testing.assert_close(checkpointed_input_grad, reference_input_grad)
    assert checkpointed_parameter_grads.keys() == reference_parameter_grads.keys()
    for name, reference_grad in reference_parameter_grads.items():
        torch.testing.assert_close(checkpointed_parameter_grads[name], reference_grad)

    torch.testing.assert_close(reference_backward_load, reference_forward_load)
    torch.testing.assert_close(checkpointed_forward_load, reference_forward_load)
    torch.testing.assert_close(checkpointed_backward_load, checkpointed_forward_load)
    assert checkpointed_backward_load.sum().item() == inputs.shape[0] * inputs.shape[1] * 2


@pytest.mark.parametrize(
    "checkpoint_kwargs",
    [
        pytest.param({}, id="router-selective"),
        pytest.param({"selective": True}, id="operator-selective"),
        pytest.param({"ignore_router": False}, id="full"),
    ],
)
def test_gate_load_is_accumulated_once_for_each_activation_checkpointing_mode(
    checkpoint_kwargs: dict[str, bool],
) -> None:
    _assert_gate_load_and_gradient_parity(torch.device("cpu"), checkpoint_kwargs)


def _shuffled_steps(
    model: _TinyMoEModel, inputs: torch.Tensor, *, checkpointed: bool
) -> Iterator[tuple[str, torch.Tensor]]:
    """Run consecutive forward/backward rounds with a single initially empty table cache.

    Args:
        model: Five MoE blocks with shuffled gates and potentially different top-k.
        inputs: FP32 inputs of shape [round, batch, sequence, hidden].
        checkpointed: Apply the default router checkpoint policy to each block.

    Yields:
        Label and tensor for each layer's IDs [tokens, top_k], output and input
        gradient [batch, sequence, hidden], and gradients in expert parameter layout.
    """
    torch.manual_seed(1234)
    blocks = list(model.model.layers.values())
    routes: list[list[torch.Tensor]] = [[] for _ in blocks]
    for block, calls in zip(blocks, routes, strict=True):
        block.mlp.gate.register_forward_hook(lambda _gate, _args, result, calls=calls: calls.append(result[1].clone()))
    if checkpointed:
        apply_ac(model, hidden_size=8)
    _shuffled_expert_indices.cache_clear()
    for step, batch in enumerate(inputs):
        model.zero_grad(set_to_none=True)
        hidden = batch.detach().requires_grad_()
        layer_inputs = []
        for i, block in enumerate(model.model.layers.values()):
            routes[i].clear()
            layer_inputs.append(hidden)
            hidden.retain_grad()
            hidden = block(hidden)
            yield f"{step}/{i}/output", hidden.detach()
            yield f"{step}/{i}/ids", routes[i][0]

        hidden.sum().backward()
        for i, block in enumerate(blocks):
            assert len(routes[i]) == (2 if checkpointed else 1)
            torch.testing.assert_close(routes[i][-1], routes[i][0], rtol=0, atol=0)
            assert layer_inputs[i].grad is not None
            yield f"{step}/{i}/input_grad", layer_inputs[i].grad
            for name, param in block.mlp.experts.named_parameters():
                assert param.grad is not None and param.grad.count_nonzero() > 0
                yield f"{step}/{i}/{name}", param.grad
    cache = _shuffled_expert_indices.cache_info()
    assert cache.currsize == cache.maxsize == 4
    distinct_keys = len({block.mlp.gate.n_activated_experts for block in blocks})
    if not checkpointed and distinct_keys > cache.maxsize:
        assert cache.hits == 0 and cache.misses == len(inputs) * len(blocks)
    else:
        assert cache.hits > 0


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.cpu_only),
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    ],
)
@pytest.mark.parametrize("last_top_k", [4, 5], ids=["four-keys", "five-keys"])
@pytest.mark.parametrize("checkpointed", [False, True], ids=["eager", "default-ac"])
def test_shuffled_gate_cache_eviction(
    device: str, last_top_k: int, checkpointed: bool, request: pytest.FixtureRequest
) -> None:
    request.addfinalizer(_shuffled_expert_indices.cache_clear)
    torch.manual_seed(1234)
    config = replace(_tiny_moe_config(), n_routed_experts=8, n_activated_experts=1)
    reference = _TinyMoEModel(config)
    for i, top_k in enumerate((1, 2, 3, 4, last_top_k)):
        layer_config = replace(config, n_activated_experts=top_k)
        if i:
            reference.model.layers[str(i)] = _TinyMoEBlock(layer_config)
        reference.model.layers[str(i)].mlp.gate = FakeBalancedGate(layer_config, pattern="shuffled")
    reference.to(device)
    with torch.no_grad():
        for param in reference.parameters():
            param.normal_(std=0.35)
    candidate = copy.deepcopy(reference)
    inputs = torch.randn(2, 2, 4, 8, device=device)

    expected = dict(_shuffled_steps(reference, inputs, checkpointed=False))
    for key, tensor in _shuffled_steps(candidate, inputs, checkpointed=checkpointed):
        torch.testing.assert_close(tensor, expected.pop(key), rtol=0, atol=0, msg=key)
    assert not expected


@pytest.mark.cpu_only
def test_shuffled_table_rebuild_preserves_profiling_mode(request: pytest.FixtureRequest) -> None:
    """A profiler nested in checkpointing still observes a cache-miss rebuild."""
    request.addfinalizer(_shuffled_expert_indices.cache_clear)
    key = (8, 8, 1, 0, 0, torch.device("cpu"))
    expected = _shuffled_expert_indices(*key)
    forward, replay = create_selective_checkpoint_contexts([])
    with forward:
        assert _shuffled_expert_indices(*key) is expected

    _shuffled_expert_indices.cache_clear()
    with (
        replay,
        FlopCounterMode(display=False, custom_mapping={torch.ops.aten.rand: lambda *args, **kwargs: 1}) as counter,
    ):
        rebuilt = _shuffled_expert_indices(*key)
    assert counter.get_total_flops() == 1
    torch.testing.assert_close(rebuilt, expected, rtol=0, atol=0)
