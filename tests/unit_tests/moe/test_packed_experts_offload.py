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

"""Packed experts kept in host memory on one rank (``offload_packed_experts``)."""

import copy

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule
from torch.distributed.tensor import DTensor

from nemo_automodel.components._peft.lora_experts_nvfp4 import GroupedExpertsLoRANVFP4
from nemo_automodel.components.checkpoint.checkpointing import (
    _load_full_state_dict_into_model,
    _one_rank_units_beside_unsharded,
    to_empty_parameters_only,
)
from nemo_automodel.components.checkpoint.stateful_wrappers import ModelState
from nemo_automodel.components.moe import quantized_experts
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import GroupedExperts
from nemo_automodel.components.moe.quantized_experts import (
    GroupedExpertsNVFP4,
    host_resident_packed_parameters,
    offload_packed_experts,
)
from nemo_automodel.components.moe.state_dict_utils import split_experts_weights_dtensor_aware
from nemo_automodel.shared.parameter_names import canonical_parameter_fqn

NUM_TOKENS = 32


@pytest.fixture
def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return torch.device("cpu")


@pytest.fixture
def one_rank(tmp_path):
    """A process group of one rank made with Gloo, as the library makes it on one rank."""
    owned = not dist.is_initialized()
    if owned:
        dist.init_process_group("gloo", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1)
    yield
    if owned:
        dist.destroy_process_group()


@pytest.fixture
def moe_config() -> MoEConfig:
    # Both contraction dims divisible by the NVFP4 block (16) and grouped-GEMM aligned.
    return MoEConfig(
        n_routed_experts=4,
        n_shared_experts=0,
        n_activated_experts=2,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="softmax",
        route_scale=1.0,
        dim=64,
        inter_dim=128,
        moe_inter_dim=64,
        norm_topk_prob=False,
        expert_activation="swiglu",
        dtype=torch.bfloat16,
    )


class _Model(nn.Module):
    """A dense projection and three modules of packed experts: with adapters, frozen, with adapters."""

    def __init__(self, moe_config: MoEConfig) -> None:
        super().__init__()
        self.dense = nn.Linear(moe_config.dim, moe_config.dim, dtype=torch.bfloat16)
        self.experts = nn.ModuleList()
        for with_adapters in (True, False, True):
            base = GroupedExperts(moe_config)
            base.use_torch_mm = True
            if not base.gate_and_up_projs.is_meta:
                with torch.no_grad():
                    base.init_weights(buffer_device=base.gate_and_up_projs.device)
            packed = GroupedExpertsLoRANVFP4(base, lora_dim=8, alpha=16) if with_adapters else GroupedExpertsNVFP4(base)
            self.experts.append(packed)

    def forward(
        self, x: torch.Tensor, token_mask: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        x = self.dense(x)
        for experts in self.experts:
            x = x + experts(x, token_mask, weights, indices)
        return x


def _materialized_model(moe_config: MoEConfig, device: torch.device) -> _Model:
    torch.manual_seed(11)
    model = _Model(moe_config).to(device)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.normal_(std=0.05)
    return model


def _policy() -> CPUOffloadPolicy:
    return CPUOffloadPolicy(pin_memory=torch.cuda.is_available())


def _local(parameter: torch.Tensor) -> torch.Tensor:
    return parameter.to_local() if isinstance(parameter, DTensor) else parameter


def _routing_inputs(moe_config: MoEConfig, device: torch.device):
    torch.manual_seed(7)
    x = torch.randn(NUM_TOKENS, moe_config.dim, dtype=torch.bfloat16, device=device, requires_grad=True)
    indices = torch.stack(
        [
            torch.randperm(moe_config.n_routed_experts, device=device)[: moe_config.n_activated_experts]
            for _ in range(NUM_TOKENS)
        ]
    )
    weights = torch.rand(NUM_TOKENS, moe_config.n_activated_experts, dtype=torch.bfloat16, device=device)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    token_mask = torch.ones(NUM_TOKENS, dtype=torch.bool, device=device)
    return x, token_mask, weights, indices


def _pass(model: _Model, moe_config: MoEConfig, device: torch.device):
    """Run a forward and a backward pass; return the output, the input gradient and the adapters' gradients."""
    x, token_mask, weights, indices = _routing_inputs(moe_config, device)
    y = model(x, token_mask, weights, indices)
    y.float().pow(2).sum().backward()
    gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.requires_grad}
    return y.detach(), x.grad, gradients


def _assert_same_pass(model: _Model, reference: _Model, moe_config: MoEConfig, device: torch.device) -> None:
    y, x_grad, gradients = _pass(model, moe_config, device)
    y_ref, x_grad_ref, gradients_ref = _pass(reference, moe_config, device)
    assert y.device == device
    torch.testing.assert_close(y, y_ref, atol=0, rtol=0)
    torch.testing.assert_close(x_grad, x_grad_ref, atol=0, rtol=0)
    assert gradients.keys() == gradients_ref.keys() and gradients
    for name, gradient in gradients.items():
        torch.testing.assert_close(gradient, gradients_ref[name], atol=0, rtol=0)


def test_every_packed_module_but_those_kept_becomes_a_unit_of_its_packed_parameters(one_rank, moe_config):
    with torch.device("meta"):
        model = _Model(moe_config)

    assert offload_packed_experts(model, _policy(), keep_on_device=1) == (2, 1)

    kept, *offloaded = model.experts
    assert not isinstance(kept, FSDPModule) and not kept.host_resident
    assert all(isinstance(module, FSDPModule) and module.host_resident for module in offloaded)
    in_host = host_resident_packed_parameters(model)
    assert in_host == {module.get_parameter(name) for module in offloaded for name in module.packed_parameter_names()}
    assert len(in_host) == 12
    # The adapters of an offloaded module and the rest of the model are not managed by any unit.
    outside = [parameter for parameter in model.parameters() if parameter not in in_host]
    assert len(outside) == 2 + 6 + 2 * 4
    assert not any(isinstance(parameter, DTensor) for parameter in outside)


def test_model_without_offloaded_modules_names_no_host_parameters(moe_config):
    with torch.device("meta"):
        model = _Model(moe_config)

    assert host_resident_packed_parameters(model) == set()


def test_offloaded_experts_compute_what_they_compute_on_the_device(one_rank, moe_config, device):
    reference = _materialized_model(moe_config, device)
    model = copy.deepcopy(reference)

    offload_packed_experts(model, _policy(), keep_on_device=1)

    in_host = host_resident_packed_parameters(model)
    _assert_same_pass(model, reference, moe_config, device)
    # After the pass the packed parameters are in host memory again and everything else is where it was.
    for name, parameter in model.named_parameters():
        expected = torch.device("cpu") if parameter in in_host else device
        assert _local(parameter).device == expected, name


def _checkpoint_of(model: nn.Module) -> dict[str, torch.Tensor]:
    """The state dict of ``model`` as a base checkpoint gives it: regular tensors in host memory."""
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def test_model_wrapped_on_the_meta_device_is_materialized_and_filled_by_the_base_load(one_rank, moe_config, device):
    reference = _materialized_model(moe_config, device)
    with torch.device("meta"):
        model = _Model(moe_config)
    offload_packed_experts(model, _policy(), keep_on_device=1)
    in_host = host_resident_packed_parameters(model)

    to_empty_parameters_only(model, device=device, host_parameters=in_host)

    assert host_resident_packed_parameters(model) == in_host
    for name, parameter in model.named_parameters():
        expected = torch.device("cpu") if parameter in in_host else device
        assert _local(parameter).device == expected, name
    # A buffer left in host memory by the model's construction goes to the device of the unsharded parameters.
    model.dense.register_buffer("left_behind", torch.zeros(3), persistent=False)

    _load_full_state_dict_into_model([model], _checkpoint_of(reference))

    assert model.dense.left_behind.device == device
    for name, parameter in model.named_parameters():
        expected = torch.device("cpu") if parameter in in_host else device
        assert _local(parameter).device == expected, name
    _assert_same_pass(model, reference, moe_config, device)


def test_base_load_names_a_tensor_of_another_shape_than_its_offloaded_parameter(one_rank, moe_config, device):
    reference = _materialized_model(moe_config, device)
    with torch.device("meta"):
        model = _Model(moe_config)
    offload_packed_experts(model, _policy())
    to_empty_parameters_only(model, device=device, host_parameters=host_resident_packed_parameters(model))
    checkpoint = _checkpoint_of(reference)
    name = next(name for name, parameter in model.named_parameters() if isinstance(parameter, DTensor))
    checkpoint[name] = checkpoint[name][:1]

    with pytest.raises(RuntimeError, match=f"Cannot load {name}"):
        _load_full_state_dict_into_model([model], checkpoint)


def test_base_load_fills_offloaded_experts_under_activation_checkpoint_wrappers(one_rank, moe_config, device):
    reference = _materialized_model(moe_config, device)
    with torch.device("meta"):
        model = _Model(moe_config)
    # Activation checkpointing wraps the layers before the experts are offloaded. The wrapper is part of the
    # names that named_parameters() gives and is absent from the names of a state dict.
    for index, experts in enumerate(model.experts):
        model.experts[index] = checkpoint_wrapper(experts)
    offload_packed_experts(model, _policy(), keep_on_device=1)
    in_host = host_resident_packed_parameters(model)
    assert len(in_host) == 12
    to_empty_parameters_only(model, device=device, host_parameters=in_host)

    _load_full_state_dict_into_model([model], _checkpoint_of(reference))

    loaded = {canonical_parameter_fqn(name): parameter for name, parameter in model.named_parameters()}
    expected = dict(reference.named_parameters())
    assert loaded.keys() == expected.keys()
    for name, parameter in loaded.items():
        assert _local(parameter).device == (torch.device("cpu") if parameter in in_host else device), name
        torch.testing.assert_close(_local(parameter).to(device), expected[name], atol=0, rtol=0)
    # The pass with its recomputation gives what the model on the device gives.
    y, x_grad, gradients = _pass(model, moe_config, device)
    y_ref, x_grad_ref, gradients_ref = _pass(reference, moe_config, device)
    torch.testing.assert_close(y, y_ref, atol=0, rtol=0)
    torch.testing.assert_close(x_grad, x_grad_ref, atol=0, rtol=0)
    gradients = {canonical_parameter_fqn(name): gradient for name, gradient in gradients.items()}
    assert gradients.keys() == gradients_ref.keys() and gradients
    for name, gradient in gradients.items():
        torch.testing.assert_close(gradient, gradients_ref[name], atol=0, rtol=0)


def test_training_checkpoint_restores_adapters_beside_offloaded_experts(one_rank, moe_config, device):
    reference = _materialized_model(moe_config, device)
    with torch.device("meta"):
        model = _Model(moe_config)
    offload_packed_experts(model, _policy(), keep_on_device=1)
    in_host = host_resident_packed_parameters(model)
    to_empty_parameters_only(model, device=device, host_parameters=in_host)
    _load_full_state_dict_into_model([model], _checkpoint_of(reference))
    saved = {
        name: torch.full_like(parameter, 0.25, device="cpu")
        for name, parameter in reference.named_parameters()
        if parameter.requires_grad
    }
    assert saved

    ModelState(model, is_peft=True).load_state_dict(dict(saved), strict=False)

    expected = {**dict(reference.named_parameters()), **saved}
    for name, parameter in model.named_parameters():
        assert _local(parameter).device == (torch.device("cpu") if parameter in in_host else device), name
        torch.testing.assert_close(_local(parameter).cpu(), expected[name].cpu(), atol=0, rtol=0)


def test_parts_without_one_rank_units_beside_unsharded_parameters_keep_the_usual_load(one_rank, moe_config):
    from torch.distributed.fsdp import fully_shard

    with torch.device("meta"):
        unsharded = _Model(moe_config)
    whole = fully_shard(nn.Linear(4, 4))

    assert _one_rank_units_beside_unsharded(unsharded) == {}
    assert _one_rank_units_beside_unsharded(whole) == {}

    offload_packed_experts(unsharded, _policy())
    units = _one_rank_units_beside_unsharded(unsharded)
    assert set(units.values()) == host_resident_packed_parameters(unsharded)


def test_materialization_without_host_parameters_puts_every_parameter_on_the_device(moe_config, device):
    with torch.device("meta"):
        model = _Model(moe_config)

    to_empty_parameters_only(model, device=device)

    assert all(parameter.device == device for parameter in model.parameters())


def test_offload_is_refused_on_several_ranks(monkeypatch, moe_config):
    with torch.device("meta"):
        model = _Model(moe_config)
    monkeypatch.setattr(quantized_experts, "get_world_size_safe", lambda: 2)

    with pytest.raises(ValueError, match="one rank, and this job has 2"):
        offload_packed_experts(model, _policy())
    assert host_resident_packed_parameters(model) == set()


def test_offload_is_refused_for_a_model_without_packed_experts():
    with pytest.raises(ValueError, match="no packed experts"):
        offload_packed_experts(nn.Linear(4, 4), _policy())


def test_offload_is_refused_for_experts_that_compute_with_transformer_engine_weights(monkeypatch, moe_config):
    with torch.device("meta"):
        model = _Model(moe_config)
    # The Transformer Engine class cannot be built without the engine; any packed-expert class stands for it.
    monkeypatch.setattr(quantized_experts, "GroupedExpertsTENVFP4", GroupedExpertsNVFP4)

    with pytest.raises(NotImplementedError, match="backend.experts='torch_mm'"):
        offload_packed_experts(model, _policy())
    assert host_resident_packed_parameters(model) == set()


def test_offload_is_refused_when_more_modules_are_kept_than_the_model_has(moe_config):
    with torch.device("meta"):
        model = _Model(moe_config)

    with pytest.raises(ValueError, match="keep_on_device=4 exceeds the model's 3 modules"):
        offload_packed_experts(model, _policy(), keep_on_device=4)
    assert host_resident_packed_parameters(model) == set()


def test_offloaded_packed_parameters_split_into_the_experts_a_checkpoint_names(one_rank, moe_config):
    """The state dict adapters find the experts of a grouped tensor by the dimension names of its mesh."""
    with torch.device("meta"):
        model = _Model(moe_config)
    offload_packed_experts(model, _policy(), keep_on_device=0)

    in_host = host_resident_packed_parameters(model)
    assert len(in_host) == 18
    for parameter in in_host:
        pieces, expert_ids = split_experts_weights_dtensor_aware(parameter, moe_config.n_routed_experts)
        assert expert_ids == list(range(moe_config.n_routed_experts))
        assert not any(isinstance(piece, DTensor) for piece in pieces)
