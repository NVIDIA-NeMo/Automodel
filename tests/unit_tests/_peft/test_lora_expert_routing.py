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

"""CPU regressions for ordinary expert LoRA routing and checkpoint compatibility.

Only GEMM kernels and the DeepEP transport are replaced by CPU doubles. Real
expert activation, permutation, bias and router autograd paths remain active.
These tests do not establish native DeepEP or multi-rank collective correctness.
"""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from nemo_automodel.components._peft import lora_experts
from nemo_automodel.components._peft.lora import patch_moe_module
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.experts import GroupedExperts, GroupedExpertsDeepEP

_ADAPTER_NAMES = {"lora_gate_and_up_A", "lora_gate_and_up_B", "lora_down_A", "lora_down_B"}
_BACKENDS = ("loop", "grouped_mm", "deepep_torch")


@pytest.fixture(autouse=True)
def _cpu_kernels(monkeypatch):
    """Exercise real routing math without CUDA kernels or compiler dependencies."""
    monkeypatch.setattr(torch, "_grouped_mm", _grouped_mm, raising=False)
    with torch.compiler.set_stance("force_eager"), torch.random.fork_rng(devices=[]):
        torch.manual_seed(913)
        yield


def _grouped_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    offs: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Provide a differentiable CPU grouped GEMM double.

    Args:
        x: Tensor of shape [routed_tokens, in], grouped by expert.
        weight: Tensor of shape [experts, in, out], matching x's dtype/device.
        offs: Cumulative token counts [experts], required for these ragged inputs.
        bias: Unused by expert GEMMs, which apply bias separately.
        out_dtype: Optional result dtype.

    Returns:
        Tensor of shape [routed_tokens, out], in x's dtype/device.
    """
    assert offs is not None and bias is None
    assert x.dtype == weight.dtype
    assert x.device.type == weight.device.type == "cpu"
    boundaries = [0, *offs.tolist()]
    assert boundaries[-1] == x.shape[0]
    return torch.cat([x[start:end] @ w for start, end, w in zip(boundaries, boundaries[1:], weight)]).to(
        dtype=out_dtype
    )


def _source(*, backend: str, after_down: bool, bias: bool, dtype: torch.dtype, activation: str = "relu2"):
    config = MoEConfig(
        n_routed_experts=3,
        n_shared_experts=0,
        n_activated_experts=2,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="softmax",
        route_scale=1.0,
        dim=4,
        inter_dim=4,
        moe_inter_dim=4,
        norm_topk_prob=False,
        expert_bias=bias,
        expert_activation=activation,
        swiglu_limit=0.7,
        apply_router_weight_after_down=after_down,
        dtype=torch.bfloat16,
    )

    if backend == "deepep_torch":
        source = GroupedExpertsDeepEP(config)
        source.token_dispatcher = SimpleNamespace(token_unpermutation=torch.nn.Identity())
    else:
        source = GroupedExperts(config)
        source.use_torch_mm = backend == "grouped_mm"
    source.to(dtype=dtype)
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.uniform_(-0.7, 0.7)
    return source


def _wrap(
    source,
):
    cls = (
        lora_experts.GroupedExpertsDeepEPLoRA
        if isinstance(source, GroupedExpertsDeepEP)
        else lora_experts.GroupedExpertsLoRA
    )
    return cls(source, lora_dim=2, alpha=3)


def _inputs(dtype: torch.dtype):
    x = torch.tensor([[0.2, -0.7, 1.1, 0.9], [-0.3, 0.8, 0.6, -0.4], [0.9, 0.3, -0.8, 0.2]], dtype=dtype)
    weights = torch.tensor([[0.17321, 0.82679], [0.31987, 0.68013], [0.73129, 0.26871]])
    # Reversed expert/slot order, uneven group sizes, and a masked token.
    indices = torch.tensor([[2, 0], [1, 0], [0, 2]])
    return x.requires_grad_(), torch.tensor([True, True, False]), weights.requires_grad_(), indices


@pytest.mark.parametrize("expert_cls", [GroupedExperts, GroupedExpertsDeepEP])
@pytest.mark.parametrize("entry", [_wrap, patch_moe_module])
def test_mxfp8_expert_lora_rejected_before_source_mutation(expert_cls, entry):
    """Unsupported MXFP8 must fail at construction, not silently run native GEMMs."""
    config = _source(backend="loop", after_down=True, bias=True, dtype=torch.float32).config
    source = expert_cls(config, backend=BackendConfig(experts="torch_mm_mxfp8", dispatcher="torch"))
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.fill_(0.125)
    parameters_before = dict(source.named_parameters())
    state_before = deepcopy(source.state_dict())

    with pytest.raises(ValueError, match="Expert LoRA does not support.*torch_mm_mxfp8"):
        entry(source)

    assert source.use_mxfp8
    assert set(dict(source.named_parameters())) == set(parameters_before)
    for name, parameter in source.named_parameters():
        assert parameter is parameters_before[name]
        assert parameter.requires_grad
        torch.testing.assert_close(parameter, state_before[name], rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["loop", "grouped_mm"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("after_down", [False, True])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("activation", ["relu2", "swiglu"])
def test_zero_b_matches_parent_forward_and_router_gradients(backend, dtype, after_down, bias, activation):
    """Zero adapters preserve the parent output exactly for each supported routing flag."""
    source = _source(backend=backend, after_down=after_down, bias=bias, dtype=dtype, activation=activation)
    wrapped = _wrap(source)
    x, mask, weights, indices = _inputs(dtype)
    parent_x = x.detach().clone().requires_grad_()
    parent_weights = weights.detach().clone().requires_grad_()
    expected = source(parent_x, mask, parent_weights, indices)
    actual = wrapped(x, mask, weights, indices)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(x.grad, parent_x.grad, rtol=0, atol=0)
    torch.testing.assert_close(weights.grad, parent_weights.grad, rtol=0, atol=0)
    assert all(parameter.grad is None for name, parameter in wrapped.named_parameters() if name not in _ADAPTER_NAMES)


@pytest.mark.parametrize("backend", ["loop", "grouped_mm"])
def test_post_down_reduces_in_topk_slot_order(backend):
    """Cancellation distinguishes top-k slot reduction from expert-order accumulation."""
    source = _source(backend=backend, after_down=True, bias=True, dtype=torch.float32)
    source.config.n_activated_experts = 3
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.zero_()
        source.down_proj_bias.copy_(torch.tensor([[1e20] * 4, [-1e20] * 4, [3.0] * 4]))
    wrapped = _wrap(source)
    x = torch.ones(1, 4)
    weights = torch.ones(1, 3)
    indices = torch.tensor([[2, 0, 1]])
    mask = torch.ones(1, dtype=torch.bool)
    actual = wrapped(x, mask, weights, indices)
    expected = source.down_proj_bias[indices].sum(1)
    assert torch.equal(expected, torch.zeros_like(expected))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    source.config.apply_router_weight_after_down = False
    legacy = wrapped(x, mask, weights, indices)
    torch.testing.assert_close(legacy, torch.full_like(legacy, 3.0), rtol=0, atol=0)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("after_down", [False, True])
@pytest.mark.parametrize("empty_case", ["zero_tokens", "masked", "no_local_routes"])
@pytest.mark.parametrize("input_grad", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_idle_expert_checkpoint(monkeypatch, backend, after_down, empty_case, input_grad, dtype):
    """Idle ranks must replay dispatch and materialize zero gradients even with frozen inputs."""
    layer = _wrap(_source(backend=backend, after_down=after_down, bias=True, dtype=dtype))
    # Unused weights must never contaminate the zero output, even when nonfinite.
    with torch.no_grad():
        layer.lora_down_A.fill_(float("nan"))
    tokens = 0 if empty_case == "zero_tokens" else 3
    x = torch.randn(tokens, 4, dtype=dtype, requires_grad=input_grad)
    weights = torch.randn(tokens, 2, requires_grad=input_grad)
    mask = torch.full((tokens,), empty_case != "masked", dtype=torch.bool)
    indices = torch.full((tokens, 2), 3 if empty_case == "no_local_routes" else 0, dtype=torch.long)
    calls = []
    if backend == "deepep_torch":

        def dispatch(
            x: torch.Tensor, mask: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Simulate a rank receiving no rows.

            Args:
                x: Local activations [tokens, hidden].
                mask: Valid-token flags [tokens].
                weights: Probabilities [tokens, top_k].
                indices: Expert IDs [tokens, top_k].

            Returns:
                Empty activations [0, hidden], counts [experts], probabilities [0, 1].
            """
            calls.append(True)
            return x[:0], torch.zeros(3, dtype=torch.long), weights[:0, :1]

        monkeypatch.setattr(layer, "_dispatch_tokens", dispatch)
    else:
        layer.register_forward_pre_hook(lambda module, args: calls.append(True))

    output = checkpoint(layer, x, mask, weights, indices, use_reentrant=False)
    assert output.shape == (x[:0].shape if backend == "deepep_torch" else x.shape)
    assert output.dtype == dtype and torch.count_nonzero(output) == 0
    output.sum().backward()
    assert len(calls) == 2
    for value in (x, weights, *layer.parameters()):
        if value.requires_grad:
            assert value.grad is not None and torch.count_nonzero(value.grad) == 0
        else:
            assert value.grad is None


@pytest.mark.parametrize(("backend", "per_expert"), [("loop", False), ("grouped_mm", False), ("grouped_mm", True)])
@pytest.mark.parametrize("after_down", [False, True])
def test_idle_transform(backend, after_down, per_expert):
    layer = _wrap(_source(backend=backend, after_down=after_down, bias=False, dtype=torch.float32))
    transform = torch.nn.Linear(4, 4)
    x, mask, weights, indices = _inputs(torch.float32)
    callback = (
        {"per_expert_output": lambda values, counts: transform(values)}
        if per_expert
        else {"post_expert_output": transform}
    )
    output = checkpoint(layer, x, torch.zeros_like(mask), weights, indices, **callback, use_reentrant=False)
    assert torch.count_nonzero(output) == 0
    output.sum().backward()
    for parameter in transform.parameters():
        assert parameter.grad is not None and torch.count_nonzero(parameter.grad) == 0
