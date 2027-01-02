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

"""CPU regression coverage for MoE gate accounting under activation checkpointing."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import set_checkpoint_early_stop

from nemo_automodel.components.distributed.activation_checkpointing import unwrap_checkpoint_wrapper
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import Gate, MoE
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


def test_scoped_router_sac_output_gradients_and_load():
    _assert_gate_load_and_gradient_parity(torch.device("cpu"), {"gate_scoped_router_sac": True})


@pytest.mark.parametrize("kwargs", [{"selective": True}, {"ignore_router": False}, {"moe_only": True}])
def test_scoped_router_sac_rejects_other_ac_modes(kwargs):
    with pytest.raises(ValueError, match="full decoder AC"):
        apply_ac(_TinyMoEModel(_tiny_moe_config()), gate_scoped_router_sac=True, **kwargs)


@pytest.mark.parametrize("bad", ["custom_gate", "second_gate", "routing_core"])
def test_scoped_router_sac_rejects_unsupported_gate(bad):
    class OtherGate(Gate):
        pass

    cfg = _tiny_moe_config()
    model = _TinyMoEModel(cfg)
    block = model.model.layers["0"]
    if bad == "custom_gate":
        block.mlp.gate = OtherGate(cfg)
    elif bad == "second_gate":
        block.extra = Gate(cfg)
    else:
        block.mlp.gate.use_routing_core = True
    with pytest.raises(ValueError, match="gate_scoped_router_sac"):
        apply_ac(model, hidden_size=8, num_experts=4, gate_scoped_router_sac=True)


def _wrap_gate_test_block(block, *, gate_scoped_router_sac, router_policy=None):
    """Exercise production apply_ac, with policy instrumentation confined to this test."""
    from nemo_automodel.components.moe import parallelizer

    model = _TinyMoEModel(_tiny_moe_config())
    model.model.layers["0"] = block
    with pytest.MonkeyPatch.context() as instrument:
        if router_policy is not None:
            instrument.setattr(
                parallelizer, "router_save_checkpoint_policy", lambda hidden_size, num_experts: router_policy
            )
        apply_ac(model, hidden_size=8, num_experts=4, gate_scoped_router_sac=gate_scoped_router_sac)
    return model.model.layers["0"]


@pytest.mark.parametrize("scoped", [False, True])
def test_router_sac_policy_boundary_and_r3(scoped, monkeypatch):
    from nemo_automodel.components.moe.parallelizer import router_save_checkpoint_policy
    from nemo_automodel.components.moe.router_replay import RouterReplay, RouterReplayMode

    monkeypatch.setattr(RouterReplay, "_registry", [])

    class MarkerBlock(_TinyMoEBlock):
        def forward(self, x):
            return super().forward(x.cos())

    torch.manual_seed(931)
    cfg = _tiny_moe_config()
    cfg.enable_routing_replay = True
    cfg.softmax_before_topk = True
    block = MarkerBlock(cfg)
    for p in block.parameters():
        torch.nn.init.normal_(p, std=0.1)
    gate = block.mlp.gate
    seen = []
    gate.register_forward_hook(lambda module, args, out: seen.append((out[0], out[1])))
    x = torch.randn(1, 5, 8, requires_grad=True)
    chosen = torch.tensor([[3, 2]]).expand(5, -1)
    gate.router_replay.mode = RouterReplayMode.REPLAY
    gate.router_replay.set_target(chosen)
    ops = []
    policy = router_save_checkpoint_policy(8, 4)

    def record(ctx, func, *args, **kwargs):
        ops.append((ctx.is_recompute, func))
        return policy(ctx, func, *args, **kwargs)

    wrapped = _wrap_gate_test_block(block, router_policy=record, gate_scoped_router_sac=scoped)
    with set_checkpoint_early_stop(False):
        output = wrapped(x)
    output.square().sum().backward()
    assert len(seen) == 2
    current = torch.nn.functional.linear(x.detach().cos().reshape(5, 8), gate.weight.detach()).softmax(-1)
    for weights, ids in seen:
        torch.testing.assert_close(ids, chosen)
        torch.testing.assert_close(weights.detach(), current.gather(-1, chosen))
    # In this native SAC implementation the policy decides only during forward.
    # Replay consumes the stored decision by (operator, ordinal).
    assert (False, torch.ops.aten.topk.default) in ops
    assert ((False, torch.ops.aten.cos.default) in ops) == (not scoped)
    assert all(not recompute for recompute, _ in ops)
    assert gate.weight.grad is not None and gate.weight.grad.abs().sum() > 0
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("scoped", [False, True])
@pytest.mark.parametrize("save_topk", [False, True])
def test_router_sac_physical_topk_without_r3(scoped, save_topk):
    from collections import Counter

    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.checkpoint import CheckpointPolicy

    from nemo_automodel.components.moe.parallelizer import router_save_checkpoint_policy

    class MarkerBlock(_TinyMoEBlock):
        def forward(self, x):
            # 3-D, outside the gate. The real router topk receives 2-D scores.
            # Keep the marker independent of the model's input and its gradients.
            torch.topk(x.detach(), 1, dim=-1)
            return super().forward(x)

    class CountLaunchedTopk(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.calls = Counter()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.topk.default:
                self.calls[tuple(args[0].shape)] += 1
            return func(*args, **(kwargs or {}))

    torch.manual_seed(133)
    cfg = _tiny_moe_config()
    cfg.softmax_before_topk = True
    block = MarkerBlock(cfg)
    assert block.mlp.gate.router_replay is None
    for parameter in block.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    expected = copy.deepcopy(block)
    native = router_save_checkpoint_policy(8, 4)

    def policy(ctx, func, *args, **kwargs):
        if not save_topk and func is torch.ops.aten.topk.default:
            return CheckpointPolicy.PREFER_RECOMPUTE
        return native(ctx, func, *args, **kwargs)

    wrapped = _wrap_gate_test_block(block, router_policy=policy, gate_scoped_router_sac=scoped)
    x = torch.randn(1, 5, 8, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    ref_y = expected(ref_x)
    ref_y.square().sum().backward()
    forward, replay = CountLaunchedTopk(), CountLaunchedTopk()
    with forward, set_checkpoint_early_stop(False):
        y = wrapped(x)
    with replay:
        y.square().sum().backward()
    # A lower dispatch mode sees actual kernel calls only. An SAC cache hit
    # returns the saved result without redispatching to this observer.
    assert forward.calls == {(5, 4): 1, (1, 5, 8): 1}
    assert replay.calls[(5, 4)] == int(not save_topk)
    assert replay.calls[(1, 5, 8)] == int(scoped or not save_topk)
    torch.testing.assert_close(y, ref_y)
    torch.testing.assert_close(x.grad, ref_x.grad)
    for actual, reference in zip(block.parameters(), expected.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, reference.grad)


@pytest.mark.parametrize("calls", [0, 2])
def test_gate_visit_rejects_missing_or_shared_gate_in_forward(calls):
    class VisitBlock(_TinyMoEBlock):
        def forward(self, x):
            for _ in range(calls):
                x = self.mlp(x)
            return x.cos()

    block = VisitBlock(_tiny_moe_config())
    for parameter in block.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    wrapped = _wrap_gate_test_block(block, gate_scoped_router_sac=True)
    x = torch.randn(1, 5, 8, requires_grad=True)
    error = "observed 0" if calls == 0 else "multiple gate calls"
    with pytest.raises(RuntimeError, match=error):
        wrapped(x)


def test_gate_visit_keeps_original_forward_exception():
    class BrokenBlock(_TinyMoEBlock):
        def forward(self, x):
            raise ArithmeticError("failure before routing")

    wrapped = _wrap_gate_test_block(BrokenBlock(_tiny_moe_config()), gate_scoped_router_sac=True)
    with pytest.raises(ArithmeticError, match="failure before routing"):
        wrapped(torch.randn(1, 5, 8, requires_grad=True))


def test_gate_visit_rejects_discarded_binding():
    from contextlib import nullcontext

    class DropsContext(_TinyMoEBlock):
        def nemo_checkpoint_context_fn(self, original):
            return lambda: (nullcontext(), nullcontext())

    wrapped = _wrap_gate_test_block(DropsContext(_tiny_moe_config()), gate_scoped_router_sac=True)
    with pytest.raises(RuntimeError, match="did not enter its gate SAC binding"):
        wrapped(torch.randn(1, 5, 8, requires_grad=True))


def test_gate_visit_interleaved_frames_and_early_stop_before_gate():
    counts = [0]

    class VisitAfterSavedTensor(_TinyMoEBlock):
        def forward(self, x):
            y = x.sin()
            # Run a normal gate once during forward. Its result is not on the
            # loss path. No gate backward may force the replay past sin.
            with torch.no_grad():
                self.mlp.gate(x.reshape(-1, 8), torch.ones(x.numel() // 8, dtype=torch.bool), None)
                counts[0] += 1
            return y

    block = VisitAfterSavedTensor(_tiny_moe_config())
    for parameter in block.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    wrapped = _wrap_gate_test_block(block, gate_scoped_router_sac=True)
    x = [torch.randn(1, 5, 8, requires_grad=True) for _ in range(2)]
    with set_checkpoint_early_stop(True):
        outputs = [wrapped(item) for item in x]
    assert counts == [2]
    for out in reversed(outputs):
        out.sum().backward()
    assert counts == [2]
    for item in x:
        torch.testing.assert_close(item.grad, item.detach().cos())


def test_public_custom_policy_cannot_be_narrowed():
    from torch.utils.checkpoint import CheckpointPolicy

    from nemo_automodel.components.moe.parallelizer import checkpoint_moe_block

    block = _TinyMoEBlock(_tiny_moe_config())
    with pytest.raises(TypeError, match="gate_scoped_router_sac"):
        checkpoint_moe_block(block, router_policy=lambda *_: CheckpointPolicy.MUST_SAVE, gate_scoped_router_sac=True)
    assert not block.mlp.gate._gate_sac_enabled


def test_public_custom_policy_still_saves_outside_gate():
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.checkpoint import CheckpointPolicy

    from nemo_automodel.components.moe.parallelizer import checkpoint_moe_block, router_save_checkpoint_policy

    class MarkerBlock(_TinyMoEBlock):
        def forward(self, x):
            return super().forward(x.cos())

    class CountCos(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.cos.default:
                self.calls += 1
            return func(*args, **(kwargs or {}))

    block = MarkerBlock(_tiny_moe_config())
    for parameter in block.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    native = router_save_checkpoint_policy(8, 4)

    def policy(ctx, func, *args, **kwargs):
        if func is torch.ops.aten.cos.default:
            return CheckpointPolicy.MUST_SAVE
        return native(ctx, func, *args, **kwargs)

    wrapped = checkpoint_moe_block(block, router_policy=policy)
    x = torch.randn(1, 5, 8, requires_grad=True)
    forward, replay = CountCos(), CountCos()
    with forward, set_checkpoint_early_stop(False):
        y = wrapped(x)
    with replay:
        y.sum().backward()
    assert forward.calls == 1 and replay.calls == 0
    assert not block.mlp.gate._gate_sac_enabled
    assert x.grad is not None and torch.isfinite(x.grad).all()
