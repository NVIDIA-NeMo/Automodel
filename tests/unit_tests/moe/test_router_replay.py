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

"""Unit tests for Rollout Routing Replay (R3)."""

from contextlib import nullcontext

import pytest
import torch

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.kimi_k25_vl.model import KimiK25VLConfig, KimiK25VLForConditionalGeneration
from nemo_automodel.components.models.kimivl.model import KimiVLConfig, KimiVLForConditionalGeneration
from nemo_automodel.components.moe.config import MoEConfig, routing_replay_enabled
from nemo_automodel.components.moe.layers import Gate
from nemo_automodel.components.moe.router_replay import (
    RouterReplay,
    RouterReplayMode,
    replay_and_gather,
    replay_selection,
)

pytestmark = pytest.mark.usefixtures("clean_router_replay_registry")

# All scoring rules must replay the same way, including softmax after selection.
SCORE_FUNCS = [
    "softmax",
    "softmax_with_bias",
    "sqrtsoftplus",
    "sigmoid_with_bias",
    "sigmoid",
]


def make_config(score_func="softmax", enable_routing_replay=True, **overrides):
    cfg = dict(
        n_routed_experts=8,
        n_shared_experts=0,
        n_activated_experts=2,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func=score_func,
        route_scale=1.0,
        dim=16,
        inter_dim=32,
        moe_inter_dim=32,
        norm_topk_prob=False,
        dtype=torch.float32,
        enable_routing_replay=enable_routing_replay,
    )
    cfg.update(overrides)
    return MoEConfig(**cfg)


def make_gate(score_func="softmax", enable_routing_replay=True, **overrides):
    gate = Gate(make_config(score_func, enable_routing_replay, **overrides))
    # Spread the router weights so two different inputs route differently.
    with torch.no_grad():
        gate.weight.normal_(0.0, 1.0)
    return gate


def run(gate, x):
    token_mask = torch.ones(x.shape[0], dtype=torch.bool)
    return gate(x, token_mask, None)


# --------------------------------------------------------------------------- #
# Config + helper
# --------------------------------------------------------------------------- #


def test_config_default_off():
    assert MoEConfig.__dataclass_fields__["enable_routing_replay"].default is False
    gate = Gate(make_config(enable_routing_replay=False))
    assert gate.router_replay is None
    # A disabled gate registers nothing.
    assert RouterReplay.instances() == []


def test_fixed_router_overrides_only_accept_the_replay_switch() -> None:
    assert not routing_replay_enabled(None)
    assert not routing_replay_enabled({"enable_routing_replay": False})
    assert routing_replay_enabled({"enable_routing_replay": True})
    with pytest.raises(ValueError, match="boolean"):
        routing_replay_enabled({"enable_routing_replay": "false"})
    with pytest.raises(ValueError, match="score_func"):
        routing_replay_enabled({"score_func": "sigmoid"})


def test_enabled_gate_registers_once():
    gate = make_gate()
    assert isinstance(gate.router_replay, RouterReplay)
    assert RouterReplay.instances() == [gate.router_replay]


def test_replay_selection_passthrough_when_disabled():
    idx = torch.tensor([[0, 1], [2, 3]])
    assert replay_selection(None, idx) is idx


def test_replay_reuses_topk_values_only_for_the_native_selection() -> None:
    handle = RouterReplay()
    scores = torch.tensor([[0.1, 0.4, 0.2, 0.3]], requires_grad=True)
    values, indices = scores.topk(2)
    with RouterReplay.record():
        weights, selected = replay_and_gather(handle, scores, indices, topk_values=values)
    assert weights is values and selected is indices
    target = torch.tensor([[0, 2]], dtype=torch.int32)
    with RouterReplay.replay([target]):
        weights, selected = replay_and_gather(handle, scores, indices, topk_values=values)
        weights.sum().backward()
    torch.testing.assert_close(selected, target.to(indices))
    torch.testing.assert_close(weights, torch.tensor([[0.1, 0.2]]))
    torch.testing.assert_close(scores.grad, torch.tensor([[1.0, 0.0, 1.0, 0.0]]))


def test_compact_replay_ids_drive_load_tracking() -> None:
    gate = make_gate()
    gate._track_load_balance = True
    targets = torch.tensor([[1, 3], [1, 2]], dtype=torch.int16)
    with RouterReplay.replay([targets]):
        _, indices, _ = run(gate, torch.randn(2, 16))
    torch.testing.assert_close(indices, targets.long())
    torch.testing.assert_close(gate._last_expert_load, torch.tensor([0, 2, 1, 1, 0, 0, 0, 0]))


def test_replay_rejects_fractional_ids() -> None:
    gate = make_gate()
    with RouterReplay.replay([torch.tensor([[1.5, 2.0]])]), pytest.raises(TypeError, match="integers"):
        run(gate, torch.randn(1, 16))


# --------------------------------------------------------------------------- #
# No-op guarantees: an enabled-but-inactive gate matches a disabled gate
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("score_func", SCORE_FUNCS)
def test_disabled_path_is_noop(score_func):
    torch.manual_seed(0)
    x = torch.randn(6, 16)

    g_off = make_gate(score_func, enable_routing_replay=False)
    g_on = make_gate(score_func, enable_routing_replay=True)
    # Same router weights so the only difference would be the replay plumbing.
    g_on.load_state_dict(g_off.state_dict())

    w_off, i_off, _ = run(g_off, x)
    w_on, i_on, _ = run(g_on, x)  # enabled but no mode set -> inactive

    torch.testing.assert_close(w_off, w_on)
    assert torch.equal(i_off, i_on)


@pytest.mark.parametrize("grad_enabled", [True, False])
def test_record_mode_does_not_change_output(grad_enabled: bool) -> None:
    torch.manual_seed(0)
    x = torch.randn(6, 16)
    gate = make_gate()

    w_plain, i_plain, _ = run(gate, x)
    with torch.set_grad_enabled(grad_enabled), RouterReplay.record():
        w_rec, i_rec, _ = run(gate, x)
    assert torch.equal(RouterReplay.collect()[0], i_rec)

    torch.testing.assert_close(w_plain, w_rec)
    assert torch.equal(i_plain, i_rec)


# --------------------------------------------------------------------------- #
# Record -> replay roundtrip
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("score_func", SCORE_FUNCS)
def test_record_replay_roundtrip(score_func):
    torch.manual_seed(0)
    gate = make_gate(score_func)

    x_rollout = torch.randn(6, 16)
    x_train = torch.randn(6, 16)  # different tokens -> different natural routing

    # Sanity: the two inputs route differently without replay.
    _, i_rollout, _ = run(gate, x_rollout)
    _, i_train_free, _ = run(gate, x_train)
    assert not torch.equal(i_rollout, i_train_free)

    # Record on the rollout forward, replay on the training forward.
    with RouterReplay.record():
        _, i_recorded, _ = run(gate, x_rollout)
    captured = RouterReplay.collect()
    assert len(captured) == 1
    assert torch.equal(captured[0], i_recorded)

    with RouterReplay.replay(captured):
        w_replay, i_replay, _ = run(gate, x_train)

    # Replayed selection matches the rollout, not the training input's natural pick.
    assert torch.equal(i_replay, i_rollout)
    assert not torch.equal(i_replay, i_train_free)


@pytest.mark.cpu_only
def test_replay_uses_custom_selector_scores_and_recorded_ids() -> None:
    """A selector can consume metadata even when replay replaces its choices."""

    class MetadataGate(Gate):
        def _select_experts(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            scores = self.pending_scores.pop()
            return scores, torch.tensor([[0, 1]])

    gate = MetadataGate(make_config("sigmoid"))
    scores = torch.arange(8, dtype=torch.float32).unsqueeze(0)
    gate.pending_scores = [scores]
    target = torch.tensor([[5, 2]])
    with RouterReplay.replay([target]):
        weights, ids, _ = run(gate, torch.randn(1, 16))
    assert not gate.pending_scores
    assert torch.equal(ids, target)
    assert torch.equal(weights, torch.tensor([[5.0, 2.0]]))


@pytest.mark.cpu_only
@pytest.mark.parametrize("score_func", SCORE_FUNCS)
def test_replay_skips_expert_selection(score_func: str) -> None:
    """Replaying existing choices still computes live scores, without ranking them."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class NoTopK(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func != torch.ops.aten.topk.default, "replay recomputed top-k"
            return func(*args, **(kwargs or {}))

    gate = make_gate(score_func, n_expert_groups=2, n_limited_groups=1)
    target = torch.tensor([[1, 4], [3, 6]], dtype=torch.int16)
    with RouterReplay.replay([target]), NoTopK():
        weights, ids, _ = run(gate, torch.randn(2, 16))
    assert ids.dtype == torch.long
    assert torch.equal(ids, target)
    assert torch.isfinite(weights).all()


@pytest.mark.cpu_only
@pytest.mark.parametrize("softmax_before_topk", [True, False])
@pytest.mark.parametrize("replay_on_backward", [True, False])
def test_replay_during_checkpoint_recompute(softmax_before_topk: bool, replay_on_backward: bool) -> None:
    """A recorded forward can recompute with replay or with ordinary selection."""
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(2)
    gate = make_gate("softmax", softmax_before_topk=softmax_before_topk)
    x = torch.randn(4, 16, requires_grad=True)
    grad = torch.randn(4, 2)
    weights, _, _ = run(gate, x)
    expected = torch.autograd.grad(weights, (x, gate.weight), grad)
    with RouterReplay.record():
        recorded, _, _ = checkpoint(run, gate, x, use_reentrant=False)
    with RouterReplay.replay(RouterReplay.collect()) if replay_on_backward else nullcontext():
        actual = torch.autograd.grad(recorded, (x, gate.weight), grad)
    torch.testing.assert_close(recorded, weights, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_layer_run_several_times_keeps_one_selection_per_visit():
    torch.manual_seed(0)
    gate = make_gate()
    inputs = [torch.randn(6, 16) for _ in range(3)]  # the input of the layer in each of its three runs

    recorded = []
    with RouterReplay.record():
        for visit, x in enumerate(inputs):
            gate.router_replay.visit = visit
            recorded.append(run(gate, x)[1])
    (captured,) = RouterReplay.collect()
    assert torch.equal(captured, torch.stack(recorded))

    x_train = torch.randn(6, 16)
    with RouterReplay.replay([captured]):
        for visit in (2, 0, 1):  # any order, as in an activation-checkpoint recompute
            gate.router_replay.visit = visit
            assert torch.equal(run(gate, x_train)[1], recorded[visit])


def test_recording_another_batch_length_starts_over():
    torch.manual_seed(0)
    gate = make_gate()
    for tokens in (6, 9, 3):  # no record() block in between, so nothing empties the stored selections
        RouterReplay.set_mode(RouterReplayMode.RECORD)
        recorded = []
        for visit in range(3):
            gate.router_replay.visit = visit
            recorded.append(run(gate, torch.randn(tokens, 16))[1])
        RouterReplay.set_mode(None)
        assert torch.equal(RouterReplay.collect()[0], torch.stack(recorded))


def test_replay_recomputes_weights_from_live_scores():
    """Weights under replay come from the *current* scores at the replayed indices."""
    torch.manual_seed(1)
    gate = make_gate("sigmoid")  # weights = sigmoid(scores).gather(indices), simple to mirror

    x_rollout = torch.randn(5, 16)
    x_train = torch.randn(5, 16)

    with RouterReplay.record():
        run(gate, x_rollout)
    captured = RouterReplay.collect()

    with RouterReplay.replay(captured):
        w_replay, i_replay, _ = run(gate, x_train)

    # Reference: sigmoid of the live (train) logits gathered at the replayed indices.
    live_scores = torch.sigmoid(torch.nn.functional.linear(x_train, gate.weight))
    expected = live_scores.gather(1, i_replay)
    torch.testing.assert_close(w_replay, expected)


@pytest.mark.parametrize("softmax_before_topk", [False, True])
def test_replay_keeps_gradient_to_router(softmax_before_topk: bool) -> None:
    torch.manual_seed(2)
    gate = make_gate("softmax", softmax_before_topk=softmax_before_topk)

    x_rollout = torch.randn(4, 16)
    x_train = torch.randn(4, 16)
    with RouterReplay.record():
        run(gate, x_rollout)
    captured = RouterReplay.collect()

    with RouterReplay.replay(captured):
        w_replay, _, _ = run(gate, x_train)
    logits = x_train @ gate.weight.T
    if softmax_before_topk:
        expected = logits.softmax(-1).gather(1, captured[0])
    else:
        expected = logits.gather(1, captured[0]).softmax(-1)
    torch.testing.assert_close(w_replay, expected)
    # Summing both probabilities after softmax gives a constant.
    (grad,) = torch.autograd.grad(w_replay[:, 0].sum(), gate.weight)
    (reference,) = torch.autograd.grad(expected[:, 0].sum(), gate.weight)
    assert torch.any(reference != 0)
    torch.testing.assert_close(grad, reference)


# --------------------------------------------------------------------------- #
# Multi-layer global control
# --------------------------------------------------------------------------- #


def test_multilayer_distribute_and_collect():
    torch.manual_seed(3)
    gates = [make_gate("softmax") for _ in range(3)]
    assert len(RouterReplay.instances()) == 3

    xs = [torch.randn(4, 16) for _ in gates]
    with RouterReplay.record():
        recorded = [run(g, x)[1] for g, x in zip(gates, xs)]
    captured = RouterReplay.collect()
    assert len(captured) == 3
    for cap, rec in zip(captured, recorded):
        assert torch.equal(cap, rec)

    # Replay each layer with its own captured selection on fresh inputs.
    new_xs = [torch.randn(4, 16) for _ in gates]
    with RouterReplay.replay(captured):
        replayed = [run(g, x)[1] for g, x in zip(gates, new_xs)]
    for rep, rec in zip(replayed, recorded):
        assert torch.equal(rep, rec)


# --------------------------------------------------------------------------- #
# Error handling + context-manager cleanup
# --------------------------------------------------------------------------- #


def test_collect_before_record_raises():
    make_gate()
    with pytest.raises(RuntimeError, match="no recorded selection"):
        RouterReplay.collect()


def test_set_replay_indices_length_mismatch_raises():
    make_gate()
    make_gate()
    with pytest.raises(ValueError, match="replay tensors"):
        RouterReplay.set_replay_indices([torch.zeros(4, 2, dtype=torch.long)])


def test_replay_without_target_raises():
    gate = make_gate()
    RouterReplay.set_mode(RouterReplayMode.REPLAY)
    try:
        with pytest.raises(RuntimeError, match="no target indices"):
            run(gate, torch.randn(4, 16))
    finally:
        RouterReplay.set_mode(None)


def test_replay_shape_mismatch_raises():
    gate = make_gate()
    with RouterReplay.record():
        run(gate, torch.randn(6, 16))
    captured = RouterReplay.collect()
    # Replay onto a different token count -> gather/shape guard fires.
    with pytest.raises(ValueError, match="does not match"):
        with RouterReplay.replay(captured):
            run(gate, torch.randn(4, 16))


def test_context_managers_clear_state_on_exit():
    gate = make_gate()
    with RouterReplay.record():
        run(gate, torch.randn(4, 16))
    captured = RouterReplay.collect()

    with RouterReplay.replay(captured):
        assert gate.router_replay.mode == RouterReplayMode.REPLAY
        assert gate.router_replay.target_indices is not None
    # Mode reset and target cleared so a later forward routes normally.
    assert gate.router_replay.mode is None
    assert gate.router_replay.target_indices is None

    with RouterReplay.record():
        assert gate.router_replay.mode == RouterReplayMode.RECORD
    assert gate.router_replay.mode is None


def test_clear_registry_unregisters():
    make_gate()
    make_gate()
    assert len(RouterReplay.instances()) == 2
    RouterReplay.clear_registry()
    assert RouterReplay.instances() == []


def test_clear_indices_drops_state_but_keeps_registration():
    gate = make_gate()
    with RouterReplay.record():
        run(gate, torch.randn(4, 16))
    gate.router_replay.set_target(torch.zeros(4, 2, dtype=torch.long))
    assert gate.router_replay.recorded_indices is not None
    assert gate.router_replay.target_indices is not None

    RouterReplay.clear_indices()
    assert gate.router_replay.recorded_indices is None
    assert gate.router_replay.target_indices is None
    # Instance is still registered after clearing its indices.
    assert RouterReplay.instances() == [gate.router_replay]


# --------------------------------------------------------------------------- #
# Gemma4Gate (custom router) honours routing replay too
# --------------------------------------------------------------------------- #


def _gemma4_text_config():
    from types import SimpleNamespace

    return SimpleNamespace(
        hidden_size=16,
        num_experts=8,
        top_k_experts=2,
        rms_norm_eps=1e-6,
        torch_dtype=torch.float32,
    )


def _make_gemma4_gate(enable_routing_replay=True):
    from nemo_automodel.components.models.gemma4_moe.model import Gemma4Gate

    gate = Gemma4Gate(_gemma4_text_config(), enable_routing_replay=enable_routing_replay)
    with torch.no_grad():
        gate.proj.weight.normal_(0.0, 1.0)
    return gate


def test_gemma4_gate_disabled_has_no_handle():
    gate = _make_gemma4_gate(enable_routing_replay=False)
    assert gate.router_replay is None
    assert RouterReplay.instances() == []


def test_gemma4_gate_record_replay_roundtrip():
    torch.manual_seed(4)
    gate = _make_gemma4_gate()
    assert RouterReplay.instances() == [gate.router_replay]

    x_rollout = torch.randn(6, 16)
    x_train = torch.randn(6, 16)

    _, i_rollout, _ = gate(x_rollout)
    _, i_train_free, _ = gate(x_train)
    assert not torch.equal(i_rollout, i_train_free)

    with RouterReplay.record():
        gate(x_rollout)
    captured = RouterReplay.collect()

    with RouterReplay.replay(captured):
        w_replay, i_replay, _ = gate(x_train)

    assert torch.equal(i_replay, i_rollout)
    # Weights are renormalized probabilities gathered from the live train logits.
    assert torch.allclose(w_replay.sum(dim=-1), torch.ones(6), atol=1e-5)


def test_gemma4_gate_replay_keeps_gradient():
    torch.manual_seed(5)
    gate = _make_gemma4_gate()
    with RouterReplay.record():
        gate(torch.randn(4, 16))
    captured = RouterReplay.collect()
    with RouterReplay.replay(captured):
        w_replay, _, _ = gate(torch.randn(4, 16))
    w_replay.sum().backward()
    assert gate.proj.weight.grad is not None
    assert torch.any(gate.proj.weight.grad != 0)


@pytest.mark.parametrize(
    ("config_cls", "model_cls"),
    [(KimiVLConfig, KimiVLForConditionalGeneration), (KimiK25VLConfig, KimiK25VLForConditionalGeneration)],
)
def test_routing_replay_reaches_deepseek_backbone(config_cls, model_cls) -> None:
    """Both Kimi vision wrappers must pass the R3 switch to DeepSeek V3."""
    config = config_cls(
        text_config={"num_hidden_layers": 1, "first_k_dense_replace": 0}, vision_config={"num_hidden_layers": 1}
    )
    backend = BackendConfig(linear="torch", attn="sdpa", rms_norm="torch", experts="torch", dispatcher="torch")
    with torch.device("meta"):
        model = model_cls.from_config(config, backend=backend, moe_overrides={"enable_routing_replay": True})
    gate = model.model.language_model.model.layers["0"].mlp.gate
    assert RouterReplay.instances() == [gate.router_replay]


_MTP_FAMILIES = ("shortcut", "chonk", "m3", "m3_vl")


def _mtp_model(family: str, *, replay: bool) -> tuple[torch.nn.Module, list[Gate], Gate]:
    """Construct a tiny public model with its backbone gates and a single physical prediction gate."""
    torch.manual_seed(5494)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    backend = BackendConfig(
        attn="sdpa",
        linear="torch",
        rms_norm="torch_fp32",
        experts="torch",
        dispatcher="torch",
        gated_delta_product="torch",
    )
    overrides = {"enable_routing_replay": replay}
    if family in ("shortcut", "chonk"):
        from nemo_automodel.components.models.nemotron_shortcut.config import Nemotron4Config
        from nemo_automodel.components.models.nemotron_shortcut.model import Nemotron4ForConditionalGeneration
        from tests.unit_tests.models.nemotron_shortcut.test_nemotron4_model import tiny_text_config

        if family == "shortcut":
            config = Nemotron4Config(text_config=tiny_text_config(num_nextn_predict_layers=2), dtype=dtype)
            model = Nemotron4ForConditionalGeneration.from_config(config, backend, moe_overrides=overrides)
        else:
            from nemo_automodel.components.models.nemochonk.config import NemoChonkConfig, config_dict_from_params
            from nemo_automodel.components.models.nemochonk.model import NemoChonkForCausalLM
            from tests.unit_tests.models.nemochonk.test_nemochonk import tiny_params

            params = tiny_params()
            params["mtp"]["depth"] = 2
            chonk = config_dict_from_params(params)
            chonk["dtype"] = "bfloat16" if dtype == torch.bfloat16 else "float32"
            model = NemoChonkForCausalLM.from_config(NemoChonkConfig(**chonk), backend, moe_overrides=overrides)
        indices = ("2", "3") if family == "shortcut" else ("1", "2")
        gates = [model.model.language_model.layers[i].moe.gate for i in indices]
        assert len(model.mtp.layers) == 1
        prediction = model.mtp.layers[0].moe.gate
    else:
        from nemo_automodel.components.models.minimax_m3_vl.config import MiniMaxM3VLConfig, MiniMaxM3VLTextConfig
        from nemo_automodel.components.models.minimax_m3_vl.model import (
            MiniMaxM3SparseForCausalLM,
            MiniMaxM3SparseForConditionalGeneration,
        )
        from tests.unit_tests.models.minimax_m3_vl.conftest import (
            IMAGE_TOKEN_INDEX,
            SPARSE_ATTENTION_CONFIG,
            TINY_CFG,
            VISION_CONFIG,
        )

        # Exercise the released default of one prediction module, which TINY_CFG normally disables.
        text = {**TINY_CFG, "moe_layer_freq": None, "sparse_attention_config": dict(SPARSE_ATTENTION_CONFIG)}
        del text["num_mtp_modules"]
        text_config = MiniMaxM3VLTextConfig(torch_dtype=dtype, **text)
        if family == "m3":
            model = MiniMaxM3SparseForCausalLM.from_config(text_config, backend=backend, moe_overrides=overrides)
        else:
            vl = MiniMaxM3VLConfig(
                text_config=text_config,
                vision_config=dict(VISION_CONFIG),
                image_token_index=IMAGE_TOKEN_INDEX,
                projector_hidden_size=text_config.hidden_size,
            )
            model = MiniMaxM3SparseForConditionalGeneration.from_config(vl, backend=backend, moe_overrides=overrides)
        gates = [layer.mlp.gate for layer in model.model.layers.values()]
        assert len(model.model.mtp.layers) == 1
        prediction = model.model.mtp.layers[0].transformer_layer.mlp.gate
    model.to(device)
    model.initialize_weights(buffer_device=device, dtype=dtype)
    assert model.get_input_embeddings().weight.dtype == dtype
    return model, gates, prediction


@pytest.mark.parametrize("family", _MTP_FAMILIES)
def test_mtp_eval_collects_only_backbone_routes(family: str) -> None:
    model, gates, prediction = _mtp_model(family, replay=True)
    ids = torch.arange(1, 17, device=gates[0].weight.device)[None]
    inputs = {}
    if family == "m3_vl":
        from tests.unit_tests.models.minimax_m3_vl.test_minimax_m3_vlm import _make_image_inputs

        pixels, grid, n_tokens = _make_image_inputs(model)
        ids[0, 3 : 3 + n_tokens] = model.image_token_index
        inputs = {"pixel_values": pixels.to(ids.device), "image_grid_thw": grid}
    model.eval()
    with torch.no_grad(), RouterReplay.record():
        reference = model(ids, **inputs)
    routes = RouterReplay.collect()
    assert prediction.router_replay is None
    assert RouterReplay.instances() == [gate.router_replay for gate in gates]
    with torch.no_grad(), RouterReplay.replay(routes):
        torch.testing.assert_close(model(ids, **inputs), reference, rtol=0, atol=0)


@pytest.mark.parametrize("family", _MTP_FAMILIES)
@pytest.mark.parametrize("replay", [False, True])
def test_mtp_losses_and_gradients_round_trip(family: str, replay: bool) -> None:
    from nemo_automodel.components.loss.masked_ce import MaskedCrossEntropy
    from nemo_automodel.components.loss.mtp import calculate_mtp_loss

    model, gates, prediction = _mtp_model(family, replay=replay)
    model.train()
    ids = torch.arange(1, 17, device=prediction.weight.device)[None]
    params = [p for p in model.parameters() if p.requires_grad]
    shared = family in ("shortcut", "chonk")

    def step() -> tuple[list[torch.Tensor], list[tuple[torch.Tensor | None, ...]]]:
        """Return each depth's scalar CE and gradients in trainable parameter order."""
        output = model(ids)
        losses = calculate_mtp_loss(
            MaskedCrossEntropy(),
            mtp_per_depth_h=output.mtp_per_depth_h if shared else None,
            mtp_per_depth_logits=None if shared else output.mtp_per_depth_logits,
            labels=ids + 1,
            model=model,
            num_label_tokens=ids.numel(),
            return_per_depth=True,
        ).per_depth_losses
        assert len(losses) == (2 if shared else 1)
        grads = [
            torch.autograd.grad(loss, params, retain_graph=i + 1 < len(losses), allow_unused=True)
            for i, loss in enumerate(losses)
        ]
        return losses, grads

    with RouterReplay.record():
        losses, gradients = step()
    with RouterReplay.replay(RouterReplay.collect()):
        actual_losses, actual_gradients = step()
    torch.testing.assert_close(actual_losses, losses, rtol=0, atol=0)
    torch.testing.assert_close(actual_gradients, gradients, rtol=0, atol=0)
    assert RouterReplay.instances() == ([gate.router_replay for gate in gates] if replay else [])
    for grads in gradients:
        by_param = dict(zip(params, grads, strict=True))
        assert by_param[prediction.weight].abs().sum() > 0


@pytest.mark.parametrize("family", _MTP_FAMILIES)
def test_mtp_backbone_replays_live_weights_on_recompute(family: str) -> None:
    from torch.utils.checkpoint import checkpoint

    model, gates, _ = _mtp_model(family, replay=True)
    ids = torch.arange(1, 17, device=gates[0].weight.device)[None]
    with torch.no_grad(), RouterReplay.record():
        model.eval()(ids)
    # Supply only decoder IDs, deliberately different from the natural selections.
    targets = [(gate.router_replay.recorded_indices + 1) % gate.weight.shape[0] for gate in gates]
    visits = {gate: [] for gate in gates}
    for gate in gates:
        gate.register_forward_hook(
            lambda module, args, out: visits[module].append((args[0].detach(), out[0].detach(), out[1]))
        )
    with RouterReplay.replay(targets):
        output = checkpoint(model.train(), ids.flip(1), use_reentrant=False)
        output.logits.float().square().mean().backward()

    for gate, target in zip(gates, targets, strict=True):
        assert len(visits[gate]) == 2
        for x, weights, indices in visits[gate]:
            torch.testing.assert_close(indices, target)
            scores = torch.nn.functional.linear(x.float(), gate.weight.float()).sigmoid()
            native = scores.topk(target.size(1)).indices
            assert not torch.equal(native.sort().values, target.sort().values)
            selected = scores.gather(1, target)
            expected = selected / selected.sum(-1, keepdim=True) * gate.route_scale
            torch.testing.assert_close(weights, expected, rtol=0, atol=0)
        assert torch.isfinite(gate.weight.grad).all() and gate.weight.grad.abs().sum() > 0
