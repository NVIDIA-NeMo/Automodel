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

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import pytest
import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl, checkpoint_wrapper
from transformers import AutoConfig

from nemo_automodel._transformers.model_init import _init_model, _resolve_custom_model_cls_for_config
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.inkling2.config import (
    Inkling2Config,
    Inkling2LoopConfig,
    Inkling2LoopConfiguration,
    Inkling2TextConfig,
)
from nemo_automodel.components.models.inkling2.layers import Inkling2MoE, MoEOverrideValue
from nemo_automodel.components.models.inkling2.model import Inkling2ForCausalLM
from nemo_automodel.components.models.inkling2.multimodal import Inkling2ForConditionalGeneration
from nemo_automodel.components.models.inkling2.parallelization import iter_fp32_islands
from nemo_automodel.components.models.inkling2.state_dict_adapter import Inkling2StateDictAdapter
from nemo_automodel.components.moe.parallelizer import apply_ac
from nemo_automodel.components.moe.router_replay import RouterReplay

from . import reference
from .test_multimodal import vision_config

LOOP: Inkling2LoopConfig = {"core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": 4, "is_varloop": False}


def looped_config(loop: Inkling2LoopConfig | None = None) -> Inkling2TextConfig:
    """Eight layers in blocks of two: local layers 2, 4, 5 and full-attention layer 3 form the loop core."""
    return Inkling2TextConfig(
        hidden_size=16,
        num_hidden_layers=8,
        vocab_size=40,
        unpadded_vocab_size=37,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        d_rel=3,
        rel_extent=4,
        sliding_window_size=7,
        local_layer_ids=[0, 1, 2, 4, 5, 6],
        n_layers_per_attn_res_block=2,
        n_routed_experts=12,
        num_experts_per_tok=8,
        intermediate_size=8,
        log_scaling_n_floor=4,
        dtype="float32",
        architectures=["Inkling2ForCausalLM"],
        loop_config=LOOP if loop is None else loop,
    )


def looped_model(
    config: Inkling2TextConfig,
    *,
    moe_overrides: Mapping[str, MoEOverrideValue] | None = None,
) -> Inkling2ForCausalLM:
    """Build the model with nonzero queries and gates so every message path changes the output."""
    model = Inkling2ForCausalLM(config, moe_overrides=moe_overrides)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "quer" in name:
                parameter.normal_(std=0.5)
            elif "controllers" in name:
                parameter.normal_(std=0.3)
    return model


@pytest.mark.parametrize("seed", [17, 41])
def test_looped_outputs_and_all_parameter_gradients(seed: int) -> None:
    torch.manual_seed(seed)
    config = looped_config()
    model = looped_model(config)
    parameters = dict(model.named_parameters())
    oracle_weights = {
        name: value.detach().clone().requires_grad_(name in parameters) for name, value in model.state_dict().items()
    }
    ids = torch.randint(0, config.unpadded_vocab_size, (1, 9))
    visits: list[torch.Tensor] = []
    handles = [
        layer.register_forward_hook(lambda module, inputs, output: visits.append(output.partial.detach()))
        for layer in model.layers.values()
    ]
    try:
        actual = model(ids)
    finally:
        for handle in handles:
            handle.remove()
    expected = reference.forward(config, oracle_weights, ids)
    # Two prelude layers, four core layers three times, two coda layers.
    assert len(visits) == len(expected.partials) == 16
    for index, (native, wanted) in enumerate(zip(visits, expected.partials, strict=True)):
        torch.testing.assert_close(native, wanted, rtol=2e-4, atol=1e-5, msg=f"layer visit {index}")
    torch.testing.assert_close(actual, expected.logits, rtol=2e-4, atol=1e-5)
    upstream = torch.randn_like(actual[..., :37])
    (actual[..., :37] * upstream).sum().backward()
    (expected.logits[..., :37] * upstream).sum().backward()
    for name, parameter in parameters.items():
        wanted = oracle_weights[name].grad
        assert wanted is not None and parameter.grad is not None, name
        # The loop core adds three passes of contributions; the absolute bound follows the gradient scale.
        scale = max(1.0, wanted.abs().max().item())
        torch.testing.assert_close(parameter.grad, wanted, rtol=3e-4, atol=2e-5 * scale, msg=name)
    for name in ("message_queries.weight", "message_kv_queries.weight", "layers.3.controllers.v.down_weight"):
        assert parameters[name].grad.abs().sum() > 0, name


@pytest.mark.parametrize(
    "checkpoint_mode",
    ["layer", "mlp", "apply_ac_layer", "apply_ac_mlp", "apply_ac_selective"],
)
def test_routing_replay_follows_each_pass_through_checkpoint_recompute(checkpoint_mode: str) -> None:
    torch.manual_seed(3)
    config = looped_config()
    RouterReplay.clear_registry()
    used: list[tuple[int, int, torch.Tensor]] = []
    try:
        model = looped_model(config, moe_overrides={"enable_routing_replay": True})
        for index, layer in model.layers.items():
            gate = layer.mlp.gate
            assert gate.router_replay is not None
            gate.register_forward_hook(
                lambda module, inputs, output, index=int(index): used.append(
                    (index, module.router_replay.visit, output[1])
                )
            )
        ids = torch.randint(0, config.unpadded_vocab_size, (1, 9))
        replay_ids = torch.randint(0, config.unpadded_vocab_size, (1, 9))
        with RouterReplay.record():
            model(ids)
        recorded = RouterReplay.collect()
        # Layers 2-5 are the loop core: one selection per pass.
        assert [selection.dim() for selection in recorded] == [2, 2, 3, 3, 3, 3, 2, 2]
        assert not torch.equal(recorded[2][0], recorded[2][2])

        model.zero_grad()
        with RouterReplay.replay(recorded):
            model(replay_ids).sum().backward()
        ref_grads = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}

        if checkpoint_mode == "layer":
            for index, layer in list(model.layers.items()):
                model.layers[index] = checkpoint_wrapper(layer, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
        elif checkpoint_mode == "mlp":
            for layer in model.layers.values():
                layer.mlp = checkpoint_wrapper(layer.mlp, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
        elif checkpoint_mode == "apply_ac_layer":
            apply_ac(model, ignore_router=True, moe_only=False)
        elif checkpoint_mode == "apply_ac_mlp":
            apply_ac(model, ignore_router=True, moe_only=True)
        else:
            apply_ac(model, selective=True)

        # Recording a whole step keeps the same selections under both bare and SAC recompute.
        with RouterReplay.record():
            model(ids).sum().backward()
        for whole_step, forward_only in zip(RouterReplay.collect(), recorded, strict=True):
            assert torch.equal(whole_step, forward_only)
        used.clear()
        model.zero_grad()
        with RouterReplay.replay(recorded):
            model(replay_ids).sum().backward()
        for name, parameter in model.named_parameters():
            expected = ref_grads[name.replace("._checkpoint_wrapped_module", "")]
            torch.testing.assert_close(parameter.grad, expected, rtol=0, atol=0, msg=name)
    finally:
        RouterReplay.clear_registry()
    # Every layer visit runs once in the forward and once more in the recompute during backward.
    runs = Counter((index, visit) for index, visit, _ in used)
    assert len(runs) == 16 and set(runs.values()) == {2}
    for index, visit, selection in used:
        wanted = recorded[index] if recorded[index].dim() == 2 else recorded[index][visit]
        assert torch.equal(selection, wanted), (index, visit)


def test_submodule_mlp_ac_preserves_fp32_gate_island() -> None:
    model = looped_model(looped_config())
    before = list(iter_fp32_islands(model.layers["0"], set()))
    apply_ac(model, ignore_router=True, moe_only=True)
    after = list(iter_fp32_islands(model.layers["0"], set()))
    assert model.layers["0"].mlp.gate in before
    assert after == before


def test_parallelizer_prepare_model_sets_cp_mesh_on_moe() -> None:
    from types import SimpleNamespace

    from nemo_automodel.components.distributed.config import FSDP2Config
    from nemo_automodel.components.distributed.mesh import MeshContext

    cp_submesh = SimpleNamespace(size=lambda: 2)
    fake_mesh = type(
        "_FakeMesh",
        (),
        {"mesh_dim_names": ("cp",), "__getitem__": lambda self, key: cp_submesh},
    )()
    model = looped_model(looped_config())
    context = MeshContext(strategy_config=FSDP2Config(), device_mesh=fake_mesh)
    model.parallelizer._prepare_model(model, context)
    assert all(layer.mlp.cp_mesh is cp_submesh for layer in model.layers.values())


def test_moe_overrides_and_moe_config_wire_routing_replay() -> None:
    text_config = looped_config()
    vlm_config = Inkling2LoopConfiguration(
        text_config=looped_config(),
        vision_config=vision_config(),
        architectures=["Inkling2LoopForConditionalGeneration"],
    )
    try:
        RouterReplay.clear_registry()
        default_moe = Inkling2MoE(
            text_config,
            BackendConfig(attn="eager", linear="torch", rms_norm="torch", experts="torch", dispatcher="torch"),
            dtype=torch.float32,
        )
        assert default_moe.gate.router_replay is None and RouterReplay.instances() == []

        for factory in (
            lambda: Inkling2ForCausalLM(text_config, moe_overrides={"enable_routing_replay": True}),
            lambda: Inkling2ForCausalLM.from_config(text_config, moe_overrides={"enable_routing_replay": True}),
            lambda: _init_model(
                Inkling2ForCausalLM,
                pretrained_model_name_or_path_or_config=text_config,
                attn_implementation="eager",
                torch_dtype=torch.float32,
                quantization_config=None,
                force_hf=False,
                device_map=None,
                moe_overrides={"enable_routing_replay": True},
            )[1],
            lambda: Inkling2ForConditionalGeneration(vlm_config, moe_overrides={"enable_routing_replay": True}),
            lambda: Inkling2ForConditionalGeneration.from_config(
                vlm_config, moe_overrides={"enable_routing_replay": True}
            ),
            lambda: _init_model(
                Inkling2ForConditionalGeneration,
                pretrained_model_name_or_path_or_config=vlm_config,
                attn_implementation="eager",
                torch_dtype=torch.float32,
                quantization_config=None,
                force_hf=False,
                device_map=None,
                moe_overrides={"enable_routing_replay": True},
            )[1],
        ):
            RouterReplay.clear_registry()
            model = factory()
            assert model.moe_config.enable_routing_replay is True
            assert model.moe_config.score_func == "sigmoid"
            assert model.moe_config.norm_topk_prob is True
            assert model.moe_config.router_weights_fp32 is True
            assert len(RouterReplay.instances()) == text_config.num_hidden_layers
            assert all(layer.mlp.gate.router_replay is not None for layer in model.layers.values())

        RouterReplay.clear_registry()
        custom_moe_config = Inkling2MoE.default_moe_config(
            text_config, dtype=torch.float32, moe_overrides={"enable_routing_replay": True, "route_scale": 1.5}
        )
        for explicit in (
            Inkling2ForCausalLM(text_config, moe_config=custom_moe_config),
            Inkling2ForConditionalGeneration(vlm_config, moe_config=custom_moe_config),
        ):
            assert explicit.moe_config is custom_moe_config
            assert explicit.layers["0"].mlp.moe_config is custom_moe_config

        with pytest.raises(ValueError, match="both moe_config and moe_overrides"):
            Inkling2ForCausalLM(
                text_config, moe_config=custom_moe_config, moe_overrides={"enable_routing_replay": True}
            )
        with pytest.raises(ValueError, match="both moe_config and moe_overrides"):
            Inkling2ForConditionalGeneration(
                vlm_config, moe_config=custom_moe_config, moe_overrides={"enable_routing_replay": True}
            )
        with pytest.raises(TypeError):
            Inkling2ForCausalLM(text_config, moe_overrides={"unknown_moe_field": True})
        for bad_overrides, pattern in (
            ({"dim": 32}, "dimensions must match"),
            ({"router_bias": True}, "does not support shared experts"),
            ({"n_shared_experts": 1}, "does not support shared experts"),
            ({"gate_dtype": "bfloat16"}, "float32 gate_dtype"),
            ({"dtype": "float16"}, "float32/bfloat16 compute dtype"),
            ({"expert_activation": "relu2"}, "capped SwiGLU with FP32 routing weights"),
            ({"expert_activation": "geglu"}, "capped SwiGLU with FP32 routing weights"),
            ({"expert_activation": "quick_geglu"}, "capped SwiGLU with FP32 routing weights"),
            ({"expert_activation": "swigluoai"}, "capped SwiGLU with FP32 routing weights"),
            ({"activation_alpha": 1.0}, "capped SwiGLU with FP32 routing weights"),
            ({"activation_limit": 5.0}, "capped SwiGLU with FP32 routing weights"),
            ({"swiglu_limit": 2.0}, "capped SwiGLU with FP32 routing weights"),
            ({"swiglu_clamp_after_activation": True}, "capped SwiGLU with FP32 routing weights"),
            ({"shared_expert_gate": True}, "capped SwiGLU with FP32 routing weights"),
            ({"shared_expert_inter_dim": 16}, "capped SwiGLU with FP32 routing weights"),
            ({"shared_expert_activation": "relu2"}, "capped SwiGLU with FP32 routing weights"),
            ({"inter_dim": 32}, "capped SwiGLU with FP32 routing weights"),
            (
                {"force_e_score_correction_bias": not text_config.use_gate_bias},
                "capped SwiGLU with FP32 routing weights",
            ),
            ({"router_weights_fp32": False}, "capped SwiGLU with FP32 routing weights"),
        ):
            with pytest.raises(ValueError, match=pattern):
                Inkling2ForCausalLM(text_config, moe_overrides=bad_overrides)
        for bad_factory in (
            lambda: Inkling2ForCausalLM.from_config(text_config, moe_overrides={"router_weights_fp32": False}),
            lambda: _init_model(
                Inkling2ForCausalLM,
                pretrained_model_name_or_path_or_config=text_config,
                attn_implementation="eager",
                torch_dtype=torch.float32,
                quantization_config=None,
                force_hf=False,
                device_map=None,
                moe_overrides={"router_weights_fp32": False},
            ),
            lambda: Inkling2ForConditionalGeneration.from_config(
                vlm_config, moe_overrides={"router_weights_fp32": False}
            ),
        ):
            with pytest.raises(ValueError, match="capped SwiGLU with FP32 routing weights"):
                bad_factory()
        bad_layer_cfg = Inkling2MoE.default_moe_config(text_config, dtype=torch.float32)
        bad_layer_cfg.layer_configs = {0: bad_layer_cfg}
        with pytest.raises(ValueError, match="per-layer MoE configs"):
            Inkling2ForCausalLM(text_config, moe_config=bad_layer_cfg)
    finally:
        RouterReplay.clear_registry()


def test_each_pass_and_each_message_changes_the_output() -> None:
    torch.manual_seed(5)
    config = looped_config()
    model = looped_model(config)
    ids = torch.randint(0, config.unpadded_vocab_size, (1, 9))
    baseline = model(ids)[..., :37]
    fewer = Inkling2ForCausalLM(looped_config({**LOOP, "num_passes": 2}))
    fewer.load_state_dict(model.state_dict())
    assert (fewer(ids)[..., :37] - baseline).abs().max() > 1e-3
    for name in ("message_queries", "message_kv_queries"):
        changed = Inkling2ForCausalLM(config)
        changed.load_state_dict(model.state_dict())
        with torch.no_grad():
            weight = changed.get_parameter(name + ".weight")
            # Swap the two queries of every core layer: attention and MoE, or K and V.
            weight.copy_(weight.unflatten(0, (-1, 2)).flip(1).flatten(0, 1))
        assert (changed(ids)[..., :37] - baseline).abs().max() > 1e-3, name


def test_loop_parameters_keep_their_checkpoint_names() -> None:
    config = looped_config()
    model = looped_model(config)
    adapter = Inkling2StateDictAdapter(config)
    state = {name: value.detach() for name, value in model.state_dict().items()}
    exported = adapter.to_hf(state)
    assert exported["model.llm.middle_cycle_cross_pass_queries"].shape == (8, 16)
    assert exported["model.llm.middle_cycle_cross_pass_kv_queries"].shape == (8, 16)
    controllers = sorted(key for key in exported if ".controllers." in key)
    assert len(controllers) == 4 * 4 * 3
    assert controllers[0] == "model.llm.layers.2.controllers.attn.down_weight"
    assert not any(
        key.startswith(("model.llm.layers.1.controllers", "model.llm.layers.6.controllers")) for key in exported
    )
    restored = adapter.from_hf(exported)
    assert restored.keys() == state.keys()
    for name, value in state.items():
        assert torch.equal(restored[name], value), name


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"core_start": 1}, "whole attention residual blocks"),
        ({"core_end": 10}, "whole attention residual blocks"),
        ({"num_passes": 1}, "at least two passes"),
        ({"gate_rank": 0}, "positive gate rank"),
        ({"is_varloop": True}, "variable number of passes"),
    ],
)
def test_unsupported_loop_settings_are_rejected(change: dict[str, int | bool], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        looped_config({**LOOP, **change})


def test_looped_checkpoint_config_resolution(tmp_path: Path) -> None:
    text = looped_config().to_dict()
    raw = {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "text_config": text,
    }
    (tmp_path / "config.json").write_text(json.dumps(raw))
    config = AutoConfig.from_pretrained(tmp_path)
    assert type(config) is Inkling2LoopConfiguration
    assert _resolve_custom_model_cls_for_config(config) is Inkling2ForConditionalGeneration
    assert config.text_config.loop_config == LOOP
    assert list(config.text_config.loop_core_layers) == [2, 3, 4, 5]
    config.save_pretrained(tmp_path / "saved")
    assert AutoConfig.from_pretrained(tmp_path / "saved").text_config.loop_config == LOOP
    with pytest.raises(ValueError, match="requires model_type inkling2_loop"):
        Inkling2Config(text_config=text)


def test_looped_model_rejects_pipeline_parallelism() -> None:
    model = Inkling2ForCausalLM(looped_config())
    with pytest.raises(ValueError, match="does not support pipeline parallelism"):
        model.customize_pipeline_stage_modules([["layers.0"], ["layers.1"]], layers_prefix="")
    with pytest.raises(ValueError, match="does not support pipeline parallelism"):
        model.get_pipeline_stage_metas(is_first=True, microbatch_size=1, seq_len=8, dtype=torch.float32)
