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
#
# Provenance: fixtures/reference.npz and fixtures/reference_self_cond.npz (with their .json metadata) hold training
# forwards of the original FlowModelWrapper from large-flow-lms (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0, on a tiny random Qwen2: one at step 0 without
# self-conditioning, one at step 1 with it. They were written by running that original code, with the settings, seeds
# and versions recorded in the .json files; the script that ran it imports the original code, so it is not part of
# this repository. The checks mirror src/lafa/flow_model.py
# (_prepare_flow_input lines 601-667, the self-conditioning pass lines 868-917, the training forward lines 1258-1326)
# and src/lafa/loss.py (cross_entropy_loss, lines 5-35).

"""LafaForCausalLM against the original's logits, and with LafaLoss its losses; its initialisation, checks and
registration."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_leaves
from transformers import AutoConfig

from nemo_automodel._transformers.model_capabilities import ModelCapabilities, query_capabilities
from nemo_automodel._transformers.registry import ModelRegistry
from nemo_automodel.components.checkpoint.checkpointing import Checkpointer
from nemo_automodel.components.distributed.parallelizer import get_model_layer_groups
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa.config import LafaConfig
from nemo_automodel.components.models.lafa.layers import LafaModulation
from nemo_automodel.components.models.lafa.loss import LafaLoss, LafaLossOutput, lafa_flow_mask
from nemo_automodel.components.models.lafa.model import LafaForCausalLM, LafaOutput

pytestmark = pytest.mark.cpu_only

FIXTURES = Path(__file__).with_name("fixtures")
REFERENCE = np.load(FIXTURES / "reference.npz", allow_pickle=False)
METADATA = json.loads((FIXTURES / "reference.json").read_text())
SELF_COND = np.load(FIXTURES / "reference_self_cond.npz", allow_pickle=False)
SELF_COND_METADATA = json.loads((FIXTURES / "reference_self_cond.json").read_text())
FLOW = METADATA["flow_settings"]
BACKEND = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", rope="torch", rope_fusion=False)
TOLERANCE = {"atol": 1e-5, "rtol": 0.0}


def reference_config(**flow_changes: object) -> LafaConfig:
    """Return the reference model's configuration in float32, with ``flow_changes`` applied to its flow settings."""
    return LafaConfig(
        backbone_config={"model_type": "qwen2", **METADATA["backbone_config"]},
        flow_config={**FLOW, **flow_changes},
        noise_sigma=METADATA["noise_sigma"],
        dtype=torch.float32,
    )


def _model(attn: str = "eager", **flow_changes: object) -> LafaForCausalLM:
    config = reference_config(**flow_changes)
    config._attn_implementation = attn
    return LafaForCausalLM(config, BACKEND)


def _state(archive: np.lib.npyio.NpzFile) -> dict[str, torch.Tensor]:
    """Return the reference weights, with those ``archive`` replaces."""
    state = {}
    for source in (REFERENCE, archive):
        state.update(
            {
                name.removeprefix("state."): torch.from_numpy(source[name])
                for name in source.files
                if name.startswith("state.")
            }
        )
    return state


def _reference_model(archive: np.lib.npyio.NpzFile, attn: str = "eager") -> LafaForCausalLM:
    model = _model(attn)
    model.load_state_dict(_state(archive), strict=True)
    return model


def _inputs(archive: np.lib.npyio.NpzFile) -> dict[str, torch.Tensor]:
    """Return the model's inputs: the batch and the original's draws; its ``t`` holds one time per block."""
    input_ids = torch.from_numpy(archive["input_ids"])
    labels = torch.from_numpy(archive["labels"])
    answer_mask = labels != -100
    # The original's targets are its labels; they are the input ids wherever a loss reads them.
    assert torch.equal(labels[answer_mask], input_ids[answer_mask])
    t_per_block = torch.from_numpy(archive["t"]).view(input_ids.shape[0], -1)
    return {
        "input_ids": input_ids,
        "answer_mask": answer_mask,
        "t": t_per_block.repeat_interleave(FLOW["bd_size"], dim=1),
        "noise": torch.from_numpy(archive["noise"]),
    }


def _losses(model: LafaForCausalLM, inputs: dict[str, torch.Tensor], output: LafaOutput) -> LafaLossOutput:
    """Return the losses as the original computes them: each divided by the micro-batch's own count.

    ``inputs`` and ``output`` hold Tensors of shape [batch, sequence, ...].
    """
    flow = model.flow
    loss = LafaLoss(
        flow_ce_weight=flow.flow_ce_weight,
        flow_ce_enable=flow.flow_ce_enable,
        ar_loss=flow.ar_loss,
        ar_loss_weight=flow.ar_loss_weight,
        denoise_mse_weight=flow.denoise_mse_weight,
    )
    return loss(
        output.logits,
        target_ids=inputs["input_ids"],
        answer_mask=inputs["answer_mask"],
        flow_mask=lafa_flow_mask(inputs["answer_mask"], flow.bd_size),
        clean_embeddings=output.clean_embeddings,
        expected_embeddings=output.expected_embeddings,
    )


def _forward(
    model: LafaForCausalLM, archive: np.lib.npyio.NpzFile, *, self_condition: bool = False
) -> tuple[LafaOutput, LafaLossOutput]:
    """Run the model on ``archive``'s batch and draws, then LafaLoss on its output."""
    inputs = _inputs(archive)
    output = model(**inputs, self_condition=self_condition, expected_embeddings=True)
    return output, _losses(model, inputs, output)


def _assert_matches(
    output: LafaOutput, losses: LafaLossOutput, archive: np.lib.npyio.NpzFile, loss_total: float
) -> None:
    torch.testing.assert_close(output.logits, torch.from_numpy(archive["logits"]), **TOLERANCE)
    torch.testing.assert_close(losses.flow_ce_loss, torch.tensor(archive["loss_flow_ce"]), **TOLERANCE)
    assert losses.ar_loss is not None and losses.denoise_mse_loss is not None
    torch.testing.assert_close(losses.ar_loss, torch.tensor(archive["loss_ar"]), **TOLERANCE)
    torch.testing.assert_close(losses.denoise_mse_loss, torch.tensor(archive["loss_denoise_mse"]), **TOLERANCE)
    torch.testing.assert_close(losses.total_loss, torch.tensor(loss_total, dtype=torch.float32), **TOLERANCE)


def test_module_tree_matches_original_checkpoint():
    model = _model()
    reference = _state(REFERENCE)
    own = model.state_dict()

    assert {name: tuple(value.shape) for name, value in own.items()} == {
        name: tuple(value.shape) for name, value in reference.items()
    }
    assert {value.dtype for value in own.values()} == {torch.float32}
    model.load_state_dict(reference, strict=True)


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_forward_matches_reference(attn):
    model = _reference_model(REFERENCE, attn)

    output, losses = _forward(model, REFERENCE)

    _assert_matches(output, losses, REFERENCE, METADATA["loss_total"])


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_self_conditioned_forward_matches_reference(attn):
    model = _reference_model(SELF_COND, attn)
    backbone_inputs = []
    model.backbone.register_forward_pre_hook(lambda module, args: backbone_inputs.append(args[0].detach()))
    length = SELF_COND["input_ids"].shape[1]

    output, losses = _forward(model, SELF_COND, self_condition=True)

    _assert_matches(output, losses, SELF_COND, SELF_COND_METADATA["loss_total"])
    # One no-grad bootstrap pass, then the main pass on the self-conditioned noisy half.
    assert len(backbone_inputs) == 2
    torch.testing.assert_close(
        backbone_inputs[1][:, length:], torch.from_numpy(SELF_COND["self_cond_noisy_embeds"]), **TOLERANCE
    )
    # Without self-conditioning, the forward is the original's bootstrap pass.
    bootstrap = model(**_inputs(SELF_COND), self_condition=False)
    torch.testing.assert_close(bootstrap.logits, torch.from_numpy(SELF_COND["bootstrap_logits"]), **TOLERANCE)
    # The expected embeddings are computed only on request.
    assert bootstrap.expected_embeddings is None


def test_the_forward_output_exposes_its_tensors():
    # FSDP2 hooks the tensors it finds in a module's output; before torch 2.13 it finds none inside a dataclass, and a
    # sharded model whose root alone returns it then gets no gradients, without an error.
    output = _reference_model(REFERENCE)(**_inputs(REFERENCE), expected_embeddings=True)

    leaves = tree_leaves(output)

    assert len(leaves) == 3 and all(torch.is_tensor(leaf) for leaf in leaves)


def test_building_a_model_leaves_the_callers_backbone_config_alone():
    # Two Lafa configurations may share one backbone configuration object. Building the second model must not
    # change the attention implementation of the shared object, nor of the first model built from it.
    shared = AutoConfig.for_model("qwen2", **METADATA["backbone_config"])
    shared._attn_implementation = "eager"

    def build(attn: str) -> LafaForCausalLM:
        config = LafaConfig(
            backbone_config=shared, flow_config=FLOW, noise_sigma=METADATA["noise_sigma"], dtype=torch.float32
        )
        config._attn_implementation = attn
        model = LafaForCausalLM(config, BACKEND)
        model.load_state_dict(_state(REFERENCE), strict=True)
        return model

    first = build("eager")
    before = first(**_inputs(REFERENCE)).logits
    second = build("sdpa")

    assert shared._attn_implementation == "eager"
    after = first(**_inputs(REFERENCE)).logits
    assert torch.equal(before, after)
    assert second.backbone.model.layers[0].self_attn.config._attn_implementation == "sdpa"


@pytest.mark.parametrize("freeze_embed", [False, True])
@pytest.mark.parametrize("freeze_lm_head", [False, True])
def test_freeze_flags_freeze_the_embedding_and_the_head(freeze_embed, freeze_lm_head):
    model = _model(freeze_embed=freeze_embed, freeze_lm_head=freeze_lm_head)
    embedding, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight

    assert (embedding.requires_grad, head.requires_grad) == (not freeze_embed, not freeze_lm_head)
    model(**_inputs(REFERENCE), self_condition=True).logits.square().mean().backward()
    # The self-conditioning pass reads the embedding table too; a frozen weight still gets no gradient.
    assert (embedding.grad is not None, head.grad is not None) == (not freeze_embed, not freeze_lm_head)
    assert model.backbone.model.layers[0].self_attn.q_proj.weight.grad is not None


def _logits_with_rotary_policy(policy: str, dtype: torch.dtype) -> torch.Tensor:
    config = LafaConfig(
        backbone_config={"model_type": "qwen2", **METADATA["backbone_config"]},
        flow_config=FLOW,
        noise_sigma=METADATA["noise_sigma"],
        rotary_buffer_dtype=policy,
        dtype=dtype,
    )
    config._attn_implementation = "eager"
    model = LafaForCausalLM(config, BACKEND).eval()
    model.load_state_dict(_state(REFERENCE), strict=True)
    with torch.no_grad():
        return model(**_inputs(REFERENCE)).logits


def test_rotary_buffer_dtype_reaches_the_forward():
    # "model" rounds the RoPE frequencies to the weight dtype, so bf16 weights see different tables under the two
    # policies; fp32 weights see the same ones.
    assert not torch.equal(
        _logits_with_rotary_policy("model", torch.bfloat16), _logits_with_rotary_policy("float32", torch.bfloat16)
    )
    assert torch.equal(
        _logits_with_rotary_policy("model", torch.float32), _logits_with_rotary_policy("float32", torch.float32)
    )


@pytest.fixture
def single_rank_mesh(tmp_path):
    """A one-process gloo group and its device mesh: FSDP2 then shards parameters into DTensors, as on many ranks."""
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1)
    yield init_device_mesh("cpu", (1,))
    dist.destroy_process_group()


@pytest.mark.parametrize("param_dtype", [None, torch.bfloat16], ids=["same-dtype", "bf16-compute-fp32-weights"])
def test_self_conditioning_runs_with_a_sharded_embedding(single_rank_mesh, param_dtype):
    # Outside its own forward the FSDP2 embedding is a DTensor; the self-conditioning matmul must still work, also
    # when the compute dtype (the mixed-precision parameter dtype) differs from the stored weight dtype.
    inputs = _inputs(SELF_COND)
    with torch.no_grad():
        expected = _reference_model(SELF_COND)(**inputs, self_condition=True).logits
    model = _reference_model(SELF_COND)
    policy = MixedPrecisionPolicy(param_dtype=param_dtype)
    fully_shard(model.backbone.model.embed_tokens, mesh=single_rank_mesh, mp_policy=policy)
    fully_shard(model, mesh=single_rank_mesh, mp_policy=policy)
    assert isinstance(model.backbone.model.embed_tokens.weight, DTensor)

    with torch.no_grad():
        logits = model(**inputs, self_condition=True).logits

    if param_dtype is None:
        assert torch.equal(logits, expected)
    else:
        torch.testing.assert_close(logits.float(), expected, atol=5e-2, rtol=0)


@pytest.mark.parametrize("param_dtype", [None, torch.bfloat16], ids=["same-dtype", "bf16-compute-fp32-weights"])
def test_expected_embeddings_with_a_sharded_embedding(single_rank_mesh, param_dtype):
    # The denoising error reads the sharded table outside the embedding lookup, and sends it a gradient.
    inputs = _inputs(SELF_COND)
    with torch.no_grad():
        reference = _reference_model(SELF_COND)(**inputs, self_condition=True, expected_embeddings=True)
    model = _reference_model(SELF_COND)
    policy = MixedPrecisionPolicy(param_dtype=param_dtype)
    fully_shard(model.backbone.model.embed_tokens, mesh=single_rank_mesh, mp_policy=policy)
    fully_shard(model, mesh=single_rank_mesh, mp_policy=policy)

    output = model(**inputs, self_condition=True, expected_embeddings=True)
    _losses(model, inputs, output).total_loss.backward()

    assert output.expected_embeddings is not None and reference.expected_embeddings is not None
    atol = 1e-6 if param_dtype is None else 5e-2
    torch.testing.assert_close(output.expected_embeddings.float(), reference.expected_embeddings, atol=atol, rtol=0)
    gradient = model.backbone.model.embed_tokens.weight.grad
    assert isinstance(gradient, DTensor)
    assert torch.isfinite(gradient.full_tensor()).all() and gradient.full_tensor().abs().sum() > 0


def test_embedding_takes_exactly_one_input():
    embedding = _model().backbone.model.embed_tokens
    ids = torch.zeros(1, 2, dtype=torch.long)

    with pytest.raises(ValueError, match="exactly one"):
        embedding()
    with pytest.raises(ValueError, match="exactly one"):
        embedding(ids, probs=torch.zeros(1, 2, embedding.num_embeddings))


def test_zero_self_conditioning_is_identity():
    # The reference weights keep the zero initialisation of sc_lin_a and sc_lin_b.
    model = _reference_model(REFERENCE)
    assert not model.sc_lin_a.weight.any() and not model.sc_lin_b.weight.any()

    with_self_condition = model(**_inputs(REFERENCE), self_condition=True)
    without = model(**_inputs(REFERENCE), self_condition=False)

    assert torch.equal(with_self_condition.logits, without.logits)


def test_gradients_reach_every_lafa_module():
    model = _reference_model(SELF_COND)

    _, losses = _forward(model, SELF_COND, self_condition=True)
    losses.total_loss.backward()

    modules = {
        "time_embed": model.time_embed,
        "sc_lin_a": model.sc_lin_a,
        "sc_lin_b": model.sc_lin_b,
        "embed_tokens": model.backbone.model.embed_tokens,
        "lm_head": model.backbone.lm_head,
        **{f"adaln_layers.{index}": adaln for index, adaln in enumerate(model.adaln_layers)},
        **{f"layers.{index}": layer for index, layer in enumerate(model.backbone.model.layers)},
    }
    for name, module in modules.items():
        gradients = [parameter.grad for parameter in module.parameters()]
        assert all(gradient is not None for gradient in gradients), name
        assert any(gradient.abs().sum() > 0 for gradient in gradients if gradient is not None), name


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_initialisation_matches_original(device):
    config = reference_config()
    if device == "meta":
        with torch.device("meta"):
            model = LafaForCausalLM(config, BACKEND)
        Checkpointer.initialize_model_weights(model, torch.device("cpu"))
    else:
        model = LafaForCausalLM(config, BACKEND)
    hidden_size = METADATA["backbone_config"]["hidden_size"]

    assert all(torch.isfinite(value).all() for value in model.state_dict().values())
    assert not model.sc_lin_a.weight.any() and not model.sc_lin_b.weight.any()
    assert not model._embed_init_norm.any()
    # adaln_init_scale 0: zero weights; no shift: chunks (attn scale, attn gate, mlp scale, mlp gate).
    for adaln in model.adaln_layers:
        projection = adaln.adaLN_modulation[1]
        assert not projection.weight.any()
        chunks = projection.bias.view(4, hidden_size)
        assert not chunks[0::2].any()
        assert (chunks[1::2] == FLOW["adaln_gate_init"]).all()
    # The time embedder: weights from N(0, 0.02), biases within nn.Linear's default U(±1/√fan_in).
    for linear in (model.time_embed.mlp[0], model.time_embed.mlp[2]):
        assert linear.weight.std().item() == pytest.approx(0.02, rel=0.1)
        assert linear.bias.abs().max() <= 1 / linear.weight.shape[1] ** 0.5
        assert linear.bias.any()
    std = METADATA["backbone_config"].get("initializer_range", 0.02)
    assert model.backbone.model.embed_tokens.weight.std().item() == pytest.approx(std, rel=0.1)


def test_meta_built_model_matches_reference_after_loading():
    with torch.device("meta"):
        model = LafaForCausalLM(reference_config(), BACKEND)
    Checkpointer.initialize_model_weights(model, torch.device("cpu"))
    model.load_state_dict(_state(REFERENCE), strict=True)

    output, losses = _forward(model, REFERENCE)
    _assert_matches(output, losses, REFERENCE, METADATA["loss_total"])


def test_tied_embeddings_are_rejected():
    config = LafaConfig(
        backbone_config={"model_type": "qwen2", **METADATA["backbone_config"], "tie_word_embeddings": True},
        flow_config=FLOW,
        noise_sigma=METADATA["noise_sigma"],
    )

    with pytest.raises(NotImplementedError, match="tie_word_embeddings"):
        LafaForCausalLM(config, BACKEND)


def test_two_time_is_rejected():
    with pytest.raises(NotImplementedError, match="two_time"):
        LafaForCausalLM(reference_config(two_time=True), BACKEND)


@pytest.mark.parametrize("shared_adaln", [False, True], ids=["per-layer-adaln", "shared-adaln"])
def test_parallel_capabilities_and_fsdp_layers(shared_adaln):
    model = _model(adaln_share_layers=shared_adaln)

    # FSDP is the supported path; tensor, context, pipeline and expert parallelism are not.
    assert query_capabilities(LafaForCausalLM) == ModelCapabilities()
    # FSDP wraps the decoder layers, not the adaLNs.
    layer_groups = get_model_layer_groups(model)
    assert list(layer_groups) == ["language"]
    assert all(
        found is expected for found, expected in zip(layer_groups["language"], model.backbone.model.layers, strict=True)
    )
    assert LafaForCausalLM._no_split_modules == ["LafaDecoderLayer", "LafaQwen3DecoderLayer", "LafaAdaLN"]


def test_registry_resolves_lafa():
    config = reference_config()

    assert ModelRegistry.get_model_cls_from_model_arch("LafaForCausalLM") is LafaForCausalLM
    assert ModelRegistry.resolve_custom_model_cls("LafaForCausalLM", config) is LafaForCausalLM


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param({"input_ids": torch.zeros(2, 6, dtype=torch.long)}, "answer_mask must be", id="answer-mask-shape"),
        pytest.param(
            {"answer_mask": torch.ones(2, 16, dtype=torch.long)}, "answer_mask must be", id="answer-mask-dtype"
        ),
        pytest.param(
            {"input_ids": torch.ones(2, 6, dtype=torch.long), "answer_mask": torch.ones(2, 6, dtype=torch.bool)},
            "multiple of bd_size",
            id="misaligned-length",
        ),
        pytest.param(
            {"input_ids": torch.ones(2, 2, dtype=torch.long), "answer_mask": torch.ones(2, 2, dtype=torch.bool)},
            "multiple of bd_size",
            id="short-length",
        ),
        pytest.param({"t": torch.ones(2, 4)}, "t must have shape", id="t-shape"),
        pytest.param({"noise": torch.zeros(2, 16, 8)}, "noise must have shape", id="noise-shape"),
    ],
)
def test_invalid_inputs_are_rejected(change, message):
    model = _model()
    inputs = {**_inputs(REFERENCE), **change}

    with pytest.raises(ValueError, match=message):
        model(**inputs)


@pytest.mark.parametrize("count", [1, 3], ids=["too-few", "too-many"])
def test_decoder_stack_needs_one_modulation_per_layer(count):
    model = _model()
    hidden_size = METADATA["backbone_config"]["hidden_size"]
    zeros = torch.zeros(1, 4, hidden_size)
    modulation = LafaModulation(zeros, None, zeros, zeros, None, zeros)

    with pytest.raises(ValueError, match=r"one modulation per decoder layer \(2\), got " + str(count)):
        model.backbone.model(
            zeros,
            modulations=[modulation] * count,
            attention_mask=torch.zeros(1, 1, 4, 4),
            position_ids=torch.arange(4).unsqueeze(0),
        )


def test_self_conditioning_needs_self_conditioning_layers():
    model = _model(enable_self_cond=False)

    assert model.sc_lin_a is None and model.sc_lin_b is None
    with pytest.raises(ValueError, match="enable_self_cond"):
        model(**_inputs(REFERENCE), self_condition=True)
