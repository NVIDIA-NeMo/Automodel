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
# Provenance: fixtures/reference_qwen3_shared.npz (with its .json metadata) holds one training forward of the original
# FlowModelWrapper from large-flow-lms (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0, on a tiny random Qwen3 under the config/lafa_8b.json
# flow settings (one adaLN shared by every layer, src/lafa/flow_model.py lines 168-195). It was written by running that
# original code, with the settings, seeds and versions recorded in the .json file; the script that ran it imports the
# original code, so it is not part of this repository.
# fixtures/released/released_layouts.json lists every tensor name, shape and dtype of the released checkpoints
# lafa-hf/lafa-0.5B, lafa-hf/lafa-7B and
# lafa-hf/lafa-8B (Apache License 2.0) at the revisions it records, read from their safetensors headers only;
# fixtures/released/<name>/config.json are their config.json files.

"""Lafa's shared adaLN and Qwen3 backbone, and the released checkpoints' tensor layouts, on tiny and meta models."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import PreTrainedModel, Qwen2Config
from transformers.initialization import no_init_weights

from nemo_automodel import NeMoAutoModelForCausalLM
from nemo_automodel._transformers import auto_model
from nemo_automodel._transformers.infrastructure import apply_model_infrastructure
from nemo_automodel._transformers.model_init import _init_model, get_hf_config
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa.config import LafaConfig
from nemo_automodel.components.models.lafa.layers import LafaDecoderLayer, LafaQwen3DecoderLayer
from nemo_automodel.components.models.lafa.loss import LafaLoss, LafaLossOutput, lafa_flow_mask
from nemo_automodel.components.models.lafa.model import LafaForCausalLM, LafaOutput
from nemo_automodel.components.utils.model_utils import init_empty_weights

pytestmark = pytest.mark.cpu_only

FIXTURES = Path(__file__).with_name("fixtures")
RELEASED = FIXTURES / "released"
LAYOUTS = json.loads((RELEASED / "released_layouts.json").read_text())
QWEN3_SHARED = np.load(FIXTURES / "reference_qwen3_shared.npz", allow_pickle=False)
QWEN3_SHARED_METADATA = json.loads((FIXTURES / "reference_qwen3_shared.json").read_text())
BACKEND = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", rope="torch", rope_fusion=False)
ATOL = 1e-5
RELEASED_NAMES = ["lafa-0.5B", "lafa-7B", "lafa-8B"]
DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32}
TINY_LAYERS = 3
TINY_HIDDEN = 64
TINY_VOCAB = 256
TINY_BACKBONE = {
    "hidden_size": TINY_HIDDEN,
    "intermediate_size": 128,
    "num_hidden_layers": TINY_LAYERS,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": TINY_VOCAB,
    "max_position_embeddings": 128,
    "layer_types": ["full_attention"] * TINY_LAYERS,
    "pad_token_id": 0,
}
# Qwen3 allows a head_dim other than hidden_size / num_attention_heads (16 here).
TINY_HEAD_DIM = 32


def _released_config(name: str) -> dict:
    return json.loads((RELEASED / name / "config.json").read_text())


def _tiny_config(name: str, *, dtype: torch.dtype, **flow_changes: object) -> LafaConfig:
    """Shrink a released configuration: same backbone type, attention bias and flow settings, tiny sizes."""
    released = _released_config(name)
    backbone = {**released["backbone_config"], **TINY_BACKBONE}
    if backbone["model_type"] == "qwen3":
        backbone["head_dim"] = TINY_HEAD_DIM
    return LafaConfig(
        backbone_config=backbone,
        flow_config={**released["flow_config"], **flow_changes},
        noise_sigma=released["noise_sigma"],
        dtype=dtype,
    )


def _expand(name: str, num_layers: int) -> dict[str, torch.dtype]:
    """Expand the released ``{i}`` patterns for ``num_layers`` decoder layers: names and dtypes.

    A shared adaLN stays one entry; a per-layer adaLN has one entry per layer, as the released checkpoints do.
    """
    layout = LAYOUTS[f"lafa-hf/{name}"]
    assert layout["num_adaln"] in (1, layout["num_layers"])
    counts = {
        "backbone.model.layers.{i}.": num_layers,
        "adaln_layers.{i}.": 1 if layout["num_adaln"] == 1 else num_layers,
    }
    expanded = {}
    for pattern, (dtype, _) in layout["tensors"].items():
        prefix = next((prefix for prefix in counts if pattern.startswith(prefix)), None)
        indices = range(counts[prefix]) if prefix is not None else [None]
        for index in indices:
            expanded[pattern.format(i=index) if prefix is not None else pattern] = DTYPES[dtype]
    return expanded


def _batch(vocab_size: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
    """Two rows of 16 tokens, the first 4 and 3 of them prompt, with one flow time per 4 positions and small noise."""
    input_ids = torch.randint(1, vocab_size, (2, 16), generator=generator)
    answer_mask = torch.ones(2, 16, dtype=torch.bool)
    answer_mask[0, :4] = False
    answer_mask[1, :3] = False
    return {
        "input_ids": input_ids,
        "answer_mask": answer_mask,
        "t": torch.rand(2, 4, generator=generator).repeat_interleave(4, dim=1),
        "noise": torch.randn(2, 16, TINY_HIDDEN, generator=generator) * 0.05,
    }


def _losses(model: LafaForCausalLM, batch: dict[str, torch.Tensor], output: LafaOutput) -> LafaLossOutput:
    """Return the losses as the original computes them: each divided by the micro-batch's own count.

    ``batch`` and ``output`` hold Tensors of shape [batch, sequence, ...].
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
        target_ids=batch["input_ids"],
        answer_mask=batch["answer_mask"],
        flow_mask=lafa_flow_mask(batch["answer_mask"], flow.bd_size),
        clean_embeddings=output.clean_embeddings,
        expected_embeddings=output.expected_embeddings,
    )


def _perturb(model: LafaForCausalLM, generator: torch.Generator) -> None:
    """Add noise to the zero-initialised adaLN and self-conditioning weights, so they change the output."""
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.startswith(("adaln_layers.", "sc_lin_")):
                parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.05)


@pytest.mark.parametrize("name", ["lafa-7B", "lafa-8B"], ids=["qwen2", "qwen3"])
def test_shared_adaln_equals_per_layer_adaln(name):
    """A shared adaLN and per-layer adaLNs that all carry its weights give the same output; the shared one runs once."""
    generator = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    shared = LafaForCausalLM(_tiny_config(name, dtype=torch.float32), BACKEND)
    _perturb(shared, generator)
    per_layer = LafaForCausalLM(_tiny_config(name, dtype=torch.float32, adaln_share_layers=False), BACKEND)
    state = {key: value for key, value in shared.state_dict().items() if not key.startswith("adaln_layers.")}
    for index in range(TINY_LAYERS):
        for suffix in ("weight", "bias"):
            state[f"adaln_layers.{index}.adaLN_modulation.1.{suffix}"] = shared.state_dict()[
                f"adaln_layers.0.adaLN_modulation.1.{suffix}"
            ]
    per_layer.load_state_dict(state, strict=True)
    calls = []
    shared.adaln_layers[0].register_forward_hook(lambda module, args, output: calls.append(output))
    batch = _batch(TINY_VOCAB, generator)

    shared_output = shared(**batch, self_condition=True, expected_embeddings=True)
    per_layer_output = per_layer(**batch, self_condition=True, expected_embeddings=True)

    assert len(shared.adaln_layers) == 1 and len(per_layer.adaln_layers) == TINY_LAYERS
    # One adaLN call serves every layer of both backbone passes (the self-conditioning pass and the main one).
    assert len(calls) == 1
    # The losses are functions of these outputs alone, so they agree too.
    for field in ("logits", "clean_embeddings", "expected_embeddings"):
        actual, expected = shared_output._asdict()[field], per_layer_output._asdict()[field]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, msg=field)


@pytest.mark.parametrize("self_condition", [False, True], ids=["plain", "self-conditioned"])
def test_qwen3_lafa_runs_forward_and_backward(self_condition):
    torch.manual_seed(0)
    model = LafaForCausalLM(_tiny_config("lafa-8B", dtype=torch.float32), BACKEND)
    batch = _batch(TINY_VOCAB, torch.Generator().manual_seed(1))

    output = model(**batch, self_condition=self_condition, expected_embeddings=True)
    losses = _losses(model, batch, output)
    losses.total_loss.backward()

    layers = list(model.backbone.model.layers)
    assert all(isinstance(layer, LafaQwen3DecoderLayer) for layer in layers)
    first = layers[0]
    assert isinstance(first, LafaQwen3DecoderLayer)
    assert first.self_attn.head_dim == TINY_HEAD_DIM and first.self_attn.q_proj.bias is None
    assert output.logits.shape == (2, 32, TINY_VOCAB)
    assert losses.ar_loss is not None
    assert all(torch.isfinite(loss) for loss in (losses.total_loss, losses.flow_ce_loss, losses.ar_loss))
    reached = ["self_attn.q_norm.weight", "self_attn.k_norm.weight", "adaln_layers.0.adaLN_modulation.1.weight"]
    if self_condition:
        reached += ["sc_lin_a.weight", "sc_lin_b.weight"]
    for name, parameter in model.named_parameters():
        if any(name.endswith(suffix) for suffix in reached):
            assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name
            assert torch.isfinite(parameter.grad).all(), name


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_qwen3_shared_forward_matches_reference(attn):
    metadata = QWEN3_SHARED_METADATA
    config = LafaConfig(
        backbone_config={"model_type": metadata["backbone_model_type"], **metadata["backbone_config"]},
        flow_config=metadata["flow_settings"],
        noise_sigma=metadata["noise_sigma"],
        dtype=torch.float32,
    )
    config._attn_implementation = attn
    model = LafaForCausalLM(config, BACKEND)
    model.load_state_dict(
        {
            name.removeprefix("state."): torch.from_numpy(QWEN3_SHARED[name])
            for name in QWEN3_SHARED.files
            if name.startswith("state.")
        },
        strict=True,
    )
    input_ids = torch.from_numpy(QWEN3_SHARED["input_ids"])
    labels = torch.from_numpy(QWEN3_SHARED["labels"])
    answer_mask = labels != -100
    assert torch.equal(labels[answer_mask], input_ids[answer_mask])
    block_size = metadata["flow_settings"]["bd_size"]
    batch = {
        "input_ids": input_ids,
        "answer_mask": answer_mask,
        "t": torch.from_numpy(QWEN3_SHARED["t"]).view(input_ids.shape[0], -1).repeat_interleave(block_size, dim=1),
        "noise": torch.from_numpy(QWEN3_SHARED["noise"]),
    }

    output = model(**batch, expected_embeddings=True)
    losses = _losses(model, batch, output)

    assert len(model.adaln_layers) == 1
    torch.testing.assert_close(output.logits, torch.from_numpy(QWEN3_SHARED["logits"]), atol=ATOL, rtol=0.0)
    torch.testing.assert_close(losses.flow_ce_loss, torch.tensor(QWEN3_SHARED["loss_flow_ce"]), atol=ATOL, rtol=0.0)
    assert losses.ar_loss is not None and losses.denoise_mse_loss is not None
    torch.testing.assert_close(losses.ar_loss, torch.tensor(QWEN3_SHARED["loss_ar"]), atol=ATOL, rtol=0.0)
    torch.testing.assert_close(
        losses.denoise_mse_loss, torch.tensor(QWEN3_SHARED["loss_denoise_mse"]), atol=ATOL, rtol=0.0
    )
    torch.testing.assert_close(
        losses.total_loss, torch.tensor(metadata["loss_total"], dtype=torch.float32), atol=ATOL, rtol=0.0
    )


@pytest.mark.parametrize("name", RELEASED_NAMES)
def test_released_layout_loads_into_matching_tiny_model(name, tmp_path):
    """Weights named as in the released checkpoint load strictly, come back unchanged and run a forward."""
    expected = _expand(name, TINY_LAYERS)
    model = LafaForCausalLM(_tiny_config(name, dtype=torch.bfloat16), BACKEND)
    own = model.state_dict()
    assert sorted(own) == sorted(expected), f"missing {set(expected) - set(own)}, unexpected {set(own) - set(expected)}"
    assert {key: value.dtype for key, value in own.items()} == expected
    generator = torch.Generator().manual_seed(0)
    weights = {key: torch.randn(own[key].shape, generator=generator).to(dtype) for key, dtype in expected.items()}
    path = tmp_path / "model.safetensors"
    save_file(weights, str(path))

    loaded = LafaForCausalLM(_tiny_config(name, dtype=torch.bfloat16), BACKEND)
    result = loaded.load_state_dict(load_file(str(path)), strict=True)

    assert not result.missing_keys and not result.unexpected_keys
    reloaded = loaded.state_dict()
    for key, value in weights.items():
        assert reloaded[key].dtype == value.dtype and torch.equal(reloaded[key], value), key
    with torch.no_grad():
        output = loaded(**_batch(TINY_VOCAB, generator))
    assert torch.isfinite(output.logits.float()).all()


def _full_size_layout(name: str) -> dict[str, tuple[torch.dtype, list[int]]]:
    """Return every tensor name of a released checkpoint with its dtype and shape."""
    layout = LAYOUTS[f"lafa-hf/{name}"]
    expected = {}
    for pattern, (dtype, shape) in layout["tensors"].items():
        if pattern.startswith("backbone.model.layers.{i}."):
            count = layout["num_layers"]
        elif pattern.startswith("adaln_layers.{i}."):
            count = layout["num_adaln"]
        else:
            expected[pattern] = (DTYPES[dtype], shape)
            continue
        for index in range(count):
            expected[pattern.format(i=index)] = (DTYPES[dtype], shape)
    return expected


@pytest.mark.parametrize("name", RELEASED_NAMES)
def test_full_size_model_matches_released_layout(name):
    """The released config builds, on the meta device, exactly the released checkpoint's names, shapes and dtypes."""
    layout = LAYOUTS[f"lafa-hf/{name}"]
    config = get_hf_config(str(RELEASED / name), "sdpa")
    with torch.device("meta"):
        model = LafaForCausalLM(config, BACKEND)

    own = {key: (value.dtype, list(value.shape)) for key, value in model.state_dict().items()}

    assert len(own) == layout["num_tensors"]
    assert own == _full_size_layout(name)
    layer_class = LafaQwen3DecoderLayer if name == "lafa-8B" else LafaDecoderLayer
    assert all(type(layer) is layer_class for layer in model.backbone.model.layers)


@pytest.mark.parametrize("name", RELEASED_NAMES)
def test_from_pretrained_loads_released_layout(name, tmp_path):
    """The entry point the YAML uses loads a checkpoint in the released layout: every tensor, and the same logits."""
    config = _tiny_config(name, dtype=torch.bfloat16)
    config._attn_implementation = "sdpa"
    reference = LafaForCausalLM(config, BACKEND)
    generator = torch.Generator().manual_seed(0)
    weights = {
        key: torch.randn(reference.state_dict()[key].shape, generator=generator).to(dtype) * 0.02
        for key, dtype in _expand(name, TINY_LAYERS).items()
    }
    reference.load_state_dict(weights, strict=True)
    config.architectures = _released_config(name)["architectures"]
    config.save_pretrained(tmp_path)
    save_file(weights, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})

    # The public loader asks for the current CUDA device and moves the model there; keep both on the CPU.
    def on_cpu(*args: object, **kwargs: object) -> torch.nn.Module:
        return apply_model_infrastructure(*args, **{**kwargs, "device": torch.device("cpu")})

    with (
        patch.object(torch.cuda, "current_device", return_value=0),
        patch.object(auto_model, "apply_model_infrastructure", on_cpu),
    ):
        loaded = NeMoAutoModelForCausalLM.from_pretrained(
            str(tmp_path),
            torch_dtype=torch.bfloat16,
            backend=BACKEND,
            attn_implementation="sdpa",
            use_liger_kernel=False,
            use_sdpa_patching=False,
        )

    # NeMo's loader returns a subclass that carries the capability flags.
    assert isinstance(loaded, LafaForCausalLM)
    assert {value.device.type for value in loaded.state_dict().values()} == {"cpu"}
    # Whatever rotary_buffer_dtype says, the rotary frequencies of this bfloat16 load are float32.
    assert loaded.backbone.model.rotary_emb.inv_freq.dtype == torch.float32
    own = loaded.state_dict()
    assert sorted(own) == sorted(weights), f"missing {set(weights) - set(own)}, unexpected {set(own) - set(weights)}"
    for key, value in weights.items():
        assert own[key].dtype == value.dtype and torch.equal(own[key], value), key
    batch = _batch(TINY_VOCAB, torch.Generator().manual_seed(1))
    with torch.no_grad():
        assert torch.equal(loaded(**batch).logits, reference(**batch).logits)


@pytest.mark.parametrize("loader", ["transformers", "nemo"])
def test_rotary_rounding_survives_a_float32_load_and_a_resave(tmp_path, loader):
    backbone = Qwen2Config(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, tie_word_embeddings=False, dtype="bfloat16",
    )  # fmt: skip
    config = LafaConfig(backbone_config=backbone, dtype="bfloat16")
    # The base method writes a plain Transformers checkpoint; NeMo's own save needs a Checkpointer.
    PreTrainedModel.save_pretrained(LafaForCausalLM(config, BACKEND), tmp_path / "saved")

    def on_cpu(*args: object, **kwargs: object) -> torch.nn.Module:
        return apply_model_infrastructure(*args, **{**kwargs, "device": torch.device("cpu")})

    def load(path):
        if loader == "transformers":
            return LafaForCausalLM.from_pretrained(path, dtype=torch.float32)
        with (
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(auto_model, "apply_model_infrastructure", on_cpu),
        ):
            return NeMoAutoModelForCausalLM.from_pretrained(
                str(path), torch_dtype=torch.float32, backend=BACKEND, attn_implementation="sdpa",
                use_liger_kernel=False, use_sdpa_patching=False,
            )  # fmt: skip

    loaded = load(tmp_path / "saved")
    PreTrainedModel.save_pretrained(loaded, tmp_path / "resaved")

    for model in (loaded, load(tmp_path / "resaved")):
        assert model.backbone.model.embed_tokens.weight.dtype == torch.float32
        assert model.config.rotary_rounding_dtype == "bfloat16"
        rotary = model.backbone.model.rotary_emb
        rotary.set_weight_dtype(torch.float32)
        cos, sin = rotary(torch.zeros(1, 1), torch.arange(512).unsqueeze(0))
        head_dim = 8
        inv_freq = 1.0 / backbone.rope_parameters["rope_theta"] ** (torch.arange(0, head_dim, 2).float() / head_dim)
        angles = torch.outer(torch.arange(512).float(), inv_freq.to(torch.bfloat16).float())
        torch.testing.assert_close(sin[0], torch.cat((angles, angles), dim=-1).sin(), atol=1e-6, rtol=0)


@pytest.mark.parametrize("name", RELEASED_NAMES)
def test_nemo_builds_released_sizes_on_meta(name):
    """NeMo's model init builds each released size on the meta device with the checkpoint's tensors."""
    with no_init_weights(), init_empty_weights():
        is_custom_model, model = _init_model(
            NeMoAutoModelForCausalLM,
            str(RELEASED / name),
            "sdpa",
            torch.bfloat16,
            None,
            False,
            backend=BACKEND,
        )

    assert is_custom_model and type(model) is LafaForCausalLM
    own = {key: (value.dtype, list(value.shape)) for key, value in model.state_dict().items()}
    assert own == _full_size_layout(name)
    assert all(parameter.is_meta for parameter in model.parameters())


@pytest.mark.parametrize("name", RELEASED_NAMES)
def test_training_loss_reaches_every_lafa_module(name):
    """Lafa's training loss sends a non-zero gradient to every module of the Lafa forward."""
    torch.manual_seed(0)
    model = LafaForCausalLM(_tiny_config(name, dtype=torch.float32), BACKEND)
    # Move the adaLN weights and sc_lin_b off their (near-)zero start: zero adaLN weights would cut the time embedder
    # off from the logits, and a zero sc_lin_b would leave the self-conditioning signal out of the input.
    generator = torch.Generator().manual_seed(2)
    sc_lin_b = model.sc_lin_b
    assert sc_lin_b is not None
    with torch.no_grad():
        for weight in [adaln.adaLN_modulation[1].weight for adaln in model.adaln_layers] + [sc_lin_b.weight]:
            weight.add_(0.05 * torch.randn(weight.shape, generator=generator))

    batch = _batch(TINY_VOCAB, torch.Generator().manual_seed(1))
    output = model(**batch, self_condition=True, expected_embeddings=True)
    _losses(model, batch, output).total_loss.backward()

    modules = {
        "time_embed": model.time_embed,
        "sc_lin_a": model.sc_lin_a,
        "sc_lin_b": model.sc_lin_b,
        "embed_tokens": model.backbone.model.embed_tokens,
        "lm_head": model.backbone.lm_head,
        **{f"adaln_layers.{index}": adaln for index, adaln in enumerate(model.adaln_layers)},
        **{f"layers.{index}": layer for index, layer in enumerate(model.backbone.model.layers)},
    }
    assert {"time_embed", "sc_lin_a"} <= set(modules)
    for module_name, module in modules.items():
        assert module is not None, module_name
        parameters = list(module.named_parameters())
        assert parameters, module_name
        for parameter_name, parameter in parameters:
            label = f"{module_name}.{parameter_name}"
            assert parameter.grad is not None, label
            assert torch.isfinite(parameter.grad).all(), label
            assert parameter.grad.abs().sum() > 0, label
