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
# Provenance: fixtures/reference.npz and fixtures/reference.json hold one training forward of the original
# FlowModelWrapper from large-flow-lms (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0, on a tiny random Qwen2. They were written by running
# that original code, with the settings, seeds and versions recorded in reference.json; the script that ran it imports
# the original code, so it is not part of this repository. The checks mirror
# src/lafa/layers.py: TimestepEmbedder (lines 10-57), DiTAdaLN (lines 60-102) and the patched layer forward (lines
# 162-180), which the original applies to Qwen2 and Qwen3 layers alike.

"""Lafa's time embedder, adaLN and modulated decoder layers against the original's numbers and the plain layers."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen3Config

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa.layers import (
    LafaAdaLN,
    LafaDecoderLayer,
    LafaQwen3DecoderLayer,
    LafaRotaryEmbedding,
    LafaTimestepEmbedder,
)
from nemo_automodel.components.models.llama.rope_utils import Qwen2RotaryEmbedding
from nemo_automodel.components.models.qwen2.model import Qwen2DecoderLayer
from nemo_automodel.components.models.qwen3.model import Qwen3DecoderLayer

pytestmark = pytest.mark.cpu_only

FIXTURES = Path(__file__).with_name("fixtures")
REFERENCE = np.load(FIXTURES / "reference.npz", allow_pickle=False)
METADATA = json.loads((FIXTURES / "reference.json").read_text())
FLOW = METADATA["flow_settings"]
HIDDEN = METADATA["backbone_config"]["hidden_size"]
BACKEND = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", rope="torch", rope_fusion=False)


def _state(prefix: str) -> dict[str, torch.Tensor]:
    return {
        name.removeprefix(prefix): torch.from_numpy(REFERENCE[name])
        for name in REFERENCE.files
        if name.startswith(prefix)
    }


def _backbone_config() -> Qwen2Config:
    config = Qwen2Config(**METADATA["backbone_config"])
    config._attn_implementation = METADATA["attn_implementation"]
    return config


def _reference_adaln() -> LafaAdaLN:
    return LafaAdaLN(
        HIDDEN,
        BACKEND,
        no_shift=FLOW["adaln_no_shift"],
        init_scale=FLOW["adaln_init_scale"],
        gate_init=FLOW["adaln_gate_init"],
    )


def test_time_embedder_matches_reference():
    embedder = LafaTimestepEmbedder(HIDDEN, BACKEND)
    embedder.load_state_dict(_state("state.time_embed."), strict=True)

    with torch.no_grad():
        out = embedder(torch.from_numpy(REFERENCE["time_embed_t"]))

    torch.testing.assert_close(out, torch.from_numpy(REFERENCE["time_embed_out"]), atol=1e-5, rtol=0)


def test_adaln_matches_reference():
    adaln = _reference_adaln()
    adaln.load_state_dict(_state("state.adaln_layers.0."), strict=True)

    with torch.no_grad():
        modulation = adaln(torch.from_numpy(REFERENCE["time_embed_out"]))

    # The original returns zero shifts in no-shift mode; NeMo returns None for them.
    assert modulation.attn_shift is None and modulation.mlp_shift is None
    expected = torch.from_numpy(REFERENCE["adaln0_out"])
    assert torch.count_nonzero(expected[1]) == 0 and torch.count_nonzero(expected[4]) == 0
    for actual, index in (
        (modulation.attn_scale, 0),
        (modulation.attn_gate, 2),
        (modulation.mlp_scale, 3),
        (modulation.mlp_gate, 5),
    ):
        torch.testing.assert_close(actual, expected[index], atol=1e-5, rtol=0)


@pytest.mark.parametrize("no_shift", [True, False], ids=["no-shift", "with-shift"])
def test_gate_init_fills_only_the_gate_chunks(no_shift):
    adaln = LafaAdaLN(HIDDEN, BACKEND, no_shift=no_shift, init_scale=0.0, gate_init=0.75)
    condition = torch.randn(2, 5, HIDDEN, generator=torch.Generator().manual_seed(0))

    with torch.no_grad():
        modulation = adaln(condition)

    zeros = torch.zeros(2, 5, HIDDEN)
    for scale in (modulation.attn_scale, modulation.mlp_scale):
        torch.testing.assert_close(scale, zeros, atol=0, rtol=0)
    for gate in (modulation.attn_gate, modulation.mlp_gate):
        torch.testing.assert_close(gate, torch.full_like(zeros, 0.75), atol=0, rtol=0)
    for shift in (modulation.attn_shift, modulation.mlp_shift):
        if no_shift:
            assert shift is None
        else:
            torch.testing.assert_close(shift, zeros, atol=0, rtol=0)


def _qwen3_backbone_config() -> Qwen3Config:
    # head_dim 32 differs from hidden_size / num_attention_heads (16), as Qwen3 allows.
    config = Qwen3Config(**METADATA["backbone_config"], head_dim=32, attention_bias=False)
    config._attn_implementation = METADATA["attn_implementation"]
    return config


@pytest.mark.parametrize("no_shift", [True, False], ids=["no-shift", "with-shift"])
@pytest.mark.parametrize(
    ("make_config", "plain_class", "lafa_class"),
    [
        (_backbone_config, Qwen2DecoderLayer, LafaDecoderLayer),
        (_qwen3_backbone_config, Qwen3DecoderLayer, LafaQwen3DecoderLayer),
    ],
    ids=["qwen2", "qwen3"],
)
def test_identity_adaln_layer_equals_plain_layer(no_shift, make_config, plain_class, lafa_class):
    torch.manual_seed(0)
    config = make_config()
    plain = plain_class(config, layer_idx=0, backend=BACKEND)
    lafa = lafa_class(config, layer_idx=0, backend=BACKEND)
    lafa.load_state_dict(plain.state_dict(), strict=True)
    adaln = LafaAdaLN(HIDDEN, BACKEND, no_shift=no_shift, init_scale=0.0, gate_init=1.0)

    # Lafa's packed [clean | noisy] mask and positions, and its time embedding as the condition.
    attention_mask = torch.from_numpy(REFERENCE["attention_mask"])
    position_ids = torch.from_numpy(REFERENCE["position_ids"])
    condition = torch.from_numpy(REFERENCE["time_embed_out"])
    hidden = torch.randn(*position_ids.shape, HIDDEN)
    position_embeddings = Qwen2RotaryEmbedding(config=config, rope_fusion=False)(hidden, position_ids)

    plain_input = hidden.clone().requires_grad_()
    lafa_input = hidden.clone().requires_grad_()
    plain_out = plain(
        plain_input,
        attention_mask=attention_mask,
        position_ids=position_ids,
        position_embeddings=position_embeddings,
    )
    lafa_out = lafa(
        lafa_input,
        modulation=adaln(condition),
        attention_mask=attention_mask,
        position_ids=position_ids,
        position_embeddings=position_embeddings,
    )
    torch.testing.assert_close(lafa_out, plain_out, atol=0, rtol=0)

    upstream = torch.randn_like(plain_out)
    plain_out.backward(upstream)
    lafa_out.backward(upstream)
    torch.testing.assert_close(lafa_input.grad, plain_input.grad, atol=0, rtol=0)
    plain_grads = dict(plain.named_parameters())
    for name, parameter in lafa.named_parameters():
        torch.testing.assert_close(parameter.grad, plain_grads[name].grad, atol=0, rtol=0, msg=name)


def _analytic_angles(config: Qwen2Config, length: int, *, round_to: torch.dtype | None) -> torch.Tensor:
    """Return the rotary angles [length, head_dim] from the textbook formula, with the frequencies optionally rounded."""
    head_dim = config.hidden_size // config.num_attention_heads
    theta = config.rope_parameters["rope_theta"]
    inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    if round_to is not None:
        inv_freq = inv_freq.to(round_to).float()
    freqs = torch.outer(torch.arange(length, dtype=torch.float32), inv_freq)
    return torch.cat((freqs, freqs), dim=-1)


def _rotary_config(theta: float = 10000.0) -> Qwen2Config:
    return Qwen2Config(
        hidden_size=64,
        num_attention_heads=4,
        num_hidden_layers=1,
        vocab_size=16,
        rope_parameters={"rope_type": "default", "rope_theta": theta},
    )


def _tables(rotary: LafaRotaryEmbedding, length: int, weight_dtype: torch.dtype):
    position_ids = torch.arange(length).unsqueeze(0)
    rotary.set_weight_dtype(weight_dtype)
    cos, sin = rotary(torch.zeros(1, length, 64), position_ids)
    return cos[0], sin[0]


@pytest.mark.parametrize("theta", [10000.0, 1000000.0])
@pytest.mark.parametrize(
    ("policy", "weight_dtype", "round_to"),
    [
        ("model", torch.bfloat16, torch.bfloat16),  # the released checkpoints: bf16 weights, rounded frequencies
        ("model", torch.float32, None),  # fp32 weights: the model dtype does not round anything
        ("float32", torch.bfloat16, None),  # float32: never rounded
        ("float32", torch.float32, None),
    ],
)
def test_rotary_tables_follow_the_rotary_buffer_dtype(theta, policy, weight_dtype, round_to):
    config = _rotary_config(theta)
    rotary = LafaRotaryEmbedding(config, policy, rope_fusion=False)

    cos, sin = _tables(rotary, 256, weight_dtype)

    angles = _analytic_angles(config, 256, round_to=round_to)
    torch.testing.assert_close(cos, angles.cos(), atol=1e-6, rtol=0)
    torch.testing.assert_close(sin, angles.sin(), atol=1e-6, rtol=0)
    assert cos.dtype == sin.dtype == torch.float32


def test_rounding_the_frequencies_changes_the_tables():
    config = _rotary_config()
    rounded = _tables(LafaRotaryEmbedding(config, "model", rope_fusion=False), 256, torch.bfloat16)
    unrounded = _tables(LafaRotaryEmbedding(config, "float32", rope_fusion=False), 256, torch.bfloat16)

    assert not torch.equal(rounded[0], unrounded[0])
    # The unrounded tables are the shared Qwen2 embedding's.
    shared = Qwen2RotaryEmbedding(config=config, rope_fusion=False)
    cos, _ = shared(torch.zeros(1, 256, 64), torch.arange(256).unsqueeze(0))
    assert torch.equal(unrounded[0], cos[0])


@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str)
def test_rotary_tables_round_to_the_declared_dtype_whatever_the_weight_dtype(weight_dtype):
    config = _rotary_config(1000000.0)
    rotary = LafaRotaryEmbedding(config, "model", rope_fusion=False)
    rotary.set_declared_dtype(torch.bfloat16)

    cos, sin = _tables(rotary, 256, weight_dtype)

    angles = _analytic_angles(config, 256, round_to=torch.bfloat16)
    torch.testing.assert_close(cos, angles.cos(), atol=1e-6, rtol=0)
    torch.testing.assert_close(sin, angles.sin(), atol=1e-6, rtol=0)


def test_rotary_tables_are_rebuilt_when_the_weight_dtype_changes():
    config = _rotary_config()
    rotary = LafaRotaryEmbedding(config, "model", rope_fusion=False)

    in_bf16 = _tables(rotary, 64, torch.bfloat16)
    in_fp32 = _tables(rotary, 64, torch.float32)
    back_in_bf16 = _tables(rotary, 64, torch.bfloat16)

    assert not torch.equal(in_bf16[0], in_fp32[0])
    assert torch.equal(in_bf16[0], back_in_bf16[0])
