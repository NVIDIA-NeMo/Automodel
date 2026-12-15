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

"""The Qwen3.8-Flash-Next PLE delta keeps the dtype of the residual streams under autocast.

CUDA autocast runs ``sum`` in fp32, so the PLE gate is fp32 under BF16 autocast and an uncast delta turns
BF16 streams into fp32. CPU autocast keeps ``sum`` in bf16 and cannot show this, so these tests need CUDA.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_8_flash_next.config import (
    Qwen3_8_FlashNextConfig,
    Qwen3_8_FlashNextTextConfig,
)
from nemo_automodel.components.models.qwen3_8_flash_next.engram import (
    Qwen3_8_FlashNextEngramTableConfig,
    Qwen3_8_FlashNextNGramEmbedding,
    Qwen3_8_FlashNextPLELayer,
    qwen3_8_flash_next_ngram_layout,
)
from nemo_automodel.components.models.qwen3_8_flash_next.model import Qwen3_8_FlashNextForConditionalGeneration

pytestmark = [
    pytest.mark.timeout(70),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="only CUDA autocast runs the PLE gate's sum in fp32"),
]

HIDDEN, HC_COUNT, SEQUENCE = 16, 4, 24
DTYPES = pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
AUTOCAST = pytest.mark.parametrize("autocast", [False, True], ids=["no_autocast", "autocast"])


def _ple(dtype: torch.dtype) -> Qwen3_8_FlashNextPLELayer:
    """Build a PLE layer on CUDA whose parameters are one fixed fp32 draw cast to ``dtype``."""
    ngram = Qwen3_8_FlashNextNGramEmbedding(
        nn.Embedding(36, 2),
        ngram_size=3,
        heads_per_ngram=2,
        eos_token_id=99,
        layer_multipliers=(3, 5, 7),
        ngram_heads_vocab_sizes=(5, 7, 11, 13),
        ngram_heads_offsets=(0, 5, 12, 23),
    )
    ple = Qwen3_8_FlashNextPLELayer(
        ngram,
        hidden_size=HIDDEN,
        hc_count=HC_COUNT,
        ple_embed_dim=8,
        backend=BackendConfig(linear="torch"),
        dtype=torch.float32,
        conv_kernel_size=4,
        rms_norm_eps=1e-6,
    )
    generator = torch.Generator().manual_seed(314)
    with torch.no_grad():
        for parameter in ple.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.15)
    return ple.to(device="cuda", dtype=dtype)


def _inputs(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the same streams and token IDs for every case.

    Returns:
        Streams of shape ``[1, SEQUENCE, HC_COUNT * HIDDEN]``, one fixed fp32 draw cast to ``dtype``, and raw
        token IDs of shape ``[1, SEQUENCE]``.
    """
    generator = torch.Generator().manual_seed(2718)
    streams = torch.randn(1, SEQUENCE, HC_COUNT * HIDDEN, generator=generator)
    input_ids = torch.randint(2, 30, (1, SEQUENCE), generator=generator)
    return streams.to(device="cuda", dtype=dtype), input_ids.cuda()


def _reference_delta(ple: Qwen3_8_FlashNextPLELayer, streams: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """Evaluate the PLE equations with no cast of the result.

    Signed-sqrt gate over branch-normalized key and query, shared value, plus the causal depthwise convolution of
    the branch-normalized gated value.

    Args:
        ple: Layer whose parameters are used.
        streams: Tensor of shape ``[batch, sequence, HC_COUNT * HIDDEN]``.
        input_ids: Raw token IDs of shape ``[batch, sequence]``.

    Returns:
        Tensor of shape ``[batch, sequence, HC_COUNT * HIDDEN]`` in the dtype the equations produce.
    """

    def branches(tensor: torch.Tensor) -> torch.Tensor:
        """Expose the HyperConnection branch axis.

        Args:
            tensor: Tensor of shape ``[batch, sequence, HC_COUNT * HIDDEN]``. ``HC_COUNT`` counts branches;
                ``HIDDEN`` is each branch's feature width.

        Returns:
            Tensor of shape ``[batch, sequence, HC_COUNT, HIDDEN]``, a view that aliases ``tensor``.
        """
        branched = tensor.unflatten(-1, (HC_COUNT, HIDDEN))
        assert branched.shape == (*tensor.shape[:-1], HC_COUNT, HIDDEN)
        return branched

    embeddings = ple.ple_embedding(input_ids).to(streams.dtype)
    key = ple.norm_key(ple.key_proj(embeddings))
    query = ple.norm_query(streams)
    gate = (branches(key) * branches(query)).sum(dim=-1, keepdim=True) / math.sqrt(HIDDEN)
    gate = torch.sigmoid(gate.abs().clamp_min(1e-6).sqrt() * gate.sign())
    gated_value = (gate * ple.value_proj(embeddings).unsqueeze(-2)).flatten(start_dim=-2)
    history = (ple.conv_kernel_size - 1) * ple.short_conv_dilation
    convolved = F.conv1d(
        F.pad(ple.norm_conv(gated_value).transpose(1, 2), (history, 0)),
        ple.conv1d.weight,
        dilation=ple.short_conv_dilation,
        groups=HC_COUNT * HIDDEN,
    )
    return gated_value + F.silu(convolved.transpose(1, 2))


@DTYPES
@AUTOCAST
def test_ple_delta_keeps_the_stream_dtype(dtype: torch.dtype, autocast: bool) -> None:
    ple = _ple(dtype)
    streams, input_ids = _inputs(dtype)
    streams.requires_grad_(True)

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        delta = ple(streams, input_ids)
        updated_streams = streams + delta
        with torch.no_grad():
            reference = _reference_delta(ple, streams, input_ids)

    assert delta.dtype == dtype
    assert updated_streams.dtype == dtype
    # The cast changes the dtype and not the math: under autocast the equations give fp32.
    assert reference.dtype == (torch.float32 if autocast else dtype)
    assert torch.equal(delta, reference.to(dtype))

    delta.float().square().sum().backward()
    assert streams.grad.dtype == dtype
    assert torch.isfinite(streams.grad).all()
    assert streams.grad.count_nonzero() > 0


def _tiny_model(dtype: torch.dtype, ple_layer_ids: list[int]) -> Qwen3_8_FlashNextForConditionalGeneration:
    """Build a three-layer text model on CUDA in ``dtype`` with a local (single-rank) PLE table.

    The layers are GatedDeltaNet, QSA, GatedDeltaNet, so the streams pass both attention types, three MoE blocks
    and six HyperConnections.
    """
    ngram_vocab_size_base, divisible_by, heads_per_ngram, ngram_size = 50, 8, 8, 3
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    text = Qwen3_8_FlashNextTextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=["linear_attention", "full_attention", "linear_attention"],
        full_attention_interval=2,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        num_experts=2,
        num_experts_per_tok=1,
        hc_count=2,
        hc_lowrank=4,
        ple_layer_ids=ple_layer_ids,
        ple_embed_dim=3 * ngram_heads,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        ngram_vocab_size_base=ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by=divisible_by,
        indexer_budget=8,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        max_position_embeddings=16,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default", "partial_rotary_factor": 1.0},
        partial_rotary_factor=1.0,
        dtype=str(dtype).removeprefix("torch."),
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=1,
        tie_word_embeddings=False,
    )
    table_rows = qwen3_8_flash_next_ngram_layout(ngram_vocab_size_base, ngram_heads, divisible_by)[2]
    model = Qwen3_8_FlashNextForConditionalGeneration.from_config(
        Qwen3_8_FlashNextConfig(text_config=text, language_model_only=True, tie_word_embeddings=False),
        backend=BackendConfig(
            linear="torch",
            attn="flex",
            rms_norm="torch",
            experts="torch",
            dispatcher="torch",
            enable_hf_state_dict_adapter=False,
        ),
        engram_table_config=Qwen3_8_FlashNextEngramTableConfig(
            num_embeddings=table_rows, embedding_dim=3, initializer_range=0.05
        ),
    )
    model.initialize_weights(buffer_device=torch.device("cpu"), dtype=dtype)
    return model.cuda()


@pytest.mark.parametrize(
    ("dtype", "ple_layer_ids", "autocast"),
    [
        pytest.param(torch.bfloat16, [2], True, id="bf16_ple_autocast"),
        pytest.param(torch.bfloat16, [], True, id="bf16_no_ple_autocast"),
        pytest.param(torch.bfloat16, [2], False, id="bf16_ple_no_autocast"),
        pytest.param(torch.float32, [2], True, id="fp32_ple_autocast"),
    ],
)
def test_streams_keep_the_model_dtype_through_every_layer(
    dtype: torch.dtype, ple_layer_ids: list[int], autocast: bool
) -> None:
    torch.manual_seed(0)
    model = _tiny_model(dtype, ple_layer_ids)
    input_ids = torch.randint(2, 64, (2, 12), generator=torch.Generator().manual_seed(3)).cuda()

    with torch.compiler.set_stance("force_eager"), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        output = model(input_ids=input_ids, output_hidden_states=True)

    # Token embeddings, the streams leaving each of the three layers, and the collapsed final state.
    assert len(output.hidden_states) == 5
    assert [hidden_state.dtype for hidden_state in output.hidden_states] == [dtype] * 5
    assert torch.isfinite(output.logits).all()
