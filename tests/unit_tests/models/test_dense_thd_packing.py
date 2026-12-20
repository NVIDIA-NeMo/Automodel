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

"""CPU parity coverage for dense models with packed THD execution."""

from __future__ import annotations

import importlib
import warnings

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers import LlamaConfig, Qwen2Config, Qwen3Config

from nemo_automodel.components.models.common import BackendConfig

MODEL_KINDS = ("llama", "qwen2", "qwen3")


def _create_causal_mask_without_cache_position(
    config: object,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    past_key_values: object,
    position_ids: torch.Tensor | None = None,
) -> None:
    """Model the Transformers 5.12 causal-mask call contract.

    Args:
        config: Model configuration controlling the attention backend.
        inputs_embeds: Hidden states ``[B, S, H]``.
        attention_mask: Optional token mask ``[B, S]``.
        past_key_values: Optional key/value cache.
        position_ids: Optional position IDs ``[B, S]``.
    """
    del config, inputs_embeds, attention_mask, past_key_values, position_ids


class _ReferencePackedAttention(nn.Module):
    """CPU reference for TE's causal variable-length THD attention."""

    def __init__(self, scale: float, attention_dropout: float) -> None:
        super().__init__()
        self.scale = scale
        self.attention_dropout = attention_dropout

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, **kwargs) -> torch.Tensor:
        """Attend independently within each packed document.

        Args:
            query: Packed queries ``[T, Hq, D]``.
            key: Packed keys ``[T, Hkv, D]``.
            value: Packed values ``[T, Hkv, D]``.
            **kwargs: Must contain ``cu_seqlens_q`` shaped ``[N + 1]`` for
                ``N`` packed documents.

        Returns:
            Packed output ``[T, Hq, D]`` in the same document order.
        """
        cu_seqlens = kwargs["cu_seqlens_q"].tolist()
        left_window, right_window = kwargs.get("window_size", (-1, 0))
        outputs = []
        for start, end in zip(cu_seqlens, cu_seqlens[1:]):
            q_doc = query[start:end].transpose(0, 1).unsqueeze(0)
            k_doc = key[start:end].transpose(0, 1).unsqueeze(0)
            v_doc = value[start:end].transpose(0, 1).unsqueeze(0)
            attention_mask = None
            is_causal = True
            if left_window >= 0:
                positions = torch.arange(end - start)
                query_positions = positions[:, None]
                key_positions = positions[None, :]
                attention_mask = (key_positions >= query_positions - left_window) & (
                    key_positions <= query_positions + right_window
                )
                is_causal = False
            output = F.scaled_dot_product_attention(
                q_doc,
                k_doc,
                v_doc,
                attn_mask=attention_mask,
                dropout_p=self.attention_dropout if self.training else 0.0,
                is_causal=is_causal,
                enable_gqa=True,
                scale=self.scale,
            )
            outputs.append(output.squeeze(0).transpose(0, 1))
        return torch.cat(outputs)


def _reference_te_factory(**kwargs):
    attention = _ReferencePackedAttention(kwargs["softmax_scale"], kwargs["attention_dropout"])
    return attention, attention.__call__


def _build_model(
    model_kind: str,
    monkeypatch: pytest.MonkeyPatch,
    *,
    attention_dropout: float = 0.0,
    sliding_window: int | None = None,
) -> nn.Module:
    if model_kind == "llama":
        module = importlib.import_module("nemo_automodel.components.models.llama.model")
        model_cls = module.LlamaForCausalLM
        config = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
            attention_dropout=attention_dropout,
            tie_word_embeddings=False,
        )
    elif model_kind == "qwen2":
        module = importlib.import_module("nemo_automodel.components.models.qwen2.model")
        model_cls = module.Qwen2ForCausalLM
        config = Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
            attention_dropout=attention_dropout,
            tie_word_embeddings=False,
        )
    else:
        module = importlib.import_module("nemo_automodel.components.models.qwen3.model")
        model_cls = module.Qwen3ForCausalLM
        config = Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            max_position_embeddings=32,
            attention_dropout=attention_dropout,
            tie_word_embeddings=False,
        )

    if sliding_window is not None:
        if not hasattr(config, "sliding_window") or not hasattr(config, "layer_types"):
            raise ValueError(f"{model_kind} config does not support sliding attention.")
        config.sliding_window = sliding_window
        config.layer_types = ["sliding_attention"] * config.num_hidden_layers

    monkeypatch.setattr(module, "initialize_attn_module_and_func", _reference_te_factory)
    config._attn_implementation = "sdpa"
    config.use_cache = False
    backend = BackendConfig(attn="te", linear="torch", rms_norm="torch_fp32", rope_fusion=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return model_cls(config, backend=backend).to(torch.float32)


@pytest.mark.parametrize("collated", [False, True], ids=["tokens", "collated"])
@pytest.mark.parametrize("model_kind", MODEL_KINDS)
def test_packed_thd_matches_per_document_logits_and_gradients(model_kind, collated, monkeypatch):
    """Packed THD must preserve document boundaries in forward and backward.

    The decoder takes packed [tokens] input, or the collator's batch of one: [1, tokens] IDs and positions with
    boundaries of shape [1, documents + 1] padded with -1000.
    """
    torch.manual_seed(1234)
    reference_model = _build_model(model_kind, monkeypatch).train()
    packed_model = _build_model(model_kind, monkeypatch).train()
    packed_model.load_state_dict(reference_model.state_dict())

    input_ids = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8])
    position_ids = torch.tensor([0, 1, 2, 0, 1, 2, 3, 4])
    cu_seqlens = torch.tensor([0, 3, 8], dtype=torch.int32)

    reference_logits = torch.cat(
        [
            reference_model(
                input_ids[:3].unsqueeze(0),
                position_ids=position_ids[:3].unsqueeze(0),
                use_cache=False,
            ).logits,
            reference_model(
                input_ids[3:].unsqueeze(0),
                position_ids=position_ids[3:].unsqueeze(0),
                use_cache=False,
            ).logits,
        ],
        dim=1,
    )
    reference_logits.square().sum().backward()

    if collated:
        input_ids, position_ids = input_ids.unsqueeze(0), position_ids.unsqueeze(0)
        cu_seqlens = torch.cat([cu_seqlens, torch.tensor([-1000], dtype=torch.int32)]).unsqueeze(0)
    packed_logits = packed_model(
        input_ids,
        position_ids=position_ids,
        qkv_format="thd",
        cu_seqlens=cu_seqlens,
        max_seqlen=5,
    ).logits
    packed_logits.square().sum().backward()

    torch.testing.assert_close(packed_logits, reference_logits, atol=1e-6, rtol=1e-6)
    reference_grads = dict(reference_model.named_parameters())
    for name, packed_param in packed_model.named_parameters():
        reference_grad = reference_grads[name].grad
        assert reference_grad is not None, name
        assert packed_param.grad is not None, name
        torch.testing.assert_close(packed_param.grad, reference_grad, atol=2e-6, rtol=2e-5)

    assert packed_model.ModelCapabilities().supports_cp is True


@pytest.mark.parametrize("model_kind", MODEL_KINDS)
def test_single_token_thd_preserves_sequence_axis(model_kind, monkeypatch):
    """A one-token packed sequence must retain the THD token dimension."""
    model = _build_model(model_kind, monkeypatch).eval()

    logits = model(
        torch.tensor([1]),
        position_ids=torch.tensor([0]),
        qkv_format="thd",
        cu_seqlens=torch.tensor([0, 1], dtype=torch.int32),
        max_seqlen=torch.tensor(1),
    ).logits

    assert logits.shape == (1, 1, model.config.vocab_size)


@pytest.mark.parametrize("model_kind", MODEL_KINDS)
def test_packed_thd_rejects_non_te_attention(model_kind, monkeypatch):
    """THD must fail before silently treating packed documents as one sequence."""
    model = _build_model(model_kind, monkeypatch).eval()
    for layer in model.model.layers:
        del layer.self_attn.attn_module

    with pytest.raises(ValueError, match="requires backend.attn='te'"):
        model(
            torch.tensor([1, 2, 3, 4]),
            position_ids=torch.tensor([0, 1, 0, 1]),
            qkv_format="thd",
            cu_seqlens=torch.tensor([0, 2, 4], dtype=torch.int32),
            max_seqlen=2,
        )


@pytest.mark.parametrize("model_kind", MODEL_KINDS)
def test_te_attention_preserves_configured_dropout(model_kind, monkeypatch):
    """The THD backend must receive the model's nonzero attention dropout."""
    model = _build_model(model_kind, monkeypatch, attention_dropout=0.25)

    assert model.model.layers[0].self_attn.attn_module.attention_dropout == 0.25


@pytest.mark.parametrize("model_kind", ("qwen2", "qwen3"))
def test_packed_sliding_attention_matches_huggingface_window(model_kind, monkeypatch):
    """Packed THD must use the same inclusive token count as HF sliding attention."""
    torch.manual_seed(1234)
    reference_model = _build_model(model_kind, monkeypatch, sliding_window=3).eval()
    packed_model = _build_model(model_kind, monkeypatch, sliding_window=3).eval()
    packed_model.load_state_dict(reference_model.state_dict())

    input_ids = torch.tensor([1, 2, 3, 4, 5, 6])
    position_ids = torch.arange(input_ids.shape[0])
    reference_logits = reference_model(
        input_ids.unsqueeze(0),
        position_ids=position_ids.unsqueeze(0),
        use_cache=False,
    ).logits
    packed_logits = packed_model(
        input_ids,
        position_ids=position_ids,
        qkv_format="thd",
        cu_seqlens=torch.tensor([0, input_ids.shape[0]], dtype=torch.int32),
        max_seqlen=input_ids.shape[0],
    ).logits

    torch.testing.assert_close(packed_logits, reference_logits, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("model_kind", MODEL_KINDS)
def test_bshd_mask_call_matches_transformers_5_12_signature(model_kind, monkeypatch):
    """Ordinary BSHD forward must not pass the removed cache_position mask argument."""
    module = importlib.import_module(f"nemo_automodel.components.models.{model_kind}.model")
    monkeypatch.setattr(module, "create_causal_mask", _create_causal_mask_without_cache_position)
    model = _build_model(model_kind, monkeypatch).eval()
    input_ids = torch.tensor([[1, 2, 3, 4]])

    logits = model(
        input_ids,
        position_ids=torch.arange(input_ids.shape[1]).unsqueeze(0),
        use_cache=False,
    ).logits

    assert logits.shape == (1, input_ids.shape[1], model.config.vocab_size)


@pytest.mark.cpu_only
@pytest.mark.parametrize("packed", [False, True], ids=["bshd", "thd"])
@torch.no_grad()
def test_qwen3_rotation_preserves_fp32_math_with_bf16_tables(packed: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """FSDP2 can cast the tables at the layer boundary without changing Qwen3's rotation precision."""
    torch.manual_seed(1234)
    attention = _build_model("qwen3", monkeypatch).model.layers[0].self_attn.bfloat16()
    hidden = torch.randn(16, 16, dtype=torch.bfloat16)
    angles = torch.outer(torch.arange(16).float(), torch.tensor([1.0, 0.01])).repeat(1, 2)
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    kwargs = {}
    if packed:
        kwargs = {"qkv_format": "thd", "cu_seqlens": torch.tensor([0, 16], dtype=torch.int32)}
    else:
        hidden, cos, sin = hidden.unsqueeze(0), cos.unsqueeze(0), sin.unsqueeze(0)

    # Hold the coefficient values fixed and vary only their storage dtype.
    expected, _ = attention(hidden, (cos.float(), sin.float()), None, **kwargs)
    actual, _ = attention(hidden, (cos, sin), None, **kwargs)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_relic_packed_documents_are_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """A long conversation must produce its standalone logits and gradients after a masked prefix."""
    from unittest.mock import Mock

    from nemo_automodel._transformers.capabilities import ModelSupports
    from nemo_automodel.components.datasets.llm.packed_sequence import pack_dataset
    from nemo_automodel.components.datasets.utils import packed_sequence_thd_collater
    from nemo_automodel.components.distributed.thd_utils import process_input_for_thd
    from nemo_automodel.components.loss.masked_ce import MaskedCrossEntropy
    from nemo_automodel.components.models.qwen3 import model as qwen3
    from nemo_automodel.components.models.relic_y2k import Y2kSwaForCausalLM

    torch.manual_seed(42)
    monkeypatch.setattr(qwen3, "initialize_attn_module_and_func", _reference_te_factory)
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=["sliding_attention", "full_attention"],
        use_sliding_window=True,
        sliding_window=1024,
        rope_local_base_freq=10_000,
        rope_theta=1_000_000,
        tie_word_embeddings=False,
        use_cache=False,
        attn_implementation="sdpa",
    )
    backend = BackendConfig(attn="te", linear="torch", rms_norm="torch_fp32", rope_fusion=False)
    model = Y2kSwaForCausalLM(config, backend=backend).train()
    support = ModelSupports(model, mesh=Mock(cp_size=8))
    assert support.supports_cp and support.supports_cp_with_sequence_packing
    prefix = [24, 25, 26, 27, 28]
    tokens = torch.arange(1027).remainder(24)
    # Shift within the conversation. Supervise only its response, including queries on both sides of 1024.
    labels = tokens[1:].clone()
    labels[:1000] = -100
    documents = [
        {"input_ids": prefix, "labels": [-100] * len(prefix)},
        {"input_ids": tokens[:-1].tolist(), "labels": labels.tolist()},
    ]
    pack = pack_dataset(documents, split=None, packed_sequence_size=1040, padding_idx=29)[0]
    batch = process_input_for_thd(packed_sequence_thd_collater([pack]))
    packed_labels = batch.pop("labels")
    start, stop = len(prefix), len(prefix) + len(labels)
    assert batch["position_ids"][start:stop].tolist() == list(range(len(labels)))
    assert packed_labels.tolist() == [-100] * start + labels.tolist() + [-100] * (1040 - stop)

    standalone = model(tokens[:-1].unsqueeze(0)).logits[0]
    expected = F.cross_entropy(standalone, labels)
    expected.backward()
    gradients = {name: param.grad.clone() for name, param in model.named_parameters()}
    model.zero_grad(set_to_none=True)

    packed = model(**batch).logits[0]
    torch.testing.assert_close(packed[start:stop], standalone, rtol=0, atol=1e-5)
    loss = MaskedCrossEntropy()(packed, packed_labels, num_label_tokens=int((labels != -100).sum()))
    torch.testing.assert_close(loss, expected)
    loss.backward()
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, gradients[name], rtol=0, atol=1e-5, msg=name)
    # These untied embedding rows occur only in the prefix and padding.
    assert torch.count_nonzero(model.model.embed_tokens.weight.grad[24:]) == 0

    with torch.no_grad():
        batch["input_ids"][:start] = 30
        batch["input_ids"][stop:] = 31
        changed = model(**batch).logits[0]
    torch.testing.assert_close(changed[start:stop], packed[start:stop], rtol=0, atol=0)
