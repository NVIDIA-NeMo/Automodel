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

"""FlashAttention 3/4 document-causal attention against the masked-SDPA path."""

import importlib.util
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.mistral_large4 import attention
from nemo_automodel.components.models.mistral_large4.attention import MistralLarge4Attention, SequenceLayout
from nemo_automodel.components.models.mistral_large4.model import MistralLarge4ForCausalLM
from nemo_automodel.components.models.mistral_large4.rope_utils import MistralLarge4Rotary
from tests.unit_tests.models.mistral_large4.math_reference import tiny_config


def _flash_available(backend: str) -> bool:
    """FA3 needs its Hopper build on SM90; FA4 needs flash_attn.cute on SM90 or SM100."""
    if not torch.cuda.is_available():
        return False
    supported = (9,) if backend == "fa3" else (9, 10)
    module = "flash_attn_interface" if backend == "fa3" else "flash_attn.cute.interface"
    try:
        return torch.cuda.get_device_capability()[0] in supported and importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


BACKENDS = [
    pytest.param(name, marks=pytest.mark.skipif(not _flash_available(name), reason=f"requires {name} on its GPUs"))
    for name in ("fa3", "fa4")
]
# Packed documents of 37, 64 and 27 tokens.
CU_SEQLENS = torch.tensor([0, 37, 101, 128])


def flash_config(index_topk: int):
    return tiny_config(
        dtype="bfloat16",
        hidden_size=128,
        kv_lora_rank=32,
        qk_nope_head_dim=64,
        qk_rope_head_dim=64,
        v_head_dim=128,
        index_head_dim=64,
        index_topk=index_topk,
    )


def build_pair(backend: str, *, index_topk: int) -> tuple[MistralLarge4ForCausalLM, MistralLarge4ForCausalLM]:
    """Build BF16 SDPA and FlashAttention models with identical weights and the released 64+64/128 head dims."""
    torch.manual_seed(0)
    sdpa = MistralLarge4ForCausalLM(flash_config(index_topk))
    sdpa.initialize_weights()
    with torch.no_grad():
        sdpa.model.rotary_emb.alpha.copy_(torch.linspace(-0.07, 0.03, 32))
    flash = MistralLarge4ForCausalLM(flash_config(index_topk), replace(sdpa.backend, attn=backend))
    flash.load_state_dict(sdpa.state_dict())
    return sdpa, flash


def document_causal_oracle(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    q_doc_ids: torch.Tensor,
    kv_doc_ids: torch.Tensor,
    q_global_start: int,
    scale: float,
) -> torch.Tensor:
    """CPU stand-in for the FlashAttention entry point: masked SDPA over the same pattern."""
    queries = torch.arange(query.shape[2]) + q_global_start
    allowed = (
        (q_doc_ids[0, :, None] == kv_doc_ids[0, None, :])
        & (torch.arange(key.shape[2])[None, :] <= queries[:, None])
        & (q_doc_ids[0, :, None] > 0)
    )
    return F.scaled_dot_product_attention(query, key, value, attn_mask=allowed[None, None], scale=scale)


def test_valid_token_layout_lists_valid_keys_and_queries() -> None:
    documents = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2])
    valid = torch.tensor([1, 1, 0, 1, 1, 0, 1, 0], dtype=torch.bool)
    layout = SequenceLayout.from_tokens(torch.zeros(8, dtype=torch.long), documents, valid, None, index_topk=2)
    assert layout.dense_selection
    assert layout.valid_tokens.keys.tolist() == [0, 1, 3, 4, 6]
    assert layout.valid_tokens.queries.tolist() == [0, 1, 3, 4, 6]
    assert layout.valid_tokens.documents.tolist() == [[1, 1, 2, 2, 3]]
    assert layout.valid_tokens.query_start == 0


@pytest.mark.parametrize(
    "batch",
    [
        pytest.param(dict(attention_mask=[[1] * 9 + [0] * 7, [0] * 5 + [1] * 11]), id="bshd-padding"),
        pytest.param(dict(attention_mask=[[1] * 6 + [0] * 2 + [2] * 5 + [0] * 3, [1] * 16]), id="bshd-documents"),
    ],
)
def test_flash_path_runs_valid_tokens_and_matches_sdpa(monkeypatch: pytest.MonkeyPatch, batch: dict) -> None:
    monkeypatch.setattr(attention, "document_causal_fa4_attention", document_causal_oracle)
    sdpa, flash = build_pair("fa4", index_topk=16)
    ids = torch.randint(sdpa.config.vocab_size, (2, 16), generator=torch.Generator().manual_seed(6))
    mask = torch.tensor(batch["attention_mask"])
    upstream = torch.randn(2, 16, sdpa.config.vocab_size, generator=torch.Generator().manual_seed(7))
    logits = {}
    for name, model in (("sdpa", sdpa), ("flash", flash)):
        logits[name] = model(ids, attention_mask=mask).logits
        (logits[name] * upstream * mask[..., None].bool()).sum().backward()
    keep = mask.bool()
    torch.testing.assert_close(logits["flash"][keep], logits["sdpa"][keep], atol=2e-2, rtol=2e-2)
    # BF16 rounding differs between the two key sets; misplaced tokens would differ by O(1).
    flash_parameters = dict(flash.named_parameters())
    names = [name for name, parameter in sdpa.named_parameters() if parameter.grad is not None]
    expected = torch.cat([sdpa.get_parameter(name).grad.flatten().float() for name in names])
    actual = torch.cat([flash_parameters[name].grad.flatten().float() for name in names])
    assert relative_l2(actual, expected) < 1e-2


def test_flash_path_without_valid_queries_keeps_gradient_paths() -> None:
    config = flash_config(16)
    module = MistralLarge4Attention(config, replace(BackendConfig(), attn="fa4"), layer_idx=0, dtype=torch.bfloat16)
    positions = torch.zeros(4, dtype=torch.long)
    layout = SequenceLayout.from_tokens(positions, positions, torch.zeros(4, dtype=torch.bool), None, index_topk=16)
    x = torch.randn(4, config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    out, _, _ = module(x, MistralLarge4Rotary(config)(positions), layout, None, None)
    out.float().sum().backward()
    assert not out.any()
    for name in ("q_proj.weight", "kv_a_proj_with_mqa.weight", "kv_b_proj.weight"):
        assert module.get_parameter(name).grad is not None, name


def model_pair(backend: str, *, index_topk: int) -> tuple[MistralLarge4ForCausalLM, MistralLarge4ForCausalLM]:
    """Build the pair of :func:`build_pair` on the GPU."""
    sdpa, flash = build_pair(backend, index_topk=index_topk)
    return sdpa.cuda(), flash.cuda()


def relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.double() - expected.double()).norm() / expected.double().norm().clamp_min(1e-12))


@pytest.mark.parametrize("backend", BACKENDS)
def test_dense_documents_match_sdpa_outputs_and_gradients(backend: str) -> None:
    sdpa, flash = model_pair(backend, index_topk=64)
    ids = torch.randint(sdpa.config.vocab_size, (1, 128), generator=torch.Generator().manual_seed(1)).cuda()
    upstream = torch.randn(1, 128, sdpa.config.vocab_size, generator=torch.Generator().manual_seed(2)).cuda()
    logits = {}
    for name, model in (("sdpa", sdpa), ("flash", flash)):
        logits[name] = model(ids, qkv_format="thd", cu_seqlens=CU_SEQLENS.cuda()).logits
        (logits[name] * upstream).sum().backward()
    assert relative_l2(logits["flash"], logits["sdpa"]) < 1e-2
    flash_parameters = dict(flash.named_parameters())
    for name, parameter in sdpa.named_parameters():
        if parameter.grad is not None:
            assert relative_l2(flash_parameters[name].grad, parameter.grad) < 2e-2, name


@pytest.mark.parametrize("backend", BACKENDS)
def test_padded_rows_match_sdpa(backend: str) -> None:
    sdpa, flash = model_pair(backend, index_topk=64)
    ids = torch.randint(sdpa.config.vocab_size, (2, 48), generator=torch.Generator().manual_seed(3)).cuda()
    mask = torch.ones_like(ids)
    mask[0, 40:] = 0
    with torch.no_grad():
        expected = sdpa(ids, attention_mask=mask).logits
        actual = flash(ids, attention_mask=mask).logits
    keep = mask.bool()
    assert relative_l2(actual[keep], expected[keep]) < 1e-2


@pytest.mark.parametrize("backend", BACKENDS)
def test_documents_beyond_the_selection_budget_use_the_exact_sdpa_path(backend: str) -> None:
    # The 64-token document exceeds index_topk=32, so DSA selects a subset and no flash kernel runs.
    sdpa, flash = model_pair(backend, index_topk=32)
    ids = torch.randint(sdpa.config.vocab_size, (1, 128), generator=torch.Generator().manual_seed(4)).cuda()
    with torch.no_grad():
        expected = sdpa(ids, qkv_format="thd", cu_seqlens=CU_SEQLENS.cuda()).logits
        actual = flash(ids, qkv_format="thd", cu_seqlens=CU_SEQLENS.cuda()).logits
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("backend", BACKENDS)
def test_padding_inside_a_document_uses_the_exact_sdpa_path(backend: str) -> None:
    # Padding splits row 0's document into two runs, which varlen segments cannot join, so no flash kernel runs.
    sdpa, flash = model_pair(backend, index_topk=64)
    ids = torch.randint(sdpa.config.vocab_size, (2, 48), generator=torch.Generator().manual_seed(5)).cuda()
    mask = torch.ones_like(ids)
    mask[0, 20:24] = 0
    with torch.no_grad():
        expected = sdpa(ids, attention_mask=mask).logits
        actual = flash(ids, attention_mask=mask).logits
    keep = mask.bool()
    assert torch.equal(actual[keep], expected[keep])
