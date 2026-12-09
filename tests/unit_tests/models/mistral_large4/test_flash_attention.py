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

from nemo_automodel.components.models.mistral_large4.model import MistralLarge4ForCausalLM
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


def model_pair(backend: str, *, index_topk: int) -> tuple[MistralLarge4ForCausalLM, MistralLarge4ForCausalLM]:
    """Build BF16 SDPA and FlashAttention models with identical weights and the released 64+64/128 head dims."""
    config = tiny_config(
        dtype="bfloat16",
        hidden_size=128,
        kv_lora_rank=32,
        qk_nope_head_dim=64,
        qk_rope_head_dim=64,
        v_head_dim=128,
        index_head_dim=64,
        index_topk=index_topk,
    )
    torch.manual_seed(0)
    sdpa = MistralLarge4ForCausalLM(config)
    sdpa.initialize_weights()
    with torch.no_grad():
        sdpa.model.rotary_emb.alpha.copy_(torch.linspace(-0.07, 0.03, 32))
    flash = MistralLarge4ForCausalLM(config, replace(sdpa.backend, attn=backend))
    flash.load_state_dict(sdpa.state_dict())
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
