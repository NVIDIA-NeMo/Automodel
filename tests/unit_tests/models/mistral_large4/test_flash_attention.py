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

import copy
import importlib.util
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from nemo_automodel.components.attention.fa4 import VarlenSegments
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.mistral_large4 import attention, vision
from nemo_automodel.components.models.mistral_large4.attention import MistralLarge4Attention, SequenceLayout
from nemo_automodel.components.models.mistral_large4.model import MistralLarge4ForCausalLM
from nemo_automodel.components.models.mistral_large4.rope_utils import MistralLarge4Rotary
from nemo_automodel.components.models.mistral_large4.vision import MistralLarge4VisionConfig, MistralLarge4VisionEncoder
from nemo_automodel.components.moe.parallelizer import checkpoint_moe_block, router_save_checkpoint_policy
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
# Images of 160, 24 and 128 patches: segment edges fall inside the kernels' 128-token tiles.
IMAGE_SIZES = [(32, 20), (8, 12), (16, 32)]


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


def varlen_oracle(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    segments: VarlenSegments,
    *,
    scale: float,
    causal: bool,
) -> torch.Tensor:
    """CPU stand-in for the FlashAttention varlen kernels: SDPA within each segment, causal from the bottom right."""
    output = query.new_zeros((query.shape[0], query.shape[1], value.shape[-1]))
    q_bounds, k_bounds = segments.cu_seqlens_q.tolist(), segments.cu_seqlens_k.tolist()
    for q_start, q_end, k_start, k_end in zip(q_bounds, q_bounds[1:], k_bounds, k_bounds[1:]):
        if q_end > q_start:
            rows = torch.arange(q_end - q_start)[:, None] + (k_end - k_start) - (q_end - q_start)
            allowed = torch.arange(k_end - k_start)[None, :] <= rows
            output[q_start:q_end] = F.scaled_dot_product_attention(
                query[q_start:q_end].transpose(0, 1),
                key[k_start:k_end].transpose(0, 1),
                value[k_start:k_end].transpose(0, 1),
                attn_mask=allowed if causal else None,
                scale=scale,
            ).transpose(0, 1)
    return output


def test_valid_token_layout_lists_valid_keys_and_queries() -> None:
    documents = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2])
    valid = torch.tensor([1, 1, 0, 1, 1, 0, 1, 0], dtype=torch.bool)
    layout = SequenceLayout.from_tokens(torch.zeros(8, dtype=torch.long), documents, valid, None, index_topk=2)
    assert layout.dense_selection
    assert layout.valid_tokens.keys.tolist() == [0, 1, 3, 4, 6]
    assert layout.valid_tokens.queries.tolist() == [0, 1, 3, 4, 6]
    segments = layout.valid_tokens.segments
    assert segments.cu_seqlens_q.tolist() == segments.cu_seqlens_k.tolist() == [0, 2, 4, 5]
    assert (segments.max_seqlen_q, segments.max_seqlen_k) == (2, 2)


@pytest.mark.parametrize(
    "batch",
    [
        pytest.param(dict(attention_mask=[[1] * 9 + [0] * 7, [0] * 5 + [1] * 11]), id="bshd-padding"),
        pytest.param(dict(attention_mask=[[1] * 6 + [0] * 2 + [2] * 5 + [0] * 3, [1] * 16]), id="bshd-documents"),
    ],
)
def test_flash_path_runs_valid_tokens_and_matches_sdpa(monkeypatch: pytest.MonkeyPatch, batch: dict) -> None:
    monkeypatch.setattr(attention, "varlen_fa4_attention", varlen_oracle)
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


def test_padded_flash_projections_process_only_valid_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(attention, "varlen_fa4_attention", varlen_oracle)
    config = flash_config(16)
    module = MistralLarge4Attention(config, replace(BackendConfig(), attn="fa4"), layer_idx=0, dtype=torch.bfloat16)
    positions = torch.arange(16)
    valid = positions < 5
    layout = SequenceLayout.from_tokens(positions, torch.zeros_like(positions), valid, None, index_topk=16)
    rows = []
    for projection in (module.q_proj, module.kv_b_proj, module.o_proj):
        projection.register_forward_pre_hook(lambda _, args: rows.append(args[0].shape[0]))
    x = torch.randn(16, config.hidden_size, dtype=torch.bfloat16)
    out, (latent, rotary), _ = module(x, MistralLarge4Rotary(config)(positions), layout, None, None)
    assert rows == [5, 5, 5]
    assert latent.shape[0] == rotary.shape[0] == 16
    assert torch.count_nonzero(out[~valid]) == 0


def test_flash_path_recomputes_interleaved_microbatches_under_selective_checkpointing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Pipeline schedules run later forwards before earlier backwards. Selective checkpointing then
    # requires each block's recompute to run exactly the operations of its own forward.
    monkeypatch.setattr(attention, "varlen_fa4_attention", varlen_oracle)
    _, flash = build_pair("fa4", index_topk=16)
    checkpointed = copy.deepcopy(flash)
    policy = router_save_checkpoint_policy(flash.config.hidden_size, flash.config.n_routed_experts)
    for name, block in list(checkpointed.model.layers.named_children()):
        checkpointed.model.layers.register_module(name, checkpoint_moe_block(block, router_policy=policy))
    ids = torch.randint(flash.config.vocab_size, (2, 16), generator=torch.Generator().manual_seed(8))
    mask = (torch.arange(16) < torch.tensor([[11], [7]])).long()
    for model in (flash, checkpointed):
        losses = [model(ids[i : i + 1], attention_mask=mask[i : i + 1]).logits.float().sum() for i in range(2)]
        for loss in losses:
            loss.backward()
    gradients = {
        name.replace("._checkpoint_wrapped_module", ""): parameter.grad
        for name, parameter in checkpointed.named_parameters()
    }
    for name, parameter in flash.named_parameters():
        if parameter.grad is not None:
            torch.testing.assert_close(gradients[name], parameter.grad, rtol=0, atol=0, msg=name)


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


def vision_pair(backend: str, dtype: torch.dtype) -> tuple[MistralLarge4VisionEncoder, MistralLarge4VisionEncoder]:
    """Build SDPA and FlashAttention vision encoders with identical weights and the released head dim of 128."""
    config = MistralLarge4VisionConfig(
        hidden_size=256, intermediate_size=384, num_hidden_layers=2, num_attention_heads=2, patch_size=2, image_size=32
    )
    torch.manual_seed(0)
    sdpa = config.build(backend=replace(BackendConfig(), attn="sdpa"), dtype=dtype)
    flash = config.build(backend=replace(BackendConfig(), attn=backend), dtype=dtype)
    flash.load_state_dict(sdpa.state_dict())
    return sdpa, flash


def vision_images(device: str = "cpu") -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(9)
    return [torch.randn(3, height, width, generator=generator).to(device) for height, width in IMAGE_SIZES]


@pytest.mark.parametrize("backend", ["fa3", "fa4"])
def test_vision_flash_path_attends_within_each_image(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    sdpa, flash = vision_pair(backend, torch.float32)
    images = vision_images()
    expected = sdpa(images)
    # The oracle runs SDPA per segment with no mask; misplaced segments or a causal mask would differ by O(1).
    monkeypatch.setattr(vision, f"varlen_{backend}_attention", varlen_oracle)
    monkeypatch.setattr(vision, "_masked_image_attention", None)
    for actual, reference in zip(flash(images), expected, strict=True):
        torch.testing.assert_close(actual, reference)


@pytest.mark.parametrize("backend", BACKENDS)
def test_vision_flash_matches_sdpa_outputs_and_gradients(backend: str) -> None:
    sdpa, flash = (encoder.cuda() for encoder in vision_pair(backend, torch.bfloat16))
    images = vision_images("cuda")
    outputs = {}
    for name, encoder in (("sdpa", sdpa), ("flash", flash)):
        outputs[name] = torch.cat(encoder(images))
        upstream = torch.randn(outputs[name].shape, generator=torch.Generator().manual_seed(10)).cuda()
        (outputs[name].float() * upstream).sum().backward()
    assert relative_l2(outputs["flash"], outputs["sdpa"]) < 1e-2
    flash_parameters = dict(flash.named_parameters())
    for name, parameter in sdpa.named_parameters():
        assert relative_l2(flash_parameters[name].grad, parameter.grad) < 2e-2, name
