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

"""FlashAttention 4 document-causal attention against the masked-SDPA path."""

import copy
import functools
import importlib.util
import itertools
import warnings
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.nn import functional as F

from nemo_automodel.components.attention import utils as attention_utils
from nemo_automodel.components.attention.fa4 import _varlen_segments
from nemo_automodel.components.attention.utils import initialize_attn_module_and_func
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.mistral_large4 import attention, vision
from nemo_automodel.components.models.mistral_large4.attention import (
    MistralLarge4Attention,
    SequenceLayout,
    ValidTokens,
)
from nemo_automodel.components.models.mistral_large4.model import MistralLarge4ForCausalLM
from nemo_automodel.components.models.mistral_large4.rope_utils import MistralLarge4Rotary
from nemo_automodel.components.models.mistral_large4.vision import MistralLarge4VisionConfig, MistralLarge4VisionEncoder
from nemo_automodel.components.moe.parallelizer import checkpoint_moe_block, router_save_checkpoint_policy
from tests.unit_tests.models.mistral_large4.math_reference import tiny_config


def _fa4_installed() -> bool:
    try:
        return importlib.util.find_spec("flash_attn.cute") is not None
    except ModuleNotFoundError:
        return False


# FlashAttention 4 runs on SM90 and SM100.
FA4 = pytest.mark.skipif(
    not (_fa4_installed() and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (9, 10)),
    reason="requires FlashAttention 4 on its GPUs",
)
CPU = torch.device("cpu")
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


def build_pair(index_topk: int) -> tuple[MistralLarge4ForCausalLM, MistralLarge4ForCausalLM]:
    """Build BF16 SDPA and FlashAttention models with identical weights and the released 64+64/128 head dims."""
    torch.manual_seed(0)
    sdpa = MistralLarge4ForCausalLM(flash_config(index_topk))
    sdpa.initialize_weights()
    with torch.no_grad():
        sdpa.model.rotary_emb.alpha.copy_(torch.linspace(-0.07, 0.03, 32))
    flash = MistralLarge4ForCausalLM(flash_config(index_topk), replace(sdpa.backend, attn="fa4"))
    flash.load_state_dict(sdpa.state_dict())
    return sdpa, flash


def varlen_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    causal: bool,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    cu_seqlens_kv: torch.Tensor | None = None,
    max_seqlen_kv: int | None = None,
) -> torch.Tensor:
    """Compute segment-wise SDPA with bottom-right causality and check the segment maxima.

    Args:
        q: Query tensor [query_tokens, heads, qk_head_dim].
        k: Key tensor [key_tokens, heads, qk_head_dim].
        v: Value tensor [key_tokens, heads, value_head_dim].
        scale: Query-key score scale.
        causal: Apply bottom-right causal masking within each segment.
        cu_seqlens_q: Cumulative query offsets [segments + 1].
        max_seqlen_q: Maximum query segment length.
        cu_seqlens_kv: Optional cumulative key/value offsets [segments + 1].
        max_seqlen_kv: Optional maximum key/value segment length.

    Returns:
        Attention output [query_tokens, heads, value_head_dim].
    """
    q_bounds = cu_seqlens_q.tolist()
    k_bounds = q_bounds if cu_seqlens_kv is None else cu_seqlens_kv.tolist()
    assert max_seqlen_q == max((end - start for start, end in itertools.pairwise(q_bounds)), default=0)
    if max_seqlen_kv is not None:
        assert max_seqlen_kv == max((end - start for start, end in itertools.pairwise(k_bounds)), default=0)
    output = q.new_zeros((q.shape[0], q.shape[1], v.shape[-1]))
    for q_start, q_end, k_start, k_end in zip(q_bounds, q_bounds[1:], k_bounds, k_bounds[1:]):
        if q_end > q_start:
            rows = torch.arange(q_end - q_start, device=q.device)[:, None] + (k_end - k_start) - (q_end - q_start)
            allowed = torch.arange(k_end - k_start, device=q.device)[None, :] <= rows
            output[q_start:q_end] = F.scaled_dot_product_attention(
                q[q_start:q_end].transpose(0, 1),
                k[k_start:k_end].transpose(0, 1),
                v[k_start:k_end].transpose(0, 1),
                attn_mask=allowed if causal else None,
                scale=scale,
            ).transpose(0, 1)
    return output


@pytest.fixture
def oracle_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the models take the oracle from the shared kernel factory, so their flash path runs without FA4."""

    def factory(attn_impl: str, heads: int, qk_channels: int, v_channels: int, softmax_scale: float):
        assert attn_impl == "fa4"
        return None, functools.partial(varlen_oracle, scale=softmax_scale)

    for module in (attention, vision):
        monkeypatch.setattr(module, "initialize_attn_module_and_func", factory)


def packed_documents(generator: torch.Generator, tokens: int, *, longest: int) -> torch.Tensor:
    """Return int64 [tokens] 1-based document IDs in contiguous runs, with stretches of padding (0) between some."""
    pieces, document = [], 0
    while sum(piece.numel() for piece in pieces) < tokens:
        document += 1
        pieces.append(torch.full((int(torch.randint(1, longest + 1, (), generator=generator)),), document))
        pieces.append(torch.zeros(int(torch.randint(0, 3, (), generator=generator)), dtype=torch.long))
    return torch.cat(pieces)[:tokens]


def synchronizing_sites(function) -> list[str]:
    """List the source file of every call PyTorch reports as waiting for the GPU while ``function`` runs."""
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("warn")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            function()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    return [warning.filename for warning in caught if "synchronizing CUDA operation" in str(warning.message)]


def synchronizing_calls(function) -> int:
    """Count the calls PyTorch reports as waiting for the GPU while ``function`` runs."""
    return len(synchronizing_sites(function))


def test_valid_token_layout_lists_valid_keys_and_queries() -> None:
    documents = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2])
    valid = torch.tensor([1, 1, 0, 1, 1, 0, 1, 0], dtype=torch.bool)
    layout = SequenceLayout.from_tokens(torch.zeros(8, dtype=torch.long), documents, valid, None, index_topk=2)
    assert layout.dense_selection
    tokens = layout.valid_tokens
    assert tokens.keys.tolist() == tokens.queries.tolist() == [0, 1, 3, 4, 6]
    assert tokens.cu_seqlens_q.dtype == tokens.cu_seqlens_k.dtype == torch.int32
    assert tokens.cu_seqlens_q.tolist() == tokens.cu_seqlens_k.tolist() == [0, 2, 4, 5]
    assert (tokens.max_seqlen_q, tokens.max_seqlen_k) == (2, 2)


def test_segments_match_the_document_causal_layout_on_every_shard() -> None:
    generator = torch.Generator().manual_seed(11)
    for _ in range(40):
        documents, shard = packed_documents(generator, 96, longest=11), 32
        valid = documents > 0
        for start in range(0, 96, shard):
            tokens = ValidTokens.from_documents(documents, start=start, count=shard, index_topk=16, device=CPU)
            query_start, query_count = int(valid[:start].sum()), int(valid[start : start + shard].sum())
            q_lengths, k_lengths = _varlen_segments(documents[valid][None], query_count, query_start)
            assert tokens.keys.tolist() == valid.nonzero().flatten().tolist()
            assert tokens.queries.tolist() == valid[start : start + shard].nonzero().flatten().tolist()
            assert tokens.cu_seqlens_q.tolist() == [0, *itertools.accumulate(q_lengths)]
            assert tokens.cu_seqlens_k.tolist() == [0, *itertools.accumulate(k_lengths)]
            assert (tokens.max_seqlen_q, tokens.max_seqlen_k) == (max(q_lengths, default=0), max(k_lengths, default=0))


@pytest.mark.parametrize(
    "documents",
    [
        pytest.param([1, 1, 1, 2], id="longer-than-the-budget"),
        pytest.param([1, 1, 0, 1], id="split-by-padding"),
        pytest.param([1, 2, 1, 0], id="split-by-a-document"),
    ],
)
def test_selection_that_is_not_dense_has_no_valid_token_layout(documents: list[int]) -> None:
    assert ValidTokens.from_documents(torch.tensor(documents), start=0, count=4, index_topk=2, device=CPU) is None


def test_document_ids_need_not_be_small_or_consecutive() -> None:
    tokens = ValidTokens.from_documents(
        torch.tensor([10**12, 10**12, 0, 7]), start=0, count=4, index_topk=2, device=CPU
    )
    assert tokens.cu_seqlens_k.tolist() == [0, 2, 3]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_layout_from_a_host_copy_does_not_wait_for_the_gpu() -> None:
    host = packed_documents(torch.Generator().manual_seed(12), 4096, longest=11)
    ids, valid = (host - 1).clamp_min(0).cuda(), (host > 0).cuda()
    positions = torch.zeros(4096, dtype=torch.long, device="cuda")
    for index_topk in (16, 4):
        layouts = {}
        # Without a host copy the dense decision reads the device once.
        for reads, copy in ((1, None), (0, host[None])):
            build = functools.partial(
                SequenceLayout.from_tokens, positions, ids, valid, None, index_topk=index_topk, host_documents=copy
            )
            assert synchronizing_calls(lambda: layouts.update({reads: build()})) == reads
        assert layouts[0].dense_selection == layouts[1].dense_selection == (index_topk == 16)
        if index_topk == 16:
            for name in ("keys", "queries", "cu_seqlens_q", "cu_seqlens_k"):
                actual = getattr(layouts[0].valid_tokens, name)
                assert actual.device.type == "cuda"
                torch.testing.assert_close(actual, getattr(layouts[1].valid_tokens, name))


def test_host_copy_must_match_the_device_documents() -> None:
    ids, valid = torch.tensor([0, 0, 1, 1]), torch.ones(4, dtype=torch.bool)
    with pytest.raises(RuntimeError):
        SequenceLayout.from_tokens(
            torch.zeros(4, dtype=torch.long),
            ids,
            valid,
            None,
            index_topk=4,
            host_documents=torch.tensor([[1, 1, 1, 2]]),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_vision_layout_does_not_wait_for_the_gpu(oracle_kernel: None) -> None:
    _, flash = vision_pair(torch.bfloat16)
    assert synchronizing_calls(lambda: flash._image_attention([160, 24, 128], torch.device("cuda"))) == 0


@pytest.mark.parametrize("backend", ["oracle", pytest.param("fa4", marks=FA4)])
def test_flash_segments_attend_within_documents_on_every_shard(backend: str) -> None:
    device, heads, dim = ("cpu" if backend == "oracle" else "cuda"), 2, 64
    kernel = functools.partial(varlen_oracle, scale=dim**-0.5)
    if backend == "fa4":
        _, kernel = initialize_attn_module_and_func(backend, heads, dim, dim, dim**-0.5)
    generator = torch.Generator().manual_seed(13)
    # Three shards of 256 tokens: documents cross the shard cuts and the kernels' 128-token tiles.
    documents = packed_documents(generator, 768, longest=200)
    valid = documents > 0
    owner, count = documents[valid], int(valid.sum())
    q, k, v = (torch.randn(count, heads, dim, generator=generator).to(device, torch.bfloat16) for _ in range(3))
    order = torch.arange(count)
    allowed = (owner[:, None] == owner[None, :]) & (order[None, :] <= order[:, None])
    expected = F.scaled_dot_product_attention(
        q.transpose(0, 1).float(),
        k.transpose(0, 1).float(),
        v.transpose(0, 1).float(),
        attn_mask=allowed.to(device),
        scale=dim**-0.5,
    ).transpose(0, 1)
    for start in range(0, 768, 256):
        tokens = ValidTokens.from_documents(
            documents, start=start, count=256, index_topk=200, device=torch.device(device)
        )
        local = slice(int(valid[:start].sum()), int(valid[: start + 256].sum()))
        actual = kernel(
            q[local],
            k,
            v,
            causal=True,
            cu_seqlens_q=tokens.cu_seqlens_q,
            cu_seqlens_kv=tokens.cu_seqlens_k,
            max_seqlen_q=tokens.max_seqlen_q,
            max_seqlen_kv=tokens.max_seqlen_k,
        )
        assert relative_l2(actual, expected[local]) < 1e-2


@pytest.mark.parametrize(
    "batch",
    [
        pytest.param(dict(attention_mask=[[1] * 9 + [0] * 7, [0] * 5 + [1] * 11]), id="bshd-padding"),
        pytest.param(dict(attention_mask=[[1] * 6 + [0] * 2 + [2] * 5 + [0] * 3, [1] * 16]), id="bshd-documents"),
    ],
)
def test_flash_path_runs_valid_tokens_and_matches_sdpa(oracle_kernel: None, batch: dict) -> None:
    sdpa, flash = build_pair(16)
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


def test_padded_flash_projections_process_only_valid_tokens(oracle_kernel: None) -> None:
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


def test_flash_path_recomputes_interleaved_microbatches_under_selective_checkpointing(oracle_kernel: None) -> None:
    # Pipeline schedules run later forwards before earlier backwards. Selective checkpointing then
    # requires each block's recompute to run exactly the operations of its own forward.
    _, flash = build_pair(16)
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


@pytest.mark.skipif(not _fa4_installed(), reason="requires FlashAttention 4")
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


def _check_flash_cp(rank: int, rendezvous: str) -> None:
    """Exercise real CP collectives with only the external FA4 kernel substituted."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:

        def run_kernel(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            *,
            softmax_scale: float,
            causal: bool,
            cu_seqlens_q: torch.Tensor,
            cu_seqlens_k: torch.Tensor,
            max_seqlen_q: int | None = None,
            max_seqlen_k: int | None = None,
            **kernel_options: object,
        ) -> tuple[torch.Tensor, None]:
            """Run varlen_oracle with Q/K/V and boundary tensor layouts documented there."""
            assert q.shape[0] > 0  # The real wrapper owns the zero-query backward path.
            assert max_seqlen_q is not None
            return varlen_oracle(
                q,
                k,
                v,
                scale=softmax_scale,
                causal=causal,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_seqlen_q,
                cu_seqlens_kv=cu_seqlens_k,
                max_seqlen_kv=max_seqlen_k,
            ), None

        original_import = attention_utils.safe_import
        kernel = SimpleNamespace(flash_attn_func=None, flash_attn_varlen_func=run_kernel)

        def import_kernel(name, *args, **kwargs):
            return (True, kernel) if name == "flash_attn.cute" else original_import(name, *args, **kwargs)

        with patch.object(attention_utils, "safe_import", import_kernel):
            reference, flash = build_pair(16)
        flash.cp_mesh = init_device_mesh("cpu", (2,))
        local = slice(4 * rank, 4 * (rank + 1))
        x = torch.randn(1, 8, reference.config.hidden_size, dtype=torch.bfloat16)
        upstream = torch.randn(1, 8, reference.config.vocab_size)
        for count in (7, 4):  # A document spans both ranks, or rank 1 has no valid queries.
            valid = torch.arange(8)[None] < count
            positions = (valid.long().cumsum(1) - 1).clamp_min(0)
            full_input = x.clone().requires_grad_()
            local_input = x[:, local].clone().requires_grad_()
            expected = reference(inputs_embeds=full_input, position_ids=positions, padding_mask=~valid).logits
            actual = flash(
                inputs_embeds=local_input, position_ids=positions[:, local], padding_mask=~valid[:, local]
            ).logits
            keep = valid[:, local]
            torch.testing.assert_close(actual[keep], expected[:, local][keep], rtol=2e-2, atol=1.5e-2)
            (actual * upstream[:, local] * keep[..., None]).sum().backward()
            (expected * upstream * valid[..., None]).sum().backward()
            assert relative_l2(local_input.grad, full_input.grad[:, local]) < 2.5e-2
            for name, param in flash.named_parameters():
                if param.requires_grad:
                    expected_grad = reference.get_parameter(name).grad
                    grad = torch.zeros_like(param, dtype=torch.float32) if param.grad is None else param.grad.float()
                    dist.all_reduce(grad)
                    if expected_grad is None:
                        assert not grad.any(), name
                    else:
                        peak = expected_grad.abs().max().item()
                        torch.testing.assert_close(grad, expected_grad.float(), rtol=0, atol=peak * 0.04, msg=name)
            reference.zero_grad(set_to_none=True)
            flash.zero_grad(set_to_none=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.timeout(120)
def test_flash_cp_preserves_remote_key_gradients_and_empty_query_ranks(tmp_path: Path) -> None:
    mp.spawn(_check_flash_cp, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True)


def model_pair(index_topk: int) -> tuple[MistralLarge4ForCausalLM, MistralLarge4ForCausalLM]:
    """Build the pair of :func:`build_pair` on the GPU."""
    sdpa, flash = build_pair(index_topk)
    return sdpa.cuda(), flash.cuda()


def relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.double() - expected.double()).norm() / expected.double().norm().clamp_min(1e-12))


@FA4
def test_dense_documents_match_sdpa_outputs_and_gradients() -> None:
    sdpa, flash = model_pair(64)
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


@FA4
def test_padded_rows_match_sdpa() -> None:
    sdpa, flash = model_pair(64)
    ids = torch.randint(sdpa.config.vocab_size, (2, 48), generator=torch.Generator().manual_seed(3)).cuda()
    mask = torch.ones_like(ids)
    mask[0, 40:] = 0
    with torch.no_grad():
        expected = sdpa(ids, attention_mask=mask).logits
        actual = flash(ids, attention_mask=mask).logits
    keep = mask.bool()
    assert relative_l2(actual[keep], expected[keep]) < 1e-2


@FA4
def test_documents_beyond_the_selection_budget_use_the_exact_sdpa_path() -> None:
    # The 64-token document exceeds index_topk=32, so DSA selects a subset and no flash kernel runs.
    sdpa, flash = model_pair(32)
    ids = torch.randint(sdpa.config.vocab_size, (1, 128), generator=torch.Generator().manual_seed(4)).cuda()
    with torch.no_grad():
        expected = sdpa(ids, qkv_format="thd", cu_seqlens=CU_SEQLENS.cuda()).logits
        actual = flash(ids, qkv_format="thd", cu_seqlens=CU_SEQLENS.cuda()).logits
    assert torch.equal(actual, expected)


@FA4
def test_padding_inside_a_document_uses_the_exact_sdpa_path() -> None:
    # Padding splits row 0's document into two runs, which varlen segments cannot join, so no flash kernel runs.
    sdpa, flash = model_pair(64)
    ids = torch.randint(sdpa.config.vocab_size, (2, 48), generator=torch.Generator().manual_seed(5)).cuda()
    mask = torch.ones_like(ids)
    mask[0, 20:24] = 0
    with torch.no_grad():
        expected = sdpa(ids, attention_mask=mask).logits
        actual = flash(ids, attention_mask=mask).logits
    keep = mask.bool()
    assert torch.equal(actual[keep], expected[keep])


def vision_pair(dtype: torch.dtype) -> tuple[MistralLarge4VisionEncoder, MistralLarge4VisionEncoder]:
    """Build SDPA and FlashAttention vision encoders with identical weights and the released head dim of 128."""
    config = MistralLarge4VisionConfig(
        hidden_size=256, intermediate_size=384, num_hidden_layers=2, num_attention_heads=2, patch_size=2, image_size=32
    )
    torch.manual_seed(0)
    sdpa = config.build(backend=replace(BackendConfig(), attn="sdpa"), dtype=dtype)
    flash = config.build(backend=replace(BackendConfig(), attn="fa4"), dtype=dtype)
    flash.load_state_dict(sdpa.state_dict())
    return sdpa, flash


def vision_images(device: str = "cpu") -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(9)
    return [torch.randn(3, height, width, generator=generator).to(device) for height, width in IMAGE_SIZES]


def test_vision_flash_path_attends_within_each_image(oracle_kernel: None, monkeypatch: pytest.MonkeyPatch) -> None:
    sdpa, flash = vision_pair(torch.float32)
    images = vision_images()
    expected = sdpa(images)
    # The oracle runs SDPA per segment with no mask; misplaced segments or a causal mask would differ by O(1).
    monkeypatch.setattr(vision, "_masked_image_attention", None)
    for actual, reference in zip(flash(images), expected, strict=True):
        torch.testing.assert_close(actual, reference)


@FA4
def test_vision_flash_matches_sdpa_outputs_and_gradients() -> None:
    sdpa, flash = (encoder.cuda() for encoder in vision_pair(torch.bfloat16))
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
