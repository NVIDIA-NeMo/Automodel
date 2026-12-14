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

"""Text equations, precision, packed attention and distributed capability contracts."""

import copy
import math
from dataclasses import dataclass
from typing import Literal

import pytest
import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from nemo_automodel._transformers.model_capabilities import query_capabilities
from nemo_automodel._transformers.registry import ModelRegistry
from nemo_automodel.components.distributed.parallelizer import get_model_layer_groups
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.lm_head import LMHead
from nemo_automodel.components.models.common.utils import cast_model_to_dtype
from nemo_automodel.components.models.mistral_large4 import attention as mistral_attention
from nemo_automodel.components.models.mistral_large4.attention import (
    MistralLarge4Attention,
    MistralLarge4Indexer,
    SequenceLayout,
)
from nemo_automodel.components.models.mistral_large4.config import ConfigValue
from nemo_automodel.components.models.mistral_large4.model import MistralLarge4ForCausalLM
from nemo_automodel.components.models.mistral_large4.rope_utils import MistralLarge4Rotary
from tests.unit_tests.models.mistral_large4.math_reference import reference_logits, tiny_config


def make_model(*, seed: int = 312, **overrides: ConfigValue | torch.dtype) -> MistralLarge4ForCausalLM:
    torch.manual_seed(seed)
    model = MistralLarge4ForCausalLM(tiny_config(**overrides))
    model.initialize_weights(torch.device("cpu"))
    # Exercise nonzero LeRoPE frequency scales and SSMax.
    with torch.no_grad():
        model.model.rotary_emb.alpha.copy_(torch.tensor([0.1234567, -0.217891]))
        for name, p in model.named_parameters():
            if name.endswith("ssmax.s"):
                p.fill_(0.12)
    return model


@pytest.mark.parametrize("chunked", [False, True])
def test_forward_backward_update_against_independent_oracle(chunked: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    if chunked:
        # Seven keys and a three-query chunk leave a one-query tail to recompute.
        monkeypatch.setattr(mistral_attention, "_SDPA_MASK_MAX_ELEMENTS", 21)
    dtype = torch.float32
    model = make_model(dtype=dtype, v_head_dim=8)
    # keep_vars retains Parameters, so the frozen LeRoPE buffer joins the oracle without a gradient.
    source = model.state_dict_adapter.to_hf(model.state_dict(keep_vars=True))
    oracle = {k: v.detach().clone().requires_grad_(v.requires_grad) for k, v in source.items()}
    ids = torch.tensor([1, 5, 7, 2, 9, 3, 8])
    expected = reference_logits(oracle, ids, model.config)
    # The CPU default can select fused SDPA for equal query and value widths.
    # Recompute must preserve the forward-only math backend choice.
    with sdpa_kernel(SDPBackend.MATH):
        actual = model(ids[None]).logits[0]
    # FP32 permits only floating reduction-order differences.
    atol, rtol = 2e-6, 2e-5
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    expected.backward(upstream)
    gradients = model.state_dict_adapter.to_hf({n: p.grad for n, p in model.named_parameters() if p.grad is not None})
    for key, parameter in source.items():
        if not parameter.requires_grad:
            assert key not in gradients and oracle[key].grad is None, key
        else:
            reference_grad = oracle[key].grad
            # Token dispatch does not visit an unused expert; vector baseline yields zero.
            if reference_grad is None:
                reference_grad = torch.zeros_like(parameter)
            torch.testing.assert_close(gradients[key], reference_grad, atol=atol * 8, rtol=rtol * 2, msg=key)
    torch.optim.SGD(model.parameters(), lr=0.001).step()
    torch.optim.SGD(oracle.values(), lr=0.001).step()
    source = model.state_dict_adapter.to_hf(model.state_dict(keep_vars=True))
    for key, parameter in source.items():
        torch.testing.assert_close(parameter, oracle[key], atol=atol, rtol=rtol, msg=key)


def test_registry_meta_initialization_and_precision() -> None:
    c = tiny_config()
    assert ModelRegistry.get_model_cls_from_model_arch(c.architectures[0]) is MistralLarge4ForCausalLM
    caps = query_capabilities(c)
    assert caps.supports_thd and caps.supports_cp and caps.supports_ep
    assert not caps.supports_tp and caps.supports_pp
    with torch.device("meta"):
        model = MistralLarge4ForCausalLM(c)
    from nemo_automodel.components.checkpoint.checkpointing import Checkpointer

    Checkpointer.initialize_model_weights(model, torch.device("cpu"))
    assert all(torch.isfinite(p).all() for p in model.parameters())
    with torch.no_grad():
        model.model.rotary_emb.alpha.copy_(torch.tensor([0.1234567, -0.217891]))
    original = model.model.rotary_emb.alpha.detach().clone()
    cast_model_to_dtype(model, torch.bfloat16)
    torch.testing.assert_close(model.model.rotary_emb.alpha, original, rtol=0, atol=0)
    # LeRoPE scales are a fixed checkpoint buffer, as released, never a trainable parameter.
    assert "model.rotary_emb.alpha" in model.state_dict()
    assert all(not name.startswith("model.rotary_emb.") for name, _ in model.named_parameters())
    assert all(
        p.dtype == torch.float32
        for name, p in model.named_parameters()
        if "mlp.gate." in name or "indexer.k_norm." in name
    )
    loss = model(torch.tensor([[1, 2, 3, 4]]), labels=torch.tensor([[1, 2, 3, 4]])).loss
    loss.backward()
    assert torch.isfinite(loss)
    assert model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr()


def test_packed_isolation_padding_and_document_edge_loss() -> None:
    model = make_model()
    a, b = torch.tensor([1, 5, 2, 7]), torch.tensor([3, 6, 8, 9, 2])
    packed = torch.cat((a, b))
    args = dict(qkv_format="thd", cu_seqlens=torch.tensor([0, 4, 9]))
    output = model(packed, labels=packed, **args)
    torch.testing.assert_close(output.logits[0, :4], model(a[None]).logits[0], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(output.logits[0, 4:], model(b[None]).logits[0], atol=2e-6, rtol=2e-5)
    perturbed = packed.clone()
    perturbed[:4] = 10
    torch.testing.assert_close(output.logits[0, 4:], model(perturbed, **args).logits[0, 4:], atol=0, rtol=0)
    expected_loss = (model(a[None], labels=a[None]).loss * 3 + model(b[None], labels=b[None]).loss * 4) / 7
    torch.testing.assert_close(output.loss, expected_loss)
    padded = torch.tensor([[0, 0, 3, 6, 8, 9, 2, 0]])
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 0]])
    torch.testing.assert_close(
        model(padded, attention_mask=mask).logits[:, 2:7], model(b[None]).logits, atol=2e-6, rtol=2e-5
    )
    assert model(padded, attention_mask=torch.zeros_like(mask), labels=padded).loss.item() == 0


@pytest.mark.parametrize("chunked", [False, True])
def test_late_kv_sharing_35_39_recompute_gradients(chunked: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    if chunked:
        monkeypatch.setattr(mistral_attention, "_SDPA_MASK_MAX_ELEMENTS", 10)
    depth = 40
    model = make_model(num_hidden_layers=depth, nope_layer_flags=None, kv_source_layers=None, index_sharing=None)
    checked = copy.deepcopy(model)
    for i, layer in enumerate(checked.model.layers):
        checked.model.layers[i] = checkpoint_wrapper(layer)
    ids = torch.tensor([[1, 4, 7, 2, 9]])
    positions = torch.tensor([[2047, 2048, 2049, 4095, 4096]])
    out, out_ac = model(ids, position_ids=positions).logits, checked(ids, position_ids=positions).logits
    source = model.state_dict_adapter.to_hf(model.state_dict(keep_vars=True))
    oracle = {k: v.detach().clone().requires_grad_(v.requires_grad) for k, v in source.items()}
    expected = reference_logits(oracle, ids[0], model.config, positions[0])
    torch.testing.assert_close(out[0], expected, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(out, out_ac, atol=0, rtol=0)
    upstream = torch.randn_like(out)
    out.backward(upstream)
    out_ac.backward(upstream)
    expected.backward(upstream[0])
    gradients = model.state_dict_adapter.to_hf({n: p.grad for n, p in model.named_parameters() if p.grad is not None})
    for key, p in source.items():
        if p.requires_grad:
            reference = oracle[key].grad
            if reference is None:
                reference = torch.zeros_like(p)
            torch.testing.assert_close(gradients[key], reference, atol=2e-5, rtol=4e-5, msg=key)
    for (name, p), (other_name, q) in zip(model.named_parameters(), checked.named_parameters()):
        assert name == other_name.replace("._checkpoint_wrapped_module", "")
        if p.grad is None:
            assert q.grad is None
        else:
            torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0, msg=name)
    assert model.model.layers[39].self_attn.shares_kv
    assert model.model.layers[35].self_attn.kv_a_proj_with_mqa.weight.grad.abs().sum() > 0
    assert not hasattr(model.model.layers[39].self_attn, "kv_a_proj_with_mqa")
    # A second forward may not inherit graph-bearing caches from the first.
    model.zero_grad(set_to_none=True)
    model(ids).logits.square().mean().backward()


@pytest.mark.parametrize("length", [2047, 2048, 2049, 4096])
def test_sparse_boundary_causal_indices(length: int) -> None:
    c = tiny_config(index_topk=2048)
    indexer = MistralLarge4Indexer(c, layer_idx=0, dtype=torch.float32)
    # Zero queries intentionally generate exact ties; earlier valid keys win.
    with torch.no_grad():
        indexer.wq_b.weight.zero_()
    x = torch.randn(length, c.hidden_size)
    positions = torch.arange(length)
    layout = SequenceLayout(positions, torch.zeros(length, dtype=torch.long), torch.ones(length, dtype=torch.bool))
    selected = indexer(x, MistralLarge4Rotary(c)(positions), layout)
    assert selected.shape == (length, min(2048, length))
    assert (selected[0] >= 0).sum() == 1
    assert (selected[-1] >= 0).sum() == min(length, 2048)
    torch.testing.assert_close(selected[-1], torch.arange(min(length, 2048)))
    assert ((selected < 0) | (selected <= positions[:, None])).all()


def test_softcap_all_positions_tail_and_empty_supervision() -> None:
    model = make_model()
    with torch.no_grad():
        model.lm_head.weight.mul_(1000)
    ids = torch.tensor([[1, 3, 8, 4]])
    out = model(ids, output_hidden_states=True, labels=ids)
    raw = LMHead.linear(out.hidden_states, model.lm_head.weight, logits_dtype=torch.float32)
    expected = 30 * torch.tanh(raw / 30)
    assert raw.abs().max() > 30 and out.logits.abs().max() <= 30
    torch.testing.assert_close(out.logits, expected)
    torch.testing.assert_close(out.loss, F.cross_entropy(expected[:, :-1].reshape(-1, 31), ids[:, 1:].reshape(-1)))
    torch.testing.assert_close(model(ids, logits_to_keep=2).logits, expected[:, -2:])
    torch.testing.assert_close(model(ids, logits_to_keep=torch.tensor([0, 2])).logits, expected[:, [0, 2]])
    empty = model(ids, labels=torch.full_like(ids, -100)).loss
    assert empty.item() == 0
    empty.backward()
    assert torch.count_nonzero(model.lm_head.weight.grad) == 0


@pytest.mark.parametrize("logits_dtype", [torch.bfloat16, torch.float32])
def test_softcapped_logits_are_rounded_once(logits_dtype: torch.dtype) -> None:
    """The head softcaps its FP32 logits, then rounds them once to its logits_dtype (FP32 by default)."""
    model = make_model()
    assert model.lm_head.logits_dtype == torch.float32  # the default
    model.lm_head.logits_dtype = logits_dtype
    ids = torch.tensor([[1, 5, 7, 2]])

    output = model(ids, output_hidden_states=True)

    cap = model.config.final_logit_softcapping
    fp32_logits = LMHead.linear(output.hidden_states, model.lm_head.weight, logits_dtype=torch.float32)
    expected = (cap * torch.tanh(fp32_logits / cap)).to(logits_dtype)
    assert output.logits.dtype == logits_dtype
    torch.testing.assert_close(output.logits, expected, atol=0, rtol=0)


def test_reject_unsupported_training_paths() -> None:
    model = make_model()
    ids = torch.tensor([[1, 2, 3]])
    with pytest.raises(ValueError, match="without a KV cache"):
        model(ids, use_cache=True)
    model.model.layers[0].self_attn.indexer.wq_b.weight.requires_grad_(True)
    with pytest.raises(ValueError, match="must remain frozen"):
        model(ids)


def test_bf16_forward_against_token_oracle() -> None:
    model = make_model(dtype=torch.bfloat16)
    source = model.state_dict_adapter.to_hf(model.state_dict())
    ids = torch.tensor([1, 5, 7, 2, 9, 3, 8])
    expected = reference_logits(source, ids, model.config)
    torch.testing.assert_close(model(ids[None]).logits[0], expected, rtol=0, atol=0)


def test_sparse_attention_excludes_unselected_keys_beyond_2048() -> None:
    c = tiny_config(index_topk=2048)
    attention = MistralLarge4Attention(c, BackendConfig(), layer_idx=0, dtype=torch.float32)
    with torch.no_grad():
        attention.q_proj.weight.zero_()
        attention.indexer.wq_b.weight.zero_()
    positions = torch.arange(2049)
    layout = SequenceLayout(positions, torch.zeros_like(positions), torch.ones(2049, dtype=torch.bool))
    tables = MistralLarge4Rotary(c)(positions)
    x = torch.randn(2049, c.hidden_size)
    expected, _, selected = attention(x, tables, layout, None, None)
    assert 2048 not in selected[-1].tolist()
    altered = x.clone()
    altered[2048] += 10
    output, _, _ = attention(altered, tables, layout, None, None)
    torch.testing.assert_close(output[-1], expected[-1], atol=0, rtol=0)
    altered = x.clone()
    altered[0] *= -1
    output, _, _ = attention(altered, tables, layout, None, None)
    assert (output[-1] - expected[-1]).abs().max() > 1e-7


@pytest.mark.parametrize("dense", [False, True])
def test_long_sdpa_masks_have_bounded_storage(dense: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    length = 131_072
    processed = 0

    def check_mask(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        *,
        scale: float | None = None,
        enable_gqa: bool = False,
    ) -> torch.Tensor:
        """Check a mask for Q/K [batch, heads, tokens, head_dim] and V with value_dim last.

        Args:
            query: [batch, heads, query_tokens, head_dim].
            key: [batch, heads, key_tokens, head_dim].
            value: [batch, heads, key_tokens, value_dim].
            attn_mask: Broadcastable boolean [batch, heads, query_tokens, key_tokens].
            dropout_p: Dropout probability.
            is_causal: Whether SDPA supplies a causal mask internally.
            scale: Query-key score scale.
            enable_gqa: Whether to use grouped-query attention.

        Returns:
            Meta output [batch, heads, query_tokens, value_dim].
        """
        nonlocal processed
        processed += query.shape[-2]
        assert key.shape[-2] == processed
        assert attn_mask is not None and attn_mask.dtype == torch.bool
        assert attn_mask.shape[-2:] == (query.shape[-2], key.shape[-2])
        assert attn_mask.untyped_storage().nbytes() <= 16 * 1024**2
        return value.new_empty((*query.shape[:-1], value.shape[-1]))

    monkeypatch.setattr(F, "scaled_dot_product_attention", check_mask)
    with torch.device("meta"), torch.no_grad():
        config = tiny_config()
        # A shared index layer accepts selections without running the indexer at 128K.
        attention = MistralLarge4Attention(config, BackendConfig(attn="sdpa"), layer_idx=2, dtype=torch.bfloat16)
        positions = torch.arange(length)
        documents = positions // 3 if dense else torch.zeros_like(positions)
        layout = SequenceLayout(
            positions, documents, torch.ones_like(positions, dtype=torch.bool), dense_selection=dense
        )
        tables = (torch.empty(length, config.qk_rope_head_dim // 2),) * 2
        x = torch.empty(length, config.hidden_size, dtype=torch.bfloat16)
        indices = None if dense else torch.empty(length, config.index_topk, dtype=torch.long)
        output, _, _ = attention(x, tables, layout, None, indices)
    assert output.shape == x.shape
    assert processed == length


def test_existing_loss_guard_and_padding_mask() -> None:
    from nemo_automodel.components.loss.chunked_ce import ChunkedCrossEntropy

    model = make_model()
    # The head applies the softcap, so chunked CE, which projects through it, supports this model.
    ChunkedCrossEntropy.validate_lm_head(model.lm_head, model_config=model.config)
    ids = torch.tensor([[0, 1, 3, 8, 0]])
    padding = torch.tensor([[True, False, False, False, True]])
    expected = model(ids, attention_mask=(~padding).long()).logits
    torch.testing.assert_close(model(ids, padding_mask=padding).logits, expected, rtol=0, atol=0)


def test_padding_rows_skip_routed_experts() -> None:
    model = make_model()
    token_masks = []
    for block in model.model.layers:
        if block.moe_config is not None:
            block.mlp.experts.register_forward_pre_hook(lambda module, args: token_masks.append(args[1].clone()))
    padding = torch.tensor([[True, False, False, False, True]])
    model(torch.tensor([[0, 1, 3, 8, 0]]), padding_mask=padding)
    assert len(token_masks) == model.config.num_hidden_layers - model.config.first_k_dense_replace
    for token_mask in token_masks:
        assert torch.equal(token_mask, ~padding.flatten())


def test_indexer_lora_rejected_after_framework_initialization() -> None:
    from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules
    from nemo_automodel.components.checkpoint.checkpointing import Checkpointer

    model = make_model()
    peft = PeftConfig(target_modules=["*.indexer.wq_b"], dim=2, alpha=4, use_memory_efficient_lora=False)
    assert apply_lora_to_linear_modules(model, peft) > 0
    Checkpointer.initialize_model_weights(model, torch.device("cpu"), peft_init_method="xavier")
    with pytest.raises(ValueError, match="must remain frozen"):
        model(torch.tensor([[1, 2, 3]]))


@dataclass(frozen=True)
class TensorError:
    """Scalar error statistics; no tensor storage is retained."""

    name: str
    elements: int
    max_absolute: float
    squared_error: float
    reference_squared_norm: float

    @property
    def relative_l2(self) -> float:
        return math.sqrt(self.squared_error / max(self.reference_squared_norm, 1e-30))

    @property
    def rms_error(self) -> float:
        return math.sqrt(self.squared_error / self.elements)

    @property
    def reference_rms(self) -> float:
        return math.sqrt(self.reference_squared_norm / self.elements)


def tensor_error(name: str, actual: torch.Tensor, expected: torch.Tensor) -> TensorError:
    """Compare a corresponding logit, gradient, or update tensor.

    Args:
        name: Diagnostic tensor identity.
        actual: Finite tensor of shape [...], with arbitrary leading dimensions.
        expected: Finite tensor with the same shape and semantic axis order.

    Returns:
        Scalar errors accumulated in FP64; inputs are not modified or aliased.
    """
    assert actual.shape == expected.shape, name
    assert actual.numel() > 0 and torch.isfinite(actual).all() and torch.isfinite(expected).all(), name
    a, b = actual.detach().double(), expected.detach().double()
    difference = a - b
    return TensorError(
        name, a.numel(), difference.abs().max().item(), difference.square().sum().item(), b.square().sum().item()
    )


def assert_bf16_error(error: TensorError, *, absolute: float = 1.6e-5) -> None:
    """Apply a per-tensor RMS budget with a small-gradient absolute floor.

    Relative allowance is two BF16 spacings at unity (2/128). The absolute
    floor retains the original FP32 gradient budget instead of dividing by
    nearly zero SSMax/LeRoPE gradients. Aggregate gradients have a tighter 0.5%
    budget below, so large tensors cannot consume this allowance collectively.
    """
    assert error.rms_error <= absolute + (1 / 64) * error.reference_rms, error


def compare_bf16_gradients(
    *,
    seed: int,
    tokens: int,
    objective: Literal["random", "ce"],
    fp32_master: bool,
) -> None:
    """Check BF16 compute against independent equations and SGD updates.

    Constructs identical independent parameters. The master mode differentiates
    once-cast BF16 views of FP32 leaves via functional_call, preserving the
    model's FP32 router/LeRoPE/indexer-norm policy. This is a single-device
    numerical check, not a substitute for distributed precision/lifecycle tests.
    """
    model = make_model(dtype=torch.bfloat16, seed=seed)
    # keep_vars retains Parameters; the frozen LeRoPE buffer joins the oracle without a gradient.
    native = model.state_dict(keep_vars=True)
    parameters = (
        {
            name: torch.nn.Parameter(value.detach().float().clone(), requires_grad=value.requires_grad)
            for name, value in native.items()
        }
        if fp32_master
        else native
    )
    source = model.state_dict_adapter.to_hf(parameters)
    original_types = model.state_dict_adapter.to_hf(native)
    reference = {name: value.detach().clone().requires_grad_(value.requires_grad) for name, value in source.items()}
    for name, value in source.items():
        assert torch.equal(value, reference[name]), name
        assert value.untyped_storage().data_ptr() != reference[name].untyped_storage().data_ptr(), name
    generator = torch.Generator().manual_seed(seed + 10000)
    ids = torch.randint(model.config.vocab_size, (tokens,), generator=generator)
    # Repeated IDs exercise embedding reduction.
    ids[-1] = ids[0]
    positions = torch.arange(tokens)
    if fp32_master:
        cast = {name: value.to(native[name].dtype) for name, value in parameters.items()}
        actual = torch.func.functional_call(model, cast, (ids[None],), {"position_ids": positions[None]}).logits[0]
    else:
        actual = model(ids[None], position_ids=positions[None]).logits[0]
    reference_cast = {name: value.to(original_types[name].dtype) for name, value in reference.items()}
    expected = reference_logits(reference_cast, ids, model.config, positions, expert_batching="grouped")
    logits_error = tensor_error("logits", actual, expected)
    assert_bf16_error(logits_error, absolute=2e-6)
    if objective == "random":
        upstream = torch.randn(actual.shape, generator=generator, dtype=torch.float32)
        actual_loss, reference_loss = (actual * upstream).sum(), (expected * upstream).sum()
    else:
        actual_loss = F.cross_entropy(actual[:-1], ids[1:])
        reference_loss = F.cross_entropy(expected[:-1], ids[1:])
    actual_loss.backward()
    reference_loss.backward()
    gradients = model.state_dict_adapter.to_hf({n: p.grad for n, p in parameters.items() if p.grad is not None})
    errors = []
    for name, value in source.items():
        other = reference[name]
        if not value.requires_grad:
            assert name not in gradients and other.grad is None, name
            continue
        assert name in gradients, name
        # The selected-expert oracle can omit an unused expert completely.
        reference_gradient = torch.zeros_like(other) if other.grad is None else other.grad
        error = tensor_error(name, gradients[name], reference_gradient)
        assert_bf16_error(error)
        errors.append(error)
    global_relative = math.sqrt(
        sum(e.squared_error for e in errors) / max(sum(e.reference_squared_norm for e in errors), 1e-30)
    )
    assert global_relative <= 0.005, global_relative

    # Update independent FP32 master copies with the observed gradients. This
    # measures optimizer deltas, not total weights that could hide a bad update.
    left, right, before = {}, {}, {}
    for name, value in source.items():
        if not value.requires_grad:
            continue
        before[name] = value.detach().float().clone()
        left[name] = torch.nn.Parameter(before[name].clone())
        right[name] = torch.nn.Parameter(before[name].clone())
        left[name].grad = gradients[name].float().clone()
        gradient = reference[name].grad
        right[name].grad = torch.zeros_like(right[name]) if gradient is None else gradient.float().clone()
    torch.optim.SGD(left.values(), lr=0.01).step()
    torch.optim.SGD(right.values(), lr=0.01).step()
    updates = tuple(tensor_error(name, left[name] - value, right[name] - value) for name, value in before.items())
    for error in updates:
        assert_bf16_error(error, absolute=1.6e-7)
    update_relative = math.sqrt(
        sum(e.squared_error for e in updates) / max(sum(e.reference_squared_norm for e in updates), 1e-30)
    )
    assert update_relative <= 0.005, update_relative


@pytest.mark.parametrize("seed,tokens", [(101, 7), (211, 17), (307, 31)])
@pytest.mark.parametrize("objective,fp32_master", [("random", False), ("ce", True)])
def test_bf16_held_out_gradients_and_master_updates(
    seed: int, tokens: int, objective: Literal["random", "ce"], fp32_master: bool
) -> None:
    compare_bf16_gradients(seed=seed, tokens=tokens, objective=objective, fp32_master=fp32_master)


def test_layer_discovery_uses_decoder_stack_when_experts_outnumber_layers() -> None:
    with torch.device("meta"):
        model = MistralLarge4ForCausalLM(tiny_config(n_routed_experts=128))
    assert get_model_layer_groups(model) == {"language": list(model.model.layers)}
    assert model.model.layers[1].mlp.experts.gate_and_up_projs.shape[0] == 128


def _replay_gates(model: MistralLarge4ForCausalLM) -> list:
    return [block.mlp.gate for block in model.model.layers if block.moe_config is not None]


def test_moe_overrides_enable_routing_replay_on_every_moe_block() -> None:
    """``moe_overrides`` reaches every MoE gate, so Router Replay (R3) can record and replay routing."""
    from nemo_automodel._transformers.model_init import _filter_kwargs_for_init
    from nemo_automodel.components.models.mistral_large4.multimodal import MistralLarge4ForConditionalGeneration
    from nemo_automodel.components.moe.router_replay import RouterReplay

    overrides = {"enable_routing_replay": True}
    # The loader passes only declared constructor arguments; moe_overrides must survive the filter.
    for model_cls in (MistralLarge4ForCausalLM, MistralLarge4ForConditionalGeneration):
        assert _filter_kwargs_for_init(model_cls, {"moe_overrides": overrides}) == {"moe_overrides": overrides}

    RouterReplay.clear_registry()
    try:
        plain = make_model()
        assert all(gate.router_replay is None for gate in _replay_gates(plain))
        assert RouterReplay.instances() == []

        torch.manual_seed(5)
        model = MistralLarge4ForCausalLM.from_config(tiny_config(), moe_overrides=overrides)
        model.load_state_dict(plain.state_dict())
        config = model.config
        gates = _replay_gates(model)
        assert len(gates) == config.num_hidden_layers - config.first_k_dense_replace
        assert model.moe_config.enable_routing_replay
        assert all(block.moe_config.enable_routing_replay for block in model.model.layers if block.moe_config)
        assert RouterReplay.instances() == [gate.router_replay for gate in gates]

        ids = torch.tensor([[1, 5, 7, 2, 9, 3, 8]])
        with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
            expected = plain(ids).logits
            with RouterReplay.record():
                recorded_logits = model(ids).logits
            recorded = RouterReplay.collect()
            assert [r.shape for r in recorded] == [(ids.numel(), config.num_experts_per_tok)] * len(gates)
            torch.testing.assert_close(recorded_logits, expected, atol=0, rtol=0)

            with RouterReplay.replay(recorded):
                replayed_logits = model(ids).logits
            torch.testing.assert_close(replayed_logits, expected, atol=0, rtol=0)

            # Replaying experts the live router did not pick changes the routing.
            swapped = [(r + 1) % config.n_routed_experts for r in recorded]
            with RouterReplay.replay(swapped):
                forced_logits = model(ids).logits
            assert not torch.equal(forced_logits, expected)
    finally:
        RouterReplay.clear_registry()
