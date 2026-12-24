# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for GLM-5.4's physical-layer recurrence and image rotary layout."""

from copy import deepcopy

import pytest
import torch

from nemo_automodel.components.distributed.context_parallel.sharder import ContextParallelSharder
from nemo_automodel.components.distributed.pipelining.functional import generate_hf_model_fqn_per_model_part
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.glm_loop.config import GlmLoopConfig, GlmLoopTextConfig, GlmLoopVisionConfig
from nemo_automodel.components.models.glm_loop.model import GlmLoopForConditionalGeneration

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def model() -> GlmLoopForConditionalGeneration:
    torch.manual_seed(182)
    text = GlmLoopTextConfig(
        dtype="float32",
        vocab_size=40,
        hidden_size=32,
        num_hidden_layers=4,
        loop_prelude_layers=1,
        loop_layers=2,
        loop_coda_layers=1,
        loop_swa_window=2,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=16,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=64,
        v_head_dim=8,
        index_head_dim=128,
        index_n_heads=32,
        index_topk=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=32768,
        mlp_layer_types=["dense", "sparse", "sparse", "dense"],
        moe_intermediate_size=16,
        indexer_types=["full", "shared", "full", "shared"],
        rope_parameters={"rope_theta": 8_000_000, "mrope_section": [8, 12, 12]},
        pad_token_id=0,
    )
    vision = GlmLoopVisionConfig(
        depth=1,
        hidden_size=16,
        num_heads=2,
        out_hidden_size=32,
        intermediate_size=32,
        projection_intermediate_size=32,
        patch_size=2,
        temporal_patch_size=1,
        spatial_merge_size=2,
        dtype="float32",
    )
    cfg = GlmLoopConfig(text_config=text, vision_config=vision, image_token_id=39)
    backend = BackendConfig(
        attn="sdpa",
        linear="torch",
        rms_norm="torch_fp32",
        experts="torch",
        dispatcher="torch",
        rope_fusion=False,
    )
    result = GlmLoopForConditionalGeneration(cfg, backend=backend)
    result.model.init_weights(torch.device("cpu"))
    return result


def test_logits_and_gradients_match_explicit_two_pass_equations(model):
    # Explicitly unroll the four physical layers. Each recurrent layer receives its own first-pass KV and
    # indices, the second gate sees the first blend, and the shared coda sees the *first* pass's final indices.
    ids = torch.arange(1, 13)[None]
    stack = model.model
    with torch.no_grad():
        for cycle, gate in enumerate(stack.loop_damp_gates.values()):
            gate.weight.normal_(std=0.3)
            gate.bias.fill_(0.3 - cycle)
    oracle = deepcopy(model)
    oracle_stack = oracle.model
    actual = model(ids).logits
    layers = oracle_stack.layers
    phases = oracle_stack._position_frequencies(torch.arange(ids.shape[1])[None], qkv_format="bshd", cp_size=1)
    x, initial_selection, _ = layers["0"](oracle_stack.embed_tokens(ids), freqs_cis=phases)
    y, sel1, kv1 = layers["1"](x, prev_topk_indices=initial_selection, freqs_cis=phases, save_kv=True)
    y, sel2, kv2 = layers["2"](y, prev_topk_indices=sel1, freqs_cis=phases, save_kv=True)
    eps = torch.finfo(x.dtype).eps
    gate0, gate1 = oracle_stack.loop_damp_gates.values()
    weight = (x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()) @ gate0.weight.T + gate0.bias
    x = x + weight.sigmoid() * (y - x)
    y, _, _ = layers["1"](x, prev_topk_indices=sel1, loop_prefix_kv=kv1, freqs_cis=phases)
    y, _, _ = layers["2"](y, prev_topk_indices=sel2, loop_prefix_kv=kv2, freqs_cis=phases)
    weight = (x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()) @ gate1.weight.T + gate1.bias
    y, _, _ = layers["3"](x + weight.sigmoid() * (y - x), prev_topk_indices=sel2, freqs_cis=phases)
    expected = oracle.lm_head(oracle_stack.norm(y))
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    actual.square().sum().backward()
    expected.square().sum().backward()
    for (name, param), ref in zip(model.named_parameters(), oracle.parameters(), strict=True):
        if ref.grad is not None:
            torch.testing.assert_close(param.grad, ref.grad, atol=2e-5, rtol=2e-5, msg=name)
    assert all(g.weight.grad.abs().sum() > 0 for g in stack.loop_damp_gates.values())


def test_loop_attention_combines_selected_prefix_and_local_window(model):
    attn = model.model.layers["2"].self_attn
    with torch.no_grad():
        # With zero queries, one softmax over both banks gives every eligible value equal weight.
        attn.q_b_proj.weight.zero_()
        x0, x1 = torch.randn(2, 12, 32)
        freq = model.model._position_frequencies(torch.arange(12), qkv_format="thd", cp_size=1)
        _, picks, prefix = attn(x0, freq, save_kv=True)
        actual, _, current = attn(x1, freq, prev_topk_indices=picks, loop_prefix_kv=prefix, save_kv=True)
        prefix_rows = picks[-1, 0].long()
        assert prefix_rows.unique().numel() == 4 and prefix_rows.min() >= 0
        selected = torch.cat((prefix[prefix_rows], current[-2:]))
        values = attn.kv_b_proj(selected[:, : attn.kv_lora_rank]).unflatten(-1, (attn.n_heads, -1))
        expected = attn.o_proj(values[:, :, attn.qk_nope_head_dim :].mean(0).flatten())
        torch.testing.assert_close(actual[-1], expected)


def test_image_features_reach_the_decoder_and_vision_gradients(model):
    ids = torch.tensor([[1, 39, 39, 39, 39, 2]])
    grid = torch.tensor([[1, 4, 4]])
    pos, delta = model.get_rope_index(ids, (ids == 39).long(), grid)
    assert pos[:, 0].tolist() == [[0, 1, 1, 1, 1, 3], [0, 1, 1, 2, 2, 3], [0, 1, 2, 1, 2, 3]]
    assert delta.item() == -2
    pixels = torch.randn(16, 12, requires_grad=True)
    output = model(ids, pixel_values=pixels, image_grid_thw=grid)
    output.logits[..., -1, :].square().sum().backward()
    assert pixels.grad.abs().sum() > 0
    assert model.model.visual.patch_embed.proj.weight.grad.abs().sum() > 0


def test_released_mrope_frequencies_and_axes(model):
    stack = model.model
    dim = stack.config.qk_rope_head_dim
    assert dim == 64 and stack.config.rope_parameters["mrope_section"] == [8, 12, 12]
    at = torch.tensor([[0, 1, 4095, 32767, 1048575]])
    # The first 24 pairs exhaust T. Each remaining pair starts at its nominal axis and moves to the next
    # available one, which gives this asymmetric tail once H is also exhausted.
    axes = [0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2]
    positions = torch.stack((at, at // 3, at // 7), 0)
    inv = 8_000_000.0 ** (-torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    torch.testing.assert_close(stack.freqs.double(), inv, atol=0, rtol=1e-6)
    angles = torch.stack([positions[axis].double() * inv[pair] for pair, axis in enumerate(axes)], -1)
    actual = stack._position_frequencies(positions, qkv_format="bshd", cp_size=1)
    # Casting the final angle to FP32 contributes up to half its local ULP at high positions.
    bound = (angles.abs() * 2 * torch.finfo(torch.float32).eps + 1e-6).clamp_max(2)
    assert torch.all((actual - torch.polar(torch.ones_like(angles), angles)).abs() <= bound)


def test_packed_documents_match_separate_forwards(model):
    first, second = torch.arange(1, 6)[None], torch.arange(11, 19)[None]
    pad = torch.zeros(1, 3, dtype=torch.long)
    ids = torch.cat((first, pad, second, pad), dim=1)
    data = dict(
        input_ids=ids,
        labels=ids.clone(),
        position_ids=torch.tensor([[0, 1, 2, 3, 4, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 0, 0, 0]]),
        seq_lens=torch.tensor([[5, 8]]),
        seq_lens_padded=torch.tensor([[8, 11]]),
        qkv_format="thd",
    )
    sharder = ContextParallelSharder(model=model, batch=data, device_mesh=None)
    _, batch = sharder.shard(data)
    assert batch["cu_seqlens"].tolist() == [0, 5, 13]
    assert batch["cu_seqlens_padded"].tolist() == [0, 8, 19]
    packed = model(**batch).logits
    torch.testing.assert_close(packed[:, :5], model(first).logits, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(packed[:, 8:16], model(second).logits, atol=2e-6, rtol=2e-5)


def test_packed_text_rejects_multi_axis_positions(model):
    with pytest.raises(NotImplementedError, match="packed/CP training supports text only"):
        model.prepare_model_inputs_for_cp({"qkv_format": "thd", "position_ids": torch.zeros(3, 1, 8)})


def test_pipeline_keeps_recurrent_layers_and_both_gates_together(model):
    stages = model.customize_pipeline_stage_modules(
        generate_hf_model_fqn_per_model_part(3, 4), layers_prefix="model.", text_model=model.model
    )
    assert [i for i, names in enumerate(stages) if "model.loop_damp_gates" in names] == [1]
    assert [name for name in stages[1] if name.startswith("model.layers.")] == ["model.layers.1", "model.layers.2"]


def test_bf16_norm_matches_vllm_rounding(model):
    norm = model.model.norm.bfloat16()
    with torch.no_grad():
        norm.weight.normal_()
        x = torch.randn(19, norm.weight.numel()).bfloat16()
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + norm.eps)
        torch.testing.assert_close(norm(x), (normalized * norm.weight.float()).bfloat16(), rtol=0, atol=0)
