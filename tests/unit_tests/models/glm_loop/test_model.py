# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for GLM-5.4's physical-layer recurrence and image rotary layout."""

from copy import deepcopy
from unittest.mock import Mock, patch

import pytest
import torch

from nemo_automodel.components.distributed.context_parallel.sharder import ContextParallelSharder
from nemo_automodel.components.distributed.pipelining.functional import generate_hf_model_fqn_per_model_part
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.glm_loop.config import GlmLoopConfig, GlmLoopTextConfig, GlmLoopVisionConfig
from nemo_automodel.components.models.glm_loop.model import GlmLoopForConditionalGeneration
from nemo_automodel.components.moe.parallelizer import apply_ac
from nemo_automodel.components.moe.router_replay import RouterReplay

pytestmark = pytest.mark.cpu_only


def _make_model(
    moe_overrides: dict[str, bool | int | float | str] | None = None, *, loop_cycles: int = 2
) -> GlmLoopForConditionalGeneration:
    torch.manual_seed(182)
    text = GlmLoopTextConfig(
        dtype="float32",
        vocab_size=40,
        hidden_size=32,
        num_hidden_layers=4,
        loop_prelude_layers=1,
        loop_layers=2,
        loop_coda_layers=1,
        loop_cycles=loop_cycles,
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
        hidden_size=64,
        num_heads=1,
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
    result = GlmLoopForConditionalGeneration(cfg, backend=backend, moe_overrides=moe_overrides)
    result.model.init_weights(torch.device("cpu"))
    return result


@pytest.fixture
def model() -> GlmLoopForConditionalGeneration:
    return _make_model()


@pytest.mark.parametrize("moe_only", [False, True], ids=["whole", "moe"])
@pytest.mark.parametrize("cycles", [2, 3])
def test_loop_blocks_record_one_route_per_cycle(
    clean_router_replay_registry: None, moe_only: bool, cycles: int
) -> None:
    model = _make_model(moe_overrides={"enable_routing_replay": True}, loop_cycles=cycles)
    loop = model.config.get_text_config().loop_config
    assert loop == {"core_start": 1, "core_end": 3, "num_passes": cycles}
    ids = torch.arange(1, 13)[None]
    with RouterReplay.record():
        model(ids)
    routes = RouterReplay.collect()
    # Each of the two recurrent gates records [cycles, tokens, experts_per_token].
    assert [route.shape for route in routes] == [(cycles, 12, 2), (cycles, 12, 2)]
    # Give each visit distinct valid experts even when the tiny model routes identically.
    for route in routes:
        for cycle in range(1, cycles):
            route[cycle] = (route[0] + cycle) % model.config.text_config.n_routed_experts

    used: list[torch.Tensor] = []
    gates = [layer.mlp.gate for layer in model.model.layers.values() if layer.is_moe]
    for gate in gates:
        gate.register_forward_hook(lambda module, args, output: used.append(output[1]))
    apply_ac(model, ignore_router=True, moe_only=moe_only, activation_checkpointing_scope="language")
    with RouterReplay.replay(routes):
        model(ids.flip(1)).logits.sum().backward()
    expected = [route[cycle] for cycle in range(cycles) for route in routes]
    for observed, recorded in zip(used, expected + expected[::-1], strict=True):
        torch.testing.assert_close(observed, recorded)
    for gate in gates:
        grad = gate.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize("layer_id", ["0", "2"])
def test_initialize_weights_keeps_indexer_k_norm_in_fp32(model: GlmLoopForConditionalGeneration, layer_id: str) -> None:
    indexer = model.model.layers[layer_id].self_attn.indexer
    assert indexer.wk.weight.dtype == indexer.k_norm.weight.dtype == indexer.k_norm.bias.dtype == torch.float32

    # A final dtype check alone would also pass if initialization cast the norm to BF16 and restored it.
    with patch.object(indexer.k_norm, "_apply", wraps=indexer.k_norm._apply) as apply_norm:
        model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.bfloat16)

    apply_norm.assert_not_called()
    assert indexer.k_norm.weight.dtype == indexer.k_norm.bias.dtype == torch.float32
    assert indexer.wk.weight.dtype == indexer.wq_b.weight.dtype == torch.bfloat16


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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_image_features_reach_the_decoder_and_vision_gradients(
    model: GlmLoopForConditionalGeneration, dtype: torch.dtype
) -> None:
    if dtype == torch.bfloat16:
        model.initialize_weights(buffer_device=torch.device("cpu"), dtype=dtype)
    ids = torch.tensor([[1, 39, 39, 39, 39, 2]])
    grid = torch.tensor([[1, 4, 4]])
    positions = torch.tensor([[[0, 1, 1, 1, 1, 3]], [[0, 1, 1, 2, 2, 3]], [[0, 1, 2, 1, 2, 3]]])
    pixels = torch.randn(16, 12, dtype=dtype, requires_grad=True)
    output = model(ids, pixel_values=pixels, image_grid_thw=grid)
    # Compare BF16 positions on the same grad-mode-dependent compilation path.
    with torch.set_grad_enabled(dtype == torch.bfloat16):
        explicit = model(ids, position_ids=positions, pixel_values=pixels, image_grid_thw=grid)
    torch.testing.assert_close(output.logits, explicit.logits)
    output.logits[..., -1, :].square().sum().backward()
    assert pixels.grad.abs().sum() > 0
    assert model.model.visual.patch_embed.proj.weight.grad.abs().sum() > 0
    attn = model.model.visual.blocks[0].attn
    assert attn.k_norm.weight.dtype == attn.q_norm.weight.dtype == attn.qkv.weight.dtype == dtype


def test_released_mrope_frequencies_and_axes(model):
    stack = model.model
    # The released vision head has 64 channels. Meta initialization must reproduce the
    # original table bit for bit, including FP32 rounding before the reciprocal.
    vision_freqs = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32))
    assert torch.equal(stack.visual.rotary_pos_emb.inv_freq, vision_freqs)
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


def test_packed_boundaries_cannot_spill_into_another_batch_row(model):
    # Total width is still 16. Flattening first would let row 2 attend to row 1.
    data = dict(
        input_ids=torch.arange(16).reshape(2, 8),
        labels=torch.arange(16).reshape(2, 8),
        position_ids=torch.arange(8).expand(2, -1),
        seq_lens=torch.tensor([[10], [6]]),
        seq_lens_padded=torch.tensor([[10], [6]]),
        qkv_format="thd",
    )
    with pytest.raises(ValueError, match="each batch row"):
        ContextParallelSharder(model=model, batch=data, device_mesh=None).shard(data)


@pytest.mark.parametrize(
    ("layout", "cp_size", "width", "expected"),
    [
        ("contiguous", 4, None, 12),
        ("head_tail", 4, None, 16),
        ("contiguous", 4, 12, 12),
        ("contiguous", 4, 14, None),
        ("head_tail", 4, 12, None),
        ("head_tail", 1, None, 9),
    ],
)
def test_thd_cp_aligns_only_the_pack_tail(model, monkeypatch, layout, cp_size, width, expected):
    """Run two documents through the VLM planner, collator and GLM image sharder."""
    from types import SimpleNamespace

    from nemo_automodel.components.datasets.vlm.datasets import PreTokenizedDatasetWrapperConfig
    from nemo_automodel.components.datasets.vlm.loader import VlmDataloaderConfig
    from nemo_automodel.components.datasets.vlm.neat_packing_vlm import NeatPackConfig
    from nemo_automodel.components.models.common.packing import get_packing_capabilities_for_models

    model.backend.cp_query_layout = layout
    packing = get_packing_capabilities_for_models([model])
    assert packing.thd_padding(4) == (1, 4 if layout == "contiguous" else 8)
    docs = [torch.tensor([2, 39, 39, 3]), torch.tensor([4, 5, 6, 7, 8, 9, 10])]
    samples = [{"input_ids": ids, "labels": ids, "attention_mask": torch.ones_like(ids)} for ids in docs]
    samples[0].update(pixel_values=torch.randn(8, 12), image_grid_thw=torch.tensor([[1, 2, 4]]))
    raw = [{"_text_tokens": len(ids), "conversation": []} for ids in docs]
    processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))
    monkeypatch.setattr(VlmDataloaderConfig, "_build_source", lambda *a, **kw: (raw, processor))
    monkeypatch.setattr(PreTokenizedDatasetWrapperConfig, "build", lambda *a, **kw: samples)
    config = VlmDataloaderConfig(
        dataset_config=None,
        pretokenization=PreTokenizedDatasetWrapperConfig(),
        packing=NeatPackConfig(
            pack_size=16, collate_max_length=width, packing_format="thd", balance_media_tokens=False
        ),
        num_workers=1,
    )

    def build():
        return config.build(
            pretrained_model_name_or_path="tiny",
            dp_rank=0,
            dp_world_size=1,
            batch_size=1,
            cp_size=cp_size,
            packing_contract=packing,
            thd_padding=packing.thd_padding,
        ).dataloader

    if expected is None:
        with pytest.raises(ValueError, match="collate_max_length"):
            build()
        return
    loader = build()
    assert len(loader.dataset) == 1
    sample = loader.dataset[0]
    lengths = sample["seq_lens"]
    assert sorted(lengths) == [3, 6]
    assert sample["seq_lens_padded"] == lengths
    batch = loader.collate_fn([sample])
    assert batch["seq_lens"].tolist() == [lengths]
    assert batch["seq_lens_padded"].tolist() == [[lengths[0], expected - lengths[0]]]
    assert batch["input_ids"].shape == (1, expected)
    assert (batch["labels"][0, 9:] == -100).all()
    mesh = Mock()
    mesh.size.return_value = cp_size
    strategy = model.prepare_model_inputs_for_cp(batch)["cp_sharder"]
    features = []
    for rank in range(cp_size):
        mesh.get_local_rank.return_value = rank
        _, local, _ = strategy.shard_batch(mesh, None, dict(batch))
        features.extend(local["image_feature_indices"].tolist())
        assert local["input_ids"].numel() == expected // cp_size
    assert sorted(features) == [0, 1]


def test_thd_rejects_invalid_query_layout(model):
    from nemo_automodel.components.models.common.packing import get_packing_capabilities_for_models

    model.backend.cp_query_layout = "invalid"
    with pytest.raises(ValueError, match="CP query layout"):
        get_packing_capabilities_for_models([model]).thd_padding(4)


def test_packed_image_documents_match_unpacked_and_isolate_gradients(model):
    # Images touch the end/start of adjacent documents and differ in aspect ratio. Global placeholder
    # counting alone cannot distinguish these two image runs or reset the second document's MRoPE.
    docs = [torch.tensor([[2, 39, 39]]), torch.tensor([[39, 39, 3, 4]])]
    grid = torch.tensor([[1, 2, 4], [1, 4, 2]])
    pixels = torch.randn(16, 12, requires_grad=True)
    ids = torch.cat([*docs, torch.zeros((1, 1), dtype=torch.long)], dim=1)
    data = dict(
        input_ids=ids,
        labels=ids,
        position_ids=torch.arange(8)[None],
        seq_lens=torch.tensor([[3, 4]]),
        seq_lens_padded=torch.tensor([[3, 5]]),
        qkv_format="thd",
        image_grid_thw=grid,
        pixel_values=pixels,
    )
    _, batch = ContextParallelSharder(model=model, batch=data, device_mesh=None).shard(data)
    assert batch["image_feature_indices"].tolist() == [0, 1, 2, 3]
    assert batch["position_ids"][:, 0].tolist() == [
        [0, 1, 1, 0, 0, 2, 3, 0],
        [0, 1, 1, 0, 1, 2, 3, 0],
        [0, 1, 2, 0, 0, 2, 3, 0],
    ]
    # Rank 1 starts inside an image. Its first local placeholder is not global feature zero.
    mesh = Mock()
    mesh.size.return_value = 2
    mesh.get_local_rank.return_value = 1
    for layout, rows, features in (("contiguous", [4, 5, 6, 7], [3]), ("head_tail", [2, 3, 4, 5], [1, 2, 3])):
        model.backend.cp_query_layout = layout
        strategy = model.prepare_model_inputs_for_cp(data)["cp_sharder"]
        _, local, _ = strategy.shard_batch(mesh, None, data)
        assert local["image_feature_indices"].tolist() == features
        assert torch.equal(local["position_ids"], batch["position_ids"][..., rows])
        assert torch.equal(local["labels"], ids[0, rows])

    packed = model(**batch).logits
    # CP1 also accepts the native flattened batch directly (without a CP sharder).
    direct = dict(batch)
    del direct["image_feature_indices"]
    direct["position_ids"] = torch.arange(ids.numel())
    torch.testing.assert_close(model(**direct).logits, packed)

    for index, (start, end) in enumerate([(0, 3), (3, 7)]):
        separate = model(
            docs[index], pixel_values=pixels[8 * index : 8 * (index + 1)], image_grid_thw=grid[index : index + 1]
        )
        torch.testing.assert_close(packed[:, start:end], separate.logits, atol=2e-6, rtol=2e-5)
    packed[:, 6].square().sum().backward()
    assert torch.count_nonzero(pixels.grad[:8]) == 0
    assert torch.count_nonzero(pixels.grad[8:]) > 0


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
