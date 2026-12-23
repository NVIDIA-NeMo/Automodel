# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for GLM-5.4's physical-layer recurrence and image rotary layout."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from nemo_automodel._transformers.capabilities import ModelSupports, validate_for_mesh
from nemo_automodel.components.distributed.pipelining.functional import generate_hf_model_fqn_per_model_part
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.glm_loop.config import GlmLoopConfig, GlmLoopTextConfig, GlmLoopVisionConfig
from nemo_automodel.components.models.glm_loop.model import GlmLoopForConditionalGeneration

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def model():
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
        qk_rope_head_dim=8,
        v_head_dim=8,
        index_head_dim=16,
        index_n_heads=2,
        index_topk=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=32768,
        mlp_layer_types=["dense"] * 4,
        indexer_types=["full", "shared", "full", "shared"],
        rope_parameters={"mrope_section": [1, 1, 2]},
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
    return GlmLoopForConditionalGeneration(cfg, backend=backend)


@pytest.mark.parametrize(
    "site",
    [
        "norm",
        "layers.0.input_layernorm",
        "layers.0.post_attention_layernorm",
        "layers.0.self_attn.q_a_layernorm",
        "layers.0.self_attn.kv_a_layernorm",
    ],
)
def test_bf16_rms_norm_matches_vllm_cuda_rounding(model, site):
    """vLLM 2f98c38c, csrc/layernorm_kernels.cu, applies the learned weight in FP32."""
    norm = model.model.get_submodule(site).bfloat16()
    generator = torch.Generator().manual_seed(607)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(norm.weight.shape, generator=generator))
        x = torch.randn(19, norm.weight.numel(), generator=generator).bfloat16()
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5)
        expected = (normalized * norm.weight.float()).bfloat16()
        assert (expected != normalized.bfloat16() * norm.weight).any()
        torch.testing.assert_close(norm(x), expected, rtol=0, atol=0)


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
    assert (
        not stack.layers["2"].self_attn.indexer.wk.weight.requires_grad
        or stack.layers["2"].self_attn.indexer.wk.weight.grad is None
    )


def test_pp3_matches_single_stage_and_rejects_partial_loop(model):
    ids = torch.arange(1, 13)[None]
    full_out = model(ids).logits
    parts = model.customize_pipeline_stage_modules(
        generate_hf_model_fqn_per_model_part(3, 4),
        layers_prefix="model.",
        text_model=model.model,
    )
    assert ["model.loop_damp_gates" in names for names in parts] == [False, True, False]
    stages = [deepcopy(model) for _ in range(3)]
    for rank, stage in enumerate(stages):
        for idx in list(stage.model.layers):
            if f"model.layers.{idx}" not in parts[rank]:
                del stage.model.layers[idx]
        if rank != 1:
            stage.model.loop_damp_gates.clear()
        if rank != 0:
            stage.model.embed_tokens = None
        if rank != 2:
            stage.model.norm = None
            stage.lm_head = None
    carry = stages[0](ids)
    output = stages[2](*stages[1](*carry))
    torch.testing.assert_close(output, full_out)
    output.sum().backward()
    assert stages[1].model.loop_damp_gates["1"].weight.grad.abs().sum() > 0
    del stages[1].model.layers["2"]
    with pytest.raises(ValueError, match="divides the GLM-5.4 recurrent region"):
        stages[1](*carry)


def test_inverse_frequencies_and_axis_assignment(model):
    stack = model.model
    # Unequal axis positions expose an implementation which treats images as ordinary text.
    positions = torch.tensor([[[0, 1, 4095, 32767]], [[1, 7, 101, 315]], [[2, 9, 23, 51]]])
    freqs = 8_000_000.0 ** (-torch.arange(0, 8, 2, dtype=torch.float64) / 8)
    torch.testing.assert_close(stack.freqs.double(), freqs, rtol=1e-6, atol=0)
    phases = stack._position_frequencies(positions, qkv_format="bshd", cp_size=1)
    angles = torch.stack((positions[0], positions[1], positions[2], positions[2]), -1).double() * freqs
    torch.testing.assert_close(phases, torch.polar(torch.ones_like(angles), angles).to(phases.dtype), atol=1e-5, rtol=0)
    # A leading continuous sequence-position axis is not an M-RoPE axis.
    torch.testing.assert_close(
        phases, stack._position_frequencies(torch.cat((positions[:1] + 3, positions)), qkv_format="bshd", cp_size=1)
    )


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


def test_cp_ep_mesh_accepts_packed_only(model):
    mesh = SimpleNamespace(cp_size=8, ep_size=8, pp_size=1, tp_size=1)
    validate_for_mesh(model, mesh)
    assert ModelSupports(model, mesh).supports_cp_with_sequence_packing
    with pytest.raises(ValueError, match="requires packed THD"):
        model(torch.arange(6)[None], cp_size=8)


def _hf_fixture():
    """Rebuild the small FP32 parity model from reference weights in release layout."""
    import json
    from pathlib import Path

    from safetensors.torch import load_file

    path = Path(__file__).parent / "fixtures"
    config = GlmLoopConfig(**json.loads((path / "config.json").read_text()))
    backend = BackendConfig(
        attn="sdpa",
        linear="torch",
        rms_norm="torch_fp32",
        experts="torch",
        dispatcher="torch",
        fake_balanced_gate=False,
        rope_fusion=False,
    )
    model = GlmLoopForConditionalGeneration(config, backend=backend)
    # Component fixture only. Native distributed checkpoint loading is covered through the training recipe.
    model.load_state_dict(
        model.state_dict_adapter.from_hf(load_file(path / "release_weights.safetensors")), strict=True
    )
    return model, load_file(path / "reference.safetensors")


def test_fp32_pinned_transformers_forward_backward_and_sparse_selection():
    """Match the independent v5.28.0.dev0 fixture before and after queries drop keys."""
    from torch.utils._python_dispatch import TorchDispatchMode

    model, reference = _hf_fixture()
    ids = reference["input_ids"]
    states = {}
    indices = {}
    scores = []

    class RecordIndexScores(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.topk.default and args[0].shape == (1, 12, 12):
                scores.append(args[0].detach())
            return func(*args, **(kwargs or {}))

    def record_block(idx):
        def hook(module, args, output):
            states.setdefault(idx, []).append(output[0].detach())
            indices.setdefault(idx, []).append(output[1].detach())

        return hook

    for idx, block in model.model.layers.items():
        block.register_forward_hook(record_block(idx))
    with RecordIndexScores():
        logits = model(ids).logits
    for span in (slice(0, 4), slice(4, None)):
        torch.testing.assert_close(logits[:, span], reference["logits"][:, span], atol=1e-5, rtol=1e-5)
    valid = torch.ones(12, 12, dtype=torch.bool).tril()
    assert len(scores) == 2
    for anchor, layer in enumerate(("0", "2")):
        torch.testing.assert_close(
            scores[anchor][0][valid], reference[f"scores.{anchor}"][0][valid], atol=1e-5, rtol=1e-5
        )
        for q in range(12):
            observed = {k for k in indices[layer][0][0, q].tolist() if 0 <= k <= q}
            expected = {k for k in reference[f"indexer.{layer}"][0, q].tolist() if 0 <= k <= q}
            assert observed == expected, (layer, q, observed, expected)
    for idx, outputs in states.items():
        for visit, out in enumerate(outputs):
            torch.testing.assert_close(out, reference[f"block.{idx}.{visit}"], atol=1e-5, rtol=1e-5)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), ((ids + 3) % 32).flatten())
    torch.testing.assert_close(loss, reference["loss"], atol=1e-6, rtol=1e-6)
    loss.backward()
    grads = model.state_dict_adapter.to_hf({k: p.grad for k, p in model.named_parameters() if p.grad is not None})
    for name, grad in reference.items():
        if name.startswith("grad."):
            torch.testing.assert_close(grads[name[5:]], grad, atol=1e-5, rtol=1e-5, msg=name)


def test_released_rope_against_float64_and_wrong_layout():
    model, _ = _hf_fixture()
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
    wrong = torch.cat(
        (positions[0][..., None] * inv[:8], positions[1][..., None] * inv[8:20], positions[2][..., None] * inv[20:]), -1
    )
    assert (actual - torch.polar(torch.ones_like(wrong), wrong)).abs().max() > 1


def test_sparse_model_exposes_linear_ce_signature(model):
    from nemo_automodel.components.utils.model_utils import _supports_logits_to_keep

    assert _supports_logits_to_keep(model)
    output = model(torch.arange(12)[None], logits_to_keep=1, output_hidden_states=True)
    assert output.logits.shape == (1, 1, 40)
    assert output.hidden_states.shape == (1, 12, 32)


@pytest.mark.parametrize("moe_only", [False, True])
def test_native_activation_checkpointing_repeated_moe(moe_only):
    from nemo_automodel.components.moe.parallelizer import apply_ac

    model, fixture = _hf_fixture()
    reference = deepcopy(model)
    apply_ac(model, moe_only=moe_only, activation_checkpointing_scope="language")
    for version in (model, reference):
        output = version(fixture["input_ids"]).logits
        output.square().mean().backward()
        version.update_moe_gate_bias()
    actual = dict(model.named_parameters())
    oracle = dict(reference.named_parameters())
    # Compare public state FQNs through the native state_dict; internal checkpoint wrapper paths differ.
    for key, ref in reference.state_dict().items():
        if key.endswith("e_score_correction_bias"):
            torch.testing.assert_close(model.state_dict()[key], ref)
    for name, value in actual.items():
        expected = oracle[name.replace("_checkpoint_wrapped_module.", "")]
        assert (value.grad is None) == (expected.grad is None), name
        if expected.grad is not None:
            torch.testing.assert_close(value.grad, expected.grad, atol=2e-6, rtol=1e-5, msg=name)


def _pipeline_worker(rank, rendezvous):
    from datetime import timedelta

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    from nemo_automodel.components.distributed.pipelining.functional import (
        _precompute_stage_shapes,
        _use_static_pipeline_stage_metadata,
        pipeline_model,
    )

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=3, timeout=timedelta(seconds=90))
    try:
        mesh = init_device_mesh("cpu", (3,), mesh_dim_names=("pp",))
        full, fixture = _hf_fixture()
        ids = torch.cat([fixture["input_ids"].roll(i, dims=-1) for i in range(3)])
        labels = (ids + 3) % full.config.vocab_size

        def loss(logits, labels):
            """Compute summed CE on logits [batch, sequence, vocab] and labels [batch, sequence]."""
            return torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum")

        schedule, parts, first, last, stages = pipeline_model(
            deepcopy(full),
            mesh,
            moe_mesh=None,
            pp_axis_name="pp",
            dp_axis_names=(),
            layers_per_stage=None,
            pipeline_parallel_schedule="1f1b",
            pipeline_parallel_schedule_csv=None,
            microbatch_size=1,
            local_batch_size=3,
            device=torch.device("cpu"),
            loss_fn=loss,
        )
        (part,) = parts
        assert list(part.model.layers) == [["0"], ["1", "2"], ["3"]][rank]
        assert len(part.model.loop_damp_gates) == (2 if rank == 1 else 0)
        assert (part.model.visual is not None) == first
        _precompute_stage_shapes(
            stages, part.config, microbatch_size=1, seq_len=ids.shape[1], tensor_dtype=torch.float32
        )
        _use_static_pipeline_stage_metadata(schedule, stages)
        losses = []
        schedule.step(*((ids,) if first else ()), target=labels, losses=losses)
        reference = loss(full(ids).logits, labels)
        reference.backward()
        if last:
            torch.testing.assert_close(torch.stack(losses).sum(), reference.detach(), atol=2e-5, rtol=2e-6)
        params = dict(full.named_parameters())
        for name, p in part.named_parameters():
            expected = params[name].grad
            assert (p.grad is None) == (expected is None)
            if expected is not None:
                torch.testing.assert_close(p.grad, expected, atol=1e-5, rtol=2e-5, msg=name)
    finally:
        dist.destroy_process_group()


@pytest.mark.runtime_budget(
    30, hard_timeout=60, reason="Three CPU/Gloo ranks execute the native pipeline 1F1B schedule."
)
def test_native_pp3_recurrent_stage(tmp_path):
    torch.multiprocessing.spawn(_pipeline_worker, ((tmp_path / "pp3").as_uri(),), nprocs=3)


def test_raw_collater_boundaries_and_thd_explicit_mask_are_rejected(model):
    ids = torch.arange(19)[None]
    positions = torch.tensor([[0, 1, 2, 3, 4, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 0, 0, 0]])
    raw = dict(seq_lens=torch.tensor([[5, 8]]), seq_lens_padded=torch.tensor([[8, 11]]))
    with pytest.raises(ValueError, match="Prepare raw seq_lens"):
        model(ids, position_ids=positions, qkv_format="thd", **raw)
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[0, 10] = False
    with pytest.raises(ValueError, match="explicit attention_mask"):
        model(
            ids,
            position_ids=positions,
            qkv_format="thd",
            attention_mask=mask,
            cu_seqlens=torch.tensor([0, 5, 13]),
            cu_seqlens_padded=torch.tensor([0, 8, 19]),
        )


def test_native_cp1_sharder_preserves_internal_pack_padding():
    from nemo_automodel.components.distributed.context_parallel.sharder import ContextParallelSharder

    model, fixture = _hf_fixture()
    # Use prefixes of the reference example whose 4th and 5th index scores are distinct. A tie can produce
    # different valid top-k sets after padding changes the width of torch.topk's input.
    first, second = fixture["input_ids"][:, :5], fixture["input_ids"][:, :8]
    for anchor in ("scores.0", "scores.1"):
        scores = fixture[anchor][0, 4:8].sort(descending=True).values
        assert torch.all(scores[:, 3] > scores[:, 4])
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
    batch["input_ids"] = batch["input_ids"].clone()
    batch["input_ids"][:5] += 4
    torch.testing.assert_close(model(**batch).logits[:, 8:16], packed[:, 8:16], atol=0, rtol=0)


def test_native_cp1_sharder_preserves_pipeline_microbatch_boundaries(model):
    from nemo_automodel.components.distributed.context_parallel.sharder import ContextParallelSharder

    ids = torch.arange(12).repeat(2, 1)
    data = dict(
        input_ids=ids,
        labels=ids.clone(),
        position_ids=torch.arange(6).repeat(2, 2),
        seq_lens=torch.tensor([[4, 5], [5, 4]]),
        seq_lens_padded=torch.tensor([[6, 6], [7, 5]]),
        qkv_format="thd",
    )
    sharder = ContextParallelSharder(model=model, batch=data, device_mesh=None, num_chunks=2)
    _, chunks = sharder.shard(data)
    assert chunks["cu_seqlens"].tolist() == [[0, 4, 9], [0, 5, 9]]
    assert chunks["cu_seqlens_padded"].tolist() == [[0, 6, 12], [0, 7, 12]]
    assert chunks["input_ids"].shape == (2, 12)


@pytest.mark.parametrize(
    "media",
    [
        {"image_grid_thw": torch.tensor([[1, 2, 2]])},
        {"pixel_values": torch.randn(4, 12)},
        {"position_ids": torch.zeros(3, 1, 12, dtype=torch.long)},
    ],
)
def test_native_packed_sharder_refuses_multimodal_batches_before_projection(model, media):
    from nemo_automodel.components.distributed.context_parallel.sharder import ContextParallelSharder

    batch = dict(input_ids=torch.arange(12)[None], qkv_format="thd", **media)
    with pytest.raises(NotImplementedError, match="packed/CP training supports text only"):
        ContextParallelSharder(model=model, batch=batch, device_mesh=None)
