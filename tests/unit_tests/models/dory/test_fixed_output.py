# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks for Dory's route-free packed output groups and grouped checkpoint replay."""

import copy
from itertools import accumulate
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.dory import DoryConfig, DoryForCausalLM
from nemo_automodel.components.models.dory._fixed_output_layout import _build_output_groups


def _config(*, attention: bool = False, hopper_geometry: bool = False) -> DoryConfig:
    return DoryConfig(
        vocab_size=32,
        hidden_size=512 if hopper_geometry else (64 if attention else 16),
        intermediate_size=1024 if hopper_geometry else (128 if attention else 32),
        num_attention_heads=16 if hopper_geometry else (2 if attention else 1),
        num_key_value_heads=4 if hopper_geometry else 1,
        head_dim=256 if hopper_geometry else (32 if attention else 16),
        num_hidden_layers=6,
        n_input_layers=2,
        n_recurrent_layers=2,
        n_output_layers=2,
        n_recurrent_loops=2,
        layer_types=["full_attention", "mlp"] * 3 if attention else ["mlp"] * 6,
    )


def _packed(lengths: tuple[int, ...], device: torch.device):
    return {
        "qkv_format": "thd",
        "position_ids": torch.cat([torch.arange(n, device=device) for n in lengths]),
        "cu_seqlens": torch.tensor(tuple(accumulate(lengths, initial=0)), dtype=torch.int32, device=device),
        "max_seqlen": max(lengths),
    }


def test_fixed_groups_partition_complete_documents():
    offsets = (0, 3, 7, 10, 14, 16)
    groups = _build_output_groups(offsets, 8, 2)
    assert groups is not None
    assert torch.equal(torch.cat([group.indices for group in groups]).sort().values, torch.arange(16))
    for group in groups:
        assert group.offsets.tolist()[0] == 0 and group.offsets.tolist()[-1] == 8
        for start, end in zip(group.offsets[:-1].tolist(), group.offsets[1:].tolist(), strict=True):
            actual = group.indices[start:end]
            assert actual[0].item() in offsets and actual[-1].item() + 1 in offsets


@pytest.mark.parametrize(
    "lengths, split, allow_split, padded",
    [
        ((3, 4, 3, 4, 2), True, True, False),
        ((3, 4, 3, 4, 2), False, False, False),
        ((5, 5, 6), False, True, False),
        ((3, 4, 3, 4), False, True, False),
        ((3, 4, 3, 4, 2), False, True, True),
    ],
)
def test_fixed_output_matches_whole_pack(lengths, split, allow_split, padded):
    torch.manual_seed(7)
    device = torch.device("cpu")
    model = DoryForCausalLM(_config(), BackendConfig(attn="te", linear="torch"), checkpoint_group_size=2).train()
    ref = copy.deepcopy(model)
    batch = _packed(lengths, device)
    if padded:
        # MLP-only model uses no attention, so the fallback can test the
        # schedule veto without running a CUDA padded attention kernel.
        batch["cu_seqlens_padded"] = batch["cu_seqlens"] + 1
    tokens = sum(lengths)
    x = torch.randn(tokens, model.config.hidden_size, requires_grad=True)
    xref = x.detach().clone().requires_grad_()
    targets = torch.full((tokens,), -100)
    targets[:3] = torch.tensor([1, 2, 3])
    scale = torch.tensor(1 / 3)

    def loss(net, hidden, labels):
        if bool(labels.eq(-100).all()):
            return hidden.new_zeros((), dtype=torch.float32)
        return F.cross_entropy(net.lm_head(hidden).float(), labels, reduction="sum")

    expected = ref(inputs_embeds=xref, compute_logits=False, output_hidden_states=True, **batch)
    expected_loss = loss(ref, expected["hidden_states"][-1], targets)
    (expected_loss * scale).backward()
    step = model.fixed_output_step(group_rows=8, group_count=2, allow_split=allow_split)
    with step:
        output = model(inputs_embeds=x, compute_logits=False, fixed_output_step=step, **batch)
        assert ("fixed_output_prefix" in output) == split
        if split:
            result = step.backward_tails(
                output["fixed_output_prefix"],
                targets=targets,
                scale=scale,
                loss_sum=lambda hidden, labels: loss(model, hidden, labels),
            )
            total, final = result.local_loss_sum, result.prefix_loss
        else:
            step.finish_full_forward()
            assert len(output["hidden_states"]) == 1
            total = loss(model, output["hidden_states"][0], targets)
            final = total * scale
    if split:
        with step.outer_backward():
            final.backward()
    else:
        final.backward()

    torch.testing.assert_close(total, expected_loss)
    torch.testing.assert_close(x.grad, xref.grad, atol=3e-6, rtol=3e-5)
    for (name, param), ref_param in zip(model.named_parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(param.grad, ref_param.grad, atol=3e-6, rtol=3e-5, msg=name)


@pytest.mark.run_only_on("GPU")
@pytest.mark.parametrize(
    ("compiled", "fused"),
    [
        pytest.param(False, False, id="eager"),
        pytest.param(True, False, id="compiled"),
        pytest.param(False, True, id="fused-hopper"),
    ],
)
def test_fixed_output_matches_packed_bf16_attention(compiled, fused, monkeypatch):
    pytest.importorskip("transformer_engine.pytorch")
    torch.manual_seed(15)
    device = torch.device("cuda")
    if fused and torch.cuda.get_device_capability(device) != (9, 0):
        pytest.skip("The fused dispatch requires Hopper")

    if fused:
        pytest.importorskip("triton")
    config = _config(attention=True, hopper_geometry=fused)
    backend = BackendConfig(attn="te", linear="torch")
    model = DoryForCausalLM(
        config,
        backend,
        checkpoint_group_size=2,
        max_pinned_checkpoint_bytes=64 * config.hidden_size * 2 if fused else 0,
        fuse_packed_rotary_norm=fused,
    ).to(device=device, dtype=torch.bfloat16)
    reference = DoryForCausalLM(config, backend, checkpoint_group_size=2).to(device=device, dtype=torch.bfloat16)
    reference.load_state_dict(model.state_dict())
    if compiled:
        # The trainer keeps the phase orchestration eager and can compile its output block.
        model.backbone.layers[-1].compile(fullgraph=True)
    batch = _packed((8, 12, 4, 8, 16, 16), device)
    inputs = torch.randn(64, config.hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
    expected_inputs = inputs.detach().clone().requires_grad_()
    targets = torch.arange(64, device=device) % model.config.vocab_size
    targets[48:] = -100
    scale = torch.tensor(1 / 48, device=device)

    def loss(net, hidden, labels):
        return F.cross_entropy(net.lm_head(hidden).float(), labels, reduction="sum")

    expected = reference(inputs_embeds=expected_inputs, compute_logits=False, output_hidden_states=True, **batch)[
        "hidden_states"
    ][-1]
    expected_loss = loss(reference, expected, targets)
    (expected_loss * scale).backward()
    fused_launch = None
    if fused:
        from nemo_automodel.components.models.dory import packed_rotary_norm as rotary

        fused_launch = Mock(wraps=rotary.packed_rotary_norm)
        monkeypatch.setattr(rotary, "packed_rotary_norm", fused_launch)

    step = model.fixed_output_step(group_rows=16)
    with step:
        prefix = model(inputs_embeds=inputs, compute_logits=False, fixed_output_step=step, **batch)[
            "fixed_output_prefix"
        ]
        if fused_launch is not None:
            assert fused_launch.call_args_list
            assert all(call.args[0].shape[0] == 64 for call in fused_launch.call_args_list)
            fused_launch.reset_mock()
        actual = step.backward_tails(
            prefix, targets=targets, scale=scale, loss_sum=lambda hidden, labels: loss(model, hidden, labels)
        )
    if fused_launch is not None:
        assert [call.args[0].shape[0] for call in fused_launch.call_args_list] == [16] * 8
        fused_launch.reset_mock()
    with step.outer_backward():
        actual.prefix_loss.backward()
    if fused_launch is not None:
        assert fused_launch.call_args_list
        assert all(call.args[0].shape[0] == 64 for call in fused_launch.call_args_list)
    torch.testing.assert_close(actual.local_loss_sum, expected_loss, atol=0.04, rtol=4e-3)
    torch.testing.assert_close(inputs.grad, expected_inputs.grad, atol=2e-4, rtol=3e-2)
    for (name, param), expected_param in zip(model.named_parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(param.grad, expected_param.grad, atol=3e-3, rtol=4e-2, msg=name)


def _track_pinned_inputs(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the actual pinned copies made by the checkpoint hooks."""
    original = torch.autograd.graph.save_on_cpu
    pinned_inputs = []

    class TrackPinnedInputs(original):
        def __init__(self, pin_memory=False):
            super().__init__(pin_memory=pin_memory)
            hook = self.pack_hook

            def pack(tensor):
                saved = hook(tensor)
                if tensor.nbytes:
                    assert saved[1].is_pinned()
                    pinned_inputs.append(tensor.nbytes)
                return saved

            self.pack_hook = pack

    monkeypatch.setattr(torch.autograd.graph, "save_on_cpu", TrackPinnedInputs)
    return pinned_inputs


def test_checkpoint_input_budget_is_per_forward(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each outstanding forward can pin one boundary across all recurrent visits."""
    torch.manual_seed(13)
    pinned_inputs = _track_pinned_inputs(monkeypatch)
    target = torch.device("cuda" if device == "GPU" else "cpu")
    config = _config()
    ids = torch.arange(16, device=target).view(2, 8)
    reference = DoryForCausalLM(config, checkpoint_group_size=2)
    limit = ids.numel() * config.hidden_size * reference.backbone.embeddings.weight.element_size()
    model = DoryForCausalLM(config, checkpoint_group_size=2, max_pinned_checkpoint_bytes=limit)
    model.load_state_dict(reference.state_dict(), strict=True)

    def run(net):
        net.to(target)
        first = net(ids).logits
        second = net(ids.flip(1)).logits
        (first.square().mean() + second.square().mean()).backward()
        return first.detach(), second.detach()

    expected = run(reference)
    assert pinned_inputs == []
    torch.testing.assert_close(run(model), expected, atol=0, rtol=0)
    assert pinned_inputs == ([limit, limit] if target.type == "cuda" else [])
    for param, ref in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(param.grad, ref.grad, atol=0, rtol=0)


@pytest.mark.run_only_on("GPU")
@pytest.mark.parametrize("offload", [False, True])
@pytest.mark.parametrize("frozen_embeddings", [False, True], ids=["trainable", "frozen"])
@pytest.mark.parametrize("cache_attention", [False, True], ids=["recompute", "cache"])
def test_delayed_fp8_consumes_checkpoint_inputs_without_advancing_amax(
    offload: bool, frozen_embeddings: bool, cache_attention: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    te = pytest.importorskip("transformer_engine.pytorch")
    from transformer_engine.common.recipe import DelayedScaling
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    available, reason = FP8GlobalStateManager.is_fp8_available()
    if not available:
        pytest.skip(reason)
    torch.manual_seed(13)
    device = torch.device("cuda")
    config = _config(attention=True)
    backend = BackendConfig(attn="te", linear="te", rope_fusion=False)
    ids = torch.arange(32, device=device).view(1, 32)
    packed = _packed((16, 16), device)
    recipe = DelayedScaling(amax_history_len=8, reduce_amax=False)
    # One full BF16 boundary. Earlier groups take it, later groups remain on device.
    limit = ids.numel() * config.hidden_size * 2
    pinned_inputs = _track_pinned_inputs(monkeypatch)

    def build(groups, budget=0):
        model = (
            DoryForCausalLM(
                config,
                backend,
                checkpoint_group_size=groups,
                max_pinned_checkpoint_bytes=budget,
                cache_full_attention=cache_attention and groups > 0,
            )
            .cuda()
            .bfloat16()
        )
        model.backbone.embeddings.weight.requires_grad_(not frozen_embeddings)
        return model

    def histories(model):
        return {
            name: (
                module.fp8_meta["scaling_fwd"].scale.clone(),
                module.fp8_meta["scaling_fwd"].amax_history.clone(),
            )
            for name, module in model.named_modules()
            if isinstance(module, te.Linear)
        }

    def update(model):
        with te.autocast(enabled=True, recipe=recipe):
            logits = model(ids, **packed).logits
        after_forward = histories(model)
        logits.float().square().mean().backward()
        torch.testing.assert_close(histories(model), after_forward, atol=0, rtol=0)
        return logits.detach(), {name: param.grad for name, param in model.named_parameters()}, after_forward

    FP8GlobalStateManager.reset()
    try:
        warmup = build(0)
        with te.autocast(enabled=True, recipe=recipe):
            warmup_logits = warmup((ids + 7) % config.vocab_size, **packed).logits
        warmup_logits.float().square().mean().backward()
        first = warmup.backbone.layers[0].mixer
        first.q_proj.fp8_meta["scaling_fwd"].scale[0].fill_(2)
        first.k_proj.fp8_meta["scaling_fwd"].scale[0].fill_(16)
        saved = copy.deepcopy(warmup.state_dict())

        def restore(groups, budget=0):
            FP8GlobalStateManager.reset()
            model = build(groups, budget)
            # The extra state was generated above by the locally installed TE.
            with monkeypatch.context() as environment:
                environment.setenv("NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE", "1")
                model.load_state_dict(saved)
            first = model.backbone.layers[0].mixer
            assert first.q_proj.fp8_meta["scaling_fwd"].scale[0].item() == 2
            assert first.k_proj.fp8_meta["scaling_fwd"].scale[0].item() == 16
            return model

        expected = update(restore(0))
        candidate = restore(2, limit if offload else 0)
        actual = update(candidate)
        torch.testing.assert_close(actual[:2], expected[:2], atol=5e-4, rtol=3e-3)
        torch.testing.assert_close(actual[2], expected[2], atol=0, rtol=0)
        assert pinned_inputs == ([limit] if offload else [])
        if frozen_embeddings:
            assert candidate.backbone.embeddings.weight.grad is None
    finally:
        FP8GlobalStateManager.reset()


@pytest.mark.run_only_on("CPU")
def test_fsdp_fixed_output_admits_and_falls_back_across_ranks(tmp_path):
    torch.multiprocessing.spawn(_fsdp_worker, args=(str(tmp_path / "store"), True), nprocs=2, join=True)


@pytest.mark.run_only_on("CPU")
def test_fsdp_fixed_output_rejects_root_owned_lm_head(tmp_path):
    torch.multiprocessing.spawn(_fsdp_worker, args=(str(tmp_path / "store"), False), nprocs=2, join=True)


def _fsdp_worker(rank, store, shard_head):
    from datetime import timedelta

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", world_size=2, rank=rank, timeout=timedelta(seconds=30)
    )
    try:
        torch.manual_seed(12)
        device = torch.device("cpu")
        backend = BackendConfig(attn="te", linear="torch")
        config = _config()
        model = DoryForCausalLM(
            config, backend, checkpoint_group_size=2, truncation_depth=1, fsdp_root_layers=[2, 3]
        ).train()
        reference = copy.deepcopy(model)
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp_shard",))
        for block in model.backbone.layers[4:]:
            fully_shard(block, mesh=mesh)
        if shard_head:
            fully_shard(model.lm_head, mesh=mesh)
        fully_shard(model, mesh=mesh, reshard_after_forward=False)
        if not shard_head:
            with pytest.raises(ValueError, match="separately FSDP-sharded LM head"):
                model.fixed_output_step(group_rows=8, group_count=2)
            # The same model can still train through the regular whole-pack entry point.
            inputs = torch.randn(16, config.hidden_size)
            output = model(inputs_embeds=inputs, **_packed((8, 8), device))
            output.logits.float().square().mean().backward()
            assert model.lm_head.weight.grad is not None
            return

        optimizer, ref_optimizer = [torch.optim.SGD(net.parameters(), lr=0.005) for net in (model, reference)]
        generator = torch.Generator().manual_seed(213 + rank)
        targets = torch.full((16,), -100)
        if rank == 0:
            targets[:3] = torch.tensor([1, 2, 3])

        def loss(net, hidden, labels):
            return F.cross_entropy(net.lm_head(hidden).float(), labels, reduction="sum")

        for split in (True, False, True):
            optimizer.zero_grad(set_to_none=True)
            ref_optimizer.zero_grad(set_to_none=True)
            lengths = (3, 4, 3, 4, 2) if split or rank == 0 else (5, 5, 6)
            batch = _packed(lengths, device)
            x = torch.randn(16, 16, generator=generator, requires_grad=True)
            xref = x.detach().clone().requires_grad_()
            depth = rank + 1
            scale = torch.tensor(2 / 3)  # FSDP averages over the two ranks.
            expected = reference(
                inputs_embeds=xref, num_loops=depth, compute_logits=False, output_hidden_states=True, **batch
            )
            expected_loss = loss(reference, expected["hidden_states"][-1], targets)
            (expected_loss * scale).backward()

            step = model.fixed_output_step(group_rows=8, group_count=2)
            with step:
                output = model(inputs_embeds=x, num_loops=depth, compute_logits=False, fixed_output_step=step, **batch)
                assert ("fixed_output_prefix" in output) == split
                if split:
                    result = step.backward_tails(
                        output["fixed_output_prefix"],
                        targets=targets,
                        scale=scale,
                        loss_sum=lambda hidden, labels: loss(model, hidden, labels),
                    )
                    total, final = result.local_loss_sum, result.prefix_loss
                else:
                    step.finish_full_forward()
                    total = loss(model, output["hidden_states"][-1], targets)
                    final = total * scale
            if split:
                with step.outer_backward():
                    final.backward()
            else:
                final.backward()

            torch.testing.assert_close(total, expected_loss, atol=3e-6, rtol=3e-5)
            torch.testing.assert_close(x.grad, xref.grad, atol=3e-6, rtol=3e-5)
            for (name, param), ref_param in zip(model.named_parameters(), reference.parameters(), strict=True):
                if ref_param.grad is None:
                    assert param.grad is None, name
                    continue
                dist.all_reduce(ref_param.grad)
                ref_param.grad.div_(2)
                torch.testing.assert_close(param.grad.full_tensor(), ref_param.grad, atol=3e-6, rtol=3e-5, msg=name)
            optimizer.step()
            ref_optimizer.step()
            for (name, param), ref_param in zip(model.named_parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(param.full_tensor(), ref_param, atol=3e-6, rtol=3e-5, msg=name)
    finally:
        dist.destroy_process_group()
