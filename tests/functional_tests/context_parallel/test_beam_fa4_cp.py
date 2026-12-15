# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Beam FA4 window coverage and gradients across contiguous context shards."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

from nemo_automodel.components.models.beam.config import BeamConfig
from nemo_automodel.components.models.beam.layers import BeamAttention
from nemo_automodel.components.models.beam.model import BeamForCausalLM
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe.parallelizer import apply_cp


def _attention(layer: int, rope: str = "torch") -> BeamAttention:
    config = BeamConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=6,
        num_key_value_heads=1,
        head_dim=128,
        sliding_window=512,
        dtype=torch.bfloat16,
        layer_types=["sliding_attention", "full_attention"],
    )
    backend = BackendConfig(attn="fa4", linear="torch", rms_norm="torch", rope=rope, rope_fusion=False)
    return BeamAttention(config, layer, backend).cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for FlashAttention-4")
def test_beam_window_backpropagates_to_exactly_512_values() -> None:
    """An isolated gradient at query 1000 must reach keys 489 through 1000 exactly."""
    pytest.importorskip("flash_attn.cute")
    attention = _attention(0)
    with torch.no_grad():
        for projection in (attention.q_proj, attention.k_proj, attention.gate_proj, attention.v_proj, attention.o_proj):
            projection.weight.zero_()
        attention.v_proj.weight[0, 0] = 1
        attention.o_proj.weight[0, 0] = 1
    x = torch.zeros(1, 1003, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = attention(x, freqs_cis=torch.zeros_like(x, dtype=torch.float32))
    y[0, 1000, 0].backward()
    assert torch.equal(x.grad[0, :, 0].nonzero().flatten(), torch.arange(489, 1001, device="cuda"))


def _compare_shards(rank: int, rendezvous: str, rope: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(minutes=5)
    )
    try:
        mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("cp",))
        torch.manual_seed(168)
        # Include a local shard shorter than the 511 preceding keys, and nonzero offsets past SSMax's scale.
        for layer, length in [(0, 516), (0, 4100), (1, 4100)]:
            with torch.random.fork_rng(devices=[rank]):
                ref = _attention(layer)
            local = _attention(layer, rope)
            assert (local._quack_rotary is not None) == (rope == "quack" and layer == 0)
            for param, other in zip(ref.parameters(), local.parameters(), strict=True):
                assert torch.equal(param, other)
            local.setup_cp_attention(mesh)
            x = torch.randn(2, length, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            upstream = torch.randn_like(x)
            pos = torch.arange(length, device="cuda")[None] + torch.tensor([[0], [32767]], device="cuda")
            phases = pos[..., None] * 10000 ** (-torch.arange(0, 128, 2, device="cuda") / 128)
            tables = torch.cat((phases.cos(), phases.sin()), dim=-1)
            expected = ref(x, freqs_cis=tables, position_ids=pos)
            expected.backward(upstream)
            chunk = slice(rank * length // 2, (rank + 1) * length // 2)
            shard = x.detach()[:, chunk].clone().requires_grad_()
            result = local(shard, freqs_cis=tables[:, chunk], position_ids=pos[:, chunk])
            result.backward(upstream[:, chunk])
            pairs = [(result, expected[:, chunk]), (shard.grad, x.grad[:, chunk])]
            for actual, original in zip(local.parameters(), ref.parameters(), strict=True):
                dist.all_reduce(actual.grad)
                pairs.append((actual.grad, original.grad))
            # CP changes BF16 reduction order. QuACK also rounds the rotary gradient once per output.
            for actual, original in pairs:
                error = (actual.float() - original.float()).norm()
                assert error <= 0.015 * original.float().norm()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA GPUs for CP")
@pytest.mark.parametrize("rope", ["torch", "quack"])
def test_beam_fa4_cp2_matches_unsharded_attention(tmp_path: Path, rope: str) -> None:
    """Compare contiguous shards with an eager RoPE reference on two different absolute position ranges."""
    if rope == "quack":
        pytest.importorskip("quack.rotary")
    pytest.importorskip("flash_attn.cute")
    mp.spawn(_compare_shards, args=(str(tmp_path / "rendezvous"), rope), nprocs=2, join=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for QuACK")
def test_quack_requires_full_width_tables() -> None:
    """Reject tables whose shape could merge adjacent tokens."""
    pytest.importorskip("flash_attn.cute")
    pytest.importorskip("quack.rotary")
    attention = _attention(0, "quack")
    x = torch.zeros(1, 8, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="full-width"):
        attention(x, freqs_cis=torch.zeros(1, 8, 64, device="cuda"))


def _packed_isolation(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(minutes=5)
    )
    try:
        mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("cp",))
        # Rank one's first query is either 256 tokens inside doc 2 or exactly its first token.
        lengths = torch.tensor([[1792, 1536, 768], [2048, 1024, 1024]], device="cuda")
        ids = torch.stack([torch.repeat_interleave(torch.arange(1, 4, device="cuda"), row) for row in lengths])
        positions = torch.stack([torch.cat([torch.arange(n, device="cuda") for n in row]) for row in lengths.tolist()])
        for layer in ("sliding_attention", "full_attention"):
            torch.manual_seed(1637)
            config = BeamConfig(
                vocab_size=32,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=1,
                num_attention_heads=6,
                num_key_value_heads=1,
                head_dim=128,
                sliding_window=512,
                dtype=torch.bfloat16,
                layer_types=[layer],
            )
            backend = BackendConfig(attn="fa4", linear="torch", rms_norm="torch", rope="quack", rope_fusion=False)
            with torch.device("cuda"):
                model = BeamForCausalLM(config, backend=backend)
                model.initialize_weights()
            meta = dict(qkv_format="thd", seq_lens=lengths, seq_lens_padded=lengths)
            with torch.no_grad():
                reference = model(ids, position_ids=positions, **meta).logits.chunk(2, dim=1)[rank]
            apply_cp(model, mesh)
            local = ids.chunk(2, dim=1)[rank].contiguous()
            pos = positions.chunk(2, dim=1)[rank].contiguous()
            target = local == 2
            for packed in (True, False):
                # Removing only the document boundaries must make this check sensitive to leakage.
                kwargs = meta if packed else {}
                model.zero_grad(set_to_none=True)
                logits = model(local, position_ids=pos, **kwargs).logits
                logits[:, :, 2][target].sum().backward()
                grad = model.get_input_embeddings().weight.grad.float()
                dist.all_reduce(grad)
                with torch.no_grad():
                    other = model(local.masked_fill(local == 1, 4), position_ids=pos, **kwargs).logits
                changed = (other[target] - logits[target]).detach().abs().sum()
                dist.all_reduce(changed)
                assert grad[2].norm() > 0
                if packed:
                    assert (logits - reference).norm() <= 0.01 * reference.norm()
                    assert changed == 0 and grad[1].norm() == 0
                else:
                    assert changed > 0 and grad[1].norm() > 0
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA GPUs for CP")
def test_packed_beam_cp2_documents_are_isolated(tmp_path: Path) -> None:
    """Unused full-prefix and halo keys receive exactly zero gradient across documents."""
    pytest.importorskip("quack.rotary")
    pytest.importorskip("flash_attn.cute")
    mp.spawn(_packed_isolation, args=(str(tmp_path / "packed"),), nprocs=2, join=True)
