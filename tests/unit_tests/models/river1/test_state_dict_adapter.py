# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.state_dict_adapter import River1StateDictAdapter

pytestmark = pytest.mark.cpu_only


def test_checkpoint_views_reach_model_storage():
    adapter = River1StateDictAdapter(River1Config(), BackendConfig())
    mapping = [
        ("model.embed_tokens.weight", "token_embed", False),
        ("lm_head.weight", "output_proj", True),
        ("model.layers.0.engram.table.weight", "layers.0.engram.table", False),
        ("model.layers.0.attn.w_q", "layers.0.attn.w_q", False),
        ("model.final.norm.weight", "final.norm.weight", False),
        ("model.layers.0.mlp.moe.gate.router", "layers.0.mlp.router", False),
        ("model.layers.0.mlp.moe.gate.router_bias", "layers.0.mlp.router_bias", False),
        ("model.layers.0.mlp.moe.fc1_latent_proj.0.weight", "layers.0.mlp.w_latent_down", True),
        ("model.layers.0.mlp.moe.fc1_latent_proj.1.weight", "layers.0.mlp.latent_norm.weight", False),
        ("model.layers.0.mlp.moe.fc2_latent_proj.weight", "layers.0.mlp.w_latent_up", True),
        ("model.layers.0.mlp.moe.experts.down_projs", "layers.0.mlp.expert_mlp.w_down", False),
        ("model.layers.0.shared.1.gate_proj.weight", "layers.0.shared.1.w_gate", True),
        ("model.layers.1.shared.0.down_proj.weight", "layers.1.shared.0.w_down", True),
    ]
    state = {native: torch.empty(3, 5) for native, _, _ in mapping}
    views = adapter.to_hf(state)
    assert set(views) == {hf for _, hf, _ in mapping}
    for index, (native, hf, transpose) in enumerate(mapping):
        expected = torch.arange(15).reshape(3, 5).float() + 20 * index
        views[hf].copy_(expected.T if transpose else expected)
        torch.testing.assert_close(state[native], expected)
    restored = adapter.from_hf({key: value.contiguous().clone() for key, value in views.items()})
    torch.testing.assert_close(restored, state)


def test_independent_expert_tensors_import_in_gate_up_order():
    adapter = River1StateDictAdapter(River1Config(), BackendConfig())
    gate = torch.arange(60).reshape(3, 4, 5)
    up = gate + 123
    result = adapter.from_hf({"layers.3.mlp.expert_mlp.w_up": up, "layers.3.mlp.expert_mlp.w_gate": gate})
    torch.testing.assert_close(result["model.layers.3.mlp.moe.experts.gate_and_up_projs"], torch.cat((gate, up), -1))


def _distributed_storage(rank: int, rendezvous: str):
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank)
    try:
        mesh = init_device_mesh("cpu", (2,))
        adapter = River1StateDictAdapter(River1Config(), BackendConfig())
        local = torch.empty(2 - rank, 4, 10)
        fused = DTensor.from_local(local, mesh, [Shard(0)], shape=torch.Size((3, 4, 10)), stride=(40, 10, 1))
        native = "model.layers.0.mlp.moe.experts.gate_and_up_projs"
        views = adapter.to_hf({native: fused})
        for suffix, start in [("gate", 0), ("up", 5)]:
            weight = views["layers.0.mlp.expert_mlp.w_" + suffix]
            assert weight.shape == (3, 4, 5)
            assert weight.placements == (Shard(0),)
            weight.to_local().fill_(rank + start)
            assert (local[..., start : start + 5] == rank + start).all()
        restored = adapter.from_hf(views)[native]
        assert restored.to_local().data_ptr() == local.data_ptr()
        torch.testing.assert_close(restored.to_local(), local)
    finally:
        dist.destroy_process_group()


def test_sharded_expert_checkpoint_views(tmp_path):
    mp.spawn(_distributed_storage, args=(f"file://{tmp_path}/rendezvous",), nprocs=2)


@pytest.mark.parametrize("linear_layout", [True, False])
def test_attention_checkpoint_layout_and_storage(linear_layout: bool) -> None:
    adapter = River1StateDictAdapter(River1Config(use_lora_projections=linear_layout), BackendConfig())
    for role in ("q", "k", "v", "o", "c"):
        native_leaf = f"{role}_proj.weight" if linear_layout else f"w_{role}"
        native_name = f"model.layers.3.attn.{native_leaf}"
        hf_name = f"layers.3.attn.w_{role}"
        checkpoint = torch.arange(15).reshape(3, 5)
        parameter = torch.zeros((5, 3) if linear_layout else (3, 5), dtype=checkpoint.dtype)
        read_destinations = adapter.to_hf({native_name: parameter}, for_checkpoint_load=True)
        assert set(read_destinations) == {hf_name}
        read_destinations[hf_name].copy_(checkpoint)
        torch.testing.assert_close(parameter, checkpoint.T if linear_layout else checkpoint)
        assert adapter.from_hf(read_destinations)[native_name].data_ptr() == parameter.data_ptr()
        torch.testing.assert_close(adapter.to_hf({native_name: parameter}), {hf_name: checkpoint})
        restored = adapter.from_hf({hf_name: checkpoint.clone()})
        torch.testing.assert_close(restored, {native_name: parameter})
