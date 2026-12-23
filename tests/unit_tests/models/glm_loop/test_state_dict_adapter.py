# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.glm_loop.config import GlmLoopTextConfig
from nemo_automodel.components.models.glm_loop.state_dict_adapter import GlmLoopStateDictAdapter
from nemo_automodel.components.moe.config import MoEConfig


@pytest.fixture
def adapter() -> GlmLoopStateDictAdapter:
    config = GlmLoopTextConfig()
    moe = MoEConfig(
        dim=6,
        inter_dim=8,
        moe_inter_dim=4,
        n_routed_experts=2,
        n_activated_experts=1,
        n_shared_experts=1,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="sigmoid",
        route_scale=2.5,
        norm_topk_prob=True,
    )
    return GlmLoopStateDictAdapter(config, moe, BackendConfig(experts="torch_mm", dispatcher="torch"))


def test_released_tensors_preserve_names_values_and_precision(adapter: GlmLoopStateDictAdapter) -> None:
    keys = {
        "model.language_model.embed_tokens.weight": "model.embed_tokens.weight",
        "loop_region_gate_1_0.weight": "model.loop_damp_gates.0.weight",
        "loop_region_gate_1_1.bias": "model.loop_damp_gates.1.bias",
        "model.language_model.norm.weight": "model.norm.weight",
        "model.language_model.layers.0.self_attn.indexer.k_norm.bias": "model.layers.0.self_attn.indexer.k_norm.bias",
        "model.language_model.layers.3.mlp.gate.e_score_correction_bias": "model.layers.3.mlp.gate.e_score_correction_bias",
        "model.visual.merger.proj.weight": "model.visual.merger.proj.weight",
        "lm_head.weight": "lm_head.weight",
    }
    hf = {
        k: torch.tensor([34.03125], dtype=torch.float32 if k.endswith("correction_bias") else torch.bfloat16)
        for k in keys
    }
    native = adapter.from_hf({**hf, "model.language_model.layers.78.eh_proj.weight": torch.ones(1)})
    assert set(native) == set(keys.values())
    assert all(native[native_key] is hf[hf_key] for hf_key, native_key in keys.items())
    assert adapter.to_hf(native, quantization=True) == hf


@pytest.fixture
def cpu_mesh(tmp_path: Path) -> Iterator[DeviceMesh]:
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "group").as_uri(), rank=0, world_size=1, timeout=timedelta(seconds=30)
    )
    try:
        yield init_device_mesh("cpu", (1,), mesh_dim_names=("ep",))
    finally:
        dist.destroy_process_group()


def test_dcp_split_expert_views_keep_native_tracking(adapter: GlmLoopStateDictAdapter, cpu_mesh: DeviceMesh) -> None:
    base = "model.layers.3.mlp.experts"
    native = {f"{base}.gate_and_up_projs": torch.zeros(2, 6, 8), f"{base}.down_projs": torch.zeros(2, 4, 6)}
    grouped = {key: distribute_tensor(value, cpu_mesh, [Shard(0)]) for key, value in native.items()}
    destinations = adapter.to_hf(grouped, quantization=True, for_checkpoint_load=True)
    for expert in range(2):
        for offset, projection in enumerate(["gate_proj", "up_proj", "down_proj"], 1):
            destinations[f"model.language_model.layers.3.mlp.experts.{expert}.{projection}.weight"].fill_(
                10 * expert + offset
            )
    assert not adapter.from_hf(destinations)
    assert adapter.view_loaded_native_keys == set(native)
    native = {key: value.to_local() for key, value in grouped.items()}
    for expert in range(2):
        assert torch.all(native[f"{base}.gate_and_up_projs"][expert, :, :4] == 10 * expert + 1)
        assert torch.all(native[f"{base}.gate_and_up_projs"][expert, :, 4:] == 10 * expert + 2)
        assert torch.all(native[f"{base}.down_projs"][expert] == 10 * expert + 3)


def test_peft_exports_hf_runtime_module_names(adapter: GlmLoopStateDictAdapter) -> None:
    base = "base_model.model.model."
    native = {
        base + "layers.3.mlp.experts.lora_gate_and_up_A": torch.randn(2, 6, 3),
        base + "layers.3.mlp.experts.lora_down_B": torch.randn(2, 3, 6),
        base + "loop_damp_gates.0.lora_A.weight": torch.randn(3, 6),
    }
    exported = adapter.to_hf(native)
    assert set(exported) == {
        base + "language_model.layers.3.mlp.experts.base_layer.lora_A.weight",
        base + "language_model.layers.3.mlp.experts.lora_B.weight",
        base + "language_model.loop_damp_gates.0.lora_A.weight",
    }
    assert adapter.map_peft_target_module_to_hf("model.loop_damp_gates.0") == "model.language_model.loop_damp_gates.0"
    restored = adapter.from_hf(exported)
    assert restored.keys() == native.keys()
    for key, expected in native.items():
        torch.testing.assert_close(restored[key], expected)
