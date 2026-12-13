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

"""A checkpoint load writes Step3p5 expert weights in place instead of through copies of them."""

import os
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from safetensors.torch import load_file, save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from nemo_automodel.components.checkpoint._backports.hf_storage import _HuggingFaceStorageReader
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.step3p5.state_dict_adapter import Step3p5StateDictAdapter
from nemo_automodel.components.moe.config import MoEConfig

pytestmark = pytest.mark.cpu_only

N_EXPERTS = 4
HIDDEN = 64
INTER = 32
GATE_AND_UP = "model.layers.0.moe.experts.gate_and_up_projs"
DOWN = "model.layers.0.moe.experts.down_projs"
HF_GATE = "model.layers.0.moe.gate_proj.weight"
HF_UP = "model.layers.0.moe.up_proj.weight"
HF_DOWN = "model.layers.0.moe.down_proj.weight"


def _adapter() -> Step3p5StateDictAdapter:
    moe_config = MoEConfig(
        n_routed_experts=N_EXPERTS,
        n_shared_experts=0,
        n_activated_experts=2,
        n_expert_groups=0,
        n_limited_groups=0,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="sigmoid",
        route_scale=1.0,
        dim=HIDDEN,
        inter_dim=2 * HIDDEN,
        moe_inter_dim=INTER,
        norm_topk_prob=True,
        dtype=torch.bfloat16,
    )
    backend = BackendConfig(linear="torch", attn="sdpa", rms_norm="torch", dispatcher="torch")
    return Step3p5StateDictAdapter(SimpleNamespace(), moe_config, backend, dtype=torch.bfloat16)


def _checkpoint() -> dict[str, torch.Tensor]:
    """HF expert tensors: gate/up [experts, intermediate, hidden], down [experts, hidden, intermediate]."""
    generator = torch.Generator().manual_seed(0)
    return {
        HF_GATE: torch.randn(N_EXPERTS, INTER, HIDDEN, generator=generator).bfloat16(),
        HF_UP: torch.randn(N_EXPERTS, INTER, HIDDEN, generator=generator).bfloat16(),
        HF_DOWN: torch.randn(N_EXPERTS, HIDDEN, INTER, generator=generator).bfloat16(),
    }


def _is_same_tensor_memory(tensor: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``tensor`` addresses exactly the elements of ``weight``, in the same layout."""
    return (
        tensor.data_ptr() == weight.data_ptr()
        and tensor.shape == weight.shape
        and tensor.stride() == weight.stride()
        and tensor.dtype == weight.dtype
    )


def test_load_writes_into_the_expert_weights_and_from_hf_returns_them() -> None:
    adapter = _adapter()
    checkpoint = _checkpoint()
    gate_and_up = torch.zeros(N_EXPERTS, HIDDEN, 2 * INTER, dtype=torch.bfloat16)
    down = torch.zeros(N_EXPERTS, INTER, HIDDEN, dtype=torch.bfloat16)

    destinations = adapter.to_hf({GATE_AND_UP: gate_and_up, DOWN: down}, for_checkpoint_load=True)
    for key, weight in ((HF_GATE, gate_and_up), (HF_UP, gate_and_up), (HF_DOWN, down)):
        assert destinations[key].untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
        destinations[key].copy_(checkpoint[key])  # The write DCP makes into each destination.
    converted = adapter.from_hf(destinations)

    reference = adapter.from_hf({key: tensor.clone() for key, tensor in checkpoint.items()})
    for key, weight in ((GATE_AND_UP, gate_and_up), (DOWN, down)):
        assert _is_same_tensor_memory(converted[key], weight)
        torch.testing.assert_close(weight, reference[key], rtol=0, atol=0)


def test_export_tensors_are_contiguous_copies() -> None:
    adapter = _adapter()
    gate_and_up = torch.zeros(N_EXPERTS, HIDDEN, 2 * INTER, dtype=torch.bfloat16)
    down = torch.zeros(N_EXPERTS, INTER, HIDDEN, dtype=torch.bfloat16)

    exported = adapter.to_hf({GATE_AND_UP: gate_and_up, DOWN: down})

    for key, weight in ((HF_GATE, gate_and_up), (HF_UP, gate_and_up), (HF_DOWN, down)):
        assert exported[key].is_contiguous()
        assert exported[key].untyped_storage().data_ptr() != weight.untyped_storage().data_ptr()


def test_from_hf_concatenates_gate_and_up_that_are_not_halves_of_one_weight() -> None:
    """Sharing a buffer is not enough: gate and up must be the two halves of the fused weight's last axis."""
    adapter = _adapter()
    checkpoint = _checkpoint()
    one_buffer = torch.stack([checkpoint[HF_GATE], checkpoint[HF_UP]])

    converted = adapter.from_hf({HF_GATE: one_buffer[0], HF_UP: one_buffer[1]})

    expected = torch.cat([checkpoint[HF_GATE].transpose(1, 2), checkpoint[HF_UP].transpose(1, 2)], dim=-1)
    torch.testing.assert_close(converted[GATE_AND_UP], expected, rtol=0, atol=0)
    assert converted[GATE_AND_UP].untyped_storage().data_ptr() != one_buffer.untyped_storage().data_ptr()


def _load_ep_shards_in_place(rank: int, world_size: int, init_file: str, model_path: str) -> None:
    """Read this rank's experts from a safetensors checkpoint straight into its expert weights."""
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("ep",))
        adapter = _adapter()
        local_experts = N_EXPERTS // world_size
        gate_and_up = torch.full((local_experts, HIDDEN, 2 * INTER), -1.0, dtype=torch.bfloat16)
        down = torch.full((local_experts, INTER, HIDDEN), -1.0, dtype=torch.bfloat16)
        native = {
            GATE_AND_UP: DTensor.from_local(gate_and_up, mesh, [Shard(0)]),
            DOWN: DTensor.from_local(down, mesh, [Shard(0)]),
        }

        destinations = adapter.to_hf(native, device_mesh=mesh, for_checkpoint_load=True)
        assert destinations[HF_GATE].shape == (N_EXPERTS, INTER, HIDDEN)
        assert destinations[HF_DOWN].shape == (N_EXPERTS, HIDDEN, INTER)
        for key, weight in ((HF_GATE, gate_and_up), (HF_UP, gate_and_up), (HF_DOWN, down)):
            assert destinations[key].to_local().untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
        dcp.load(destinations, checkpoint_id=model_path, storage_reader=_HuggingFaceStorageReader(model_path))
        converted = adapter.from_hf(destinations, device_mesh=mesh)

        checkpoint = load_file(os.path.join(model_path, "model.safetensors"))
        experts = slice(rank * local_experts, (rank + 1) * local_experts)
        expected_gate_and_up = torch.cat(
            [checkpoint[HF_GATE][experts].transpose(1, 2), checkpoint[HF_UP][experts].transpose(1, 2)], dim=-1
        )
        torch.testing.assert_close(gate_and_up, expected_gate_and_up, rtol=0, atol=0)
        torch.testing.assert_close(down, checkpoint[HF_DOWN][experts].transpose(1, 2), rtol=0, atol=0)
        for key, weight, shape in (
            (GATE_AND_UP, gate_and_up, (N_EXPERTS, HIDDEN, 2 * INTER)),
            (DOWN, down, (N_EXPERTS, INTER, HIDDEN)),
        ):
            assert converted[key].shape == shape
            assert converted[key].placements == (Shard(0),)
            assert _is_same_tensor_memory(converted[key].to_local(), weight)
    finally:
        dist.destroy_process_group()


def test_ep_load_reads_local_experts_into_the_expert_weights(tmp_path) -> None:
    """Two EP ranks load disjoint expert slices without copying either the checkpoint or the weights."""
    model_path = tmp_path / "model"
    model_path.mkdir()
    save_file(_checkpoint(), model_path / "model.safetensors")

    mp.spawn(
        _load_ep_shards_in_place,
        args=(2, str(tmp_path / "dist_init"), str(model_path)),
        nprocs=2,
        join=True,
    )
