# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Part-by-part loading of a ModelOpt NVFP4 checkpoint into NVFP4-resident Nemotron V3 experts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from nemo_automodel.components.checkpoint.checkpointing import CheckpointingConfig
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.nemotron_v3.state_dict_adapter import NemotronV3StateDictAdapter
from nemo_automodel.components.moe.config import MoEConfig

_EXPERTS = 4
_HIDDEN = 256
_INTER = 128
_EXTRA_STATE = "model.layers.0.mixer.q_proj._extra_state"


def _make_adapter(storage_format: str = "nvfp4") -> NemotronV3StateDictAdapter:
    moe_config = MoEConfig(
        n_routed_experts=_EXPERTS,
        n_shared_experts=1,
        n_activated_experts=2,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="sigmoid",
        route_scale=1.0,
        dim=_HIDDEN,
        inter_dim=512,
        moe_inter_dim=_INTER,
        norm_topk_prob=False,
        expert_bias=False,
        expert_activation="relu2",
        dtype=torch.bfloat16,
    )
    backend = BackendConfig(linear="torch", attn="sdpa", rms_norm="torch", dispatcher="torch")
    adapter = NemotronV3StateDictAdapter(SimpleNamespace(num_hidden_layers=2), moe_config, backend)
    adapter.set_expert_storage_format(storage_format)
    return adapter


def _fp8(*shape: int) -> torch.Tensor:
    """E4M3 tensor of the given shape whose bytes avoid the NaN encodings."""
    return torch.randint(0, 100, shape, dtype=torch.uint8).view(torch.float8_e4m3fn)


def _make_checkpoint() -> dict[str, torch.Tensor]:
    """A two-layer checkpoint in ModelOpt layout: a Mamba layer with an FP8 projection and an MoE layer."""
    torch.manual_seed(0)
    checkpoint = {
        "backbone.embeddings.weight": torch.randn(8, 16, dtype=torch.bfloat16),
        "backbone.norm_f.weight": torch.randn(16, dtype=torch.bfloat16),
        "lm_head.weight": torch.randint(0, 256, (8, 8), dtype=torch.uint8),
        "lm_head.weight_scale": _fp8(8, 1),
        "lm_head.weight_scale_2": torch.tensor(0.5),
        "backbone.layers.0.norm.weight": torch.randn(16, dtype=torch.bfloat16),
        "backbone.layers.0.mixer.A_log": torch.randn(4, dtype=torch.float32),
        "backbone.layers.0.mixer.in_proj.weight": _fp8(8, 16),
        "backbone.layers.0.mixer.in_proj.weight_scale": torch.tensor(0.25),
        "backbone.layers.0.mixer.in_proj.input_scale": torch.tensor([2.0]),
        "backbone.layers.1.norm.weight": torch.randn(16, dtype=torch.bfloat16),
        "backbone.layers.1.mixer.gate.weight": torch.randn(_EXPERTS, 16, dtype=torch.float32),
    }
    for expert in range(_EXPERTS):
        for projection, rows, cols in (("up_proj", _INTER, _HIDDEN), ("down_proj", _HIDDEN, _INTER)):
            key = f"backbone.layers.1.mixer.experts.{expert}.{projection}"
            checkpoint[f"{key}.weight"] = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8)
            checkpoint[f"{key}.weight_scale"] = _fp8(rows, cols // 16)
            checkpoint[f"{key}.weight_scale_2"] = torch.tensor(1.0 + expert + (0.5 if projection == "up_proj" else 0))
    return checkpoint


def _clone(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.clone() for key, value in state.items()}


def _reference(checkpoint: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The native tensors that converting the whole checkpoint at once yields."""
    return _make_adapter().from_hf(_clone(checkpoint))


def _empty_model_state(reference: dict[str, torch.Tensor], device: str = "cpu") -> dict[str, torch.Tensor]:
    """Model tensors with the reference's names, shapes and dtypes, zero-filled, plus one backend bookkeeping entry."""
    state = {key: torch.zeros(value.shape, dtype=value.dtype, device=device) for key, value in reference.items()}
    state[_EXTRA_STATE] = torch.empty(0, dtype=torch.uint8, device=device)
    return state


def _assert_loaded(model_state: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]) -> None:
    assert set(model_state) == set(reference) | {_EXTRA_STATE}
    for key, expected in reference.items():
        assert model_state[key].dtype == expected.dtype, key
        assert model_state[key].shape == expected.shape, key
        # Compare bytes: E4M3 tensors have no equality operator.
        loaded = model_state[key].cpu().reshape(-1).view(torch.uint8)
        assert torch.equal(loaded, expected.reshape(-1).view(torch.uint8)), key


def _is_tensor_scale(checkpoint_key: str) -> bool:
    return ".mixer.experts." in checkpoint_key and checkpoint_key.endswith(".weight_scale_2")


def test_loads_shared_tensors_then_one_backbone_layer_at_a_time():
    checkpoint = _make_checkpoint()
    reference = _reference(checkpoint)
    model_state = _empty_model_state(reference)

    parts = _make_adapter().iter_checkpoint_load_parts(model_state)
    assert parts is not None

    requested: set[str] = set()
    completed: list[str] = []
    part_layers = []
    for part in parts:
        part_layers.append({key.split(".")[2] for key in part.model_keys if key.startswith("model.layers.")})
        assert not requested & set(part.checkpoint_tensors)
        requested |= set(part.checkpoint_tensors)
        completed.extend(part.model_keys)
        # Only the per-tensor expert scales change layout, so only they need storage of their own.
        assert part.temporary_checkpoint_keys == {key for key in part.checkpoint_tensors if _is_tensor_scale(key)}
        for checkpoint_key, destination in part.checkpoint_tensors.items():
            destination.copy_(checkpoint[checkpoint_key])
        part.finish()

    assert part_layers == [set(), {"0"}, {"1"}]
    assert requested == set(checkpoint)
    assert sorted(completed) == sorted(model_state)
    _assert_loaded(model_state, reference)
    assert model_state["model.layers.0.mixer._fp32_params.A_log"].dtype == torch.float32
    assert model_state["model.layers.1.mixer.experts.down_projs_global"].shape == (_EXPERTS, _HIDDEN)


def test_part_loader_reads_a_safetensors_checkpoint(tmp_path):
    checkpoint = _make_checkpoint()
    # ModelOpt also stores inference-only scales that the training model has no tensor for.
    inference_only = {
        "backbone.layers.1.mixer.experts.0.up_proj.input_scale": torch.tensor([1.0]),
        "backbone.layers.0.mixer.k_proj.k_scale": torch.tensor([0.125]),
    }
    save_file(checkpoint | inference_only, tmp_path / "model.safetensors")
    reference = _reference(checkpoint)
    model_state = _empty_model_state(reference)

    checkpointer = CheckpointingConfig(save_consolidated=False).build(0, 0, 0)
    try:
        reader = checkpointer._get_storage_reader(
            str(tmp_path), key_mapping=None, is_init_step=True, is_safetensors=True
        )
        checkpointer._load_model_in_parts(
            SimpleNamespace(uses_tied_lm_head=False, is_peft=False, model=[None]),
            _make_adapter().iter_checkpoint_load_parts(model_state),
            model_state,
            str(tmp_path),
            reader,
        )
    finally:
        checkpointer.close()

    _assert_loaded(model_state, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for GPU operations")
def test_gpu_expert_destinations_are_model_storage():
    checkpoint = _make_checkpoint()
    reference = _reference(checkpoint)
    model_state = _empty_model_state(reference, device="cuda")
    adapter = _make_adapter()

    for part in adapter.iter_checkpoint_load_parts(model_state):
        assert part.temporary_checkpoint_keys == {key for key in part.checkpoint_tensors if _is_tensor_scale(key)}
        for checkpoint_key, destination in part.checkpoint_tensors.items():
            destination.copy_(checkpoint[checkpoint_key])
        part.finish()

    _assert_loaded(model_state, reference)
    # Every destination registered as written in place was consumed by the part that registered it.
    assert not adapter._inplace_loaded_native_keys


@pytest.fixture
def one_rank(tmp_path):
    """A process group of one rank, as a single-GPU run has."""
    owned = not dist.is_initialized()
    if owned:
        dist.init_process_group("gloo", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1)
    yield
    if owned:
        dist.destroy_process_group()


def test_packed_experts_held_as_one_rank_dtensors_are_filled_through_their_local_shards(one_rank):
    checkpoint = _make_checkpoint()
    reference = _reference(checkpoint)
    model_state = _empty_model_state(reference)
    mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp_shard_cp",))
    packed_keys = [key for key in model_state if ".mixer.experts." in key]
    for key in packed_keys:
        model_state[key] = DTensor.from_local(model_state[key], mesh, [Shard(0)])
    adapter = _make_adapter()

    for part in adapter.iter_checkpoint_load_parts(model_state):
        assert part.temporary_checkpoint_keys == {key for key in part.checkpoint_tensors if _is_tensor_scale(key)}
        for checkpoint_key, destination in part.checkpoint_tensors.items():
            destination.copy_(checkpoint[checkpoint_key])
        part.finish()

    assert len(packed_keys) == 6
    for key in packed_keys:
        model_state[key] = model_state[key].to_local()
    _assert_loaded(model_state, reference)
    assert not adapter._inplace_loaded_native_keys


@pytest.mark.parametrize("case", ["bf16_experts", "expert_parallel_mesh", "mtp_layers", "several_ranks"])
def test_returns_none_outside_the_single_device_nvfp4_load(case, monkeypatch):
    model_state = _empty_model_state(_reference(_make_checkpoint()))
    adapter = _make_adapter("bf16" if case == "bf16_experts" else "nvfp4")
    device_mesh = Mock() if case == "expert_parallel_mesh" else None
    if case == "mtp_layers":
        model_state["mtp.layers.0.norm.weight"] = torch.zeros(16)
    if case == "several_ranks":
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

    assert adapter.iter_checkpoint_load_parts(model_state, device_mesh=device_mesh) is None
