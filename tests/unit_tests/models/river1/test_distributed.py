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

"""River-1 FSDP placement, mixed precision and pipeline stage boundaries."""

import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import load_file, save_file
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, Shard

from nemo_automodel.components.checkpoint.config import CheckpointingConfig
from nemo_automodel.components.distributed.config import FSDP2Config
from nemo_automodel.components.distributed.mesh import MeshContext
from nemo_automodel.components.distributed.parallelizer_utils import fully_shard_by_dtype
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.river1 import fsdp
from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.engram import River1Engram
from nemo_automodel.components.models.river1.layers import River1FinalMHC, River1MHC
from nemo_automodel.components.models.river1.model import River1ForCausalLM
from nemo_automodel.components.models.river1.moe import River1Gate

pytestmark = pytest.mark.cpu_only


def _check_owner_placement(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        config = River1Config(
            hidden_size=4,
            mhc_streams=2,
            engram_config={"dim": 3, "heads": 1, "max_ngram": 4, "layers": [1], "table_rows": {"1": 9}},
        )
        for pp_size in (1, 2):
            mesh = init_device_mesh("cpu", (pp_size, 2 // pp_size), mesh_dim_names=("pp", "dp_cp"))
            context = MeshContext(device_mesh=mesh, strategy_config=FSDP2Config())
            stage = nn.Module()
            stage.engram = River1Engram(config, 1)
            stage.expert = nn.Parameter(torch.ones(4))
            assert stage.engram.table.weight.numel() == 0
            fsdp.PARALLELIZER._prepare_model(stage, context)
            weight = stage.engram.table.weight
            assert fsdp.engram_owner_parameters(stage) == {weight}
            assert weight.shape == (9, 3) and weight.placements == (Shard(0),)
            assert weight.to_local().shape == ((5 - rank) if pp_size == 1 else 9, 3)
            assert dist.get_process_group_ranks(weight.device_mesh.get_group()) == ([0, 1] if pp_size == 1 else [rank])
            expert = stage.expert
            fsdp.PARALLELIZER._fully_shard_module(
                stage,
                mesh=mesh["dp_cp"],
                mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16),
                ignored_params={expert},
            )
            assert stage.engram.table.weight is weight
            assert stage.expert is expert
            assert isinstance(stage.engram.wkv, DTensor)
    finally:
        dist.destroy_process_group()


def test_stage_local_owner_dtensor_survives_fsdp(tmp_path: Path) -> None:
    mp.spawn(_check_owner_placement, (f"file://{tmp_path / 'store'}",), nprocs=2, join=True)


def test_fp32_units_preserve_activation_dtype() -> None:
    config = River1Config(hidden_size=8, mhc_streams=2, num_experts=4, num_experts_per_token=2)
    stage = nn.ModuleList([River1MHC(config), River1FinalMHC(config), River1Gate(config, 0), River1Gate(config, 1)])
    with patch.object(fsdp, "fully_shard") as shard:
        fsdp.PARALLELIZER._fully_shard_module(
            stage, mesh=None, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16)
        )
    calls = {call.args[0]: call.kwargs["mp_policy"] for call in shard.call_args_list}
    for module in stage[:3]:
        assert calls[module].param_dtype is torch.float32
        assert calls[module].reduce_dtype is torch.float32
        assert not calls[module].cast_forward_inputs
        assert calls[module].output_dtype is None
    assert stage[3] not in calls
    assert calls[stage].param_dtype is torch.bfloat16


def test_bf16_block_fsdp_keeps_only_initial_router_in_fp32(tiny_config: River1Config, tmp_path: Path) -> None:
    """Exercise EP's block-local dtype grouping after native River-1 mesh preparation."""
    tiny_config.dtype = torch.bfloat16
    model = River1ForCausalLM(
        tiny_config, backend=BackendConfig(attn="sdpa", linear="torch", experts="torch", dispatcher="torch")
    )
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'router-store'}", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))
        model.parallelizer._prepare_model(model, MeshContext(device_mesh=mesh, strategy_config=FSDP2Config()))
        for layer_idx, layer in model.model.layers.items():
            fully_shard_by_dtype(
                layer,
                mesh,
                MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
                offload_policy=None,
                fp32_compute_module_names=tuple(model._keep_in_fp32_modules_strict),
                ignored_params=set(layer.moe.experts.parameters()),
                model_parallelizer=model.parallelizer,
            )
            gate = layer.moe.gate
            expected = torch.float32 if layer_idx == "0" else torch.bfloat16
            assert isinstance(gate.router, DTensor) and gate.router.dtype == expected
            assert gate.router_bias.dtype == torch.float32
            # The later router can share any enclosing BF16 unit; walk its real
            # ownership chain and inspect the policy FSDP uses for all-gather.
            owner = next(m for m in (gate, layer.moe, layer.mlp, layer) if isinstance(m, FSDPModule))
            assert fully_shard.state(owner)._mp_policy.param_dtype == expected
            assert fully_shard.state(layer.attn.mhc)._mp_policy.param_dtype == torch.float32
            assert layer.attn.w_q.dtype == torch.bfloat16
    finally:
        dist.destroy_process_group()


def test_packed_stage_boundary_preserves_engram_inputs_and_gradients(
    engram_asset: Path, tiny_config: River1Config
) -> None:
    torch.manual_seed(39)
    backend = BackendConfig(attn="sdpa", linear="torch", experts="torch", dispatcher="torch")
    reference = River1ForCausalLM(tiny_config, backend=backend).float()
    reference.model.layers["1"].engram.attach_asset(engram_asset)
    generated = [["model.embed_tokens", "model.layers.0"], ["model.layers.1", "model.norm", "lm_head"]]
    assert reference.customize_pipeline_stage_modules(generated, layers_prefix="model.") == [
        ["model.embed_tokens", "model.layers.0", "model.embed"],
        ["model.layers.1", "lm_head", "model.final"],
    ]
    first, last = copy.deepcopy(reference), copy.deepcopy(reference)
    del first.model.layers["1"], last.model.layers["0"]
    first.model.final = first.lm_head = None
    last.model.embed_tokens = last.model.embed = None
    ids = torch.tensor([[3, 1, 4, 2, 8, 4, 5, 9, 1]])
    positions = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, 4]])
    docs = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1]])
    expected = reference(input_ids=ids, position_ids=positions, seq_idx=docs)
    streams, metadata = first(ids, position_ids=positions, seq_idx=docs, loss_mask=docs)
    assert streams.shape == (1, 9, tiny_config.mhc_streams, tiny_config.hidden_size)
    assert streams.requires_grad and not metadata.requires_grad
    torch.testing.assert_close(metadata[..., 0], ids)
    torch.testing.assert_close(metadata[..., 1], positions)
    assert metadata[0, 3, 2] != metadata[0, 4, 2]
    actual = last(streams, metadata, loss_mask=docs)
    torch.testing.assert_close(actual, expected)
    actual[:, 4:].sum().backward()
    expected[:, 4:].sum().backward()
    params = dict(reference.named_parameters())
    for stage in (first, last):
        for name, param in stage.named_parameters():
            torch.testing.assert_close(param.grad, params[name].grad)
    grad = last.model.layers["1"].engram.table.weight.grad
    assert grad is not None and grad.abs().sum() > 0
    last._pp_return_hidden_states = True
    hidden = last(streams, metadata)
    torch.testing.assert_close(last.lm_head(hidden), actual)
    args = dict(microbatch_size=1, seq_len=9, dtype=streams.dtype)
    _, sent = first.get_pipeline_stage_metas(is_first=True, **args)
    received, emitted = last.get_pipeline_stage_metas(is_first=False, **args)
    for tensor, send, recv in zip((streams, metadata), sent, received, strict=True):
        assert tensor.shape == send.shape == recv.shape
        assert tensor.dtype == send.dtype == recv.dtype
    assert emitted[0].shape == hidden.shape


_CHECKPOINT_BACKEND = BackendConfig(
    attn="sdpa", linear="torch", experts="torch", dispatcher="torch", enable_hf_state_dict_adapter=True
)


def _round_trip_stage(rank: int, root: str, config: River1Config) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{root}/store", rank=rank, world_size=6)
    try:
        mesh = init_device_mesh("cpu", (2, 3), mesh_dim_names=("pp", "dp"))
        stage = mesh.get_local_rank("pp")
        model = River1ForCausalLM(config, backend=_CHECKPOINT_BACKEND)
        del model.model.layers[str(1 - stage)]
        if stage == 0:
            model.model.final = model.lm_head = None
        else:
            model.model.embed_tokens = model.model.embed = None
        fully_shard(model, mesh=mesh["dp"])
        checkpointer = CheckpointingConfig(
            enabled=True,
            save_consolidated=False,
            model_save_format="safetensors",
            model_repo_id=f"{root}/base",
            checkpoint_dir=f"{root}/run",
        ).build(mesh.get_local_rank("dp"), 0, stage, pp_group=mesh["pp"].get_group())
        try:
            checkpointer.load_base_model(model, torch.device("cpu"), f"{root}/base", f"{root}/base")
            released = load_file(f"{root}/base/model.safetensors")
            shared = model.model.layers[str(stage)].moe.shared_experts
            expected = {}
            for role, module, axis in (
                ("gate", shared.gate_proj, 0),
                ("up", shared.up_proj, 0),
                ("down", shared.down_proj, 1),
            ):
                parts = [released[f"layers.{stage}.shared.{j}.w_{role}"].T for j in range(2)]
                expected[role] = torch.cat(parts, dim=axis)
                assert module.weight.placements == (Shard(0),)
                torch.testing.assert_close(module.weight.full_tensor(), expected[role], rtol=0, atol=0)
            checkpointer.save_model(model, f"{root}/run")
            for module in shared.children():
                module.weight.to_local().detach().zero_()
            checkpointer.load_model(model, f"{root}/run/model")
            for role, module in (("gate", shared.gate_proj), ("up", shared.up_proj), ("down", shared.down_proj)):
                torch.testing.assert_close(module.weight.full_tensor(), expected[role], rtol=0, atol=0)
        finally:
            checkpointer.close()
    finally:
        dist.destroy_process_group()


def test_shared_experts_load_and_save_across_uneven_shards_and_stages(
    tmp_path: Path, tiny_config: River1Config
) -> None:
    torch.manual_seed(7)
    tiny_config.engram_config = None
    tiny_config.dtype = torch.float32
    tiny_config.architectures = ["River1ForCausalLM"]
    tiny_config.numerical_contract = {"fp8_gemms": "off"}
    model = River1ForCausalLM(tiny_config, backend=_CHECKPOINT_BACKEND)
    tensors = {
        k: v.detach().contiguous().clone() for k, v in model.state_dict_adapter.to_hf(model.state_dict()).items()
    }
    (tmp_path / "base").mkdir()
    save_file(tensors, str(tmp_path / "base" / "model.safetensors"))
    (tmp_path / "base" / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": dict.fromkeys(tensors, "model.safetensors")})
    )
    tiny_config.save_pretrained(tmp_path / "base")
    mp.spawn(_round_trip_stage, (str(tmp_path), tiny_config), nprocs=6, join=True)
