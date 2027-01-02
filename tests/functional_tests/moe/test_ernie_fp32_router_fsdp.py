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

"""Two-rank regression for ERNIE's strict-fp32 router under EP and FSDP2."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor, Replicate
from torch.profiler import ProfilerActivity, profile
from transformers.models.ernie4_5_moe.configuration_ernie4_5_moe import Ernie4_5_MoeConfig

from nemo_automodel.components.distributed.config import FSDP2Config
from nemo_automodel.components.distributed.fsdp_patches import _fsdp_state_param_groups
from nemo_automodel.components.distributed.mesh import MeshContext, ParallelismSizes
from nemo_automodel.components.distributed.model_parallelizer import parallelize_model as parallelize_with_mesh
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.ernie4_5.model import Ernie4_5_MoeForCausalLM
from nemo_automodel.components.moe.parallelizer import parallelize_model

_WORLD_SIZE = 2


def _tiny_config() -> Ernie4_5_MoeConfig:
    return Ernie4_5_MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        use_bias=False,
        tie_word_embeddings=True,
        pad_token_id=0,
        moe_intermediate_size=16,
        moe_k=2,
        moe_num_experts=4,
        moe_num_shared_experts=0,
        moe_layer_start_index=1,
        moe_layer_end_index=1,
        moe_layer_interval=1,
        router_aux_loss_coef=0.0,
        torch_dtype=torch.bfloat16,
    )


def _worker(rank: int, rendezvous: str) -> None:
    try:
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(_WORLD_SIZE)
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", init_method=f"file://{rendezvous}", rank=rank, world_size=_WORLD_SIZE)

        torch.manual_seed(1234)
        model = Ernie4_5_MoeForCausalLM(
            _tiny_config(),
            backend=BackendConfig(
                attn="sdpa",
                linear="torch",
                rms_norm="torch",
                experts="torch",
                dispatcher="torch",
                rope_fusion=False,
                enable_hf_state_dict_adapter=False,
            ),
        ).cuda(rank)
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.is_floating_point():
                    parameter.normal_(mean=0.0, std=0.02)

        moe = model.model.layers["1"].mlp
        router_input = torch.randn(8, model.config.hidden_size, device=rank, dtype=torch.bfloat16)
        token_mask = torch.ones(router_input.shape[0], device=rank, dtype=torch.bool)
        with torch.no_grad():
            reference_scores = F.linear(router_input.float(), moe.gate.weight)
            reference_probabilities = reference_scores.softmax(dim=-1)
            reference_choice_scores = reference_probabilities + moe.gate.e_score_correction_bias
            reference_indices = reference_choice_scores.topk(moe.gate.topk, dim=-1).indices
            reference_weights = reference_probabilities.gather(1, reference_indices)
            reference_weights /= reference_weights.sum(dim=-1, keepdim=True) + 1e-20
            reference_weights = reference_weights.to(torch.bfloat16)
            actual_weights, actual_indices, _ = moe.gate(router_input, token_mask, cp_mesh=None)
        torch.testing.assert_close(actual_indices, reference_indices, rtol=0, atol=0)
        torch.testing.assert_close(actual_weights, reference_weights, rtol=0, atol=0)

        reference_gate_weight = moe.gate.weight.detach().clone()
        reference_correction_bias = moe.gate.e_score_correction_bias.detach().clone()
        mesh_context = MeshContext.build(
            FSDP2Config(),
            ParallelismSizes(dp_size=_WORLD_SIZE, ep_size=_WORLD_SIZE),
            world_size=_WORLD_SIZE,
        )
        parallelize_model(
            model,
            mesh_context.device_mesh,
            mesh_context.moe_mesh,
            activation_checkpointing=True,
            **mesh_context.parallelize_axis_kwargs(),
        )

        assert moe.gate.weight.dtype == torch.float32
        assert moe.gate.e_score_correction_bias.dtype == torch.float32
        assert isinstance(moe.gate.e_score_correction_bias, DTensor)
        assert all(isinstance(placement, Replicate) for placement in moe.gate.e_score_correction_bias.placements)
        assert moe.experts.gate_and_up_projs.dtype == torch.bfloat16

        gate_observation: dict[str, torch.Tensor] = {}

        def capture_gate_io(_module, inputs, output) -> None:
            gate_input = inputs[0]
            gate_weights, gate_indices, _ = output
            gate_observation["input"] = gate_input.detach().clone()
            gate_observation["weights"] = gate_weights.detach().clone()
            gate_observation["indices"] = gate_indices.detach().clone()

        input_ids = torch.tensor([[1, 2, 3, 4]], device=rank)
        gate_hook = moe.gate.register_forward_hook(capture_gate_io)
        try:
            logits = model(input_ids).logits
        finally:
            gate_hook.remove()

        captured_input = gate_observation["input"]
        captured_weights = gate_observation["weights"]
        captured_indices = gate_observation["indices"]
        if isinstance(captured_input, DTensor):
            captured_input = captured_input.to_local()
        if isinstance(captured_weights, DTensor):
            captured_weights = captured_weights.to_local()
        if isinstance(captured_indices, DTensor):
            captured_indices = captured_indices.to_local()

        with torch.no_grad():
            sharded_reference_scores = F.linear(captured_input.float(), reference_gate_weight)
            sharded_reference_probabilities = sharded_reference_scores.softmax(dim=-1)
            sharded_reference_choice_scores = sharded_reference_probabilities + reference_correction_bias
            sharded_reference_indices = sharded_reference_choice_scores.topk(moe.gate.topk, dim=-1).indices
            sharded_reference_weights = sharded_reference_probabilities.gather(1, sharded_reference_indices)
            sharded_reference_weights /= sharded_reference_weights.sum(dim=-1, keepdim=True) + 1e-20
            sharded_reference_weights = sharded_reference_weights.to(torch.bfloat16)
        torch.testing.assert_close(captured_indices, sharded_reference_indices, rtol=0, atol=0)
        torch.testing.assert_close(captured_weights, sharded_reference_weights, rtol=0, atol=0)

        loss = logits.float().square().mean()
        assert torch.isfinite(loss)
        loss.backward()

        assert moe.gate.weight.grad is not None
        assert moe.gate.weight.grad.dtype == torch.float32
        assert torch.isfinite(moe.gate.weight.grad.to_local()).all()

        moe.gate.train_gate = True
        moe.gate.bias_update_factor = 0.1
        local_expert_load = torch.zeros(moe.gate.n_experts, device=rank)
        local_expert_load[rank] = 8
        moe.gate._cumulative_expert_load = local_expert_load
        moe.gate.update_bias()

        expected_bias = torch.tensor([-0.1, -0.1, 0.1, 0.1], device=rank)
        torch.testing.assert_close(moe.gate.e_score_correction_bias.to_local(), expected_bias)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE,
    reason="requires two CUDA devices",
)
def test_ernie_router_stays_fp32_through_ep_fsdp_forward_backward(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"),), nprocs=_WORLD_SIZE, join=True)


def _check_prefetch_chain(units: list[FSDPModule], enabled: bool) -> None:
    # Check the targets PyTorch actually stored, including both endpoints.
    states = [unit._get_fsdp_state() for unit in units]
    a, b, c = states
    forward = [[b, c], [c], []] if enabled else [[], [], []]
    backward = [[], [a], [b]] if enabled else [[], [], []]
    for state, fwd, bwd in zip(states, forward, backward, strict=True):
        assert state._states_to_forward_prefetch == fwd
        assert state._states_to_backward_prefetch == bwd


def _prefetch_worker(rank: int, rendezvous: str, ep_size: int) -> None:
    world_size = 4
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world_size))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{rendezvous}", rank=rank, world_size=world_size)
    try:
        config = _tiny_config()
        config.num_hidden_layers = 3
        config.moe_layer_start_index = 0
        config.moe_layer_end_index = 2
        config.moe_num_shared_experts = 1  # Leave the FP32 router in its own FSDP unit.
        backend = BackendConfig(
            attn="sdpa",
            linear="torch",
            rms_norm="torch",
            experts="torch",
            dispatcher="torch",
            rope_fusion=False,
            enable_hf_state_dict_adapter=False,
        )
        strategy = FSDP2Config(
            reshard_after_forward=True, fsdp2_forward_prefetch_depth=2, fsdp2_backward_prefetch_depth=1
        )
        mesh = MeshContext.build(strategy, ParallelismSizes(dp_size=world_size, ep_size=ep_size), world_size=world_size)
        ep_ranks = dist.get_process_group_ranks(mesh.moe_mesh["ep"].get_group())
        shard_ranks = dist.get_process_group_ranks(mesh.moe_mesh["ep_shard"].get_group())
        dp_ranks = dist.get_process_group_ranks(mesh.device_mesh["dp_shard"].get_group())
        assert len(ep_ranks) == ep_size and len(shard_ranks) == world_size // ep_size and len(dp_ranks) == world_size
        tokens = (torch.arange(16, device=rank).view(2, 8) + rank) % config.vocab_size
        reference = {}
        # The third run is the communication control: explicit scheduling stays off,
        # and only the small router units are asked to reshard after forward.
        cases = [(False, False), (True, False)]
        if ep_size < world_size:
            cases.append((False, True))
        for enabled, reshard_gates in cases:
            torch.manual_seed(1234)
            model = Ernie4_5_MoeForCausalLM(config, backend=backend).cuda(rank)
            with torch.no_grad():
                for parameter in model.parameters():
                    if parameter.ndim > 1:
                        parameter.normal_(mean=0.0, std=0.1)
                    else:
                        parameter.fill_(1.0)
            strategy.enable_fsdp2_prefetch = enabled
            parallelize_with_mesh(model, mesh)
            blocks = list(model.model.layers.values())
            experts = [block.mlp.experts for block in blocks]
            _check_prefetch_chain(blocks, enabled)
            if ep_size < world_size:
                _check_prefetch_chain(experts, enabled)
            else:
                assert all(not isinstance(unit, FSDPModule) for unit in experts)
            expected_groups = [(blocks[0], dp_ranks)]
            if ep_size < world_size:
                expected_groups.append((experts[0], shard_ranks))
            for unit, ranks in expected_groups:
                groups = _fsdp_state_param_groups(unit._get_fsdp_state())
                assert groups and all(
                    dist.get_process_group_ranks(g._all_gather_process_group) == ranks for g in groups
                )
            if reshard_gates:
                for block in blocks:
                    block.mlp.gate.set_reshard_after_forward(True, recurse=False)
            with profile(activities=[ProfilerActivity.CPU]) as prof:
                logits = model(tokens).logits
                logits.float().square().mean().backward()
            events = {event.key: event.count for event in prof.key_averages()}
            gate_gathers = [events[f"FSDP::all_gather (model.layers.{layer}.mlp.gate)"] for layer in range(3)]
            assert gate_gathers == [2 if reshard_gates else 1] * 3
            optimizer = torch.optim.SGD(model.parameters(), lr=1.0, foreach=False)
            observed = {"logits": logits.detach()}
            for name, param in model.named_parameters():
                observed[f"grad.{name}"] = param.grad.to_local().clone()
            initial = experts[0].gate_and_up_projs.to_local().detach().clone()
            optimizer.step()
            assert not torch.equal(initial, experts[0].gate_and_up_projs.to_local())
            observed.update({name: p.to_local().detach().clone() for name, p in model.named_parameters()})
            if reference:
                assert observed.keys() == reference.keys()
                for name, actual in observed.items():
                    torch.testing.assert_close(
                        actual, reference[name], rtol=0, atol=0, msg=lambda msg: f"{name}: {msg}"
                    )
            else:
                assert all(t.isfinite().all() for t in observed.values())
                reference = observed
            print(
                f"rank={rank} dp={dp_ranks} ep={ep_ranks} ep_shard={shard_ranks} enabled={enabled} "
                f"reshard_gates={reshard_gates} router_all_gathers={gate_gathers}",
                flush=True,
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires four CUDA devices")
@pytest.mark.parametrize("ep_size", [2, 4])
def test_moe_fsdp_prefetch_parity(tmp_path: Path, ep_size: int) -> None:
    """Check both target chains, per-router all-gathers, gradients and an optimizer update."""
    mp.spawn(_prefetch_worker, args=(str(tmp_path / "rendezvous"), ep_size), nprocs=4, join=True)
