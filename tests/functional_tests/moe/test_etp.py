# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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


"""Exercise the shared expert parallelizer against full, unsharded FP32 projections."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe.layers import MoE
from nemo_automodel.components.moe.parallelizer import apply_ep_to_moe
from nemo_automodel.components.moe.state_dict_mixin import MoESplitExpertsStateDictMixin
from nemo_automodel.components.training.utils import scale_grads_and_clip_grad_norm
from nemo_automodel.recipes._dist_utils import create_distributed_setup_from_config
from tests.utils.moe_config import make_moe_config


def _check_export_layout(layer: MoE, mesh: DeviceMesh, up: torch.Tensor, down: torch.Tensor) -> None:
    """Check every exported projection against logical weights before regrouping."""
    adapter = MoESplitExpertsStateDictMixin()
    adapter.moe_config, adapter.backend, adapter._uses_model_prefix = layer.experts.config, layer.backend, True
    prefix = "model.layers.0.mlp.experts."
    native = {prefix + name: param.detach() for name, param in layer.experts.named_parameters()}
    split = adapter._to_hf_w_split_experts(native)
    for k in range(2):
        expert_id = 2 * mesh["ep"].get_local_rank() + k
        projections = up[expert_id].split(12, dim=1)
        key = f"{prefix}{expert_id}."
        if layer.experts.is_gated:
            torch.testing.assert_close(split[key + "gate_proj.weight"].full_tensor(), projections[0].T)
        torch.testing.assert_close(split[key + "up_proj.weight"].full_tensor(), projections[-1].T)
        torch.testing.assert_close(split[key + "down_proj.weight"].full_tensor(), down[expert_id].T)
    merged = adapter._from_hf_w_merged_experts(split, mesh)
    for key, param in native.items():
        assert merged[key].placements == param.placements
        torch.testing.assert_close(merged[key].to_local(), param.to_local())


def _check_experts(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=4)
    try:
        ctx = create_distributed_setup_from_config(
            {"strategy": "fsdp2", "cp_size": 2, "ep_size": 2, "etp_size": 2}
        ).mesh_context
        mesh = ctx.moe_mesh
        assert dist.get_process_group_ranks(mesh["ep"].get_group()) == [rank % 2, rank % 2 + 2]
        assert dist.get_process_group_ranks(mesh["etp"].get_group()) == dist.get_process_group_ranks(
            ctx.device_mesh["cp"].get_group()
        )
        backend = BackendConfig(
            attn="sdpa", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch", rope_fusion=False
        )
        invalid = make_moe_config(n_routed_experts=4, dim=8, moe_inter_dim=11)
        with pytest.raises(ValueError, match="moe_inter_dim"):
            apply_ep_to_moe(MoE(invalid, backend), mesh["ep"], moe_mesh=mesh)

        frozen = MoE(make_moe_config(n_routed_experts=4, dim=8, moe_inter_dim=12, expert_activation="swiglu"), backend)
        frozen.experts.gate_and_up_projs.requires_grad_(False)
        apply_ep_to_moe(frozen, mesh["ep"], moe_mesh=mesh)
        assert not frozen.experts.gate_and_up_projs.requires_grad
        assert frozen.experts.down_projs.requires_grad

        for activation in ("swiglu", "relu2"):
            cfg = make_moe_config(n_routed_experts=4, dim=8, moe_inter_dim=12, expert_activation=activation)
            cfg.n_activated_experts = 2
            layer = MoE(cfg, backend)
            torch.manual_seed(123)
            with torch.no_grad():
                for param in layer.experts.parameters():
                    param.normal_(std=0.2)
            up = layer.experts.gate_and_up_projs.detach().clone().requires_grad_()
            down = layer.experts.down_projs.detach().clone().requires_grad_()
            apply_ep_to_moe(layer, mesh["ep"], moe_mesh=mesh)
            experts = layer.experts

            _check_export_layout(layer, mesh, up, down)

            # Unequal local lengths exercise the gather and the return slice on every ETP rank.
            x = torch.randn(10, 8, requires_grad=True)
            probs, ids = torch.rand(10, 4).topk(2)
            probs.requires_grad_()
            dy = torch.randn_like(x)
            z = torch.einsum("nh,nkhf->nkf", x, up[ids])
            if activation == "swiglu":
                gate, value = z.chunk(2, dim=-1)
                z = F.silu(gate) * value
            else:
                z = F.relu(z).square()
            ref = torch.einsum("nk,nkf,nkfh->nh", probs, z, down[ids])
            ref.backward(dy)

            start = rank * (rank + 1) // 2
            shard = slice(start, start + rank + 1)
            x_local = x[shard].detach().requires_grad_()
            p_local = probs[shard].detach().requires_grad_()
            out = experts(x_local, torch.ones(rank + 1, dtype=torch.bool), p_local, ids[shard])
            out.backward(dy[shard])
            torch.testing.assert_close(out, ref[shard])
            torch.testing.assert_close(x_local.grad, x.grad[shard])
            torch.testing.assert_close(p_local.grad, probs.grad[shard])
            norm = scale_grads_and_clip_grad_norm(
                1e6, [experts], device_mesh=ctx.device_mesh, moe_mesh=mesh, ep_axis_name="ep", dp_group_size=4
            )
            torch.testing.assert_close(norm.float(), torch.cat([p.grad.flatten() for p in (up, down)]).norm() / 4)
            torch.testing.assert_close(experts.gate_and_up_projs.grad.full_tensor().flatten(2), up.grad / 4)
            torch.testing.assert_close(experts.down_projs.grad.full_tensor(), down.grad / 4)
            torch.optim.SGD(experts.parameters(), lr=0.1).step()
            torch.testing.assert_close(experts.gate_and_up_projs.full_tensor().flatten(2), up - 0.1 * up.grad / 4)
            torch.testing.assert_close(experts.down_projs.full_tensor(), down - 0.1 * down.grad / 4)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is not available")
def test_etp_outputs_and_gradients(tmp_path: Path) -> None:
    """Verify gated and non-gated experts with overlapping CP and ETP groups."""
    mp.spawn(_check_experts, args=(str(tmp_path / "rendezvous"),), nprocs=4)
