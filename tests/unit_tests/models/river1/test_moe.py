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

"""River-1 expert routing, activation recomputation and LoRA training with expert parallelism."""

import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import load_file, save_file
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Shard
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from nemo_automodel.components._peft.lora import apply_lora_to_linear_modules
from nemo_automodel.components.checkpoint.config import CheckpointingConfig
from nemo_automodel.components.distributed.config import DistributedSetup, FSDP2Config
from nemo_automodel.components.distributed.mesh import ParallelismSizes
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.model import River1ForCausalLM
from nemo_automodel.components.models.river1.moe import River1Gate, River1MLP
from nemo_automodel.components.moe.router_replay import RouterReplay
from nemo_automodel.shared.peft_config import PeftConfig

pytestmark = pytest.mark.cpu_only


def _moe_config(*, enable_routing_replay: bool = False) -> River1Config:
    return River1Config(
        hidden_size=16,
        num_attention_heads=2,
        head_dim=8,
        local_kv_heads=1,
        global_kv_heads=1,
        global_mla_head_dim=8,
        global_mla_latent_dim=8,
        global_mla_kv_heads=1,
        rotary_dim=4,
        num_experts=4,
        num_experts_per_token=2,
        expert_intermediate_size=8,
        latent_dim=4,
        shared_expert_intermediate_size=6,
        gated_norm_sites=[],
        gated_norm_rank=4,
        enable_routing_replay=enable_routing_replay,
    )


@pytest.mark.parametrize("layer_idx", [0, 1])
def test_gate_selection_and_live_weights(layer_idx: int) -> None:
    gate = River1Gate(_moe_config(), layer_idx)
    x = torch.ones(3, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        gate.router.zero_()
        gate.router[0].copy_(torch.tensor([1, -1, 2, 2]))
        gate.router_bias.copy_(torch.tensor([4, 5, -8, -8]))
    weights, ids, _ = gate(x, torch.ones(3, dtype=torch.bool))
    assert ids.is_contiguous()  # NCCL gathers the selected IDs on the expert mesh.
    torch.testing.assert_close(ids, torch.tensor([[0, 1]]).expand(3, -1))
    probs = torch.tensor([1.0, -1.0]).sigmoid()
    expected = (2.5 * probs / probs.sum()).to(x.dtype)
    torch.testing.assert_close(weights, expected.expand_as(weights))


def test_recompute_replays_ids_and_differentiates_live_logits() -> None:
    RouterReplay.clear_registry()
    try:
        gate = River1Gate(_moe_config(enable_routing_replay=True), 0)
        values = torch.tensor([0.3, -0.5, 0.7, 0.2])
        with torch.no_grad():
            gate.router.zero_()
            gate.router[0].copy_(values)
            gate.router_bias.copy_(torch.tensor([-100, -100, 100, 100]))
        x = torch.ones(2, 16, requires_grad=True)
        mask = torch.ones(2, dtype=torch.bool)
        with RouterReplay.record():
            gate(x, mask)
        rollout = RouterReplay.collect()
        torch.testing.assert_close(rollout[0], torch.tensor([[2, 3], [2, 3]]))
        with torch.no_grad():
            gate.router_bias.neg_()
            gate.router[0, 2] += 0.5
        assert gate(x, mask)[1][0].tolist() == [0, 1]
        observed = []

        def route(tokens: torch.Tensor) -> torch.Tensor:
            """Capture dispatch IDs in both checkpoint passes.

            Args:
                tokens: Tensor of shape [tokens, hidden].

            Returns:
                Scalar tensor summing the first replayed expert's weight over tokens.
            """
            probs, ids, _ = gate(tokens, mask)
            observed.append(ids.detach().clone())
            return probs[:, 0].sum()

        with RouterReplay.replay(rollout), set_checkpoint_early_stop(False):
            loss = checkpoint(route, x, use_reentrant=False)
            loss.backward()
        assert len(observed) == 2
        for ids in observed:
            torch.testing.assert_close(ids, rollout[0])
        current = torch.tensor([1.2, 0.2], requires_grad=True)
        p = current.sigmoid()
        expected = 2 * 2.5 * p[0] / (p.sum() + gate.eps)
        expected.backward()
        torch.testing.assert_close(loss.detach(), expected.detach())
        torch.testing.assert_close(gate.router.grad[:, 2:], current.grad.expand(16, -1))
        assert torch.count_nonzero(gate.router.grad[:, :2]) == 0
    finally:
        RouterReplay.clear_registry()


def test_routed_expert_forward_and_lora_update() -> None:
    torch.manual_seed(17)
    cfg = _moe_config()
    mlp = River1MLP(cfg, 0, BackendConfig(linear="torch", dispatcher="torch", experts="torch")).float()
    moe = mlp.moe
    with torch.no_grad():
        moe.gate.router.normal_(std=0.2)
        moe.experts.gate_and_up_projs.normal_(std=0.3)
        moe.experts.down_projs.normal_(std=0.3)
        mlp.norm.weight.fill_(1)
        moe.fc1_latent_proj[1].weight.fill_(1)
    read = torch.randn(2, 3, cfg.hidden_size)
    actual = mlp(read)
    norm = F.rms_norm(read, (cfg.hidden_size,), eps=cfg.layer_norm_eps)
    latent = F.rms_norm(norm @ moe.fc1_latent_proj[0].weight.T, (cfg.latent_dim,), eps=cfg.layer_norm_eps)
    scores = norm @ moe.gate.router
    chosen = scores.topk(2, dim=-1).indices
    probs = scores.gather(-1, chosen).sigmoid()
    probs = cfg.router_combine_sum * probs / (probs.sum(-1, keepdim=True) + cfg.router_combine_eps)
    expert_outputs = []
    for expert in range(cfg.num_experts):
        gate_w, up_w = moe.experts.gate_and_up_projs[expert].chunk(2, dim=-1)
        expert_outputs.append((F.silu(latent @ gate_w) * (latent @ up_w)) @ moe.experts.down_projs[expert])
    all_outputs = torch.stack(expert_outputs, dim=-2)
    selected = all_outputs.gather(-2, chosen.unsqueeze(-1).expand(-1, -1, -1, cfg.latent_dim))
    expected = (selected * probs.unsqueeze(-1)).sum(-2) @ moe.fc2_latent_proj.weight.T
    shared = moe.shared_experts
    width = cfg.shared_expert_intermediate_size
    for j in range(cfg.num_shared_experts):
        rows = slice(j * width, (j + 1) * width)
        hidden = F.silu(norm @ shared.gate_proj.weight[rows].T) * (norm @ shared.up_proj.weight[rows].T)
        expected = expected + hidden @ shared.down_proj.weight[:, rows].T
    torch.testing.assert_close(actual, expected)

    peft = PeftConfig(target_modules=["experts"], dim=2, alpha=4, use_memory_efficient_lora=False)
    assert apply_lora_to_linear_modules(mlp, peft) == 1
    trainable = {k: v for k, v in moe.experts.named_parameters() if v.requires_grad}
    assert set(trainable) == {"lora_gate_and_up_A", "lora_gate_and_up_B", "lora_down_A", "lora_down_B"}
    optimizer = torch.optim.SGD(trainable.values(), lr=0.1)
    before = {k: v.detach().clone() for k, v in trainable.items()}
    for _ in range(2):
        optimizer.zero_grad()
        mlp(read).square().sum().backward()
        optimizer.step()
    for k, param in trainable.items():
        assert param.grad is not None and param.grad.abs().sum() > 0
        assert not torch.equal(param, before[k])


_DENSE_TARGETS = ["gate_proj", "up_proj", "down_proj", "fc1_latent_proj.0", "fc2_latent_proj"]


def _lora_backend() -> BackendConfig:
    return BackendConfig(
        attn="sdpa", linear="torch", experts="torch_mm", dispatcher="torch", enable_hf_state_dict_adapter=True
    )


def _local(tensor: torch.Tensor) -> torch.Tensor:
    """Return the local shard of an arbitrary-shaped tensor, or the original replicated tensor."""
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _train_lora(rank: int, checkpoint: str, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        setup = DistributedSetup.build(
            FSDP2Config(
                mp_policy=MixedPrecisionPolicy(
                    param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
                )
            ),
            parallelism_sizes=ParallelismSizes(ep_size=2),
        )
        peft = PeftConfig(
            target_modules=[*_DENSE_TARGETS, "experts"],
            dim=8,
            alpha=16,
            lora_dtype=torch.bfloat16,
            use_memory_efficient_lora=False,
        )
        # The public AutoModel factory chooses a CUDA device. Exercise its native
        # PEFT, model parallelizer and base checkpointer components on CPU.
        config = River1Config.from_pretrained(checkpoint)
        config.name_or_path = checkpoint
        model = River1ForCausalLM(config, backend=_lora_backend())
        apply_lora_to_linear_modules(model, peft)
        model = model.parallelizer.parallelize(model, setup.mesh_context)
        loader = CheckpointingConfig(
            enabled=False,
            is_peft=True,
            save_consolidated=False,
            model_save_format="safetensors",
            model_repo_id=checkpoint,
            checkpoint_dir=str(Path(checkpoint).parent / "run"),
        ).build(rank, 0, 0, moe_mesh=setup.mesh_context.moe_mesh)
        try:
            loader.load_base_model(model, torch.device("cpu"), checkpoint, checkpoint)
        finally:
            loader.close()
        expected = load_file(str(Path(checkpoint) / "model.safetensors"))
        trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        assert all("lora_" in name and p.dtype == torch.bfloat16 for name, p in trainable.items())
        for i, layer in model.model.layers.items():
            prefix = f"layers.{i}."
            experts = layer.moe.experts
            assert isinstance(experts.down_projs, DTensor) and experts.down_projs.placements == (Shard(0),)
            assert experts.down_projs.to_local().shape[0] == 1
            torch.testing.assert_close(
                experts.down_projs.to_local(),
                expected[prefix + "mlp.expert_mlp.w_down"][rank : rank + 1],
                rtol=0,
                atol=0,
            )
            source_gate_up = torch.cat(
                [expected[prefix + "mlp.expert_mlp.w_" + role][rank : rank + 1] for role in ("gate", "up")], dim=-1
            )
            torch.testing.assert_close(experts.gate_and_up_projs.to_local(), source_gate_up, rtol=0, atol=0)
            for module, key in [
                (layer.moe.fc1_latent_proj[0], "mlp.w_latent_down"),
                (layer.moe.fc2_latent_proj, "mlp.w_latent_up"),
            ]:
                torch.testing.assert_close(module.weight.full_tensor(), expected[prefix + key].T, rtol=0, atol=0)
            shared = layer.moe.shared_experts
            for role, module, axis in (
                ("gate", shared.gate_proj, 0),
                ("up", shared.up_proj, 0),
                ("down", shared.down_proj, 1),
            ):
                merged = torch.cat([expected[f"{prefix}shared.{j}.w_{role}"].T for j in range(2)], dim=axis)
                torch.testing.assert_close(module.weight.full_tensor(), merged, rtol=0, atol=0)
            assert all(
                isinstance(p, DTensor) and p.placements == (Shard(0),)
                for n, p in experts.named_parameters()
                if n.startswith("lora_")
            )

        wanted = set()
        for i, layer in model.model.layers.items():
            prefix = f"model.layers.{i}."
            dense_names = ["mlp.moe.fc1_latent_proj.0", "mlp.moe.fc2_latent_proj"]
            dense_names.extend(f"mlp.moe.shared_experts.{role}_proj" for role in ("gate", "up", "down"))
            wanted.update(
                prefix + target + ".lora_" + side + ".weight" for target in dense_names for side in ("A", "B")
            )
            wanted.update(
                prefix + "mlp.moe.experts.lora_" + role + "_" + side
                for role in ("gate_and_up", "down")
                for side in ("A", "B")
            )
        assert set(trainable) == wanted
        before = {name: _local(p).detach().clone() for name, p in trainable.items()}
        optimizer = torch.optim.AdamW(trainable.values(), lr=0.05, weight_decay=0.0, foreach=False)
        ids = torch.tensor([[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 9]])
        tokens = ids[rank : rank + 1]
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids=tokens)
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), tokens[:, 1:].flatten())
            loss.backward()
            for name, p in trainable.items():
                assert p.grad is not None and _local(p.grad).isfinite().all(), name
                if step == 1 or "lora_B" in name or name.endswith("_B"):
                    assert _local(p.grad).count_nonzero() > 0, name
            optimizer.step()
        for name, p in trainable.items():
            assert not torch.equal(_local(p), before[name]), name
        for name, p in model.named_parameters():
            if name not in trainable:
                assert p.grad is None, name
    finally:
        dist.destroy_process_group()


def test_loaded_expert_parallel_lora_updates_all_projections(
    tmp_path: Path, engram_asset: Path, tiny_config: River1Config
) -> None:
    torch.manual_seed(123)
    tiny_config.dtype = torch.bfloat16
    tiny_config.architectures = ["River1ForCausalLM"]
    tiny_config.num_experts_per_token = tiny_config.num_experts
    model = River1ForCausalLM(tiny_config, backend=_lora_backend())
    snapshot = tmp_path / "base"
    snapshot.mkdir()
    tensors = model.state_dict_adapter.to_hf(model.state_dict())
    save_file({k: v.detach().contiguous().clone() for k, v in tensors.items()}, str(snapshot / "model.safetensors"))
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": dict.fromkeys(tensors, "model.safetensors")})
    )
    tiny_config.use_lora_projections = True
    tiny_config.save_pretrained(snapshot)
    engram_asset.rename(snapshot / "engram.json")
    mp.spawn(_train_lora, args=(str(snapshot), f"file://{tmp_path / 'store'}"), nprocs=2, join=True)
