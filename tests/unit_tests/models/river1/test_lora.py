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


"""Train River-1's shared, latent and routed LoRA adapters from an HF checkpoint."""

import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import load_file, save_file
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Shard

from nemo_automodel.components._peft.lora import apply_lora_to_linear_modules
from nemo_automodel.components.checkpoint.config import CheckpointingConfig
from nemo_automodel.components.distributed.config import DistributedSetup, FSDP2Config
from nemo_automodel.components.distributed.mesh import ParallelismSizes
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.model import River1ForCausalLM
from nemo_automodel.shared.peft_config import PeftConfig
from tests.unit_tests.models.river1.test_engram import _asset

pytestmark = pytest.mark.cpu_only

_DENSE_TARGETS = ["gate_proj", "up_proj", "down_proj", "fc1_latent_proj.0", "fc2_latent_proj"]


def _backend() -> BackendConfig:
    return BackendConfig(
        attn="sdpa", linear="torch", experts="torch_mm", dispatcher="torch", enable_hf_state_dict_adapter=True
    )


def _local(tensor: torch.Tensor) -> torch.Tensor:
    """Return the local shard of an arbitrary-shaped tensor, or the original replicated tensor."""
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _train(rank: int, checkpoint: str, rendezvous: str) -> None:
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
        model = River1ForCausalLM(config, backend=_backend())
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
            for j, shared in enumerate(layer.shared):
                for role in ("gate", "up", "down"):
                    module = getattr(shared, role + "_proj")
                    torch.testing.assert_close(
                        module.weight.full_tensor(), expected[f"{prefix}shared.{j}.w_{role}"].T, rtol=0, atol=0
                    )
            assert all(
                isinstance(p, DTensor) and p.placements == (Shard(0),)
                for n, p in experts.named_parameters()
                if n.startswith("lora_")
            )

        wanted = set()
        for i, layer in model.model.layers.items():
            prefix = f"model.layers.{i}."
            dense_names = ["mlp.moe.fc1_latent_proj.0", "mlp.moe.fc2_latent_proj"]
            dense_names.extend(
                f"shared.{j}.{role}_proj" for j in range(len(layer.shared)) for role in ("gate", "up", "down")
            )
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


def test_loaded_expert_parallel_lora_updates_all_projections(tmp_path: Path, tiny_config: River1Config) -> None:
    torch.manual_seed(123)
    tiny_config.dtype = torch.bfloat16
    tiny_config.architectures = ["River1ForCausalLM"]
    tiny_config.num_experts_per_token = tiny_config.num_experts
    model = River1ForCausalLM(tiny_config, backend=_backend())
    snapshot = tmp_path / "base"
    snapshot.mkdir()
    tensors = model.state_dict_adapter.to_hf(model.state_dict())
    save_file({k: v.detach().contiguous().clone() for k, v in tensors.items()}, str(snapshot / "model.safetensors"))
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": dict.fromkeys(tensors, "model.safetensors")})
    )
    tiny_config.use_lora_projections = True
    tiny_config.save_pretrained(snapshot)
    _asset(snapshot / "engram.json")
    mp.spawn(_train, args=(str(snapshot), f"file://{tmp_path / 'store'}"), nprocs=2, join=True)
