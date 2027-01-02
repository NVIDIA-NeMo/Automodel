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
"""GLM-MoE-DSA weight initialization must keep the gate bias that expert parallelism shares between ranks."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.tensor import DTensor
from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig

from nemo_automodel.components.distributed import FSDP2Config, MeshContext, MoEParallelizerConfig
from nemo_automodel.components.distributed.mesh import ParallelismSizes
from nemo_automodel.components.distributed.model_parallelizer import parallelize_model
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.glm_moe_dsa.model import GlmMoeDsaForCausalLM

pytestmark = pytest.mark.cpu_only

_WORLD_SIZE = 2
# Tokens each rank sent to the four experts. The sum is [6, 4, 4, 2], so the mean is 4.
_EXPERT_LOADS = ([6, 0, 2, 0], [0, 4, 2, 2])


def _check_bias_update(rank: int, rendezvous: str) -> None:
    """Initialize a sharded model and update its bias of shape [experts] from this rank's expert load."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=_WORLD_SIZE, timeout=timedelta(seconds=60)
    )
    try:
        config = GlmMoeDsaConfig(
            vocab_size=64,
            hidden_size=32,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_hidden_layers=1,
            intermediate_size=64,
            moe_intermediate_size=32,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=1,
            n_group=1,
            topk_group=1,
            max_position_embeddings=32,
            q_lora_rank=16,
            kv_lora_rank=8,
            qk_nope_head_dim=12,
            qk_rope_head_dim=4,
            v_head_dim=16,
            index_n_heads=2,
            index_head_dim=16,
            index_topk=8,
            mlp_layer_types=["sparse"],
            rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        )
        backend = BackendConfig(linear="torch", attn="sdpa", rms_norm="torch", experts="torch", dispatcher="torch")
        mesh = MeshContext.build(
            FSDP2Config(activation_checkpointing=False),
            ParallelismSizes(dp_size=_WORLD_SIZE, ep_size=_WORLD_SIZE),
            activation_checkpointing=False,
            world_size=_WORLD_SIZE,
            timeout_minutes=1,
            moe_parallel_config=MoEParallelizerConfig(),
        )
        model = parallelize_model(GlmMoeDsaForCausalLM(config, backend=backend), mesh)
        gate = model.model.layers["0"].mlp.gate
        gate.e_score_correction_bias.to_local().fill_(1)

        model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.bfloat16)

        assert isinstance(gate.e_score_correction_bias, DTensor)
        torch.testing.assert_close(gate.e_score_correction_bias.to_local(), torch.zeros(4), rtol=0, atol=0)

        gate._cumulative_expert_load = torch.tensor(_EXPERT_LOADS[rank])
        model.update_moe_gate_bias()

        expected = torch.tensor([-0.001, 0.0, 0.0, 0.001])
        torch.testing.assert_close(gate.e_score_correction_bias.to_local(), expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_bias_steps_from_the_load_of_both_ranks_after_initialization(tmp_path: Path) -> None:
    """Native loading initializes the weights after sharding; the bias must still sum the load of all ranks."""
    mp.spawn(_check_bias_update, args=(str(tmp_path / "rendezvous"),), nprocs=_WORLD_SIZE, join=True)
