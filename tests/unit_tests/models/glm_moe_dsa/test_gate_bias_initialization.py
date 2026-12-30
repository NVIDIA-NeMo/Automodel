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

from pathlib import Path

import pytest
import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, distribute_tensor
from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.glm_moe_dsa.model import GlmMoeDsaForCausalLM

pytestmark = pytest.mark.cpu_only


def test_initialize_weights_keeps_the_gate_bias_distributed(tmp_path: Path) -> None:
    """The bias of shape [experts] is zeroed in place and stays a float32 DTensor.

    ``Gate.update_bias`` sums the expert load of all ranks only for a DTensor bias, and native loading initializes
    the weights after the model was sharded.
    """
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
    model = GlmMoeDsaForCausalLM(config, backend=backend)
    gate = model.model.layers["0"].mlp.gate
    torch.distributed.init_process_group("gloo", init_method=f"file://{tmp_path}/init", rank=0, world_size=1)
    try:
        gate.e_score_correction_bias = distribute_tensor(torch.ones(4), init_device_mesh("cpu", (1,)), [Replicate()])

        model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.bfloat16)

        assert isinstance(gate.e_score_correction_bias, DTensor)
        torch.testing.assert_close(gate.e_score_correction_bias.to_local(), torch.zeros(4), rtol=0, atol=0)
    finally:
        torch.distributed.destroy_process_group()
