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


import pytest

from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.shared.import_utils import safe_import_from


@pytest.fixture
def tiny_config() -> River1Config:
    """Build a small local and global decoder with one conditional memory table."""
    return River1Config(
        vocab_size=12,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=8,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        local_kv_heads=1,
        global_kv_heads=1,
        global_mla_head_dim=8,
        global_mla_latent_dim=8,
        global_mla_kv_heads=1,
        rotary_dim=4,
        num_experts=2,
        num_experts_per_token=1,
        latent_dim=8,
        expert_intermediate_size=8,
        shared_expert_intermediate_size=8,
        gated_norm_rank=4,
        sliding_window=3,
        engram_config={"dim": 3, "heads": 1, "max_ngram": 4, "layers": [1], "table_rows": {"1": 23}},
    )


@pytest.fixture(params=["torch", "te"])
def varlen_backend(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Select an installed varlen backend and force cuDNN for the TE cases."""
    if request.param == "torch":
        available, _ = safe_import_from("torch.nn.attention.varlen", "varlen_attn")
        if not available:
            pytest.skip("PyTorch lacks varlen_attn")
    else:
        pytest.importorskip("transformer_engine.pytorch")
        monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
        monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
        monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    return request.param
