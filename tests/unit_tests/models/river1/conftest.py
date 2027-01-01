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


import json
from pathlib import Path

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


def _write_engram_asset(path: Path, *, released: bool = False) -> Path:
    # First head for each n-gram order from the published layer 1 asset.
    primes = [30555509, 30555649, 30555809] if released else [5, 7, 11]
    offsets = [0, 244444534, 488890312] if released else [0, 5, 12]
    path.write_text(
        json.dumps(
            {
                "hash_algorithm": "splitmix64-multiplicative-xor-v1",
                "heads": 1,
                "max_ngram": 4,
                "pad_compressed_id": 79495,
                "token_map": list(range(12)),
                "layers": [
                    {
                        "layer": 1,
                        "rows": 733337300 if released else 23,
                        "multipliers": [12944562661429, 83694578352269, 937845861741, 87943676100345],
                        "primes": primes,
                        "offsets": offsets,
                    }
                ],
            }
        )
    )
    return path


@pytest.fixture
def engram_asset(tmp_path: Path) -> Path:
    """Write the 23-row Engram table metadata used by tiny_config."""
    return _write_engram_asset(tmp_path / "engram.json")


@pytest.fixture
def released_engram_asset(tmp_path: Path) -> Path:
    """Keep the published layer 1 hash parameters for the address regression test."""
    return _write_engram_asset(tmp_path / "engram.json", released=True)
