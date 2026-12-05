# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

"""MTP modules a checkpoint's config declares are not counted for models that have no MTP head."""

import pytest
import torch
from transformers import Glm4MoeLiteConfig, MiniMaxM2Config

from nemo_automodel._transformers.mfu import AutoMFU
from nemo_automodel.components.utils import flops_utils

pytestmark = pytest.mark.cpu_only

SEQ = 1024


def _minimax_m2_config(**overrides) -> MiniMaxM2Config:
    # Released MiniMax-M2 / M2.5 configs declare three MTP modules.
    kwargs = dict(
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=128,
        num_local_experts=16,
        num_experts_per_tok=4,
        vocab_size=1024,
        use_mtp=True,
        num_mtp_modules=3,
        mtp_transformer_layers=1,
    )
    kwargs.update(overrides)
    return MiniMaxM2Config(**kwargs)


def _glm4_moe_lite_config(**overrides) -> Glm4MoeLiteConfig:
    # Released GLM-4.7-Flash config declares one MTP layer.
    kwargs = dict(
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=8,
        q_lora_rank=64,
        kv_lora_rank=32,
        qk_rope_head_dim=16,
        qk_nope_head_dim=32,
        v_head_dim=32,
        intermediate_size=512,
        moe_intermediate_size=64,
        n_routed_experts=16,
        n_shared_experts=1,
        num_experts_per_tok=4,
        first_k_dense_replace=1,
        vocab_size=1024,
        num_nextn_predict_layers=1,
    )
    kwargs.update(overrides)
    return Glm4MoeLiteConfig(**kwargs)


class _Model(torch.nn.Module):
    """Built model stand-in that owns ``config``."""

    def __init__(self, config):
        super().__init__()
        self.config = config


class _Wrapper(torch.nn.Module):
    """DDP-style wrapper without a ``config`` of its own."""

    def __init__(self, module):
        super().__init__()
        self.module = module


def test_minimax_m2_mtp_metadata_adds_no_flops():
    released = flops_utils.minimax_m2_flops(_minimax_m2_config(), gbs=1, seq_len=SEQ)
    without_mtp = flops_utils.minimax_m2_flops(_minimax_m2_config(use_mtp=False, num_mtp_modules=0), gbs=1, seq_len=SEQ)
    assert released == without_mtp


def test_glm4_moe_lite_mtp_metadata_adds_no_flops():
    released = flops_utils.mla_moe_flops(_glm4_moe_lite_config(), gbs=1, seq_len=SEQ)
    without_mtp = flops_utils.mla_moe_flops(_glm4_moe_lite_config(num_nextn_predict_layers=0), gbs=1, seq_len=SEQ)
    assert released == without_mtp


@pytest.mark.parametrize("source", ["config", "model", "wrapped_model"])
def test_auto_mfu_gives_the_same_flops_from_a_config_and_from_the_model(source):
    config = _minimax_m2_config()
    model = _Model(config)
    calculator = AutoMFU.from_config({"config": config, "model": model, "wrapped_model": _Wrapper(model)}[source])

    expected = flops_utils.minimax_m2_flops(_minimax_m2_config(use_mtp=False), gbs=2, seq_len=SEQ)
    assert calculator.get_flops((2, SEQ)) == expected
    # The caller's config is not modified.
    assert config.use_mtp is True and config.num_mtp_modules == 3
