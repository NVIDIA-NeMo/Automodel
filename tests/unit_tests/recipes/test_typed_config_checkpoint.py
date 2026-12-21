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

import pytest

from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.recipes._typed_config import RecipeConfig


@pytest.mark.parametrize(
    "model_cfg",
    [
        {"pretrained_model_name_or_path": "org/base-model"},
        {"pretrained_model_name_or_path": "org/base-model", "cache_dir": "/model/hf_cache"},
    ],
)
def test_checkpoint_preserves_explicit_overrides(model_cfg):
    raw = ConfigNode(
        {
            "model": model_cfg,
            "checkpoint": {
                "enabled": True,
                "checkpoint_dir": "/tmp/ckpts",
                "model_cache_dir": "/custom/hf_cache",
                "model_repo_id": "/local/override-model",
                "is_peft": True,
            },
        }
    )

    ckpt_cfg = RecipeConfig(raw).checkpoint

    assert ckpt_cfg.model_cache_dir == "/custom/hf_cache"
    assert ckpt_cfg.model_repo_id == "/local/override-model"
    assert ckpt_cfg.is_peft is True


def test_checkpoint_uses_model_derived_defaults_when_unset():
    raw = ConfigNode(
        {
            "model": {
                "pretrained_model_name_or_path": "org/base-model",
                "cache_dir": "/model/hf_cache",
            },
            "peft": {
                "dim": 8,
            },
            "checkpoint": {
                "enabled": True,
                "checkpoint_dir": "/tmp/ckpts",
            },
        }
    )

    ckpt_cfg = RecipeConfig(raw).checkpoint

    assert ckpt_cfg.model_cache_dir == "/model/hf_cache"
    assert ckpt_cfg.model_repo_id == "org/base-model"
    assert ckpt_cfg.is_peft is True
