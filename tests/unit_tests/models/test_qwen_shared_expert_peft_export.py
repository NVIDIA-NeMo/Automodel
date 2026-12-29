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

"""HF PEFT reload of the shared-expert adapters of Qwen3-Next and Qwen3.5-MoE.

The native models call the module ``mlp.shared_experts`` and Transformers calls it
``mlp.shared_expert``. ``tests/unit_tests/checkpoint/test_peft_hf_reload_suite.py`` attaches the
adapters to Transformers models, which already use the HF name, so it cannot see the difference.
"""

from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from peft import PeftModel
from torch import nn

from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules
from nemo_automodel.components.checkpoint.checkpointing import Checkpointer, CheckpointingConfig
from nemo_automodel.components.models.common import BackendConfig

pytestmark = pytest.mark.cpu_only

_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_BACKEND = BackendConfig(
    linear="torch",
    attn="sdpa",
    rms_norm="torch",
    dispatcher="torch",
    enable_hf_state_dict_adapter=True,
    rope_fusion=False,
)
_TINY_CONFIG = dict(
    vocab_size=32,
    hidden_size=16,
    intermediate_size=32,
    moe_intermediate_size=8,
    shared_expert_intermediate_size=8,
    num_hidden_layers=1,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=8,
    num_experts=2,
    num_experts_per_tok=1,
    max_position_embeddings=16,
    layer_types=["full_attention"],
    pad_token_id=0,
    dtype=torch.float32,
)


def _build_qwen3_next() -> tuple[nn.Module, nn.Module]:
    from transformers.models.qwen3_next.configuration_qwen3_next import Qwen3NextConfig
    from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextForCausalLM as HFQwen3NextForCausalLM

    from nemo_automodel.components.models.qwen3_next.model import Qwen3NextForCausalLM

    config = Qwen3NextConfig(**_TINY_CONFIG)
    # The rotary embedding is the only module that needs CUDA to build, and no forward runs here.
    with (
        patch("torch.cuda.current_device", return_value=0),
        patch("nemo_automodel.components.models.qwen3_next.model.RotaryEmbedding"),
    ):
        return Qwen3NextForCausalLM(config, backend=_BACKEND), HFQwen3NextForCausalLM(config)


def _build_qwen3_5_moe() -> tuple[nn.Module, nn.Module]:
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM as HFQwen3_5MoeForCausalLM

    from nemo_automodel.components.models.qwen3_5_moe.model import Qwen3_5MoeForCausalLM

    config = Qwen3_5MoeTextConfig(**_TINY_CONFIG)
    return Qwen3_5MoeForCausalLM.from_config(config, backend=_BACKEND), HFQwen3_5MoeForCausalLM(config)


_FAMILIES = [
    pytest.param(_build_qwen3_next, id="qwen3_next"),
    pytest.param(_build_qwen3_5_moe, id="qwen3_5_moe"),
]


@pytest.fixture
def process_group(tmp_path: Path) -> Iterator[None]:
    """The checkpoint save path reduces across ranks, so it needs an initialized group."""
    torch.distributed.init_process_group("gloo", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1)
    try:
        yield
    finally:
        torch.distributed.destroy_process_group()


def _save_adapter(model: nn.Module, peft_config: PeftConfig, tmp_path: Path, *, v4_compatible: bool = False) -> Path:
    """Write the adapter with the production checkpoint path and return its directory."""
    checkpointer = Checkpointer(
        CheckpointingConfig(
            enabled=True,
            checkpoint_dir=str(tmp_path / "checkpoints"),
            model_cache_dir=str(tmp_path),
            model_repo_id="source",
            model_save_format="safetensors",
            save_consolidated=False,
            is_peft=True,
            v4_compatible=v4_compatible,
        ),
        dp_rank=0,
        tp_rank=0,
        pp_rank=0,
        moe_mesh=None,
    )
    checkpointer.save_model(model, str(tmp_path / "peft"), peft_config=peft_config)
    return tmp_path / "peft" / "model"


@pytest.mark.parametrize("v4_compatible", [False, True], ids=["v5", "v4"])
@pytest.mark.parametrize("build", _FAMILIES)
def test_shared_expert_adapters_merge_into_the_hf_model(
    build: Callable[[], tuple[nn.Module, nn.Module]], v4_compatible: bool, tmp_path: Path, process_group: None
) -> None:
    """Every trained projection, shared expert included, has to change the HF weight by ``B @ A * alpha / dim``."""
    torch.manual_seed(1234)
    model, hf_model = build()
    peft_config = PeftConfig(target_modules=["*_proj"], dim=2, alpha=4, use_triton=False)
    assert apply_lora_to_linear_modules(model, peft_config) == 7  # q, k, v, o and the three shared-expert projections
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_" in name:
                parameter.normal_(std=0.05)

    adapter_dir = _save_adapter(model, peft_config, tmp_path, v4_compatible=v4_compatible)

    before = {name: tensor.clone() for name, tensor in hf_model.state_dict().items()}
    merged = PeftModel.from_pretrained(hf_model, str(adapter_dir), autocast_adapter_dtype=False)
    after = merged.merge_and_unload().state_dict()

    layer = model.get_submodule("model.layers.0")
    trained = {f"mlp.shared_expert.{name}": f"mlp.shared_experts.{name}" for name in _PROJECTIONS}
    trained |= {f"self_attn.{name}": f"self_attn.{name}" for name in ("q_proj", "k_proj", "v_proj", "o_proj")}
    for hf_name, native_name in trained.items():
        weight = f"model.layers.0.{hf_name}.weight"
        native = layer.get_submodule(native_name)
        delta = native.lora_B.weight @ native.lora_A.weight * peft_config.alpha / peft_config.dim
        torch.testing.assert_close(
            after[weight],
            before[weight] + delta,
            rtol=1e-5,
            atol=1e-6,
            msg=lambda formatted, weight=weight: f"{weight} is not base + scaled B @ A: {formatted}",
        )


@pytest.mark.parametrize("build", _FAMILIES)
def test_fully_trained_shared_expert_reloads_in_hf_peft(
    build: Callable[[], tuple[nn.Module, nn.Module]], tmp_path: Path, process_group: None
) -> None:
    """A shared expert trained in full next to LoRA is saved under the name ``modules_to_save`` lists."""
    torch.manual_seed(1234)
    model, hf_model = build()
    peft_config = PeftConfig(target_modules=["*.q_proj"], dim=2, alpha=4, use_triton=False)
    apply_lora_to_linear_modules(model, peft_config)
    shared_expert = model.get_submodule("model.layers.0.mlp.shared_experts").requires_grad_(True)

    adapter_dir = _save_adapter(model, peft_config, tmp_path)

    loaded = PeftModel.from_pretrained(hf_model, str(adapter_dir), autocast_adapter_dtype=False)
    after = loaded.merge_and_unload().state_dict()
    for name in _PROJECTIONS:
        torch.testing.assert_close(
            after[f"model.layers.0.mlp.shared_expert.{name}.weight"],
            shared_expert.get_submodule(name).weight,
            rtol=0,
            atol=0,
        )
