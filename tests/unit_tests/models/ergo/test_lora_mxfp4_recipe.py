# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the Ergo LoRA recipe on the MXFP4 release."""

from pathlib import Path

import pytest
import torch
import yaml

from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules
from nemo_automodel.components._peft.lora_experts_mxfp4 import GroupedExpertsLoRAMXFP4
from nemo_automodel.components.config.loader import load_yaml_config
from nemo_automodel.components.models.ergo.config import ErgoConfig
from nemo_automodel.components.models.ergo.model import ErgoForCausalLM
from nemo_automodel.components.moe.quantized_experts import apply_mxfp4_to_moe_experts, validate_packed_expert_topology
from nemo_automodel.recipes._typed_config import RecipeConfig
from tests.unit_tests.models.ergo.test_model import backend
from tests.unit_tests.models.ergo.test_mxfp4_experts import MOE_LAYERS, PUBLISHED_MXFP4_CONFIG, tiny_mxfp4_config

pytestmark = pytest.mark.cpu_only

_REPO = Path(__file__).resolve().parents[4]
_RECIPE = _REPO / "examples/llm_finetune/ergo/ergo_hellaswag_lora_mxfp4_ep8.yaml"
_BF16_RECIPE = _REPO / "examples/llm_finetune/ergo/ergo_hellaswag_lora_ep32.yaml"


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def test_recipe_is_the_bf16_lora_recipe_with_the_packed_base_on_a_quarter_of_the_gpus() -> None:
    recipe, bf16 = _load(_RECIPE), _load(_BF16_RECIPE)

    assert recipe["model"]["pretrained_model_name_or_path"] == "checkpoints/Ergo"
    assert bf16["model"]["pretrained_model_name_or_path"] == "checkpoints/Ergo-bf16"
    assert recipe["peft"]["expert_weight_format"] == "mxfp4"
    assert bf16["peft"]["expert_weight_format"] == "unquantized"
    assert recipe["checkpoint"]["checkpoint_dir"] != bf16["checkpoint"]["checkpoint_dir"]
    # Packed experts fit 8 GPUs where the BF16 experts need 32; the rows per rank stay the same.
    assert (recipe["distributed"]["ep_size"], bf16["distributed"]["ep_size"]) == (8, 32)
    assert (recipe["ci"]["nodes"], bf16["ci"]["nodes"]) == (2, 8)
    assert recipe["step_scheduler"]["local_batch_size"] == bf16["step_scheduler"]["local_batch_size"]
    # Precision, kernels, data, optimizer and adapters are those of the BF16 recipe.
    recipe["model"]["pretrained_model_name_or_path"] = bf16["model"]["pretrained_model_name_or_path"]
    recipe["peft"]["expert_weight_format"] = bf16["peft"]["expert_weight_format"]
    recipe["checkpoint"]["checkpoint_dir"] = bf16["checkpoint"]["checkpoint_dir"]
    recipe["ci"]["recipe_owner"] = bf16["ci"]["recipe_owner"]
    recipe["distributed"]["ep_size"] = bf16["distributed"]["ep_size"]
    recipe["step_scheduler"]["global_batch_size"] = bf16["step_scheduler"]["global_batch_size"]
    recipe["ci"]["nodes"] = bf16["ci"]["nodes"]
    recipe["ci"]["env_vars"]["SBATCH_SEGMENT_SIZE"] = bf16["ci"]["env_vars"]["SBATCH_SEGMENT_SIZE"]
    assert recipe == bf16
    # Values are written out; none is read from the environment when the recipe is parsed.
    assert "${" not in _RECIPE.read_text()
    assert RecipeConfig(load_yaml_config(_RECIPE)).peft is not None


def test_topology_shards_the_packed_experts_along_the_expert_axis_only() -> None:
    recipe = _load(_RECIPE)
    distributed, scheduler, ci = recipe["distributed"], recipe["step_scheduler"], recipe["ci"]

    gpus = ci["nodes"] * ci["nproc_per_node"]
    # Expert parallelism spans every rank: no pipeline stage and no second expert-shard axis, which FSDP
    # would apply to the packed codes.
    assert (distributed["tp_size"], distributed["cp_size"], distributed["pp_size"]) == (1, 1, 1)
    assert distributed["ep_size"] == gpus
    packed_format = recipe["peft"]["expert_weight_format"]
    validate_packed_expert_topology(packed_format, world_size=gpus, ep_size=distributed["ep_size"], pp_size=1)
    with pytest.raises(ValueError, match="expert-shard axis"):
        validate_packed_expert_topology(packed_format, world_size=gpus, ep_size=distributed["ep_size"] // 2, pp_size=1)
    with pytest.raises(ValueError, match="needs expert parallelism"):
        validate_packed_expert_topology(packed_format, world_size=gpus, ep_size=1, pp_size=1)
    assert scheduler["global_batch_size"] == scheduler["local_batch_size"] * gpus
    assert recipe["dataloader"]["batch_size"] == scheduler["local_batch_size"]
    # One EP group stays inside one NVLink domain.
    assert int(ci["env_vars"]["SBATCH_SEGMENT_SIZE"]) * ci["nproc_per_node"] == distributed["ep_size"]


def test_backend_and_adapters_select_the_packed_lora_experts() -> None:
    recipe = _load(_RECIPE)
    model = recipe["model"]

    # The packed grouped GEMM has no per-expert loop or Transformer Engine variant.
    assert model["backend"]["experts"] == "torch_mm"
    assert model["backend"]["dispatcher"] == "hybridep"
    assert model["_target_"].endswith("NeMoAutoModelForCausalLM.from_pretrained")
    # With the recipe's overrides the released configuration selects the expert path the packed classes
    # implement: ReLU squared with its Triton kernel, router weight after the per-expert output norm.
    config = ErgoConfig(**{**PUBLISHED_MXFP4_CONFIG, **model["config"]})
    moe = config.build_moe_config(torch.bfloat16)
    assert config.quantization_config == {"quant_method": "mxfp4"}
    assert (moe.expert_activation, moe.relu2_kernel, moe.apply_router_weight_after_down) == ("relu2", "triton", True)
    # A base checkpoint read needs no dequantization: nothing but the routed experts is packed.
    assert "dequantize_base_checkpoint" not in recipe["checkpoint"]

    peft = load_yaml_config(_RECIPE).peft.instantiate()
    assert isinstance(peft, PeftConfig)
    assert peft.expert_weight_format == "mxfp4"
    with torch.device("meta"):
        tiny = ErgoForCausalLM(tiny_mxfp4_config(dtype="bfloat16"), backend=backend())
        apply_lora_to_linear_modules(tiny, peft)
        apply_mxfp4_to_moe_experts(tiny)
    # Every routed expert module carries adapters over a packed base, and the adapters are the only
    # trainable parameters.
    for layer in MOE_LAYERS:
        assert isinstance(tiny.model.layers[str(layer)].feed_forward.experts, GroupedExpertsLoRAMXFP4)
    assert tiny.state_dict_adapter.expert_storage_format == "mxfp4"
    trainable = [name for name, parameter in tiny.named_parameters() if parameter.requires_grad]
    assert trainable and all("lora_" in name for name in trainable)
