# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from pathlib import Path

import pytest
import yaml

from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.recipes._typed_config import RecipeConfig


@pytest.mark.parametrize("mode", ["full", "lora"])
def test_medpix_uses_native_thd_packing(mode: str) -> None:
    """Keep packed conversation boundaries in both attention and the hybrid mixer."""
    path = Path("examples/vlm_finetune/nemotron_omni") / f"nemotron_omni_v3_medpix_{mode}.yaml"
    recipe = yaml.safe_load(path.read_text())
    packing = recipe["packed_sequence"]
    assert packing["pad_to_multiple_of"] == 128
    typed = RecipeConfig.resolve_vlm_dataloader(
        ConfigNode(recipe["dataset"]), ConfigNode(recipe["dataloader"]), packed_sequence_node=ConfigNode(packing)
    )
    assert typed.packing is not None
    assert typed.packing.pad_to_multiple_of == 128
    assert packing["pretokenize"] is True
    assert packing["packing_format"] == "thd"
    assert packing["pack_size"] == packing["collate_max_length"] == 4096
    assert recipe["dataset"]["truncate"] is False
    assert recipe["model"]["force_hf"] is False
    assert recipe["model"]["backend"]["attn"] == "te"
    assert ("peft" in recipe) == (mode == "lora")
    if mode == "full":
        assert recipe["distributed"]["moe"]["reshard_after_forward"] is False
