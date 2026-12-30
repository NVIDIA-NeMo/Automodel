# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which routed experts a Muse Spark Open checkpoint stores as NVFP4, read from its ``quantization_config``."""

from __future__ import annotations

from typing import TypedDict

from nemo_automodel.components.models.muse_spark.config import MuseSpark1xOmniConfig
from nemo_automodel.components.quantization.nvfp4 import NVFP4_BLOCK_SIZE


class MuseSparkQuantizationConfig(TypedDict):
    """``quantization_config`` block that the ModelOpt NVFP4 release adds to ``config.json``."""

    quant_method: str
    quant_algo: str
    group_size: int
    exclude_modules: list[str]
    modules_to_not_convert: list[str]


def nvfp4_expert_layers(config: MuseSpark1xOmniConfig) -> list[int]:
    """Return the decoder layers whose routed experts the checkpoint stores as NVFP4.

    The NVFP4 release quantizes the routed experts of every decoder layer that its ``quantization_config`` does
    not list in ``modules_to_not_convert`` (it lists the first and the last layer). The unquantized release has
    no ``quantization_config``.

    Raises:
        ValueError: If the block names another algorithm or block size than the packed experts implement.
    """
    quantization: MuseSparkQuantizationConfig | None = config.to_dict().get("quantization_config")
    if not quantization:
        return []
    if quantization["quant_algo"].upper() != "NVFP4" or quantization["group_size"] != NVFP4_BLOCK_SIZE:
        raise ValueError(
            f"Muse Spark Open reads NVFP4 routed experts with {NVFP4_BLOCK_SIZE}-element blocks; the checkpoint's "
            f"quantization_config has quant_algo={quantization['quant_algo']!r}, "
            f"group_size={quantization['group_size']!r}"
        )
    unquantized = set(quantization["modules_to_not_convert"])
    return [
        layer
        for layer in range(config.num_hidden_layers)
        if f"model.language_model.layers.{layer}.mlp.experts" not in unquantized
    ]
