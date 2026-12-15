# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The routed-expert tensors a Muse Spark Open checkpoint holds, as its quantization config announces them."""

from __future__ import annotations

from nemo_automodel.components.models.muse_spark.config import MuseSpark1xOmniConfig
from nemo_automodel.components.moe.expert_checkpoint_layout import FLOAT_SAFETENSORS_DTYPES, ExpertTensorSpec
from nemo_automodel.components.quantization.nvfp4 import NVFP4_BLOCK_SIZE


def expected_expert_tensors(config: MuseSpark1xOmniConfig) -> dict[str, ExpertTensorSpec]:
    """Return the stacked routed-expert tensors of every decoder layer, by checkpoint tensor name.

    - A layer in ``config.nvfp4_expert_layers`` holds, per projection, ``U8`` codes [experts, out, in / 2],
      ``F8_E4M3`` block scales [experts, out, in / NVFP4_BLOCK_SIZE] and ``F32`` projection scales (two per
      expert for the fused gate/up projection, one for the down projection).
    - Any other layer holds floating-point experts [experts, out, in].
    """
    experts, inner, latent = config.num_local_experts, config.moe_intermediate_size, config.expert_hidden_size
    dims = {"gate_up_proj": (2 * inner, latent, 2 * experts), "down_proj": (latent, inner, experts)}
    expected: dict[str, ExpertTensorSpec] = {}
    for layer in range(config.num_hidden_layers):
        for projection, (out_dim, in_dim, scale_count) in dims.items():
            name = f"model.language_model.layers.{layer}.mlp.experts.{projection}"
            if layer in config.nvfp4_expert_layers:
                expected[name] = ExpertTensorSpec(("U8",), (experts, out_dim, in_dim // 2))
                expected[f"{name}_weight_scale"] = ExpertTensorSpec(
                    ("F8_E4M3",), (experts, out_dim, in_dim // NVFP4_BLOCK_SIZE)
                )
                expected[f"{name}_weight_scale_2"] = ExpertTensorSpec(("F32",), num_values=scale_count)
            else:
                expected[name] = ExpertTensorSpec(FLOAT_SAFETENSORS_DTYPES, (experts, out_dim, in_dim))
    return expected
