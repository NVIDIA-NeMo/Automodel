# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the routed-expert tensors of a Muse Spark Open checkpoint against its quantization config."""

from __future__ import annotations

import glob
import json
import logging
import os
import re

from nemo_automodel.components.models.muse_spark.config import MuseSpark1xOmniConfig

logger = logging.getLogger(__name__)

_EXPERT_TENSOR = re.compile(
    r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)(_weight_scale|_weight_scale_2)?"
)
_FLOAT_DTYPES = ("BF16", "F16", "F32")


def validate_expert_tensors(config: MuseSpark1xOmniConfig) -> None:
    """Refuse a checkpoint whose routed-expert tensors differ from what the config makes the model hold.

    The checkpoint load copies each tensor into the model's storage and converts the dtype on the way, so
    4-bit codes read into BF16 experts, or the reverse, would load without an error. The safetensors headers
    of the checkpoint ``config.name_or_path`` (a local directory, or a Hub ID resolved in the default local
    Hugging Face cache) are compared with ``config.nvfp4_expert_layers``:

    - a layer listed there holds, per projection, ``U8`` codes [experts, out, in / 2], ``F8_E4M3`` block scales
      [experts, out, in / 16] and ``F32`` projection scales (two per expert for the fused gate/up projection,
      one for the down projection);
    - any other layer holds floating-point experts [experts, out, in] and no scales.

    A checkpoint found in neither place is not checked.

    Raises:
        ValueError: If an expert tensor is missing or has another dtype or shape.
    """
    # The base load reads a Hub id from the local Hugging Face cache; resolve it the same way and check that directory.
    from nemo_automodel.components.checkpoint.checkpointing import _get_hf_safetensors_reference_path

    checkpoint_dir = _get_hf_safetensors_reference_path(None, config.name_or_path)
    files = sorted(glob.glob(os.path.join(checkpoint_dir, "*.safetensors"))) if checkpoint_dir else []
    if not files:
        logger.warning("%r is not a local safetensors checkpoint: expert tensors not checked", config.name_or_path)
        return
    # (layer, projection) -> {"", "_weight_scale", "_weight_scale_2"} -> (dtype, shape)
    found: dict[tuple[int, str], dict[str, tuple[str, list[int]]]] = {}
    for file_name in files:
        with open(file_name, "rb") as stream:
            header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
        for key, entry in header.items():
            match = _EXPERT_TENSOR.fullmatch(key)
            if match and int(match[1]) < config.num_hidden_layers:
                found.setdefault((int(match[1]), match[2]), {})[match[3] or ""] = (entry["dtype"], entry["shape"])

    experts, inner, latent = config.num_local_experts, config.moe_intermediate_size, config.expert_hidden_size
    dims = {"gate_up_proj": (2 * inner, latent, 2 * experts), "down_proj": (latent, inner, experts)}
    for layer in range(config.num_hidden_layers):
        for projection, (out_dim, in_dim, scale_count) in dims.items():
            name = f"model.language_model.layers.{layer}.mlp.experts.{projection}"
            tensors = found.get((layer, projection), {})
            if layer in config.nvfp4_expert_layers:
                expected = {
                    "": (("U8",), [experts, out_dim, in_dim // 2]),
                    "_weight_scale": (("F8_E4M3",), [experts, out_dim, in_dim // 16]),
                    "_weight_scale_2": (("F32",), None),
                }
            else:
                expected = {"": (_FLOAT_DTYPES, [experts, out_dim, in_dim])}
            if tensors.keys() != expected.keys():
                raise ValueError(
                    f"{name}: the checkpoint holds tensors with suffixes {sorted(tensors)}, the quantization "
                    f"config makes the model expect {sorted(expected)}"
                )
            for suffix, (dtypes, shape) in expected.items():
                dtype, found_shape = tensors[suffix]
                count = 1
                for size in found_shape:
                    count *= size
                if dtype not in dtypes or (found_shape != shape if shape is not None else count != scale_count):
                    raise ValueError(
                        f"{name}{suffix}: expected dtype {' or '.join(dtypes)} and "
                        f"{f'shape {shape}' if shape is not None else f'{scale_count} values'}, "
                        f"found {dtype} {found_shape}"
                    )
