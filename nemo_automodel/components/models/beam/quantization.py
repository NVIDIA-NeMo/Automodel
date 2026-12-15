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

"""Which routed experts a Beam checkpoint stores as NVFP4, read from its ``quantization_config``."""

import fnmatch
import re
from typing import NotRequired, TypedDict

from nemo_automodel.components.models.beam.config import BeamConfig
from nemo_automodel.components.quantization.nvfp4 import NVFP4_BLOCK_SIZE


class _Scheme(TypedDict):
    dynamic: bool
    num_bits: int
    type: str
    group_size: int


class _Group(TypedDict):
    weights: _Scheme
    input_activations: NotRequired[_Scheme]
    targets: list[str]


class BeamQuantizationConfig(TypedDict):
    """ModelOpt declaration in the ``config.json`` of an NVFP4 Beam export.

    ``ignore`` lists shell-style patterns of module names that are left unquantized; in the released export
    these are the embeddings, the head, the dense layers and each sparse layer's attention and router.
    """

    quant_method: str
    quant_algo: str
    config_groups: dict[str, _Group]
    ignore: list[str]
    producer: dict[str, str]


_EXPERT_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def nvfp4_expert_layers(config: BeamConfig) -> list[int]:
    """Return the decoder layers whose routed experts the checkpoint stores as NVFP4.

    Args:
        config: Beam config as read from the checkpoint's ``config.json``.

    Returns:
        Indices of the sparse layers whose expert projections no ``ignore`` pattern of the checkpoint's
        ``quantization_config`` matches; empty for a checkpoint without that block.

    Raises:
        ValueError: If the block declares anything but ModelOpt NVFP4 with 4-bit weights in blocks of
            ``NVFP4_BLOCK_SIZE``, or leaves only some expert projections of a layer unquantized.
    """
    quantization: BeamQuantizationConfig | None = config.to_dict().get("quantization_config")
    if not quantization:
        return []
    if quantization["quant_method"] != "modelopt" or quantization["quant_algo"] != "NVFP4":
        raise ValueError(
            "Beam reads ModelOpt NVFP4 checkpoints only; quantization_config has "
            f"quant_method={quantization['quant_method']!r}, quant_algo={quantization['quant_algo']!r}"
        )
    for name, group in quantization["config_groups"].items():
        weights = group["weights"]
        if (weights["num_bits"], weights["type"], weights["group_size"]) != (4, "float", NVFP4_BLOCK_SIZE):
            raise ValueError(
                f"quantization_config.config_groups[{name!r}]: Beam's packed experts hold 4-bit float weights in "
                f"blocks of {NVFP4_BLOCK_SIZE}, found {weights}"
            )
    ignored = re.compile("|".join(fnmatch.translate(pattern) for pattern in quantization["ignore"]))
    layers = []
    for layer in range(config.num_hidden_layers):
        if config.mlp_layer_types[layer] != "sparse":
            continue
        skipped = {
            ignored.match(f"model.layers.{layer}.mlp.experts.{expert}.{projection}") is not None
            for expert in range(config.num_experts)
            for projection in _EXPERT_PROJECTIONS
        }
        if skipped == {True, False}:
            raise ValueError(
                f"quantization_config.ignore leaves only some expert projections of layer {layer} unquantized; "
                "Beam holds the experts of a layer in one format"
            )
        if skipped == {False}:
            layers.append(layer)
    return layers
