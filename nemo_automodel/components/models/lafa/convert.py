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
#
# Provenance: the adaptation of an autoregressive checkpoint is adapted from large-flow-lms
# (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0:
#   train_flow.py (_load_backbone_and_tokenizer, lines 308-345: the backbone is loaded and lm_head is untied as a
#     clone of the input embedding)
#   src/lafa/flow_model.py (FlowModelWrapper.__init__, lines 100-111: noise_sigma is the standard deviation of the
#     embedding table as loaded, in bfloat16, and the embedding-norm buffer starts at zero)
#   train_flow.py (FlowConfig, lines 139-141 and 149-152: the training defaults time_warp_num_bins 200 and
#     time_warp_start_step 500 of a run that starts from an autoregressive model)
# The original adapts the backbone in memory at the start of every run; this module writes the result once as a
# Lafa checkpoint.

"""Convert a Qwen2 or Qwen3 causal-LM checkpoint into a Lafa checkpoint that predicts exactly as the base model.

The backbone keeps the base weights, ``lm_head`` becomes an untied clone of the input embedding, and the Lafa modules
take their own initialisation: a fresh time embedding, adaLN at identity (``adaln_init_scale`` 0, ``adaln_gate_init``
1) and zero self-conditioning layers. The clean half of a forward therefore gives the base model's logits.

Usage::

    python -m nemo_automodel.components.models.lafa.convert \\
        --source <qwen_checkpoint_dir> --output <lafa_checkpoint_dir> --flow-config <flow_settings.json>

``--flow-config`` is a JSON object of flow settings (``LAFA_FLOW_SETTINGS``), for example the ``flow_config`` of a
released Lafa ``config.json``. If it leaves out ``time_warp_num_bins`` or ``time_warp_start_step``, the checkpoint
gets 200 and 500, the original training script's defaults.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa.config import LAFA_BACKBONE_MODEL_TYPES, LafaConfig, LafaFlowConfig
from nemo_automodel.components.models.lafa.model import LafaForCausalLM

__all__ = ["convert_qwen_to_lafa"]

logger = logging.getLogger(__name__)

# The tokenizer files a Qwen checkpoint carries; those present are copied, so the Lafa checkpoint is self-contained.
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
)
# A converted checkpoint is trained next as the original trains from an autoregressive model, so these two settings
# take the original training script's defaults, not the flow wrapper's (100 and 0) that LafaConfig falls back to.
_FROM_AR_FLOW_DEFAULTS: LafaFlowConfig = {"time_warp_num_bins": 200, "time_warp_start_step": 500}
# Plain PyTorch modules, whatever hardware is visible. The default backend picks Transformer Engine layers when it and
# CUDA are present, and those add `_extra_state` entries that a Qwen checkpoint does not have.
_CONVERSION_BACKEND = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", rope="torch", rope_fusion=False)
_EMBEDDING_KEY = "model.embed_tokens.weight"
_LM_HEAD_KEY = "lm_head.weight"


def convert_qwen_to_lafa(
    source_dir: str | Path,
    output_dir: str | Path,
    flow_config: LafaFlowConfig,
) -> LafaConfig:
    """Write a Lafa checkpoint whose clean-half logits equal those of the Qwen checkpoint in ``source_dir``.

    ``output_dir`` receives ``config.json`` (a ``LafaConfig``), ``model.safetensors`` with the released checkpoints'
    key names, and the source's tokenizer files. The weights keep the source dtype. ``noise_sigma`` is the standard
    deviation of the embedding table in bfloat16, as the original computes it.

    Args:
        source_dir: A Qwen2 or Qwen3 causal-LM checkpoint: ``config.json`` and ``*.safetensors``.
        output_dir: The directory to write; created if missing.
        flow_config: The flow settings by name. ``time_warp_num_bins`` and ``time_warp_start_step`` default to 200
            and 500; each other one left out takes the original FlowModelWrapper default.

    Returns:
        The configuration that was written.

    Raises:
        ValueError: If the source is not a Qwen2 or Qwen3 checkpoint, has no weights, omits ``lm_head`` without
            tying it, or does not match the backbone; or if ``flow_config`` is invalid or does not start adaLN at
            identity.
    """
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    backbone_config = AutoConfig.from_pretrained(source_dir)
    if backbone_config.model_type not in LAFA_BACKBONE_MODEL_TYPES:
        raise ValueError(
            f"Lafa converts {sorted(LAFA_BACKBONE_MODEL_TYPES)} checkpoints, got model_type "
            f"{backbone_config.model_type!r} in {source_dir}."
        )
    weights = load_safetensors_weights(source_dir)
    if _EMBEDDING_KEY not in weights:
        raise ValueError(f"{source_dir} has no {_EMBEDDING_KEY!r}.")
    embedding = weights[_EMBEDDING_KEY]
    if _LM_HEAD_KEY not in weights:
        if not backbone_config.tie_word_embeddings:
            raise ValueError(f"{source_dir} has no {_LM_HEAD_KEY!r} and does not tie it to the embedding.")
        weights[_LM_HEAD_KEY] = embedding.clone()
    # Lafa unties the head: from here on it trains separately from the embedding.
    backbone_config.tie_word_embeddings = False

    config = LafaConfig(
        backbone_config=backbone_config,
        flow_config={**_FROM_AR_FLOW_DEFAULTS, **flow_config},
        noise_sigma=embedding.to(torch.bfloat16).std().item(),
        # The Qwen checkpoint's RoPE frequencies stay unrounded, so the converted model predicts as the base model.
        rotary_buffer_dtype="float32",
        dtype=backbone_config.dtype,
    )
    flow = config.flow_settings
    if flow.adaln_init_scale != 0 or flow.adaln_gate_init != 1:
        raise ValueError(
            "Converting needs adaLN to start at identity (flow_config adaln_init_scale 0 and adaln_gate_init 1), "
            f"got adaln_init_scale {flow.adaln_init_scale} and adaln_gate_init {flow.adaln_gate_init}; otherwise "
            "the converted model no longer predicts as the base model."
        )
    config.architectures = [LafaForCausalLM.__name__]

    model = LafaForCausalLM(config, _CONVERSION_BACKEND)
    result = model.load_state_dict({f"backbone.{key}": value for key, value in weights.items()}, strict=False)
    if result.unexpected_keys:
        raise ValueError(f"{source_dir} has weights the Lafa backbone does not: {sorted(result.unexpected_keys)}.")
    if missing := sorted(key for key in result.missing_keys if key.startswith("backbone.")):
        raise ValueError(f"{source_dir} lacks backbone weights: {missing}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {key: value.contiguous() for key, value in model.state_dict().items()},
        str(output_dir / "model.safetensors"),
        metadata={"format": "pt"},
    )
    config.save_pretrained(output_dir)
    for name in TOKENIZER_FILES:
        if (source_dir / name).is_file():
            shutil.copyfile(source_dir / name, output_dir / name)
    return config


def load_safetensors_weights(source_dir: Path) -> dict[str, torch.Tensor]:
    """Read every ``*.safetensors`` shard of a checkpoint into one state dict.

    Raises:
        ValueError: If there is no shard, or two shards hold the same key.
    """
    shards = sorted(source_dir.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"{source_dir} has no *.safetensors weights.")
    weights: dict[str, torch.Tensor] = {}
    for shard in shards:
        tensors = load_file(str(shard))
        if repeated := sorted(weights.keys() & tensors.keys()):
            raise ValueError(f"{shard} repeats weights of another shard: {repeated}.")
        weights.update(tensors)
    return weights


def main(argv: Sequence[str] | None = None) -> None:
    """Run the conversion from the command line.

    Args:
        argv: The arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True, type=Path, help="Qwen2 or Qwen3 checkpoint directory.")
    parser.add_argument("--output", required=True, type=Path, help="Lafa checkpoint directory to write.")
    parser.add_argument("--flow-config", required=True, type=Path, help="JSON object of flow settings.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    flow_config = json.loads(args.flow_config.read_text())
    if not isinstance(flow_config, dict):
        parser.error(f"{args.flow_config} must hold a JSON object of flow settings.")
    config = convert_qwen_to_lafa(args.source, args.output, flow_config)
    logger.info("Wrote a Lafa checkpoint to %s (noise_sigma %s).", args.output, config.noise_sigma)


if __name__ == "__main__":
    main()
