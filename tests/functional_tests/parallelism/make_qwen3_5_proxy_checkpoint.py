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

"""Build a randomly-initialized checkpoint shaped like the dense Qwen3.5/3.6 VLMs.

``L2_Parallelism_Qwen3_5_Dense_TP2_Parity.sh`` needs a model small enough for the
2-GPU PR runners that runs the decoder of
``examples/vlm_finetune/qwen3_5/qwen3_6_27b_medpix_cp1_2k_2node_100steps.yaml``
under the same tensor-parallel plan. This writes one to a temporary directory at
test time, so nothing has to be staged in ``TEST_DATA_DIR``.

The test loads this checkpoint with ``from_pretrained`` rather than building the
model with ``from_config``, for the reason ``make_gemma4_proxy_checkpoint.py``
gives: ``from_config`` does not re-run Hugging Face's initializer for this NeMo
class, so ``lm_head`` stays zero, the logits are uniform and the loss is pinned at
``ln(vocab_size)``. Loading one checkpoint also gives both test legs the same
weights.

Usage:
    python make_qwen3_5_proxy_checkpoint.py --output-dir DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config

TEXT_CONFIG: dict = {
    "vocab_size": 32000,
    "hidden_size": 256,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "intermediate_size": 512,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
    # The recipe's pattern: linear attention with full attention every few layers.
    "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "linear_num_key_heads": 4,
    "linear_num_value_heads": 8,
    # The model rotates a quarter of each head, 8 of 32 dims, so the M-RoPE
    # sections must sum to 4 frequencies.
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000000.0,
        "partial_rotary_factor": 0.25,
        "mrope_section": [2, 1, 1],
        "mrope_interleaved": True,
    },
}

# The test feeds no images, so the vision tower only has to load.
VISION_CONFIG: dict = {
    "depth": 1,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_heads": 4,
    "out_hidden_size": TEXT_CONFIG["hidden_size"],
    "num_position_embeddings": 16,
}


def build_config() -> Qwen3_5Config:
    """Build the shrunk Qwen3.5 composite config.

    Returns:
        A ``Qwen3_5Config`` whose ``architectures`` entry routes ``from_pretrained``
        to the NeMo class through MODEL_ARCH_MAPPING.
    """
    return Qwen3_5Config(
        text_config=dict(TEXT_CONFIG),
        vision_config=dict(VISION_CONFIG),
        architectures=["Qwen3_5ForConditionalGeneration"],
        tie_word_embeddings=False,
    )


def main() -> None:
    """Write a randomly-initialized proxy checkpoint."""
    parser = argparse.ArgumentParser(description="Build a dense Qwen3.5 VLM proxy checkpoint")
    parser.add_argument("--output-dir", required=True, help="Directory to write the checkpoint into")
    parser.add_argument("--seed", type=int, default=1234, help="Seed for weight initialization")
    args = parser.parse_args()

    # Built with the stock HF class, not the NeMo subclass: this script only
    # produces an on-disk artifact, and NeMo's ``save_pretrained`` override
    # requires a live checkpointer.
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    # Plain construction (no no_init_weights / meta device) so HF's initializer
    # runs and the weights are random rather than zero.
    model = Qwen3_5ForConditionalGeneration(build_config()).to(torch.bfloat16)

    head_absmax = float(model.lm_head.weight.detach().abs().max())
    if head_absmax == 0.0:
        raise RuntimeError(
            "Proxy checkpoint would have a zero lm_head: HF initialization did not run. "
            "Its logits would be uniform, which makes the parity comparison vacuous."
        )

    model.save_pretrained(str(output_dir))
    print(f"Wrote Qwen3.5 proxy checkpoint to {output_dir} (lm_head absmax {head_absmax:.6f})")


if __name__ == "__main__":
    main()
