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

"""Generate offline CPU parity data with the checkpoint's own RelicForCausalLM.

Run with the pinned Transformers release and an audited, local snapshot of
https://huggingface.co/mlx-community/Relic-Y2K-20B-Chat-bf16/tree/f0f70f21458f646387857348a0ed0601863d30a5
(General Reasoning, Apache-2.0). Only modeling_relic.py is required. No trained
weights are used. The tiny window makes both sides of the boundary observable.

    python generate_reference.py /path/to/snapshot
"""

import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, Qwen3Config

CONFIG = {
    "architectures": ["Y2kSwaForCausalLM"],
    "model_type": "qwen3",
    "auto_map": {"AutoModelForCausalLM": "modeling_relic.RelicForCausalLM"},
    "vocab_size": 32,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "layer_types": ["sliding_attention", "full_attention"],
    "use_sliding_window": True,
    "sliding_window": 4,
    "max_position_embeddings": 131072,
    "rope_local_base_freq": 10000.0,
    "rope_theta": 1000000.0,
    "rope_scaling": None,
    "tie_word_embeddings": False,
    "use_cache": False,
}


def main(snapshot: Path) -> None:
    """Run General Reasoning's implementation in isolation and save the reference tensors."""
    digest = hashlib.sha256((snapshot / "modeling_relic.py").read_bytes()).hexdigest()
    if digest != "5f1b18b1061d7e1f7b6a05f7db306ed19e9a44eddad96e2cf85715fabc775a37":  # pragma: allowlist secret
        raise ValueError("Unexpected modeling_relic.py revision")
    torch.manual_seed(19)
    config = Qwen3Config(**CONFIG)
    config.name_or_path = str(snapshot)
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True).eval()
    assert type(model).__name__ == "RelicForCausalLM"
    tokens = torch.randint(config.vocab_size, (2, 12))
    positions = torch.tensor([range(12), range(4090, 4102)])
    mask = torch.ones_like(tokens)
    mask[1, -2:] = 0
    inputs = {"input_ids": tokens, "position_ids": positions, "attention_mask": mask}
    outputs = model(**inputs, labels=tokens)
    outputs.loss.backward()
    tensors = {
        **inputs,
        "logits": outputs.logits.detach(),
        "loss": outputs.loss.detach(),
        **model.state_dict(),
        **{"grad." + name: param.grad.clone() for name, param in model.named_parameters()},
    }
    # Keep the BF16 backend in sync with test_publisher_logits_loss_and_gradients.
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        tensors["bf16_logits"] = model.bfloat16()(**inputs).logits
    save_file(tensors, Path(__file__).with_name("reference.safetensors"), metadata={"config": json.dumps(CONFIG)})


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
