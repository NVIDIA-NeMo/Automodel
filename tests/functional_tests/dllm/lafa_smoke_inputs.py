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

"""Write the inputs of the Lafa smoke test: a tiny random Lafa model, its tokenizer and a chat fixture.

    python tests/functional_tests/dllm/lafa_smoke_inputs.py <directory>

Nothing is downloaded.
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa.config import LafaConfig
from nemo_automodel.components.models.lafa.model import LafaForCausalLM

VOCAB = 32


def main() -> None:
    root = Path(sys.argv[1])
    torch.manual_seed(0)
    config = LafaConfig(
        backbone_config={
            "model_type": "qwen2",
            "vocab_size": VOCAB,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "max_position_embeddings": 128,
            "eos_token_id": 2,
        },
        flow_config={"bd_size": 4, "freeze_embed": False, "freeze_lm_head": False, "time_warp_num_bins": 10},
        noise_sigma=0.02,
        dtype=torch.float32,
    )
    # NeMo picks its own model class by this name; without it the config goes to Hugging Face, which has none.
    config.architectures = [LafaForCausalLM.__name__]
    backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch", rope="torch", rope_fusion=False)
    weights = {name: tensor.contiguous() for name, tensor in LafaForCausalLM(config, backend).state_dict().items()}
    config.save_pretrained(root / "model")
    save_file(weights, str(root / "model" / "model.safetensors"), metadata={"format": "pt"})

    words = ["<pad>", "<s>", "<e>", "user", "assistant", "[UNK]"] + [f"w{i}" for i in range(VOCAB - 6)]
    tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        eos_token="<e>",
        unk_token="[UNK]",
        additional_special_tokens=["<s>"],
    )
    fast.chat_template = (
        "{% for m in messages %}{{ '<s> ' + m['role'] + ' ' + m['content'] + ' <e> ' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<s> assistant ' }}{% endif %}"
    )
    fast.save_pretrained(root / "model")

    rows = [
        {
            "messages": [
                {"role": "user", "content": f"w{i} w{i + 1}"},
                {"role": "assistant", "content": " ".join(f"w{i + k}" for k in range(2, 10))},
            ]
        }
        for i in range(16)
    ]
    (root / "data.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
