# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the CPU/FP32 fixture in an isolated Transformers checkout.

Use Transformers commit 253bd4a79290501c0b8872347e2ce5a15a237566 (PR #52355)
and the torch version recorded in provenance.json, then run this file on CPU.
It uses Hugging Face eager attention, disables inference caching, and captures
top-k inputs and outputs without changing the reference implementation.
"""

import hashlib
import inspect
import json
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import AutoConfig, AutoModelForImageTextToText

out = Path(__file__).resolve().parent
torch.set_num_threads(1)
torch.manual_seed(235)
text = dict(
    hidden_size=16,
    vocab_size=32,
    intermediate_size=24,
    moe_intermediate_size=8,
    num_hidden_layers=4,
    num_attention_heads=2,
    num_key_value_heads=2,
    q_lora_rank=8,
    kv_lora_rank=8,
    qk_nope_head_dim=8,
    qk_rope_head_dim=64,
    v_head_dim=8,
    index_head_dim=128,
    index_n_heads=4,
    index_topk=4,
    n_shared_experts=1,
    n_routed_experts=4,
    num_experts_per_tok=2,
    n_group=1,
    topk_group=1,
    indexer_types=["full", "shared", "full", "shared"],
    mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
    loop_prelude_layers=1,
    loop_layers=2,
    loop_coda_layers=1,
    loop_cycles=2,
    loop_swa_window=3,
    max_position_embeddings=1048576,
    rope_parameters=dict(
        rope_theta=8000000.0, rope_type="default", mrope_section=[8, 12, 12], partial_rotary_factor=1.0
    ),
    num_nextn_predict_layers=0,
    pad_token_id=0,
    eos_token_id=1,
    use_cache=False,
    dtype="float32",
)
vision = dict(
    depth=1,
    hidden_size=16,
    num_heads=2,
    out_hidden_size=16,
    intermediate_size=24,
    projection_intermediate_size=16,
    patch_size=2,
    temporal_patch_size=1,
    spatial_merge_size=2,
    dtype="float32",
)
spec = dict(
    text_config=text,
    vision_config=vision,
    image_token_id=31,
    video_token_id=30,
    dtype="float32",
    eos_token_id=1,
    tie_word_embeddings=False,
)
cfg = AutoConfig.for_model("glm_loop", **spec)
cfg._attn_implementation = "eager"
model = AutoModelForImageTextToText.from_config(cfg).float()
model_source_hash = hashlib.sha256(Path(inspect.getfile(type(model))).read_bytes()).hexdigest()
if model_source_hash != "2d5160fcabc47d26b7e97d932111cf12a40b8d9313cbbb87d2f096cf7063b413":
    raise RuntimeError("Use the unmodified Transformers GLM-5.4 implementation at the revision below.")
model.train()
with torch.no_grad():
    for i, gate in enumerate(model.model.language_model.loop_damp_gates):
        gate.weight.normal_(std=0.21)
        gate.bias.fill_(0.2 - i * 0.35)
    for layer in model.model.language_model.layers[1:]:
        layer.mlp.gate.e_score_correction_bias.uniform_(-0.016, 0.016)


def release_state(items):
    result = {}
    for name, value in items:
        if value is None:
            continue
        v = value.detach().cpu().contiguous()
        if ".loop_damp_gates." in name:
            cycle, attr = name.split(".loop_damp_gates.")[1].split(".")
            result[f"loop_region_gate_1_{cycle}.{attr}"] = v
        elif name.endswith(".experts.gate_up_proj") or name.endswith(".experts.down_proj"):
            expert_prefix, proj = name.rsplit(".", 1)
            for e, w in enumerate(v):
                if proj == "gate_up_proj":
                    chunk = w.chunk(2, dim=0)
                    for key, val in zip(("gate_proj", "up_proj"), chunk):
                        result[f"{expert_prefix}.{e}.{key}.weight"] = val.clone()
                else:
                    result[f"{expert_prefix}.{e}.down_proj.weight"] = w.clone()
        else:
            result[name] = v.clone()
    return result


gold = {}


class RecordIndexScores(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.topk.default and args[0].shape == (1, 12, 12):
            idx = sum(k.startswith("scores.") for k in gold)
            gold[f"scores.{idx}"] = args[0].detach().clone()
        return func(*args, **(kwargs or {}))


def observe_layer(name):
    def hook(_module, _args, outputs):
        key = f"block.{name}."
        i = sum(k.startswith(key) for k in gold)
        gold[key + str(i)] = outputs[0].detach().clone()

    return hook


def observe_indexer(name):
    def hook(_module, _args, idx):
        gold[f"indexer.{name}"] = idx.detach().clone()

    return hook


for i, layer in enumerate(model.model.language_model.layers):
    layer.register_forward_hook(observe_layer(i))
    if layer.self_attn.indexer is not None:
        layer.self_attn.indexer.register_forward_hook(observe_indexer(i))

ids = torch.tensor([[3, 7, 12, 4, 19, 11, 25, 16, 9, 1, 29, 14]])
gold["input_ids"] = ids
with RecordIndexScores():
    outputs = model(input_ids=ids, use_cache=False)
gold["logits"] = outputs.logits.detach()
target = (ids + 3) % text["vocab_size"]
loss = torch.nn.functional.cross_entropy(outputs.logits.flatten(0, 1), target.flatten())
loss.backward()
gold["loss"] = loss.detach()
weights = release_state(model.state_dict().items())
grads = release_state([(n, p.grad) for n, p in model.named_parameters()])
for k in [
    "loop_region_gate_1_0.weight",
    "loop_region_gate_1_1.bias",
    "model.language_model.layers.1.mlp.experts.0.gate_proj.weight",
    "model.language_model.layers.2.self_attn.kv_a_proj_with_mqa.weight",
    "model.language_model.layers.2.mlp.gate.weight",
    "lm_head.weight",
]:
    gold["grad." + k] = grads[k]
save_file(weights, str(out / "release_weights.safetensors"))
save_file(gold, str(out / "reference.safetensors"))
(out / "config.json").write_text(json.dumps(spec, indent=2) + "\n")
meta = {
    "reference_sha": "253bd4a79290501c0b8872347e2ce5a15a237566",
    "modeling_source_sha256": model_source_hash,
    "transformers": transformers.__version__,
    "torch": str(torch.__version__),
    "seed": 235,
    "attention": "eager",
    "reference_patches": [],
    "token_count": 12,
    "index_topk": 4,
    "sparse_queries": 8,
    "weights": len(weights),
    "gold_outputs": list(gold),
}
(out / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n")
print(json.dumps(meta, indent=2))
