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

# Provenance: the reference model below is adapted from the Dory2.0 model of vLLM, vllm-project/vllm#69214:
#   source: https://github.com/shan18/vllm at revision 46aa641c55ba7f2462039409f367bfa9d524805c
#   files: vllm/model_executor/models/dory2.py, vllm/model_executor/layers/mamba/gdn/gated_delta_product.py
#   license: Apache License 2.0 (SPDX-License-Identifier: Apache-2.0)
#   notices: SPDX-FileCopyrightText: Copyright contributors to the vLLM project;
#            Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Generate the Dory2 goldens with a plain float64 reference of the released model.

Transformers has no Dory2 model, so this script carries its own reference: a direct, token-by-token transcription
of the Dory2 model in vLLM (vllm-project/vllm#69214 at shan18/vllm@46aa641c55ba7f2462039409f367bfa9d524805c,
``vllm/model_executor/models/dory2.py`` and ``vllm/model_executor/layers/mamba/gdn/gated_delta_product.py``). It
loops over sequences, tokens, Householder steps and heads, and imports nothing from Automodel. Run it on CPU:

    python generate_reference.py reference.npz

The archive holds random weights under the checkpoint names, the packed input, the logits for two loop counts and
the gradients of ``sum(logits * cotangent)`` for a few weights. ``reference.json`` records the configuration.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SEED = 2026
CONFIG = {
    "model_type": "dory2",
    "architectures": ["Dory2ForCausalLM"],
    "vocab_size": 64,
    "hidden_size": 32,
    "num_hidden_layers": 9,
    "layer_types": ["linear_attention", "full_attention", "mlp"] * 3,
    "n_input_layers": 3,
    "n_recurrent_layers": 3,
    "n_output_layers": 3,
    "n_recurrent_loops": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "intermediate_size": 48,
    "hidden_act": "relu2",
    "linear_num_value_heads": 4,
    "linear_value_head_dim": 8,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 8,
    "linear_conv_kernel_dim": 4,
    "linear_num_householder": 3,
    "loop_conditioning_hidden_size": 16,
    "loop_conditioning_max_loops": 4,
    "loop_adapter_rank": 8,
    "loop_input_mixing": True,
    "rms_norm_eps": 1e-5,
    "tie_word_embeddings": False,
}
# Sequence lengths of the packed input: one shorter than the convolution and a single token.
LENGTHS = (11, 3, 1)
LOOP_COUNTS = (1, 3)
GRADIENTS = (
    "model.embed_tokens.weight",
    "model.layers.0.mixer.A_log",
    "model.layers.0.mixer.conv1d.weight",
    "model.layers.3.mixer.k_proj.weight",
    "model.layers.4.mixer.q_proj.weight",
    "model.layers.4.loop_conditioning.down_proj.weight",
    "model.layers.5.mixer.up_proj.weight",
    "model.loop_conditioner.mlp.0.weight",
    "model.loop_seam.exit_gate.weight",
    "model.state_update.base_alpha_raw",
    "lm_head.weight",
)


def weight_shapes() -> dict[str, tuple[int, ...]]:
    """Checkpoint names and shapes of every weight of the :data:`CONFIG` model."""
    c = CONFIG
    h, cond, rank = c["hidden_size"], c["loop_conditioning_hidden_size"], c["loop_adapter_rank"]
    m = c["linear_num_householder"]
    value_dim = c["linear_num_value_heads"] * c["linear_value_head_dim"]
    key_dim = c["linear_num_key_heads"] * c["linear_key_head_dim"]
    shapes = {"model.embed_tokens.weight": (c["vocab_size"], h), "lm_head.weight": (c["vocab_size"], h)}
    for i, layer_type in enumerate(c["layer_types"]):
        p = f"model.layers.{i}."
        shapes[p + "norm.weight"] = (h,)
        if layer_type == "linear_attention":
            conv_dim = m * value_dim + (m + 1) * key_dim
            shapes.update(
                {
                    p + "mixer.z_proj.weight": (value_dim, h),
                    p + "mixer.v_proj.weight": (m * value_dim, h),
                    p + "mixer.k_proj.weight": (m * key_dim, h),
                    p + "mixer.q_proj.weight": (key_dim, h),
                    p + "mixer.b_proj.weight": (m * c["linear_num_value_heads"], h),
                    p + "mixer.a_proj.weight": (c["linear_num_value_heads"], h),
                    p + "mixer.conv1d.weight": (conv_dim, 1, c["linear_conv_kernel_dim"]),
                    p + "mixer.A_log": (c["linear_num_value_heads"],),
                    p + "mixer.dt_bias": (c["linear_num_value_heads"],),
                    p + "mixer.norm.weight": (value_dim,),
                    p + "mixer.out_proj.weight": (h, value_dim),
                }
            )
        elif layer_type == "full_attention":
            q_size, kv_size = c["num_attention_heads"] * c["head_dim"], c["num_key_value_heads"] * c["head_dim"]
            shapes.update(
                {
                    p + "mixer.q_proj.weight": (q_size, h),
                    p + "mixer.k_proj.weight": (kv_size, h),
                    p + "mixer.v_proj.weight": (kv_size, h),
                    p + "mixer.o_proj.weight": (h, q_size),
                }
            )
        else:
            shapes[p + "mixer.up_proj.weight"] = (c["intermediate_size"], h)
            shapes[p + "mixer.down_proj.weight"] = (h, c["intermediate_size"])
        if i >= c["n_input_layers"]:
            q = p + "loop_conditioning."
            for head in ("gamma_head", "beta_head", "gate_head"):
                shapes[q + head + ".weight"], shapes[q + head + ".bias"] = (h, cond), (h,)
            shapes[q + "adapter_gate.weight"], shapes[q + "adapter_gate.bias"] = (rank, cond), (rank,)
            shapes[q + "down_proj.weight"], shapes[q + "up_proj.weight"] = (rank, h), (h, rank)
    shapes["model.norm_f.weight"] = (h,)
    shapes["model.loop_conditioner.mlp.0.weight"], shapes["model.loop_conditioner.mlp.0.bias"] = (
        (cond, 2 * cond),
        (cond,),
    )
    shapes["model.loop_conditioner.mlp.2.weight"], shapes["model.loop_conditioner.mlp.2.bias"] = (cond, cond), (cond,)
    shapes["model.loop_seam.entry_norm.weight"] = (h,)
    for head in ("entry_gamma", "entry_beta", "exit_gate", "input_mix"):
        shapes[f"model.loop_seam.{head}.weight"], shapes[f"model.loop_seam.{head}.bias"] = (h, cond), (h,)
    shapes["model.state_update.proj.weight"], shapes["model.state_update.proj.bias"] = (h, h), (h,)
    shapes["model.state_update.base_alpha_raw"] = (h,)
    return shapes


def random_weights(generator: torch.Generator) -> dict[str, torch.Tensor]:
    """Random float32 weights: norms near 1, everything else ``N(0, 0.3^2)`` (conditioning included)."""
    weights = {}
    for name, shape in weight_shapes().items():
        noise = torch.randn(shape, generator=generator, dtype=torch.float32)
        weights[name] = 1 + 0.1 * noise if name.endswith("norm.weight") else 0.3 * noise
    return weights


def rms_norm(x, weight):
    """RMSNorm over the last axis."""
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + CONFIG["rms_norm_eps"]) * weight


def linear(w, name, x):
    """``x @ W^T + b`` of the weights stored under ``name``."""
    out = x @ w[name + ".weight"].T
    bias = w.get(name + ".bias")
    return out if bias is None else out + bias


def l2_normalize(x):
    """Unit-length vector with fla's epsilon."""
    return x / torch.sqrt(x.square().sum() + 1e-6)


def sinusoidal(value, dim):
    """``[cos(100 v f), sin(100 v f)]`` with ``f = 100 ** (-i / (dim / 2))``."""
    half = dim // 2
    freqs = torch.exp(-math.log(100.0) * torch.arange(half, dtype=torch.float64) / half)
    return torch.cat([torch.cos(value * freqs * 100.0), torch.sin(value * freqs * 100.0)])


def attention(w, p, x):
    """Causal grouped-query attention without positional embedding, one sequence ``x`` [tokens, hidden]."""
    c = CONFIG
    heads, kv_heads, d = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    q = linear(w, p + "q_proj", x).view(-1, heads, d)
    k = linear(w, p + "k_proj", x).view(-1, kv_heads, d)
    v = linear(w, p + "v_proj", x).view(-1, kv_heads, d)
    out = torch.zeros_like(q)
    for t in range(x.shape[0]):
        for head in range(heads):
            kv = head // (heads // kv_heads)
            scores = (k[: t + 1, kv] @ q[t, head]) / math.sqrt(d)
            out[t, head] = torch.softmax(scores, 0) @ v[: t + 1, kv]
    return linear(w, p + "o_proj", out.reshape(x.shape[0], -1))


def gated_delta_product(w, p, x):
    """Gated DeltaProduct mixer on one sequence ``x`` [tokens, hidden]."""
    c = CONFIG
    m, hv, vd = c["linear_num_householder"], c["linear_num_value_heads"], c["linear_value_head_dim"]
    hk, kd, width = c["linear_num_key_heads"], c["linear_key_head_dim"], c["linear_conv_kernel_dim"]
    tokens = x.shape[0]
    mixed = torch.cat([linear(w, p + "v_proj", x), linear(w, p + "k_proj", x), linear(w, p + "q_proj", x)], -1)
    padded = torch.cat([mixed.new_zeros(width - 1, mixed.shape[1]), mixed])
    kernel = w[p + "conv1d.weight"][:, 0]
    conv = torch.stack([(kernel * padded[t : t + width].T).sum(-1) for t in range(tokens)])
    conv = F.silu(conv)
    v, k, q = conv.split([m * hv * vd, m * hk * kd, hk * kd], -1)
    v, k, q = v.view(tokens, m, hv, vd), k.view(tokens, m, hk, kd), q.view(tokens, hk, kd)
    g = -torch.exp(w[p + "A_log"]) * F.softplus(linear(w, p + "a_proj", x) + w[p + "dt_bias"])
    beta = torch.sigmoid(linear(w, p + "b_proj", x)).view(tokens, m, hv)
    state = x.new_zeros(hv, kd, vd)
    out = x.new_zeros(tokens, hv, vd)
    for t in range(tokens):
        state = state * torch.exp(g[t])[:, None, None]
        for step in range(m):
            new_state = []
            for head in range(hv):
                key = l2_normalize(k[t, step, head // (hv // hk)])
                error = v[t, step, head] - state[head].T @ key
                new_state.append(state[head] + beta[t, step, head] * torch.outer(key, error))
            state = torch.stack(new_state)
        for head in range(hv):
            out[t, head] = state[head].T @ (l2_normalize(q[t, head // (hv // hk)]) / math.sqrt(kd))
    gated = out.reshape(tokens, -1) * F.silu(linear(w, p + "z_proj", x))
    groups = gated.view(tokens, hk, -1)
    groups = groups * torch.rsqrt(groups.square().mean(-1, keepdim=True) + c["rms_norm_eps"])
    return linear(w, p + "out_proj", groups.reshape(tokens, -1) * w[p + "norm.weight"])


def layer(w, i, x, cond):
    """Pre-norm residual layer ``i``, conditioned on ``cond`` from the recurrent block on."""
    p = f"model.layers.{i}."
    hidden = rms_norm(x, w[p + "norm.weight"])
    gate = None
    if cond is not None:
        q = p + "loop_conditioning."
        hidden = (1 + linear(w, q + "gamma_head", cond)) * hidden + linear(w, q + "beta_head", cond)
        adapter = linear(w, q + "adapter_gate", cond) * (hidden @ w[q + "down_proj.weight"].T)
        hidden = hidden + adapter @ w[q + "up_proj.weight"].T
        gate = 1 + linear(w, q + "gate_head", cond)
    layer_type = CONFIG["layer_types"][i]
    if layer_type == "linear_attention":
        hidden = gated_delta_product(w, p + "mixer.", hidden)
    elif layer_type == "full_attention":
        hidden = attention(w, p + "mixer.", hidden)
    else:
        hidden = linear(w, p + "mixer.down_proj", F.relu(linear(w, p + "mixer.up_proj", hidden)).square())
    return x + (hidden if gate is None else hidden * gate)


def forward(w, ids, num_loops):
    """Logits [tokens, vocab] of one sequence ``ids`` [tokens] with ``num_loops`` recurrent loops."""
    c = CONFIG
    n_in, n_rec = c["n_input_layers"], c["n_recurrent_layers"]
    max_loops, dim = c["loop_conditioning_max_loops"], c["loop_conditioning_hidden_size"]
    budget = min(num_loops, max_loops) / max_loops
    conds = []
    for step in range(num_loops + 1):
        embedding = torch.cat([sinusoidal(min((step + 1) / num_loops, 1.0), dim), sinusoidal(budget, dim)])
        hidden = F.silu(linear(w, "model.loop_conditioner.mlp.0", embedding))
        conds.append(linear(w, "model.loop_conditioner.mlp.2", hidden))
    x = w["model.embed_tokens.weight"][ids]
    for i in range(n_in):
        x = layer(w, i, x, None)
    input_h = state = x
    seam = "model.loop_seam."
    for loop in range(num_loops):
        c_loop = conds[loop]
        loop_input = state + input_h
        x = loop_input
        if loop > 0:
            x = (1 + linear(w, seam + "entry_gamma", c_loop)) * rms_norm(loop_input, w[seam + "entry_norm.weight"])
            x = x + linear(w, seam + "entry_beta", c_loop) + linear(w, seam + "input_mix", c_loop) * input_h
        for i in range(n_in, n_in + n_rec):
            x = layer(w, i, x, c_loop)
        step = torch.sigmoid(linear(w, "model.state_update.proj", loop_input))
        new_state = state + step * F.softplus(w["model.state_update.base_alpha_raw"]) * (x - state)
        exit_gate = (1.0 if loop == 0 else 0.0) + linear(w, seam + "exit_gate", c_loop)
        state = state + exit_gate * (new_state - state)
    x = state
    for i in range(n_in + n_rec, c["num_hidden_layers"]):
        x = layer(w, i, x, conds[num_loops])
    return rms_norm(x, w["model.norm_f.weight"]) @ w["lm_head.weight"].T


def main(path: Path) -> None:
    """Write the goldens to ``path`` (``.npz``) and the configuration next to it (``reference.json``)."""
    generator = torch.Generator().manual_seed(SEED)
    weights32 = random_weights(generator)
    ids = torch.randint(0, CONFIG["vocab_size"], (sum(LENGTHS),), generator=generator)
    cotangent = torch.randn(sum(LENGTHS), CONFIG["vocab_size"], generator=generator)
    bounds = np.cumsum((0,) + LENGTHS)
    arrays = {f"weight/{name}": tensor.numpy() for name, tensor in weights32.items()}
    arrays["input_ids"], arrays["cotangent"] = ids.numpy(), cotangent.numpy()
    for num_loops in LOOP_COUNTS:
        weights = {name: t.double().requires_grad_(name in GRADIENTS) for name, t in weights32.items()}
        logits = torch.cat([forward(weights, ids[a:b], num_loops) for a, b in zip(bounds[:-1], bounds[1:])])
        (logits * cotangent.double()).sum().backward()
        arrays[f"logits/{num_loops}"] = logits.detach().float().numpy()
        for name in GRADIENTS:
            arrays[f"grad/{num_loops}/{name}"] = weights[name].grad.float().numpy()
    np.savez_compressed(path, **arrays)
    meta = {
        "source": "float64 transcription of vLLM's Dory2 (see generate_reference.py)",
        "torch_version": torch.__version__,
        "seed": SEED,
        "lengths": list(LENGTHS),
        "loop_counts": list(LOOP_COUNTS),
        "gradients": list(GRADIENTS),
        "config": CONFIG,
    }
    path.with_name("reference.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
