# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nemotron Shortcut against an FP64 forward written here from the model definition.

The FP64 forward reads the published weight layout and uses none of the model's modules or helpers, so it also
checks the state-dict adapter: per-token loops for the gated delta product and for the routed experts, explicit
sums for the wide residual, and plain softmax attention.
"""

import copy
import json
import math
import threading
import types
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Replicate

from nemo_automodel.components._peft.module_matcher import ModuleMatcher
from nemo_automodel.components.distributed.pipelining.functional import generate_hf_model_fqn_per_model_part
from nemo_automodel.components.loss.masked_ce import MaskedCrossEntropy
from nemo_automodel.components.loss.mtp import PipelineCausalLMLoss, stack_pipeline_mtp_targets
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.utils import cast_model_to_dtype
from nemo_automodel.components.models.nemotron_shortcut import cp as nemotron4_cp
from nemo_automodel.components.models.nemotron_shortcut import gdp as nemotron4_gdp
from nemo_automodel.components.models.nemotron_shortcut import layers as nemotron4_layers
from nemo_automodel.components.models.nemotron_shortcut import parallelization
from nemo_automodel.components.models.nemotron_shortcut.config import LayerType, Nemotron4Config, Nemotron4TextConfig
from nemo_automodel.components.models.nemotron_shortcut.gdp import (
    Nemotron4GDPMixer,
    Nemotron4PackedRows,
    gated_delta_product_loop,
)
from nemo_automodel.components.models.nemotron_shortcut.layers import Nemotron4Attention, Nemotron4Indexer
from nemo_automodel.components.models.nemotron_shortcut.model import Nemotron4ForConditionalGeneration
from nemo_automodel.components.moe.megatron.moe_utils import MoEAuxLossAutoScaler
from nemo_automodel.components.moe.parallelizer import apply_fsdp, checkpoint_moe_block, router_save_checkpoint_policy
from nemo_automodel.recipes.base_recipe import BaseRecipe

LAYER_TYPES: list[LayerType] = [
    "linear_attention",
    "mlp",
    "shortcut_moe_attn",
    "shortcut_moe_gdp",
    "linear_attention",
    "full_attention",
    "mlp",
]
FP32_STATE = ("e_score_correction_bias", "read_logit", "write_logit", "retention_logit", ".logit", "A_log", "dt_bias")


ConfigValue = int | float | str | bool | list[str] | None


def tiny_text_config(**overrides: ConfigValue) -> dict[str, ConfigValue]:
    """Return a small ``text_config`` block with every block kind, two key groups per four GDP heads and GQA."""
    values = dict(
        vocab_size=97,
        hidden_size=32,
        layer_types=LAYER_TYPES,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=48,
        gdp_num_heads=4,
        gdp_num_groups=2,
        gdp_head_dim=4,
        gdp_key_head_dim=8,
        gdp_num_householder=3,
        gdp_conv_kernel=4,
        n_routed_experts=8,
        num_experts_per_tok=3,
        moe_intermediate_size=24,
        moe_shared_expert_intermediate_size=20,
        moe_latent_size=12,
        index_topk=4,
        index_head_dim=6,
    )
    values.update(overrides)
    return values


VISION_CONFIG = {
    "model_type": "pixtral",
    "hidden_size": 16,
    "intermediate_size": 24,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "head_dim": 8,
    "num_channels": 3,
    "image_size": 24,
    "patch_size": 2,
    "hidden_act": "silu",
    "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0},
}


def make_model(
    with_vision: bool = False, dtype: str = "float32", **overrides: ConfigValue
) -> Nemotron4ForConditionalGeneration:
    """Build a model on the plain PyTorch backends with non-trivial values in every parameter and buffer."""
    backend = BackendConfig(
        attn="sdpa",
        linear="torch",
        rms_norm="torch_fp32",
        experts="torch",
        dispatcher="torch",
        gated_delta_product="torch",
    )
    vision_config = copy.deepcopy(VISION_CONFIG) if with_vision else None
    config = Nemotron4Config(text_config=tiny_text_config(**overrides), vision_config=vision_config, dtype=dtype)
    model = Nemotron4ForConditionalGeneration(config, backend, build_vision_tower=with_vision)
    torch.manual_seed(0)
    model.initialize_weights()
    with torch.no_grad():
        for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            if name.endswith("e_score_correction_bias"):
                tensor.normal_(0.0, 0.5)
            elif name.endswith("logit") or tensor.ndim == 1:
                tensor.add_(torch.randn_like(tensor) * 0.3)
            elif "embed_tokens" not in name:
                # The initialization is far below unit scale; enlarge it so that every branch matters.
                tensor.mul_(8.0)
    return model.eval()


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last axis. x: [..., channels]; weight: [channels]."""
    return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def _activation(x: torch.Tensor, clamp: float) -> torch.Tensor:
    """Square of the positive part of the tanh soft clamp. x: [..., channels]."""
    return torch.clamp(clamp * torch.tanh(x / clamp), min=0.0) ** 2


def _unit(x: torch.Tensor) -> torch.Tensor:
    """Scale a vector [channels] to unit length with the 1e-6 guard."""
    return x / torch.sqrt(x.pow(2).sum() + 1e-6)


def _oracle_gdp(sd: dict[str, torch.Tensor], prefix: str, cfg: Nemotron4TextConfig, x: torch.Tensor) -> torch.Tensor:
    """GDP mixer in FP64. sd: published FP64 state; x: [batch, sequence, hidden]; returns the same shape."""
    batch, seq, _ = x.shape
    heads, groups, nh = cfg.gdp_num_heads, cfg.gdp_num_groups, cfg.gdp_num_householder
    vdim, kdim = cfg.gdp_head_dim, cfg.gdp_key_head_dim
    value_w, key_w = heads * vdim, groups * kdim
    z = x @ sd[prefix + "in_proj.weight"].T
    gate, mixed, beta, decay = z.split([value_w, nh * value_w + (nh + 1) * key_w, nh * heads, heads], dim=-1)
    taps = sd[prefix + "conv1d.weight"][:, 0]  # [channels, kernel]
    kernel = taps.shape[1]
    padded = F.pad(mixed, (0, 0, kernel - 1, 0))
    mixed = F.silu(sum(padded[:, j : j + seq] * taps[:, j] for j in range(kernel)))
    value, key, query = mixed.split([nh * value_w, nh * key_w, key_w], dim=-1)
    value = value.reshape(batch, seq, nh, heads, vdim)
    key = key.reshape(batch, seq, nh, groups, kdim)
    query = query.reshape(batch, seq, groups, kdim)
    beta = torch.sigmoid(beta).reshape(batch, seq, nh, heads)
    log_decay = -torch.exp(sd[prefix + "A_log"]) * F.softplus(decay + sd[prefix + "dt_bias"])
    if cfg.gdp_g_clamp_value is not None:
        log_decay = torch.clamp(log_decay, min=-cfg.gdp_g_clamp_value)
    out = torch.zeros(batch, seq, heads, vdim, dtype=x.dtype)
    for b in range(batch):
        for h in range(heads):
            group = h // (heads // groups)
            state = torch.zeros(kdim, vdim, dtype=x.dtype)
            for t in range(seq):
                state = state * torch.exp(log_decay[b, t, h])
                for j in range(nh):
                    k = _unit(key[b, t, j, group])
                    state = state + torch.outer(k, beta[b, t, j, h] * (value[b, t, j, h] - state.T @ k))
                out[b, t, h] = state.T @ _unit(query[b, t, group]) / math.sqrt(kdim)
    gated = out.reshape(batch, seq, value_w) * F.silu(gate)
    grouped = gated.reshape(batch, seq, groups, value_w // groups)
    grouped = grouped / torch.sqrt(grouped.pow(2).mean(-1, keepdim=True) + cfg.gdp_norm_eps)
    return (grouped.reshape(batch, seq, value_w) * sd[prefix + "norm.weight"]) @ sd[prefix + "out_proj.weight"].T


def _oracle_selection(
    sd: dict[str, torch.Tensor], prefix: str, cfg: Nemotron4TextConfig, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keys kept by sparse attention, query by query in FP64. x: [batch, sequence, hidden].

    Returns the boolean selection [batch, sequence, sequence] and, per query [batch, sequence], the score gap
    between the last key kept and the first key dropped (infinite when the query keeps every earlier key).
    """
    batch, seq, _ = x.shape
    x = x.detach()
    kept = torch.zeros(batch, seq, seq, dtype=torch.bool)
    margin = torch.full((batch, seq), float("inf"), dtype=x.dtype)
    for b in range(batch):
        for t in range(seq):
            query = sd[prefix + "q_proj.weight"] @ x[b, t]
            ranked = sorted(
                ((float(query @ (sd[prefix + "k_proj.weight"] @ x[b, key])), key) for key in range(t + 1)),
                reverse=True,
            )
            for _score, key in ranked[: cfg.index_topk]:
                kept[b, t, key] = True
            if len(ranked) > cfg.index_topk:
                margin[b, t] = ranked[cfg.index_topk - 1][0] - ranked[cfg.index_topk][0]
    return kept, margin


def _oracle_attention(
    sd: dict[str, torch.Tensor], prefix: str, cfg: Nemotron4TextConfig, x: torch.Tensor
) -> torch.Tensor:
    """Causal grouped-query attention in FP64, sparse when the state has an indexer.

    x: [batch, sequence, hidden]; returns the same shape.
    """
    batch, seq, _ = x.shape
    heads, kv_heads, dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    q = (x @ sd[prefix + "q_proj.weight"].T).reshape(batch, seq, heads, dim)
    k = (x @ sd[prefix + "k_proj.weight"].T).reshape(batch, seq, kv_heads, dim)
    v = (x @ sd[prefix + "v_proj.weight"].T).reshape(batch, seq, kv_heads, dim)
    causal = torch.ones(seq, seq, dtype=torch.bool).tril()
    kept = causal.expand(batch, seq, seq)
    if prefix + "indexer.q_proj.weight" in sd:
        kept = _oracle_selection(sd, prefix + "indexer.", cfg, x)[0]
    out = torch.zeros(batch, seq, heads, dim, dtype=x.dtype)
    for h in range(heads):
        g = h // (heads // kv_heads)
        scores = torch.einsum("bqd,bkd->bqk", q[:, :, h], k[:, :, g]) / math.sqrt(dim)
        weights = torch.softmax(scores.masked_fill(~kept, float("-inf")), dim=-1)
        out[:, :, h] = torch.einsum("bqk,bkd->bqd", weights, v[:, :, g])
    return out.reshape(batch, seq, heads * dim) @ sd[prefix + "o_proj.weight"].T


def _oracle_moe(
    sd: dict[str, torch.Tensor], prefix: str, cfg: Nemotron4TextConfig, routed: torch.Tensor, shared: torch.Tensor
) -> torch.Tensor:
    """Latent routed experts plus shared expert in FP64. routed, shared: [batch, sequence, hidden]."""
    clamp, topk = cfg.activation_clamp_value, cfg.num_experts_per_tok
    up, down = (
        sd[prefix + "experts.up_proj"],
        sd[prefix + "experts.down_proj"],
    )  # [E, inter, latent], [E, latent, inter]
    assert up.shape == (cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.moe_latent_size)
    logits = routed @ sd[prefix + "gate.weight"].T
    scores = torch.sigmoid(logits)
    selection = (logits if cfg.moe_router_bias_space == "logit" else scores) + sd[
        prefix + "gate.e_score_correction_bias"
    ]
    latent = routed @ sd[prefix + "fc1_latent_proj.weight"].T
    out = torch.zeros_like(latent)
    for b in range(routed.shape[0]):
        for t in range(routed.shape[1]):
            chosen = torch.topk(selection[b, t], topk).indices
            weights = scores[b, t, chosen] / scores[b, t, chosen].sum() * cfg.routed_scaling_factor
            for weight, e in zip(weights, chosen):
                out[b, t] += down[e] @ (weight * _activation(up[e] @ latent[b, t], clamp))
    out = _rms_norm(out, sd[prefix + "fc2_norm.weight"], cfg.rms_norm_eps) @ sd[prefix + "fc2_latent_proj.weight"].T
    hidden = _activation(shared @ sd[prefix + "shared_experts.up_proj.weight"].T, clamp)
    return out + hidden @ sd[prefix + "shared_experts.down_proj.weight"].T


def oracle_logits(model: Nemotron4ForConditionalGeneration, input_ids: torch.Tensor) -> torch.Tensor:
    """FP64 logits [batch, sequence, vocab] from the published state dict. input_ids: [batch, sequence]."""
    cfg = model.config.text_config
    sd = {k: v.double() for k, v in model.state_dict_adapter.to_hf(model.state_dict()).items()}
    n, max_forget, eps = cfg.wide_residual_num_streams, cfg.wide_residual_retention_max_forget, cfg.rms_norm_eps

    def read(streams: torch.Tensor, logit: torch.Tensor) -> torch.Tensor:
        """streams: [batch, sequence, streams, hidden]; logit: [streams]."""
        return sum(torch.sigmoid(logit[i]) * streams[:, :, i] for i in range(n))

    def write(streams: torch.Tensor, update: torch.Tensor, p: str) -> torch.Tensor:
        """streams: [batch, sequence, streams, hidden]; update: [batch, sequence, hidden]."""
        keep = 1.0 - max_forget * torch.sigmoid(-sd[p + "retention_logit"])
        gain = 2.0 * torch.sigmoid(sd[p + "write_logit"])
        return torch.stack([streams[:, :, i] * keep[i] + update * gain[i] for i in range(n)], dim=2)

    streams = sd["model.language_model.embed_tokens.weight"][input_ids].unsqueeze(2).repeat(1, 1, n, 1)
    for index, layer_type in enumerate(cfg.layer_types):
        p = f"model.language_model.layers.{index}."
        if layer_type in ("linear_attention", "full_attention", "mlp"):
            x = _rms_norm(
                read(streams, sd[p + "residual_connection.read_logit"]), sd[p + "input_layernorm.weight"], eps
            )
            if layer_type == "mlp":
                hidden = _activation(x @ sd[p + "mlp.up_proj.weight"].T, cfg.activation_clamp_value)
                update = hidden @ sd[p + "mlp.down_proj.weight"].T
            elif layer_type == "full_attention":
                update = _oracle_attention(sd, p + "self_attn.", cfg, x)
            else:
                update = _oracle_gdp(sd, p + "mixer.", cfg, x)
            streams = write(streams, update, p + "residual_connection.")
            continue
        # The routed experts read the residual as it enters the block, before the mixer writes to it.
        routed = _rms_norm(read(streams, sd[p + "shortcut_read.logit"]), sd[p + "shortcut_input_layernorm.weight"], eps)
        x = _rms_norm(
            read(streams, sd[p + "mixer_residual_connection.read_logit"]), sd[p + "input_layernorm.weight"], eps
        )
        if layer_type == "shortcut_moe_attn":
            update = _oracle_attention(sd, p + "self_attn.", cfg, x)
        else:
            update = _oracle_gdp(sd, p + "mixer.", cfg, x)
        streams = write(streams, update, p + "mixer_residual_connection.")
        shared = _rms_norm(
            read(streams, sd[p + "moe_residual_connection.read_logit"]), sd[p + "pre_moe_layernorm.weight"], eps
        )
        streams = write(streams, _oracle_moe(sd, p + "moe.", cfg, routed, shared), p + "moe_residual_connection.")
    hidden = read(streams, sd["model.language_model.residual_readout.logit"])
    return _rms_norm(hidden, sd["model.language_model.norm.weight"], eps) @ sd["lm_head.weight"].T


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"moe_router_bias_space": "logit"},
        {"gdp_g_clamp_value": 0.05},
    ],
    ids=["nano_fields", "router_bias_logit", "gdp_g_clamp"],
)
def test_forward_matches_fp64_oracle(overrides: dict[str, ConfigValue]) -> None:
    model = make_model(**overrides)
    input_ids = torch.randint(0, 97, (2, 11), generator=torch.Generator().manual_seed(1))
    logits = model(input_ids).logits
    expected = oracle_logits(model, input_ids)
    assert logits.dtype == torch.float32
    assert torch.allclose(logits.double(), expected, rtol=0.0, atol=2e-4 * expected.abs().max().item())


def _keeping_the_lowest_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    topk = torch.Tensor.topk
    # Hidden keys stay at -inf, so the lowest scores are taken among the keys the query may see.
    monkeypatch.setattr(
        torch.Tensor,
        "topk",
        lambda scores, k, dim: topk((-scores).masked_fill(scores == float("-inf"), -torch.inf), k, dim),
    )


def _scoring_hidden_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    select = Nemotron4Indexer.forward

    def unmasked(self: Nemotron4Indexer, hidden: torch.Tensor, mask: None = None, rows: None = None) -> torch.Tensor:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(torch.Tensor, "masked_fill_", lambda tensor, mask, value: tensor)
            kept = select(self, hidden)
        # The attention still hides the keys after the query.
        return kept.masked_fill(kept > torch.arange(kept.shape[1]).view(1, -1, 1), -1)

    monkeypatch.setattr(Nemotron4Indexer, "forward", unmasked)


def _selecting_for_one_head_only(monkeypatch: pytest.MonkeyPatch) -> None:
    preprocess = nemotron4_layers.preprocess_args_and_kwargs_for_attn

    def per_head(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None, attn: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if mask is not None and mask.ndim == 4:
            # [batch, heads, sequence, sequence]: head 0 gets the selection, the other heads every earlier key.
            causal = torch.ones_like(mask).tril()
            mask = torch.cat([mask] + [causal] * (q.shape[2] - 1), dim=1)
        return preprocess(q, k, v, mask, attn)

    monkeypatch.setattr(nemotron4_layers, "preprocess_args_and_kwargs_for_attn", per_head)


@pytest.mark.parametrize(
    "defect",
    [None, _keeping_the_lowest_scores, _scoring_hidden_keys, _selecting_for_one_head_only],
    ids=["model", "lowest_scores", "no_causal_mask_in_the_indexer", "selection_for_one_head"],
)
def test_sparse_attention_matches_fp64_oracle(
    defect: Callable[[pytest.MonkeyPatch], None] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Four keys per query in rows of 14 tokens: the queries from token 4 on drop keys they could see.

    A ``defect`` breaks the selection inside the model and must be seen at those queries; only a selection
    that counts hidden keys also loses keys of the queries before them.
    """
    model = make_model(index_topk=4, index_head_dim=6)
    cfg = model.config.text_config
    input_ids = torch.randint(0, 97, (2, 14), generator=torch.Generator().manual_seed(1))
    expected = oracle_logits(model, input_ids)
    # The same weights with as many keys per query as the row has: dense attention.
    cfg.index_topk = 14
    dense = oracle_logits(model, input_ids)
    cfg.index_topk = 4
    tolerance = 2e-4 * expected.abs().max().item()
    # The oracle's own selection at the attention block (layer 2): 10 of 14 queries per row drop keys, and the
    # smallest gap between the last key kept and the first dropped (9.5e-5) is far above FP32 resolution.
    captured = []
    attention = model.model.language_model.layers["2"].self_attn
    hook = attention.register_forward_hook(lambda module, args, output: captured.append(args[0].detach().double()))
    scores = []
    topk = torch.Tensor.topk
    monkeypatch.setattr(torch.Tensor, "topk", lambda s, k, dim: (scores.append(s.clone()), topk(s, k, dim))[1])
    if defect is not None:
        defect(monkeypatch)
    logits = model(input_ids).logits.detach()
    hook.remove()
    sd = {k: v.double() for k, v in model.state_dict_adapter.to_hf(model.state_dict()).items()}
    prefix = "model.language_model.layers.2.self_attn.indexer."
    kept, margin = _oracle_selection(sd, prefix, cfg, captured[0])
    dropping = kept.sum(-1) < torch.arange(1, 15)
    assert dropping.sum() == 20 and dropping[:, 4:].all() and margin[dropping].min() > 5e-5
    error = (logits.double() - expected).abs().amax(-1)
    # Up to token 3 a query keeps every key: sparse and dense attention are the same function there.
    assert (error[:, :4].max() <= tolerance) == (defect is not _scoring_hidden_keys)
    assert (expected - dense).abs().amax(-1)[:, :4].max() <= tolerance
    assert (expected - dense).abs().amax(-1)[:, 4:].min() > 10 * tolerance
    assert (error[:, 4:].max() <= tolerance) == (defect is None)
    if defect is None:
        # FP32 indexer scores of the model against the oracle's, at the keys a query may see.
        causal = torch.ones(14, 14, dtype=torch.bool).tril()
        oracle_scores = (captured[0] @ sd[prefix + "q_proj.weight"].T) @ (
            captured[0] @ sd[prefix + "k_proj.weight"].T
        ).mT
        assert scores[0].dtype == torch.float32
        assert (scores[0].double() - oracle_scores)[:, causal].abs().max() <= 1e-5 * oracle_scores.abs().max()
        assert torch.isinf(scores[0][:, ~causal]).all()


@pytest.mark.parametrize("disable_shortcut", [False, True], ids=["shortcut_block", "attention_then_moe"])
def test_prediction_depths_match_fp64_oracle_and_keep_published_names(disable_shortcut: bool) -> None:
    model = make_model(num_nextn_predict_layers=2, moe_shortcut_disable_mtp=disable_shortcut).train()
    cfg, eps = model.config.text_config, model.config.text_config.rms_norm_eps
    input_ids = torch.randint(0, 97, (2, 11), generator=torch.Generator().manual_seed(1))
    output = model(input_ids)
    published = model.state_dict_adapter.to_hf(model.state_dict())
    sd = {k: v.double() for k, v in published.items()}
    # One layer serves both depths, stored below the text decoder with its attention and MoE in `block`.
    p = "model.language_model.mtp.layers.0."
    assert {key.split(".")[4] for key in sd if ".mtp." in key} == {"0"}
    native = model.state_dict_adapter.from_hf(published)
    assert native.keys() == model.state_dict().keys()

    hidden, ids = output.hidden_states.double(), input_ids
    assert len(output.mtp_per_depth_h) == 2 and output.mtp_loss_scaling_factor == 0.1
    for actual in output.mtp_per_depth_h:
        # Depth k reads token i + k; the positions past the end of the row read token 0.
        ids = torch.nn.functional.pad(ids[:, 1:], (0, 1))
        embeds = sd["model.language_model.embed_tokens.weight"][ids]
        fused = torch.cat(
            (_rms_norm(embeds, sd[p + "enorm.weight"], eps), _rms_norm(hidden, sd[p + "hnorm.weight"], eps)), dim=-1
        )
        state = fused @ sd[p + "eh_proj.weight"].T
        # The shortcut block routes on the normed block input; without it the checkpoint has no such norm.
        assert (p + "block.shortcut_input_layernorm.weight" in sd) != disable_shortcut
        routed = None if disable_shortcut else _rms_norm(state, sd[p + "block.shortcut_input_layernorm.weight"], eps)
        attended = _rms_norm(state, sd[p + "block.input_layernorm.weight"], eps)
        state = state + _oracle_attention(sd, p + "block.self_attn.", cfg, attended)
        shared = _rms_norm(state, sd[p + "block.pre_moe_layernorm.weight"], eps)
        state = state + _oracle_moe(sd, p + "block.moe.", cfg, shared if routed is None else routed, shared)
        hidden = _rms_norm(state, sd[p + "final_layernorm.weight"], eps)
        assert torch.allclose(actual.double(), hidden, rtol=0.0, atol=2e-4 * hidden.abs().max().item())
    # Packed rows: the loss of the depths gets a document number per token; padding belongs to no document.
    batch = {
        "input_ids": input_ids[:1],
        "seq_lens": torch.tensor([[3, 4, -1000]]),
        "seq_lens_padded": torch.tensor([[4, 4, -1000]]),
    }
    _, batch, _ = model._shard_batch_for_cp(None, None, batch)
    assert batch["_packed_seq_ids"].tolist() == [[1, 1, 1, 2, 3, 3, 3, 3, 6, 6, 6]]
    # Evaluation runs no prediction depth, and a model built without the head drops its weights by name.
    assert model.eval()(input_ids).mtp_per_depth_h is None
    without = make_model()
    assert without.mtp is None
    assert without.state_dict_adapter.from_hf(published).keys() == without.state_dict().keys()


def test_residual_in_fp32_keeps_the_streams_fp32_between_bf16_branches() -> None:
    """With ``residual_in_fp32`` the blocks exchange FP32 streams and the branches still run in BF16."""
    from nemo_automodel.components.models.nemotron_shortcut import layers, regions

    input_ids = torch.randint(0, 97, (2, 11), generator=torch.Generator().manual_seed(1))
    for flag in (False, True):
        model = make_model(dtype="bfloat16", residual_in_fp32=flag)
        stream_dtypes, branch_dtypes = set(), set()
        for block in model.model.language_model.layers.values():
            block.register_forward_hook(lambda m, a, output: stream_dtypes.add(output.dtype))
            block.input_layernorm.register_forward_hook(lambda m, a, output: branch_dtypes.add(output.dtype))
        # One stream write (the MLP block) against the same write done in FP32 here.
        block, seen = model.model.language_model.layers["1"], {}
        block.register_forward_hook(lambda m, a, output: seen.update(streams=a[0].clone(), written=output))
        block.mlp.register_forward_hook(lambda m, a, output: seen.update(update=output))
        assert torch.isfinite(model(input_ids).logits).all()
        assert stream_dtypes == {torch.float32 if flag else torch.bfloat16}
        assert branch_dtypes == {torch.bfloat16}
        _, write, retention = block.residual_connection()
        streams = seen["streams"].float().unflatten(-1, (3, -1))
        expected = streams * retention[:, None] + seen["update"].float().unsqueeze(-2) * write[:, None]
        error = (seen["written"].float() - expected.flatten(-2)).abs().max() / expected.abs().max()
        # FP32 streams keep the write to FP32 rounding; BF16 streams round it to BF16.
        assert error < 1e-6 if flag else error > 1e-4

    # The compiled read chains hand the branch its parameter dtype as well.
    streams = torch.randn(2, 5, 3 * 8, generator=torch.Generator().manual_seed(3))
    logit, weight = torch.randn(3), torch.randn(8).to(torch.bfloat16)
    read = regions.read_norm_chain(streams, logit, weight, 1e-5)
    eager = layers.read_streams(streams, torch.sigmoid(logit)).float()
    eager = (eager * torch.rsqrt(eager.square().mean(-1, keepdim=True) + 1e-5) * weight.float()).to(torch.bfloat16)
    assert read.dtype == torch.bfloat16 and torch.equal(read, eager)
    pair = regions.read_pair_norm_chain(streams, logit, logit, weight, weight, 1e-5)
    assert pair[0].dtype == pair[1].dtype == torch.bfloat16
    written, normed = regions.write_read_norm_chain(streams, streams[..., :8], logit, logit, logit, weight, 0.1, 1e-5)
    assert written.dtype == torch.float32 and normed.dtype == torch.bfloat16


def test_masks_keep_valid_tokens_skip_padded_routing_and_gradients_reach_router_and_decay() -> None:
    model = make_model()
    input_ids = torch.randint(0, 97, (2, 12), generator=torch.Generator().manual_seed(2))
    mask = torch.ones(2, 12, dtype=torch.long)
    mask[1, 7:] = 0
    routed_rows = []
    experts = model.model.language_model.layers["2"].moe.experts
    hook = experts.register_forward_pre_hook(lambda module, args: routed_rows.append(args[1].clone()))
    padded = model(input_ids, attention_mask=mask).logits
    hook.remove()
    # The MoE routes exactly the valid tokens.
    assert torch.equal(routed_rows[0], mask.bool().reshape(-1))
    assert torch.allclose(padded[1, :7], model(input_ids[1:, :7]).logits[0], atol=1e-5)
    assert torch.allclose(padded[0], model(input_ids[:1]).logits[0], atol=1e-5)
    # The three spellings of one mask agree, and an all-valid mask is the same as none.
    assert torch.equal(model(input_ids, attention_mask=mask.bool()).logits, padded)
    assert torch.equal(model(input_ids, padding_mask=mask == 0).logits, padded)
    assert torch.allclose(model(input_ids, attention_mask=torch.ones_like(mask)).logits, model(input_ids).logits)
    # Document ids of packed rows would run one GDP state across documents.
    with pytest.raises(RuntimeError, match="document ids of packed rows"):
        model(input_ids, attention_mask=torch.tensor([[1] * 6 + [2] * 6] * 2))

    labels = input_ids.masked_fill(mask == 0, -100)
    logits = model(input_ids, attention_mask=mask).logits
    F.cross_entropy(logits[:, :-1].reshape(-1, 97), labels[:, 1:].reshape(-1), ignore_index=-100).backward()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            # The indexer: its key choice passes no gradient, and without its loss it stays frozen.
            assert ".indexer." in name, name
            continue
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        if name.endswith(("moe.gate.weight", "A_log", "dt_bias", "read_logit", "write_logit", "retention_logit")):
            assert parameter.grad.abs().max() > 0, name


def test_recipe_fused_loss_call_returns_hidden_states_and_last_token_logits() -> None:
    model = make_model()
    input_ids = torch.randint(0, 97, (2, 9), generator=torch.Generator().manual_seed(3))
    full = model(input_ids)
    # The call of the recipe's fused linear cross-entropy path.
    output = model(input_ids=input_ids, logits_to_keep=1, output_hidden_states=True)
    assert "hidden_states" in output and torch.equal(output.hidden_states, full.hidden_states)
    assert output.logits.shape == (2, 1, 97) and torch.allclose(output.logits[:, 0], full.logits[:, -1], atol=1e-5)


@pytest.fixture
def one_rank_mesh() -> Iterator[DeviceMesh]:
    """A one-rank CPU process group and its mesh, torn down after the test."""
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    try:
        yield init_device_mesh("cpu", (1,), mesh_dim_names=("dp_shard",))
    finally:
        # The replicate mesh of the FP32 state is cached per mesh for the life of its process groups.
        parallelization._replicate_mesh.cache_clear()
        dist.destroy_process_group()


@pytest.mark.parametrize("flow", ["expert_parallel", "expert_parallel_owns_experts", "large_blocks", "dense"])
@pytest.mark.parametrize("storage", [torch.bfloat16, torch.float32], ids=["bf16_storage", "fp32_master_weights"])
def test_fsdp_shards_every_dtype_island_and_runs_forward_and_backward(
    one_rank_mesh: DeviceMesh, storage: torch.dtype, flow: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = make_model().train()
    if flow == "large_blocks":
        # Expert parallelism owns the experts and every block counts as large.
        monkeypatch.setattr(parallelization, "OWN_UNIT_MIN_PARAMETERS", 1, raising=False)
    input_ids = torch.randint(0, 97, (1, 6), generator=torch.Generator().manual_seed(4))
    # Without FSDP: the same weights computed in BF16, with the FP32 state left in FP32.
    reference = copy.deepcopy(model)
    cast_model_to_dtype(reference, torch.bfloat16)
    expected = reference(input_ids).logits
    cast_model_to_dtype(model, storage)
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    owns_experts = flow in ("expert_parallel_owns_experts", "large_blocks")
    if flow != "dense":
        apply_fsdp(
            model,
            one_rank_mesh,
            ep_enabled=owns_experts,
            ep_shard_enabled=False,
            mp_policy=policy,
            model_parallelizer=model.parallelizer,
        )
    else:
        # Without expert parallelism (one rank per pipeline stage) FSDP gets whole blocks, then the whole model.
        model.parallelizer._apply_fsdp_sharding(model, one_rank_mesh, policy)
        model.parallelizer._fully_shard_module(model, mesh=one_rank_mesh, mp_policy=policy, reshard_after_forward=False)
    logits = model(input_ids).logits
    assert logits.dtype == torch.float32 and torch.equal(logits, expected)
    logits.sum().backward()
    blocks = model.model.language_model.layers.values()
    # A small block with only model-dtype weights left has no unit: the text decoder's unit holds them. Without
    # expert parallelism the routed experts stay in the unit of their block.
    for block in blocks:
        has_unit = flow in ("dense", "large_blocks") or (flow == "expert_parallel" and hasattr(block, "moe"))
        assert isinstance(block, FSDPModule) == has_unit
    for name, parameter in model.named_parameters():
        assert (parameter.grad is not None) == (".indexer." not in name), name
        fp32 = any(key in name for key in FP32_STATE)
        if owns_experts and ".moe.experts." in name:
            assert not isinstance(parameter, DTensor), name
        if fp32 and (flow != "dense" or name.endswith("logit")):
            # FSDP keeps the FP32 state as a full copy per rank: replicated over the mesh, sharded over one rank.
            # Without expert parallelism that holds for the wide-residual logits.
            assert parameter.device_mesh.shape == (1, 1) and parameter.placements[0] == Replicate(), name
        assert parameter.dtype == (torch.float32 if fp32 else storage), name
        if parameter.grad is not None:
            gradient = parameter.grad.to_local() if isinstance(parameter.grad, DTensor) else parameter.grad
            assert torch.isfinite(gradient).all(), name
    # The compiled stream regions read the logits after their module has returned: its unit must not free them.
    for block, source in zip(blocks, reference.model.language_model.layers.values(), strict=True):
        for name, connection in block.named_children():
            if name.endswith("residual_connection"):
                handed_out = connection(logits=True)
                kept = getattr(source, name)(logits=True)
                assert all(torch.equal(ours, theirs) for ours, theirs in zip(handed_out, kept, strict=True)), name


def _pipeline_stages(model: Nemotron4ForConditionalGeneration, count: int) -> list[Nemotron4ForConditionalGeneration]:
    """Copies of ``model`` that each keep the modules of one pipeline stage, as the stage builder leaves them."""
    prefix = "model.language_model."
    names = generate_hf_model_fqn_per_model_part(
        count, len(LAYER_TYPES), include_rotary_emb=False, include_multimodal_encoders=False, fqn_prefix=prefix
    )
    names = model.customize_pipeline_stage_modules(names, layers_prefix=prefix)
    assert f"{prefix}residual_readout" in names[-1] and f"{prefix}residual_readout" not in names[0]
    assert ("mtp" in names[-1]) == (model.mtp is not None) and "mtp" not in names[0]
    stages = []
    for kept in names:
        stage = copy.deepcopy(model)
        text = stage.model.language_model
        for index in list(text.layers):
            if f"{prefix}layers.{index}" not in kept:
                del text.layers[index]
        for attribute in ("embed_tokens", "residual_readout", "norm"):
            if f"{prefix}{attribute}" not in kept:
                setattr(text, attribute, None)
        if "lm_head" not in kept:
            stage.lm_head = None
        if "mtp" not in kept:
            stage.mtp = None
        stages.append(stage)
    return stages


def test_pipeline_stages_hand_over_the_streams_and_the_last_stage_reads_them() -> None:
    model = make_model()
    stages = _pipeline_stages(model, 2)
    input_ids = torch.randint(0, 97, (2, 9), generator=torch.Generator().manual_seed(5))
    mask = torch.ones(2, 9, dtype=torch.long)
    mask[1, 6:] = 0
    with torch.no_grad():
        expected = model(input_ids, attention_mask=mask).logits
        streams = stages[0](input_ids, attention_mask=mask).logits
        logits = stages[1](streams, attention_mask=mask).logits
    (stream_meta,), (logits_meta,) = stages[1].get_pipeline_stage_metas(
        is_first=False, microbatch_size=2, seq_len=9, dtype=torch.float32
    )
    assert (streams.shape, streams.dtype) == (stream_meta.shape, stream_meta.dtype)
    assert (logits.shape, logits.dtype) == (logits_meta.shape, logits_meta.dtype)
    assert torch.equal(logits, expected)


def test_adapter_exchanges_published_layout_and_drops_only_vision_weights() -> None:
    model = make_model()
    state = model.state_dict()
    published = model.state_dict_adapter.to_hf(state)
    cfg = model.config.text_config
    up = published["model.language_model.layers.2.moe.experts.up_proj"]
    down = published["model.language_model.layers.2.moe.experts.down_proj"]
    assert up.shape == (cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.moe_latent_size)
    assert down.shape == (cfg.n_routed_experts, cfg.moe_latent_size, cfg.moe_intermediate_size)
    assert up.data_ptr() == state["model.language_model.layers.2.moe.experts.gate_and_up_projs"].data_ptr()
    assert not any("gate_and_up_projs" in key or "down_projs" in key or "_fp32_params" in key for key in published)
    assert (
        published["model.language_model.layers.0.mixer.A_log"]
        is state["model.language_model.layers.0.mixer._fp32_params.A_log"]
    )

    vision = {
        "model.vision_tower.patch_conv.weight": torch.zeros(1),
        "model.multi_modal_projector.linear_1.weight": torch.zeros(1),
    }
    native = model.state_dict_adapter.from_hf({**published, **vision})
    assert native.keys() == state.keys()
    assert all(torch.equal(native[key], state[key]) for key in state)
    with pytest.raises(ValueError, match="Unexpected Nemotron Shortcut checkpoint tensor"):
        model.state_dict_adapter.from_hf({"model.audio_tower.weight": torch.zeros(1)})
    # A saved LoRA adapter comes back under the PEFT prefix and must reach the checkpoint code by its name.
    adapter_key = "base_model.model.model.language_model.layers.0.mixer.in_proj.lora_A.weight"
    adapter_tensor = torch.zeros(1)
    assert model.state_dict_adapter.from_hf({adapter_key: adapter_tensor})[adapter_key] is adapter_tensor

    # A checkpoint read writes into the published destinations; every one of them is the model's own storage.
    assert model.state_dict_adapter.supports_low_memory_dcp_load
    with torch.no_grad():
        for destination in model.state_dict_adapter.to_hf(model.state_dict(), for_checkpoint_load=True).values():
            destination.fill_(3.0)
    assert all(bool((tensor == 3.0).all()) for tensor in model.state_dict().values())


def test_fp32_state_survives_bf16_cast() -> None:
    model = make_model()
    before = {
        name: tensor.clone()
        for name, tensor in list(model.named_parameters()) + list(model.named_buffers())
        if any(key in name for key in FP32_STATE)
    }
    # Two router biases, 5 x 3 single-branch and 2 x 7 shortcut-block logits, the readout, 3 x 2 decay parameters.
    assert len(before) == 2 + 5 * 3 + 2 * 7 + 1 + 3 * 2
    cast_model_to_dtype(model, torch.bfloat16)
    after = dict(model.named_parameters()) | dict(model.named_buffers())
    for name, tensor in before.items():
        assert after[name].dtype == torch.float32 and torch.equal(after[name], tensor), name
    assert model.lm_head.weight.dtype == torch.bfloat16
    # The forward follows the cast weights and still returns FP32 logits.
    logits = model(torch.randint(0, 97, (1, 5), generator=torch.Generator().manual_seed(5))).logits
    assert logits.dtype == torch.float32 and torch.isfinite(logits).all()


def test_checkpoint_config_resolves_and_unsupported_fields_are_rejected(tmp_path: Path) -> None:
    from nemo_automodel import NeMoAutoModelForCausalLM
    from nemo_automodel._transformers.model_init import _init_model, get_hf_config

    released = {
        "architectures": ["Nemotron4ForConditionalGeneration"],
        "model_type": "nemotron4",
        "dtype": "float32",
        "tie_word_embeddings": False,
        "text_config": {"model_type": "nemotron4_text", **tiny_text_config()},
        "vision_config": {"model_type": "pixtral", "hidden_size": 16},
    }
    (tmp_path / "config.json").write_text(json.dumps(released))
    resolved = get_hf_config(str(tmp_path), "sdpa", local_files_only=True)
    assert isinstance(resolved, Nemotron4Config) and isinstance(resolved.text_config, Nemotron4TextConfig)
    assert resolved.text_config.moe_router_bias_space == "score" and resolved.text_config.gdp_g_clamp_value is None
    backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch")
    is_custom, loaded = _init_model(
        NeMoAutoModelForCausalLM,
        str(tmp_path),
        "sdpa",
        torch.float32,
        None,
        False,
        backend=backend,
        local_files_only=True,
    )
    assert is_custom and isinstance(loaded, Nemotron4ForConditionalGeneration)
    assert loaded.get_input_embeddings().weight is not loaded.get_output_embeddings().weight

    for overrides, error, match in (
        ({"layer_types": None}, ValueError, "no default layout"),
        ({"index_topk": None}, ValueError, "needs index_topk from the checkpoint config"),
    ):
        config = Nemotron4Config(text_config=tiny_text_config(**overrides), dtype="float32")
        with pytest.raises(error, match=match):
            Nemotron4ForConditionalGeneration(config, backend)
    with pytest.raises(ValueError, match=r"supports \('sdpa', 'fa4'\), got attn='te'"):
        Nemotron4ForConditionalGeneration(Nemotron4Config(text_config=tiny_text_config()), replace(backend, attn="te"))
    # A block kind of the larger models and a misspelt field are rejected by name; the config validators raise
    # through the strict-dataclass wrapper of recent Transformers versions.
    with pytest.raises(Exception, match="moe.*not implemented"):
        Nemotron4ForConditionalGeneration(
            Nemotron4Config(text_config=tiny_text_config(layer_types=["linear_attention", "moe"])), backend
        )
    with pytest.raises(Exception, match="index_topk and index_head_dim must be positive"):
        Nemotron4Config(text_config=tiny_text_config(index_topk=0))
    with pytest.raises(Exception, match="index_topk and index_head_dim must be positive"):
        Nemotron4Config(text_config=tiny_text_config(index_topk=4, index_head_dim=0))
    with pytest.raises(ValueError, match="moe_router_bias_spce"):
        Nemotron4Config(text_config=tiny_text_config(moe_router_bias_spce="logit"))
    assert Nemotron4Config.from_dict(resolved.to_dict()).to_dict() == resolved.to_dict()
    with pytest.raises(NotImplementedError, match="video_temporal_patch_size"):
        Nemotron4ForConditionalGeneration(
            Nemotron4Config(text_config=tiny_text_config(), video_temporal_patch_size=2), backend
        )
    tied = Nemotron4Config(text_config=tiny_text_config(tie_word_embeddings=True), tie_word_embeddings=True)
    with pytest.raises(NotImplementedError, match="tie_word_embeddings"):
        Nemotron4ForConditionalGeneration(tied, backend)
    with pytest.raises(ValueError, match="build_vision_tower"):
        loaded(torch.zeros(1, 2, dtype=torch.long), pixel_values=torch.zeros(1))
    # Vision settings that the tower and projector do not implement.
    for vision, top, match in (
        ({"attention_dropout": 0.5}, {}, "without attention dropout"),
        ({"model_type": "clip_vision_model"}, {}, "Pixtral encoder"),
        ({}, {"vision_feature_layer": -2}, "last layer of the vision tower"),
    ):
        config = Nemotron4Config(text_config=tiny_text_config(), vision_config=VISION_CONFIG | vision, **top)
        with pytest.raises(ValueError, match=match):
            Nemotron4ForConditionalGeneration(config, backend, build_vision_tower=True)


def _without_conv_reset(model: Nemotron4ForConditionalGeneration, monkeypatch: pytest.MonkeyPatch) -> None:
    convolve = Nemotron4GDPMixer._convolve
    monkeypatch.setattr(Nemotron4GDPMixer, "_convolve", lambda self, mixed, rows: convolve(self, mixed, None))


def _without_state_reset(model: Nemotron4ForConditionalGeneration, monkeypatch: pytest.MonkeyPatch) -> None:
    for module in model.modules():
        if isinstance(module, Nemotron4GDPMixer):
            monkeypatch.setattr(module, "kernel", lambda *args: gated_delta_product_loop(*args[:5]))


def _with_row_causal_attention(model: Nemotron4ForConditionalGeneration, monkeypatch: pytest.MonkeyPatch) -> None:
    forward = Nemotron4Attention.forward
    monkeypatch.setattr(Nemotron4Attention, "forward", lambda self, hidden, mask=None, rows=None: forward(self, hidden))


def _with_row_causal_selection(model: Nemotron4ForConditionalGeneration, monkeypatch: pytest.MonkeyPatch) -> None:
    """Score the keys of the documents before the query's as well; the attention still masks them."""
    select = Nemotron4Indexer.forward

    def row_causal(
        self: Nemotron4Indexer, hidden: torch.Tensor, mask: torch.Tensor | None, rows: Nemotron4PackedRows
    ) -> torch.Tensor:
        kept = select(self, hidden)
        start = torch.arange(kept.shape[1]) - rows.position
        key_start = start.unsqueeze(1).expand(-1, kept.shape[1], -1).gather(2, kept.clamp_min(0).long())
        return kept.masked_fill(key_start != start.unsqueeze(-1), -1)

    monkeypatch.setattr(Nemotron4Indexer, "forward", row_causal)


@pytest.mark.parametrize(
    ("defect", "index_topk"),
    [
        (None, 3),
        (_without_conv_reset, 3),
        (_without_state_reset, 3),
        (_with_row_causal_attention, 3),
        (_with_row_causal_selection, 3),
    ],
    ids=["model", "no_conv_reset", "no_state_reset", "row_causal_attention", "row_causal_selection"],
)
def test_packed_documents_equal_the_documents_run_alone(
    defect: Callable[[Nemotron4ForConditionalGeneration, pytest.MonkeyPatch], None] | None,
    index_topk: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rows of ``runs/m3b/limits.json``; a ``defect`` removes one of the per-document resets and must be seen.

    With three keys per query the documents of 2, 3 and 4 tokens are one below, at and one above the count, and
    a document run alone selects among its own keys only.
    """
    model = make_model(index_topk=index_topk)
    documents = [[1, 2, 3, 4, 61, 70, 59], [64, 1, 63, 40]]
    seq_lens = torch.tensor([documents[0], documents[1] + [-1000] * 3])
    input_ids = torch.randint(0, 97, (2, 200), generator=torch.Generator().manual_seed(4))
    alone = [
        [model(input_ids[row : row + 1, start : start + length]).logits[0] for start, length in _spans(lengths)]
        for row, lengths in enumerate(documents)
    ]
    tolerance = 2e-4 * max(logits.abs().max().item() for row in alone for logits in row)

    embedded = []

    def keep(module: torch.nn.Module, args: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        output.retain_grad()
        embedded.append(output)

    hook = model.model.language_model.embed_tokens.register_forward_hook(keep)
    if defect is not None:
        defect(model, monkeypatch)
    packed = model(input_ids, seq_lens=seq_lens, seq_lens_padded=seq_lens, qkv_format="thd").logits
    hook.remove()
    for row, lengths in enumerate(documents):
        for index, (start, length) in enumerate(_spans(lengths)):
            error = (packed[row, start : start + length] - alone[row][index]).abs().max().item()
            # Without a reset only the first document of a row is still right. A selection that counts the
            # keys of earlier documents also leaves the second document of row 0 right: its queries have at
            # most three keys in the row.
            spared = defect is _with_row_causal_selection and (row, index) == (0, 1)
            assert (error <= tolerance) == (defect is None or index == 0 or spared), (row, index, error, tolerance)
    if defect is None:
        # Document 4 of row 0 (tokens 10 to 70) depends on no token outside it.
        packed[0, 10:71].sum().backward()
        gradient = embedded[0].grad
        assert gradient[0, 10:71].abs().max() > 0
        assert gradient[0, :10].abs().max() == 0 and gradient[0, 71:].abs().max() == 0 and gradient[1].abs().max() == 0


@pytest.mark.parametrize("chunk", [1024, 5], ids=["one_chunk", "chunks_of_5_queries"])
def test_fa4_gets_the_selected_key_positions_of_every_query(monkeypatch: pytest.MonkeyPatch, chunk: int) -> None:
    """With ``attn='fa4'`` a row longer than ``index_topk`` goes to the route kernel with the indexer's key ids.

    The kernel is stood for by attention over exactly the keys it is handed, with no causal or document mask of
    its own: the ids alone must carry causality, documents and padding. The result must be that of the boolean
    mask path, for a row of one document, a padded batch and packed rows, also when the queries are scored in
    several chunks.
    """
    monkeypatch.setattr(nemotron4_layers, "_INDEXER_QUERY_CHUNK", chunk)
    model = make_model(index_topk=4, index_head_dim=6)
    input_ids = torch.randint(0, 97, (2, 16), generator=torch.Generator().manual_seed(8))
    lengths = torch.tensor([[3, 7, 2, 4], [9, 4, -1000, -1000]])
    padding = torch.ones(2, 16, dtype=torch.bool)
    padding[1, 11:] = False
    batches = ({}, {"attention_mask": padding}, {"seq_lens": lengths, "seq_lens_padded": lengths})
    expected = [model(input_ids, **batch).logits for batch in batches]
    routes = []

    def route_kernel(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, selected: torch.Tensor, *, softmax_scale: float
    ) -> torch.Tensor:
        # q: [batch, sequence, heads, head_dim]; k, v: [batch, sequence, key_heads, head_dim];
        # selected: [batch, sequence, index_topk].
        routes.append(selected)
        assert selected.dtype == torch.int32 and selected.shape == (2, 16, 4)
        member = torch.zeros(2, 16, 17, dtype=torch.bool).scatter_(-1, selected.long() % 17, True)[..., :16]
        q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=member.unsqueeze(1), scale=softmax_scale, enable_gqa=True
        )
        return out.transpose(1, 2)

    monkeypatch.setattr(nemotron4_layers, "fa4_sparse_gqa_attention", route_kernel)
    for module in model.modules():
        if isinstance(module, Nemotron4Attention):
            module.backend = replace(module.backend, attn="fa4")
    for batch, reference in zip(batches, expected):
        logits = model(input_ids, **batch).logits
        valid = batch.get("attention_mask", padding | True)
        assert torch.allclose(logits[valid], reference[valid], rtol=0.0, atol=2e-4 * reference.abs().max().item())
    # The 7-token and the 9-token document have queries that drop keys; the others keep every earlier key.
    packed = routes[-1]
    assert [(row >= 0).sum().item() for row in packed[0, 3:10]] == [1, 2, 3, 4, 4, 4, 4]
    assert (packed[0, 3:10][packed[0, 3:10] >= 0] >= 3).all() and (packed[0, 10:12].amax(-1) >= 10).all()
    # A row of at most ``index_topk`` tokens stays on the dense kernel.
    routes.clear()
    monkeypatch.setattr(
        nemotron4_layers, "preprocess_args_and_kwargs_for_attn", lambda *args, **kwargs: pytest.fail("dense fa4 call")
    )
    with pytest.raises(pytest.fail.Exception, match="dense fa4 call"):
        model(input_ids[:, :4])
    assert not routes


def _oracle_indexer_loss(
    sd: dict[str, torch.Tensor],
    prefix: str,
    cfg: Nemotron4TextConfig,
    x: torch.Tensor,
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    documents: list[list[tuple[int, int]]],
    sparse: bool,
) -> torch.Tensor:
    """Indexer loss of one attention layer before the coefficient, query by query in FP64.

    x: [batch, sequence, hidden], the input of the attention; index_q, index_k: [index_head_dim, hidden];
    documents: per row the (start, length) of its documents. Returns the mean over the document tokens of
    KL(attention weights averaged over the heads || softmax of the indexer scores / sqrt(index_head_dim)), both
    over the earlier keys of the query's document, or over its index_topk best-scored ones for the sparse loss.
    """
    heads, kv_heads, dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    terms = []
    for row, spans in enumerate(documents):
        q = (x[row] @ sd[prefix + "q_proj.weight"].T).reshape(-1, heads, dim)
        k = (x[row] @ sd[prefix + "k_proj.weight"].T).reshape(-1, kv_heads, dim)
        student_q, student_k = x[row] @ index_q.T, x[row] @ index_k.T
        for start, length in spans:
            for t in range(start, start + length):
                keys = list(range(start, t + 1))
                scores = torch.stack([student_q[t] @ student_k[key] for key in keys])
                if sparse:
                    order = sorted(range(len(keys)), key=lambda i: scores[i].item(), reverse=True)[: cfg.index_topk]
                    keys, scores = [keys[i] for i in order], scores[order]
                student = torch.softmax(scores / math.sqrt(cfg.index_head_dim), dim=0)
                teacher = sum(
                    torch.softmax(
                        torch.stack([q[t, h] @ k[key, h // (heads // kv_heads)] for key in keys]) / dim**0.5, 0
                    )
                    for h in range(heads)
                )
                teacher = teacher / teacher.sum()
                terms.append((teacher * (torch.log(teacher + 1e-10) - torch.log(student + 1e-10))).sum())
    return torch.stack(terms).mean()


def _loss_over_padding(monkeypatch: pytest.MonkeyPatch) -> None:
    loss = Nemotron4Indexer.loss
    monkeypatch.setattr(
        Nemotron4Indexer, "loss", lambda self, h, q, k, selected, valid, rows: loss(self, h, q, k, selected, None, rows)
    )


def _loss_across_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    loss = Nemotron4Indexer.loss

    def row_causal(self, h, q, k, selected, valid, rows):  # noqa: ANN001, ANN202
        # Every earlier token of the row as the keys of a query, for both variants of the loss.
        position = torch.arange(h.shape[1])
        earlier = position.expand(h.shape[0], h.shape[1], -1).masked_fill(position > position.unsqueeze(-1), -1)
        return loss(self, h, q, k, earlier, valid, None)

    monkeypatch.setattr(Nemotron4Indexer, "loss", row_causal)


def _loss_of_the_other_variant(monkeypatch: pytest.MonkeyPatch) -> None:
    loss = Nemotron4Indexer.loss

    def other(self, h, q, k, selected, valid, rows):  # noqa: ANN001, ANN202
        self.use_sparse_loss = not self.use_sparse_loss
        try:
            return loss(self, h, q, k, selected, valid, rows)
        finally:
            self.use_sparse_loss = not self.use_sparse_loss

    monkeypatch.setattr(Nemotron4Indexer, "loss", other)


def _target_of_the_previous_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    target = Nemotron4Indexer._target
    targets = []

    def previous(self, query, key, hidden):  # noqa: ANN001, ANN202
        targets.append(target(self, query, key, hidden))
        same_row = len(targets) > 1 and targets[-2].shape == targets[-1].shape
        return targets[-2] if same_row else targets[-1]

    monkeypatch.setattr(Nemotron4Indexer, "_target", previous)


@pytest.mark.parametrize("sparse", [False, True], ids=["dense_loss", "sparse_loss"])
@pytest.mark.parametrize(
    "defect",
    [None, _loss_over_padding, _loss_across_documents, _loss_of_the_other_variant, _target_of_the_previous_chunk],
    ids=["model", "padding_counted", "document_mask_missing", "other_variant", "target_of_another_chunk"],
)
def test_indexer_loss_matches_fp64_oracle_over_an_accumulated_step(
    sparse: bool, defect: Callable[[pytest.MonkeyPatch], None] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two microbatches of packed rows with padding; four keys per query, documents of up to 9 tokens.

    The step is the recipe's: the scale of auxiliary losses set by ``BaseRecipe`` and a backward pass of every
    microbatch's language-model loss, summed over its tokens and divided by the label tokens of the step. The
    gradient of the indexer projections must be that of ``coefficient * mean over the microbatches of the
    layer's divergence``, and the language-model loss must add nothing to it.
    """
    coeff = 0.7
    # Rows of 21 and 13 tokens in chunks of 5 queries.
    monkeypatch.setattr(nemotron4_layers, "_INDEXER_QUERY_CHUNK", 5)
    model = make_model(index_topk=4, index_head_dim=6).train()
    attention = model.model.language_model.layers["2"].self_attn
    attention.indexer.enable_loss(coeff, sparse)
    assert all(weight.requires_grad for weight in attention.indexer.parameters())
    cfg = model.config.text_config
    microbatches = [
        (torch.tensor([[3, 9, 5], [6, 2, -1000]]), torch.tensor([[3, 11, 5], [6, 2, -1000]]), 21),
        (torch.tensor([[7, 4]]), torch.tensor([[7, 4]]), 13),
    ]
    captured = []
    hook = attention.register_forward_hook(lambda module, args, output: captured.append(args[0].detach().double()))
    if defect is not None:
        defect(monkeypatch)
    recipe = types.SimpleNamespace(pp_enabled=False, _get_cp_group_size=lambda: 1)
    BaseRecipe._set_moe_aux_loss_backward_scale(recipe, num_batches=len(microbatches), num_label_tokens=36)
    values = []
    for index, (seq_lens, spans, sequence) in enumerate(microbatches):
        input_ids = torch.randint(0, 97, (seq_lens.shape[0], sequence), generator=torch.Generator().manual_seed(index))
        logits = model(input_ids, seq_lens=seq_lens, seq_lens_padded=spans).logits
        values.append(attention.indexer.last_loss)
        (F.cross_entropy(logits.flatten(0, 1), input_ids.flatten(), reduction="sum") / 36).backward()
    hook.remove()
    monkeypatch.undo()
    MoEAuxLossAutoScaler.main_loss_backward_scale = None

    sd = {k: v.detach().double() for k, v in model.state_dict_adapter.to_hf(model.state_dict()).items()}
    prefix = "model.language_model.layers.2.self_attn."
    index_q = sd[prefix + "indexer.q_proj.weight"].clone().requires_grad_(True)
    index_k = sd[prefix + "indexer.k_proj.weight"].clone().requires_grad_(True)
    expected = []
    for x, (seq_lens, spans, _sequence) in zip(captured, microbatches):
        starts = (spans.clamp_min(0).cumsum(-1) - spans.clamp_min(0)).tolist()
        documents = [
            [(start, length) for start, length in zip(row_starts, row) if length > 0]
            for row_starts, row in zip(starts, seq_lens.tolist())
        ]
        expected.append(_oracle_indexer_loss(sd, prefix, cfg, x, index_q, index_k, documents, sparse))
    (coeff * torch.stack(expected).mean()).backward()
    right = defect is None
    for value, reference in zip(values, expected):
        assert (abs(value.item() - reference.item()) <= 1e-5 * reference.item()) == right
    for weight, reference in ((attention.indexer.q_proj.weight, index_q), (attention.indexer.k_proj.weight, index_k)):
        assert ((weight.grad.double() - reference.grad).norm() <= 1e-4 * reference.grad.norm()) == right
    if right:
        # The sparse and the dense loss differ on these rows, and no other parameter gets the loss's gradient:
        # without the language-model loss every other gradient is zero.
        first_row = [[(0, 3), (3, 9)]]
        variants = [
            _oracle_indexer_loss(sd, prefix, cfg, captured[0], index_q, index_k, first_row, variant).item()
            for variant in (False, True)
        ]
        assert abs(variants[0] - variants[1]) > 1e-3
        input_ids = torch.randint(0, 97, (1, 9), generator=torch.Generator().manual_seed(3))
        model.zero_grad()
        (model(input_ids).logits.sum() * 0.0).backward()
        gradients = {name: weight.grad for name, weight in model.named_parameters() if weight.grad is not None}
        assert all((".indexer." in name) == bool(gradient.abs().max() > 0) for name, gradient in gradients.items())
        assert sum(".indexer." in name for name in gradients) == 2
        # A pipeline stage that holds the layer attaches the same loss to the streams it hands on.
        stage = _pipeline_stages(model, 2)[0]
        stage.zero_grad()
        (stage(input_ids).logits.sum() * 0.0).backward()
        staged = stage.model.language_model.layers["2"].self_attn.indexer
        assert torch.equal(staged.q_proj.weight.grad, attention.indexer.q_proj.weight.grad)


@pytest.mark.parametrize("router_saved", [False, True], ids=["block_recomputed", "router_saved"])
def test_indexer_loss_in_a_checkpointed_block_computes_every_target_once_per_pass(
    router_saved: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row of 21 tokens in chunks of 5 queries, with and without activation checkpointing of the block.

    The forward computes the target of every chunk once, and the recompute of a checkpointed block once more;
    the backward pass of a chunk takes its target as it is. With the router outputs saved, the recipes' way,
    the recompute may only run the operations of the forward. Loss and gradients are those of the block
    without checkpointing.
    """
    monkeypatch.setattr(nemotron4_layers, "_INDEXER_QUERY_CHUNK", 5)
    target = Nemotron4Indexer._target
    chunks = []
    monkeypatch.setattr(
        Nemotron4Indexer, "_target", lambda self, q, k, hidden: chunks.append(q.shape[1]) or target(self, q, k, hidden)
    )
    input_ids = torch.randint(0, 97, (2, 21), generator=torch.Generator().manual_seed(0))
    results = []
    for checkpointed in (False, True):
        model = make_model(index_topk=4, index_head_dim=6).train()
        cfg = model.config.text_config
        layers = model.model.language_model.layers
        indexer = layers["2"].self_attn.indexer
        indexer.enable_loss(0.7, False)
        if checkpointed:
            policy = router_save_checkpoint_policy(cfg.hidden_size, cfg.n_routed_experts) if router_saved else None
            layers["2"] = checkpoint_moe_block(layers["2"], router_policy=policy)
        chunks.clear()
        logits = model(input_ids).logits
        assert chunks == [5, 5, 5, 5, 1]
        reported = indexer.last_loss
        F.cross_entropy(logits.flatten(0, 1), input_ids.flatten()).backward()
        assert chunks == [5, 5, 5, 5, 1] * (2 if checkpointed else 1)
        assert torch.equal(indexer.last_loss, reported)
        results.append((reported, indexer.q_proj.weight.grad, indexer.k_proj.weight.grad))
    assert results[0][0] > 0 and results[0][1].abs().max() > 0
    assert all(torch.equal(plain, checkpointed) for plain, checkpointed in zip(*results))


def test_indexer_loss_is_refused_where_it_cannot_train(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Nemotron4Config(text_config=tiny_text_config(index_topk=4), dtype="float32")
    backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch")
    with pytest.raises(ValueError, match="must not be negative"):
        Nemotron4ForConditionalGeneration(config, backend, indexer_loss_coeff=-0.1)
    # No coefficient, or zero: the indexer stays frozen and no forward computes the loss.
    for coeff in (None, 0.0):
        frozen = Nemotron4ForConditionalGeneration(
            config, backend, indexer_loss_coeff=coeff, indexer_use_sparse_loss=True
        )
        assert not any(weight.requires_grad for name, weight in frozen.named_parameters() if ".indexer." in name)
    model = Nemotron4ForConditionalGeneration(config, backend, indexer_loss_coeff=0.1, indexer_use_sparse_loss=True)
    model.initialize_weights()
    indexer = model.model.language_model.layers["2"].self_attn.indexer
    assert (indexer.loss_coeff, indexer.use_sparse_loss) == (0.1, True) and indexer.q_proj.weight.requires_grad
    input_ids = torch.zeros(1, 8, dtype=torch.long)
    # Evaluation and a forward without gradients compute no loss.
    model.eval()(input_ids)
    with torch.no_grad():
        model.train()(input_ids)
    assert indexer.last_loss is None
    # A PEFT recipe freezes the base weights, the indexer included.
    indexer.requires_grad_(False)
    with pytest.raises(RuntimeError, match="the indexer included, are frozen"):
        model(input_ids)
    indexer.requires_grad_(True)
    # Context parallelism: the forward runs (see the context-parallel test), the loss does not.
    rows, _ = Nemotron4PackedRows.from_lengths(torch.tensor([[8]]), None, 8)
    rows = replace(rows, cp=nemotron4_cp.Nemotron4CPContext(None, 0, 2))
    with pytest.raises(NotImplementedError, match="not implemented with context parallelism"):
        model.model.language_model.layers["2"].self_attn(torch.zeros(1, 4, 32), None, rows)


def test_indexer_is_frozen_keeps_its_published_names_and_gets_no_gradient_or_adapter() -> None:
    model = make_model(index_topk=4, index_head_dim=6, num_nextn_predict_layers=1)
    indexer = {name: weight for name, weight in model.named_parameters() if ".indexer." in name}
    assert sorted(indexer) == [
        f"{block}.self_attn.indexer.{projection}.weight"
        for block in ("model.language_model.layers.2", "model.language_model.layers.5", "mtp.layers.0")
        for projection in ("k_proj", "q_proj")
    ]
    assert all(weight.shape == (6, 32) and not weight.requires_grad for weight in indexer.values())
    published = model.state_dict_adapter.to_hf(model.state_dict())
    assert "model.language_model.mtp.layers.0.block.self_attn.indexer.q_proj.weight" in published
    assert model.state_dict_adapter.from_hf(published).keys() == model.state_dict().keys()
    # The recipes' LoRA pattern names the projections, but adapters go to linear modules only.
    matcher = ModuleMatcher(target_modules=["*_proj"])
    matched = [module for name, module in model.named_modules() if ".indexer." in name and matcher.match(module, name)]
    assert len(matched) == 6 and not any(isinstance(module, torch.nn.Linear) for module in matched)
    # Even with the weights marked trainable the loss has no path into them: the selection is a set of indices.
    for weight in indexer.values():
        weight.requires_grad_(True)
    input_ids = torch.randint(0, 97, (1, 9), generator=torch.Generator().manual_seed(9))
    output = model.train()(input_ids)
    (output.logits.sum() + output.mtp_per_depth_h[0].sum()).backward()
    assert all(weight.grad is None for weight in indexer.values())
    assert model.model.language_model.layers["2"].self_attn.q_proj.weight.grad.abs().max() > 0
    # The weights follow the model dtype and the scores stay FP32.
    cast_model_to_dtype(model, torch.bfloat16)
    assert all(weight.dtype == torch.bfloat16 for weight in indexer.values())
    selection = model.model.language_model.layers["2"].self_attn.indexer
    scores = []
    topk = torch.Tensor.topk
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.Tensor, "topk", lambda s, k, dim: (scores.append(s), topk(s, k, dim))[1])
        kept = selection(torch.randn(1, 9, 32, dtype=torch.bfloat16))
    assert scores[0].dtype == torch.float32
    # Key ids per query, -1 where a query has fewer than ``index_topk`` keys before it.
    assert kept.shape == (1, 9, 4) and kept.dtype == torch.int32
    assert [(row >= 0).sum().item() for row in kept[0]] == [1, 2, 3, 4, 4, 4, 4, 4, 4]
    assert (kept[0] <= torch.arange(9).unsqueeze(-1)).all()


def _spans(lengths: list[int]) -> list[tuple[int, int]]:
    """Return the (start, length) of documents that follow each other in a row."""
    return [(sum(lengths[:index]), length) for index, length in enumerate(lengths)]


def test_gdp_resets_do_not_carry_a_non_finite_document_into_the_next() -> None:
    """A product with zero would turn a NaN state or tap of one document into NaN in the document after it."""
    mixer = next(module for module in make_model().modules() if isinstance(module, Nemotron4GDPMixer))
    rows, _ = Nemotron4PackedRows.from_lengths(torch.tensor([[5, 7]]), None, 12)
    generator = torch.Generator().manual_seed(5)
    mixed = torch.randn(1, 12, mixer.conv_dim, generator=generator)
    query, key = torch.randn(1, 12, 4, 8, generator=generator), torch.randn(1, 36, 4, 8, generator=generator)
    value, beta = torch.randn(1, 36, 4, 4, generator=generator), torch.rand(1, 36, 4, generator=generator)
    log_decay = -torch.rand(1, 12, 4, generator=generator)
    with torch.no_grad():
        alone = torch.cat(mixer._convolve(mixed[:, 5:], None), dim=-1)
        state_alone = gated_delta_product_loop(query[:, 5:], key[:, 15:], value[:, 15:], log_decay[:, 5:], beta[:, 15:])
        for tensor in (mixed, query, key, value, beta, log_decay):
            tensor[:, : 5 * tensor.shape[1] // 12] = float("nan")
        assert torch.allclose(torch.cat(mixer._convolve(mixed, rows), dim=-1)[:, 5:], alone, atol=1e-6)
        packed = gated_delta_product_loop(query, key, value, log_decay, beta, rows.offsets)
    assert torch.equal(packed[:, 5:], state_alone)


@pytest.mark.parametrize("fp32_gate", [False, True], ids=["gate_in_compute_dtype", "gate_in_fp32"])
def test_gdp_update_gate_keeps_the_bf16_value_and_the_fp32_gradient(fp32_gate: bool) -> None:
    """The kernel gets the BF16 sigmoid of the gate logits, or the FP32 sigmoid with ``gdp_fp32_update_gate``; their
    gradient is the FP32 derivative, also where the gate rounds to 1 in BF16 (logits from 6.25 up), where the
    derivative of a BF16 sigmoid is zero."""
    config = Nemotron4TextConfig(**tiny_text_config(gdp_fp32_update_gate=fp32_gate))
    mixer = Nemotron4GDPMixer(config, BackendConfig(gated_delta_product="torch", linear="torch"), torch.bfloat16)
    logits = torch.tensor([-8, -6, -1, 0, 1, 5, 6, 6.25, 7, 8, 8.5, 9], dtype=torch.bfloat16)
    gates = slice(mixer.widths[0] + mixer.widths[1], mixer.widths[0] + mixer.widths[1] + logits.numel())
    projected = torch.zeros(1, 1, sum(mixer.widths), dtype=torch.bfloat16)
    projected[0, 0, gates] = logits
    projected.requires_grad_()
    seen = []

    def kernel(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        log_decay: torch.Tensor,
        beta: torch.Tensor,
        offsets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        seen.append(beta)
        return value.new_zeros(*query.shape[:3], value.shape[-1])

    mixer.in_proj.forward = lambda hidden_states: projected
    mixer.kernel = kernel
    mixer(torch.zeros(1, 1, config.hidden_size, dtype=torch.bfloat16))
    (beta,) = seen
    assert beta.dtype == (torch.float32 if fp32_gate else torch.bfloat16)
    assert torch.equal(beta.flatten(), logits.float().sigmoid() if fp32_gate else logits.sigmoid())

    upstream = torch.linspace(-2, 3, logits.numel()).to(torch.bfloat16)
    (gradient,) = torch.autograd.grad((beta.flatten().float() * upstream.float()).sum(), projected)
    gate = logits.double().sigmoid()
    # The gradient is stored in BF16: one BF16 rounding unit.
    torch.testing.assert_close(
        gradient[0, 0, gates].double(), upstream.double() * gate * (1 - gate), rtol=2**-7, atol=0
    )


class _RankThreads:
    """Stands for the context-parallel process group: every rank is a thread, blocks meet at a barrier."""

    def __init__(self, size: int) -> None:
        self.ranks = size
        self.rank = threading.local()
        self.sent: list[torch.Tensor | None] = [None] * size
        self.all_sent = threading.Barrier(size, timeout=60)
        self.all_received = threading.Barrier(size, timeout=60)

    def size(self) -> int:
        return self.ranks

    def get_group(self) -> "_RankThreads":
        return self

    def get_local_rank(self) -> int:
        return self.rank.value

    def all_to_all_single(self, received: torch.Tensor, blocks: torch.Tensor, group: "_RankThreads") -> None:
        """Block ``j`` of rank ``i`` becomes block ``i`` of rank ``j``, as in ``torch.distributed``."""
        rank = self.rank.value
        self.sent[rank] = blocks.detach()
        self.all_sent.wait()
        with torch.no_grad():
            for source in range(self.ranks):
                received[source] = self.sent[source][rank]
        self.all_received.wait()

    def run(self, rank_body: Callable[[int], tuple[torch.Tensor, ...]]) -> list[tuple[torch.Tensor, ...]]:
        """Run ``rank_body(rank)`` on every rank at once and return the results in rank order."""
        results: list[tuple[torch.Tensor, ...] | None] = [None] * self.ranks
        failures: list[BaseException] = []

        def body(rank: int) -> None:
            self.rank.value = rank
            try:
                results[rank] = rank_body(rank)
            except threading.BrokenBarrierError:
                pass
            except BaseException as failure:  # noqa: BLE001
                failures.append(failure)
                self.all_sent.abort()
                self.all_received.abort()

        threads = [threading.Thread(target=body, args=(rank,)) for rank in range(self.ranks)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if failures:
            raise failures[0]
        return results


def _without_halo(monkeypatch: pytest.MonkeyPatch, model: Nemotron4ForConditionalGeneration) -> None:
    monkeypatch.setattr(
        nemotron4_gdp,
        "left_halo",
        lambda tensor, cp, history: tensor.new_zeros(tensor.shape[0], history, tensor.shape[2]),
    )


def _without_the_state_of_the_ranks_before(
    monkeypatch: pytest.MonkeyPatch, model: Nemotron4ForConditionalGeneration | None
) -> None:
    """Defect: every rank starts the GDP recurrence from an empty state and gets no state gradient."""
    monkeypatch.setattr(nemotron4_gdp, "gather_ranks", lambda tensor, cp: tensor.new_zeros(cp.size, *tensor.shape))


def _with_the_ranks_in_reverse_order(
    monkeypatch: pytest.MonkeyPatch, model: Nemotron4ForConditionalGeneration | None
) -> None:
    """Defect: the maps of the GDP slices are composed from the last rank to the first."""
    gather = nemotron4_cp.gather_ranks
    monkeypatch.setattr(nemotron4_gdp, "gather_ranks", lambda tensor, cp: gather(tensor, cp).flip(0))


def _without_the_reset_at_a_document_start(
    monkeypatch: pytest.MonkeyPatch, model: Nemotron4ForConditionalGeneration | None
) -> None:
    """Defect: a slice that begins a document takes the state the document before it left."""
    local_segments = Nemotron4PackedRows.local_segments.func

    def continued(self: Nemotron4PackedRows) -> nemotron4_gdp.Nemotron4LocalSegments:
        segments = local_segments(self)
        return replace(segments, continues=torch.ones_like(segments.continues))

    monkeypatch.setattr(Nemotron4PackedRows, "local_segments", property(continued))


@pytest.mark.parametrize("cp_size", [2, 4, 8, 16])
@pytest.mark.parametrize(
    "defect",
    [
        None,
        _without_the_state_of_the_ranks_before,
        _with_the_ranks_in_reverse_order,
        _without_the_reset_at_a_document_start,
    ],
    ids=["split", "no_state_from_the_ranks_before", "maps_in_reverse_rank_order", "no_reset_at_a_document_start"],
)
def test_gdp_on_token_shards_equals_the_whole_rows(
    cp_size: int,
    defect: Callable[[pytest.MonkeyPatch, None], None] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One GDP mixer in FP32 on rows of 48 tokens against the same mixer on shards of 24, 12, 6 and 3 tokens.

    Row 0: documents of 11, 11 and 14 tokens and one of 9 with a padded tail; the third crosses the edge at 24.
    Row 1: a document of 20 tokens that crosses up to six edges, one of 4 inside a shard of 12, one that starts
    on the edge at 24, where every rank count has a shard start, and one of 2. Outputs and the gradient of every
    parameter must agree; each defect must be seen.
    """
    config = Nemotron4TextConfig(**tiny_text_config())
    backend = BackendConfig(linear="torch", rms_norm="torch_fp32", gated_delta_product="torch")
    torch.manual_seed(3)
    mixer = Nemotron4GDPMixer(config, backend, torch.float32)
    with torch.no_grad():
        for parameter in mixer.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.3)
    hidden = torch.randn(2, 48, config.hidden_size)
    weight = torch.randn(2, 48, config.hidden_size)
    seq_lens = torch.tensor([[11, 11, 14, 9], [20, 4, 22, 2]])
    seq_lens_padded = torch.tensor([[11, 11, 14, 12], [20, 4, 22, 2]])
    rows, valid = Nemotron4PackedRows.from_lengths(seq_lens, seq_lens_padded, 48)
    parameters = list(mixer.parameters())

    one = mixer(hidden, valid, rows)
    one_gradients = torch.autograd.grad((one * weight).sum(), parameters)

    ranks = _RankThreads(cp_size)
    monkeypatch.setattr(nemotron4_cp, "dist", types.SimpleNamespace(all_to_all_single=ranks.all_to_all_single))
    if defect is not None:
        defect(monkeypatch, None)
    local = 48 // cp_size

    def rank_body(rank: int) -> tuple[torch.Tensor, ...]:
        shard = slice(rank * local, (rank + 1) * local)
        place = nemotron4_cp.Nemotron4CPContext(group=ranks, rank=rank, size=cp_size)
        output = mixer(hidden[:, shard], valid[:, shard], replace(rows, cp=place))
        return output.detach(), *torch.autograd.grad((output * weight[:, shard]).sum(), parameters)

    results = ranks.run(rank_body)
    errors = [(torch.cat([result[0] for result in results], dim=1) - one).norm() / one.norm()]
    for index, reference in enumerate(one_gradients):
        errors.append((sum(result[1 + index] for result in results) - reference).norm() / reference.norm())
    if defect is None:
        assert max(errors) <= 1e-5, errors
    else:
        assert errors[0] > 1e-2 and min(errors[1:]) > 1e-3, errors


@pytest.mark.parametrize("cp_size", [2, 4, 8])
@pytest.mark.parametrize("poison", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_gdp_on_token_shards_keeps_a_non_finite_document_to_itself(
    cp_size: int, poison: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A document of non-finite hidden states that ends a shard changes nothing outside itself.

    Row 1 of 48 tokens holds documents of 20, 4, 22 and 2 tokens; the second, tokens 20 to 23, is the last
    segment of a shard of 24, 12 or 6 tokens. With it poisoned, the outputs and the input gradients of every
    other token must equal the clean run bit for bit.
    """
    config = Nemotron4TextConfig(**tiny_text_config())
    backend = BackendConfig(linear="torch", rms_norm="torch_fp32", gated_delta_product="torch")
    torch.manual_seed(3)
    mixer = Nemotron4GDPMixer(config, backend, torch.float32)
    clean = torch.randn(2, 48, config.hidden_size)
    weight = torch.randn(2, 48, config.hidden_size)
    rows, valid = Nemotron4PackedRows.from_lengths(
        torch.tensor([[11, 11, 14, 9], [20, 4, 22, 2]]), torch.tensor([[11, 11, 14, 12], [20, 4, 22, 2]]), 48
    )
    poisoned = clean.clone()
    poisoned[1, 20:24] = poison
    outside = torch.ones(2, 48, dtype=torch.bool)
    outside[1, 20:24] = False
    ranks = _RankThreads(cp_size)
    monkeypatch.setattr(nemotron4_cp, "dist", types.SimpleNamespace(all_to_all_single=ranks.all_to_all_single))
    local = 48 // cp_size

    def on_shards(hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        def rank_body(rank: int) -> tuple[torch.Tensor, ...]:
            shard = slice(rank * local, (rank + 1) * local)
            place = nemotron4_cp.Nemotron4CPContext(group=ranks, rank=rank, size=cp_size)
            part = hidden[:, shard].clone().requires_grad_()
            output = mixer(part, valid[:, shard], replace(rows, cp=place))
            return output.detach(), *torch.autograd.grad((output * weight[:, shard]).sum(), part)

        results = ranks.run(rank_body)
        return torch.cat([result[0] for result in results], dim=1), torch.cat([result[1] for result in results], dim=1)

    output, gradient = on_shards(poisoned)
    clean_output, clean_gradient = on_shards(clean)
    assert not output[1, 20:24].isfinite().any()
    assert torch.equal(output[outside], clean_output[outside])
    assert torch.equal(gradient[outside], clean_gradient[outside])


def _with_halo_across_a_document_start(
    monkeypatch: pytest.MonkeyPatch, model: Nemotron4ForConditionalGeneration
) -> None:
    local_position = Nemotron4PackedRows.local_position

    def continued(self: Nemotron4PackedRows, history: int) -> torch.Tensor:
        position = local_position(self, history).clone()
        if self.cp.rank:
            position[:, : 2 * history] = torch.arange(2 * history)
        return position

    monkeypatch.setattr(Nemotron4PackedRows, "local_position", continued)


def _with_the_convolution_kernel_contract(
    monkeypatch: pytest.MonkeyPatch, model: Nemotron4ForConditionalGeneration
) -> None:
    """Convolve like ``causal_conv1d_fn``: a tap reaches the tokens before it that carry the same sequence id."""

    def convolve(
        x: torch.Tensor, weight: torch.Tensor, bias: None, seq_idx: torch.Tensor, activation: str
    ) -> torch.Tensor:
        # The CUDA kernel returns wrong values for tokens with a negative id.
        assert bias is None and activation == "silu" and seq_idx.dtype == torch.int32 and (seq_idx >= 0).all()
        sequence = x.shape[2]
        convolved = x * weight[:, -1, None]
        for lag in range(1, weight.shape[1]):
            same = F.pad(seq_idx, (lag, 0), value=-1)[:, :sequence] == seq_idx
            convolved = convolved + F.pad(x, (lag, 0))[..., :sequence] * same.unsqueeze(1) * weight[:, -1 - lag, None]
        return F.silu(convolved)

    for module in model.modules():
        if isinstance(module, nemotron4_gdp.Nemotron4GDPMixer):
            monkeypatch.setattr(module, "document_conv", convolve)


def _with_key_positions_in_the_shard(monkeypatch: pytest.MonkeyPatch, model: Nemotron4ForConditionalGeneration) -> None:
    """Number the selected keys from the rank's first token instead of the row's."""
    select = Nemotron4Indexer.forward

    def local(
        self: Nemotron4Indexer, hidden: torch.Tensor, mask: torch.Tensor | None, rows: Nemotron4PackedRows
    ) -> torch.Tensor:
        selected = select(self, hidden, mask, rows)
        return torch.where(selected >= 0, (selected - rows.cp.rank * hidden.shape[1]).clamp_min(0), selected)

    monkeypatch.setattr(Nemotron4Indexer, "forward", local)


def _with_query_positions_in_the_shard(
    monkeypatch: pytest.MonkeyPatch, model: Nemotron4ForConditionalGeneration
) -> None:
    """Take the visible keys of a query from its place in the shard instead of its place in the row."""
    hidden_keys = nemotron4_layers._hidden_keys

    def local(
        chunk: torch.Tensor, position: torch.Tensor, mask: torch.Tensor | None, rows: Nemotron4PackedRows
    ) -> torch.Tensor:
        return hidden_keys(chunk - rows.cp.rank * (position.numel() // rows.cp.size), position, mask, rows)

    monkeypatch.setattr(nemotron4_layers, "_hidden_keys", local)


def _with_the_causal_mask_of_the_shard(
    monkeypatch: pytest.MonkeyPatch, model: Nemotron4ForConditionalGeneration
) -> None:
    """Cut the visible keys of a row within ``index_topk`` at the query's place in the shard, not in the row."""
    tril = torch.Tensor.tril
    monkeypatch.setattr(torch.Tensor, "tril", lambda tensor, diagonal=0: tril(tensor))


def _with_the_route_kernel(monkeypatch: pytest.MonkeyPatch, model: Nemotron4ForConditionalGeneration) -> None:
    """Run ``attn='fa4'`` with the route kernel stood for by attention over exactly the keys it is handed."""

    def route_kernel(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, selected: torch.Tensor, *, softmax_scale: float
    ) -> torch.Tensor:
        # q: [batch, local, heads, head_dim]; k, v: [batch, row, key_heads, head_dim]; selected: [batch, local,
        # routes] with positions in the row.
        row = k.shape[1]
        assert selected.dtype == torch.int32 and selected.shape[:2] == q.shape[:2] and q.shape[1] < row
        member = torch.zeros(*selected.shape[:2], row + 1, dtype=torch.bool)
        member = member.scatter_(-1, selected.long() % (row + 1), True)[..., :row]
        q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=member.unsqueeze(1), scale=softmax_scale, enable_gqa=True
        )
        # A query of a padding shard sees no key; the kernel returns zeros for it.
        return out.transpose(1, 2).nan_to_num(0.0)

    monkeypatch.setattr(nemotron4_layers, "fa4_sparse_gqa_attention", route_kernel)
    monkeypatch.setattr(
        nemotron4_layers, "preprocess_args_and_kwargs_for_attn", lambda *args, **kwargs: pytest.fail("dense call")
    )
    for module in model.modules():
        if isinstance(module, Nemotron4Attention):
            module.backend = replace(module.backend, attn="fa4")


@pytest.mark.parametrize("cp_size", [2, 4])
@pytest.mark.parametrize(
    ("setup", "is_defect", "index_topk"),
    [
        (None, False, 4),
        (None, False, 64),
        (_with_the_route_kernel, False, 4),
        (_with_the_route_kernel, False, 64),
        (_with_the_convolution_kernel_contract, False, 4),
        (_without_halo, True, 4),
        (_with_halo_across_a_document_start, True, 4),
        (_with_key_positions_in_the_shard, True, 4),
        (_with_query_positions_in_the_shard, True, 4),
        (_with_the_causal_mask_of_the_shard, True, 64),
        (_without_the_state_of_the_ranks_before, True, 4),
        (_with_the_ranks_in_reverse_order, True, 4),
    ],
    ids=[
        "model",
        "model_rows_within_topk",
        "route_kernel",
        "route_kernel_rows_within_topk",
        "convolution_kernel_contract",
        "no_halo",
        "halo_across_a_document_start",
        "key_positions_in_the_shard",
        "query_positions_in_the_shard",
        "causal_mask_of_the_shard_rows_within_topk",
        "no_gdp_state_from_the_ranks_before",
        "gdp_maps_in_reverse_rank_order",
    ],
)
def test_context_parallel_ranks_reproduce_the_packed_rows(
    cp_size: int,
    setup: Callable[[pytest.MonkeyPatch, Nemotron4ForConditionalGeneration], None] | None,
    is_defect: bool,
    index_topk: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shards of 24 and 12 tokens; documents end on a shard edge and 1 and 2 tokens before and after one.

    Row 1 has padding inside a shard, a one-token document in a shard's last slot and, with four ranks, a shard
    of padding. A rank attends from its own tokens to the keys of the whole rows; a defect breaks the
    convolution's hand-over between ranks, or numbers the selected keys, the queries or the causal mask of a row
    within the count inside the shard, and must be seen where it acts. With four keys per query every document but the last two of row 1 drops keys;
    with 64 the rows stay within the count and every query keeps its visible keys. ``attn='fa4'`` gets both
    kinds of rows as key positions in the row.
    """
    model = make_model(index_topk=index_topk)
    seq_lens = torch.tensor([[11, 11, 14, 12], [13, 13, 3, 1]])
    seq_lens_padded = torch.tensor([[11, 11, 14, 12], [13, 13, 9, 1]])
    input_ids = torch.randint(0, 97, (2, 48), generator=torch.Generator().manual_seed(6))
    labels = torch.randint(0, 97, (2, 48), generator=torch.Generator().manual_seed(7))
    labels[1, 26:] = -100
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]

    def loss_of(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100, reduction="sum")

    one = model(input_ids, seq_lens=seq_lens, seq_lens_padded=seq_lens_padded).logits
    one_gradients = torch.autograd.grad(loss_of(one, labels), parameters, allow_unused=True)

    ranks = _RankThreads(cp_size)
    monkeypatch.setattr(
        nemotron4_cp,
        "dist",
        types.SimpleNamespace(all_to_all_single=ranks.all_to_all_single, get_rank=lambda group: ranks.rank.value),
    )
    if setup is not None:
        setup(monkeypatch, model)

    def rank_body(rank: int) -> tuple[torch.Tensor, ...]:
        batch = {
            "input_ids": input_ids.clone(),
            "labels": labels.clone(),
            "seq_lens": seq_lens,
            "seq_lens_padded": seq_lens_padded,
            "qkv_format": "thd",
        }
        sharder = model.prepare_model_inputs_for_cp(batch)["cp_sharder"]
        _, batch, _ = sharder.shard_batch(ranks, None, batch)
        targets = batch.pop("labels")
        assert batch["input_ids"].shape == (2, 48 // cp_size)
        logits = model(**batch).logits
        return logits.detach(), *torch.autograd.grad(loss_of(logits, targets), parameters, allow_unused=True)

    results = ranks.run(rank_body)
    logits = torch.cat([result[0] for result in results], dim=1)
    tolerance = 2e-4 * one.abs().max().item()
    error = (logits - one).abs().amax(-1)
    # Row 0, tokens 0 to 10: no window of this document crosses a shard edge. Tokens 22 to 35: the document
    # crosses the edge at 24 two tokens after its start. Positions inside the shard are those of the row on
    # rank 0 only.
    assert error[0, :11].max() <= tolerance
    assert (error[0, 22:36].max() <= tolerance) == (not is_defect)
    if not is_defect:
        valid = torch.zeros(2, 48, dtype=torch.bool)
        valid[0], valid[1, :29], valid[1, 35] = True, True, True
        assert error[valid].max() <= tolerance
        for index, reference in enumerate(one_gradients):
            if reference is None:
                continue
            summed = sum(result[1 + index] for result in results if result[1 + index] is not None)
            assert (summed - reference).norm() <= 1e-4 * reference.norm(), index


def test_context_parallelism_rejects_what_it_would_compute_wrongly(monkeypatch: pytest.MonkeyPatch) -> None:
    """Spans past the row end and document ids in a mask slipped through the sharder's padding and mask reading;
    a pipeline stage under context parallelism has no defined hand-over."""
    sharder = make_model().prepare_model_inputs_for_cp({})["cp_sharder"]
    ids = torch.zeros(1, 29, dtype=torch.long)
    with pytest.raises(ValueError, match="spans that fit the row"):
        sharder.shard_batch(
            _RankThreads(2), None, {"input_ids": ids, "labels": ids, "seq_lens": torch.tensor([[20, 12]])}
        )
    with pytest.raises(ValueError, match="document ids"):
        mask = torch.cat((torch.ones(1, 15, dtype=torch.long), torch.full((1, 14), 2)), dim=1)
        sharder.shard_batch(_RankThreads(2), None, {"input_ids": ids, "labels": ids, "attention_mask": mask})


def _without_document_numbers(model: Nemotron4ForConditionalGeneration, monkeypatch: pytest.MonkeyPatch) -> None:
    """Defect: the tokens and targets of the prediction depths are shifted along the row, across documents."""

    def one_document(seq_lens: torch.Tensor, seq_lens_padded: torch.Tensor | None, sequence: int) -> torch.Tensor:
        return torch.zeros((seq_lens.shape[0], sequence), dtype=torch.long)

    monkeypatch.setattr(type(model), "_document_ids", staticmethod(one_document))


@pytest.mark.parametrize("cp_size", [2, 4, 8])
@pytest.mark.parametrize("defect", [None, "shift_across_documents", "shift_inside_the_shard"])
def test_prediction_depths_under_context_parallelism_equal_the_documents_run_alone(
    cp_size: int, defect: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two prediction depths on packed rows of 48 tokens, on shards of 24, 12 and 8 tokens.

    The expected hidden states, loss and gradients come from every document run alone in one process. Row 0 has
    documents that cross shard edges and one that ends on an edge (36); row 1 has padding inside a span, a
    one-token and a two-token document (shorter than the depth) and a padded tail.
    """
    # Eight ranks take one head each.
    heads = {"num_attention_heads": 8, "num_key_value_heads": 8, "head_dim": 4, "gdp_num_heads": 8, "gdp_num_groups": 8}
    model = make_model(num_nextn_predict_layers=2, moe_shortcut_disable_mtp=True, **heads).train()
    seq_lens = torch.tensor([[11, 11, 14, 12, -1000], [13, 13, 3, 1, 2]])
    seq_lens_padded = torch.tensor([[11, 11, 14, 12, -1000], [13, 13, 9, 1, 2]])
    input_ids = torch.randint(1, 97, (2, 48), generator=torch.Generator().manual_seed(8))
    labels = torch.randint(0, 97, (2, 48), generator=torch.Generator().manual_seed(9))
    # As the loader writes them: no label in the padding of a span (29 to 34) and of the row (from 38).
    labels[1, 29:35], labels[1, 38:] = -100, -100
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    depths = model.mtp_config.num_layers

    def loss_of(hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            model.lm_head(hidden).flatten(0, 1), targets.flatten(), ignore_index=-100, reduction="sum"
        )

    # Oracle: a document alone; depth k at token i is trained on label i + k while that token is in the document.
    expected_hidden = [torch.zeros(2, 48, 32) for _ in range(depths)]
    compared = [torch.zeros(2, 48, dtype=torch.bool) for _ in range(depths)]
    expected_loss = torch.zeros(())
    for row in range(2):
        for length, span, start in zip(
            seq_lens[row].tolist(),
            seq_lens_padded[row].tolist(),
            (seq_lens_padded[row].clamp_min(0).cumsum(0)).tolist(),
        ):
            if length <= 0:
                continue
            start -= span
            alone = model(input_ids[row : row + 1, start : start + length]).mtp_per_depth_h
            for depth, hidden in enumerate(alone, start=1):
                if length > depth:
                    expected_hidden[depth - 1][row, start : start + length - depth] = hidden[
                        0, : length - depth
                    ].detach()
                    compared[depth - 1][row, start : start + length - depth] = True
                    targets = labels[row : row + 1, start + depth : start + length]
                    expected_loss = expected_loss + loss_of(hidden[:, : length - depth], targets)
    expected_gradients = torch.autograd.grad(expected_loss, parameters, allow_unused=True)

    ranks = _RankThreads(cp_size)
    monkeypatch.setattr(
        nemotron4_cp,
        "dist",
        types.SimpleNamespace(all_to_all_single=ranks.all_to_all_single, get_rank=lambda group: ranks.rank.value),
    )
    if defect == "shift_across_documents":
        _without_document_numbers(model, monkeypatch)

    def rank_body(rank: int) -> tuple[torch.Tensor, ...]:
        batch = {
            "input_ids": input_ids.clone(),
            "labels": labels.clone(),
            "seq_lens": seq_lens,
            "seq_lens_padded": seq_lens_padded,
            "qkv_format": "thd",
        }
        shifted = model.prepare_mtp_inputs_for_cp(batch)
        sharder = model.prepare_model_inputs_for_cp(batch)["cp_sharder"]
        _, batch, layout = sharder.shard_batch(ranks, None, batch)
        local = layout.padded_seq_len // cp_size

        def shard(tensor: torch.Tensor, fill: int) -> torch.Tensor:
            padded = F.pad(tensor, (0, layout.padded_seq_len - tensor.shape[1]), value=fill)
            return padded[:, rank * local : (rank + 1) * local]

        token_ids = tuple(shard(ids, 0) for ids in shifted.input_ids)
        targets = tuple(shard(target, -100) for target in shifted.targets)
        if defect == "shift_inside_the_shard":
            # Defect: every rank shifts its own slice and reads token 0 after its last token.
            token_ids = tuple(F.pad(batch["input_ids"][:, depth:], (0, depth)) for depth in range(1, depths + 1))
        del batch["labels"]
        # The recipe hands the forward everything that is left in the batch.
        assert "_packed_seq_ids" not in batch
        hidden = model(**batch, mtp_per_depth_input_ids=token_ids).mtp_per_depth_h
        loss = sum(loss_of(state, target) for state, target in zip(hidden, targets, strict=True))
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        return torch.stack([state.detach() for state in hidden]), loss.detach(), *gradients

    results = ranks.run(rank_body)
    hidden = torch.cat([result[0] for result in results], dim=2)[:, :, :48]
    loss = sum(result[1] for result in results)
    for depth in range(depths):
        error = (hidden[depth] - expected_hidden[depth]).abs().amax(-1)[compared[depth]]
        tolerance = 2e-4 * expected_hidden[depth].abs().max().item()
        # A shift inside the shard gives the tokens before a shard edge the wrong token to read.
        assert (error.max() <= tolerance) == (defect != "shift_inside_the_shard"), depth
    # A shift across documents trains the last tokens of a document on the labels of the next one.
    assert ((loss - expected_loss).abs() <= 1e-4 * expected_loss) == (defect is None)
    if defect is None:
        for index, reference in enumerate(expected_gradients):
            if reference is None:
                continue
            parts = [result[2 + index] for result in results if result[2 + index] is not None]
            # The ranks' parts can cancel (a stream read weight: 0.007 from parts of 0.03), so the FP32 rounding of
            # the sum is relative to the parts. The two defects above move a gradient by 0.2 to 1.0 of them.
            assert (sum(parts) - reference).norm() <= 1e-4 * sum(part.norm() for part in parts), index


@pytest.mark.parametrize("defect", [None, "train_the_tokens_without_a_target"])
def test_prediction_depths_of_a_document_ignore_the_tokens_of_the_next_document(defect: str | None) -> None:
    """The last tokens of a document read tokens of the next document in a prediction depth and have no target.

    Changing the first tokens of the next document changes those hidden states and nothing the document is
    trained on: its loss and gradients move by FP32 rounding only (the routed experts multiply the tokens of both
    documents in one group, so the comparison is not bitwise).
    """
    model = make_model(num_nextn_predict_layers=2, moe_shortcut_disable_mtp=True).train()
    lengths = {"seq_lens": torch.tensor([[7, 9]]), "seq_lens_padded": torch.tensor([[7, 9]])}
    input_ids = torch.randint(1, 97, (1, 16), generator=torch.Generator().manual_seed(8))
    labels = torch.randint(0, 97, (9,), generator=torch.Generator().manual_seed(9))
    changed = input_ids.clone()
    changed[0, 7:9] = (changed[0, 7:9] + 40) % 96 + 1
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]

    def document(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        output = model(ids, **lengths)
        loss = F.cross_entropy(output.logits[0, :7], labels[:7], reduction="sum")
        for depth, hidden in enumerate(output.mtp_per_depth_h, start=1):
            # Depth k at token i is trained on label i + k while that token is in the document.
            trained = 7 if defect == "train_the_tokens_without_a_target" else 7 - depth
            loss = loss + F.cross_entropy(
                model.lm_head(hidden[0, :trained]), labels[depth : depth + trained], reduction="sum"
            )
        tails = [hidden[0, 7 - depth : 7].detach() for depth, hidden in enumerate(output.mtp_per_depth_h, start=1)]
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        return loss.detach(), torch.cat([gradient.flatten() for gradient in gradients if gradient is not None]), tails

    loss, gradient, tails = document(input_ids)
    other_loss, other_gradient, other_tails = document(changed)
    # The input reaches the depths: the tokens without a target read the changed tokens.
    for ours, theirs in zip(tails, other_tails, strict=True):
        assert (ours - theirs).norm() > 1e-2 * ours.norm()
    same_loss = (loss - other_loss).abs() <= 1e-5 * loss.abs()
    same_gradient = (gradient - other_gradient).norm() <= 1e-5 * gradient.norm()
    assert same_loss == same_gradient == (defect is None)


@pytest.mark.parametrize("defect", [None, "unshifted_tokens", "shift_across_documents"])
def test_prediction_depths_on_pipeline_stages_equal_one_process(
    defect: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two prediction depths on packed rows over three stages: the first embeds the shifted tokens, the last
    holds the prediction head and numbers the documents for the loss of its microbatch."""
    model = make_model(num_nextn_predict_layers=2, moe_shortcut_disable_mtp=True).train()
    stages = _pipeline_stages(model, 3)
    lengths = {"seq_lens": torch.tensor([[5, 4, 6, -1000], [7, 1, 2, 3]])}
    lengths["seq_lens_padded"] = torch.tensor([[5, 4, 6, -1000], [7, 3, 2, 3]])
    input_ids = torch.randint(1, 97, (2, 16), generator=torch.Generator().manual_seed(8))
    labels = torch.randint(0, 97, (2, 16), generator=torch.Generator().manual_seed(9))
    labels[0, 15], labels[1, 8:10], labels[1, 15] = -100, -100, -100
    # Document numbers written out by hand; padding belongs to no document.
    documents = torch.tensor(
        [[1] * 5 + [2] * 4 + [3] * 6 + [0], [1] * 7 + [2] + [0] * 2 + [3] * 2 + [4] * 3 + [0]], dtype=torch.int32
    )
    reference = model(input_ids, **lengths)
    expected_loss = PipelineCausalLMLoss(MaskedCrossEntropy(), model)(
        (reference.logits, *reference.mtp_per_depth_h, documents), labels
    )

    if defect == "shift_across_documents":
        _without_document_numbers(model, monkeypatch)
    sent = stages[0](input_ids, **lengths)
    if defect == "unshifted_tokens":
        # Defect: every depth reads the embedding of its own token.
        sent = (sent[0], *(model.model.language_model.embed_tokens(input_ids) for _ in sent[1:]))
    middle = stages[1](*sent, **lengths)
    received = stages[2](*middle, **lengths)
    for stage, is_first, outputs in ((stages[0], True, sent), (stages[1], False, middle), (stages[2], False, received)):
        _, metas = stage.get_pipeline_stage_metas(is_first=is_first, microbatch_size=2, seq_len=16, dtype=torch.float32)
        assert [(meta.shape, meta.dtype) for meta in metas] == [(output.shape, output.dtype) for output in outputs]
    input_metas, _ = stages[2].get_pipeline_stage_metas(
        is_first=False, microbatch_size=2, seq_len=16, dtype=torch.float32
    )
    assert [(meta.shape, meta.dtype) for meta in input_metas] == [(tensor.shape, tensor.dtype) for tensor in middle]

    assert torch.equal(received[0], reference.logits)
    same_depths = all(
        torch.equal(ours, theirs) for ours, theirs in zip(received[1:-1], reference.mtp_per_depth_h, strict=True)
    )
    assert same_depths == (defect != "unshifted_tokens")
    loss = PipelineCausalLMLoss(MaskedCrossEntropy(), stages[2])(received, labels)
    assert torch.equal(loss, expected_loss) == (defect is None)
    if defect is None:
        loss.backward()
        expected_loss.backward()
        assert torch.equal(
            stages[0].model.language_model.embed_tokens.weight.grad, model.get_input_embeddings().weight.grad
        )
        with pytest.raises(ValueError, match="previous pipeline stage only, got 0"):
            stages[2](middle[0], **lengths)
        evaluated = stages[2].eval()(*middle, **lengths)
        assert len(evaluated) == len(received) and torch.equal(evaluated[-1], received[-1])


def _packed_batch_for_pipeline(model: Nemotron4ForConditionalGeneration) -> dict[str, torch.Tensor]:
    """Packed rows as the recipe's batch sharder returns them without context parallelism."""
    batch = {
        "input_ids": torch.randint(1, 97, (2, 16), generator=torch.Generator().manual_seed(8)),
        "seq_lens": torch.tensor([[5, 4, 6, -1000], [7, 1, 2, 3]]),
        "seq_lens_padded": torch.tensor([[5, 4, 6, -1000], [7, 3, 2, 3]]),
    }
    _, batch, _ = model._shard_batch_for_cp(None, None, batch)
    assert "_packed_seq_ids" in batch
    return batch


def test_pipeline_stages_take_the_batch_of_the_recipe_with_prediction_depths() -> None:
    """The schedule hands every stage the sharder's batch, document numbers included."""
    model = make_model(num_nextn_predict_layers=2, moe_shortcut_disable_mtp=True).train()
    stages = _pipeline_stages(model, 2)
    batch = _packed_batch_for_pipeline(model)
    input_ids = batch.pop("input_ids")
    reference = model(input_ids, **batch)
    received = stages[1](*stages[0](input_ids, **batch), **batch)
    assert torch.equal(received[0], reference.logits)
    assert all(
        torch.equal(ours, theirs) for ours, theirs in zip(received[1:-1], reference.mtp_per_depth_h, strict=True)
    )


def test_last_pipeline_stage_without_the_prediction_block_names_the_stage_list() -> None:
    model = make_model(num_nextn_predict_layers=2, moe_shortcut_disable_mtp=True).train()
    stages = _pipeline_stages(model, 2)
    # A stage list written without "mtp".
    stages[1].mtp = None
    batch = _packed_batch_for_pipeline(model)
    input_ids = batch.pop("input_ids")
    with pytest.raises(ValueError, match="list 'mtp' in that stage's module_fqns_per_model_part"):
        stages[1](*stages[0](input_ids, **batch), **batch)


@pytest.mark.parametrize("defect", [None, "lengths_not_handed_on", "targets_shifted_inside_the_shard"])
def test_context_parallel_ranks_on_pipeline_stages_equal_one_process(
    defect: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two pipeline stages of two context-parallel ranks each, two prediction depths, packed rows of 48 tokens.

    Rank ``r`` of the second stage receives the shard of rank ``r`` of the first. Row 0 has documents that cross
    the shard edge at 24; row 1 has padding inside a span, a one-token and a two-token document.
    """
    model = make_model(num_nextn_predict_layers=2, moe_shortcut_disable_mtp=True).train()
    stages = _pipeline_stages(model, 2)
    lengths = {"seq_lens": torch.tensor([[11, 11, 14, 12, -1000], [13, 13, 3, 1, 2]])}
    lengths["seq_lens_padded"] = torch.tensor([[11, 11, 14, 12, -1000], [13, 13, 9, 1, 2]])
    input_ids = torch.randint(1, 97, (2, 48), generator=torch.Generator().manual_seed(8))
    labels = torch.randint(0, 97, (2, 48), generator=torch.Generator().manual_seed(9))
    labels[1, 29:35], labels[1, 38:] = -100, -100
    documents = model._document_ids(lengths["seq_lens"], lengths["seq_lens_padded"], 48).to(torch.int32)
    reference = model(input_ids, **lengths)
    expected_loss = PipelineCausalLMLoss(MaskedCrossEntropy(), model)(
        (reference.logits, *reference.mtp_per_depth_h, documents), labels
    )
    expected_gradients = torch.autograd.grad(expected_loss, [model.get_input_embeddings().weight, model.lm_head.weight])
    watched = [stages[0].model.language_model.embed_tokens.weight, stages[1].lm_head.weight]

    ranks = _RankThreads(2)
    monkeypatch.setattr(
        nemotron4_cp,
        "dist",
        types.SimpleNamespace(all_to_all_single=ranks.all_to_all_single, get_rank=lambda group: ranks.rank.value),
    )

    def rank_body(rank: int) -> tuple[torch.Tensor, ...]:
        batch = {"input_ids": input_ids.clone(), "labels": labels.clone(), **lengths, "qkv_format": "thd"}
        # A stage without the prediction block prepares the shifted tokens as well: the first one embeds them.
        shifted = stages[0].prepare_mtp_inputs_for_cp(batch)
        sharder = stages[0].prepare_model_inputs_for_cp(batch)["cp_sharder"]
        _, batch, _ = sharder.shard_batch(ranks, None, batch)
        batch["mtp_per_depth_input_ids"] = tuple(ids[:, rank * 24 : (rank + 1) * 24] for ids in shifted.input_ids)
        targets = tuple(target[:, rank * 24 : (rank + 1) * 24] for target in shifted.targets)
        local_labels, local_ids = batch.pop("labels"), batch.pop("input_ids")
        sent = stages[0](local_ids, **batch)
        assert sent[0].shape[:2] == (2, 24)
        if defect == "lengths_not_handed_on":
            # Defect: the second stage takes every row for one document.
            batch = {**batch, "seq_lens": torch.tensor([[48], [48]]), "seq_lens_padded": None}
        received = stages[1](*sent, **batch)
        loss_fn = PipelineCausalLMLoss(MaskedCrossEntropy(), stages[1])
        if defect == "targets_shifted_inside_the_shard":
            # Defect: the loss shifts the labels of the shard; the targets past its last token are lost.
            loss = loss_fn(received, local_labels)
        else:
            loss = loss_fn(received, stack_pipeline_mtp_targets(local_labels, targets))
        return received[0].detach(), loss.detach(), *torch.autograd.grad(loss, watched)

    results = ranks.run(rank_body)
    logits = torch.cat([result[0] for result in results], dim=1)
    valid = labels != -100
    error = (logits - reference.logits).abs().amax(-1)[valid].max()
    assert (error <= 2e-4 * reference.logits.abs().max()) == (defect != "lengths_not_handed_on")
    loss = sum(result[1] for result in results)
    assert ((loss - expected_loss).abs() <= 1e-5 * expected_loss) == (defect is None)
    if defect is None:
        for index, expected in enumerate(expected_gradients):
            summed = sum(result[2 + index] for result in results)
            assert (summed - expected).norm() <= 1e-4 * expected.norm(), index
        # The stacked target is the contract of a model that declares the capability.
        other = types.SimpleNamespace(training=True)
        with pytest.raises(ValueError, match="supports_mtp_cp_pp"):
            PipelineCausalLMLoss(MaskedCrossEntropy(), other)(reference.logits, torch.stack((labels, labels), dim=1))


IMAGE, IMAGE_BREAK, IMAGE_END = 18, 19, 20


def _image_tokens(rows: int, columns: int) -> list[int]:
    """Tokens of one image: its merged patches row after row, a break after every row and an end after the last."""
    tokens = []
    for row in range(rows):
        tokens += [IMAGE] * columns + [IMAGE_END if row == rows - 1 else IMAGE_BREAK]
    return tokens


def _image_batch() -> dict[str, torch.Tensor]:
    """Two packed rows of 48 tokens with three images of different sizes; image 1 crosses the middle of row 0."""
    text = iter(torch.randint(21, 97, (96,), generator=torch.Generator().manual_seed(8)).tolist())
    # Merged grids 2 x 3, 3 x 2 and 1 x 4: 8 x 12, 12 x 8 and 4 x 16 pixels at 2 pixels per patch, 2 x 2 patches merged.
    rows = [
        [next(text) for _ in range(3)]
        + _image_tokens(2, 3)
        + [next(text) for _ in range(9)]  # document of 20
        + _image_tokens(3, 2)
        + [next(text) for _ in range(19)],  # document of 28, image tokens at 20 to 28
        [next(text) for _ in range(13)]  # document of 13
        + [next(text) for _ in range(4)]
        + _image_tokens(1, 4)
        + [next(text) for _ in range(6)],  # document of 15
    ]
    input_ids = torch.tensor([row + [0] * (48 - len(row)) for row in rows])
    pixel_values = torch.randn(3, 3, 12, 16, generator=torch.Generator().manual_seed(9))
    return {
        "input_ids": input_ids,
        "seq_lens": torch.tensor([[20, 28], [13, 15]]),
        "seq_lens_padded": torch.tensor([[20, 28], [13, 35]]),
        "pixel_values": pixel_values,
        "image_sizes": torch.tensor([[8, 12], [12, 8], [4, 16]]),
    }


def _oracle_image_features(model: Nemotron4ForConditionalGeneration, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Features of all images from the Transformers Pixtral tower and a projector written out by hand."""
    from transformers import PixtralVisionConfig, PixtralVisionModel

    tower = PixtralVisionModel(PixtralVisionConfig(**VISION_CONFIG)).eval()
    # The native tower uses the names of the checkpoint, which are the names of the Transformers tower.
    tower.load_state_dict(model.model.vision_tower.state_dict(), strict=True)
    sizes = batch["image_sizes"].tolist()
    with torch.no_grad():
        patches = tower(batch["pixel_values"], image_sizes=sizes).last_hidden_state[0]
    projector = model.model.multi_modal_projector.state_dict()
    patches = _rms_norm(patches, projector["norm.weight"], 1e-5)
    merged = []
    for (height, width), image in zip(sizes, patches.split([h * w // 4 for h, w in sizes])):
        grid = image.view(height // 2, width // 2, -1)
        for row in range(0, height // 2, 2):
            for column in range(0, width // 2, 2):
                window = grid[row : row + 2, column : column + 2].reshape(4, -1)
                # Channel-major: the four patches of the window for channel 0, then for channel 1, ...
                merged.append(window.T.reshape(-1))
    hidden = torch.stack(merged) @ projector["patch_merger.merging_layer.weight"].T @ projector["linear_1.weight"].T
    hidden = 0.5 * hidden * (1.0 + torch.tanh(hidden * 0.7978845608 * (1.0 + 0.044715 * hidden * hidden)))
    return hidden @ projector["linear_2.weight"].T


def test_image_features_match_pixtral_and_take_the_places_of_their_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every image is encoded on its own, and context-parallel ranks rebuild the embeddings of the whole rows."""
    model = make_model(with_vision=True)
    batch = _image_batch()
    input_ids = batch["input_ids"]
    # The rotary angles from their definition: channel pair j of a head turns with the row for the first half of
    # the pairs and with the column for the second, at frequency theta ** (-2 k / head_dim), k even for rows.
    cos, sin = model.model.vision_tower.rotary(3, 5, torch.float32)
    for patch, pair in ((7, 0), (7, 1), (14, 2), (14, 3)):
        row, column = divmod(patch, 5)
        k = 2 * pair if pair < 2 else 2 * (pair - 2) + 1
        angle = (row if pair < 2 else column) * 10000.0 ** (-2 * k / 8)
        for channel in (pair, pair + 4):
            assert cos[patch, channel].item() == pytest.approx(math.cos(angle), abs=1e-6)
            assert sin[patch, channel].item() == pytest.approx(math.sin(angle), abs=1e-6)

    with torch.no_grad():
        features = _oracle_image_features(model, batch)
        expected = model.get_input_embeddings()(input_ids).masked_scatter((input_ids == IMAGE).unsqueeze(-1), features)
        index = model._image_feature_index(
            input_ids, batch["image_sizes"], None, None, batch["seq_lens"], batch["seq_lens_padded"]
        )
        embeds = model._embed_with_images(input_ids, batch["pixel_values"], batch["image_sizes"], index)
        one = model(**batch).logits
    assert (embeds - expected).abs().max() <= 2e-5 * expected.abs().max()

    ranks = _RankThreads(2)
    monkeypatch.setattr(
        nemotron4_cp,
        "dist",
        types.SimpleNamespace(all_to_all_single=ranks.all_to_all_single, get_rank=lambda group: ranks.rank.value),
    )

    def rank_body(rank: int) -> tuple[torch.Tensor, torch.Tensor]:
        local = {name: value.clone() for name, value in batch.items()} | {"labels": input_ids.clone()}
        sharder = model.prepare_model_inputs_for_cp(local)["cp_sharder"]
        _, local, _ = sharder.shard_batch(ranks, None, local)
        del local["labels"]
        with torch.no_grad():
            merged = model._embed_with_images(
                local["input_ids"], local["pixel_values"], local["image_sizes"], local["image_feature_index"]
            )
            return merged, model(**local).logits

    results = ranks.run(rank_body)
    # Before any decoder block the ranks hold exactly the embeddings of one rank.
    assert torch.equal(torch.cat([merged for merged, _ in results], dim=1), embeds)
    valid = torch.zeros(2, 48, dtype=torch.bool)
    valid[0], valid[1, :28] = True, True
    logits = torch.cat([logits for _, logits in results], dim=1)
    assert (logits - one)[valid].abs().max() <= 2e-4 * one.abs().max()

    # A batch without images runs the tower on a blank image and leaves the embeddings alone.
    with torch.no_grad():
        assert torch.equal(
            model._embed_with_images(input_ids, None, None, None), model.get_input_embeddings()(input_ids)
        )


def test_cut_or_misplaced_images_are_rejected_by_name() -> None:
    model = make_model(with_vision=True)
    batch = _image_batch()

    def run(**changes: torch.Tensor) -> None:
        model(**(batch | changes))

    cut = batch["input_ids"].clone()
    cut[0, 27] = 50  # the last image token of image 1
    with pytest.raises(ValueError, match="image 1 of the batch needs its complete grid of 3 x 2"):
        run(input_ids=cut)
    # Image 0 (tokens 3 to 9 of row 0) with a document end inside it.
    with pytest.raises(ValueError, match="image 0 of the batch"):
        run(seq_lens=torch.tensor([[6, 42], [13, 15]]), seq_lens_padded=torch.tensor([[6, 42], [13, 35]]))
    extra = batch["input_ids"].clone()
    extra[1, 40] = IMAGE  # an image token in the padding, with no feature
    with pytest.raises(ValueError, match="13 image tokens for 16 features|17 image tokens for 16 features"):
        run(input_ids=extra)
    with pytest.raises(ValueError, match="image 2 of the batch is 4 x 14 pixels"):
        run(image_sizes=torch.tensor([[8, 12], [12, 8], [4, 14]]))
    with pytest.raises(ValueError, match="build_vision_tower=True"):
        make_model()(batch["input_ids"], pixel_values=batch["pixel_values"])
    # Inputs that describe other images than the tokens, or none.
    with pytest.raises(ValueError, match="image tokens need pixel_values"):
        model(batch["input_ids"])
    with pytest.raises(ValueError, match="describe 3 images of up to 12 x 16 pixels with 3 channels"):
        run(pixel_values=batch["pixel_values"][[0, 1, 2, 2]])
    with pytest.raises(ValueError, match="integer image_sizes of shape"):
        run(image_sizes=batch["image_sizes"].float())
    with pytest.raises(ValueError, match="image 0 of the batch is 28 x 4 pixels.*at most 24"):
        run(image_sizes=torch.tensor([[28, 4], [12, 8], [4, 16]]))
    with pytest.raises(ValueError, match="context-parallel sharder only"):
        run(image_feature_index=torch.zeros_like(batch["input_ids"]))


def test_region_chains_compute_the_eager_modules() -> None:
    """The chains that ``compile_hc`` and ``compile_norm`` compile are the eager stream, norm and mixer arithmetic."""
    from nemo_automodel.components.models.common import initialize_rms_norm_module
    from nemo_automodel.components.models.nemotron_shortcut import gdp, layers, moe, regions

    generator = torch.Generator().manual_seed(3)
    streams = torch.randn(2, 5, 3 * 8, generator=generator)
    update = torch.randn(2, 5, 8, generator=generator)
    connection = layers.Nemotron4WideResidualConnection(3, 0.1)
    for parameter in connection.parameters():
        torch.nn.init.normal_(parameter)
    norm = initialize_rms_norm_module("torch_fp32", 8, eps=1e-5, dtype=torch.float32)
    torch.nn.init.normal_(norm.weight)
    read, write, retention = connection()
    read_logit, write_logit, retention_logit = connection(logits=True)
    expected_read = norm(layers.read_streams(streams, read))
    expected_streams = layers.write_streams(streams, update, write, retention)
    torch.testing.assert_close(regions.read_norm_chain(streams, read_logit, norm.weight, 1e-5), expected_read)
    pair = regions.read_pair_norm_chain(streams, read_logit, write_logit, norm.weight, norm.weight, 1e-5)
    torch.testing.assert_close(pair[0], expected_read)
    torch.testing.assert_close(pair[1], norm(layers.read_streams(streams, torch.sigmoid(write_logit))))
    torch.testing.assert_close(
        regions.write_chain(streams, update, write_logit, retention_logit, 0.1), expected_streams
    )
    written, normed = regions.write_read_norm_chain(
        streams, update, write_logit, retention_logit, read_logit, norm.weight, 0.1, 1e-5
    )
    torch.testing.assert_close(written, expected_streams)
    torch.testing.assert_close(normed, norm(layers.read_streams(expected_streams, read)))

    hidden = 5 * torch.randn(6, 8, generator=generator)
    weights = torch.rand(6, 1, generator=generator)
    torch.testing.assert_close(regions.clamped_relu2_chain(hidden, 2.0), moe.clamped_relu2(hidden, 2.0))
    torch.testing.assert_close(
        regions.routed_clamped_relu2_chain(hidden, weights, 2.0),
        moe._routed_clamped_relu2(hidden, weights, clamp_value=2.0),
    )
    mixed = torch.randn(2, 7, 6, generator=generator)
    conv = torch.nn.Conv1d(6, 6, kernel_size=4, padding=3, groups=6, bias=False)
    expected = torch.nn.functional.silu(conv(mixed.transpose(1, 2))[..., :7]).transpose(1, 2)
    torch.testing.assert_close(regions.causal_taps_silu_chain(mixed, conv.weight), expected, atol=1e-6, rtol=1e-5)
    gated_norm = gdp.Nemotron4GatedRMSNorm(8, 4, 1e-5, torch.float32)
    torch.nn.init.normal_(gated_norm.weight)
    gate = torch.randn(6, 8, generator=generator)
    grouped = regions.gated_group_norm_chain(
        hidden.unflatten(-1, (-1, 4)), gate.unflatten(-1, (-1, 4)), gated_norm.weight.unflatten(-1, (-1, 4)), 1e-5
    )
    torch.testing.assert_close(grouped.flatten(-2), gated_norm(hidden, gate))


def test_eager_stream_read_and_write_use_fp32_factors_on_bf16_streams() -> None:
    """BF16 streams are read and written with FP32 factors and one rounding, as the training code does."""
    from nemo_automodel.components.models.nemotron_shortcut import layers, regions

    generator = torch.Generator().manual_seed(11)
    num_streams, hidden = 4, 64
    streams = torch.randn(2, 16, num_streams * hidden, generator=generator).to(torch.bfloat16)
    update = torch.randn(2, 16, hidden, generator=generator).to(torch.bfloat16)
    # 0.999 lies between the BF16 values 1 - 1/256 and 1: rounded to the stream dtype it is 1.0.
    retention = torch.full((num_streams,), 0.999)
    write = torch.tensor([0.37, 1.21, 0.83, 1.64])
    weights = torch.tensor([0.71, 0.13, 0.52, 0.94])

    # The formula in float64, rounded once to the stream dtype.
    stacked = streams.double().unflatten(-1, (num_streams, hidden))
    written = stacked * retention.double()[:, None] + update.double()[..., None, :] * write.double()[:, None]
    expected_streams = written.flatten(-2).to(torch.bfloat16)
    expected_read = (stacked * weights.double()[:, None]).sum(-2).to(torch.bfloat16)

    def differing(actual: torch.Tensor, expected: torch.Tensor) -> float:
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        return (actual != expected).float().mean().item()

    # FP32 arithmetic reaches another BF16 value than float64 only next to a rounding boundary.
    assert differing(layers.write_streams(streams, update, write, retention), expected_streams) < 1e-3
    assert differing(layers.read_streams(streams, weights), expected_read) < 1e-3
    # The same function as the write chain that compile_hc compiles.
    retention_logit = -torch.logit((1.0 - retention) / 0.1)
    assert torch.equal(
        layers.write_streams(streams, update, write, retention),
        regions.write_chain(streams, update, torch.logit(write / 2.0), retention_logit, 0.1),
    )

    # Gradients of the factors against float64 autograd on the formula.
    # A probe of BF16 values: the gradient that reaches the chain is not rounded.
    probe = torch.randn(2, 16, num_streams * hidden, generator=generator).to(torch.bfloat16).float()
    factors = [value.clone().requires_grad_() for value in (write, retention)]
    (layers.write_streams(streams, update, *factors).float() * probe).sum().backward()
    oracle = [value.double().requires_grad_() for value in (write, retention)]
    formula = stacked * oracle[1][:, None] + update.double()[..., None, :] * oracle[0][:, None]
    (formula.flatten(-2) * probe.double()).sum().backward()
    for factor, reference in zip(factors, oracle, strict=True):
        torch.testing.assert_close(factor.grad.double(), reference.grad, rtol=1e-4, atol=1e-4)


def test_logits_handed_to_a_region_keep_output_hooks_off_the_parameters() -> None:
    """FSDP hooks every module output for the backward pass; the hooks must not collect on the logit parameters."""
    from nemo_automodel.components.models.nemotron_shortcut import layers

    connection = layers.Nemotron4WideResidualConnection(3, 0.1)
    read = layers.Nemotron4WideResidualRead(3)
    calls = 0

    def count(_: torch.Tensor) -> None:
        nonlocal calls
        calls += 1

    for _ in range(3):
        outputs = (*connection(logits=True), read(logits=True))
        for output in outputs:
            output.register_hook(count)
        sum((index + 1.0) * output.sum() for index, output in enumerate(outputs)).backward()
    parameters = (connection.read_logit, connection.write_logit, connection.retention_logit, read.logit)
    assert calls == 12
    assert all(not parameter._backward_hooks for parameter in parameters)
    for index, parameter in enumerate(parameters):
        torch.testing.assert_close(parameter.grad, torch.full((3,), 3 * (index + 1.0)))


def test_input_only_region_returns_the_gradients_of_its_chain() -> None:
    """The region's backward recomputes the chain: gradients equal autograd's, and constants get none."""
    from functools import partial

    from nemo_automodel.components.models.nemotron_shortcut import regions

    generator = torch.Generator().manual_seed(5)
    streams = torch.randn(2, 5, 3 * 8, generator=generator, requires_grad=True)
    update = torch.randn(2, 5, 8, generator=generator)
    logits = [torch.randn(3, generator=generator, requires_grad=True) for _ in range(3)]
    weight = torch.randn(8, generator=generator, requires_grad=True)
    chain = partial(regions.write_read_norm_chain, max_forget=0.1, eps=1e-5)
    inputs = (streams, update, logits[0], logits[1], logits[2], weight)
    cotangents = (torch.randn(2, 5, 24, generator=generator), torch.randn(2, 5, 8, generator=generator))
    differentiable = [tensor for tensor in inputs if tensor.requires_grad]
    expected = torch.autograd.grad(chain(*inputs), differentiable, cotangents)
    outputs = regions.InputOnlyRegion.apply(chain, lambda flags: regions.chain_pullback(chain, flags), *inputs)
    gradients = torch.autograd.grad(outputs, differentiable, cotangents)
    for gradient, expected_gradient in zip(gradients, expected, strict=True):
        torch.testing.assert_close(gradient, expected_gradient)
    # The clamped ReLU² keeps its output: its derivative written in terms of the output equals autograd's,
    # with closed ReLUs, values near the clamp and a row of weight zero.
    hidden = torch.randn(6, 16, generator=generator, dtype=torch.float64) * 3
    hidden[0, :4] = torch.tensor([-1.0, 0.0, 40.0, 1e-3], dtype=torch.float64)
    weights = torch.rand(6, 1, generator=generator, dtype=torch.float64)
    weights[5] = 0.0
    hidden.requires_grad_(True)
    weights.requires_grad_(True)
    cotangent = torch.randn(6, 16, generator=generator, dtype=torch.float64)
    plain = partial(regions.clamped_relu2_chain, clamp_value=2.0)
    routed = partial(regions.routed_clamped_relu2_chain, clamp_value=2.0)
    plain_pullback = partial(regions.clamped_relu2_output_pullback, clamp_value=2.0)
    routed_pullback = partial(regions.routed_clamped_relu2_output_pullback, clamp_value=2.0)
    (got,) = torch.autograd.grad(regions.OutputOnlyRegion.apply(plain, plain_pullback, hidden), hidden, cotangent)
    torch.testing.assert_close(got, torch.autograd.grad(plain(hidden), hidden, cotangent)[0], atol=1e-5, rtol=1e-4)
    got = torch.autograd.grad(
        regions.OutputOnlyRegion.apply(routed, routed_pullback, hidden, weights), (hidden, weights), cotangent
    )
    expected = torch.autograd.grad(routed(hidden, weights), (hidden, weights), cotangent)
    torch.testing.assert_close(got[0][:5], expected[0][:5], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(got[1][:5], expected[1][:5], atol=1e-5, rtol=1e-4)
    assert not got[0][5].any() and not got[1][5].any()
    # Dynamo compiles a bounded number of entries per code object: pullbacks must not share theirs.
    flags = tuple(tensor.requires_grad for tensor in inputs)
    assert regions.chain_pullback(chain, flags).__code__ is not regions.chain_pullback(chain, flags).__code__
