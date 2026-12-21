# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Llama-style dense LLM draft model for EAGLE-3 / EAGLE-3.1 training.

The implementation is config-driven and supports any HuggingFace dense
decoder-only architecture whose layout matches Llama: GQA attention with
optional Q/K/V/O bias (`config.attention_bias`), SwiGLU MLP with optional
bias (`config.mlp_bias`), RMSNorm, and rotary position embeddings parameterized
by `config.rope_theta` / `config.rope_scaling`. This currently covers Llama,
Phi-3, and Qwen3 dense (Phi-3 omits `attention_bias` / `mlp_bias`, which
the attention and MLP layers already read via
`getattr(config, "<field>", False)`; Qwen3 decouples `head_dim` from
`hidden_size / num_attention_heads`, which the attention layer reads via
`getattr(config, "head_dim", ...)`).

Class names and the public `architectures` string remain ``LlamaEagle3*`` for
backward compatibility with already-trained checkpoints and with SGLang's
``LlamaForCausalLMEagle3.load_weights`` (the saved state dict layout is
unchanged):

    model.embed_tokens.weight
    model.fc.weight
    model.layers.0.input_layernorm.weight
    model.layers.0.hidden_norm.weight
    model.layers.0.post_attention_layernorm.weight
    model.layers.0.self_attn.{q,k,v,o}_proj.weight
    model.layers.0.mlp.{gate,up,down}_proj.weight
    model.norm.weight
    lm_head.weight

SGLang merges ``q_proj/k_proj/v_proj`` into a single ``qkv_proj`` and
``gate_proj/up_proj`` into ``gate_up_proj`` via its ``stacked_params_mapping``
at load time, so the un-fused storage above is the canonical on-disk format.

EAGLE-3.1 introduces two optional drafter-side toggles that together address
the "attention drift" failure mode observed when speculation depth grows:

* ``config.fc_norm`` (bool, default False) -- when True, an
  ``nn.ModuleList`` of ``num_aux_hidden_states`` independent RMSNorms (each
  of size ``target_hidden_size``) is applied per chunk before the
  concatenated auxiliary hidden states enter ``model.fc``. The on-disk keys
  are ``model.fc_norm.0.weight``, ``model.fc_norm.1.weight``, ...; the
  module layout matches vLLM's EAGLE-3.1 integration in PR
  https://github.com/vllm-project/vllm/pull/42764 so checkpoints trained
  here load directly into vLLM / SGLang.
* ``config.norm_output`` (bool, default False) -- when True, the existing
  final RMSNorm (``model.norm``) is applied to the per-step hidden state
  returned by ``forward`` so that the next TTT step (and the lm_head)
  consume the post-norm state instead of the raw decoder output. Adds no
  new parameters.

Both flags default to False so EAGLE-3 checkpoints continue to load and
behave identically. Enabling them applies the EAGLE-3.1 drafter toggles to
the Llama-style draft used here; the MLA-backbone Kimi K2.6 draft
(``Eagle3DeepseekV2ForCausalLM`` in ``lightseekorg/kimi-k2.6-eagle3.1-mla``)
is a separate architecture and is not covered by this module.

P-EAGLE (parallel-drafting EAGLE-3) adds one further optional toggle:

* ``config.parallel_drafting`` (bool, default False) -- when True, the draft
  registers a single learnable ``mask_hidden`` placeholder of shape
  ``[1, 1, num_aux_hidden_states * target_hidden_size]`` (the pre-``fc``
  concatenated-aux dimension) and exposes :meth:`LlamaEagle3DraftModel.forward_peagle`,
  a single parallel forward over a flat, COD-subsampled sequence with a
  ``flex_attention`` cross-depth mask (see ``peagle_attention.py`` /
  ``peagle_data.py``). The trainer feeds the ``mask_hidden`` placeholder --
  projected through the same ``project_hidden_states`` path as real aux states --
  at every masked depth (``>= 1``), together with the masked token
  ``config.mask_token_id``, so the draft predicts all ``config.num_depths`` tokens
  in one forward instead of autoregressively. The shape, the on-disk key
  ``mask_hidden``, and the COD config (``num_depths`` / ``down_sample_ratio`` /
  ``mask_token_id``) mirror speculators
  (https://github.com/vllm-project/speculators/pull/480) so the checkpoint loads
  into vLLM's parallel-drafting runtime unchanged. The masked token slot reuses
  ``embed_tokens[config.mask_token_id]``. SGLang does not serve a P-EAGLE head
  today (https://github.com/sgl-project/sglang/issues/23171). The flag only ever
  adds the ``mask_hidden`` key, so EAGLE-3 / EAGLE-3.1 checkpoints round-trip
  unchanged.

EAGLE-4 (``config.architectures == ["LlamaForCausalLMEagle4"]``) keeps the
EAGLE-3.1 layer and adds two config-driven structures, laid out like the
``LlamaForCausalLMEagle4`` drafts served by TokenSpeed and the EAGLE-4 engines:

* a sliding-window draft layer (``layer_types == ["sliding_attention"]`` with
  ``sliding_window`` W): every query sees the last W keys up to itself, its TTT
  chain included, as in the EAGLE-4 serving kernels (see
  ``Eagle3LlamaAttention._block1_window``). The window is read only for an
  EAGLE-4 config, because a draft config cloned from a Qwen-family target
  carries a ``sliding_window`` its EAGLE-3 draft never used.
* a low-rank candidate head (``config.efficient_lm_head_config`` with ``rank``
  r and ``num_candidates`` K): ``efficient_lm_head(efficient_lm_head_down_proj(h))``
  scores the full target vocabulary at rank r, the engine keeps the top K
  tokens and rescores only those with the full ``lm_head``. The factors are
  top-level keys (``efficient_lm_head.weight`` of shape ``[vocab, r]`` and
  ``efficient_lm_head_down_proj.weight`` of shape ``[r, hidden]``) and require
  the full target vocabulary (no ``d2t`` / ``t2d`` compression).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Literal

import torch
import torch.nn as nn
from transformers import PretrainedConfig, PreTrainedModel

from nemo_automodel.components.datasets.llm.packed_sequence import build_block_causal_additive_mask
from nemo_automodel.components.models.common import initialize_rms_norm_module
from nemo_automodel.components.models.llama.rope_utils import (
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
)
from nemo_automodel.components.speculative.eagle.peagle_draft import (
    _PeagleAttentionMixin,
    _PeagleDecoderLayerMixin,
    _PeagleDraftMixin,
    _PeagleVanillaLayerMixin,
)
from nemo_automodel.shared.import_utils import safe_import_from

logger = logging.getLogger(__name__)


_FlashAttentionFn = Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
# flash-attn's low-level kernels: forward returns (out, softmax_lse, S_dmask, rng_state);
# backward writes dq/dk/dv in place and returns softmax_d.
_FlashAttentionForwardFn = Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
_FlashAttentionBackwardFn = Callable[..., torch.Tensor]


def _load_flash_attn_func() -> tuple[
    bool,
    _FlashAttentionFn | None,
    _FlashAttentionFn | None,
    _FlashAttentionForwardFn | None,
    _FlashAttentionBackwardFn | None,
    _FlashAttentionForwardFn | None,
    _FlashAttentionBackwardFn | None,
]:
    """Best-effort load of flash-attn without breaking eager-only users.

    ``safe_import_from`` already handles missing modules and missing symbols, but
    some broken ``flash-attn`` installs fail with lower-level loader errors
    (e.g. ABI / shared-library issues) that should not prevent importing this
    module for the eager path. Returns the public dense/varlen callables plus the
    low-level forward/backward wrappers used by the joint-softmax TTT backward.
    """
    try:
        has_fa, flash_attn_func = safe_import_from("flash_attn", "flash_attn_func")
        has_varlen, flash_attn_varlen_func = safe_import_from("flash_attn", "flash_attn_varlen_func")
        has_wrapped_fwd, wrapped_fwd = safe_import_from(
            "flash_attn.flash_attn_interface", "_wrapped_flash_attn_forward"
        )
        has_wrapped_bwd, wrapped_bwd = safe_import_from(
            "flash_attn.flash_attn_interface", "_wrapped_flash_attn_backward"
        )
        has_wrapped_varlen_fwd, wrapped_varlen_fwd = safe_import_from(
            "flash_attn.flash_attn_interface", "_wrapped_flash_attn_varlen_forward"
        )
        has_wrapped_varlen_bwd, wrapped_varlen_bwd = safe_import_from(
            "flash_attn.flash_attn_interface", "_wrapped_flash_attn_varlen_backward"
        )
    except Exception as exc:  # pragma: no cover - depends on local flash-attn loader failures.
        logger.warning("Failed to import flash_attn.flash_attn_func; FlashAttention-2 path will be disabled: %s", exc)
        return False, None, None, None, None, None, None
    if not (
        has_fa
        and has_varlen
        and has_wrapped_fwd
        and has_wrapped_bwd
        and has_wrapped_varlen_fwd
        and has_wrapped_varlen_bwd
    ):
        return False, None, None, None, None, None, None
    return (
        True,
        flash_attn_func,
        flash_attn_varlen_func,
        wrapped_fwd,
        wrapped_bwd,
        wrapped_varlen_fwd,
        wrapped_varlen_bwd,
    )


(
    _HAS_FA,
    _flash_attn_func,
    _flash_attn_varlen_func,
    _wrapped_flash_attn_forward,
    _wrapped_flash_attn_backward,
    _wrapped_flash_attn_varlen_forward,
    _wrapped_flash_attn_varlen_backward,
) = _load_flash_attn_func()

_SUPPORTED_ATTN_IMPLEMENTATIONS = ("eager", "flash_attention_2")
_MAX_FA2_HEAD_DIM = 256


def validate_draft_attn_implementation(
    draft_attn_implementation: str | None,
    *,
    draft_cls: type[PreTrainedModel] | None = None,
    head_dim: int | None = None,
    has_parallel_reconsideration: bool = False,
) -> str:
    """Validate and normalize ``draft_attn_implementation`` (``None`` -> ``'eager'``)."""
    attn_impl = "eager" if draft_attn_implementation is None else draft_attn_implementation
    if attn_impl not in _SUPPORTED_ATTN_IMPLEMENTATIONS:
        raise ValueError(
            f"Unsupported draft_attn_implementation={attn_impl!r}; expected one of {_SUPPORTED_ATTN_IMPLEMENTATIONS}."
        )
    if attn_impl == "eager":
        return attn_impl
    if has_parallel_reconsideration:
        raise ValueError(
            f"Parallel Reconsideration requires eager draft attention, got draft_attn_implementation={attn_impl!r}."
        )
    # _patch_legacy_flash_attn_flag replaces PreTrainedModel._supports_flash_attn with a
    # property descriptor, so reading it on an un-overridden class returns that truthy
    # property object rather than False; require literal True.
    if draft_cls is not None and draft_cls._supports_flash_attn is not True:
        raise ValueError(
            f"{draft_cls.__name__} only supports eager draft attention, got draft_attn_implementation={attn_impl!r}."
        )
    if head_dim is not None and head_dim > _MAX_FA2_HEAD_DIM:
        raise ValueError(
            f"draft_attn_implementation='flash_attention_2' requires head_dim <= {_MAX_FA2_HEAD_DIM}, "
            f"got head_dim={head_dim}."
        )
    if not _HAS_FA:
        raise ImportError(
            "draft_attn_implementation='flash_attention_2' requires 'flash-attn' (>= 2.7.0) to be installed."
        )
    return attn_impl


def _pad_head_dim_to_8(x: torch.Tensor) -> torch.Tensor:
    rem = x.size(-1) % 8
    return x if rem == 0 else torch.nn.functional.pad(x, (0, 8 - rem))


def _merge_flash_and_diagonal_blocks(
    out_fa: torch.Tensor,
    lse_fa_bth: torch.Tensor,
    q_fa: torch.Tensor,
    later_k_fa: torch.Tensor,
    later_v_fa: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge causal Block-1 FlashAttention output ``[B, T, H, D]`` with diagonal TTT keys/values in FP32."""
    diag_f32 = torch.einsum("bthd,sbthd->bths", q_fa.float(), later_k_fa.float()) * scale
    diag_lse = torch.logsumexp(diag_f32, dim=-1)
    lse_full = torch.logaddexp(lse_fa_bth, diag_lse)

    w1 = torch.exp(lse_fa_bth - lse_full)
    w2 = torch.exp(diag_f32 - lse_full.unsqueeze(-1))
    merged_out = (out_fa.float() * w1.unsqueeze(-1) + torch.einsum("bths,sbthd->bthd", w2, later_v_fa.float())).to(
        q_fa.dtype
    )
    return merged_out, lse_full


class _FlashEagleMergedAttention(torch.autograd.Function):
    """Joint-softmax FlashAttention-2 Block 1 + TTT diagonal merge with exact backward.

    ``flash_attn_func`` and ``flash_attn_varlen_func`` ignore gradients with respect
    to ``softmax_lse``. When cached TTT diagonal keys (``step_idx >= 1``) participate
    in the joint softmax, passing the merged output and merged log-sum-exp into the
    low-level FlashAttention backward produces the exact Block-1 ``q``/``k0``/``v0``
    gradients (same identity used by ``ring_attention`` and ``ulysses_attention``).

    Layout: ``q_fa``/``k0_fa``/``v0_fa`` are FlashAttention-style ``[B, T, H, D]`` (fp16/bf16, CUDA);
    ``later_k_fa``/``later_v_fa`` stack the cached TTT steps as ``[S, B, T, H, D]``. With ``cu_seqlens``
    (``[num_docs + 1]`` cumulative document offsets over the flattened ``B * T`` tokens) the block runs
    packed and ``max_seqlen`` is the longest document. Returns ``[B, T, H, D]`` in ``q_fa``'s dtype.
    """

    @staticmethod
    def forward(
        ctx,
        q_fa: torch.Tensor,
        k0_fa: torch.Tensor,
        v0_fa: torch.Tensor,
        later_k_fa: torch.Tensor,
        later_v_fa: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        max_seqlen: int | None,
        scale: float,
        window_size: tuple[int, int],
    ) -> torch.Tensor:
        """Compute merged Block-1 + diagonal output ``[B, T, H, D]`` from ``[B, T, H, D]`` and ``[S, B, T, H, D]`` inputs."""
        batch_size, seq_len, num_heads, head_dim = q_fa.shape
        q_pad, k0_pad, v0_pad = (_pad_head_dim_to_8(t) for t in (q_fa, k0_fa, v0_fa))
        padded_dim = q_pad.size(-1)

        if cu_seqlens is None:
            out_pad, lse_fa, _, rng_state = _wrapped_flash_attn_forward(
                q_pad,
                k0_pad,
                v0_pad,
                0.0,
                scale,
                causal=True,
                window_size_left=window_size[0],
                window_size_right=window_size[1],
                softcap=0.0,
                alibi_slopes=None,
                return_softmax=False,
            )
            out_fa = out_pad[..., :head_dim]
            lse_fa_bth = lse_fa.transpose(1, 2).float()
        else:
            if _wrapped_flash_attn_varlen_forward is None or _wrapped_flash_attn_varlen_backward is None:
                raise ImportError(
                    "Eagle3LlamaAttention: packed FlashAttention-2 requires "
                    "flash_attn.flash_attn_interface._wrapped_flash_attn_varlen_forward/_backward."
                )
            total_tokens = batch_size * seq_len
            out_flat_pad, lse_flat, _, rng_state = _wrapped_flash_attn_varlen_forward(
                q_pad.reshape(total_tokens, num_heads, padded_dim),
                k0_pad.reshape(total_tokens, num_heads, padded_dim),
                v0_pad.reshape(total_tokens, num_heads, padded_dim),
                cu_seqlens,
                cu_seqlens,
                int(max_seqlen),
                int(max_seqlen),
                0.0,
                scale,
                causal=True,
                window_size_left=window_size[0],
                window_size_right=window_size[1],
                softcap=0.0,
                alibi_slopes=None,
                return_softmax=False,
                block_table=None,
            )
            if lse_flat.shape != (num_heads, total_tokens):
                raise RuntimeError(
                    f"Unexpected varlen softmax_lse shape {tuple(lse_flat.shape)}; "
                    f"expected {(num_heads, total_tokens)}. Verify the installed flash-attn version."
                )
            out_fa = out_flat_pad[..., :head_dim].reshape(batch_size, seq_len, num_heads, head_dim)
            lse_fa_bth = lse_flat.transpose(0, 1).reshape(batch_size, seq_len, num_heads).float()

        merged_out, lse_full = _merge_flash_and_diagonal_blocks(out_fa, lse_fa_bth, q_fa, later_k_fa, later_v_fa, scale)

        if cu_seqlens is None:
            ctx.save_for_backward(q_fa, k0_fa, v0_fa, later_k_fa, later_v_fa, merged_out, lse_full, rng_state)
        else:
            ctx.save_for_backward(
                q_fa, k0_fa, v0_fa, later_k_fa, later_v_fa, merged_out, lse_full, rng_state, cu_seqlens
            )
        ctx.has_varlen = cu_seqlens is not None
        ctx.max_seqlen = max_seqlen
        ctx.scale = scale
        ctx.window_size = window_size
        ctx.deterministic = torch.are_deterministic_algorithms_enabled()
        return merged_out

    @staticmethod
    def backward(
        ctx, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None, None, None, None]:
        """Propagate ``grad_out`` ``[B, T, H, D]`` to ``(dq, dk0, dv0)`` ``[B, T, H, D]`` and ``(d_later_k, d_later_v)`` ``[S, B, T, H, D]``."""
        if ctx.has_varlen:
            q_fa, k0_fa, v0_fa, later_k_fa, later_v_fa, merged_out, lse_full, rng_state, cu_seqlens = ctx.saved_tensors
        else:
            q_fa, k0_fa, v0_fa, later_k_fa, later_v_fa, merged_out, lse_full, rng_state = ctx.saved_tensors
            cu_seqlens = None

        batch_size, seq_len, num_heads, head_dim = q_fa.shape
        grad_out = grad_out.contiguous()
        dout_pad, q_pad, k0_pad, v0_pad, out_pad = (
            _pad_head_dim_to_8(t) for t in (grad_out, q_fa, k0_fa, v0_fa, merged_out)
        )
        padded_dim = q_pad.size(-1)
        dq_pad = torch.empty_like(q_pad)
        dk0_pad = torch.empty_like(k0_pad)
        dv0_pad = torch.empty_like(v0_pad)

        if not ctx.has_varlen:
            lse_bht = lse_full.transpose(1, 2).contiguous()
            _wrapped_flash_attn_backward(
                dout_pad,
                q_pad,
                k0_pad,
                v0_pad,
                out_pad,
                lse_bht,
                dq_pad,
                dk0_pad,
                dv0_pad,
                0.0,
                ctx.scale,
                True,
                ctx.window_size[0],
                ctx.window_size[1],
                0.0,
                None,
                ctx.deterministic,
                rng_state=rng_state,
            )
            dq_fa = dq_pad[..., :head_dim]
            dk0 = dk0_pad[..., :head_dim]
            dv0 = dv0_pad[..., :head_dim]
        else:
            total_tokens = batch_size * seq_len
            lse_ht = lse_full.reshape(total_tokens, num_heads).transpose(0, 1).contiguous()
            dq_flat = dq_pad.reshape(total_tokens, num_heads, padded_dim)
            dk0_flat = dk0_pad.reshape(total_tokens, num_heads, padded_dim)
            dv0_flat = dv0_pad.reshape(total_tokens, num_heads, padded_dim)
            _wrapped_flash_attn_varlen_backward(
                dout_pad.reshape(total_tokens, num_heads, padded_dim),
                q_pad.reshape(total_tokens, num_heads, padded_dim),
                k0_pad.reshape(total_tokens, num_heads, padded_dim),
                v0_pad.reshape(total_tokens, num_heads, padded_dim),
                out_pad.reshape(total_tokens, num_heads, padded_dim),
                lse_ht,
                dq_flat,
                dk0_flat,
                dv0_flat,
                cu_seqlens,
                cu_seqlens,
                int(ctx.max_seqlen),
                int(ctx.max_seqlen),
                0.0,
                ctx.scale,
                True,
                ctx.window_size[0],
                ctx.window_size[1],
                0.0,
                None,
                ctx.deterministic,
                rng_state=rng_state,
            )
            dq_fa = dq_flat[..., :head_dim].reshape(batch_size, seq_len, num_heads, head_dim)
            dk0 = dk0_flat[..., :head_dim].reshape(batch_size, seq_len, num_heads, head_dim)
            dv0 = dv0_flat[..., :head_dim].reshape(batch_size, seq_len, num_heads, head_dim)

        q_f = q_fa.float()
        later_k_f = later_k_fa.float()
        later_v_f = later_v_fa.float()
        grad_out_f = grad_out.float()
        diag_f32 = torch.einsum("bthd,sbthd->bths", q_f, later_k_f) * ctx.scale
        w2 = torch.exp(diag_f32 - lse_full.unsqueeze(-1))

        dot_out = (grad_out_f * merged_out.float()).sum(dim=-1, keepdim=True)
        d_diag = w2 * (torch.einsum("bthd,sbthd->bths", grad_out_f, later_v_f) - dot_out) * ctx.scale
        dq = (dq_fa.float() + torch.einsum("bths,sbthd->bthd", d_diag, later_k_f)).to(q_fa.dtype)
        d_later_k = torch.einsum("bths,bthd->sbthd", d_diag, q_f).to(later_k_fa.dtype)
        d_later_v = torch.einsum("bths,bthd->sbthd", w2, grad_out_f).to(later_v_fa.dtype)
        return dq, dk0, dv0, d_later_k, d_later_v, None, None, None, None


# ``architectures`` entry of an EAGLE-4 draft; the serving engines register the
# draft class under this name.
EAGLE4_ARCHITECTURE = "LlamaForCausalLMEagle4"
# Rows of the ``[vocab, hidden]`` lm_head processed at a time by the candidate-head SVD init.
_SVD_CHUNK_ROWS = 32768


def _draft_sliding_window(config: PretrainedConfig) -> int | None:
    """Return the EAGLE-4 draft layer's context window W, or None for full attention.

    ``layer_types`` decides when present (``["sliding_attention"]``), otherwise
    ``use_sliding_window``. Non-EAGLE-4 configs always use full attention (see
    the module docstring).
    """
    if EAGLE4_ARCHITECTURE not in (getattr(config, "architectures", None) or ()):
        return None
    layer_types = getattr(config, "layer_types", None)
    if layer_types is not None:
        enabled = "sliding_attention" in layer_types
    else:
        enabled = bool(getattr(config, "use_sliding_window", False))
    if not enabled:
        return None
    window = getattr(config, "sliding_window", None)
    if not isinstance(window, int) or isinstance(window, bool) or window <= 0:
        raise ValueError(f"EAGLE-4 draft enables a sliding window but sliding_window={window!r}.")
    return window


def _apply_sliding_window(causal_mask: torch.Tensor, sliding_window: int) -> torch.Tensor:
    """Mask the keys that lie ``sliding_window`` or more positions behind each query.

    The masked entries are set to ``finfo(dtype).min`` (finite), so a padding
    query whose whole window is padding still yields a finite softmax.

    Args:
        causal_mask: Tensor of shape ``[batch, 1, sequence, sequence]``, the
            additive (query, key) mask of Block 1 (``0`` = attend).
        sliding_window: Number of context keys a query sees, itself included.

    Returns:
        A new tensor of shape ``[batch, 1, sequence, sequence]``; ``causal_mask``
        is not modified.
    """
    positions = torch.arange(causal_mask.shape[-1], device=causal_mask.device)
    too_old = positions.view(1, -1) <= positions.view(-1, 1) - sliding_window  # [query, key]
    return causal_mask.masked_fill(too_old, torch.finfo(causal_mask.dtype).min)


def _build_causal_mask(
    attention_mask: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build a standard causal + padding mask for SDPA/eager attention."""
    batch_size, seq_len = attention_mask.shape
    causal = torch.full((seq_len, seq_len), torch.finfo(dtype).min, device=attention_mask.device, dtype=dtype)
    causal = torch.triu(causal, diagonal=1)
    causal = causal.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, seq_len, seq_len)

    expanded = (1.0 - attention_mask[:, None, None, :].to(dtype)) * torch.finfo(dtype).min
    return causal + expanded


def _is_right_padded_attention_mask(attention_mask: torch.Tensor) -> bool:
    """Return True when each row is a contiguous valid-prefix followed by padding."""
    mask_bool = attention_mask.to(dtype=torch.bool)
    return not bool((mask_bool[:, 1:] & ~mask_bool[:, :-1]).any())


def _seq_lens_to_cu_seqlens(seq_lens: torch.Tensor, seq_length: int) -> tuple[torch.Tensor, int]:
    """Build FlashAttention varlen ``cu_seqlens`` (int32) from packed ``seq_lens``.

    Documents are flattened row-major to match the varlen attention's
    ``reshape(B*T, ...)`` token order. Returns ``(cu_seqlens, max_seqlen)``.
    """
    doc_lens = seq_lens[seq_lens > 0]
    cu_seqlens = torch.zeros(doc_lens.numel() + 1, dtype=torch.int32, device=seq_lens.device)
    cu_seqlens[1:] = torch.cumsum(doc_lens, dim=0).to(torch.int32)
    expected_total = seq_lens.shape[0] * seq_length
    if int(cu_seqlens[-1].item()) != expected_total:
        raise ValueError(
            f"Packed seq_lens sum to {int(cu_seqlens[-1].item())} but expected B*T={expected_total}; "
            "each row's document lengths (with trailing padding folded into the last document) "
            "must sum to the packed sequence length."
        )
    # ``doc_lens`` is non-empty here: an all-zero ``seq_lens`` would sum to 0,
    # which the ``expected_total`` check above already rejects.
    max_seqlen = int(doc_lens.max().item())
    return cu_seqlens, max_seqlen


class Eagle3LlamaAttention(_PeagleAttentionMixin, nn.Module):
    """EAGLE-3 draft attention over ``[input_emb, hidden]`` 2H features.

    Driven through a shared ``cache_hidden = [K_list, V_list]`` pair. At
    step ``k`` (0-indexed), with ``K_list`` and ``V_list`` already holding
    entries from steps ``0..k-1``:

    1. ``step_idx = len(K_list)`` (equal to ``k``) gives the rotary phase
       shift, so the draft's ``K_k`` encodes "this is ``k`` tokens into
       the future". The shifted ``cos`` / ``sin`` are computed from
       ``position_ids + step_idx``.
    2. The freshly projected K, V (after GQA expansion) are appended to
       the cache lists in place.
    3. The attention output is the EAGLE-3 mixed pattern:

       ``attn_weights = [ Q @ K_0^T / sqrt(d) + mask ]  ||  diag_1  ||  ...  ||  diag_k``

       where ``diag_i[t] = (Q_t * K_i_t).sum(-1) / sqrt(d)``. The softmax
       is taken over the full extended column axis of length ``T + k``.
       Output is

       ``out = attn_probs[..., :T] @ V_0  +  sum_{i=1..k} attn_probs[..., T+i-1, None] * V_i``.

       In English: Q at position ``t`` attends to all K_0 positions (the
       regular ``T x T`` causal block), and additionally to the *same*
       position ``t`` in each previous draft step ``i >= 1``.
       Implementation-wise we replace SpecForge ``llama3_eagle.py``'s
       two ``O(k^2)`` ``cat`` / ``add`` Python loops with single
       vectorized ``einsum`` calls.

    ``cache_hidden`` is mutated in place; callers are responsible for
    re-initializing it to ``[[], []]`` at the start of each training
    batch.
    """

    def __init__(self, config: PretrainedConfig, fuse_input: bool = True):
        super().__init__()
        self.config = config
        # ``fuse_input`` toggles the q/k/v input width. The EAGLE-3 first layer
        # consumes the concatenated ``[embed, hidden]`` (2H); P-EAGLE's deeper
        # layers (layer_id >= 1) are vanilla Llama layers on plain hidden (H).
        self.fuse_input = fuse_input
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5

        # Transformers moves ``attn_implementation`` into ``_attn_implementation``
        # in ``__post_init__``, so the draft reads ``draft_attn_implementation``.
        self.attn_implementation = validate_draft_attn_implementation(
            getattr(config, "draft_attn_implementation", None),
            draft_cls=LlamaEagle3DraftModel,
            head_dim=self.head_dim,
        )

        in_features = config.hidden_size * 2 if fuse_input else config.hidden_size
        self.q_proj = nn.Linear(
            in_features, self.num_heads * self.head_dim, bias=getattr(config, "attention_bias", False)
        )
        self.k_proj = nn.Linear(
            in_features, self.num_key_value_heads * self.head_dim, bias=getattr(config, "attention_bias", False)
        )
        self.v_proj = nn.Linear(
            in_features, self.num_key_value_heads * self.head_dim, bias=getattr(config, "attention_bias", False)
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=getattr(config, "attention_bias", False)
        )
        self.rotary_emb = LlamaRotaryEmbedding(config)
        # EAGLE-4 sliding window W (None = full causal attention); each TTT step
        # applies its share of it to Block 1 (see _block1_window).
        self.sliding_window = _draft_sliding_window(config)
        # Set by attach_eagle3_cp_attention when the draft runs under context
        # parallelism: the sequence is sharded across this cp group and the mixed
        # causal/TTT-diagonal attention runs distributed. None otherwise.
        self._cp_group = None
        # CP compute mode: "ring" (default, hand-written causal ring) or "ulysses"
        # (all-to-all sequence<->head redistribution; composes with sequence packing).
        self._cp_mode = None
        # When True the cp ring uses the load-balanced zig-zag layout (inputs must
        # be sharded in zig-zag order); False uses the contiguous ring. Ring only.
        self._cp_zigzag = False

    def _project_qkv(self, combined_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = combined_states.shape
        q = self.q_proj(combined_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = (
            self.k_proj(combined_states)
            .view(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(combined_states)
            .view(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )
        return q, k, v

    def _repeat_kv(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.num_key_value_groups > 1:
            k = k.repeat_interleave(self.num_key_value_groups, dim=1)
            v = v.repeat_interleave(self.num_key_value_groups, dim=1)
        return k, v

    def forward(
        self,
        combined_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        cache_hidden: list[list[torch.Tensor]],
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        *,
        position_offset: int | None = None,
    ) -> torch.Tensor:
        """Project an EAGLE step and attend over its causal and diagonal blocks.

        Args:
            combined_states: Tensor of shape [batch, sequence, projection_input].
            attention_mask: Additive Block-1 mask of shape [batch, 1, sequence, sequence].
            position_ids: RoPE indices of shape [batch, sequence].
            cache_hidden: Key and value lists of prior [batch, heads, sequence, head_dim]
                blocks. Flash/CP blocks use [batch, sequence, heads, head_dim].
                This call appends the new block.
            cu_seqlens: Cumulative packed offsets of shape [num_documents + 1].
            max_seqlen: Longest packed document.
            position_offset: RoPE offset. Defaults to the prior cache length for TTT.

        Returns:
            Attention output of shape [batch, sequence, hidden].
        """
        batch_size, seq_len, _ = combined_states.shape
        q, k, v = self._project_qkv(combined_states)

        # ``step_idx`` is the cache length BEFORE this step's append; it
        # equals the 0-indexed TTT step number and doubles as the rotary
        # phase shift. After the append below the cache holds
        # ``step_idx + 1`` entries (indices ``0..step_idx``). On the first
        # call ``cache_hidden = [[], []]`` so ``step_idx = 0`` and the
        # diagonal-extension blocks below collapse to a plain causal
        # attention, equivalent to the non-cached path.
        cache_k, cache_v = cache_hidden
        step_idx = len(cache_k)

        cos, sin = self.rotary_emb(
            combined_states, position_ids + (step_idx if position_offset is None else position_offset)
        )
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k, v = self._repeat_kv(k, v)
        if self._cp_group is not None:
            # Under CP the ring is the cache's only consumer, and it wants
            # FlashAttention ``[B, T, H, D]`` blocks in the compute dtype (RoPE
            # upcast q/k to fp32). Convert this step's block once here instead of
            # re-converting every cached block on every TTT step, which would copy
            # the cache O(ttt_steps^2) times across the recurrence.
            dt = self.o_proj.weight.dtype
            cache_k.append(k.transpose(1, 2).contiguous().to(dt))
            cache_v.append(v.transpose(1, 2).contiguous().to(dt))
        else:
            cache_k.append(k)
            cache_v.append(v)

        if self._cp_group is not None:
            if self._cp_mode == "ulysses":
                attn_output = self._cp_ulysses_attention_forward(
                    q, cache_k, cache_v, batch_size, seq_len, cu_seqlens, max_seqlen
                )
            else:
                attn_output = self._cp_ring_attention_forward(q, cache_k, cache_v, batch_size, seq_len)
        elif self.attn_implementation == "flash_attention_2":
            attn_output = self._flash_attention_forward(
                q, cache_k, cache_v, step_idx, batch_size, seq_len, cu_seqlens, max_seqlen
            )
        else:
            attn_output = self._eager_attention_forward(
                q, cache_k, cache_v, attention_mask, step_idx, batch_size, seq_len
            )
        return self.o_proj(attn_output)

    def _cp_ring_attention_forward(
        self,
        q: torch.Tensor,
        cache_k: list[torch.Tensor],
        cache_v: list[torch.Tensor],
        batch_size: int,
        seq_len: int,
    ) -> torch.Tensor:
        """Context-parallel counterpart of ``_eager_attention_forward``.

        The sequence is sharded across ``self._cp_group``; block-0 (``Q @ K_0^T``,
        causal over the full sequence) runs as a ring while the per-position TTT
        diagonals stay local. ``q`` arrives as ``[B, H, T_local, D]``; the cache
        blocks are already in the ring's FlashAttention ``[B, T_local, H, D]``
        layout and compute dtype (converted once at append time), so only ``q`` --
        fresh each TTT step -- is converted here.
        """
        from nemo_automodel.components.speculative.eagle.ring_attention import (
            cached_ring_attention,
            cached_zigzag_ring_attention,
        )

        qf = q.transpose(1, 2).contiguous().to(self.o_proj.weight.dtype)
        ring = cached_zigzag_ring_attention if self._cp_zigzag else cached_ring_attention
        out = ring(qf, cache_k, cache_v, self._cp_group, self.scaling)  # [B, T, H, D]
        return out.reshape(batch_size, seq_len, -1)

    def _eager_attention_forward(
        self,
        q: torch.Tensor,
        cache_k: list[torch.Tensor],
        cache_v: list[torch.Tensor],
        attention_mask: torch.Tensor,
        step_idx: int,
        batch_size: int,
        seq_len: int,
    ) -> torch.Tensor:
        """Eager EAGLE-3 attention: Block 1 against ``K_0`` plus the TTT diagonals.

        Args:
            q: Tensor of shape ``[batch, heads, sequence, head_dim]``, this step's queries.
            cache_k: Per-TTT-step keys, each a tensor of shape ``[batch, heads, sequence, head_dim]``.
            cache_v: Per-TTT-step values, same layout as ``cache_k``.
            attention_mask: Tensor of shape ``[batch, 1, sequence, sequence]``, the
                additive (query, key) Block-1 mask; this step's EAGLE-4 window
                (``_block1_window``) is applied on top of it here.
            step_idx: Number of cached steps before this one.
            batch_size: Batch size.
            seq_len: Sequence length.

        Returns:
            Tensor of shape ``[batch, sequence, heads * head_dim]``.
        """
        window = self._block1_window(step_idx)
        if window is not None:
            attention_mask = _apply_sliding_window(attention_mask, window)
        # Block 1: full T x T causal attention against the step-0 keys.
        k0, v0 = cache_k[0], cache_v[0]
        attn_weights = torch.matmul(q, k0.transpose(-2, -1)) * self.scaling
        attn_weights = attn_weights + attention_mask  # [B, 1, T, T] additive mask

        # Block 2: diagonal extensions for cached later steps ``i = 1..step_idx``.
        # Each contributes one column ``(Q_t * K_i_t).sum(-1) / sqrt(d)``,
        # i.e. Q at position ``t`` attends only to position ``t`` of
        # ``K_i``. Replaces SpecForge's ``O(k^2)`` cat-in-loop with a
        # single ``einsum`` + single ``cat``.
        if step_idx >= 1:
            later_k = torch.stack(cache_k[1:], dim=0)  # [step_idx, B, H, T, D]
            diag = torch.einsum("bhtd,sbhtd->bhts", q, later_k) * self.scaling
            attn_weights = torch.cat((attn_weights, diag), dim=-1)

        # Block 3: softmax over the extended ``T + step_idx`` key axis.
        attn_probs = torch.softmax(attn_weights.float(), dim=-1).to(q.dtype)

        # Block 4: output =
        #   ``attn_probs[..., :T] @ V_0``  (regular T x T block)
        # + ``sum_{i=1..step_idx} attn_probs[..., T+i-1, None] * V_i``
        # Same fusion as Block 2 -- one ``einsum`` instead of an O(k^2)
        # accumulator loop.
        attn_output = torch.matmul(attn_probs[..., :seq_len], v0)
        if step_idx >= 1:
            later_v = torch.stack(cache_v[1:], dim=0)  # [step_idx, B, H, T, D]
            diag_probs = attn_probs[..., seq_len:]  # [B, H, T, step_idx]
            attn_output = attn_output + torch.einsum("bhts,sbhtd->bhtd", diag_probs, later_v)

        return attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)

    def _flash_attention_forward(
        self,
        q: torch.Tensor,
        cache_k: list[torch.Tensor],
        cache_v: list[torch.Tensor],
        step_idx: int,
        batch_size: int,
        seq_len: int,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
    ) -> torch.Tensor:
        """EAGLE-3 attention via FlashAttention-2 for the T x T causal block.

        FA2 covers Block 1 (causal attention against ``K_0``) and returns its
        log-sum-exp. The diagonal Block 2 (cached steps ``i >= 1``) is computed
        eagerly and merged via the log-space identity
        ``lse_full = logaddexp(lse_fa, logsumexp(diag))``: the FA output is scaled
        by ``exp(lse_fa - lse_full)`` and each diagonal by ``exp(diag - lse_full)``.

        With ``cu_seqlens`` (packing), Block 1 uses ``flash_attn_varlen_func`` for
        document-level causal attention; the position-wise Block 2 is unchanged.
        This step's EAGLE-4 window w (``_block1_window``) limits Block 1 to the
        last w keys (FlashAttention ``window_size=(w - 1, 0)``).
        """
        # FA2 expects (B, T, H, D); eager cache is (B, H, T, D).
        k0, v0 = cache_k[0], cache_v[0]
        q_fa = q.transpose(1, 2).contiguous()
        k0_fa = k0.transpose(1, 2).contiguous()
        v0_fa = v0.transpose(1, 2).contiguous()
        window = self._block1_window(step_idx)
        window_size = (-1, -1) if window is None else (window - 1, 0)
        if (
            step_idx >= 1
            and q_fa.is_cuda
            and torch.is_grad_enabled()
            and any(t.requires_grad for t in (q, k0, v0, *cache_k[1:], *cache_v[1:]))
        ):
            if _wrapped_flash_attn_forward is None or _wrapped_flash_attn_backward is None:
                raise ImportError(
                    "Eagle3LlamaAttention: multi-step FlashAttention-2 backward requires "
                    "flash_attn.flash_attn_interface._wrapped_flash_attn_forward/_backward."
                )
            later_k_fa = torch.stack([ck.transpose(1, 2).contiguous() for ck in cache_k[1:]], dim=0)
            later_v_fa = torch.stack([cv.transpose(1, 2).contiguous() for cv in cache_v[1:]], dim=0)
            merged_out = _FlashEagleMergedAttention.apply(
                q_fa, k0_fa, v0_fa, later_k_fa, later_v_fa, cu_seqlens, max_seqlen, self.scaling, window_size
            )
            return merged_out.reshape(batch_size, seq_len, -1)
        if cu_seqlens is not None:
            out_fa, lse_fa_bth = self._flash_block1_varlen(
                q_fa, k0_fa, v0_fa, cu_seqlens, max_seqlen, batch_size, seq_len, window_size
            )
        else:
            # ``softmax_lse`` is fp32 with shape (B, H, T): the log-sum-exp of the
            # SCALED Block-1 logits (the FA kernel folds in ``softmax_scale``).
            out_fa, lse_fa, _ = _flash_attn_func(
                q_fa,
                k0_fa,
                v0_fa,
                softmax_scale=self.scaling,
                causal=True,
                window_size=window_size,
                return_attn_probs=True,
            )
            lse_fa_bth = lse_fa.transpose(1, 2).float()

        if step_idx >= 1:
            later_k_fa = torch.stack([ck.transpose(1, 2).contiguous() for ck in cache_k[1:]], dim=0)
            later_v_fa = torch.stack([cv.transpose(1, 2).contiguous() for cv in cache_v[1:]], dim=0)
            out_fa, _ = _merge_flash_and_diagonal_blocks(out_fa, lse_fa_bth, q_fa, later_k_fa, later_v_fa, self.scaling)

        return out_fa.contiguous().view(batch_size, seq_len, -1)

    def _flash_block1_varlen(
        self,
        q_fa: torch.Tensor,
        k0_fa: torch.Tensor,
        v0_fa: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        batch_size: int,
        seq_len: int,
        window_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Document-level causal Block 1 via ``flash_attn_varlen_func``.

        Flattens ``(B, T, H, D)`` to varlen ``(total_tokens, H, D)`` and reshapes
        outputs back to ``[B, T, H, D]`` and FP32 ``[B, T, H]`` for the merge.
        Note varlen ``softmax_lse`` is ``[H, total_tokens]`` (head-major), unlike
        the dense ``[B, H, T]`` -- hence the explicit reshape + shape check.
        ``window_size`` is FlashAttention's ``(left, right)`` Block-1 window.
        """
        if _flash_attn_varlen_func is None:
            raise ImportError(
                "Eagle3LlamaAttention: packed FlashAttention-2 requires flash_attn.flash_attn_varlen_func."
            )
        num_heads, head_dim = q_fa.shape[2], q_fa.shape[3]
        total_tokens = batch_size * seq_len
        q_flat = q_fa.reshape(total_tokens, num_heads, head_dim)
        k0_flat = k0_fa.reshape(total_tokens, num_heads, head_dim)
        v0_flat = v0_fa.reshape(total_tokens, num_heads, head_dim)
        out_flat, lse_flat, _ = _flash_attn_varlen_func(
            q_flat,
            k0_flat,
            v0_flat,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=self.scaling,
            causal=True,
            window_size=window_size,
            return_attn_probs=True,
        )
        out_fa = out_flat.reshape(batch_size, seq_len, num_heads, head_dim)
        if lse_flat.shape != (num_heads, total_tokens):
            raise RuntimeError(
                f"Unexpected varlen softmax_lse shape {tuple(lse_flat.shape)}; "
                f"expected {(num_heads, total_tokens)}. Verify the installed flash-attn version."
            )
        lse_fa_bth = lse_flat.transpose(0, 1).reshape(batch_size, seq_len, num_heads).float()
        return out_fa, lse_fa_bth

    def _block1_window(self, step_idx: int) -> int | None:
        """Context keys Block 1 exposes to each query at TTT depth ``step_idx`` (None = unbounded).

        The EAGLE-4 serving kernels give every query the last ``sliding_window``
        keys up to itself. The depth-``step_idx`` query of row ``t`` stands at
        position ``t + step_idx`` and ``step_idx`` of those keys are its own
        chain (Block 2), leaving ``sliding_window - step_idx`` context keys.
        """
        if self.sliding_window is None:
            return None
        window = self.sliding_window - step_idx
        if window < 1:
            raise ValueError(
                f"EAGLE-4 sliding_window={self.sliding_window} leaves no context key at TTT depth {step_idx}; "
                "the window must be at least ttt_steps."
            )
        return window

    def _cp_ulysses_attention_forward(
        self,
        q: torch.Tensor,
        cache_k: list[torch.Tensor],
        cache_v: list[torch.Tensor],
        batch_size: int,
        seq_len: int,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
    ) -> torch.Tensor:
        """Context-parallel EAGLE-3 attention via Ulysses (all-to-all) instead of the ring.

        The sequence is sharded across ``self._cp_group``. Block-0 (``Q @ K_0^T``,
        causal over the full sequence) is all-to-all'd so each rank holds the *full*
        sequence for a subset of the heads, runs one dense or packed ``varlen``
        FlashAttention, and is all-to-all'd back; the per-position TTT diagonals
        (blocks ``i >= 1``) stay shard-local and merge into block-0 via the
        online-softmax identity. Unlike the ring, ``cu_seqlens`` carries straight
        through, so it composes with sequence packing (``cu_seqlens`` must then be
        the GLOBAL, un-sharded document boundaries). See
        :func:`~nemo_automodel.components.speculative.eagle.ulysses_attention.cached_ulysses_attention`.

        Args:
            q: This step's query, ``[batch, heads, seq_local, head_dim]`` (the
                sequence is CP-sharded, so ``seq_local = seq_global / cp``).
            cache_k: Per-TTT-step keys; ``cache_k[0]`` is the step-0 sequence key and
                ``cache_k[i>=1]`` the diagonal steps, each already in FlashAttention
                ``[batch, seq_local, heads, head_dim]`` layout and compute dtype.
            cache_v: Per-TTT-step values, same layout as ``cache_k``.
            batch_size: Batch size ``batch``.
            seq_len: Local sequence length ``seq_local``.
            cu_seqlens: GLOBAL (un-sharded) packed-document boundaries
                ``[num_docs + 1]`` (int32), or ``None`` for a single causal stream.
            max_seqlen: Longest document length for the packed path.

        Returns:
            Attention output ``[batch, seq_local, heads * head_dim]`` in the draft's
            compute dtype, ready for ``o_proj``.
        """
        from nemo_automodel.components.speculative.eagle.ulysses_attention import cached_ulysses_attention

        dt = self.o_proj.weight.dtype
        q_fa = q.transpose(1, 2).contiguous().to(dt)  # [B, H, T_local, D] -> [B, T_local, H, D]
        out = cached_ulysses_attention(q_fa, cache_k, cache_v, self._cp_group, self.scaling, cu_seqlens, max_seqlen)
        return out.reshape(batch_size, seq_len, -1)


def attach_eagle3_cp_attention(
    model: nn.Module, cp_group, *, mode: Literal["ring", "ulysses"] = "ring", zigzag: bool = False
) -> None:
    """Route every EAGLE-3 draft attention through the context-parallel ring path.

    Sets ``_cp_group`` on each :class:`Eagle3LlamaAttention` so its forward runs the
    differentiable causal-ring + TTT-diagonal attention over the cp-sharded sequence.
    A no-op ``cp_group`` of size 1 leaves the plain per-rank path in place.
    ``mode`` selects the CP compute path: ``"ring"`` (default, hand-written causal
    ring) or ``"ulysses"`` (all-to-all sequence<->head redistribution, which
    composes with sequence packing). With ``zigzag=True`` the load-balanced zig-zag
    ring is used (the inputs must then be sharded in zig-zag order); otherwise the
    contiguous ring. ``zigzag`` applies to the ring mode only.

    Raises if the draft has no :class:`Eagle3LlamaAttention` to route (e.g. the
    DeepSeek MLA draft): the trainer would still shard/shift the sequence and
    renormalize the loss while each rank's attention silently saw only its own
    shard, so context parallelism must be refused rather than run wrong.
    """
    if mode not in ("ring", "ulysses"):
        raise ValueError(f"Unknown CP attention mode {mode!r}; expected 'ring' or 'ulysses'.")
    matched = 0
    for module in model.modules():
        if isinstance(module, Eagle3LlamaAttention):
            if module.sliding_window is not None:
                raise NotImplementedError(
                    "Context parallelism (cp_size>1) does not support the EAGLE-4 sliding-window draft "
                    "layer; the ring and Ulysses paths attend over the full causal context."
                )
            module._cp_group = cp_group
            module._cp_mode = mode
            module._cp_zigzag = zigzag
            matched += 1
    if matched == 0:
        raise NotImplementedError(
            "Context parallelism (cp_size>1) for the EAGLE-3 draft is only implemented for the "
            f"Eagle3LlamaAttention path; {type(model).__name__} exposes no such attention "
            "module (e.g. the DeepSeek MLA draft). Set cp_size=1 for this draft architecture."
        )


class Eagle3LlamaMLP(nn.Module):
    """Standard Llama-style SwiGLU MLP on hidden-size activations."""

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        from transformers.activations import ACT2FN

        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=getattr(config, "mlp_bias", False)
        )
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=getattr(config, "mlp_bias", False))
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=getattr(config, "mlp_bias", False)
        )
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class Eagle3LlamaDecoderLayer(_PeagleDecoderLayerMixin, nn.Module):
    """Single decoder layer used by the minimal EAGLE-3 draft model.

    Attribute names mirror SGLang's ``LlamaDecoderLayer`` in
    ``sglang/srt/models/llama_eagle3.py``: ``input_layernorm`` is applied
    to the per-step token embeddings (``embeds`` in SGLang),
    ``hidden_norm`` is applied to the carried hidden state.
    ``is_input_layer`` is the layer-0 flag that gates the ``[embeds,
    hidden]`` concatenation (always true for our single-layer draft).
    """

    def __init__(self, config: PretrainedConfig, layer_id: int = 0):
        super().__init__()
        self.layer_id = layer_id
        self.is_input_layer = layer_id == 0
        self.input_layernorm = initialize_rms_norm_module(
            "torch", config.hidden_size, eps=config.rms_norm_eps, device=None
        )
        self.hidden_norm = initialize_rms_norm_module("torch", config.hidden_size, eps=config.rms_norm_eps, device=None)
        self.post_attention_layernorm = initialize_rms_norm_module(
            "torch", config.hidden_size, eps=config.rms_norm_eps, device=None
        )
        self.self_attn = Eagle3LlamaAttention(config)
        self.mlp = Eagle3LlamaMLP(config)

    def forward(
        self,
        input_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        cache_hidden: list[list[torch.Tensor]],
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        *,
        position_offset: int | None = None,
    ) -> torch.Tensor:
        """Run the shared fused-embedding decoder layer.

        Args:
            input_embeds: Token or query embeddings of shape [batch, sequence, hidden].
            hidden_states: Recurrent features of shape [batch, sequence, hidden].
            attention_mask: Additive Block-1 mask of shape [batch, 1, sequence, sequence].
            position_ids: RoPE indices of shape [batch, sequence].
            cache_hidden: Keys and values grouped by step, with native attention
                cache layout. The attention appends this step's projected block.
            cu_seqlens: Cumulative packed offsets of shape [num_documents + 1].
            max_seqlen: Longest packed document.
            position_offset: RoPE offset. Defaults to the prior cache length for TTT.

        Returns:
            Updated features of shape [batch, sequence, hidden].
        """
        residual = hidden_states
        norm_input_embeds = self.input_layernorm(input_embeds)
        norm_hidden_states = self.hidden_norm(hidden_states)
        combined_states = torch.cat((norm_input_embeds, norm_hidden_states), dim=-1)
        hidden_states = residual + self.self_attn(
            combined_states,
            attention_mask,
            position_ids,
            cache_hidden=cache_hidden,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            position_offset=position_offset,
        )

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.mlp(hidden_states)
        return hidden_states


class Eagle3LlamaPeagleLayer(_PeagleVanillaLayerMixin, nn.Module):
    """Vanilla Llama decoder layer for P-EAGLE depths ``>= 1``.

    The EAGLE-3 first layer (:class:`Eagle3LlamaDecoderLayer`) fuses the token
    embedding and the projected target hidden state (``2H`` attention input).
    P-EAGLE stacks ``num_hidden_layers`` layers; every layer after the first is
    a standard Llama block operating on plain hidden states (``H``), matching
    speculators' ``decoder_layer_class`` (a vanilla ``LlamaDecoderLayer``). Only
    the P-EAGLE flex-attention path is implemented (these deeper layers do not
    participate in the EAGLE-3 ``cache_hidden`` TTT recurrence).
    """

    def __init__(self, config: PretrainedConfig, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.input_layernorm = initialize_rms_norm_module(
            "torch", config.hidden_size, eps=config.rms_norm_eps, device=None
        )
        self.post_attention_layernorm = initialize_rms_norm_module(
            "torch", config.hidden_size, eps=config.rms_norm_eps, device=None
        )
        self.self_attn = Eagle3LlamaAttention(config, fuse_input=False)
        self.mlp = Eagle3LlamaMLP(config)


class Eagle3LlamaModel(nn.Module):
    """Inner backbone matching SGLang's ``LlamaModel`` in ``llama_eagle3.py``.

    Owns ``embed_tokens``, the ``fc`` projection from concatenated target
    aux hidden states to draft hidden size, the (single-element) draft
    ``layers`` ModuleList, and the final ``norm``. The ``LlamaEagle3DraftModel``
    wrapper around this module adds the top-level ``lm_head`` and the
    training-facing public API.
    """

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.config = config
        target_hidden_size = getattr(config, "target_hidden_size", config.hidden_size)
        # SGLang uses ``num_aux_hidden_states`` (default 3) to size ``fc``'s
        # input dim. We mirror that convention so the weight shape is
        # identical and the key ``model.fc.weight`` round-trips cleanly.
        num_aux_hidden_states = getattr(config, "num_aux_hidden_states", 3)

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.fc = nn.Linear(target_hidden_size * num_aux_hidden_states, config.hidden_size, bias=False)
        # EAGLE-3.1 ``fc_norm``: one RMSNorm of size ``target_hidden_size`` per
        # auxiliary hidden-state chunk, applied *before* the chunks are
        # concatenated and fed into ``fc``. The norms are independent
        # parameters (``nn.ModuleList``, NOT a single shared scale), which
        # matches the upstream vLLM EAGLE-3.1 implementation
        # (https://github.com/vllm-project/vllm/pull/42764) and the community
        # checkpoint at ``lightseekorg/kimi-k2.6-eagle3.1-mla``. The on-disk
        # keys are therefore ``model.fc_norm.0.weight``,
        # ``model.fc_norm.1.weight``, ... (one per chunk). The module is only
        # registered when ``fc_norm`` is set so EAGLE-3 checkpoints continue
        # to round-trip with no extra keys.
        if getattr(config, "fc_norm", False):
            self.fc_norm = nn.ModuleList(
                [
                    initialize_rms_norm_module("torch", target_hidden_size, eps=config.rms_norm_eps, device=None)
                    for _ in range(num_aux_hidden_states)
                ]
            )
        # EAGLE-3 / EAGLE-3.1 TTT uses a single fused first layer. P-EAGLE stacks
        # ``num_hidden_layers`` layers: the fused first layer (2H) plus
        # ``num_hidden_layers - 1`` vanilla Llama layers (H), matching speculators'
        # ``[first_layer] + [decoder_layer for i in range(1, num_layers)]``. The
        # single-layer construction is preserved for the non-parallel path so the
        # merged EAGLE checkpoints round-trip unchanged.
        layers: list[nn.Module] = [Eagle3LlamaDecoderLayer(config, layer_id=0)]
        if getattr(config, "parallel_drafting", False):
            num_layers = max(1, int(getattr(config, "num_hidden_layers", 1)))
            layers.extend(Eagle3LlamaPeagleLayer(config, layer_id=i) for i in range(1, num_layers))
        self.layers = nn.ModuleList(layers)
        self.norm = initialize_rms_norm_module("torch", config.hidden_size, eps=config.rms_norm_eps, device=None)


class LlamaEagle3DraftModel(_PeagleDraftMixin, PreTrainedModel):
    """Llama-style dense EAGLE-3 draft model (Llama, Phi-3, Qwen3).

    State dict keys match SGLang's ``LlamaForCausalLMEagle3`` so the saved
    checkpoint can be loaded by SGLang's inference engine without any
    remapping (SGLang's ``load_weights`` fuses ``q/k/v_proj`` into
    ``qkv_proj`` and ``gate/up_proj`` into ``gate_up_proj`` via its
    standard ``stacked_params_mapping``).

    The class name is retained for checkpoint-architectures compatibility; the
    implementation is config-driven and works for any HF dense decoder-only
    config that exposes ``hidden_size``, ``num_attention_heads``,
    ``num_key_value_heads``, ``attention_bias``, ``mlp_bias``, ``rope_theta``,
    and ``rms_norm_eps``. A decoupled ``head_dim`` is read via
    ``getattr(config, "head_dim", ...)`` in the attention layer.

    Scope:
    - single draft decoder layer
    - no KV-cache optimization
    - no speculative runtime integration
    """

    config_class = PretrainedConfig
    base_model_prefix = "model"
    # Declare the attention backends this draft actually implements so
    # ``PreTrainedModel.__init__`` allows them. ``Eagle3LlamaAttention`` supports
    # ``eager`` and ``flash_attention_2`` (see ``_SUPPORTED_ATTN_IMPLEMENTATIONS``)
    # but NOT SDPA; without this flag transformers defaults ``_supports_flash_attn``
    # to ``False`` and rejects ``attn_implementation="flash_attention_2"``.
    _supports_flash_attn = True

    def __init__(self, config: PretrainedConfig):
        super().__init__(config)
        self.config = config
        self.target_hidden_size = getattr(config, "target_hidden_size", config.hidden_size)
        self.draft_vocab_size = getattr(config, "draft_vocab_size", config.vocab_size)
        # Activation checkpointing for the P-EAGLE draft layers (training-only
        # memory knob; toggled via ``gradient_checkpointing_enable`` and read by
        # ``_PeagleDraftMixin.forward_peagle``). Off by default; never serialized.
        self.gradient_checkpointing = False

        self.model = Eagle3LlamaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, self.draft_vocab_size, bias=False)

        # Persistent d2t/t2d vocab-remap buffers, serialized into
        # ``model.safetensors`` for vLLM/SGLang to consume at inference (see
        # :meth:`set_vocab_mapping` for the mapping and why it matters). Created
        # only when the draft vocab is compressed (``draft_vocab_size <
        # vocab_size``); otherwise the draft logits are already in target space
        # and inference engines expect no mapping. Populated by
        # :meth:`set_vocab_mapping` during training, or restored from a
        # checkpoint on resume / inference.
        self.has_vocab_compression = self.draft_vocab_size < config.vocab_size
        if self.has_vocab_compression:
            self.register_buffer("d2t", torch.zeros(self.draft_vocab_size, dtype=torch.long), persistent=True)
            self.register_buffer("t2d", torch.zeros(config.vocab_size, dtype=torch.bool), persistent=True)

        # P-EAGLE (parallel drafting): register the learnable ``mask_hidden``
        # placeholder only when enabled so EAGLE-3 / EAGLE-3.1 checkpoints
        # round-trip with no extra keys (see ``_PeagleDraftMixin``).
        if getattr(config, "parallel_drafting", False):
            self._init_peagle_parameters(config)
            if _draft_sliding_window(config) is not None:
                raise ValueError("The EAGLE-4 sliding-window draft layer does not support parallel_drafting.")

        # EAGLE-4 low-rank candidate head, registered only when configured so
        # EAGLE-3 checkpoints round-trip with no extra keys (see module docstring).
        self.efficient_lm_head_down_proj: nn.Linear | None = None
        self.efficient_lm_head: nn.Linear | None = None
        head_config = getattr(config, "efficient_lm_head_config", None)
        if head_config is not None:
            rank = head_config.get("rank") if isinstance(head_config, dict) else None
            if (
                not isinstance(head_config, dict)
                or head_config.get("type") != "low_rank"
                or not isinstance(rank, int)
                or rank <= 0
            ):
                raise ValueError(
                    f"efficient_lm_head_config={head_config!r} is not supported; expected a dict with "
                    "type='low_rank' and a positive integer rank."
                )
            if rank > min(config.hidden_size, config.vocab_size):
                raise ValueError(
                    f"efficient_lm_head_config rank={rank} exceeds min(hidden_size, vocab_size)="
                    f"{min(config.hidden_size, config.vocab_size)}, so the factorization would not be low-rank."
                )
            if self.has_vocab_compression:
                raise ValueError(
                    "The EAGLE-4 candidate head scores the full target vocabulary; got "
                    f"draft_vocab_size={self.draft_vocab_size} < vocab_size={config.vocab_size}."
                )
            self.efficient_lm_head_down_proj = nn.Linear(config.hidden_size, rank, bias=False)
            self.efficient_lm_head = nn.Linear(rank, config.vocab_size, bias=False)

        self.post_init()

    def copy_embeddings_from_target(self, target_embedding: nn.Embedding) -> None:
        """Initialize draft embeddings from the target model embeddings.

        When the target model is wrapped with FSDP2, ``target_embedding.weight``
        is a ``DTensor`` sharded across ranks.  The draft embedding is a plain
        ``nn.Parameter`` (the draft is not FSDP-wrapped), so a direct
        ``copy_`` of a DTensor into a regular tensor raises a mixed-type
        distributed-operator error.  Gather to a full local tensor first.
        """
        target_weight = target_embedding.weight
        if hasattr(target_weight, "full_tensor"):
            target_weight = target_weight.full_tensor()
        with torch.no_grad():
            self.model.embed_tokens.weight.copy_(target_weight)

    def set_vocab_mapping(self, selected_token_ids: torch.Tensor) -> None:
        """Populate the ``d2t`` / ``t2d`` vocab-remap buffers from the draft->target id map.

        ``selected_token_ids`` has shape ``[draft_vocab_size]``; entry ``i`` is
        the *target* vocab id of draft id ``i`` (the frequency-pruned mapping
        built by ``build_eagle3_token_mapping``). This writes the two buffers
        inference engines consume:

        - ``d2t[i] = selected_token_ids[i] - i`` -- the offset form vLLM expects
          (``target_id = draft_id + d2t[draft_id]``);
        - ``t2d[target_id] = True`` for every selected target id -- the boolean
          presence mask SGLang consumes.

        These must be in the saved checkpoint: without them vLLM/SGLang find no
        mapping, silently align draft ids to the first ``draft_vocab_size``
        target ids, and acceptance rate collapses.

        No-op when the draft vocab is not compressed (the buffers do not exist
        and the draft logits are already in target space).
        """
        if not self.has_vocab_compression:
            return
        selected = selected_token_ids.reshape(-1).to(dtype=torch.long, device=self.d2t.device)
        if selected.numel() != self.draft_vocab_size:
            raise ValueError(
                "set_vocab_mapping expected selected_token_ids of length "
                f"draft_vocab_size={self.draft_vocab_size}, got {selected.numel()}."
            )
        base = torch.arange(self.draft_vocab_size, dtype=torch.long, device=selected.device)
        self.d2t.copy_(selected - base)
        self.t2d.zero_()
        self.t2d[selected] = True

    def freeze_embeddings(self) -> None:
        """Freeze draft input embeddings."""
        self.model.embed_tokens.weight.requires_grad_(False)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None) -> None:
        """Enable activation checkpointing for the P-EAGLE draft layers.

        Training-only memory knob: recomputes each ``forward_peagle`` layer in the
        backward instead of storing its activations (the EAGLE-3 TTT ``forward``
        path is unaffected). ``gradient_checkpointing_kwargs`` is accepted for
        HF-API parity but ignored -- recompute is always non-reentrant, the only
        mode compatible with the non-tensor ``block_mask``.
        """
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        """Disable activation checkpointing for the P-EAGLE draft layers."""
        self.gradient_checkpointing = False

    def project_hidden_states(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        """Project concatenated target aux states from ``num_aux * H_target`` to draft hidden size.

        When ``config.fc_norm`` is set (EAGLE-3.1), the input is split into
        ``num_aux_hidden_states`` equal chunks along the last dim and each
        chunk is passed through its own RMSNorm in ``model.fc_norm`` (the
        modules are independent, matching vLLM's upstream implementation).
        The normalized chunks are then re-concatenated and fed to ``fc``,
        stabilising the per-aux-state scale before the projection mixes them
        and removing the speculation-depth drift observed with raw inputs.
        """
        if getattr(self.config, "fc_norm", False):
            num_aux = len(self.model.fc_norm)
            chunks = aux_hidden_states.chunk(num_aux, dim=-1)
            aux_hidden_states = torch.cat(
                [norm(chunk) for norm, chunk in zip(self.model.fc_norm, chunks)],
                dim=-1,
            )
        return self.model.fc(aux_hidden_states)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed input ids with the draft embedding table."""
        return self.model.embed_tokens(input_ids)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute draft logits on the configured draft vocabulary.

        With ``config.norm_output`` unset (EAGLE-3 default) the input is the
        raw decoder-layer output and the final ``model.norm`` is applied
        here. With ``config.norm_output`` set (EAGLE-3.1) ``forward`` has
        already returned the post-norm state, so ``lm_head`` is applied
        directly to avoid a double normalisation.
        """
        return self.lm_head(self._lm_head_input(hidden_states))

    def _lm_head_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the post-``model.norm`` state the output heads read.

        Args:
            hidden_states: Tensor of shape ``[..., hidden]``, the output of
                :meth:`forward` (already normed when ``config.norm_output`` is set).

        Returns:
            Tensor of shape ``[..., hidden]``; ``hidden_states`` itself when it
            is already normed.
        """
        if getattr(self.config, "norm_output", False):
            return hidden_states
        return self.model.norm(hidden_states)

    def compute_candidate_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Score the full vocabulary with the EAGLE-4 low-rank candidate head.

        Serving keeps the top ``num_candidates`` of these scores and rescores
        only those tokens with ``lm_head``; training fits the scores to the full
        head's distribution (see ``Eagle4CandidateHeadTrainerModule``).

        Args:
            hidden_states: Tensor of shape ``[batch, sequence, hidden]``, the
                output of :meth:`forward` (the same input as :meth:`compute_logits`).

        Returns:
            Rank-``r`` logits, a tensor of shape ``[batch, sequence, vocab]``.
        """
        if self.efficient_lm_head is None or self.efficient_lm_head_down_proj is None:
            raise RuntimeError("compute_candidate_logits requires config.efficient_lm_head_config.")
        return self.efficient_lm_head(self.efficient_lm_head_down_proj(self._lm_head_input(hidden_states)))

    @torch.no_grad()
    def init_efficient_lm_head_from_lm_head(self) -> None:
        """Initialize the candidate-head factors to the best rank-``r`` approximation of ``lm_head``.

        With ``lm_head.weight = U S V^T``, sets ``efficient_lm_head.weight =
        U_r S_r^(1/2)`` and ``efficient_lm_head_down_proj.weight = S_r^(1/2) V_r^T``
        (the truncated SVD, split evenly between the two factors). ``V_r`` and
        ``S_r`` come from an fp64 eigendecomposition of the ``[hidden, hidden]``
        Gram matrix, which is deterministic (so every rank initializes the same
        factors) and never materializes a full fp32 copy of the head: both
        passes over the ``[vocab, hidden]`` weight run ``_SVD_CHUNK_ROWS`` rows at a time.
        """
        if self.efficient_lm_head is None or self.efficient_lm_head_down_proj is None:
            raise RuntimeError("init_efficient_lm_head_from_lm_head requires config.efficient_lm_head_config.")
        weight = self.lm_head.weight  # [vocab, hidden]
        rank = self.efficient_lm_head.weight.shape[1]
        gram = torch.zeros(weight.shape[1], weight.shape[1], dtype=torch.float64, device=weight.device)
        for rows in weight.split(_SVD_CHUNK_ROWS):
            rows = rows.double()
            gram += rows.T @ rows
        eigenvalues, eigenvectors = torch.linalg.eigh(gram)  # ascending
        top_values = eigenvalues[-rank:].flip(0)
        top_vectors = eigenvectors[:, -rank:].flip(1)  # V_r: [hidden, rank]
        # Directions with a negligible singular value carry no signal; zero them
        # instead of dividing by ~0 (which would write inf into the factor).
        significant = top_values > top_values[0] * 1e-12
        root = top_values.clamp_min(0).pow(0.25)  # S_r^(1/2), since eigenvalues are S_r^2
        inverse_root = torch.where(significant, root.reciprocal(), torch.zeros_like(root))
        root = torch.where(significant, root, torch.zeros_like(root))
        # U_r S_r^(1/2) = W V_r S_r^(-1/2), written chunk by chunk.
        projection = top_vectors * inverse_root
        for rows, up in zip(weight.split(_SVD_CHUNK_ROWS), self.efficient_lm_head.weight.split(_SVD_CHUNK_ROWS)):
            up.copy_(rows.double() @ projection)
        self.efficient_lm_head_down_proj.weight.copy_((top_vectors * root).T)

    def forward(
        self,
        input_ids: torch.Tensor,
        projected_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        cache_hidden: list[list[torch.Tensor]] | None = None,
        seq_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one full-sequence draft update step.

        ``cache_hidden`` is the EAGLE-3 TTT cache. Pass ``[[], []]`` on
        the first step of a TTT unroll and the same list object on each
        subsequent step; the attention layer appends the per-step K and V
        to it. If ``None`` is passed (e.g. from a one-shot evaluation
        call) a fresh ``[[], []]`` is allocated locally -- step 0 of TTT
        is mathematically equivalent to a plain causal forward.

        ``seq_lens`` (packing) makes Block-1 attention document-level block-causal
        (eager mask / FA2 varlen); callers must pass per-document ``position_ids``.
        """
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device, dtype=torch.long).unsqueeze(0)
            position_ids = position_ids.expand(input_ids.shape[0], -1)
        if cache_hidden is None:
            cache_hidden = [[], []]
        is_fa2 = self.model.layers[0].self_attn.attn_implementation == "flash_attention_2"
        cu_seqlens: torch.Tensor | None = None
        max_seqlen: int | None = None
        if seq_lens is not None:
            # Packed: structure comes from seq_lens (cu_seqlens for FA2 / block-causal
            # mask for eager), so the right-padding check below does not apply.
            seq_length = input_ids.shape[1]
            # Under Ulysses CP the draft's block-0 all-to-alls into the FULL sequence,
            # so cu_seqlens must span the global packed length (B * T_global), and the
            # attention runs FlashAttention regardless of ``attn_implementation``.
            attn0 = self.model.layers[0].self_attn
            # _cp_mode == "ulysses" is only ever set together with _cp_group (by
            # attach_eagle3_cp_attention), so it already implies a live cp group.
            ulysses_cp = getattr(attn0, "_cp_mode", None) == "ulysses"
            if ulysses_cp:
                seq_length = seq_length * attn0._cp_group.size()
            if is_fa2 or ulysses_cp:
                # FA2 attends document-wise through cu_seqlens and never reads the 4D
                # additive mask, so skip materializing the [B, 1, T, T] block-causal mask.
                causal_mask = None
                cu_seqlens, max_seqlen = _seq_lens_to_cu_seqlens(seq_lens, seq_length)
            else:
                causal_mask = build_block_causal_additive_mask(
                    seq_lens, seq_length=seq_length, dtype=projected_hidden_states.dtype, device=input_ids.device
                )
        else:
            if is_fa2 and not _is_right_padded_attention_mask(attention_mask):
                raise ValueError(
                    "LlamaEagle3DraftModel: attn_implementation='flash_attention_2' requires a right-padded "
                    "attention_mask (each row must be contiguous 1s followed by 0s)."
                )
            causal_mask = _build_causal_mask(attention_mask=attention_mask, dtype=projected_hidden_states.dtype)

        draft_input_embeds = self.embed_input_ids(input_ids)
        hidden_states = self.model.layers[0](
            input_embeds=draft_input_embeds,
            hidden_states=projected_hidden_states,
            attention_mask=causal_mask,
            position_ids=position_ids,
            cache_hidden=cache_hidden,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        # EAGLE-3.1 ``norm_output``: route the post-norm hidden state to both
        # the next TTT step (fed back via ``cur_hidden_states`` in the trainer
        # loop) and to ``compute_logits``. ``compute_logits`` detects the
        # flag and skips re-norming. With the flag unset this branch is a
        # no-op and EAGLE-3 behavior is preserved.
        if getattr(self.config, "norm_output", False):
            hidden_states = self.model.norm(hidden_states)
        return hidden_states
