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

"""GLM-5.2 DSA layers.

Contains the GlmMoeDsaIndexer for top-k sparse attention selection
and GlmMoeDsaMLA which integrates the indexer with Multi-head Latent Attention.
"""

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils._python_dispatch import _disable_current_modes
from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig

from nemo_automodel.components._peft.lora import LinearLoRA
from nemo_automodel.components.attention.utils import (
    initialize_attn_module_and_func,
    postprocess_output_for_attn,
    preprocess_args_and_kwargs_for_attn,
)
from nemo_automodel.components.models.common import (
    BackendConfig,
    initialize_linear_module,
    initialize_rms_norm_module,
)
from nemo_automodel.components.models.common.packed_seq import convert_bool_4d_mask_to_additive
from nemo_automodel.components.models.deepseek_v3.rope_utils import apply_rotary_emb
from nemo_automodel.components.models.glm_moe_dsa.cp import (
    glm_dsa_cp_all_gather,
    glm_dsa_cp_enabled,
    glm_dsa_gather_replay,
)
from nemo_automodel.components.models.glm_moe_dsa.optimized_kernels import (
    cudnn_indexer_topk,
    cudnn_sparse_attention,
    is_cudnn_dsa_available,
    is_dsa_kernel_available,
    should_use_tilelang,
    tilelang_indexer_topk,
    tilelang_sparse_attention,
)
from nemo_automodel.components.models.glm_moe_dsa.rope_utils import mla_softmax_scale
from nemo_automodel.shared.import_utils import safe_import_from
from nemo_automodel.shared.recompute_replay import RecomputeReplay
from nemo_automodel.shared.utils import dtype_from_str as get_dtype


# Taken from https://github.com/HazyResearch/structured-nets/blob/master/pytorch/structure/hadamard.py#L26
def hadamard_transform_torch(u: torch.Tensor, scale: float, normalize: bool = False) -> torch.Tensor:
    """Multiply a power-of-two final dimension by its Walsh-Hadamard matrix.

    Args:
        u: Input of shape [..., n].
        scale: Multiplicative factor applied to the transformed result.
        normalize: Divide by the square root of n before applying scale.

    Returns:
        The transformed tensor with the input shape and dtype.
    """
    n = u.shape[-1]
    m = int(math.log2(n))
    assert n == 1 << m, "n must be a power of 2"
    x = u.unsqueeze(-1)
    for _ in range(m):
        x = torch.cat((x[..., ::2, :] + x[..., 1::2, :], x[..., ::2, :] - x[..., 1::2, :]), dim=-1)
    x = x.squeeze(-2) / 2 ** (m / 2) if normalize else x.squeeze(-2)
    return x * scale


def _hadamard_fallback(x: torch.Tensor, scale: float) -> torch.Tensor:
    return hadamard_transform_torch(x, scale)


_FAST_HADAMARD_AVAILABLE, hadamard_transform = safe_import_from(
    "fast_hadamard_transform", "hadamard_transform", alt=_hadamard_fallback
)


# Record/replay channel for the frozen DSA selection across an activation-checkpoint recompute
# (bound per checkpointed block call by ``Block.nemo_checkpoint_context_fn``).
glm_dsa_indexer_replay: RecomputeReplay[torch.Tensor] = RecomputeReplay("GLM DSA frozen indexer selection")


def _dsa_kernel_backend(backend: BackendConfig) -> str:
    """Resolve the DSA kernel path from the configured attention backend."""
    return backend.attn if backend.attn in ("tilelang", "cudnn") else "torch"


def _apply_index_rope_half_split(x: torch.Tensor, freqs_cis: torch.Tensor, qkv_format: str) -> torch.Tensor:
    """Apply NON-interleaved (half-split) RoPE to the indexer's rope slice.

    Legacy DSA indexers use half-split RoPE (``rotate_half``: pair dim ``j`` with ``j + d/2``),
    unlike checkpoints that request interleaved indexer RoPE. ``freqs_cis`` is the same
    complex tensor used by the MLA (``exp(i * theta_j * pos)`` for ``j in [0, d/2)``); we read
    its real/imag parts as cos/sin so the angles match exactly.

    Args:
        x: rope slice, ``[B, S, H, d]`` / ``[B, S, d]`` (bshd) or ``[T, H, d]`` / ``[T, d]`` (thd).
        freqs_cis: complex RoPE table with trailing dim ``d/2``.
        qkv_format: ``"bshd"`` or ``"thd"``.
    """
    d = x.shape[-1]
    half = d // 2
    if qkv_format == "thd":
        fc = freqs_cis.reshape(x.shape[0], *([1] * (x.dim() - 2)), half)
    else:
        fc = freqs_cis.reshape(x.shape[0], x.shape[1], *([1] * (x.dim() - 3)), half)
    cos = fc.real.to(x.dtype)
    sin = fc.imag.to(x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def _to_additive_key_mask(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Convert a ``{0,1}`` keep-mask (1=attend, 0=mask) to an ADDITIVE key mask (0 / finfo.min).

    Masked positions use ``finfo.min`` rather than ``-inf``: F.scaled_dot_product_attention
    mishandles ``-inf`` float masks (its fused kernels corrupt the softmax). HF builds the
    attention bias with ``create_causal_mask``, which likewise masks padding to ``finfo.min``.
    The recipe, however, hands the model a 2D ``{0,1}`` padding mask; adding it to the scores
    raw (the previous behaviour) both fails to mask padding (0 -> +0 instead of finfo.min) AND adds
    ``+1.0`` to every kept key, which is only softmax-invariant in fp32 — in bf16 the ``+1.0``
    swamps the (scaled) score differences and collapses attention toward uniform. A mask that is
    already additive (values <= 0) is returned unchanged.
    """
    neg = torch.finfo(dtype).min  # SDPA-safe large-negative (NOT -inf, which breaks F.sdpa kernels)
    if mask.dtype == torch.bool:
        if mask.ndim == 4:
            return convert_bool_4d_mask_to_additive(mask, dtype)
        return torch.zeros_like(mask, dtype=dtype).masked_fill(~mask, neg)
    if mask.max() > 0:  # {0,1} keep-mask -> additive (kept -> 0, masked -> neg)
        return torch.zeros_like(mask, dtype=dtype).masked_fill(mask <= 0, neg)
    return mask.to(dtype)


def _rotate_activation(x: torch.Tensor) -> torch.Tensor:
    """Apply Hadamard rotation activation.

    Reference:
        https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py#L424-L428

    Args:
        x: Input tensor (must be bfloat16).

    Returns:
        Rotated tensor.
    """
    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    hidden_size = x.size(-1)
    return hadamard_transform(x, scale=hidden_size**-0.5)


class GlmMoeDsaIndexer(nn.Module):
    """Indexer for top-k sparse attention selection.

    Based on the official GLM-5.2 training implementation. Computes attention
    scores between queries and keys with per-head weights, applies ReLU activation,
    then selects the top-k positions to attend to.

    Key features:
    - Uses LayerNorm (not RMSNorm) for key normalization
    - Has a weights_proj that learns per-head importance weights
    - Optional Hadamard transform (rotate_activation) on Q and K
    - ReLU activation on attention scores before weighting
    """

    supports_dense_cp = False

    def __init__(self, config: GlmMoeDsaConfig, backend: BackendConfig):
        super().__init__()

        self.num_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_nope_head_dim = self.head_dim - self.qk_rope_head_dim
        self.index_topk = config.index_topk
        self.q_lora_rank = config.q_lora_rank
        self.hidden_size = config.hidden_size
        self.softmax_scale = self.head_dim**-0.5
        self.rope_interleave = getattr(config, "indexer_rope_interleave", False)
        if not isinstance(self.rope_interleave, bool):
            raise ValueError("indexer_rope_interleave must be boolean")

        self.backend = backend
        linear_impl = backend.linear
        dtype = get_dtype(getattr(config, "torch_dtype", None), torch.bfloat16)

        # Project Q from q_lora residual -> num_heads * head_dim
        self.wq_b = initialize_linear_module(
            linear_impl=linear_impl,
            in_features=self.q_lora_rank,
            out_features=self.num_heads * self.head_dim,
            bias=False,
            dtype=dtype,
        )

        # Project K from hidden states -> single head_dim (shared across heads)
        self.wk = initialize_linear_module(
            linear_impl=linear_impl,
            in_features=self.hidden_size,
            out_features=self.head_dim,
            bias=False,
            dtype=dtype,
        )

        # LayerNorm for K (official uses LayerNorm, not RMSNorm). eps=1e-6 matches the reference / HF.
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6, dtype=dtype)

        # Per-head weight projection from hidden states. Always a plain torch Linear whose GEMM runs in
        # fp32 (see ``_head_weights``): its output drives top-k key selection, so it never runs through
        # the FP8 GEMM that ``backend.linear='te'`` would pick for it, and it follows the GLM-5.3 RL
        # trainer / SGLang precision in every configuration.
        self.weights_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False, dtype=dtype)

    def _rotate_projected(self, x: torch.Tensor, freqs_cis: torch.Tensor, qkv_format: str) -> torch.Tensor:
        """Apply indexer RoPE to the leading channels of a projected query or key.

        Args:
            x: Tensor of shape [batch, sequence, heads, channels] or packed [tokens, heads, channels].
            freqs_cis: Complex frequencies of shape [batch, sequence, rope_pairs] or [tokens, rope_pairs].
            qkv_format: Axis layout of the input, BSHD or THD.

        Returns:
            Tensor with the shape and dtype of x.
        """
        rotated, plain = x.split((self.qk_rope_head_dim, self.qk_nope_head_dim), dim=-1)
        rotate = apply_rotary_emb if self.rope_interleave else _apply_index_rope_half_split
        return torch.cat((rotate(rotated, freqs_cis, qkv_format), plain), dim=-1)

    def _head_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Per-head indexer weights in fp32.

        The projection follows the GLM-5.3 RL trainer / SGLang: one fp32 GEMM on the resident (bf16)
        weight, in every configuration. HF Transformers lists ``indexer.weights_proj`` in
        ``_keep_in_fp32_modules`` but enforces it only for fp16 loads, so a bf16 HF model rounds the
        projection to bf16; that rounding is deliberately not reproduced (it only moves near-tied keys).
        The GEMM runs with autocast disabled: ``F.linear`` is autocast-eligible, so casting the operands
        alone would still produce bf16 under a bf16 autocast wrapper, and the dense scorer's
        autocast-disabled head reduction needs fp32 operands. An installed adapter (LoRA/DoRA, possibly
        with dropout) overrides ``forward``; it is always called so its update, dropout and magnitude
        semantics are kept, and its output is lifted to fp32.

        Args:
            x: Hidden states of shape ``[tokens, hidden]`` (THD) or ``[batch, sequence, hidden]``.

        Returns:
            fp32 tensor of shape ``x.shape[:-1] + [index_n_heads]``.
        """
        proj = self.weights_proj
        if type(proj).forward is nn.Linear.forward:
            with torch.autocast(device_type=x.device.type, enabled=False):
                return F.linear(x.float(), proj.weight.float())
        return proj(x).float()

    def forward(
        self,
        x: torch.Tensor,
        q_resid: torch.Tensor,
        freqs_cis: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **attn_kwargs: Any,
    ) -> torch.Tensor:
        """Compute top-k indices for sparse attention.

        Args:
            x: Hidden-state tensor of shape ``[batch, sequence, hidden]`` for BSHD or
                ``[tokens, hidden]`` for packed THD.
            q_resid: Query-LoRA residual tensor of shape ``[batch, sequence, q_lora_rank]``
                for BSHD or ``[tokens, q_lora_rank]`` for packed THD.
            freqs_cis: Complex RoPE tensor of shape ``[batch, sequence, rope_head_dim / 2]``
                for BSHD or ``[tokens, rope_head_dim / 2]`` for packed THD.
            attention_mask: Optional key mask tensor of shape ``[batch, sequence]`` or
                additive attention tensor of shape ``[batch, 1, sequence, sequence]``.
            **attn_kwargs: Attention metadata. Optimized packed backends require an int32
                ``cu_seqlens`` tensor of shape ``[sequences + 1]``. Packed CP may also
                supply ``glm_dsa_cp_query_indices`` of shape ``[tokens]`` and
                ``cu_seqlens_padded`` of shape ``[sequences + 1]``. The cuDNN backend
                requires CUDA bfloat16 query/key tensors.

        Returns:
            Top-k index tensor. The optimized packed backends return contiguous int32
            ``[tokens, 1, index_topk]`` with a fixed top-k width. The dense path returns
            ``[batch, sequence, min(index_topk, sequence)]`` for BSHD or
            ``[tokens, min(index_topk, tokens)]`` for THD.
        """
        if len(x.shape) == 2:
            qkv_format = "thd"
            num_tokens = x.shape[0]
            bsz = 1
            seq_len = num_tokens
        else:
            qkv_format = "bshd"
            bsz, seq_len, _ = x.size()

        # Project Q from q_lora residual
        q = self.wq_b(q_resid)
        if qkv_format == "thd":
            q = q.view(num_tokens, self.num_heads, self.head_dim)
        else:
            q = q.view(bsz, seq_len, self.num_heads, self.head_dim)

        q = self._rotate_projected(q, freqs_cis, qkv_format)
        k = self._rotate_projected(self.k_norm(self.wk(x)).unsqueeze(-2), freqs_cis, qkv_format).squeeze(-2)
        cp_group = attn_kwargs.get("_glm_dsa_cp_group")
        cp_enabled = glm_dsa_cp_enabled(cp_group)
        dsa_backend = _dsa_kernel_backend(self.backend)
        if cp_enabled:
            if qkv_format != "thd":
                raise ValueError("GLM DSA context parallelism requires THD/packed sequences.")
            k = glm_dsa_cp_all_gather(k, dim=0, cp_group=cp_group, order=attn_kwargs.get("_glm_dsa_cp_gather_order"))

        if dsa_backend == "cudnn":
            if qkv_format != "thd":
                raise ValueError(
                    "cuDNN DSA indexer requires THD/packed sequences (qkv_format='thd'); "
                    f"got '{qkv_format}'. Use backend.attn in {{te, sdpa}} for the BSHD dense path."
                )
            cu_seqlens = attn_kwargs.get("cu_seqlens")
            if cu_seqlens is None:
                raise ValueError("cuDNN DSA indexer requires 'cu_seqlens' in attn_kwargs (THD packing metadata).")
            if not is_cudnn_dsa_available():
                raise RuntimeError(
                    "backend.attn='cudnn' requires the optional cuDNN DSA and FlashMLA kernels, "
                    "but they are unavailable in this environment."
                )
            # Preserve the reference scaling in FP32. The cuDNN adapter owns the final bf16 cast and
            # intentionally applies no additional scale to these per-head weights.
            head_weights = self._head_weights(x) * (self.num_heads**-0.5) * self.softmax_scale
            return cudnn_indexer_topk(
                q.contiguous(),
                k.contiguous(),
                head_weights.contiguous(),
                cu_seqlens.flatten().to(torch.int32),
                self.index_topk,
                query_indices=attn_kwargs.get("glm_dsa_cp_query_indices"),
                cu_seqlens_padded=(
                    attn_kwargs["cu_seqlens_padded"].flatten().to(torch.int32)
                    if "cu_seqlens_padded" in attn_kwargs
                    else None
                ),
                packed_metadata=attn_kwargs.get("_cudnn_dsa_packed_metadata"),
            )

        # TileLang sparse path (opt-in via backend.attn == "tilelang"): the fused lighting-indexer
        # kernel computes logits + top-k directly, avoiding the dense [T, T_kv] score tensor. THD only.
        if dsa_backend == "tilelang" and should_use_tilelang(
            dsa_backend,
            available=is_dsa_kernel_available("indexer"),
            kernel_name="indexer",
            tensors=(q, k),
            require_bf16=True,
        ):
            if qkv_format != "thd":
                raise ValueError(
                    "TileLang DSA indexer requires THD/packed sequences (qkv_format='thd'); "
                    f"got '{qkv_format}'. Use backend.attn in {{te, sdpa}} for the bshd dense path."
                )
            cu_seqlens = attn_kwargs.get("cu_seqlens")
            if cu_seqlens is None:
                raise ValueError("TileLang DSA indexer requires 'cu_seqlens' in attn_kwargs (THD packing metadata).")
            # Fold the index softmax_scale (head_dim ** -0.5) into the per-head weight: the kernel
            # computes relu(q·k) * w with no internal scale, and relu(s*x) == s*relu(x) for s > 0.
            head_weights = self._head_weights(x) * (self.num_heads**-0.5) * self.softmax_scale
            return tilelang_indexer_topk(
                q.contiguous(),
                k.contiguous(),
                head_weights.contiguous(),
                cu_seqlens.flatten().to(torch.int32),
                self.index_topk,
                query_indices=attn_kwargs.get("glm_dsa_cp_query_indices"),
                cu_seqlens_padded=(
                    attn_kwargs["cu_seqlens_padded"].flatten().to(torch.int32)
                    if "cu_seqlens_padded" in attn_kwargs
                    else None
                ),
            )

        if cp_enabled and not self.supports_dense_cp:
            raise NotImplementedError(
                "GLM DSA context parallelism is implemented only for backend.attn in {'tilelang', 'cudnn'}."
            )

        # NOTE: the reference Indexer applies a Hadamard rotation (`rotate_activation`) only as part
        # of its FP8 scoring kernel. The Hadamard transform is orthogonal, so it leaves the q·k index
        # scores unchanged; in this bf16/fp32 path we skip it (matching HF) to avoid adding rounding
        # noise that would perturb the top-k selection at near-tie boundaries.

        # Per-head weights from hidden states. Match the reference op order exactly: the
        # (n_heads ** -0.5) factor goes here and softmax_scale is applied to the q·k scores
        # below (relu(scale * x) == scale * relu(x)), then the head reduction is a matmul.
        # weights: [B, S, H] or [T, H]
        weights = self._head_weights(x) * (self.num_heads**-0.5)

        # Per-head q·k scores with K kept single-head (no expand-to-heads), mirroring HF so the
        # index scores — and therefore the top-k selection — track the reference as closely as
        # floating point allows.
        # Combine the query and head axes so all queries share one GEMM per batch,
        # avoiding a batch of small [H, D] @ [D, T] products. Restore the reference
        # [B, S, H, T] (or packed [T, H, T]) layout before reducing over heads.
        with torch.autocast(device_type=q.device.type, enabled=False):
            scores = torch.matmul(q.float().flatten(-3, -2), k.float().transpose(-1, -2))
        scores = scores.unflatten(-2, (seq_len, self.num_heads))
        # The GEMM result is newly owned; keep the reference operation order while
        # reusing its storage instead of creating two full FP32 score copies.
        # Scale before ReLU: ReLU's backward saves its output, so a later in-place
        # scaling would invalidate that saved tensor if scores receive a gradient.
        scores = scores.mul_(self.softmax_scale).relu_()

        # Head-weighted sum via matmul: weights[..., 1, H] @ scores[..., H, T] -> [..., 1, T].
        with torch.autocast(device_type=q.device.type, enabled=False):
            scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)  # [T, T] or [B, S, T]

        # Apply attention mask if provided. Convert a {0,1} keep-mask to an additive key mask
        # (kept -> 0, padding -> finfo.min) so padding keys are excluded from the top-k selection,
        # instead of biasing kept keys by +1 (the previous raw-add behaviour).
        if attention_mask is not None:
            am = _to_additive_key_mask(attention_mask, scores.dtype)
            if am.dim() == 4:  # [B, 1, S_q, S_k] additive
                scores = scores + am.squeeze(1) if qkv_format == "bshd" else scores + am.squeeze(0).squeeze(0)
            elif qkv_format == "bshd":  # scores [B, S_q, S_k]; am [B, S_k] -> broadcast over queries
                scores = scores + am.unsqueeze(1)
            else:  # thd: scores [S_q, S_k]; am [S_k]
                scores = scores + am

        # Causal masking: the DSA model is a causal LM, so a query may select only keys at
        # positions <= its own. Without this, when seq_len <= index_topk the top-k picks ALL
        # tokens (including future), which (combined with the is_causal=False sparse-attention
        # path) makes attention bidirectional and leaks the next token. Matches the reference,
        # which causal-masks the index scores. Combines with any additive attention_mask above.
        q_len, k_len = scores.shape[-2], scores.shape[-1]
        if cp_enabled:
            query_rows = attn_kwargs["glm_dsa_cp_query_indices"].reshape(-1, 1)
            causal = torch.arange(k_len, device=scores.device) > query_rows
        else:
            causal = torch.ones(q_len, k_len, dtype=torch.bool, device=scores.device).triu(1)
        scores = scores.masked_fill(causal, float("-inf"))

        # Select top-k indices
        actual_topk = min(self.index_topk, k_len)
        topk_indices = scores.topk(actual_topk, dim=-1).indices

        return topk_indices

    def init_weights(self, init_std: float = 0.02):
        for module in [self.wq_b, self.wk, self.weights_proj]:
            if hasattr(module, "weight"):
                nn.init.trunc_normal_(module.weight, mean=0.0, std=init_std)
        self.k_norm.reset_parameters()


class _AbsorbedSparseQuery(torch.autograd.Function):
    """Build the absorbed sparse-attention query ``[tokens, heads, latent + rope]`` without a concat.

    ``cat([einsum(q_nope, w_kc), q_pe])`` materializes the 1.2 GB (16k tokens) kernel input twice;
    here the head-batched GEMM writes straight into the first ``latent`` columns of the kernel input
    (cuBLAS accepts the strided output view) and the rotated rope slice is copied into the rest.
    """

    @staticmethod
    def forward(ctx: Any, q_nope: torch.Tensor, q_pe: torch.Tensor, w_kc: torch.Tensor) -> torch.Tensor:
        """Absorb the key up-projection into the query.

        Args:
            ctx: Autograd context.
            q_nope: Non-rope query of shape ``[tokens, heads, qk_nope_head_dim]``.
            q_pe: Rotated rope query of shape ``[tokens, heads, qk_rope_head_dim]``, same dtype as ``q_nope``.
            w_kc: Key up-projection of shape ``[heads, qk_nope_head_dim, latent]``, same dtype as ``q_nope``.

        Returns:
            Contiguous tensor of shape ``[tokens, heads, latent + qk_rope_head_dim]``.
        """
        tokens, heads, _ = q_nope.shape
        latent = w_kc.shape[-1]
        out = torch.empty(tokens, heads, latent + q_pe.shape[-1], dtype=q_nope.dtype, device=q_nope.device)
        torch.bmm(q_nope.transpose(0, 1), w_kc, out=out[..., :latent].transpose(0, 1))
        out[..., latent:].copy_(q_pe)
        ctx.save_for_backward(q_nope, w_kc)
        ctx.latent = latent
        return out

    @staticmethod
    def backward(
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Route the latent columns' gradient through the GEMM and the rope columns' gradient straight to ``q_pe``.

        Args:
            ctx: Context holding ``q_nope`` and ``w_kc``.
            grad_out: Gradient of shape ``[tokens, heads, latent + qk_rope_head_dim]``.

        Returns:
            Gradients for ``q_nope``, ``q_pe`` and ``w_kc`` (``None`` where not required).
        """
        q_nope, w_kc = ctx.saved_tensors
        grad_latent = grad_out[..., : ctx.latent].transpose(0, 1)  # [heads, tokens, latent] view
        grad_q_nope = grad_w_kc = grad_q_pe = None
        if ctx.needs_input_grad[0]:
            grad_q_nope = torch.bmm(grad_latent, w_kc.transpose(1, 2)).transpose(0, 1)
        if ctx.needs_input_grad[1]:
            grad_q_pe = grad_out[..., ctx.latent :]
        if ctx.needs_input_grad[2]:
            grad_w_kc = torch.bmm(q_nope.transpose(0, 1).transpose(1, 2), grad_latent)
        return grad_q_nope, grad_q_pe, grad_w_kc


def absorbed_sparse_query(q_nope: torch.Tensor, q_pe: torch.Tensor, w_kc: torch.Tensor) -> torch.Tensor:
    """Return ``cat([q_nope @ w_kc (per head), q_pe], -1)`` as one contiguous tensor without the concat copy.

    Args:
        q_nope: Non-rope query of shape ``[tokens, heads, qk_nope_head_dim]``.
        q_pe: Rotated rope query of shape ``[tokens, heads, qk_rope_head_dim]`` in ``q_nope``'s dtype.
        w_kc: Key up-projection of shape ``[heads, qk_nope_head_dim, latent]`` in ``q_nope``'s dtype.

    Returns:
        Contiguous tensor of shape ``[tokens, heads, latent + qk_rope_head_dim]`` in ``q_nope``'s dtype.
    """
    return _AbsorbedSparseQuery.apply(q_nope, q_pe, w_kc)


class GlmMoeDsaMLA(nn.Module):
    """Multi-head Latent Attention with Indexer for sparse attention.

    This extends the V3 MLA with an Indexer module that performs
    top-k selection for sparse attention. The indexer uses the
    q_lora residual and hidden states to compute which positions
    to attend to.
    """

    indexer_cls = GlmMoeDsaIndexer

    def __init__(
        self, config: GlmMoeDsaConfig, backend: BackendConfig, skip_topk: bool = False, *, latent_norm_eps: float = 1e-6
    ) -> None:
        """Initialize MLA with an optional sparse-attention indexer.

        Args:
            config: Model config carrying MLA and indexer dimensions.
            backend: Backend selection for attention/linear/norm kernels.
            latent_norm_eps: Epsilon used by both compressed query and key/value RMSNorms.
            skip_topk: When ``True``, this layer owns no indexer and instead reuses the
                top-k selection of the previous "full" indexer layer (GLM IndexShare).
                ``forward`` then requires ``prev_topk_indices`` to be supplied. Defaults
                to ``False`` (the layer runs its own indexer), preserving the full-indexer
                behavior used by GLM configs without IndexShare metadata.
        """
        super().__init__()

        self.skip_topk = skip_topk
        self.n_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = (
            config.qk_head_dim if hasattr(config, "qk_head_dim") else (self.qk_nope_head_dim + self.qk_rope_head_dim)
        )
        self.v_head_dim = config.v_head_dim
        self.index_topk = config.index_topk

        self.backend = backend
        self.rope_fusion = backend.rope_fusion
        attn_impl = backend.attn
        linear_impl = backend.linear
        rms_norm_impl = backend.rms_norm

        hidden_size = config.hidden_size
        dtype = get_dtype(getattr(config, "torch_dtype", None), torch.bfloat16)

        # GLM-5.2 always uses q_lora (q_lora_rank is not None)
        self.q_a_proj = initialize_linear_module(
            linear_impl=linear_impl,
            in_features=hidden_size,
            out_features=self.q_lora_rank,
            bias=False,
            dtype=dtype,
        )
        # Upstream GLM fixes the MLA latent RMSNorms at 1e-6 independently of
        # the model-wide rms_norm_eps=1e-5 used by the decoder block norms.
        self.q_a_layernorm = initialize_rms_norm_module(
            rms_norm_impl=rms_norm_impl,
            dim=self.q_lora_rank,
            eps=latent_norm_eps,
            dtype=dtype,
        )
        self.q_b_proj = initialize_linear_module(
            linear_impl=linear_impl,
            in_features=self.q_lora_rank,
            out_features=self.n_heads * self.qk_head_dim,
            bias=False,
            dtype=dtype,
        )

        self.kv_a_proj_with_mqa = initialize_linear_module(
            linear_impl=linear_impl,
            in_features=hidden_size,
            out_features=self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
            dtype=dtype,
        )
        self.kv_a_layernorm = initialize_rms_norm_module(
            rms_norm_impl=rms_norm_impl,
            dim=self.kv_lora_rank,
            eps=latent_norm_eps,
            dtype=dtype,
        )
        self.kv_b_proj = initialize_linear_module(
            linear_impl=linear_impl,
            in_features=self.kv_lora_rank,
            out_features=self.n_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            dtype=dtype,
        )
        self.o_proj = initialize_linear_module(
            linear_impl=linear_impl,
            in_features=self.n_heads * self.v_head_dim,
            out_features=hidden_size,
            bias=False,
            dtype=dtype,
        )
        # Shared with the GLM-5.2 DSpark draft, which trains on this model's hidden
        # states and must use the identical (YaRN-corrected) attention temperature.
        self.softmax_scale = mla_softmax_scale(config, self.qk_head_dim)

        if attn_impl in ("tilelang", "cudnn"):
            # Optimized DSA paths run their sparse kernel directly in forward; neither uses the
            # generic dense attention module, which does not implement these backend names.
            self.attn_module, self.attn_func = None, None
        else:
            self.attn_module, self.attn_func = initialize_attn_module_and_func(
                attn_impl=attn_impl,
                num_attention_heads=self.n_heads,
                num_qk_channels=self.qk_head_dim,
                num_v_channels=self.v_head_dim,
                softmax_scale=self.softmax_scale,
            )

        # Initialize the Indexer. "shared" layers (GLM IndexShare) own no indexer and
        # reuse the previous full layer's top-k indices passed in via `prev_topk_indices`.
        self.indexer = None if skip_topk else self.indexer_cls(config, backend)

    def _kv_b_weight(self) -> torch.Tensor:
        """Return the live [heads * (key_dim + value_dim), latent_dim] projection weight."""
        # torchao can replace the original linear with Float8Linear after construction.
        # Read the current layer: only adapters expose a differentiable effective weight.
        materialize = getattr(self.kv_b_proj, "materialize_effective_weight", None)
        return self.kv_b_proj.weight if materialize is None else materialize()

    def _indexer_draws_random_numbers(self) -> bool:
        """Return whether the indexer forward draws random numbers: LoRA dropout on one of its projections."""
        return self.training and any(
            isinstance(module, LinearLoRA) and module.dropout_p > 0.0 for module in self.indexer.modules()
        )

    def _select_topk(
        self,
        x: torch.Tensor,
        q_resid: torch.Tensor,
        freqs_cis: torch.Tensor,
        attention_mask: torch.Tensor | None,
        **attn_kwargs: Any,
    ) -> torch.Tensor:
        """Run the indexer, or replay its recorded selection during an activation-checkpoint recompute.

        The selection is a deterministic function of the layer input and the indexer weights, and no
        gradient reaches the indexer (its top-k indices are discrete and its scores feed nothing else),
        so a checkpointed block records the indices in its forward and hands them back in the recompute
        instead of re-running the score GEMM, the top-k and the index canonicalization. Outside a replay
        scope (no activation checkpointing, or a block wrapped without ``Block.nemo_checkpoint_context_fn``)
        the indexer runs as before. It also runs in both passes while LoRA dropout is active on an indexer
        projection: that forward draws random numbers, and the recompute must draw the same ones so that
        the dropout masks after the indexer match the forward.

        Args:
            x: Hidden states of shape ``[batch, sequence, hidden]`` or packed ``[tokens, hidden]``.
            q_resid: Normalized query-LoRA residual with the token axes of ``x``.
            freqs_cis: Rotary tensor for the indexer's rope slice.
            attention_mask: Optional key mask forwarded to the indexer.
            **attn_kwargs: Attention metadata forwarded to the indexer.

        Returns:
            Top-k index tensor in the layout documented by :meth:`GlmMoeDsaIndexer.forward`.
        """
        replay = glm_dsa_indexer_replay.current()
        if replay is None or self._indexer_draws_random_numbers():
            return self.indexer(x, q_resid, freqs_cis, attention_mask, **attn_kwargs)
        recorder, mode = replay
        if mode == "replay":
            recorded = recorder.take()
            if recorded is not None:
                return recorded
        # Keep the recorded region out of selective-checkpointing op accounting: it has no
        # differentiable output and the recompute deliberately skips it.
        with _disable_current_modes(), torch.no_grad():
            selected = self.indexer(x, q_resid, freqs_cis, attention_mask, **attn_kwargs)
        if mode == "record":
            recorder.record(selected)
        return selected

    def _build_sparse_mask(
        self,
        topk_indices: torch.Tensor,
        seq_len: int,
        qkv_format: str,
        bsz: int = 1,
        n_heads: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        attention_mask: torch.Tensor | None = None,
        union_across_batches: bool = False,
    ) -> torch.Tensor:
        """Build a sparse attention mask/bias from top-k indices.

        Creates a mask tensor where non-top-k positions are set to finfo.min.
        Works for both TE (core_attention_bias) and SDPA (attn_mask).

        Uses the same efficient pattern as the official DeepSeek inference code, but with
        finfo.min instead of -inf (F.sdpa mishandles -inf float masks):
        `torch.full(..., finfo.min).scatter_(-1, topk_indices, 0)`

        Args:
            topk_indices: Integer tensor of shape [batch, sequence, top_k] or
                [tokens, top_k] for packed THD inputs.
            seq_len: Sequence length
            qkv_format: 'bshd' or 'thd'
            bsz: Batch size (only used for bshd format)
            n_heads: Number of attention heads to expand to
            dtype: Data type for the output tensor
            attention_mask: Optional key keep mask of shape [batch, sequence],
                or additive mask broadcastable to [batch, heads, sequence, sequence].
            union_across_batches: If True, union top-k across batches (for TE);
                                  if False, keep per-batch masks (for SDPA)

        Returns:
            sparse_mask: Mask tensor with shape:
                - [1, n_heads, S, S] if union_across_batches=True
                - [B, n_heads, S, S] if union_across_batches=False (bshd)
                - [1, n_heads, T, T] for thd format
        """
        device = topk_indices.device
        # SDPA-safe masked value: F.scaled_dot_product_attention mishandles -inf float masks
        # (its fused kernels corrupt the softmax); transformers/HF use finfo.min for exactly this.
        # TE's core_attention_bias tolerates -inf, which is why only the SDPA path was affected.
        neg = torch.finfo(dtype).min

        num_tokens = topk_indices.shape[0] if qkv_format == "thd" else seq_len
        mask_shape = (num_tokens, num_tokens) if qkv_format == "thd" else (bsz, seq_len, seq_len)
        sparse_mask = torch.full(mask_shape, neg, device=device, dtype=dtype).scatter_(-1, topk_indices, 0.0)

        # Top-k can include future positions when fewer than top_k causal keys exist.
        # Apply causality before head expansion: masking the expanded TE bias would
        # allocate and traverse an additional [1, heads, sequence, sequence] tensor.
        causal_bool = torch.ones(num_tokens, num_tokens, dtype=torch.bool, device=device).triu(1)
        sparse_mask.masked_fill_(causal_bool, neg)

        if qkv_format == "thd":
            # expand creates a view, contiguous makes a copy
            sparse_mask = sparse_mask.view(1, 1, num_tokens, num_tokens).expand(1, n_heads, -1, -1).contiguous()
        else:
            if union_across_batches:
                # Union: max(0, finfo.min) = 0 for any position selected in any batch
                sparse_mask = sparse_mask.max(dim=0, keepdim=True).values
                sparse_mask = sparse_mask.view(1, 1, seq_len, seq_len).expand(1, n_heads, -1, -1).contiguous()
            else:
                # SDPA accepts a broadcast view over heads.
                sparse_mask = sparse_mask.unsqueeze(1).expand(-1, n_heads, -1, -1)

        # Combine with the attention mask if provided. Convert a {0,1} keep-mask to an additive
        # key mask (kept -> 0, padding -> finfo.min) and broadcast it over the key axis; adding a raw
        # {0,1} mask would bias kept keys by +1 (bf16-lossy) and leave padding unmasked.
        if attention_mask is not None:
            am = _to_additive_key_mask(attention_mask, sparse_mask.dtype)
            while am.dim() < sparse_mask.dim():  # [B, S_key] -> [B, 1, 1, S_key]
                am = am.unsqueeze(1)
            # Clamp so doubly-masked positions (top-k/causal AND padding) don't sum past finfo.min
            # into -inf, which would reintroduce the SDPA -inf problem.
            sparse_mask = (sparse_mask + am).clamp_min(neg)

        return sparse_mask

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        return_topk_indices: bool = False,
        **attn_kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run MLA with (optionally shared) DSA sparse attention.

        Args:
            x: Hidden-state tensor of shape ``[batch, sequence, hidden]`` for BSHD or
                ``[tokens, hidden]`` for packed THD.
            freqs_cis: Complex RoPE tensor of shape ``[batch, sequence, rope_head_dim / 2]``
                for BSHD or ``[tokens, rope_head_dim / 2]`` for packed THD.
            attention_mask: Optional additive attention tensor of shape
                ``[batch, 1, sequence, sequence]`` or key mask of shape ``[batch, sequence]``.
            prev_topk_indices: Top-k index tensor from the most recent full indexer layer.
                Optimized THD backends use int32 ``[tokens, 1, index_topk]``; the dense
                BSHD path uses int64 ``[batch, sequence, min(index_topk, sequence)]``.
                Required only for a shared layer (``skip_topk=True``).
            return_topk_indices: When ``True``, return ``(attn_out, topk_indices)`` so the
                caller can thread the selection to subsequent shared layers (GLM IndexShare).
                When ``False`` (default), return just ``attn_out``.
            **attn_kwargs: Attention metadata. Optimized packed backends require an int32
                ``cu_seqlens`` tensor of shape ``[sequences + 1]``. Packed CP may also
                provide ``_glm_dsa_cp_group`` and packed query-position tensors. The cuDNN
                backend requires CUDA bfloat16 inputs.

        Returns:
            Attention output tensor of shape ``[batch, sequence, hidden]`` for BSHD or
            ``[tokens, hidden]`` for packed THD. When ``return_topk_indices`` is true,
            returns that tensor with the top-k index tensor described above.
        """
        if len(x.shape) == 2:
            qkv_format = "thd"
            num_tokens = x.shape[0]
            bsz = 1
            seq_len = num_tokens
        else:
            qkv_format = "bshd"
            bsz, seq_len, _ = x.size()

        # Compute q_resid for indexer and main attention path
        q_resid = self.q_a_layernorm(self.q_a_proj(x))

        # Get top-k indices: run our own indexer ("full" layer), or reuse the previous
        # full layer's selection ("shared" layer, GLM IndexShare).
        if self.indexer is not None:
            topk_indices = self._select_topk(x, q_resid, freqs_cis, attention_mask, **attn_kwargs)
        else:
            if prev_topk_indices is None:
                raise ValueError(
                    "Shared DSA layers (skip_topk=True) require top-k indices from a previous "
                    "full indexer layer; got prev_topk_indices=None."
                )
            topk_indices = prev_topk_indices

        # Compute Q from q_resid
        q = self.q_b_proj(q_resid)

        if qkv_format == "thd":
            q = q.view(num_tokens, self.n_heads, self.qk_head_dim)
        else:
            q = q.view(bsz, seq_len, self.n_heads, self.qk_head_dim)

        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        kv = self.kv_a_proj_with_mqa(x)
        kv, k_pe = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv = self.kv_a_layernorm(kv)

        # For MLA, k_pe needs an extra head dimension for apply_rotary_emb
        head_unsqueeze_dim = 2 if qkv_format == "bshd" else 1
        k_pe = k_pe.unsqueeze(head_unsqueeze_dim)

        # Apply rotary embeddings to q_pe and k_pe
        q_pe = apply_rotary_emb(q_pe, freqs_cis, qkv_format=qkv_format)
        k_pe = apply_rotary_emb(k_pe, freqs_cis, qkv_format=qkv_format)

        # Remove the head dimension we added to k_pe
        k_pe = k_pe.squeeze(head_unsqueeze_dim)
        cp_group = attn_kwargs.get("_glm_dsa_cp_group")
        cp_enabled = glm_dsa_cp_enabled(cp_group)
        dsa_backend = _dsa_kernel_backend(self.backend)
        kv_latent_global = None
        if cp_enabled:
            if qkv_format != "thd":
                raise ValueError("GLM DSA context parallelism requires THD/packed sequences.")
            if dsa_backend not in ("tilelang", "cudnn"):
                raise NotImplementedError(
                    "GLM DSA context parallelism is implemented only for backend.attn in {'tilelang', 'cudnn'}."
                )
            # One all-gather of the concatenated latent (kv | k_pe) per layer; a checkpointed block
            # replays the gathered tensor in its recompute instead of communicating again.
            kv_latent_global = glm_dsa_cp_all_gather(
                torch.cat([kv, k_pe], dim=-1),
                dim=0,
                cp_group=cp_group,
                replay=glm_dsa_gather_replay,
                order=attn_kwargs.get("_glm_dsa_cp_gather_order"),
            )

        # Optimized sparse paths run on the absorbed latent representation. The k_nope
        # up-projection is folded into the query, and w_vc maps the latent output back.
        if dsa_backend in ("tilelang", "cudnn"):
            if qkv_format != "thd":
                raise ValueError(
                    f"{dsa_backend} DSA sparse attention requires THD/packed sequences (qkv_format='thd'); "
                    f"got '{qkv_format}'. Use backend.attn in {{te, sdpa}} for the BSHD dense path."
                )
            w = self._kv_b_weight().view(self.n_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank)
            w_kc = w[:, : self.qk_nope_head_dim, :]
            w_vc = w[:, self.qk_nope_head_dim :, :]
            q_sparse = absorbed_sparse_query(q_nope, q_pe.to(q_nope.dtype), w_kc.to(q_nope.dtype))
            if q_sparse.dtype != torch.bfloat16:
                q_sparse = q_sparse.to(torch.bfloat16)
            kv_latent = kv_latent_global if kv_latent_global is not None else torch.cat([kv, k_pe], dim=-1)
            kv_latent = kv_latent.unsqueeze(1).to(torch.bfloat16)
            if dsa_backend == "tilelang":
                if not should_use_tilelang(
                    "tilelang",
                    available=is_dsa_kernel_available("sparse_attn"),
                    kernel_name="sparse_attn",
                    tensors=(q_sparse, kv_latent),
                    require_bf16=True,
                ):
                    raise RuntimeError("TileLang sparse attention was selected but did not pass validation.")
                attn_out = tilelang_sparse_attention(
                    q_sparse, kv_latent, topk_indices, w_vc.to(q_sparse.dtype), self.softmax_scale
                )
            else:
                if not is_cudnn_dsa_available():
                    raise RuntimeError(
                        "backend.attn='cudnn' requires the optional cuDNN DSA and FlashMLA kernels, "
                        "but they are unavailable in this environment."
                    )
                expected_topk_shape = (num_tokens, 1, self.index_topk)
                if tuple(topk_indices.shape) != expected_topk_shape:
                    raise ValueError(
                        "cuDNN DSA sparse attention requires fixed-width top-k indices of shape "
                        f"{expected_topk_shape}; got {tuple(topk_indices.shape)}."
                    )
                latent_out = cudnn_sparse_attention(
                    q_sparse,
                    kv_latent,
                    topk_indices,
                    self.softmax_scale,
                    topk_length=attn_kwargs.get("_cudnn_dsa_topk_length"),
                    all_rows_nonempty=bool(attn_kwargs.get("_cudnn_dsa_all_rows_nonempty", False)),
                    valid_row_indices=attn_kwargs.get("_cudnn_dsa_valid_row_indices"),
                )
                attn_out = torch.einsum("thc,hdc->thd", latent_out, w_vc.to(latent_out.dtype))
            x = self.o_proj(attn_out.flatten(1))
            if return_topk_indices:
                return x, topk_indices
            return x

        # Dense reference path (te / sdpa / eager / flex): materialize the sparse mask and run full
        # attention. Build the sparse bias/mask from the top-k indices based on backend.
        if self.backend.attn == "te":
            # For TE: build sparse bias for core_attention_bias (must match Q/K/V dtype)
            # Union across batches since TE expects [1, n_heads, S, S]
            sparse_mask = self._build_sparse_mask(
                topk_indices,
                seq_len,
                qkv_format,
                bsz,
                n_heads=self.n_heads,
                dtype=x.dtype,
                attention_mask=None,
                union_across_batches=True,
            )
        else:
            # For SDPA: build sparse mask, keep per-batch masks
            sparse_mask = self._build_sparse_mask(
                topk_indices,
                seq_len,
                qkv_format,
                bsz,
                n_heads=1,
                dtype=x.dtype,  # model (bf16) dtype, matching HF: an fp32 finfo.min mask downcasts
                # to -inf in bf16 inside F.sdpa -> NaN; a bf16 finfo.min mask is representable.
                attention_mask=attention_mask,
                union_across_batches=False,
            )

        q = torch.cat([q_nope, q_pe], dim=-1)

        kv = self.kv_b_proj(kv)
        if qkv_format == "thd":
            kv = kv.view(num_tokens, self.n_heads, self.qk_nope_head_dim + self.v_head_dim)
            k_pe = k_pe.unsqueeze(1).expand([num_tokens, self.n_heads, self.qk_rope_head_dim])
        else:
            kv = kv.view(bsz, seq_len, self.n_heads, self.qk_nope_head_dim + self.v_head_dim)
            k_pe = k_pe.unsqueeze(2).expand([bsz, seq_len, self.n_heads, self.qk_rope_head_dim])

        k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k = torch.cat([k_nope, k_pe], dim=-1)

        # Handle attention based on backend
        if self.backend.attn == "te":
            # For TE: use core_attention_bias for sparse attention
            q, k, v, _attn_kwargs = preprocess_args_and_kwargs_for_attn(
                q, k, v, attention_mask, self.backend.attn, **attn_kwargs
            )
            # Add sparse mask as core_attention_bias
            _attn_kwargs["core_attention_bias_type"] = "post_scale_bias"
            _attn_kwargs["core_attention_bias"] = sparse_mask
        else:
            # For SDPA: use sparse mask (already combined with attention_mask)
            q, k, v, _attn_kwargs = preprocess_args_and_kwargs_for_attn(
                q, k, v, sparse_mask, self.backend.attn, **attn_kwargs
            )

        x = self.attn_func(q, k, v, **_attn_kwargs)
        x = postprocess_output_for_attn(x, self.backend.attn)

        flatten_dim = 2 if qkv_format == "bshd" else 1
        x = self.o_proj(x.flatten(flatten_dim))
        if return_topk_indices:
            return x, topk_indices
        return x

    def init_weights(self, _buffer_device: torch.device, init_std: float = 0.02):
        linear_list = [
            self.q_a_proj,
            self.q_b_proj,
            self.kv_a_proj_with_mqa,
            self.kv_b_proj,
            self.o_proj,
        ]

        for linear in linear_list:
            nn.init.trunc_normal_(linear.weight, mean=0.0, std=init_std)

        norms = [self.kv_a_layernorm, self.q_a_layernorm]
        for norm in norms:
            norm.reset_parameters()

        # Initialize indexer weights ("shared" layers own no indexer).
        if self.indexer is not None:
            self.indexer.init_weights(init_std)
