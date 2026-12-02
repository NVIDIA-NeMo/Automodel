# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native GLM-5.3 text layers.

The released model alternates Kimi Delta Attention (KDA) and GLM-style
KPool-compressed Dynamic Sparse Attention (DSA), with manifold-constrained
Hyper-Connections (mHC) around both sublayers.  FLA owns the production KDA
kernel; small pure-Torch fallbacks keep CPU construction and unit tests useful.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from nemo_automodel.components.distributed.activation_checkpointing import unwrap_checkpoint_wrapper
from nemo_automodel.components.models.common.cudnn_sparse_attention import (
    cudnn_indexer_scores,
    cudnn_sparse_attention,
    is_cudnn_sparse_attention_available,
)
from nemo_automodel.components.models.common.sinkhorn import sinkhorn_normalize_tile_kernels, sinkhorn_normalize_torch
from nemo_automodel.components.models.glm5_next.backend import (
    Glm5NextBackendConfig,
    Glm5NextIndexerBackend,
    Glm5NextSinkhornBackend,
)
from nemo_automodel.components.models.glm5_next.config import Glm5NextTextConfig
from nemo_automodel.components.models.glm5_next.cp import (
    Glm5NextPackedContext,
    all_gather_backward_anchor,
    all_gather_sequence,
    build_fla_cp_context,
)
from nemo_automodel.components.models.glm5_next.optimized_kernels import hc_cores, rms_norm_core, rms_norm_gated_core
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import MLP, MoE
from nemo_automodel.shared.import_utils import safe_import_from
from nemo_automodel.shared.utils import dtype_from_str as get_dtype

_FLA_MSG = "GLM-5.3 KDA requires the flash-linear-attention/fla extra for GPU training."
_SHORT_CONV_OK, _fla_causal_conv1d = safe_import_from("fla.modules.conv", "causal_conv1d", msg=_FLA_MSG)
_CHUNK_KDA_OK, _chunk_kda = safe_import_from("fla.ops.kda", "chunk_kda", msg=_FLA_MSG)
_KDA_GATE_OK, _fused_kda_gate = safe_import_from("fla.ops.kda.gate", "fused_kda_gate", msg=_FLA_MSG)


class Glm5NextRMSNorm(nn.Module):
    """RMSNorm with fp32 variance accumulation.

    Input and output have shape ``[batch, sequence, hidden]``; the leading axes
    may be replaced by any token layout as long as hidden is last.
    """

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype, *, compile_norm: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps
        self._norm_core = rms_norm_core(compile_norm)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize the last axis and preserve the input dtype.

        Args:
            hidden_states: Tensor of shape [..., hidden], with arbitrary
                leading dimensions.

        Returns:
            Tensor with ``hidden_states``'s shape. Normalization runs in FP32
            and is rounded to the input dtype before the weight multiply.
        """
        return self._norm_core(hidden_states, self.weight, self.variance_epsilon)

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)


class Glm5NextUnweightedRMSNorm(nn.Module):
    """Parameter-free fp32 RMS normalization used by mHC."""

    def __init__(self, eps: float) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize ``[..., hc_streams * hidden]`` without a learned weight."""
        return hidden_states * torch.rsqrt(hidden_states.float().square().mean(-1, keepdim=True) + self.eps).to(
            hidden_states.dtype
        )


class Glm5NextHyperConnectionFp32Params(nn.Module):
    """Own mHC parameters that must remain fp32 under FSDP mixed precision."""

    def __init__(self, mix_size: int, *, sinkhorn_backend: Glm5NextSinkhornBackend = "torch") -> None:
        super().__init__()
        self.sinkhorn_backend = sinkhorn_backend
        self.base = nn.Parameter(torch.empty(mix_size, dtype=torch.float32))
        self.scale = nn.Parameter(torch.empty(3, dtype=torch.float32))

    def forward(
        self,
        pre_w: torch.Tensor,
        post_w: torch.Tensor,
        comb_w: torch.Tensor,
        hc: int,
        eps: float,
        sinkhorn_iters: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build FP32 mHC weights while this holder's FSDP unit is unsharded.

        ``streams`` below is ``hc``, the number of residual streams
        (``config.hc_mult``).

        Args:
            pre_w: FP32 tensor of shape [batch, sequence, streams], the raw
                collapse coefficients.
            post_w: FP32 tensor of shape [batch, sequence, streams], the raw
                expansion coefficients.
            comb_w: FP32 tensor of shape [batch, sequence, streams * streams],
                row-major raw mixing logits indexed [source_stream,
                destination_stream]. It may be a last-axis slice of a larger
                projection.
            hc: Number of residual streams.
            eps: Additive stabilizer for ``pre`` and Sinkhorn denominators.
            sinkhorn_iters: Number of Sinkhorn normalization rounds.

        Returns:
            ``pre`` of shape [batch, sequence, streams] (sigmoid plus eps),
            ``post`` of shape [batch, sequence, streams] (twice the sigmoid),
            and ``comb`` of shape [batch, sequence, streams, streams] indexed
            [source_stream, destination_stream], approximately doubly
            stochastic after its final column normalization. All are FP32
            for FP32 inputs.
        """
        pre_b, post_b, comb_b = self.base.split([hc, hc, hc * hc])
        pre_scale, post_scale, comb_scale = self.scale.unbind(0)
        pre = torch.sigmoid(pre_w * pre_scale + pre_b) + eps
        post = 2 * torch.sigmoid(post_w * post_scale + post_b)
        comb_logits = comb_w.view(*comb_w.shape[:-1], hc, hc) * comb_scale + comb_b.view(hc, hc)
        if self.sinkhorn_backend == "tilelang":
            comb = sinkhorn_normalize_tile_kernels(comb_logits, repeat=sinkhorn_iters, eps=eps)
        else:
            comb = sinkhorn_normalize_torch(comb_logits, repeat=sinkhorn_iters, eps=eps)
        return pre, post, comb


class Glm5NextHyperConnection(nn.Module):
    """Manifold-constrained mixer for ``hc_mult`` residual streams.

    ``hidden_streams`` is ``[batch, sequence, hc_mult, hidden]``. The returned
    tensors are ``post [batch, sequence, hc_mult]``, ``comb [batch, sequence,
    hc_mult, hc_mult]`` and ``collapsed [batch, sequence, hidden]``.
    """

    def __init__(
        self,
        config: Glm5NextTextConfig,
        *,
        sinkhorn_backend: Glm5NextSinkhornBackend = "torch",
        compile_hc: bool = False,
    ) -> None:
        super().__init__()
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.input_norm = Glm5NextUnweightedRMSNorm(config.rms_norm_eps)
        self._compile_hc = compile_hc
        cores = hc_cores(compile_hc)
        self._project_core = cores.project
        self._collapse_core = cores.collapse
        mix = (2 + self.hc_mult) * self.hc_mult
        dtype = get_dtype(getattr(config, "torch_dtype", None), torch.bfloat16)
        self.fn = nn.Parameter(torch.empty(mix, self.hc_mult * config.hidden_size, dtype=dtype))
        self._fp32_params = Glm5NextHyperConnectionFp32Params(mix, sinkhorn_backend=sinkhorn_backend)

    @property
    def base(self) -> nn.Parameter:
        """Expose the checkpoint's flat mHC base parameter."""
        return self._fp32_params.base

    @property
    def scale(self) -> nn.Parameter:
        """Expose the checkpoint's flat mHC scale parameter."""
        return self._fp32_params.scale

    def forward(self, hidden_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build Sinkhorn mixing weights and collapse streams for one sublayer.

        Args:
            hidden_streams: Tensor of shape [batch, sequence, hc_mult, hidden],
                where hc_mult is the number of residual streams.

        Returns:
            FP32 post weights [batch, sequence, hc_mult], FP32 combination
            weights [batch, sequence, hc_mult, hc_mult] indexed
            [source_stream, destination_stream], and collapsed states
            [batch, sequence, hidden] in the input dtype.
        """
        hc = self.hc_mult
        with torch.autocast(device_type=hidden_streams.device.type, enabled=False):
            if self._compile_hc:
                projected = self._project_core(hidden_streams, self.fn, self.input_norm.eps)
            else:
                flat = self.input_norm(hidden_streams.flatten(start_dim=2).float())
                projected = F.linear(flat, self.fn.float())
        pre_w, post_w, comb_w = projected.split([hc, hc, hc * hc], dim=-1)
        pre, post, comb = self._fp32_params(
            pre_w,
            post_w,
            comb_w,
            hc,
            self.hc_eps,
            self.hc_sinkhorn_iters,
        )
        collapsed = self._collapse_core(hidden_streams, pre)
        return post, comb, collapsed

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device, init_std: float) -> None:
        """Initialize mHC parameters on ``buffer_device``."""
        with buffer_device:
            nn.init.normal_(self.fn, mean=0.0, std=init_std)
            self.base.zero_()
            self.scale.fill_(1.0)


class _TorchShortConvolution(nn.Module):
    """Depthwise causal Conv1d matching FLA ``ShortConvolution`` state keys."""

    def __init__(self, hidden_size: int, kernel_size: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.empty(hidden_size, 1, kernel_size, dtype=dtype))

    def forward(
        self,
        x: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> tuple[torch.Tensor, None]:
        """Apply causal depthwise convolution and SiLU, resetting at packed boundaries.

        Args:
            x: Tensor of shape [batch, sequence, channels]. Packed callers
                pass one row, [1, sequence, channels].
            cu_seqlens: Optional integer tensor of shape [segments + 1] on
                ``x``'s device, holding ascending row-local boundaries from 0
                to sequence; segments are consecutive equal-document-id runs,
                padding included. The CPU fallback applies the same
                boundaries to every batch row.
            cu_seqlens_cpu: Optional CPU tensor of shape [segments + 1] with
                the same values as ``cu_seqlens``. Only the FLA CUDA kernel
                reads it, to avoid a device synchronization.
            **kwargs: FLA-only ``cache`` (initial state),
                ``output_final_state`` and ``cp_context``; the CPU fallback
                ignores them.

        Returns:
            Output of shape [batch, sequence, channels] in ``x``'s dtype, and
            the FLA final state, which is None unless ``output_final_state``
            is set on the CUDA path.
        """
        if _SHORT_CONV_OK and x.is_cuda:
            return _fla_causal_conv1d(
                x=x,
                weight=self.weight.squeeze(1),
                bias=None,
                initial_state=kwargs.get("cache"),
                output_final_state=kwargs.get("output_final_state", False),
                activation="silu",
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu,
                cp_context=kwargs.get("cp_context"),
            )
        if cu_seqlens is None:
            y = F.conv1d(x.transpose(1, 2), self.weight, groups=x.shape[-1], padding=self.kernel_size - 1)
            return F.silu(y[..., : x.shape[1]].transpose(1, 2)), None
        output = torch.zeros_like(x)
        boundaries = cu_seqlens.flatten().tolist()
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            if end <= start:
                continue
            segment = x[:, start:end]
            y = F.conv1d(segment.transpose(1, 2), self.weight, groups=x.shape[-1], padding=self.kernel_size - 1)
            output[:, start:end] = F.silu(y[..., : end - start].transpose(1, 2))
        return output, None

    def reset_parameters(self) -> None:
        nn.init.uniform_(self.weight, -0.01, 0.01)


class _TorchRMSNormGated(Glm5NextRMSNorm):
    """Gated per-head RMSNorm with optional model-owned compilation."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype, *, compile_norm: bool = False) -> None:
        super().__init__(hidden_size, eps, dtype)
        self._gated_norm_core = rms_norm_gated_core(compile_norm)

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Normalize each head then sigmoid-gate it.

        Args:
            hidden_states: Tensor of shape [batch, sequence, heads, head_dim].
            gate: Tensor with ``hidden_states``'s shape.

        Returns:
            Tensor with ``hidden_states``'s shape and dtype; see
            ``gated_norm_core`` for the rounding boundaries.
        """
        return self._gated_norm_core(hidden_states, gate, self.weight, self.variance_epsilon)


def _short_conv(hidden_size: int, kernel_size: int, dtype: torch.dtype) -> nn.Module:
    return _TorchShortConvolution(hidden_size, kernel_size, dtype)


def _rms_norm_gated(hidden_size: int, eps: float, dtype: torch.dtype, *, compile_norm: bool = False) -> nn.Module:
    return _TorchRMSNormGated(hidden_size, eps, dtype, compile_norm=compile_norm)


class Glm5NextKDAFp32Params(nn.Module):
    """Own recurrent-decay parameters that must remain fp32 under FSDP."""

    def __init__(self, num_heads: int, projection_size: int) -> None:
        super().__init__()
        # Keep the native layout identical to the released checkpoint.  Besides
        # avoiding a state-dict reshape, this matters under FSDP: checkpoint
        # planning sees a DTensor sharded along dimension zero and cannot remove
        # that dimension before the parameter is materialized for forward.
        self.A_log = nn.Parameter(torch.empty(num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(projection_size, dtype=torch.float32))

    def forward(self, gate: torch.Tensor, head_dim: int, lower_bound: float | None) -> torch.Tensor:
        """Return log-decay gates ``[batch, sequence, heads, head_dim]``."""
        gate = gate.reshape(*gate.shape[:-1], -1, head_dim)
        if _KDA_GATE_OK and gate.is_cuda:
            return _fused_kda_gate(
                gate,
                self.A_log.contiguous(),
                dt_bias=self.dt_bias.contiguous(),
                lower_bound=lower_bound,
            )
        gate = gate.float() + self.dt_bias.view(1, 1, -1, head_dim)
        decay = self.A_log.view(1, 1, -1, 1).exp()
        return lower_bound * torch.sigmoid(decay * gate) if lower_bound is not None else -decay * F.softplus(gate)


def _torch_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
) -> torch.Tensor:
    """Differentiable reference KDA for CPU/small tensors.

    Args:
        q: Query tensor of shape [batch, sequence, heads, head_dim].
        k: Key tensor with q's layout.
        v: Value tensor with q's layout.
        g: Log-decay tensor with q's layout.
        beta: Update weights of shape [batch, sequence, heads].
        cu_seqlens: Optional integer tensor [documents + 1] containing packed
            boundaries. Each boundary resets the FP32 recurrent state.

    Returns:
        Tensor of shape [batch, sequence, heads, head_dim] in v's dtype.
    """
    batch, sequence, heads, head_dim = q.shape
    output = torch.zeros_like(v)
    boundaries = [0, sequence] if cu_seqlens is None else cu_seqlens.flatten().tolist()
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        state = torch.zeros(batch, heads, head_dim, head_dim, dtype=torch.float32, device=q.device)
        for token in range(start, end):
            q_t = q[:, token].float() * (head_dim**-0.5)
            k_t, v_t = k[:, token].float(), v[:, token].float()
            state = state * g[:, token].exp().unsqueeze(-1)
            with torch.autocast(device_type=q.device.type, enabled=False):
                prediction = torch.einsum("bhd,bhdv->bhv", k_t, state)
            error = (v_t - prediction) * beta[:, token].float().unsqueeze(-1)
            with torch.autocast(device_type=q.device.type, enabled=False):
                state = state + torch.einsum("bhd,bhv->bhdv", k_t, error)
                output[:, token] = torch.einsum("bhd,bhdv->bhv", q_t, state).to(output.dtype)
    return output


class Glm5NextLinearAttention(nn.Module):
    """Kimi Delta Attention with released GLM-5.3 checkpoint parameter names."""

    def __init__(self, config: Glm5NextTextConfig, layer_idx: int, *, compile_norm: bool = False) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.head_dim = config.linear_head_dim
        self.num_heads = config.linear_num_heads
        self.projection_size = self.head_dim * self.num_heads
        self.conv_size = config.linear_conv_kernel_dim
        dtype = get_dtype(getattr(config, "torch_dtype", None), torch.bfloat16)
        self.q_proj = nn.Linear(config.hidden_size, self.projection_size, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(config.hidden_size, self.projection_size, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(config.hidden_size, self.projection_size, bias=False, dtype=dtype)
        self.q_conv1d = _short_conv(self.projection_size, self.conv_size, dtype)
        self.k_conv1d = _short_conv(self.projection_size, self.conv_size, dtype)
        self.v_conv1d = _short_conv(self.projection_size, self.conv_size, dtype)
        self._fp32_params = Glm5NextKDAFp32Params(self.num_heads, self.projection_size)
        self.f_a_proj = nn.Linear(config.hidden_size, self.head_dim, bias=False, dtype=dtype)
        self.f_b_proj = nn.Linear(self.head_dim, self.projection_size, bias=False, dtype=dtype)
        self.b_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False, dtype=dtype)
        self.g_a_proj = nn.Linear(config.hidden_size, self.head_dim, bias=False, dtype=dtype)
        self.g_b_proj = nn.Linear(self.head_dim, self.projection_size, bias=False, dtype=dtype)
        self.o_norm = _rms_norm_gated(self.head_dim, config.rms_norm_eps, dtype, compile_norm=compile_norm)
        self.o_proj = nn.Linear(self.projection_size, config.hidden_size, bias=False, dtype=dtype)
        self._cp_mesh = None

    @property
    def A_log(self) -> nn.Parameter:
        """Expose the checkpoint's flat ``A_log`` parameter name."""
        return self._fp32_params.A_log

    @property
    def dt_bias(self) -> nn.Parameter:
        """Expose the checkpoint's flat ``dt_bias`` parameter name."""
        return self._fp32_params.dt_bias

    def setup_cp_attention(self, cp_mesh) -> None:
        """Attach the one-dimensional contiguous CP mesh."""
        self._cp_mesh = cp_mesh

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        packed_context: Glm5NextPackedContext | None = None,
        padding_mask: torch.Tensor | None = None,
        **_: Any,  # noqa: ANN401
    ) -> torch.Tensor:
        """Run KDA over local tokens without crossing documents.

        Args:
            hidden_states: Tensor of shape [batch, local_sequence, hidden],
                this rank's contiguous CP interval.
            packed_context: Optional global document layout whose
                ``doc_ids`` has shape [batch, padded_global_sequence]. With CP
                each row runs through FLA's CP context; without CP its
                per-row boundaries reset the recurrence. None runs each row
                as one sequence.
            padding_mask: Optional Boolean tensor of shape [batch,
                local_sequence], with True marking padding.

        Returns:
            Tensor of shape [batch, local_sequence, hidden], zero at padding.
        """
        if packed_context is not None and packed_context.cp_enabled:
            if self._cp_mesh is None:
                raise RuntimeError("GLM-5.3 KDA received a CP batch before apply_cp attached its mesh")
            group = self._cp_mesh.get_group()
            outputs = [
                self._core(
                    hidden_states[row : row + 1],
                    cp_context=build_fla_cp_context(packed_context, row, group, self.conv_size),
                )
                for row in range(hidden_states.shape[0])
            ]
            output = torch.cat(outputs, dim=0)
        elif packed_context is not None:
            outputs = []
            for row in range(hidden_states.shape[0]):
                cu_seqlens, cu_seqlens_cpu = packed_context.row_cu_seqlens(row)
                outputs.append(
                    self._core(hidden_states[row : row + 1], cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu)
                )
            output = torch.cat(outputs, dim=0)
        else:
            output = self._core(hidden_states)
        if padding_mask is not None:
            output = output.masked_fill(padding_mask.unsqueeze(-1), 0)
        return output

    def _core(
        self,
        hidden_states: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
        cp_context: Any = None,  # noqa: ANN401
    ) -> torch.Tensor:
        """Project and execute KDA for one packed row or a regular batch.

        Args:
            hidden_states: Tensor of shape [rows, sequence, hidden]. Packed
                and CP calls pass one row, [1, local_sequence, hidden].
            cu_seqlens: Optional integer tensor of shape [segments + 1] on
                the input device with ascending row-local boundaries from 0 to
                sequence. It is cloned before use and never mutated.
            cu_seqlens_cpu: Optional CPU tensor of shape [segments + 1] with
                the same values as ``cu_seqlens``, passed to FLA to avoid a
                device synchronization.
            cp_context: Optional FLA CP context for this row, carrying its own
                boundaries; callers pass it instead of ``cu_seqlens``.

        Returns:
            Tensor of shape [rows, sequence, hidden] in the projection dtype.
        """
        if cu_seqlens is not None:
            # FLA caches metadata by tensor identity. PP interleaves microbatches,
            # so use a fresh identity on both forward and checkpoint recompute.
            cu_seqlens = cu_seqlens.clone()
        kernel_kwargs: dict[str, Any] = {} if cp_context is None else {"cp_context": cp_context}  # noqa: ANN401
        # Reuse the context's CPU boundaries so FLA need not synchronize for metadata.
        conv_kwargs = dict(
            cache=None, output_final_state=False, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, **kernel_kwargs
        )
        q, _ = self.q_conv1d(x=self.q_proj(hidden_states), **conv_kwargs)
        k, _ = self.k_conv1d(x=self.k_proj(hidden_states), **conv_kwargs)
        v, _ = self.v_conv1d(x=self.v_proj(hidden_states), **conv_kwargs)
        shape = (*hidden_states.shape[:-1], self.num_heads, self.head_dim)
        q, k, v = q.view(shape).contiguous(), k.view(shape).contiguous(), v.view(shape).contiguous()
        gate = self.f_b_proj(self.f_a_proj(hidden_states)).contiguous()
        gate = self._fp32_params(gate, self.head_dim, self.config.linear_lower_bound).contiguous()
        beta = self.b_proj(hidden_states).float().sigmoid().contiguous()
        if _CHUNK_KDA_OK and hidden_states.is_cuda:
            # The chunk kernel runs at every sequence length: FLA's fused_recurrent_kda
            # implements only the forward pass, so the KDA parameters would get no gradient.
            kernel_options: dict[str, bool] = {
                "use_qk_l2norm_in_kernel": True,
                "transpose_state_layout": True,
                "safe_gate": self.config.linear_lower_bound is not None,
            }
            output, _ = _chunk_kda(
                q=q,
                k=k,
                v=v,
                g=gate,
                beta=beta,
                initial_state=None,
                output_final_state=cp_context is None,
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu,
                **kernel_options,
                **kernel_kwargs,
            )
        else:
            q = (q.float() / torch.sqrt(q.float().square().sum(-1, keepdim=True) + 1e-6)).to(q.dtype)
            k = (k.float() / torch.sqrt(k.float().square().sum(-1, keepdim=True) + 1e-6)).to(k.dtype)
            output = _torch_recurrent_kda(q, k, v, gate, beta, cu_seqlens)
        final_gate = self.g_b_proj(self.g_a_proj(hidden_states)).view(shape)
        output = self.o_norm(output, final_gate).reshape(*hidden_states.shape[:-1], -1).contiguous()
        return self.o_proj(output)

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device, init_std: float) -> None:
        """Initialize KDA while preserving fp32 recurrent parameters."""
        with buffer_device:
            if self.config.linear_lower_bound is not None:
                self.A_log.zero_()
            else:
                self.A_log.uniform_(1, 16).log_()
            self.dt_bias.uniform_(math.log(1e-3), math.log(1e-1))
            dt = self.dt_bias.exp().clamp_min(1e-4)
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            for module in (
                self.q_proj,
                self.k_proj,
                self.v_proj,
                self.f_a_proj,
                self.f_b_proj,
                self.b_proj,
                self.g_a_proj,
                self.g_b_proj,
                self.o_proj,
            ):
                nn.init.normal_(module.weight, mean=0.0, std=init_std)
            for conv in (self.q_conv1d, self.k_conv1d, self.v_conv1d):
                conv.reset_parameters()
            if hasattr(self.o_norm, "reset_parameters"):
                self.o_norm.reset_parameters()


class Glm5NextKPoolIndexer(nn.Module):
    """KPool-compressed DSA indexer for training without a KV cache."""

    # Validated query tile of the narrow BF16 weights projection.
    weights_projection_tile = 512

    def __init__(
        self,
        config: Glm5NextTextConfig,
        layer_idx: int,
        dtype: torch.dtype,
        *,
        backend: Glm5NextIndexerBackend = "torch",
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.backend = backend
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        self.index_kpool = config.index_kpool
        self.always_select_tail = config.index_kpool_always_select_tail
        self.wq_b = nn.Linear(config.q_lora_rank, self.n_heads * self.head_dim, bias=False, dtype=dtype)
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False, dtype=dtype)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6, dtype=dtype)
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False, dtype=dtype)
        self.index_kpool_compress_ape = nn.Parameter(torch.zeros(self.index_kpool, self.head_dim, dtype=dtype))
        self.index_kpool_compress_gate = nn.Parameter(torch.zeros(self.head_dim, config.hidden_size, dtype=dtype))
        self.softmax_scale = self.head_dim**-0.5

    @torch.no_grad()
    def prepare_pools(self, full_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compress one document's keys into KPool candidates.

        Args:
            full_hidden: Hidden states with shape ``[1, keys, hidden]`` for one
                unpadded document.

        Returns:
            Pool keys with shape ``[complete_pools, index_head_dim]`` and raw
            token indices with shape ``[complete_pools, index_kpool]``.
        """
        keys = self.k_norm(self.wk(full_hidden)).squeeze(0)
        gates = F.linear(full_hidden.squeeze(0), self.index_kpool_compress_gate)
        length = keys.shape[0]
        complete_pools = length // self.index_kpool
        if complete_pools:
            width = complete_pools * self.index_kpool
            grouped_keys = keys[:width].view(complete_pools, self.index_kpool, self.head_dim)
            grouped_gates = gates[:width].view(complete_pools, self.index_kpool, self.head_dim)
            logits = grouped_gates.float() + self.index_kpool_compress_ape.float().unsqueeze(0)
            pool_keys = (logits.softmax(dim=1).to(keys.dtype) * grouped_keys).sum(dim=1)
            pool_indices = torch.arange(width, device=keys.device).view(complete_pools, self.index_kpool)
        else:
            pool_keys = keys.new_empty((0, self.head_dim))
            pool_indices = torch.empty((0, self.index_kpool), dtype=torch.long, device=keys.device)
        return pool_keys, pool_indices

    @torch.no_grad()
    def select(
        self,
        query_hidden: torch.Tensor,
        query_resid: torch.Tensor,
        query_positions: torch.Tensor,
        pool_keys: torch.Tensor,
        pool_indices: torch.Tensor,
        key_length: int,
        *,
        query_projection_chunk_size: int | None = None,
    ) -> torch.Tensor:
        """Select raw key indices for one query chunk.

        Args:
            query_hidden: Tensor of shape [1, queries, hidden].
            query_resid: Tensor of shape [1, queries, q_lora_rank], the
                normalized low-rank query states.
            query_positions: Integer tensor of shape [queries] holding
                document-local positions. The cuDNN backend requires them to
                be contiguous and ascending.
            pool_keys: Tensor of shape [complete_pools, index_head_dim] from
                ``prepare_pools``.
            pool_indices: Integer tensor of shape [complete_pools,
                index_kpool] holding document-local token indices.
            key_length: Number of tokens in the unpadded document.
            query_projection_chunk_size: Original projection tile size, preserved
                when the cuDNN score kernel processes several tiles together.

        Returns:
            Int32 document-local indices of shape [1, queries, index_topk +
            index_kpool - 1] when tail selection is enabled and index_kpool >
            1, otherwise [1, queries, index_topk]. Unused slots and
            non-causal selections are -1.
        """
        complete_pools = pool_keys.shape[0]

        if self.backend == "cudnn":
            projection_chunk = query_projection_chunk_size or query_hidden.shape[1]
            queries = torch.cat([self.wq_b(chunk) for chunk in query_resid.split(projection_chunk, dim=1)], dim=1)
            queries = queries.view(1, -1, self.n_heads, self.head_dim)
            weights = torch.cat(
                [
                    self.weights_proj(chunk)
                    for chunk in query_hidden.split(min(self.weights_projection_tile, projection_chunk), dim=1)
                ],
                dim=1,
            )
            scores = cudnn_indexer_scores(
                queries,
                pool_keys,
                weights,
                query_positions,
                pool_size=self.index_kpool,
                scale=self.softmax_scale * (self.n_heads**-0.5),
            )
        else:
            queries = self.wq_b(query_resid).view(1, -1, self.n_heads, self.head_dim)
            with torch.autocast(device_type=queries.device.type, enabled=False):
                scores = torch.einsum("bqhd,pd->bqhp", queries.float(), pool_keys.float())
            scores = F.relu(scores * self.softmax_scale)
            # Keep the narrow BF16 projection at the validated query tile shape.
            if query_hidden.shape[1] > self.weights_projection_tile:
                weights = torch.cat(
                    [self.weights_proj(chunk) for chunk in query_hidden.split(self.weights_projection_tile, dim=1)],
                    dim=1,
                )
            else:
                weights = self.weights_proj(query_hidden)
            weights = weights.float() * (self.n_heads**-0.5)
            with torch.autocast(device_type=queries.device.type, enabled=False):
                scores = torch.einsum("bqh,bqhp->bqp", weights, scores)
        if complete_pools:
            pool_end = pool_indices[:, -1]
            visible = pool_end.view(1, 1, -1) <= query_positions.view(1, -1, 1)
            scores = scores.masked_fill(~visible, torch.finfo(scores.dtype).min)
            select_k = min(self.index_topk // self.index_kpool, complete_pools)
            selected = scores.topk(select_k, dim=-1).indices
            selected_valid = visible.expand_as(scores).gather(-1, selected)
            raw = pool_indices[selected].flatten(-2)
            raw = raw.masked_fill(~selected_valid.unsqueeze(-1).expand_as(pool_indices[selected]).flatten(-2), -1)
        else:
            raw = torch.empty((1, query_hidden.shape[1], 0), dtype=torch.long, device=query_hidden.device)

        output_width = self.index_topk
        if self.always_select_tail and self.index_kpool > 1:
            tail_count = (query_positions + 1).remainder(self.index_kpool)
            tail_start = query_positions + 1 - tail_count
            offsets = torch.arange(self.index_kpool - 1, device=query_hidden.device)
            tail = tail_start[:, None] + offsets
            tail = tail.masked_fill(offsets[None] >= tail_count[:, None], -1).unsqueeze(0)
            raw = torch.cat((raw, tail), dim=-1)
            output_width += self.index_kpool - 1
        return F.pad(raw, (0, max(output_width - raw.shape[-1], 0)), value=-1)[..., :output_width].to(torch.int32)

    @torch.no_grad()
    def forward(
        self,
        full_hidden: torch.Tensor,
        query_hidden: torch.Tensor,
        query_resid: torch.Tensor,
        query_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Prepare one document and select indices for a query chunk.

        ``full_hidden`` is ``[1, keys, hidden]``; query tensors are ``[1,
        queries, ...]`` and positions are document-local ``[queries]``.
        Returns ``[1, queries, index_topk + kpool - 1]`` int32 indices.
        """
        pool_keys, pool_indices = self.prepare_pools(full_hidden)
        return self.select(
            query_hidden,
            query_resid,
            query_positions,
            pool_keys,
            pool_indices,
            full_hidden.shape[1],
        )

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device, init_std: float) -> None:
        """Initialize indexer projections and KPool parameters."""
        with buffer_device:
            for module in (self.wq_b, self.wk, self.weights_proj):
                nn.init.normal_(module.weight, mean=0.0, std=init_std)
            self.k_norm.reset_parameters()
            self.index_kpool_compress_ape.zero_()
            self.index_kpool_compress_gate.fill_(1.0)


def _dense_prefix_indices(
    positions: torch.Tensor, index_topk: int, pool_size: int, always_select_tail: bool
) -> torch.Tensor:
    """Enumerate every visible key when all complete causal pools fit the budget.

    Args:
        positions: Integer tensor of shape [queries] holding document-local
            query positions.
        index_topk: Maximum number of tokens selected from complete pools.
        pool_size: Number of tokens per complete pool.
        always_select_tail: Whether to include the incomplete causal pool.

    Returns:
        Int32 tensor of shape [1, queries, index_topk + tail_width], where
        tail_width is pool_size - 1 when always_select_tail is set and 0
        otherwise. Each row holds an ascending
        valid prefix and -1 padding. The caller establishes that the complete
        pool count of every query is no greater than index_topk // pool_size.
    """
    width = index_topk + (pool_size - 1 if always_select_tail else 0)
    keys = torch.arange(width, dtype=torch.int32, device=positions.device)
    visible = positions + 1
    if not always_select_tail:
        visible = visible.div(pool_size, rounding_mode="floor") * pool_size
    return (
        keys.view(1, 1, -1)
        .expand(1, positions.numel(), -1)
        .masked_fill(keys.view(1, 1, -1) >= visible.view(1, -1, 1), -1)
    )


class Glm5NextSparseAttention(nn.Module):
    """NoPE MLA whose visibility is selected by the GLM KPool indexer."""

    query_chunk_size = 32
    indexer_query_chunk_size = 2048
    # FP32 score workspace bound of one indexer chunk.
    indexer_score_workspace_bytes = 256 * 1024**2
    # Indexer chunks above this size are rounded down to a power of two.
    indexer_chunk_pow2_threshold = 512

    def __init__(self, config: Glm5NextTextConfig, layer_idx: int, backend: Glm5NextBackendConfig) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.backend = backend
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.qk_head_dim = config.qk_nope_head_dim
        self.v_head_dim = config.v_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.scaling = self.qk_head_dim**-0.5
        if backend.attn == "cudnn" and self.kv_lora_rank != 512:
            raise ValueError(f"GLM-5.3 cuDNN sparse attention requires kv_lora_rank=512, got {self.kv_lora_rank}.")
        if backend.attn == "cudnn" and config.attention_dropout != 0.0:
            raise ValueError(
                "GLM-5.3 cuDNN sparse attention does not support attention dropout; "
                f"got attention_dropout={config.attention_dropout}."
            )
        dtype = get_dtype(getattr(config, "torch_dtype", None), torch.bfloat16)
        self.q_a_proj = nn.Linear(config.hidden_size, self.q_lora_rank, bias=config.attention_bias, dtype=dtype)
        self.q_a_layernorm = Glm5NextRMSNorm(self.q_lora_rank, config.rms_norm_eps, dtype)
        self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False, dtype=dtype)
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size, self.kv_lora_rank, bias=config.attention_bias, dtype=dtype
        )
        self.kv_a_layernorm = Glm5NextRMSNorm(self.kv_lora_rank, config.rms_norm_eps, dtype)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_head_dim + self.v_head_dim),
            bias=False,
            dtype=dtype,
        )
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, config.hidden_size, bias=False, dtype=dtype)
        self.indexer = Glm5NextKPoolIndexer(config, layer_idx, dtype, backend=backend.indexer)
        self._cp_mesh = None

    def setup_cp_attention(self, cp_mesh) -> None:
        """Attach the CP mesh used for differentiable full-sequence gathering."""
        self._cp_mesh = cp_mesh

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        packed_context: Glm5NextPackedContext,
        padding_mask: torch.Tensor | None = None,
        **_: Any,  # noqa: ANN401
    ) -> torch.Tensor:
        """Run document-isolated sparse attention for this rank's queries.

        Keys come from the full document, so under CP the local states are
        all-gathered along the sequence with a gradient-summing backward.

        Args:
            hidden_states: Tensor of shape [batch, local_sequence, hidden],
                this rank's contiguous interval of the CP-padded sequence.
            packed_context: Global document layout. ``doc_ids`` is an integer
                tensor of shape [batch, padded_global_sequence], replicated
                across CP ranks, with nonpositive values at padding;
                ``seq_start`` is this rank's global query offset.
            padding_mask: Optional Boolean tensor of shape [batch,
                local_sequence], with True marking padding.

        Returns:
            Tensor of shape [batch, local_sequence, hidden], zero at padding
            and at tokens outside positive-id documents.
        """
        if packed_context is None:
            raise ValueError("GLM-5.3 sparse attention requires a packed document context")
        if packed_context.cp_enabled:
            if self._cp_mesh is None:
                raise RuntimeError("GLM-5.3 DSA received a CP batch before apply_cp attached its mesh")
            full_hidden = all_gather_sequence(hidden_states, self._cp_mesh.get_group(), dim=1)
        else:
            full_hidden = hidden_states
        if self.backend.attn == "cudnn":
            output = self._forward_packed_cudnn(full_hidden, packed_context, hidden_states.shape[1])
            if packed_context.cp_enabled:
                output = output + all_gather_backward_anchor(full_hidden)
            if padding_mask is not None:
                output = output.masked_fill(padding_mask.unsqueeze(-1), 0)
            return output
        output = torch.zeros_like(hidden_states)
        local_start = packed_context.seq_start
        local_end = local_start + hidden_states.shape[1]
        for row in range(hidden_states.shape[0]):
            for doc_start, doc_end in packed_context.row_document_ranges(row):
                query_start, query_end = max(doc_start, local_start), min(doc_end, local_end)
                if query_end <= query_start:
                    continue
                doc = full_hidden[row : row + 1, doc_start:doc_end]
                local_query_start = query_start - doc_start
                local_query_end = query_end - doc_start
                doc_output = self._forward_document(doc, local_query_start, local_query_end)
                out_start = query_start - local_start
                output[row : row + 1, out_start : out_start + doc_output.shape[1]] = doc_output
        if packed_context.cp_enabled:
            # A short packed sample can leave this contiguous CP interval with
            # no valid queries. Keep the differentiable all-gather connected to
            # the local output so every CP rank launches its backward AllReduce.
            output = output + all_gather_backward_anchor(full_hidden)
        if padding_mask is not None:
            output = output.masked_fill(padding_mask.unsqueeze(-1), 0)
        return output

    def _forward_document(self, full_hidden: torch.Tensor, query_start: int, query_end: int) -> torch.Tensor:
        """Execute sparse attention for a local query interval of one full document.

        Args:
            full_hidden: Unpadded document states with shape ``[1, key_tokens, hidden]``.
            query_start: Inclusive document-local index of the first local query.
            query_end: Exclusive document-local index of the final local query.

        Returns:
            Projected attention output with shape
            ``[1, query_end - query_start, hidden]``.
        """
        length = full_hidden.shape[1]
        latent = self.kv_a_layernorm(self.kv_a_proj_with_mqa(full_hidden))
        pool_keys, pool_indices = self.indexer.prepare_pools(full_hidden)
        expanded = self.kv_b_proj(latent).view(1, length, self.num_heads, self.qk_head_dim + self.v_head_dim)
        key, value = expanded.split([self.qk_head_dim, self.v_head_dim], dim=-1)
        key, value = key.transpose(1, 2), value.transpose(1, 2)
        chunks = []
        for start in range(query_start, query_end, self.query_chunk_size):
            end = min(start + self.query_chunk_size, query_end)
            query_hidden = full_hidden[:, start:end]
            q_resid = self.q_a_layernorm(self.q_a_proj(query_hidden))
            query = self.q_b_proj(q_resid).view(1, end - start, self.num_heads, self.qk_head_dim).transpose(1, 2)
            positions = torch.arange(start, end, device=full_hidden.device)
            indices = self.indexer.select(
                query_hidden,
                q_resid,
                positions,
                pool_keys,
                pool_indices,
                length,
            )
            valid = indices.ge(0) & indices.lt(length)
            safe = indices.clamp(0, length - 1)
            selected_counts = torch.zeros((1, end - start, length), dtype=torch.int32, device=full_hidden.device)
            selected_counts.scatter_add_(-1, safe.long(), valid.to(torch.int32))
            selected = selected_counts.ne(0)
            attn = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=selected.unsqueeze(1),
                dropout_p=self.config.attention_dropout if self.training else 0.0,
                scale=self.scaling,
            )
            chunks.append(attn.transpose(1, 2).reshape(1, end - start, -1))
        return self.o_proj(torch.cat(chunks, dim=1))

    def _forward_packed_cudnn(
        self,
        full_hidden: torch.Tensor,
        packed_context: Glm5NextPackedContext,
        local_sequence_length: int,
    ) -> torch.Tensor:
        """Batch document-isolated attention after gathering global hidden states.

        Preserve the original per-document K/V projection, indexer and query
        projection order and shapes. Concatenate only the attention inputs.

        Args:
            full_hidden: CUDA tensor of shape [batch, padded_global_sequence,
                hidden], all-gathered across CP ranks (the local tensor when
                CP is disabled).
            packed_context: Global document layout. ``doc_ids`` has shape
                [batch, padded_global_sequence]; ``seq_start`` is this rank's
                global query offset.
            local_sequence_length: Number of tokens owned by this CP rank.

        Returns:
            Tensor of shape [batch, local_sequence, hidden], zero at tokens
            outside positive-id documents. The caller applies the padding
            mask.
        """
        if not is_cudnn_sparse_attention_available():
            raise RuntimeError("Packed cuDNN attention requires the FlashMLA/cuDNN runtimes.")
        weight = self.kv_b_proj.weight.view(self.num_heads, self.qk_head_dim + self.v_head_dim, self.kv_lora_rank)
        w_kc, w_vc = weight.split([self.qk_head_dim, self.v_head_dim], dim=1)
        local_start = packed_context.seq_start
        local_end = local_start + local_sequence_length
        output = torch.zeros_like(full_hidden[:, local_start:local_end])
        for row in range(full_hidden.shape[0]):
            queries = []
            selected = []
            latents = []
            intervals = []
            key_offset = 0
            for doc_start, doc_end in packed_context.row_document_ranges(row):
                start, end = max(doc_start, local_start), min(doc_end, local_end)
                if end <= start:
                    continue
                begin = start - local_start
                length = end - start
                document = full_hidden[row : row + 1, doc_start:doc_end]
                query_hidden = document[:, start - doc_start : end - doc_start]
                latent = self.kv_a_layernorm(self.kv_a_proj_with_mqa(document))
                pool_keys, pool_indices = self.indexer.prepare_pools(document)
                q_resid = self.q_a_layernorm(self.q_a_proj(query_hidden))
                indices = self._select_document_indices_cudnn(
                    query_hidden,
                    q_resid,
                    pool_keys,
                    pool_indices,
                    start - doc_start,
                    end - doc_start,
                    doc_end - doc_start,
                )
                query = self.q_b_proj(q_resid).view(1, length, self.num_heads, self.qk_head_dim)
                queries.append(torch.einsum("bqhd,hdc->bqhc", query, w_kc.to(query.dtype)).squeeze(0))
                latents.append(latent.squeeze(0))
                selected.append(torch.where(indices >= 0, indices + key_offset, indices))
                key_offset += doc_end - doc_start
                intervals.append((begin, length))
            if not intervals:
                continue
            query = torch.cat(queries, dim=0).contiguous()
            indices = torch.cat(selected, dim=0).contiguous()
            latent = torch.cat(latents, dim=0)
            del queries, selected, latents
            latent_output = cudnn_sparse_attention(
                query,
                latent.unsqueeze(1).contiguous(),
                indices,
                self.scaling,
                all_rows_nonempty=self.indexer.always_select_tail,
            )
            chunks = latent_output.split([length for _, length in intervals], dim=0)
            for chunk, (begin, length) in zip(chunks, intervals, strict=True):
                attention_output = torch.einsum("qhc,hvc->qhv", chunk, w_vc.to(chunk.dtype))
                output[row : row + 1, begin : begin + length] = self.o_proj(attention_output.reshape(1, length, -1))
        return output

    def _select_document_indices_cudnn(
        self,
        query_hidden: torch.Tensor,
        q_resid: torch.Tensor,
        pool_keys: torch.Tensor,
        pool_indices: torch.Tensor,
        query_start: int,
        query_end: int,
        length: int,
    ) -> torch.Tensor:
        """Select document-local keys using the original indexer projection tiles.

        Args:
            query_hidden: Tensor of shape [1, queries, hidden], where
                queries is query_end - query_start.
            q_resid: Tensor of shape [1, queries, q_lora_rank], the
                normalized low-rank queries.
            pool_keys: Tensor of shape [complete_pools, index_head_dim].
            pool_indices: Integer tensor of shape [complete_pools,
                index_kpool] holding document-local token indices.
            query_start: First local query's position within the document.
            query_end: Exclusive document-local query end.
            length: Full document length.

        Returns:
            Contiguous int32 tensor of shape [queries, 1, selection_width]
            holding document-local key indices, where selection_width is
            index_topk + index_kpool - 1 with tail selection and index_topk
            otherwise. Invalid entries retain the -1 sentinel.
        """
        selected_indices = []

        # Bound the FP32 [queries, index_heads, pools] score tensor to indexer_score_workspace_bytes.
        # At 256K/KPool4 this retains the original 32-query score workspace.
        def chunk_size(score_heads: int) -> int:
            bytes_per_query = max(1, pool_keys.shape[0]) * score_heads * 4
            size = min(self.indexer_query_chunk_size, max(1, self.indexer_score_workspace_bytes // bytes_per_query))
            return 1 << (size.bit_length() - 1) if size > self.indexer_chunk_pow2_threshold else size

        projection_chunk = chunk_size(self.indexer.n_heads)
        indexer_chunk = projection_chunk
        if self.indexer.backend == "cudnn":
            indexer_chunk = (chunk_size(1) // projection_chunk) * projection_chunk
        for start in range(query_start, query_end, indexer_chunk):
            end = min(start + indexer_chunk, query_end)
            positions = torch.arange(start, end, device=query_hidden.device)
            # Skip only complete original chunks; sparse GEMM shapes stay unchanged.
            if end // self.indexer.index_kpool <= self.indexer.index_topk // self.indexer.index_kpool:
                indices = _dense_prefix_indices(
                    positions,
                    self.indexer.index_topk,
                    self.indexer.index_kpool,
                    self.indexer.always_select_tail,
                )
            else:
                indices = self.indexer.select(
                    query_hidden[:, start - query_start : end - query_start],
                    q_resid[:, start - query_start : end - query_start],
                    positions,
                    pool_keys,
                    pool_indices,
                    length,
                    query_projection_chunk_size=projection_chunk,
                )
            selected_indices.append(indices.squeeze(0).unsqueeze(1))

        return torch.cat(selected_indices, dim=0).contiguous()

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device, init_std: float) -> None:
        """Initialize MLA and indexer parameters."""
        with buffer_device:
            for module in (self.q_a_proj, self.q_b_proj, self.kv_a_proj_with_mqa, self.kv_b_proj, self.o_proj):
                nn.init.normal_(module.weight, mean=0.0, std=init_std)
            self.q_a_layernorm.reset_parameters()
            self.kv_a_layernorm.reset_parameters()
        self.indexer.init_weights(buffer_device, init_std)


class Glm5NextDecoderLayer(nn.Module):
    """One mHC decoder block with KDA/DSA and dense/MoE feed-forward."""

    def __init__(
        self,
        config: Glm5NextTextConfig,
        layer_idx: int,
        moe_config: MoEConfig,
        backend: Glm5NextBackendConfig,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.block_type = config.layer_types[layer_idx]
        self.is_linear_attn = self.block_type == "linear_attention"
        self.is_moe_layer = config.mlp_layer_types[layer_idx] == "sparse"
        self.self_attn = (
            Glm5NextLinearAttention(config, layer_idx, compile_norm=backend.compile_norm)
            if self.is_linear_attn
            else Glm5NextSparseAttention(config, layer_idx, backend)
        )
        dtype = get_dtype(getattr(config, "torch_dtype", None), torch.bfloat16)
        self.mlp = (
            MoE(moe_config, backend)
            if self.is_moe_layer
            else MLP(
                config.hidden_size,
                config.intermediate_size,
                backend.linear,
                dtype=dtype,
                swiglu_limit=config.swiglu_limit,
            )
        )
        self.input_layernorm = Glm5NextRMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype, compile_norm=backend.compile_norm
        )
        self.post_attention_layernorm = Glm5NextRMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype, compile_norm=backend.compile_norm
        )
        self.attn_hc = Glm5NextHyperConnection(config, sinkhorn_backend=backend.sinkhorn, compile_hc=backend.compile_hc)
        self.ffn_hc = Glm5NextHyperConnection(config, sinkhorn_backend=backend.sinkhorn, compile_hc=backend.compile_hc)
        self._expand_core = hc_cores(backend.compile_hc).expand

    def forward(
        self,
        hidden_streams: torch.Tensor,
        *,
        packed_context: Glm5NextPackedContext,
        padding_mask: torch.Tensor | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> torch.Tensor:
        """Apply attention and feed-forward sublayers through two mHC mixers.

        Args:
            hidden_streams: Tensor of shape [batch, local_sequence, streams,
                hidden], where streams is ``config.hc_mult``.
            packed_context: Global document layout passed to attention;
                ``doc_ids`` has shape [batch, padded_global_sequence].
            padding_mask: Optional Boolean tensor of shape [batch,
                local_sequence], with True marking padding.
            **kwargs: Forwarded to the attention module.

        Returns:
            Tensor with ``hidden_streams``'s shape and dtype.
        """
        residual = hidden_streams
        post, comb, collapsed = self.attn_hc(hidden_streams)
        update = self.self_attn(
            self.input_layernorm(collapsed),
            packed_context=packed_context,
            padding_mask=padding_mask,
            **kwargs,
        )
        hidden_streams = self._expand_core(update, residual, post, comb)
        residual = hidden_streams
        post, comb, collapsed = self.ffn_hc(hidden_streams)
        update = self.post_attention_layernorm(collapsed)
        update = self.mlp(update, padding_mask) if self.is_moe_layer else self.mlp(update)
        return self._expand_core(update, residual, post, comb)

    def update_moe_gate_bias(self) -> None:
        """Update the correction bias for this layer's learned MoE router."""
        if self.is_moe_layer:
            moe = unwrap_checkpoint_wrapper(self.mlp)
            if isinstance(moe, MoE) and moe.gate.bias_update_factor > 0:
                moe.gate.update_bias()

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device, init_std: float) -> None:
        """Initialize all decoder children."""
        self.input_layernorm.reset_parameters()
        self.post_attention_layernorm.reset_parameters()
        self.attn_hc.init_weights(buffer_device, init_std)
        self.ffn_hc.init_weights(buffer_device, init_std)
        self.self_attn.init_weights(buffer_device, init_std)
        self.mlp.init_weights(buffer_device, init_std)


__all__ = [
    "Glm5NextDecoderLayer",
    "Glm5NextHyperConnection",
    "Glm5NextKPoolIndexer",
    "Glm5NextLinearAttention",
    "Glm5NextRMSNorm",
    "Glm5NextSparseAttention",
]
