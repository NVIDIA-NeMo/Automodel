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

import math
from dataclasses import dataclass
from typing import Literal, Protocol

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.tensor import DTensor, distribute_tensor

from nemo_automodel.components.attention.utils import (
    initialize_attn_module_and_func,
    postprocess_output_for_attn,
    preprocess_args_and_kwargs_for_attn,
)
from nemo_automodel.components.models.common import (
    HAVE_TE,
    BackendConfig,
    initialize_linear_module,
    initialize_rms_norm_module,
)
from nemo_automodel.components.models.nemotron_v3.mamba_scan import _keep_saved_tensor, split_conv1d_scan
from nemo_automodel.shared.utils import dtype_from_str as get_dtype

# Elements of the projected states that the Triton kernels of the Mamba2 training scan (mamba_ssm) can address:
# their offsets into that tensor are 32-bit.
_MAMBA_SCAN_MAX_ELEMENTS = 2**31 - 1


def _check_mamba_scan_size(projected_states: torch.Tensor) -> None:
    """Reject projected states that are too large for the kernels of the Mamba2 training scan.

    With 2**31 elements or more the scan reads and writes outside its tensors: an illegal memory access when
    the mixer runs alone, a huge gradient norm followed by NaN losses in a training run.

    Args:
        projected_states: Output of the input projection as the scan receives it, of shape
            [batch, seq_len, projection_size].

    Raises:
        ValueError: If the tensor holds more than ``_MAMBA_SCAN_MAX_ELEMENTS`` elements.
    """
    if projected_states.numel() > _MAMBA_SCAN_MAX_ELEMENTS:
        batch_size, seq_len, projection_size = projected_states.shape
        raise ValueError(
            f"The Mamba scan received {batch_size} x {seq_len} x {projection_size} = {projected_states.numel()} "
            f"projected elements, more than the {_MAMBA_SCAN_MAX_ELEMENTS} its kernels can address. Use fewer "
            "tokens per micro-batch."
        )


def _full_tensor_if_dtensor(tensor: torch.Tensor) -> torch.Tensor:
    if isinstance(tensor, DTensor):
        tensor = tensor.full_tensor()
    return tensor.clone()


class NemotronV3Attention(nn.Module):
    """GQA attention for NemotronV3 (no RoPE), compatible with TE/SDPA backends."""

    def __init__(self, config, backend: BackendConfig | None = None):
        super().__init__()
        self.backend = backend or BackendConfig()

        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.attention_bias = getattr(config, "attention_bias", False)
        self.attention_dropout = getattr(config, "attention_dropout", 0.0)
        self.initializer_range = getattr(config, "initializer_range", 0.02)
        # Cached for debug-print role disambiguation (backbone vs mtp sublayer).
        self.num_hidden_layers = int(getattr(config, "num_hidden_layers", 0))

        dtype = get_dtype(getattr(config, "torch_dtype", None), torch.bfloat16)
        self.q_proj = initialize_linear_module(
            self.backend.linear,
            self.hidden_size,
            self.num_attention_heads * self.head_dim,
            self.attention_bias,
            dtype=dtype,
        )
        self.k_proj = initialize_linear_module(
            self.backend.linear,
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            self.attention_bias,
            dtype=dtype,
        )
        self.v_proj = initialize_linear_module(
            self.backend.linear,
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            self.attention_bias,
            dtype=dtype,
        )
        self.o_proj = initialize_linear_module(
            self.backend.linear,
            self.num_attention_heads * self.head_dim,
            self.hidden_size,
            self.attention_bias,
            dtype=dtype,
        )

        softmax_scale = self.head_dim**-0.5
        self.attn_module, self.attn_func = initialize_attn_module_and_func(
            attn_impl=self.backend.attn,
            num_attention_heads=self.num_attention_heads,
            num_qk_channels=self.head_dim,
            num_v_channels=self.head_dim,
            softmax_scale=softmax_scale,
            num_gqa_groups=self.num_key_value_heads,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        layer_idx: int | None = None,
        **attn_kwargs,
    ) -> torch.Tensor:
        if hidden_states.dim() == 2:
            qkv_format = "thd"
            num_tokens = hidden_states.shape[0]
        else:
            qkv_format = "bshd"
            bsz, seqlen, _ = hidden_states.size()

        q, k, v = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)

        # Inference path: KV cache with SDPA
        if past_key_values is not None:
            q = q.view(bsz, seqlen, self.num_attention_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, seqlen, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, seqlen, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            if layer_idx is not None:
                k, v = past_key_values.update(k, v, layer_idx)
            is_causal = attention_mask is None and q.shape[2] > 1 and q.shape[2] == k.shape[2]
            output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attention_mask,
                dropout_p=self.attention_dropout if self.training else 0.0,
                is_causal=is_causal,
                enable_gqa=self.num_key_value_heads != self.num_attention_heads,
            )
            output = output.transpose(1, 2).contiguous()
            output = output.view(bsz, seqlen, self.num_attention_heads * self.head_dim)
            return self.o_proj(output)

        # Training path: backend-aware attention (TE or SDPA)
        if qkv_format == "thd":
            q = q.view(num_tokens, self.num_attention_heads, self.head_dim)
            k = k.view(num_tokens, self.num_key_value_heads, self.head_dim)
            v = v.view(num_tokens, self.num_key_value_heads, self.head_dim)
        else:
            q = q.view(bsz, seqlen, self.num_attention_heads, self.head_dim)
            k = k.view(bsz, seqlen, self.num_key_value_heads, self.head_dim)
            v = v.view(bsz, seqlen, self.num_key_value_heads, self.head_dim)

        q, k, v, _attn_kwargs = preprocess_args_and_kwargs_for_attn(
            q, k, v, attention_mask, self.backend.attn, **attn_kwargs
        )
        output = self.attn_func(q, k, v, **_attn_kwargs)
        output = postprocess_output_for_attn(output, self.backend.attn)
        flatten_dim = 2 if qkv_format == "bshd" else 1
        output = self.o_proj(output.flatten(flatten_dim))
        return output

    @torch.no_grad()
    def init_weights(
        self,
        num_hidden_layers: int,
        rescale_prenorm_residual: bool = True,
        buffer_device: torch.device | None = None,
    ) -> None:
        """Initialize attention projections after materialization, preserving storage dtype.

        Args:
            num_hidden_layers: Layer count used to rescale the output projection.
            rescale_prenorm_residual: Whether to divide output weights by sqrt(layer count).
            buffer_device: Device context for initialization. Each projection's weight
                matrix and optional bias vector are overwritten in place.
        """
        with buffer_device:
            for proj in [self.q_proj, self.k_proj, self.v_proj, self.o_proj]:
                nn.init.normal_(proj.weight, mean=0.0, std=self.initializer_range)
                if proj.bias is not None:
                    nn.init.zeros_(proj.bias)

            if rescale_prenorm_residual:
                self.o_proj.weight /= math.sqrt(num_hidden_layers)


class NemotronV3MambaRMSNormGated(nn.Module):
    """Gated RMSNorm for Mamba layers.

    Uses the fused triton kernel from mamba_ssm for efficiency.
    """

    def __init__(self, hidden_size: int, group_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.group_size = group_size

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn

        return rmsnorm_fn(
            x=hidden_states,
            weight=self.weight,
            bias=None,
            z=gate,
            eps=self.variance_epsilon,
            group_size=self.group_size,
            norm_before_gate=False,
        )


class NemotronV3MambaFP32Params(nn.Module):
    """Owns Nemotron V3 Mamba parameters that need fp32 storage and compute."""

    def __init__(self, num_heads: int):
        super().__init__()
        self.dt_bias = nn.Parameter(torch.ones(num_heads, dtype=torch.float32))
        A = torch.arange(1, num_heads + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(num_heads, dtype=torch.float32))
        self.D._no_weight_decay = True

    def forward(self, reference: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return SSM params through the holder's FSDP hooks."""
        del reference
        return (
            _full_tensor_if_dtensor(self.A_log),
            _full_tensor_if_dtensor(self.dt_bias),
            _full_tensor_if_dtensor(self.D),
        )


class _MambaProjectionConfig(Protocol):
    """The fields of the model configuration that a Mamba projection is built from."""

    use_bias: bool
    """Whether the projections have a bias."""
    torch_dtype: str | torch.dtype | None
    """Parameter dtype of the model; a Transformer Engine projection is built in it."""


@dataclass(kw_only=True)
class NemotronV3BackendConfig(BackendConfig):
    """Backend choices of the NemotronV3 Mamba mixer, on top of the shared ones.

    A model built with the shared ``BackendConfig`` runs with the defaults of both fields.

    Attributes:
        mamba_linear: Linear implementation of the Mamba mixer's input and output projections.
            ``"torch"`` keeps ``torch.nn.Linear`` with the output projection applied inside the scan
            kernel. ``"te"`` builds both as Transformer Engine linears: the output projection then runs
            as a module after the scan kernel and ``te_fp8`` / ``te_nvfp4`` quantize both GEMMs.
        mamba_norm_backward_grid_scale: Number of programs of the gated-RMSNorm backward kernel in the
            Mamba training scan, as a multiple of the number mamba_ssm launches (about one per streaming
            multiprocessor, each looping over thousands of rows). 1 runs mamba_ssm's own backward. Above
            1 the scan runs through ``mamba_scan.split_conv1d_scan``: the same kernels in the same order,
            with shorter row loops for this one. The output is unchanged; of the gradients only the norm
            weight's changes, in its float32 summation order. Not used with context parallelism.
    """

    mamba_linear: Literal["torch", "te"] = "torch"
    mamba_norm_backward_grid_scale: int = 1

    def __post_init__(self) -> None:
        if self.mamba_linear not in ("torch", "te"):
            raise ValueError(f"Unsupported mamba_linear={self.mamba_linear!r}; expected 'torch' or 'te'.")
        if self.mamba_linear == "te" and not HAVE_TE:
            raise ValueError("mamba_linear='te' requires Transformer Engine")
        if isinstance(self.mamba_norm_backward_grid_scale, bool) or not isinstance(
            self.mamba_norm_backward_grid_scale, int
        ):
            raise ValueError(
                f"mamba_norm_backward_grid_scale must be an integer, got {self.mamba_norm_backward_grid_scale!r}"
            )
        if self.mamba_norm_backward_grid_scale < 1:
            raise ValueError(
                f"mamba_norm_backward_grid_scale must be at least 1, got {self.mamba_norm_backward_grid_scale!r}"
            )
        super().__post_init__()


class NemotronV3Mamba2Mixer(nn.Module):
    """Mamba2 mixer for NemotronV3 (training-only, uses CUDA kernels).

    This implementation uses the fused mamba_split_conv1d_scan_combined kernel
    for maximum training efficiency. Does not support inference caching.

    Requires mamba_ssm and causal_conv1d packages.

    The input and output projections follow ``mamba_linear`` of :class:`NemotronV3BackendConfig`; a mixer
    given the shared ``BackendConfig`` runs with the defaults of that class. With ``"torch"`` (the default) both
    are ``torch.nn.Linear`` and the training path applies the output projection inside the scan kernel.
    With ``"te"`` both are Transformer Engine linears, the output projection runs as a module after the
    scan kernel, and ``te_fp8`` / ``te_nvfp4`` quantize both GEMMs like every other TE linear.

    ``backend.mamba_norm_backward_grid_scale`` above 1 runs the training scan through
    ``mamba_scan.split_conv1d_scan``, which launches the gated-RMSNorm backward kernel with that many times
    the programs. ``scan_ac_exempt`` (set per block through ``mamba_scan_ac_exempt_blocks`` of
    ``NemotronV3ForCausalLM``) keeps the scan kernel's state and the tensors an output projection applied
    after the kernel saves out of activation checkpointing, so a checkpoint recompute of the block ends
    after the input projection.

    With context parallelism the scan runs through the context-parallel transport, which applies the norm and
    the output projection as modules and has neither path: ``mamba_norm_backward_grid_scale`` does not apply
    there, and a mixer with ``scan_ac_exempt`` raises in its forward instead of silently recomputing what it
    was told to keep.
    """

    def __init__(self, config, layer_idx: int, backend: BackendConfig | None = None):
        super().__init__()
        self.layer_idx = layer_idx
        if isinstance(backend, NemotronV3BackendConfig):
            mamba_linear = backend.mamba_linear
            self.norm_backward_grid_scale = backend.mamba_norm_backward_grid_scale
        else:
            # The shared ``BackendConfig`` has no Mamba field: the defaults apply.
            mamba_linear = "torch"
            self.norm_backward_grid_scale = 1
        # Set by ``NemotronV3ForCausalLM`` through ``mamba_scan_ac_exempt_blocks``.
        self.scan_ac_exempt = False

        # Model dimensions
        self.hidden_size = config.hidden_size
        self.num_heads = config.mamba_num_heads
        self.head_dim = config.mamba_head_dim
        self.ssm_state_size = config.ssm_state_size
        self.n_groups = config.n_groups
        self.chunk_size = config.chunk_size

        # Derived dimensions
        self.intermediate_size = self.num_heads * self.head_dim
        self.conv_dim = self.intermediate_size + 2 * self.n_groups * self.ssm_state_size

        # Conv1d config
        self.conv_kernel_size = config.conv_kernel
        self.use_conv_bias = config.use_conv_bias
        self.activation = config.mamba_hidden_act

        # Time step limits
        self.time_step_limit = config.time_step_limit
        self.time_step_min = config.time_step_min
        self.time_step_max = config.time_step_max
        self.time_step_floor = config.time_step_floor

        # Layers
        # Input projection: projects to [gate, x, B, C, dt]
        projection_size = self.intermediate_size + self.conv_dim + self.num_heads
        self.in_proj = self._build_projection(mamba_linear, self.hidden_size, projection_size, config)

        # Conv1d for sequence mixing
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=self.use_conv_bias,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )

        # SSM parameters
        self._fp32_params = NemotronV3MambaFP32Params(self.num_heads)

        # Gated RMSNorm
        self.norm = NemotronV3MambaRMSNormGated(
            self.intermediate_size,
            eps=config.layer_norm_epsilon,
            group_size=self.intermediate_size // self.n_groups,
        )

        # Output projection
        self.out_proj = self._build_projection(mamba_linear, self.intermediate_size, self.hidden_size, config)

        # Context parallelism — set post-construction by the parallelizer
        self.cp = None

    @staticmethod
    def _build_projection(
        mamba_linear: Literal["torch", "te"],
        in_features: int,
        out_features: int,
        config: _MambaProjectionConfig,
    ) -> nn.Module:
        """Build one Mamba projection of shape ``[out_features, in_features]``.

        Args:
            mamba_linear: ``NemotronV3BackendConfig.mamba_linear``.
            in_features: Width of the projection input.
            out_features: Width of the projection output.
            config: Model configuration; ``use_bias`` and ``torch_dtype`` are read.

        Returns:
            ``torch.nn.Linear`` with PyTorch's default construction for ``"torch"`` (unchanged
            initialization stream), otherwise the module built by ``initialize_linear_module``.
        """
        if mamba_linear == "torch":
            return nn.Linear(in_features, out_features, bias=config.use_bias)
        return initialize_linear_module(
            mamba_linear,
            in_features,
            out_features,
            bias=config.use_bias,
            dtype=get_dtype(config.torch_dtype, torch.bfloat16),
        )

    @property
    def dt_bias(self) -> torch.Tensor:
        return self._fp32_params.dt_bias

    @property
    def A_log(self) -> torch.Tensor:
        return self._fp32_params.A_log

    @property
    def D(self) -> torch.Tensor:
        return self._fp32_params.D

    def _get_fp32_ssm_params(
        self, reference: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._fp32_params(reference)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Forward pass with three code paths.

        Path A (training): past_key_values is None → fully-fused kernel.
        Path B (prefill): past_key_values present, seq_len > 1 → unfused scan + cache init.
        Path C (decode): past_key_values present, seq_len == 1, has_previous_state → single-step update.

        Args:
            hidden_states: Input tensor of shape (batch, seq_len, hidden_size)
            attention_mask: Optional attention mask (applied to padding)
            past_key_values: Optional NemotronHybridCache instance.
            cache_position: Token positions for cache updates.

        Returns:
            Output tensor of shape (batch, seq_len, hidden_size)
        """
        squeezed = hidden_states.dim() == 2
        if squeezed:
            hidden_states = hidden_states.unsqueeze(0)

        batch_size, seq_len, _ = hidden_states.shape

        use_cache = past_key_values is not None
        use_precomputed_states = (
            use_cache
            and past_key_values.has_previous_state
            and seq_len == 1
            and cache_position is not None
            and cache_position[0] > 0
        )

        # Build seq_idx for Mamba kernel (marks sequence boundaries for packing / CP).
        seq_idx = kwargs.get("seq_idx", None)
        if seq_idx is None and "cu_seqlens" in kwargs:
            # [FIX mbs>1 THD] hidden_states use the PADDED layout (each packed bin padded
            # to packed_sequence_size), so seq_idx must segment with cu_seqlens_PADDED.
            # The real (contiguous) cu_seqlens is misaligned at mbs>1 — mamba's SSD scan
            # would carry state across bin boundaries (bin-k pad + bin-(k+1) start lumped
            # into one sub-seq), corrupting the hidden states. At mbs=1 only trailing pad
            # mismatches (harmless), which is why packing previously required lbs==1.
            cu_seqlens = kwargs.get("cu_seqlens_padded")
            if cu_seqlens is None:
                cu_seqlens = kwargs["cu_seqlens"]
            cp_size = self.cp.cp_size if self.cp is not None else 1
            if hidden_states.dim() == 3 and batch_size > 1:
                # BSHD with B > 1 (e.g. default-collater validation): the cu_seqlens
                # derived from a 2D attention_mask is global (cumsum across rows), not
                # per-row. mamba_ssm asserts seq_idx.shape == (B, S) and processes each
                # row independently, so treat each row as a single sub-sequence. (Gating
                # on ``cu_seqlens`` being present is load-bearing: plain batched BSHD
                # passes no cu_seqlens, so seq_idx stays None and the kernel handles the
                # batched / CP-gathered sequence itself — forcing zeros here breaks
                # BSHD context-parallel, where the kernel sees the gathered length.)
                seq_idx = torch.zeros(batch_size, seq_len, device=hidden_states.device, dtype=torch.int32)
            else:
                # cu_seqlens from the THD batch is GLOBAL (pre-TE-partitioning).
                # When CP is active, the mamba kernel receives the global sequence
                # (after all-to-all gather).  Scale total_len by cp_size so that
                # seq_idx has the correct global length.
                total_len = (hidden_states.shape[1] if hidden_states.dim() == 3 else hidden_states.shape[0]) * cp_size
                positions = torch.arange(total_len, device=hidden_states.device)
                # ``right=True`` so a position equal to a boundary (the first token of
                # a new sub-seq, position == cu_seqlens[k]) maps to ``k``, not ``k-1``.
                # Without this mamba's SSD scan resets state one token late at every
                # sub-seq boundary — the first token of a new sub-seq sees the
                # previous sub-seq's accumulated state.
                seq_idx = torch.searchsorted(cu_seqlens[1:], positions, right=True).unsqueeze(0).to(torch.int32)

        # --- Path A: Training (no cache) → fused kernel ---
        if not use_cache:
            from mamba_ssm.ops.triton.ssd_combined import mamba_split_conv1d_scan_combined

            if attention_mask is not None:
                hidden_states = hidden_states * attention_mask.unsqueeze(-1)

            projected_states = self.in_proj(hidden_states)

            dt_limit_kwargs = {} if self.time_step_limit == (0.0, float("inf")) else {"dt_limit": self.time_step_limit}

            if self.cp is not None:
                if self.scan_ac_exempt:
                    raise ValueError(
                        "mamba_scan_ac_exempt_blocks is not supported with context parallelism: the "
                        "context-parallel Mamba scan has no checkpoint-exempt path and would recompute the "
                        "scan and the output projection. Remove it."
                    )
                # ``MambaContextParallel`` uses a non-None ``cu_seqlens`` to
                # select its packed 2D THD transport. SDPA/flex attention
                # keeps qkv_format="thd" inputs in 3D BSHD, where the CP
                # transport must instead reorder along the sequence dimension.
                # Keep global cu_seqlens above for constructing seq_idx, but
                # only pass it to the transport for genuinely squeezed THD.
                cu_seqlens_cp = kwargs.get("cu_seqlens") if squeezed else None
                # CP reorder helpers expect 2D [T, H] when cu_seqlens is provided (THD format).
                # The mixer unsqueezes 2D input to [1, T, H] above, so squeeze back for CP methods.
                if squeezed and cu_seqlens_cp is not None:
                    projected_states = projected_states.squeeze(0)
                projected_states = self.cp.pre_conv_ssm(projected_states, cu_seqlens=cu_seqlens_cp)
                if squeezed and cu_seqlens_cp is not None:
                    projected_states = projected_states.unsqueeze(0).contiguous()
                _check_mamba_scan_size(projected_states)
                A_log, dt_bias, D = self._get_fp32_ssm_params(projected_states)
                A = -torch.exp(self.cp.get_A_log(A_log).float())

                out = mamba_split_conv1d_scan_combined(
                    projected_states,
                    self.cp.get_conv1d_weight(),
                    self.cp.get_conv1d_bias(),
                    self.cp.get_dt_bias(dt_bias),
                    A,
                    D=self.cp.get_D(D),
                    chunk_size=self.chunk_size,
                    seq_idx=seq_idx,
                    activation=self.activation,
                    rmsnorm_weight=None,
                    outproj_weight=None,
                    headdim=self.head_dim,
                    ngroups=self.cp.n_groups_local,
                    norm_before_gate=False,
                    return_final_states=False,
                    **dt_limit_kwargs,
                )
                if out.ndim == 4:
                    out = out.reshape(out.shape[0], out.shape[1], -1)

                # Squeeze back to 2D for post_conv_ssm when in THD mode.
                if squeezed and cu_seqlens_cp is not None:
                    out = out.squeeze(0)
                out = self.cp.post_conv_ssm(out, cu_seqlens=cu_seqlens_cp)
                if squeezed and cu_seqlens_cp is not None:
                    out = out.unsqueeze(0)
                out = self.norm(out, gate=None)
                out = self.out_proj(out)
                if squeezed:
                    out = out.squeeze(0)
                return out
            else:
                _check_mamba_scan_size(projected_states)
                A_log, dt_bias, D = self._get_fp32_ssm_params(projected_states)
                A = -torch.exp(A_log.float())
                # Adapters and sharded wrappers must execute their module forward/hooks.
                fuse_out_proj = type(self.out_proj) is nn.Linear

                if self.norm_backward_grid_scale > 1 or self.scan_ac_exempt:
                    out = split_conv1d_scan(
                        projected_states,
                        self.conv1d.weight.squeeze(1),
                        self.conv1d.bias,
                        dt_bias,
                        A,
                        D,
                        chunk_size=self.chunk_size,
                        seq_idx=seq_idx,
                        dt_limit=tuple(self.time_step_limit),
                        activation=self.activation,
                        rmsnorm_weight=self.norm.weight,
                        rmsnorm_eps=self.norm.variance_epsilon,
                        outproj_weight=self.out_proj.weight if fuse_out_proj else None,
                        outproj_bias=self.out_proj.bias if fuse_out_proj else None,
                        headdim=self.head_dim,
                        ngroups=self.n_groups,
                        norm_backward_grid_scale=self.norm_backward_grid_scale,
                        checkpoint_exempt=self.scan_ac_exempt,
                    )
                else:
                    out = mamba_split_conv1d_scan_combined(
                        projected_states,
                        self.conv1d.weight.squeeze(1),
                        self.conv1d.bias,
                        dt_bias,
                        A,
                        D=D,
                        chunk_size=self.chunk_size,
                        seq_idx=seq_idx,
                        activation=self.activation,
                        rmsnorm_weight=self.norm.weight,
                        rmsnorm_eps=self.norm.variance_epsilon,
                        outproj_weight=self.out_proj.weight if fuse_out_proj else None,
                        outproj_bias=self.out_proj.bias if fuse_out_proj else None,
                        headdim=self.head_dim,
                        ngroups=self.n_groups,
                        norm_before_gate=False,
                        return_final_states=False,
                        **dt_limit_kwargs,
                    )
                if not fuse_out_proj:
                    if self.scan_ac_exempt:
                        # Only the innermost pair of saved-tensor hooks applies, so the projection's saved
                        # tensors bypass the hooks of an enclosing activation checkpoint: they stay alive,
                        # and the checkpoint's recompute, which already skips the scan kernels, ends after
                        # the input projection.
                        with torch.autograd.graph.saved_tensors_hooks(_keep_saved_tensor, _keep_saved_tensor):
                            out = self.out_proj(out)
                    else:
                        out = self.out_proj(out)
                if squeezed:
                    out = out.squeeze(0)
                return out

        # --- Path C: Decode (single token, cached state) ---
        if use_precomputed_states:
            from causal_conv1d import causal_conv1d_update
            from mamba_ssm.ops.triton.selective_state_update import selective_state_update

            if attention_mask is not None:
                hidden_states = hidden_states * attention_mask.unsqueeze(-1)

            projected_states = self.in_proj(hidden_states).squeeze(1)  # (B, proj_size)

            gate, hidden_states_B_C, dt = projected_states.split(
                [self.intermediate_size, self.conv_dim, self.num_heads], dim=-1
            )

            # Conv update (single step)
            hidden_states_B_C = causal_conv1d_update(
                hidden_states_B_C,
                past_key_values.conv_states[self.layer_idx],
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                self.activation,
            )

            groups_time_state_size = self.n_groups * self.ssm_state_size
            hidden_states_inner, B, C = torch.split(
                hidden_states_B_C,
                [self.intermediate_size, groups_time_state_size, groups_time_state_size],
                dim=-1,
            )

            # Reshape for selective_state_update
            A_log, dt_bias, D = self._get_fp32_ssm_params(hidden_states)
            A = -torch.exp(A_log.float())
            A = A[:, None, None].expand(-1, self.head_dim, self.ssm_state_size).to(dtype=torch.float32)
            dt = dt[:, :, None].expand(-1, -1, self.head_dim)
            dt_bias = dt_bias[:, None].expand(-1, self.head_dim)
            D = D[:, None].expand(-1, self.head_dim)
            B = B.view(batch_size, self.n_groups, self.ssm_state_size)
            C = C.view(batch_size, self.n_groups, self.ssm_state_size)
            hidden_states_reshaped = hidden_states_inner.view(batch_size, self.num_heads, self.head_dim)

            hidden_states_inner = selective_state_update(
                past_key_values.ssm_states[self.layer_idx],
                hidden_states_reshaped,
                dt,
                A,
                B,
                C,
                D,
                z=None,
                dt_bias=dt_bias,
                dt_softplus=True,
            )
            hidden_states_inner = hidden_states_inner.view(batch_size, self.num_heads * self.head_dim)

            # Gated RMSNorm + output projection
            out = self.norm(hidden_states_inner, gate)
            out = self.out_proj(out[:, None, :])  # unsqueeze seq dim back
            return out

        # --- Path B: Prefill (multi-token, cache init) ---
        from causal_conv1d import causal_conv1d_fn
        from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

        if attention_mask is not None:
            hidden_states = hidden_states * attention_mask.unsqueeze(-1)

        projected_states = self.in_proj(hidden_states)

        gate, hidden_states_B_C, dt = projected_states.split(
            [self.intermediate_size, self.conv_dim, self.num_heads], dim=-1
        )

        # Store conv state for future decode steps
        conv_states = F.pad(
            hidden_states_B_C.permute(0, 2, 1),
            (self.conv_kernel_size - hidden_states_B_C.shape[1], 0),
        )
        past_key_values.update_conv_state(self.layer_idx, conv_states, cache_position)

        # Full-sequence conv1d (contiguous required by causal_conv1d kernel)
        hidden_states_B_C = causal_conv1d_fn(
            x=hidden_states_B_C.transpose(1, 2).contiguous(),
            weight=self.conv1d.weight.squeeze(1),
            bias=self.conv1d.bias,
            activation=self.activation,
        ).transpose(1, 2)[:, :seq_len]
        if attention_mask is not None:
            # The conv bias makes padded positions nonzero again; zero them to keep them out of the SSM state.
            hidden_states_B_C = hidden_states_B_C * attention_mask.unsqueeze(-1).to(hidden_states_B_C.dtype)

        groups_time_state_size = self.n_groups * self.ssm_state_size
        hidden_states_inner, B, C = torch.split(
            hidden_states_B_C,
            [self.intermediate_size, groups_time_state_size, groups_time_state_size],
            dim=-1,
        )

        A_log, dt_bias, D = self._get_fp32_ssm_params(hidden_states_inner)
        A = -torch.exp(A_log.float())
        dt_limit_kwargs = {} if self.time_step_limit == (0.0, float("inf")) else {"dt_limit": self.time_step_limit}

        # Chunk SSM scan
        scan_output, ssm_state = mamba_chunk_scan_combined(
            hidden_states_inner.view(batch_size, seq_len, -1, self.head_dim),
            nn.functional.softplus(dt + dt_bias),
            A,
            B.view(batch_size, seq_len, self.n_groups, -1),
            C.view(batch_size, seq_len, self.n_groups, -1),
            chunk_size=self.chunk_size,
            D=D,
            z=None,
            seq_idx=None,
            return_final_states=True,
            **dt_limit_kwargs,
        )

        # Store SSM state for future decode steps
        if ssm_state is not None:
            past_key_values.ssm_states[self.layer_idx].copy_(ssm_state)

        scan_output = scan_output.view(batch_size, seq_len, -1)

        # Gated RMSNorm + output projection
        out = self.norm(scan_output, gate)
        out = self.out_proj(out)
        return out

    @torch.no_grad()
    def init_weights(
        self,
        num_hidden_layers: int,
        rescale_prenorm_residual: bool = True,
        buffer_device: torch.device | None = None,
    ) -> None:
        """Initialize every parameter of the mixer, whatever its storage holds.

        The model factory builds the model on the meta device and materializes it afterwards, so the values
        the constructors assign are gone when this runs and nothing may be left to a default initialization.
        Runs with the rest of the random initialization, before any weights are loaded.

        Args:
            num_hidden_layers: Layer count used to rescale the output projection.
            rescale_prenorm_residual: Whether to divide the output projection by sqrt(layer count).
            buffer_device: Device context for the values created here. Every parameter is overwritten in
                place; a sharded parameter receives this rank's part of the global value.
        """

        def _to_local(tensor):
            """Get local tensor from DTensor or return as-is."""
            if DTensor is not None and isinstance(tensor, DTensor):
                return tensor.to_local()
            return tensor

        def _local_slice(values: torch.Tensor, parameter: torch.Tensor) -> torch.Tensor:
            """Cut this rank's part of a per-head vector for a parameter that may be sharded.

            Args:
                values: Tensor of shape [num_heads] with the value of every head.
                parameter: Tensor or DTensor of global shape [num_heads].

            Returns:
                Tensor of the shape of the local shard of ``parameter``, cut from ``values`` without
                communication; ``values`` itself when ``parameter`` is not a DTensor.
            """
            if not isinstance(parameter, DTensor):
                return values
            return distribute_tensor(
                values.to(parameter.to_local().device),
                parameter.device_mesh,
                parameter.placements,
                src_data_rank=None,
            ).to_local()

        with buffer_device:
            # dt_bias: inverse softplus initialization
            # Check _no_reinit flag to avoid re-initializing if called multiple times
            if not getattr(self.dt_bias, "_no_reinit", False):
                dt_bias_local = _to_local(self.dt_bias)
                # Draw every head and cut this rank's shard. The ranks' random states are equal once a
                # sharded tensor has been drawn (the embedding is, before the blocks), so drawing only the
                # local length would give every rank the same values.
                dt = torch.exp(
                    torch.rand(self.num_heads, device=dt_bias_local.device)
                    * (math.log(self.time_step_max) - math.log(self.time_step_min))
                    + math.log(self.time_step_min)
                ).clamp(min=self.time_step_floor)
                inv_dt = dt + torch.log(-torch.expm1(-dt))
                dt_bias_local.copy_(_local_slice(inv_dt, self.dt_bias))
                self.dt_bias._no_reinit = True

            # Materialized storage is uninitialized, in practice all-zero. Left alone, the projections, the
            # convolution, the gated norm, A_log and D stay zero, the mixer returns zeros and no parameter
            # of the block ever receives a non-zero gradient. Assign what the constructors assign. The
            # projections are drawn through their ``weight`` parameter, whichever module type they are, and
            # on the parameter itself rather than on each rank's shard, so the shards of a sharded weight
            # differ.
            for projection in (self.in_proj, self.out_proj):
                # torch.nn.Linear's default: uniform in +-1 / sqrt(fan_in).
                nn.init.kaiming_uniform_(projection.weight, a=math.sqrt(5))
            self.conv1d.reset_parameters()
            nn.init.ones_(self.norm.weight)
            nn.init.ones_(self.D)
            # A_log[h] = log(h + 1) for the global head index h: a sharded parameter takes its own slice.
            a_log_values = torch.log(torch.arange(1, self.num_heads + 1, dtype=torch.float32))
            _to_local(self.A_log).copy_(_local_slice(a_log_values, self.A_log))

            # Mark A_log and D for no weight decay
            self.A_log._no_weight_decay = True
            self.D._no_weight_decay = True

            # Zero biases
            if self.in_proj.bias is not None:
                nn.init.zeros_(self.in_proj.bias)
            if self.out_proj.bias is not None:
                nn.init.zeros_(self.out_proj.bias)

            # Rescale out_proj for stable residual stream
            if rescale_prenorm_residual:
                self.out_proj.weight /= math.sqrt(num_hidden_layers)


class NemotronV3Block(nn.Module):
    """NemotronV3 decoder block (training-only, simplified).

    Pre-norm architecture: norm → mixer → residual add
    Supports hybrid layer types: Mamba, Attention, MLP, MoE
    """

    def __init__(self, config, layer_idx: int, moe_config=None, backend=None, block_type: str | None = None):
        """Initialize NemotronV3Block.

        Args:
            config: Model configuration with layers_block_type attribute
            layer_idx: Index of this layer in the model
            moe_config: MoE configuration (required for MoE layers)
            backend: Backend configuration (optional)
            block_type: Optional override for the block type. When ``None``
                (default) the type is read from
                ``config.layers_block_type[layer_idx]``. Used by callers that
                build extra blocks outside the main backbone's per-layer
                pattern (e.g. MTP sublayers at indices past
                ``num_hidden_layers``).
        """
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.residual_in_fp32 = getattr(config, "residual_in_fp32", False)

        # RMSNorm
        self.norm = initialize_rms_norm_module(
            backend.rms_norm,
            config.hidden_size,
            eps=config.layer_norm_epsilon,
            dtype=get_dtype(getattr(config, "torch_dtype", None), torch.bfloat16),
        )

        # Transformers 5.15 canonicalized the hybrid discriminators. Keep the
        # local implementation's names at the boundary so downstream routing and
        # cache logic remain unchanged.
        configured_block_type = block_type if block_type is not None else config.layers_block_type[layer_idx]
        self.block_type = {
            "linear_attention": "mamba",
            "full_attention": "attention",
        }.get(configured_block_type, configured_block_type)

        # Create mixer based on block type
        if self.block_type == "mamba":
            self.mixer = NemotronV3Mamba2Mixer(config, layer_idx=layer_idx, backend=backend)
        elif self.block_type == "attention":
            self.mixer = NemotronV3Attention(config, backend=backend)
        elif self.block_type == "mlp":
            from nemo_automodel.components.moe.layers import MLP
            from nemo_automodel.shared.utils import dtype_from_str

            dtype = dtype_from_str(config.torch_dtype, torch.bfloat16)
            self.mixer = MLP(
                dim=config.hidden_size,
                inter_dim=config.intermediate_size,
                backend=backend.linear,
                dtype=dtype,
                activation=getattr(config, "mlp_hidden_act", "relu2"),
                bias=getattr(config, "mlp_bias", False),
            )
        elif self.block_type == "moe":
            from nemo_automodel.components.moe.layers import MoE

            # Use float32 for gate computation (numerical stability)
            if backend.gate_precision is None:
                backend.gate_precision = torch.float32

            self.mixer = MoE(moe_config, backend)
        else:
            raise ValueError(f"Invalid block_type: {self.block_type}")

    @property
    def layer_type(self):
        """Map block_type to MoE parallelizer's layer_type convention."""
        if self.block_type == "attention":
            return "full_attention"
        return self.block_type

    @property
    def self_attn(self):
        """Alias for mixer, for compatibility with MoE parallelizer."""
        return self.mixer

    @property
    def mlp(self):
        """Return mixer for MoE blocks for compatibility with parallelizer."""
        if self.block_type == "moe":
            return self.mixer
        return None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        cache_position: torch.LongTensor | None = None,
        **attn_kwargs,
    ) -> torch.Tensor:
        """Forward pass through the block.

        Args:
            hidden_states: Input tensor of shape (batch, seq_len, hidden_size)
            attention_mask: Mask tensor - type depends on layer:
                - For attention: 4D causal mask [batch, 1, seq_len, seq_len]
                - For mamba: 2D padding mask [batch, seq_len]
                - For mlp/moe: None
            past_key_values: Optional NemotronHybridCache for KV/SSM caching.
            cache_position: Token position indices for cache updates.
            **attn_kwargs: Additional keyword arguments forwarded to attention layers
                only (e.g. cu_seqlens, cp_size, cp_rank for Context Parallelism).

        Returns:
            Output tensor of shape (batch, seq_len, hidden_size)
        """
        # Save residual
        residual = hidden_states

        # Pre-norm
        hidden_states = self.norm(hidden_states)

        # Optional fp32 residuals for numerical stability
        if self.residual_in_fp32:
            residual = residual.to(torch.float32)

        # Apply mixer based on block type
        if self.block_type == "mamba":
            hidden_states = self.mixer(
                hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                cache_position=cache_position,
                **attn_kwargs,
            )
        elif self.block_type == "attention":
            hidden_states = self.mixer(
                hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                layer_idx=self.layer_idx,
                **attn_kwargs,
            )
        elif self.block_type in ["mlp", "moe"]:
            hidden_states = self.mixer(hidden_states)
        else:
            raise ValueError(f"Invalid block_type: {self.block_type}")

        # Residual connection
        hidden_states = residual + hidden_states

        return hidden_states

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device | None = None) -> None:
        """Initialize block weights following NemotronV3 spec.

        Args:
            buffer_device: Device for buffer initialization (used by MLP/MoE)
        """
        num_hidden_layers = self.config.num_hidden_layers
        rescale_prenorm_residual = getattr(self.config, "rescale_prenorm_residual", True)
        init_std = getattr(self.config, "initializer_range", 0.02)

        # Initialize norm
        self.norm.reset_parameters()

        # Initialize mixer based on block type
        if self.block_type == "mamba" or self.block_type == "attention":
            self.mixer.init_weights(
                num_hidden_layers=num_hidden_layers,
                rescale_prenorm_residual=rescale_prenorm_residual,
                buffer_device=buffer_device,
            )
        elif self.block_type == "mlp":
            # MLP uses existing init_weights, then apply rescaling
            self.mixer.init_weights(buffer_device=buffer_device, init_std=init_std)
            if rescale_prenorm_residual:
                self.mixer.down_proj.weight /= math.sqrt(num_hidden_layers)
        elif self.block_type == "moe":
            # MoE: use existing init_weights for base initialization
            self.mixer.init_weights(buffer_device=buffer_device, init_std=init_std)

            # Override gate weight with normal (not trunc_normal) for backward compat
            if hasattr(self.mixer.gate, "weight"):
                nn.init.normal_(self.mixer.gate.weight, mean=0.0, std=init_std)
            if hasattr(self.mixer.gate, "bias") and self.mixer.gate.bias is not None:
                nn.init.zeros_(self.mixer.gate.bias)

            # Zero expert biases
            if hasattr(self.mixer.experts, "gate_up_proj_bias") and self.mixer.experts.gate_up_proj_bias is not None:
                nn.init.zeros_(self.mixer.experts.gate_up_proj_bias)
            if hasattr(self.mixer.experts, "down_proj_bias") and self.mixer.experts.down_proj_bias is not None:
                nn.init.zeros_(self.mixer.experts.down_proj_bias)

            # Zero shared expert biases
            if self.mixer.shared_experts.up_proj.bias is not None:
                nn.init.zeros_(self.mixer.shared_experts.up_proj.bias)
            if self.mixer.shared_experts.down_proj.bias is not None:
                nn.init.zeros_(self.mixer.shared_experts.down_proj.bias)

            # Apply rescaling
            if rescale_prenorm_residual:
                self.mixer.experts.down_projs /= math.sqrt(num_hidden_layers)
                self.mixer.shared_experts.down_proj.weight /= math.sqrt(num_hidden_layers)
