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


# Provenance: the forward follows the Dory2.0 model of vLLM (Apache License 2.0, Copyright contributors to the vLLM
# project and NVIDIA), vllm-project/vllm#69214 at shan18/vllm@46aa641c55ba7f2462039409f367bfa9d524805c,
# ``vllm/model_executor/models/dory2.py`` and ``vllm/model_executor/layers/mamba/gdn/gated_delta_product.py``.

"""Dory2 layers: gated delta product, attention, MLP and the loop-conditioning modules.

Every layer works on the flat token stream ``[tokens, hidden]`` described by a ``_Stream`` (see :mod:`.streams`).
Kernels come from ``BackendConfig``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from nemo_automodel.components.models.common import BackendConfig, initialize_linear_module
from nemo_automodel.components.models.common.squared_relu import squared_relu
from nemo_automodel.components.models.common.utils import wait_for_collective
from nemo_automodel.components.models.dory.model import _fp8_enabled
from nemo_automodel.components.models.dory2 import gdp
from nemo_automodel.components.models.dory2.config import Dory2Config
from nemo_automodel.components.models.dory2.streams import _Generation, _Stream
from nemo_automodel.shared.import_utils import UnavailableMeta, safe_import_from, safe_import_te

# Transformer Engine is optional: without it, ``backend.attn="te"`` and FP8 raise when used.
HAVE_TE, _ = safe_import_te()
_TE_MISSING = "Transformer Engine is required for backend.attn='te' and backend.te_fp8 in Dory2."
if HAVE_TE:
    _, te_autocast = safe_import_from("transformer_engine.pytorch.quantization", "autocast")
    _, DotProductAttention = safe_import_from("transformer_engine.pytorch.attention", "DotProductAttention")
else:
    te_autocast, DotProductAttention = (
        UnavailableMeta(name, (), {"_msg": _TE_MISSING}) for name in ("autocast", "DotProductAttention")
    )


# Row multiple of FP8 GEMM inputs (8 for per-tensor scaling, 16 for the block-scaling recipes).
_FP8_ROW_MULTIPLE = 16


# ---------------------------------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------------------------------


class Dory2RMSNorm(nn.Module):
    """RMSNorm computed in FP32, cast back to the input dtype, then scaled by the weight."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        """Create the weight.

        Args:
            hidden_size: Normalized size.
            eps: Epsilon added to the mean square.
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize the last axis.

        Args:
            x: Tensor of shape [..., hidden].

        Returns:
            Tensor with the shape and dtype of ``x``.
        """
        xf = x.float()
        xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return xf.to(x.dtype) * self.weight.to(x.dtype)


class Dory2Attention(nn.Module):
    """Grouped-query attention without positional embedding, causal within each sequence."""

    def __init__(self, config: Dory2Config, layer_idx: int, backend: BackendConfig) -> None:
        """Create the projections and, for ``backend.attn="te"``, the Transformer Engine attention.

        Args:
            config: Model configuration.
            layer_idx: Index of the layer.
            backend: Kernel selection.

        Raises:
            ValueError: For an attention backend other than ``"te"`` or ``"sdpa"``.
        """
        super().__init__()
        if backend.attn not in ("te", "sdpa"):
            raise ValueError(f"Dory2 supports backend.attn 'te' or 'sdpa', got {backend.attn!r}")
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.scale = config.head_dim**-0.5
        hidden = config.hidden_size
        self.q_proj = _make_linear(backend, hidden, config.num_attention_heads * config.head_dim)
        self.k_proj = _make_linear(backend, hidden, config.num_key_value_heads * config.head_dim)
        self.v_proj = _make_linear(backend, hidden, config.num_key_value_heads * config.head_dim)
        self.o_proj = _make_linear(backend, config.num_attention_heads * config.head_dim, hidden)
        self.te_attn = None
        if backend.attn == "te":
            self.te_attn = DotProductAttention(
                num_attention_heads=config.num_attention_heads,
                kv_channels=config.head_dim,
                num_gqa_groups=config.num_key_value_heads,
                attn_mask_type="padding_causal",
                qkv_format="thd",
                softmax_scale=self.scale,
                attention_dropout=0.0,
            )

    def forward(self, x: torch.Tensor, stream: _Stream, slot: int) -> torch.Tensor:
        """Attend within each sequence.

        Args:
            x: Tensor of shape [tokens, hidden].
            stream: Layout of the token stream.
            slot: Cache slot of this layer execution.

        Returns:
            Tensor of shape [tokens, hidden].
        """
        tokens = x.shape[0]
        # The head counts follow the projections, so they are per-rank under tensor parallelism.
        query = _project(self.q_proj, x).view(tokens, -1, self.head_dim)
        key = _project(self.k_proj, x).view(tokens, -1, self.head_dim)
        value = _project(self.v_proj, x).view(tokens, -1, self.head_dim)
        generation = stream.generation
        if stream.cp is not None:
            output = self._context_parallel(query, key, value)
        elif generation is not None and generation.incremental:
            output = self._incremental(query, key, value, generation, slot)
        else:
            if generation is not None:
                self._fill_cache(key, value, generation, slot)
            if self.te_attn is not None:
                output = self._te(query, key, value, stream)
            else:
                output = _varlen_sdpa(query, key, value, stream.cu_seqlens, self.scale)
        return _project(self.o_proj, output.reshape(tokens, -1))

    @torch.compiler.disable
    def _te(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, stream: _Stream) -> torch.Tensor:
        """Transformer Engine attention over the packed sequences (``[tokens, heads, head_dim]`` in and out)."""
        return self.te_attn(
            query,
            key,
            value,
            qkv_format="thd",
            attn_mask_type="padding_causal",
            cu_seqlens_q=stream.cu_seqlens,
            cu_seqlens_kv=stream.cu_seqlens,
            max_seqlen_q=stream.max_seqlen,
            max_seqlen_kv=stream.max_seqlen,
        ).view_as(query)

    def _context_parallel(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """Attend from this rank's tokens to the keys of their documents on every rank (block-diagonal CP).

        Args:
            query: Tensor of shape [tokens, heads, head_dim] (this rank's contiguous slice of the row).
            key: Tensor of shape [tokens, kv_heads, head_dim].
            value: Tensor of shape [tokens, kv_heads, head_dim].

        Returns:
            Tensor of the shape of ``query``.
        """
        from nemo_automodel.components.distributed.blockdiag_cp import cp_blockdiag_sdpa

        def heads_first(t: torch.Tensor) -> torch.Tensor:
            """Tensor of shape [tokens, heads, head_dim] as [1, heads, tokens, head_dim] (a view)."""
            return t.transpose(0, 1).unsqueeze(0)

        output = cp_blockdiag_sdpa(
            heads_first(query), heads_first(key), heads_first(value), scale=self.scale, enable_gqa=True
        )
        return output.squeeze(0).transpose(0, 1)

    def _fill_cache(self, key: torch.Tensor, value: torch.Tensor, generation: _Generation, slot: int) -> None:
        """Store the keys and values of a prefill as left-padded rows.

        Args:
            key: Tensor of shape [tokens, kv_heads, head_dim] over the valid tokens of every row.
            value: Tensor of the same shape.
            generation: Cache state.
            slot: Cache slot.
        """
        rows, new = generation.rows, generation.new_tokens
        padded_key = key.new_zeros(rows, new, *key.shape[1:])
        padded_value = value.new_zeros(rows, new, *value.shape[1:])
        padded_key[generation.valid] = key
        padded_value[generation.valid] = value
        generation.cache.update(padded_key.transpose(1, 2), padded_value.transpose(1, 2), slot)

    def _incremental(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, generation: _Generation, slot: int
    ) -> torch.Tensor:
        """Attend from the new tokens of every row to its cached and new keys.

        Args:
            query: Tensor of shape [rows * new_tokens, heads, head_dim].
            key: Tensor of shape [rows * new_tokens, kv_heads, head_dim].
            value: Tensor of the same shape.
            generation: Cache state with ``key_mask``.
            slot: Cache slot.

        Returns:
            Tensor of the shape of ``query``.
        """
        rows, new = generation.rows, generation.new_tokens

        def rows_first(t: torch.Tensor) -> torch.Tensor:
            """Tensor of shape [rows * new_tokens, heads, head_dim] as [rows, heads, new_tokens, head_dim]."""
            return t.view(rows, new, *t.shape[1:]).transpose(1, 2)

        keys, values = generation.cache.update(rows_first(key), rows_first(value), slot)
        total = keys.shape[2]
        causal = torch.ones(new, total, dtype=torch.bool, device=query.device).tril(total - new)
        mask = causal[None, None] & generation.key_mask[:, None, None, :]
        output = F.scaled_dot_product_attention(
            rows_first(query), keys, values, attn_mask=mask, scale=self.scale, enable_gqa=True
        )
        return output.transpose(1, 2).reshape_as(query)


class Dory2MLP(nn.Module):
    """Squared-ReLU MLP."""

    def __init__(self, config: Dory2Config, backend: BackendConfig) -> None:
        """Create the projections.

        Args:
            config: Model configuration.
            backend: Kernel selection.
        """
        super().__init__()
        self.up_proj = _make_linear(backend, config.hidden_size, config.intermediate_size)
        self.down_proj = _make_linear(backend, config.intermediate_size, config.hidden_size)

    def forward(self, x: torch.Tensor, stream: _Stream, slot: int) -> torch.Tensor:
        """Apply the MLP token by token.

        Args:
            x: Tensor of shape [tokens, hidden].
            stream: Unused (common mixer signature).
            slot: Unused (common mixer signature).

        Returns:
            Tensor of shape [tokens, hidden].
        """
        return _project(self.down_proj, squared_relu(_project(self.up_proj, x)))


class Dory2GatedDeltaProduct(nn.Module):
    """Gated DeltaProduct mixer (Siems et al. 2025) with ``m = linear_num_householder`` delta-rule steps per token.

    Projections: the output gate ``z``, ``m`` value copies, ``m`` key copies, the query, ``m`` write strengths ``b``
    and the decay input ``a``. Values, keys and the query pass a causal depthwise convolution with SiLU (channels
    ``v_0..v_{m-1}, k_0..k_{m-1}, q``). The recurrence runs in :func:`.gdp.gated_delta_product` and its output passes
    a gated RMSNorm (one group per key head) and the output projection.
    """

    def __init__(self, config: Dory2Config, layer_idx: int, backend: BackendConfig) -> None:
        """Create the projections, the convolution and the decay parameters.

        Args:
            config: Model configuration.
            layer_idx: Index of the layer.
            backend: Kernel selection (``gated_delta_product``, ``linear``, ``compile_norm``).

        Raises:
            ValueError: For a ``gated_delta_product`` kernel other than ``"fla"`` or ``"torch"``.
        """
        super().__init__()
        if backend.gated_delta_product not in ("fla", "torch"):
            raise ValueError(
                f"Dory2 supports backend.gated_delta_product 'fla' or 'torch', got {backend.gated_delta_product!r}"
            )
        self.layer_idx = layer_idx
        self.kernel = backend.gated_delta_product
        self.compiled = backend.compile_norm
        hidden = config.hidden_size
        self.num_householder = m = config.linear_num_householder
        self.key_head_dim = config.linear_key_head_dim
        self.value_head_dim = config.linear_value_head_dim
        self.value_dim = config.linear_num_value_heads * config.linear_value_head_dim
        self.key_dim = config.linear_num_key_heads * config.linear_key_head_dim
        self.norm_group = self.value_dim // config.linear_num_key_heads
        self.eps = config.rms_norm_eps
        self.z_proj = _make_linear(backend, hidden, self.value_dim)
        self.v_proj = _make_linear(backend, hidden, m * self.value_dim)
        self.k_proj = _make_linear(backend, hidden, m * self.key_dim)
        self.q_proj = _make_linear(backend, hidden, self.key_dim)
        # The narrow gate projections (m * value heads and value heads outputs) stay torch linears.
        self.b_proj = nn.Linear(hidden, m * config.linear_num_value_heads, bias=False)
        self.a_proj = nn.Linear(hidden, config.linear_num_value_heads, bias=False)
        conv_dim = m * self.value_dim + (m + 1) * self.key_dim
        self.conv_blocks = (m * self.value_dim, m * self.key_dim, self.key_dim)
        self.conv1d = nn.Conv1d(
            conv_dim,
            conv_dim,
            kernel_size=config.linear_conv_kernel_dim,
            groups=conv_dim,
            padding=config.linear_conv_kernel_dim - 1,
            bias=False,
        )
        self.dt_bias = nn.Parameter(torch.ones(config.linear_num_value_heads))
        self.A_log = nn.Parameter(torch.zeros(config.linear_num_value_heads))
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.ones(self.value_dim))
        self.out_proj = _make_linear(backend, self.value_dim, hidden)

    def forward(self, x: torch.Tensor, stream: _Stream, slot: int) -> torch.Tensor:
        """Mix each token with the tokens before it in its sequence.

        Args:
            x: Tensor of shape [tokens, hidden].
            stream: Layout of the token stream.
            slot: Cache slot of this layer execution.

        Returns:
            Tensor of shape [tokens, hidden].
        """
        tokens, m = x.shape[0], self.num_householder
        gate = _project(self.z_proj, x)
        projections = (self.v_proj, self.k_proj, self.q_proj)
        if stream.gdp_partitions:
            # Depthwise convolution has no dependencies across projection channels. Avoid materializing the
            # concatenated projections and leave each result contiguous for the partitioned recurrence.
            weights = self.conv1d.weight.squeeze(1).split(self.conv_blocks)
            conv_kernel = self._conv_kernel()
            # FLA can reuse its chunk indices when the convolution calls receive the same offsets tensor.
            conv_offsets = stream.fla_conv_cu_seqlens if conv_kernel == "fla" else stream.cu_seqlens
            value, key, query = (
                gdp.causal_conv1d(_project(projection, x), weight, conv_offsets, kernel=conv_kernel)
                for projection, weight in zip(projections, weights, strict=True)
            )
            b, a = self.b_proj(x), self.a_proj(x)
        else:
            mixed = torch.cat([_project(projection, x) for projection in projections], dim=-1)
            b, a = self.b_proj(x), self.a_proj(x)
            convolved = self._convolve(mixed, stream, slot)
            value, key, query = convolved.split(self.conv_blocks, dim=-1)
        value = value.reshape(tokens * m, -1, self.value_head_dim)
        key = key.reshape(tokens * m, -1, self.key_head_dim)
        query = query.reshape(tokens, -1, self.key_head_dim)
        log_decay, beta = gdp.gdp_gates(a, b, self.A_log, self.dt_bias, self.compiled)
        beta = beta.reshape(tokens * m, -1)
        output = self._recur(query, key, value, log_decay, beta, stream, slot)
        output = gdp.gated_group_rms_norm(
            output.reshape(tokens, self.value_dim), gate, self.norm.weight, self.norm_group, self.eps, self.compiled
        )
        return _project(self.out_proj, output)

    def _conv_kernel(self) -> str:
        """Convolution kernel matching the recurrence kernel (fla's Triton kernel or the torch taps)."""
        return "fla" if self.kernel == "fla" else "torch"

    def _convolve(self, mixed: torch.Tensor, stream: _Stream, slot: int) -> torch.Tensor:
        """Causal convolution and SiLU of the value, key and query channels.

        Args:
            mixed: Tensor of shape [tokens, conv_dim].
            stream: Layout of the token stream.
            slot: Cache slot.

        Returns:
            Tensor of shape [tokens, conv_dim].
        """
        weight = self.conv1d.weight.squeeze(1)
        generation = stream.generation
        if generation is None or not generation.incremental:
            if generation is not None:
                # The cached history of every row: its last ``width - 1`` inputs, zero where the row is shorter.
                width = weight.shape[-1]
                padded = mixed.new_zeros(generation.rows, generation.new_tokens, mixed.shape[-1])
                padded[generation.valid] = mixed
                history = F.pad(padded.transpose(1, 2), (width - 1, 0))[..., -(width - 1) :]
                generation.cache.conv_states[slot] = history.contiguous()
            cp = stream.cp.conv if stream.cp is not None else None
            return gdp.causal_conv1d(mixed, weight, stream.cu_seqlens, kernel=self._conv_kernel(), cp_context=cp)
        state = generation.cache.conv_states[slot]
        rows = mixed.view(generation.rows, generation.new_tokens, -1)
        outputs = []
        for step in range(generation.new_tokens):
            output, state = gdp.causal_conv1d_step(rows[:, step], weight, state)
            outputs.append(output)
        generation.cache.conv_states[slot] = state
        return torch.stack(outputs, dim=1).view_as(mixed)

    def _recur(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        log_decay: torch.Tensor,
        beta: torch.Tensor,
        stream: _Stream,
        slot: int,
    ) -> torch.Tensor:
        """Run the recurrence, reading and writing the cached state when generating.

        Args:
            query: Tensor of shape [tokens, key_heads, key_dim].
            key: Tensor of shape [tokens * m, key_heads, key_dim].
            value: Tensor of shape [tokens * m, value_heads, value_dim].
            log_decay: FP32 tensor of shape [tokens, value_heads].
            beta: Tensor of shape [tokens * m, value_heads].
            stream: Layout of the token stream.
            slot: Cache slot.

        Returns:
            Tensor of shape [tokens, value_heads, value_dim].
        """
        generation = stream.generation
        if generation is None:
            if stream.gdp_partitions:
                sizes = tuple(part.tokens for part in stream.gdp_partitions)
                virtual_sizes = tuple(size * self.num_householder for size in sizes)
                parts = zip(
                    query.split(sizes),
                    key.split(virtual_sizes),
                    value.split(virtual_sizes),
                    log_decay.split(sizes),
                    beta.split(virtual_sizes),
                    stream.gdp_partitions,
                    strict=True,
                )
                return torch.cat(
                    [
                        gdp.gated_delta_product(q, k, v, g, b, part.cu_seqlens, kernel=self.kernel)[0]
                        for q, k, v, g, b, part in parts
                    ]
                )
            cp = stream.cp.recurrence if stream.cp is not None else None
            output, _ = gdp.gated_delta_product(
                query, key, value, log_decay, beta, stream.cu_seqlens, kernel=self.kernel, cp_context=cp
            )
            return output
        cache, m = generation.cache, self.num_householder
        if not generation.incremental:
            output, final = gdp.gated_delta_product(
                query, key, value, log_decay, beta, stream.cu_seqlens, kernel=self.kernel, output_final_state=True
            )
            cache.recurrent_states[slot] = final
            return output
        rows, new = generation.rows, generation.new_tokens
        state = cache.recurrent_states[slot]
        query, log_decay = query.view(rows, new, *query.shape[1:]), log_decay.view(rows, new, -1)
        key = key.view(rows, new, m, *key.shape[1:])
        value = value.view(rows, new, m, *value.shape[1:])
        beta = beta.view(rows, new, m, -1)
        outputs = []
        for step in range(new):
            output, state = gdp.gated_delta_product_step(
                query[:, step], key[:, step], value[:, step], log_decay[:, step], beta[:, step], state
            )
            outputs.append(output)
        cache.recurrent_states[slot] = state
        return torch.stack(outputs, dim=1).flatten(0, 1)


class Dory2LoopConditioner(nn.Module):
    """``(progress, budget) -> c``: sinusoidal embeddings, Linear, SiLU, Linear."""

    def __init__(self, cond_dim: int) -> None:
        """Create the MLP.

        Args:
            cond_dim: Size of the conditioning vector (even).
        """
        super().__init__()
        self.cond_dim = cond_dim
        self.mlp = nn.Sequential(nn.Linear(2 * cond_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))

    def forward(self, progress: torch.Tensor, budget: torch.Tensor) -> torch.Tensor:
        """Embed the loop positions.

        Args:
            progress: FP32 tensor of shape [rows]; the fraction of the loops done after each row's loop.
            budget: FP32 tensor of shape [rows]; the loop count relative to ``loop_conditioning_max_loops``.

        Returns:
            Tensor of shape [rows, cond_dim] in the parameter dtype.
        """
        weight = self.mlp[0].weight
        embedding = torch.cat([_sinusoidal(progress, self.cond_dim), _sinusoidal(budget, self.cond_dim)], dim=-1)
        return self.mlp(embedding.to(weight.dtype))


class ZeroInitLinear(nn.Linear):
    """An ``nn.Linear`` that ``Dory2PreTrainedModel._init_weights`` initializes to zero.

    The loop-conditioning heads, the loop seam and the adapter gate use it, so that a model built without a
    checkpoint starts with every modulation the identity and the exit gates of the loops after the first closed.
    """


class Dory2LoopConditioning(nn.Module):
    """AdaLN scale and shift, gated low-rank adapter and output gate of one conditioned layer."""

    def __init__(self, config: Dory2Config) -> None:
        """Create the heads.

        Args:
            config: Model configuration.
        """
        super().__init__()
        hidden, cond, rank = config.hidden_size, config.loop_conditioning_hidden_size, config.loop_adapter_rank
        self.gamma_head = ZeroInitLinear(cond, hidden)
        self.beta_head = ZeroInitLinear(cond, hidden)
        self.gate_head = ZeroInitLinear(cond, hidden)
        # The zero gate keeps the adapter's output at zero while both projections start random, so the gate gets a
        # gradient on the first backward pass.
        self.adapter_gate = ZeroInitLinear(cond, rank) if rank else None
        self.down_proj = nn.Linear(hidden, rank, bias=False) if rank else None
        self.up_proj = nn.Linear(rank, hidden, bias=False) if rank else None

    def modulate(self, normed: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Condition a layer's normalized input and return its output gate.

        Args:
            normed: Tensor of shape [tokens, hidden].
            cond: Conditioning vector of shape [cond_dim].

        Returns:
            The modulated input with the shape of ``normed`` and the output gate of shape [hidden].
        """
        hidden = (1 + self.gamma_head(cond)) * normed + self.beta_head(cond)
        if self.adapter_gate is not None:
            hidden = hidden + self.up_proj(self.adapter_gate(cond) * self.down_proj(hidden))
        return hidden, 1 + self.gate_head(cond)


class Dory2LoopSeam(nn.Module):
    """Loop entry (from the second loop on: a conditioned RMSNorm of the loop input plus a conditioned mix of the
    input block's output) and exit (a gated blend from the state before the loop)."""

    def __init__(self, config: Dory2Config) -> None:
        """Create the heads.

        Args:
            config: Model configuration.
        """
        super().__init__()
        hidden, cond = config.hidden_size, config.loop_conditioning_hidden_size
        self.entry_norm = Dory2RMSNorm(hidden, config.rms_norm_eps)
        self.entry_gamma = ZeroInitLinear(cond, hidden)
        self.entry_beta = ZeroInitLinear(cond, hidden)
        self.exit_gate = ZeroInitLinear(cond, hidden)
        self.input_mix = ZeroInitLinear(cond, hidden) if config.loop_input_mixing else None

    def entry(self, loop_input: torch.Tensor, input_h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Input of a recurrent loop after the first.

        Args:
            loop_input: Tensor of shape [tokens, hidden]; the state plus ``input_h``.
            input_h: Tensor of shape [tokens, hidden]; the input block's output.
            cond: Conditioning vector of shape [cond_dim].

        Returns:
            Tensor of shape [tokens, hidden].
        """
        output = (1 + self.entry_gamma(cond)) * self.entry_norm(loop_input) + self.entry_beta(cond)
        if self.input_mix is not None:
            output = output + self.input_mix(cond) * input_h
        return output

    def exit(self, state: torch.Tensor, new_state: torch.Tensor, cond: torch.Tensor, loop: int) -> torch.Tensor:
        """Blend the state after a loop.

        Args:
            state: Tensor of shape [tokens, hidden]; the state before the loop.
            new_state: Tensor of shape [tokens, hidden]; the state update's result.
            cond: Conditioning vector of shape [cond_dim].
            loop: Index of the loop; the first loop's gate starts open (1), later loops' start closed (0).

        Returns:
            Tensor of shape [tokens, hidden].
        """
        gate = (1.0 if loop == 0 else 0.0) + self.exit_gate(cond)
        return state + gate * (new_state - state)


class Dory2StateUpdate(nn.Module):
    """``state + sigmoid(W x + b) * softplus(base_alpha_raw) * (new - state)`` with ``x`` the loop input."""

    def __init__(self, config: Dory2Config) -> None:
        """Create the projection and the base step size.

        Args:
            config: Model configuration.
        """
        super().__init__()
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.base_alpha_raw = nn.Parameter(torch.zeros(config.hidden_size))

    def forward(self, state: torch.Tensor, new_state: torch.Tensor, loop_input: torch.Tensor) -> torch.Tensor:
        """Move the state toward the recurrent block's output.

        Args:
            state: Tensor of shape [tokens, hidden].
            new_state: Tensor of shape [tokens, hidden].
            loop_input: Tensor of shape [tokens, hidden].

        Returns:
            Tensor of shape [tokens, hidden].
        """
        step = torch.sigmoid(self.proj(loop_input)) * F.softplus(self.base_alpha_raw)
        return state + step * (new_state - state)


class Dory2DecoderLayer(nn.Module):
    """One pre-norm residual layer (GDP, attention or MLP), loop-conditioned in the recurrent and output blocks."""

    def __init__(self, config: Dory2Config, layer_idx: int, backend: BackendConfig) -> None:
        """Create the norm, the mixer and (from the recurrent block on) the loop conditioning.

        Args:
            config: Model configuration.
            layer_idx: Index of the layer.
            backend: Kernel selection.
        """
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.is_attention = self.layer_type == "full_attention"
        self.norm = Dory2RMSNorm(config.hidden_size, config.rms_norm_eps)
        mixers = {"linear_attention": Dory2GatedDeltaProduct, "full_attention": Dory2Attention}
        if self.layer_type in mixers:
            self.mixer = mixers[self.layer_type](config, layer_idx, backend)
        else:
            self.mixer = Dory2MLP(config, backend)
        self.loop_conditioning = Dory2LoopConditioning(config) if layer_idx >= config.n_input_layers else None

    def forward(
        self, x: torch.Tensor, stream: _Stream, cond: torch.Tensor | None = None, slot: int | None = None
    ) -> torch.Tensor:
        """Apply the layer.

        Args:
            x: Tensor of shape [tokens, hidden].
            stream: Layout of the token stream.
            cond: Conditioning vector [cond_dim], or one row per conditioning group [groups, cond_dim].
                None in the input block. The layer's own heads turn it into its modulation, inside this forward, where
                FSDP has gathered them.
            slot: Cache slot; ``layer_idx`` if None.

        Returns:
            Tensor with the shape of ``x``.
        """
        slot = self.layer_idx if slot is None else slot
        if stream.fp8_recipe is not None and not _fp8_enabled():
            # Activation-checkpoint recomputation runs outside the forward's FP8 autocast: re-enter it.
            with te_autocast(enabled=True, recipe=stream.fp8_recipe):
                return self._forward(x, stream, cond, slot)
        return self._forward(x, stream, cond, slot)

    def _forward(self, x: torch.Tensor, stream: _Stream, cond: torch.Tensor | None, slot: int) -> torch.Tensor:
        """:meth:`forward` without the FP8 replay (arguments and result as there)."""
        hidden = self.norm(x)
        gate = None
        if cond is not None and self.loop_conditioning is not None:
            if cond.ndim == 2:
                # Every group has its own loop budget, while the mixer still
                # processes the whole stream with block-diagonal boundaries.
                sizes = stream.conditioning_group_sizes
                inputs, gates = zip(
                    *(
                        self.loop_conditioning.modulate(part, c)
                        for part, c in zip(hidden.split(sizes), cond, strict=True)
                    )
                )
                mixed = self.mixer(torch.cat(inputs), stream, slot)
                return x + torch.cat([part * gate for part, gate in zip(mixed.split(sizes), gates, strict=True)])
            hidden, gate = self.loop_conditioning.modulate(hidden, cond)
        hidden = self.mixer(hidden, stream, slot)
        if gate is not None:
            hidden = hidden * gate
        return x + hidden


# ---------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------


def _varlen_sdpa(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, cu_seqlens: torch.Tensor, scale: float
) -> torch.Tensor:
    """Causal grouped-query attention per packed sequence with SDPA.

    Args:
        query: Tensor of shape [tokens, heads, head_dim].
        key: Tensor of shape [tokens, kv_heads, head_dim].
        value: Tensor of shape [tokens, kv_heads, head_dim].
        cu_seqlens: Int32 tensor of shape [sequences + 1].
        scale: Softmax scale.

    Returns:
        Tensor of the shape of ``query``.
    """
    outputs = []
    bounds = cu_seqlens.tolist()
    for start, end in zip(bounds[:-1], bounds[1:]):
        if end == start:
            continue
        q, k, v = (t[start:end].transpose(0, 1) for t in (query, key, value))
        output = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=True)
        outputs.append(output.transpose(0, 1))
    return torch.cat(outputs) if outputs else torch.empty_like(query)


def _sinusoidal(value: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding ``[cos(100 v f), sin(100 v f)]`` with frequencies ``f = 100 ** (-i / (dim / 2))``.

    Args:
        value: FP32 tensor of shape [rows].
        dim: Embedding size (even).

    Returns:
        FP32 tensor of shape [rows, dim].
    """
    half = dim // 2
    freqs = torch.exp(-math.log(100.0) * torch.arange(half, device=value.device, dtype=torch.float32) / half)
    args = value[:, None].float() * freqs * 100.0
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


@torch.compiler.disable
def _te_project(linear: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """A Transformer Engine projection of ``x``, opaque to torch.compile.

    FP8 GEMMs need a multiple of 16 input rows, but the token stream can have any length (unpacked batches keep only
    their valid tokens). Under FP8, the rows are zero-padded to that multiple and the padding is sliced off the output;
    zero rows change neither the other rows' outputs nor the gradients.

    Args:
        linear: A Transformer Engine linear module.
        x: Tensor of shape [..., in_features].

    Returns:
        Tensor of shape [..., out_features].
    """
    rows = x.numel() // x.shape[-1]
    pad = -rows % _FP8_ROW_MULTIPLE if _fp8_enabled() else 0
    if pad == 0:
        return linear(x)
    out = linear(F.pad(x.reshape(rows, x.shape[-1]), (0, 0, 0, pad)))[:rows]
    return out.reshape(*x.shape[:-1], out.shape[-1])


def _project(linear: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``linear(x)``; Transformer Engine linears run outside torch.compile.

    Args:
        linear: A projection module (``nn.Linear`` or a subclass, possibly with tensor-parallel hooks, or a
            Transformer Engine linear).
        x: Tensor of shape [..., in_features].

    Returns:
        Tensor of shape [..., out_features] (this rank's columns for column-parallel projections).
    """
    if isinstance(linear, nn.Linear):
        return wait_for_collective(linear(x))
    return _te_project(linear, x)


def _make_linear(backend: BackendConfig, in_features: int, out_features: int) -> nn.Module:
    """Create a bias-free projection.

    Args:
        backend: Kernel selection; ``backend.linear`` other than ``"torch"`` selects that implementation.
        in_features: Input size.
        out_features: Output size.

    Returns:
        A linear module with weight [out_features, in_features] in the default dtype.
    """
    if backend.linear != "torch":
        return initialize_linear_module(
            backend.linear, in_features, out_features, bias=False, dtype=torch.get_default_dtype()
        )
    return nn.Linear(in_features, out_features, bias=False)
