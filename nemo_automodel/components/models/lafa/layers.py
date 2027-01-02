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
#
# Provenance: the time embedder, the adaLN modulation and the modulated decoder layer are adapted from large-flow-lms
# (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0:
#   src/lafa/layers.py (TimestepEmbedder lines 10-57, DiTAdaLN lines 60-102, DiTAdaLN.patch_layer lines 104-182, which
#     patches Qwen2 and Qwen3 decoder layers alike)

"""Time conditioning for Lafa: the time embedder, the adaLN modulation and the modulated decoder layer.

Lafa conditions every decoder layer on a per-position flow time. ``LafaTimestepEmbedder`` turns the times into
vectors, ``LafaAdaLN`` turns those vectors into a scale, an optional shift and a gate for each of the layer's two
residual branches, and ``LafaDecoderLayer`` (Qwen2) and ``LafaQwen3DecoderLayer`` (Qwen3) apply them around the
decoder layer's attention and MLP. With zero scales and shifts and unit gates each layer computes exactly what the
plain layer computes.
"""

from __future__ import annotations

import math
from typing import Literal, NamedTuple

import torch
import torch.nn as nn
from transformers import Qwen2Config
from transformers.cache_utils import Cache
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs

from nemo_automodel.components.models.common import BackendConfig, initialize_linear_module, initialize_rms_norm_module
from nemo_automodel.components.models.llama.rope_utils import Qwen2RotaryEmbedding
from nemo_automodel.components.models.qwen2.model import Qwen2Attention, Qwen2SeparateMLP
from nemo_automodel.components.models.qwen3.model import Qwen3DecoderLayer

# Lafa times lie in [0, 1]; the sinusoid sees them scaled to [0, 1000].
_TIME_SCALE = 1000.0
_MLP_INIT_STD = 0.02


def _sinusoidal_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal features of flow times, cosine half first.

    Args:
        t: Times in [0, 1], Tensor of any shape.
        dim: Number of features; an odd ``dim`` gets a last feature of zero.
        max_period: Longest sinusoid period.

    Returns:
        The features, float32 Tensor of shape [*t.shape, dim].
    """
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    phases = (t.float() * _TIME_SCALE).unsqueeze(-1) * freqs
    embedding = torch.cat([torch.cos(phases), torch.sin(phases)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[..., :1])], dim=-1)
    return embedding


class LafaEmbedding(nn.Embedding):
    """The token embedding table, which its forward can also multiply by token probabilities.

    Lafa reads the table twice: to embed tokens, and to turn predicted token probabilities into an expected embedding.
    Under FSDP2 the table is sharded and gathered only inside the module's own forward, so the second read goes
    through :meth:`forward` too. Its gradient is then reduced across ranks as for any other parameter.
    """

    def forward(self, input: torch.Tensor | None = None, *, probs: torch.Tensor | None = None) -> torch.Tensor:
        """Embed token ids, or return the expected embedding under token probabilities. Pass exactly one.

        Args:
            input: Token ids, Long Tensor of shape [batch, sequence].
            probs: Token probabilities, Tensor of shape [batch, sequence, vocab].

        Returns:
            Tensor of shape [batch, sequence, hidden].

        Raises:
            ValueError: If both or neither of ``input`` and ``probs`` are given.
        """
        if (input is None) == (probs is None):
            raise ValueError("LafaEmbedding takes exactly one of input and probs.")
        if probs is None:
            return super().forward(input)
        return probs @ self.weight.to(probs.dtype)


class LafaTimestepEmbedder(nn.Module):
    """Embed flow times with sinusoidal features followed by a SiLU MLP.

    The submodule names (``mlp.0``, ``mlp.2``) match the original checkpoint keys under ``time_embed``.
    """

    def __init__(
        self,
        hidden_size: int,
        backend: BackendConfig,
        *,
        frequency_embedding_size: int = 256,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Build the embedder.

        Args:
            hidden_size: Width of the embedding, the backbone's hidden size.
            backend: Selects the linear kernel through ``backend.linear``.
            frequency_embedding_size: Number of sinusoidal features.
            dtype: Parameter dtype.
        """
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        first = initialize_linear_module(backend.linear, frequency_embedding_size, hidden_size, bias=True, dtype=dtype)
        second = initialize_linear_module(backend.linear, hidden_size, hidden_size, bias=True, dtype=dtype)
        self.mlp = nn.Sequential(first, nn.SiLU(), second)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Initialise as the original: weights from N(0, 0.02), biases at ``nn.Linear``'s default U(±1/√fan_in)."""
        for linear in (self.mlp[0], self.mlp[2]):
            nn.init.normal_(linear.weight, std=_MLP_INIT_STD)
            bound = 1 / math.sqrt(linear.weight.shape[1])
            nn.init.uniform_(linear.bias, -bound, bound)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Embed times.

        Args:
            t: Times in [0, 1], Tensor of any shape, typically [batch, sequence].

        Returns:
            The embeddings, Tensor of shape [*t.shape, hidden], in the parameter dtype.
        """
        features = _sinusoidal_embedding(t, self.frequency_embedding_size)
        return self.mlp(features.to(next(self.mlp.parameters()).dtype))


class LafaModulation(NamedTuple):
    """Per-position modulation for one decoder layer; each tensor broadcasts against [batch, sequence, hidden].

    The shifts are ``None`` when the adaLN has no shift outputs.
    """

    attn_scale: torch.Tensor
    attn_shift: torch.Tensor | None
    attn_gate: torch.Tensor
    mlp_scale: torch.Tensor
    mlp_shift: torch.Tensor | None
    mlp_gate: torch.Tensor


class LafaAdaLN(nn.Module):
    """Map a time embedding to the scales, shifts and gates of one decoder layer.

    The submodule names (``adaLN_modulation.1``) match the original checkpoint keys under ``adaln_layers.<i>``.
    The projection's output is split, in order, into (attn scale, attn gate, mlp scale, mlp gate) without shifts, or
    (attn scale, attn shift, attn gate, mlp scale, mlp shift, mlp gate) with them.
    """

    def __init__(
        self,
        hidden_size: int,
        backend: BackendConfig,
        *,
        no_shift: bool,
        init_scale: float,
        gate_init: float,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Build the modulation projection.

        Args:
            hidden_size: The backbone's hidden size.
            backend: Selects the linear kernel through ``backend.linear``.
            no_shift: Produce no shifts, only scales and gates.
            init_scale: Standard deviation of the initial projection weight; 0 or below gives zero weights.
            gate_init: Initial value of the gate biases. With ``init_scale=0`` and ``gate_init=1`` the modulated layer
                starts as the plain layer.
            dtype: Parameter dtype.
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.no_shift = no_shift
        self.init_scale = init_scale
        self.gate_init = gate_init
        num_chunks = 4 if no_shift else 6
        projection = initialize_linear_module(
            backend.linear, hidden_size, num_chunks * hidden_size, bias=True, dtype=dtype
        )
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), projection)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Initialise as the original: weights from N(0, ``init_scale``) or zero, biases zero but the gates."""
        projection = self.adaLN_modulation[1]
        if self.init_scale > 0:
            nn.init.normal_(projection.weight, std=self.init_scale)
        else:
            nn.init.zeros_(projection.weight)
        nn.init.zeros_(projection.bias)
        gate_chunks = (1, 3) if self.no_shift else (2, 5)
        for chunk in gate_chunks:
            projection.bias[chunk * self.hidden_size : (chunk + 1) * self.hidden_size].fill_(self.gate_init)

    def forward(self, condition: torch.Tensor) -> LafaModulation:
        """Compute one layer's modulation.

        Args:
            condition: Time embedding, Tensor of shape [..., hidden], typically [batch, sequence, hidden].

        Returns:
            The modulation, each tensor shaped like ``condition``.
        """
        chunks = self.adaLN_modulation(condition).chunk(4 if self.no_shift else 6, dim=-1)
        if self.no_shift:
            attn_scale, attn_gate, mlp_scale, mlp_gate = chunks
            return LafaModulation(attn_scale, None, attn_gate, mlp_scale, None, mlp_gate)
        attn_scale, attn_shift, attn_gate, mlp_scale, mlp_shift, mlp_gate = chunks
        return LafaModulation(attn_scale, attn_shift, attn_gate, mlp_scale, mlp_shift, mlp_gate)


def _modulate(normed: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor | None) -> torch.Tensor:
    """Apply adaLN modulation, ``normed * (1 + scale) + shift``; ``shift`` is optional.

    Args:
        normed: Normalised states, Tensor of shape [batch, sequence, hidden].
        scale: Scale, a Tensor broadcastable to ``normed``.
        shift: Shift, a Tensor broadcastable to ``normed``, or None.

    Returns:
        Tensor of the shape of ``normed``.
    """
    modulated = normed * (1 + scale)
    return modulated if shift is None else modulated + shift


def _modulated_layer_forward(
    hidden_states: torch.Tensor,
    modulation: LafaModulation,
    *,
    input_layernorm: nn.Module,
    self_attn: nn.Module,
    post_attention_layernorm: nn.Module,
    mlp: nn.Module,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    position_ids: torch.LongTensor | None,
    past_key_values: Cache | None,
    use_cache: bool | None,
    cache_position: torch.LongTensor | None,
    attention_kwargs: TransformersKwargs,
) -> torch.Tensor:
    """Run a pre-norm decoder layer with modulated residual branches; shared by the Qwen2 and Qwen3 layers.

    Each branch normalises, applies ``1 + scale`` and the shift, runs attention or the MLP, and adds the result times
    the gate to the residual. ``attention_kwargs`` are the layer's further keyword arguments, passed to attention.

    ``hidden_states`` and the returned Tensor are [batch, sequence, hidden]; each ``modulation`` tensor broadcasts to
    that shape. The other arguments are as in :meth:`LafaDecoderLayer.forward`.
    """
    residual = hidden_states
    attn_input = _modulate(input_layernorm(hidden_states), modulation.attn_scale, modulation.attn_shift)
    attn_output, _ = self_attn(
        hidden_states=attn_input,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        use_cache=use_cache,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        **attention_kwargs,
    )
    hidden_states = residual + modulation.attn_gate * attn_output

    residual = hidden_states
    mlp_input = _modulate(post_attention_layernorm(hidden_states), modulation.mlp_scale, modulation.mlp_shift)
    return residual + modulation.mlp_gate * mlp(mlp_input)


class LafaDecoderLayer(nn.Module):
    """A Qwen2 decoder layer whose two residual branches are modulated by a ``LafaModulation``.

    The parameters and their names are those of the NeMo ``Qwen2DecoderLayer``, so backbone weights load unchanged.
    The adaLN that produces the modulation is not part of the layer.
    """

    def __init__(self, config: Qwen2Config, layer_idx: int, backend: BackendConfig) -> None:
        """Build the layer.

        Args:
            config: The backbone configuration.
            layer_idx: Index of this layer in the backbone.
            backend: Selects the attention, RMSNorm and RoPE kernels, as for ``Qwen2DecoderLayer``.
        """
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen2Attention(config=config, layer_idx=layer_idx, backend=backend)
        self.mlp = Qwen2SeparateMLP(config=config)
        self.input_layernorm = initialize_rms_norm_module(
            backend.rms_norm, config.hidden_size, eps=config.rms_norm_eps, device=None
        )
        self.post_attention_layernorm = initialize_rms_norm_module(
            backend.rms_norm, config.hidden_size, eps=config.rms_norm_eps, device=None
        )
        self.attention_type = config.layer_types[layer_idx]

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        modulation: LafaModulation,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        cache_position: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        """Run the modulated layer.

        Args:
            hidden_states: Input, Tensor of shape [batch, sequence, hidden].
            modulation: Scales, shifts and gates, each broadcastable to [batch, sequence, hidden].
            position_embeddings: RoPE tensors ``(cos, sin)``, as for ``Qwen2DecoderLayer``.
            attention_mask: Attention mask passed to the attention kernel.
            position_ids: Position ids, Long Tensor of shape [batch, sequence].
            past_key_values: Optional KV cache.
            use_cache: Whether to update the KV cache.
            cache_position: Optional cache positions, Long Tensor of shape [sequence].
            **kwargs: Further attention arguments.

        Returns:
            Output, Tensor of shape [batch, sequence, hidden].
        """
        return _modulated_layer_forward(
            hidden_states,
            modulation,
            input_layernorm=self.input_layernorm,
            self_attn=self.self_attn,
            post_attention_layernorm=self.post_attention_layernorm,
            mlp=self.mlp,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            attention_kwargs=kwargs,
        )


class LafaQwen3DecoderLayer(Qwen3DecoderLayer):
    """A Qwen3 decoder layer whose two residual branches are modulated by a ``LafaModulation``.

    The construction is NeMo's ``Qwen3DecoderLayer``: its attention (with ``q_norm``, ``k_norm`` and the
    configuration's ``head_dim`` and ``attention_bias``), MLP and RMSNorms, so parameters and their names are Qwen3's
    and backbone weights load unchanged; it is built as ``LafaQwen3DecoderLayer(config, layer_idx, backend)``. Only
    ``forward`` differs. The adaLN that produces the modulation is not part
    of the layer.
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        modulation: LafaModulation,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        cache_position: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        """Run the modulated layer; the arguments are those of ``LafaDecoderLayer.forward``.

        Returns:
            Output, Tensor of shape [batch, sequence, hidden].
        """
        return _modulated_layer_forward(
            hidden_states,
            modulation,
            input_layernorm=self.input_layernorm,
            self_attn=self.self_attn,
            post_attention_layernorm=self.post_attention_layernorm,
            mlp=self.mlp,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            attention_kwargs=kwargs,
        )


class LafaRotaryEmbedding(Qwen2RotaryEmbedding):
    """Qwen2 rotary tables that follow Lafa's ``rotary_buffer_dtype`` setting.

    The released checkpoints set it to ``"model"``: the original then rounds the inverse frequencies to the model's
    dtype (``modeling_lafa.py`` lines 70-78) and builds the angles from the rounded values in float32. ``"float32"``
    keeps the frequencies unrounded, as the shared Qwen2 embedding does. The cos/sin tables stay float32 either way.

    ``set_declared_dtype`` fixes the dtype ``"model"`` rounds to. Without it, that is the embedding weight's dtype:
    ``_keep_in_fp32_modules`` keeps this module's own buffers in float32, so the caller passes the weight dtype through
    ``set_weight_dtype`` before each forward.
    """

    def __init__(
        self, config: Qwen2Config, rotary_buffer_dtype: Literal["model", "float32"], rope_fusion: bool
    ) -> None:
        """Build the embedding.

        Args:
            config: The backbone configuration.
            rotary_buffer_dtype: ``"model"`` rounds the inverse frequencies to the embedding weight's dtype;
                ``"float32"`` leaves them unrounded.
            rope_fusion: Whether the fused RoPE kernel reads the raw angles.
        """
        super().__init__(config=config, rope_fusion=rope_fusion)
        self.rotary_buffer_dtype = rotary_buffer_dtype
        self._declared_dtype: torch.dtype | None = None
        self._rounding_dtype = torch.float32
        # The shared class recomputes the inverse frequencies from this function whenever it builds its tables.
        self._unrounded_inv_freq = self._inv_freq_compute_fn
        self._inv_freq_compute_fn = self._rounded_inv_freq

    def _rounded_inv_freq(self, config: Qwen2Config, device: torch.device) -> tuple[torch.Tensor, float]:
        """Return the inverse frequencies rounded to ``self._rounding_dtype``, and the attention scaling."""
        inv_freq, attention_scaling = self._unrounded_inv_freq(config, device)
        return inv_freq.to(self._rounding_dtype), attention_scaling

    def set_declared_dtype(self, declared_dtype: torch.dtype) -> None:
        """Fix the dtype ``"model"`` rounds to, whatever dtype the weights have. No effect under ``"float32"``.

        Args:
            declared_dtype: ``LafaConfig.rotary_rounding_dtype``.
        """
        if self.rotary_buffer_dtype == "model":
            self._declared_dtype = declared_dtype
            self._rounding_dtype = declared_dtype
            self._cos_cache = None

    def set_weight_dtype(self, weight_dtype: torch.dtype) -> None:
        """Say which dtype the token embedding weight has; call it before ``forward`` on every pass.

        Under ``"model"`` with no declared dtype the frequencies are rounded to ``weight_dtype``, and the cached tables
        are rebuilt if that rounding changed. Otherwise the argument has no effect.

        Args:
            weight_dtype: Dtype of the token embedding weight.
        """
        if self.rotary_buffer_dtype != "model" or self._declared_dtype is not None:
            return
        rounding_dtype = weight_dtype
        if rounding_dtype != self._rounding_dtype:
            self._rounding_dtype = rounding_dtype
            self._cos_cache = None  # the cached tables carry the old rounding; the next forward rebuilds them
