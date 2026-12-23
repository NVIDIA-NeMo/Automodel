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

"""Relic-Y2K uses the Qwen3 weight layout with a distinct RoPE base for local attention."""

import math
from copy import copy
from dataclasses import dataclass

import torch
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb as apply_rope_in_input_dtype

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.tie_word_embeddings import (
    TieSupport,
    reject_unsupported_tie_word_embeddings,
)
from nemo_automodel.components.models.llama.rope_utils import Qwen2RotaryEmbedding
from nemo_automodel.components.models.qwen3.model import Qwen3ForCausalLM, Qwen3Model


class _Y2kSwaModel(Qwen3Model):
    """Qwen3 decoder with independent local and global rotary tables."""

    def __init__(self, config: Qwen3Config, backend: BackendConfig) -> None:
        # Transformers stores this checkpoint-specific field on Qwen3Config.
        try:
            local_theta = config.rope_local_base_freq
        except AttributeError as exc:
            raise ValueError("Relic-Y2K requires rope_local_base_freq for sliding attention.") from exc
        if local_theta is None or not math.isfinite(local_theta) or local_theta <= 0:
            raise ValueError(f"Expected a positive rope_local_base_freq, got {local_theta}.")
        if len(config.layer_types) != config.num_hidden_layers or set(config.layer_types) - {
            "sliding_attention",
            "full_attention",
        }:
            raise ValueError("Relic-Y2K layer_types must specify sliding_attention or full_attention for each layer.")
        if "sliding_attention" in config.layer_types and (config.sliding_window is None or config.sliding_window < 1):
            raise ValueError("Relic-Y2K sliding_attention requires a positive sliding_window.")
        rope = config.rope_parameters
        if rope.get("rope_type") != "default" or rope.get("partial_rotary_factor", 1.0) != 1.0:
            raise ValueError(f"Relic-Y2K requires unscaled, full-head RoPE, got {rope}.")
        if not math.isfinite(rope["rope_theta"]) or rope["rope_theta"] <= 0:
            raise ValueError(f"Expected a positive rope_theta, got {rope['rope_theta']}.")
        super().__init__(config, backend)
        local_config = copy(config)
        local_config.rope_parameters = {**rope, "rope_theta": local_theta}
        self.local_rotary_emb = Qwen2RotaryEmbedding(config=local_config, rope_fusion=backend.rope_fusion)
        # Relic rounds both the coefficients and the products to the activation dtype.
        for layer in self.layers:
            layer.self_attn.rotate = apply_rope_in_input_dtype

    def _position_embeddings(
        self, hidden_states: torch.Tensor, position_ids: torch.Tensor, *, qkv_format: str, cp_size: int
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Compute both tables once per forward following Qwen3Model._position_embeddings.

        Args:
            hidden_states: Tensor of shape [batch, sequence, hidden] or packed [tokens, hidden].
            position_ids: Tensor of shape [batch, sequence] or packed [tokens].
            qkv_format: Padded BSHD or packed THD layout.
            cp_size: Number of context-parallel ranks.

        Returns:
            Per attention type, cosine and sine of shape [batch, sequence, head_dim] or
            [tokens, head_dim]. Relic rounds FP32 coefficients to the activation dtype before rotation.
        """
        tables = {}
        for kind, rotary in (("full_attention", self.rotary_emb), ("sliding_attention", self.local_rotary_emb)):
            cos, sin = rotary(hidden_states, position_ids, qkv_format=qkv_format, cp_size=cp_size)[:2]
            tables[kind] = (cos.to(hidden_states.dtype), sin.to(hidden_states.dtype))
        return tables


class Y2kSwaForCausalLM(Qwen3ForCausalLM):
    """Relic-Y2K causal LM with untied embeddings and mixed sliding and full attention."""

    _model_cls = _Y2kSwaModel
    tie_word_embeddings_support: TieSupport = TieSupport.UNTIED_ONLY
    _tied_weights_keys = {}

    @dataclass(frozen=True)
    class ModelCapabilities:
        """Context parallelism is validated with packed THD and Transformer Engine attention."""

        supports_tp: bool = False
        supports_cp: bool = True
        supports_pp: bool = False
        supports_ep: bool = False

    def __init__(
        self, config: Qwen3Config, backend: BackendConfig | None = None, *, logits_dtype: torch.dtype | None = None
    ) -> None:
        reject_unsupported_tie_word_embeddings(type(self), config)
        super().__init__(config, backend, logits_dtype=logits_dtype)


ModelClass = Y2kSwaForCausalLM
