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

"""Configuration of the Dory latent-recurrent nGPT language model.

The fields and their meaning follow the released checkpoints' ``config.json``: every block holds one mixer, so
``num_hidden_layers`` and the ``n_*_layers`` counts are in blocks and ``layer_types`` lists ``"mlp"`` blocks next to
the attention blocks. Transformers' own ``DoryConfig`` (5.24+) pairs the blocks into decoder layers on load and
halves those counts; this class keeps the block layout that :class:`DoryForCausalLM` is built from, and is
registered for ``model_type="dory"`` ahead of the built-in one.
"""

from typing import Any

from huggingface_hub.dataclasses import strict
from transformers import PretrainedConfig


@strict
class DoryConfig(PretrainedConfig):
    """Configuration of the Dory latent-recurrent nGPT LM (``model_type="dory"``), in single-mixer blocks.

    Blocks ``[0, n_input_layers)`` run once, the next ``n_recurrent_layers`` blocks run ``n_recurrent_loops`` times
    with shared weights, and the last ``n_output_layers`` blocks run once.
    """

    model_type = "dory"
    keys_to_ignore_at_inference = ["past_key_values"]

    vocab_size: int = 131072
    hidden_size: int = 2560
    num_hidden_layers: int = 72
    intermediate_size: int = 7168
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    max_position_embeddings: int = 262144
    initializer_range: float = 0.0177
    sliding_window: int | None = 1024
    rope_parameters: dict | None = None
    layer_types: list[str] | None = None
    ngpt_alpha_init: float = 0.05
    attention_output_gate_logit_scale_init: float | None = None
    n_input_layers: int = 16
    n_recurrent_layers: int | None = None
    n_output_layers: int = 16
    n_recurrent_loops: int = 2
    # KV cache of the recurrent block during generation: "per_loop" keeps one slot per loop (the only mode
    # implemented; the released checkpoints set it).
    recurrent_kv_cache_mode: str = "per_loop"
    hidden_act: str = "silu"
    mlp_bias: bool = False
    attention_bias: bool = False
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs: Any) -> None:
        """Fill the released Dory defaults for unset ``layer_types``, ``rope_parameters`` and ``n_recurrent_layers``.

        Args:
            **kwargs: Forwarded unchanged to ``PretrainedConfig.__post_init__`` (untyped there).
        """
        if self.layer_types is None:
            self.layer_types = [
                "mlp" if i % 2 else ("full_attention" if i % 8 == 6 else "sliding_attention")
                for i in range(self.num_hidden_layers)
            ]
        if self.rope_parameters is None:
            self.rope_parameters = {
                kind: {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 1.0}
                for kind in ("sliding_attention", "full_attention")
            }
        if self.n_recurrent_layers is None:
            self.n_recurrent_layers = self.num_hidden_layers - self.n_input_layers - self.n_output_layers
        super().__post_init__(**kwargs)

    # Transformers' generic validators know neither the "mlp" layer type nor per-layer-type RoPE.
    def validate_layer_type(self) -> None:
        """Check that ``layer_types`` has one supported entry per block.

        Raises:
            ValueError: If the length differs from ``num_hidden_layers`` or a type is not ``sliding_attention``,
                ``full_attention`` or ``mlp``.
        """
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must have num_hidden_layers entries")
        if set(self.layer_types) - {"sliding_attention", "full_attention", "mlp"}:
            raise ValueError(f"Unsupported Dory layer types: {sorted(set(self.layer_types))}")

    def validate_rope(self) -> None:
        """Check that every attention layer type has default RoPE with full rotary dimension.

        Raises:
            ValueError: If an attention layer type lacks default RoPE with a positive ``rope_theta``, or its
                ``partial_rotary_factor`` is not 1.
        """
        for kind in set(self.layer_types) - {"mlp"}:
            rope = self.rope_parameters.get(kind)
            if rope is None or rope.get("rope_type", "default") != "default" or float(rope["rope_theta"]) <= 0:
                raise ValueError(f"Dory requires default RoPE with a positive rope_theta for {kind}")
            if float(rope.get("partial_rotary_factor", 1.0)) != 1.0:
                raise ValueError("Dory implementation supports partial_rotary_factor=1.0 only")

    def validate_architecture(self) -> None:
        """Check the block partition, the loop count, GQA, the KV-cache mode and the fixed architecture choices.

        Raises:
            ValueError: If the input / recurrent / output blocks do not partition ``num_hidden_layers``, there is no
                recurrent loop, the query heads are not a multiple of the KV heads, ``recurrent_kv_cache_mode`` is
                not ``"per_loop"``, or the activation, biases or embedding tying differ from the released model.
        """
        if self.n_input_layers + self.n_recurrent_layers + self.n_output_layers != self.num_hidden_layers:
            raise ValueError("n_input_layers + n_recurrent_layers + n_output_layers must equal num_hidden_layers")
        if self.n_recurrent_loops < 1:
            raise ValueError("n_recurrent_loops must be >= 1")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.recurrent_kv_cache_mode != "per_loop":
            raise ValueError(
                "Dory implements recurrent_kv_cache_mode='per_loop' only (one KV-cache slot per recurrent loop); "
                f"got {self.recurrent_kv_cache_mode!r}"
            )
        if self.hidden_act != "silu" or self.mlp_bias or self.attention_bias or self.tie_word_embeddings:
            raise ValueError("Dory requires SiLU, bias-free projections and untied embeddings")


__all__ = ["DoryConfig"]
