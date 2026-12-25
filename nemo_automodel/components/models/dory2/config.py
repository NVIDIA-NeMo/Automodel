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

"""Configuration of Dory2.0, a looped hybrid of gated delta product (GDP), attention and MLP layers.

The fields follow the released checkpoint's ``config.json``
(``nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16``). Every layer holds one mixer, named by ``layer_types``:
``"linear_attention"`` (GDP), ``"full_attention"`` (attention without positional embedding) or ``"mlp"``.
"""

from typing import Any, Literal

from huggingface_hub.dataclasses import strict
from transformers import PretrainedConfig

LAYER_TYPES = ("linear_attention", "full_attention", "mlp")

# Layer pattern of the released checkpoint: M = GDP, * = attention, - = MLP.
_RELEASED_PATTERN = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-"
_PATTERN_TYPES = {"M": "linear_attention", "*": "full_attention", "-": "mlp"}


@strict
class Dory2Config(PretrainedConfig):
    """Configuration of the Dory2.0 looped GDP-hybrid LM (``model_type="dory2"``).

    Layers ``[0, n_input_layers)`` run once, the next ``n_recurrent_layers`` run ``n_recurrent_loops`` times with
    shared weights, and the last ``n_output_layers`` run once. The recurrent and output layers are conditioned on the
    loop's progress and the loop budget (``loop_conditioning_*``, ``loop_adapter_rank``).
    """

    model_type = "dory2"
    keys_to_ignore_at_inference = ["past_key_values"]

    vocab_size: int = 131072
    hidden_size: int = 3072
    num_hidden_layers: int = 52
    layer_types: list[str] | None = None
    n_input_layers: int = 14
    n_recurrent_layers: int = 24
    n_output_layers: int = 14
    n_recurrent_loops: int = 4
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 12288
    hidden_act: str = "relu2"
    linear_num_value_heads: int = 96
    linear_value_head_dim: int = 32
    linear_num_key_heads: int = 8
    linear_key_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    loop_conditioning_hidden_size: int = 256
    loop_conditioning_max_loops: int = 4
    loop_adapter_rank: int = 256
    loop_input_mixing: bool = True
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 262144
    # Standard deviation of freshly initialized weights (not stored in the released checkpoint).
    initializer_range: float = 0.0162
    # KV cache of the recurrent block's attention during generation: "per_loop" keeps one cache per loop (the
    # only mode implemented here). ``Literal`` makes ``@strict`` reject other values, including ones that
    # ``from_pretrained`` sets after construction.
    recurrent_kv_cache_mode: Literal["per_loop"] = "per_loop"
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs: Any) -> None:
        """Fill the released layer pattern for unset ``layer_types``.

        Args:
            **kwargs: Forwarded unchanged to ``PretrainedConfig.__post_init__`` (untyped there).
        """
        if self.layer_types is None:
            self.layer_types = [_PATTERN_TYPES[kind] for kind in _RELEASED_PATTERN]
        super().__post_init__(**kwargs)

    # Transformers' generic validator does not know the "linear_attention" / "mlp" layer types of this model.
    def validate_layer_type(self) -> None:
        """Check that ``layer_types`` has one supported entry per layer.

        Raises:
            ValueError: If the length differs from ``num_hidden_layers`` or a type is not in ``LAYER_TYPES``.
        """
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must have num_hidden_layers entries")
        if set(self.layer_types) - set(LAYER_TYPES):
            raise ValueError(f"Unsupported Dory2 layer types: {sorted(set(self.layer_types) - set(LAYER_TYPES))}")

    def validate_architecture(self) -> None:
        """Check the layer partition, the loop counts, the head grouping and the fixed architecture choices.

        Raises:
            ValueError: If the input / recurrent / output layers do not partition ``num_hidden_layers``, a loop count
                or dimension is not positive, the heads do not group evenly, or the activation or embedding tying
                differs from the released model.
        """
        partition = (self.n_input_layers, self.n_recurrent_layers, self.n_output_layers)
        if min(partition) < 0 or sum(partition) != self.num_hidden_layers:
            raise ValueError("n_input_layers + n_recurrent_layers + n_output_layers must equal num_hidden_layers")
        if self.n_recurrent_layers < 1 or self.n_recurrent_loops < 1 or self.loop_conditioning_max_loops < 1:
            raise ValueError("n_recurrent_layers, n_recurrent_loops and loop_conditioning_max_loops must be >= 1")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads")
        if self.loop_conditioning_hidden_size % 2 or self.loop_adapter_rank < 0:
            raise ValueError("loop_conditioning_hidden_size must be even and loop_adapter_rank >= 0")
        if self.hidden_act != "relu2" or self.tie_word_embeddings:
            raise ValueError("Dory2 requires squared-ReLU MLPs and untied embeddings")


__all__ = ["Dory2Config", "LAYER_TYPES"]
