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
#
# Provenance: the field names, defaults, parallel plans, default layer schedules and RoPE handling follow the Beam configuration of
# Hugging Face Transformers, src/transformers/models/beam/configuration_beam.py at tag v5.22.2
# (https://github.com/huggingface/transformers/blob/6d195c6262a0ac2ef44f7b9a308617562286ff45/src/transformers/models/beam/configuration_beam.py),
# Apache License 2.0, Copyright 2026 Reflection AI and the HuggingFace Inc. team.

"""Local configuration for the Beam architecture.

Transformers ships a ``beam`` configuration only from release 5.22.0, and older releases cannot parse Beam checkpoints
through ``AutoConfig``. Registering this class in ``_CUSTOM_CONFIG_REGISTRATIONS`` lets every supported Transformers
release load them, with the fields and defaults of the upstream class.
"""

# No `from __future__ import annotations` here: `@strict` validates field types only from evaluated annotations.
from huggingface_hub.dataclasses import strict
from transformers.configuration_utils import PreTrainedConfig
from transformers.modeling_rope_utils import RopeParameters

from nemo_automodel.components.models.beam.flops import model_flops

# Extra `config.json` entries that Transformers forwards to `__post_init__`.
_JsonValue = str | int | float | bool | list | dict | None


@strict
class BeamConfig(PreTrainedConfig):
    """Architecture settings of the released Beam checkpoints.

    ``layer_types`` defaults to sliding-window attention, with full attention on every sixth layer and on the last
    layer. ``mlp_layer_types`` defaults to three dense SwiGLU layers followed by MoE layers. ``rope_parameters`` is keyed
    by attention type, and a ``None`` entry marks a layer type that runs without positional encoding.
    """

    model_type = "beam"
    flops_formula = staticmethod(model_flops)
    keys_to_ignore_at_inference = ["past_key_values"]

    # Read by the Hugging Face Beam model (``force_hf``); the native model takes its plans from the recipe.
    base_model_tp_plan = {
        "layers.*.mlp.experts.gate_up_proj": "packed_colwise",
        "layers.*.mlp.experts.down_proj": "rowwise",
        "layers.*.mlp.experts": "moe_tp_experts",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    base_model_ep_plan = {
        "layers.*.mlp.experts.gate_up_proj": "grouped_gemm",
        "layers.*.mlp.experts.down_proj": "grouped_gemm",
        "layers.*.mlp.experts": "ep_dispatch_experts",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    vocab_size: int = 151936
    hidden_size: int = 5120
    intermediate_size: int = 20480
    num_hidden_layers: int = 52
    num_attention_heads: int = 48
    num_key_value_heads: int = 8
    hidden_act: str = "silu"
    max_position_embeddings: int = 8192
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    tie_word_embeddings: bool = False
    rope_parameters: RopeParameters | dict | None = None
    attention_bias: bool = False
    sliding_window: int | None = 512
    attention_dropout: float | int = 0.0
    moe_intermediate_size: int = 2560
    num_experts_per_tok: int = 8
    num_experts: int = 256
    norm_topk_prob: bool = True
    output_router_logits: bool = False
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    head_dim: int = 128
    layer_types: list[str] | None = None
    mlp_layer_types: list[str] | None = None
    n_group: int | None = 8
    topk_group: int | None = 4
    routed_scaling_factor: int | float = 2.5
    final_logit_softcapping: int | float | None = 30.0

    def __post_init__(self, **kwargs: _JsonValue) -> None:
        """Fill the default layer schedules and RoPE table, then run the base initialization."""
        if self.layer_types is None:
            self.layer_types = [
                "full_attention" if (i + 1) % 6 == 0 or i == self.num_hidden_layers - 1 else "sliding_attention"
                for i in range(self.num_hidden_layers)
            ]
        if self.mlp_layer_types is None:
            num_dense_layers = min(3, self.num_hidden_layers)
            self.mlp_layer_types = ["dense"] * num_dense_layers + ["sparse"] * (
                self.num_hidden_layers - num_dense_layers
            )
        if self.rope_parameters is None:
            self.rope_parameters = {
                "sliding_attention": {"rope_type": "default", "rope_theta": self.default_theta},
                "full_attention": None,
            }
        super().__post_init__(**kwargs)

    def convert_rope_params_to_dict(self, **kwargs: _JsonValue) -> dict[str, _JsonValue]:
        """Keep ``rope_parameters`` keyed by attention type.

        The base implementation standardizes one flat RoPE mapping and would add top-level RoPE keys next to the
        per-type entries.
        """
        return kwargs

    def validate_architecture(self) -> None:
        """Require the query heads to divide evenly over the key/value heads."""
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads: "
                f"{self.num_attention_heads} % {self.num_key_value_heads} != 0"
            )
