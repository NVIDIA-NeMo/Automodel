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

"""Native configuration for the River-1 decoder.

Architecture reference (config.json and configuration_river1.py)
https://huggingface.co/riverai-org/River-1-Base/tree/ddbd2d063c14c2d8f905eba3088f02e3214776cc
River-1 Open Model License Agreement, Copyright © River AI Inc.
"""

from __future__ import annotations

from copy import deepcopy
from typing import TypedDict

from transformers import PretrainedConfig

from nemo_automodel.components.models.river1.flops import model_flops

ConfigValue = bool | int | float | str | list["ConfigValue"] | dict[str, "ConfigValue"] | None


class EngramConfig(TypedDict):
    """N-gram embedding table geometry from the checkpoint."""

    dim: int
    heads: int
    layers: list[int]
    max_ngram: int
    table_rows: dict[str | int, int]


class NumericalContract(TypedDict, total=False):
    """Precision settings published with River-1 inference weights."""

    dense_nvfp4_projections: bool
    engram_gate_smooth: bool
    expert_down_nvfp4: bool
    expert_megakernel_bf16_act: bool
    expert_nvfp4_native: bool
    fp8_gemms: str
    mla_latent_bf16: bool
    nvfp4_last_sixth: bool
    per_row_dense_nvfp4: bool
    fp8_attn_fwd: bool
    fp8_kv_fake_quant: bool
    dense_nvfp4_exclude_layers: list[int]


DEFAULT_NUMERICAL_CONTRACT: NumericalContract = {
    "dense_nvfp4_projections": True,
    "engram_gate_smooth": True,
    "expert_down_nvfp4": False,
    "expert_megakernel_bf16_act": True,
    "expert_nvfp4_native": True,
    "fp8_gemms": "dense_experts",
    "mla_latent_bf16": True,
    "nvfp4_last_sixth": False,
    "per_row_dense_nvfp4": True,
}


DEFAULT_ENGRAM_CONFIG: EngramConfig = {
    "dim": 160,
    "heads": 8,
    "layers": [1, 30],
    "max_ngram": 4,
    "table_rows": {"1": 733337300, "30": 733351712},
}


class River1Config(PretrainedConfig):
    """Configure local GQA, global MLA, latent experts, and n-gram memory."""

    model_type = "river_1"
    flops_formula = staticmethod(model_flops)
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        *,
        vocab_size: int = 128256,
        hidden_size: int = 8192,
        num_hidden_layers: int = 62,
        num_attention_heads: int = 64,
        head_dim: int = 128,
        local_kv_heads: int = 16,
        global_kv_heads: int = 8,
        num_key_value_heads: int | None = None,
        sliding_window: int = 2048,
        global_every: int = 4,
        final_layer_global: bool = True,
        global_mla_projected: bool = True,
        global_mla_latent_dim: int | None = None,
        global_mla_kv_heads: int | None = None,
        global_mla_head_dim: int = 128,
        global_ssmax: bool = True,
        global_ssmax_clipped: bool = True,
        rope_theta: float = 10000.0,
        rotary_dim: int = 64,
        rope_on_global_layers: bool = False,
        rotary_pairs: str = "adjacent",
        qk_norm_eps: float = 1e-06,
        qk_mult: float = 1.3,
        exclusive_self_attention_eps: float = 1e-06,
        short_conv_kernel: int = 4,
        layer_norm_eps: float = 1e-05,
        gated_norm_rank: int = 128,
        gated_norm_sites: list[str] | tuple[str, ...] = ("embedding", "attention", "mlp", "readout"),
        mhc_streams: int = 4,
        mhc_sinkhorn_iters: int = 20,
        mhc_eps: float = 1e-06,
        mhc_pre_simplex: bool = True,
        mhc_post_softcap: float | None = 3.0,
        mhc_pre_softcap: float | None = None,
        num_experts: int = 1536,
        num_experts_per_token: int = 16,
        expert_intermediate_size: int = 2048,
        latent_dim: int = 4096,
        num_shared_experts: int = 2,
        shared_expert_intermediate_size: int = 4096,
        dense_layers: int = 0,
        router_fp32_first_layers: int = 1,
        router_combine_sum: float = 2.5,
        router_combine_eps: float = 1e-09,
        max_position_embeddings: int = 1048576,
        # An explicit None builds the model without Engram.
        engram_config: EngramConfig | None = DEFAULT_ENGRAM_CONFIG,
        engram_file: str = "engram.json",
        tanh_bf16_file: str = "tanh_bf16.npz",
        numerical_contract: NumericalContract | None = None,
        use_cache: bool = True,
        initializer_range: float = 0.02,
        enable_routing_replay: bool = False,
        use_lora_projections: bool = False,
        tie_word_embeddings: bool = False,
        bos_token_id: int = 128000,
        eos_token_id: int = 128001,
        pad_token_id: int = 128001,
        **kwargs: ConfigValue,
    ) -> None:
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.local_kv_heads = local_kv_heads
        self.global_kv_heads = global_kv_heads
        self.num_key_value_heads = local_kv_heads if num_key_value_heads is None else num_key_value_heads
        self.sliding_window = sliding_window
        self.global_every = global_every
        self.final_layer_global = final_layer_global
        self.global_mla_projected = global_mla_projected
        self.global_mla_latent_dim = hidden_size // 16 if global_mla_latent_dim is None else global_mla_latent_dim
        self.global_mla_kv_heads = hidden_size // 256 if global_mla_kv_heads is None else global_mla_kv_heads
        self.global_mla_head_dim = global_mla_head_dim
        self.global_ssmax = global_ssmax
        self.global_ssmax_clipped = global_ssmax_clipped
        self.rope_theta = rope_theta
        self.rotary_dim = rotary_dim
        self.rope_on_global_layers = rope_on_global_layers
        self.rotary_pairs = rotary_pairs
        self.qk_norm_eps = qk_norm_eps
        self.qk_mult = qk_mult
        self.exclusive_self_attention_eps = exclusive_self_attention_eps
        self.short_conv_kernel = short_conv_kernel
        self.layer_norm_eps = layer_norm_eps
        self.gated_norm_rank = gated_norm_rank
        self.gated_norm_sites = list(gated_norm_sites)
        self.mhc_streams = mhc_streams
        self.mhc_sinkhorn_iters = mhc_sinkhorn_iters
        self.mhc_eps = mhc_eps
        self.mhc_pre_simplex = mhc_pre_simplex
        self.mhc_post_softcap = mhc_post_softcap
        self.mhc_pre_softcap = mhc_pre_softcap
        self.num_experts = num_experts
        self.num_experts_per_token = num_experts_per_token
        self.expert_intermediate_size = expert_intermediate_size
        self.latent_dim = latent_dim
        self.num_shared_experts = num_shared_experts
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.dense_layers = dense_layers
        self.router_fp32_first_layers = router_fp32_first_layers
        self.router_combine_sum = router_combine_sum
        self.router_combine_eps = router_combine_eps
        self.max_position_embeddings = max_position_embeddings
        self.engram_config = deepcopy(engram_config)
        self.engram_file = engram_file
        self.tanh_bf16_file = tanh_bf16_file
        self.numerical_contract = deepcopy(
            DEFAULT_NUMERICAL_CONTRACT if numerical_contract is None else numerical_contract
        )
        self.use_cache = use_cache
        self.initializer_range = initializer_range
        self.enable_routing_replay = enable_routing_replay
        self.use_lora_projections = use_lora_projections

        if dense_layers:
            raise ValueError("River-1 expects dense_layers=0")
        if rotary_pairs != "adjacent":
            raise ValueError("River-1 supports adjacent rotary_pairs")
        if not global_mla_projected or rope_on_global_layers:
            raise ValueError("River-1 global layers require projected MLA without rotary embeddings")
        if global_every < 1 or sliding_window < 1:
            raise ValueError("global_every and sliding_window must be positive")
        if not 1 <= num_experts_per_token <= num_experts:
            raise ValueError("num_experts_per_token must be between 1 and num_experts")
        if set(gated_norm_sites) - {"embedding", "attention", "mlp", "readout"}:
            raise ValueError(f"Unknown gated norm site in {gated_norm_sites}")

    def is_global_layer(self, layer_idx: int) -> bool:
        """Return whether the zero-based layer attends to the entire document."""
        ordinal = layer_idx + 1
        return ordinal % self.global_every == 0 or (self.final_layer_global and ordinal == self.num_hidden_layers)

    def is_mla_layer(self, layer_idx: int) -> bool:
        """Return whether the layer projects a compressed KV latent."""
        return self.global_mla_projected and self.is_global_layer(layer_idx)

    def is_fp32_router_layer(self, layer_idx: int) -> bool:
        """Return whether routing uses the initial FP32 router policy."""
        return layer_idx < self.router_fp32_first_layers

    def layer_head_dim(self, layer_idx: int) -> int:
        """Return the channel count of each attention head."""
        return self.global_mla_head_dim if self.is_mla_layer(layer_idx) else self.head_dim

    def layer_num_heads(self, layer_idx: int) -> int:
        """Return the number of query heads for this layer."""
        if self.is_mla_layer(layer_idx):
            return self.hidden_size // self.global_mla_head_dim
        return self.num_attention_heads

    def layer_num_kv_heads(self, layer_idx: int) -> int:
        """Return the number of active KV heads."""
        if self.is_mla_layer(layer_idx):
            return self.global_mla_kv_heads
        return self.global_kv_heads if self.is_global_layer(layer_idx) else self.local_kv_heads

    @property
    def stored_kv_heads(self) -> int:
        """Return the allocated KV head count for uncompressed projections."""
        return max(self.local_kv_heads, self.global_kv_heads)

    def layer_rotary_dim(self, layer_idx: int) -> int:
        """Return the number of rotated channels."""
        return 0 if self.is_global_layer(layer_idx) and not self.rope_on_global_layers else self.rotary_dim

    @property
    def engram_layers(self) -> tuple[int, ...]:
        """Return zero-based layer indices with n-gram memory."""
        return tuple(self.engram_config["layers"]) if self.engram_config else ()

    def engram_table_rows(self, layer_idx: int) -> int:
        """Return the row count for the specified memory table."""
        if self.engram_config is None:
            raise ValueError("engram_config is not set")
        rows = self.engram_config["table_rows"]
        return rows[layer_idx] if layer_idx in rows else rows[str(layer_idx)]
