# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration of the released Ergo MoE architecture."""

from __future__ import annotations

import math
from typing import Any, Literal, TypedDict

import torch
from transformers import PretrainedConfig

from nemo_automodel.components.models.ergo.flops import model_flops
from nemo_automodel.components.moe.config import MoEConfig


class ErgoQuantizationConfig(TypedDict):
    """``quantization_config`` block in the ``config.json`` of the MXFP4 release.

    Attributes:
        quant_method: Storage format of the routed-expert projections. Every other tensor of that release is
            stored in floating point, as in the BF16 release.
    """

    quant_method: Literal["mxfp4"]


class ErgoConfig(PretrainedConfig):
    """Describe the local/global GQA, ReLU-squared MoE and FP32 residual contract.

    Defaults describe the released 64-layer, 256-expert target. Smaller values
    permit independent numerical tests without changing the architecture.
    """

    model_type = "ergo"
    flops_formula = staticmethod(model_flops)

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 8192,
        num_hidden_layers: int = 64,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        intermediate_size: int = 4096,
        max_position_embeddings: int = 1048576,
        rope_theta: float = 1000000.0,
        rms_norm_eps: float = 1e-12,
        global_attention_every_n_layers: int = 4,
        local_attention_window: int = 512,
        global_attention_scale: float | None = None,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        num_dense_blocks: int = 1,
        first_dense_intermediate_size: int = 32768,
        moe_intermediate_size: int = 4096,
        shared_intermediate_size: int = 8192,
        moe_routed_scaling_factor: float = math.sqrt(8),
        moe_routing_method: str = "sigmoid_topk",
        moe_load_balance_strategy: str = "deepseek",
        moe_expert_output_rms_norm: bool = True,
        moe_latent_size: int = 0,
        source_tp_size: int = 1,
        initializer_range: float = 0.02,
        compute_dtype: str | None = None,
        elementwise_backend: Literal["torch", "fused"] = "torch",
        quantization_config: ErgoQuantizationConfig | None = None,
        tie_word_embeddings: bool = False,
        bos_token_id: int = 2,
        eos_token_id: int = 1,
        pad_token_id: int = 0,
        **kwargs: Any,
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
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.global_attention_every_n_layers = global_attention_every_n_layers
        self.local_attention_window = local_attention_window
        self.global_attention_scale = global_attention_scale
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.num_dense_blocks = num_dense_blocks
        self.first_dense_intermediate_size = first_dense_intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.moe_routed_scaling_factor = moe_routed_scaling_factor
        self.moe_routing_method = moe_routing_method
        self.moe_load_balance_strategy = moe_load_balance_strategy
        self.moe_expert_output_rms_norm = moe_expert_output_rms_norm
        self.moe_latent_size = moe_latent_size
        self.source_tp_size = source_tp_size
        self.initializer_range = initializer_range
        self.compute_dtype = compute_dtype
        # Kernels of the RMSNorm and residual chains and of the dense ReLU squared: "torch" runs the eager
        # operators, "fused" one kernel per chain on CUDA: Transformer Engine's squared ReLU, QuACK's RMSNorm,
        # and this model's Triton kernels where no library covers the chain (the same arithmetic; sums are
        # accumulated in another order).
        self.elementwise_backend = elementwise_backend
        # Set by the MXFP4 release, whose routed experts load packed (peft.expert_weight_format: mxfp4); None
        # for floating-point weights.
        self.quantization_config = quantization_config
        self.use_cache = False
        self.architectures = ["ErgoForCausalLM"]
        self.validate_architecture()

    def validate_architecture(self) -> None:
        """Reject shapes and checkpoint variants not described by this implementation."""
        if self.compute_dtype not in (None, "float32", "bfloat16"):
            raise ValueError("Ergo compute_dtype must be float32 or bfloat16")
        if self.elementwise_backend not in ("torch", "fused"):
            raise ValueError(f"Ergo elementwise_backend must be 'torch' or 'fused', got {self.elementwise_backend!r}")
        dimensions = (
            self.vocab_size,
            self.hidden_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.max_position_embeddings,
            self.global_attention_every_n_layers,
            self.local_attention_window,
            self.num_experts,
            self.num_experts_per_tok,
            self.first_dense_intermediate_size,
            self.moe_intermediate_size,
            self.shared_intermediate_size,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in dimensions):
            raise ValueError("Ergo dimensions must be positive integers")
        if self.hidden_size != self.num_attention_heads * self.head_dim or self.head_dim % 2:
            raise ValueError("Ergo requires hidden_size = num_attention_heads * even head_dim")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("Ergo query heads must be divisible by KV heads")
        if not 0 <= self.num_dense_blocks < self.num_hidden_layers:
            raise ValueError("Ergo requires at least one MoE block after the leading dense blocks")
        if self.num_experts_per_tok > self.num_experts:
            raise ValueError("Ergo top-k cannot exceed the expert count")
        for value in (self.rope_theta, self.rms_norm_eps, self.moe_routed_scaling_factor, self.initializer_range):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Ergo scales, epsilon and initializer_range must be finite and positive")
        if self.global_attention_scale is not None and (
            isinstance(self.global_attention_scale, bool)
            or not math.isfinite(self.global_attention_scale)
            or self.global_attention_scale <= 0
        ):
            raise ValueError("global_attention_scale must be finite and positive")
        if (self.moe_routing_method, self.moe_load_balance_strategy, self.moe_expert_output_rms_norm) != (
            "sigmoid_topk",
            "deepseek",
            True,
        ):
            raise ValueError("Ergo requires sigmoid_topk, deepseek correction bias and per-expert RMSNorm")
        if self.source_tp_size != 1 or self.tie_word_embeddings:
            raise ValueError("Ergo supports untied source_tp_size=1 checkpoints")
        if self.moe_latent_size != 0:
            raise ValueError(f"Ergo supports moe_latent_size=0 checkpoints only, got {self.moe_latent_size}")
        if self.quantization_config is not None and self.quantization_config != {"quant_method": "mxfp4"}:
            raise ValueError(
                "Ergo reads quantized checkpoints whose quantization_config is {'quant_method': 'mxfp4'} only, "
                f"got {self.quantization_config}"
            )

    def build_moe_config(self, dtype: torch.dtype) -> MoEConfig:
        """Construct the shared non-gated expert configuration with a fixed bias."""
        return MoEConfig(
            dim=self.hidden_size,
            inter_dim=self.first_dense_intermediate_size,
            moe_inter_dim=self.moe_intermediate_size,
            n_routed_experts=self.num_experts,
            n_shared_experts=0,
            n_activated_experts=self.num_experts_per_tok,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=True,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="sigmoid_with_bias",
            route_scale=self.moe_routed_scaling_factor,
            norm_topk_prob=True,
            expert_activation="relu2",
            apply_router_weight_after_down=True,
            router_weights_fp32=True,
            force_e_score_correction_bias=True,
            gate_dtype=torch.float32,
            dtype=dtype,
        )
