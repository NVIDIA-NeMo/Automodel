# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AutoModel configurations for the released GLM-5.4 multimodal checkpoint."""

from __future__ import annotations

from typing import TypeAlias, TypedDict

import torch

from nemo_automodel.components.models.glm5_next.config import Glm5NextConfig, Glm5NextVisionConfig
from nemo_automodel.components.models.glm_loop.flops import model_flops
from nemo_automodel.components.models.glm_moe_dsa.config import GlmMoeDsaConfig

# HF config keywords are checkpoint JSON fields, with torch.dtype also accepted in memory.
_ConfigValue: TypeAlias = (
    str | int | float | bool | torch.dtype | list["_ConfigValue"] | dict[str, "_ConfigValue"] | None
)


class _LoopConfig(TypedDict):
    """Decoder layers in ``[core_start, core_end)`` run once per pass."""

    core_start: int
    core_end: int
    num_passes: int


class GlmLoopTextConfig(GlmMoeDsaConfig):
    """Sparse MLA decoder with one contiguous region executed for multiple cycles."""

    model_type = "glm_loop_text"
    base_config_key = "text_config"
    ignore_keys_at_rope_validation = {"mrope_section"}
    flops_formula = staticmethod(model_flops)

    def __init__(
        self,
        loop_prelude_layers: int = 26,
        loop_layers: int = 28,
        loop_coda_layers: int = 24,
        loop_cycles: int = 2,
        loop_swa_window: int = 128,
        num_hidden_layers: int = 78,
        first_k_dense_replace: int = 3,
        mlp_layer_types: list[str] | None = None,
        indexer_types: list[str] | None = None,
        layer_types: list[str] | None = None,
        index_topk_pattern: str | list[str] | None = None,
        index_topk_freq: int | None = None,
        index_skip_topk_offset: int = 2,
        rope_parameters: dict[str, _ConfigValue] | None = None,
        position_embedding_type: str = "mrope-interleave",
        rope_interleave: bool = True,
        indexer_rope_interleave: bool = True,
        moe_router_dtype: str = "float32",
        scoring_func: str = "sigmoid",
        topk_method: str = "noaux_tc",
        num_nextn_predict_layers: int = 1,
        index_share_for_mtp_iteration: bool = True,
        **kwargs: _ConfigValue,
    ) -> None:
        self.loop_prelude_layers = loop_prelude_layers
        self.loop_layers = loop_layers
        self.loop_coda_layers = loop_coda_layers
        self.loop_cycles = loop_cycles
        self.loop_swa_window = loop_swa_window
        self.first_k_dense_replace = first_k_dense_replace
        self.index_skip_topk_offset = index_skip_topk_offset
        self.position_embedding_type = position_embedding_type
        self.rope_interleave = rope_interleave
        self.moe_router_dtype = moe_router_dtype
        self.scoring_func = scoring_func
        self.topk_method = topk_method
        self.num_nextn_predict_layers = num_nextn_predict_layers
        self.index_share_for_mtp_iteration = index_share_for_mtp_iteration
        if min(loop_prelude_layers, loop_coda_layers) < 0 or loop_layers < 1 or loop_cycles < 2 or loop_swa_window < 1:
            raise ValueError(
                "GLM-5.4 requires nonnegative prelude/coda, a nonempty loop, at least two cycles and a positive window"
            )
        if loop_prelude_layers + loop_layers + loop_coda_layers != num_hidden_layers:
            raise ValueError("GLM-5.4 loop regions must sum to num_hidden_layers")
        if position_embedding_type != "mrope-interleave" or not (rope_interleave and indexer_rope_interleave):
            raise ValueError("GLM-5.4 requires interleaved MRoPE in attention and the indexer")
        if (moe_router_dtype, scoring_func, topk_method) != ("float32", "sigmoid", "noaux_tc"):
            raise ValueError("GLM-5.4 requires a float32 sigmoid noaux_tc router")

        if mlp_layer_types is None:
            mlp_layer_types = ["dense" if i < first_k_dense_replace else "sparse" for i in range(num_hidden_layers)]
        if indexer_types is None and index_topk_pattern is None:
            if index_topk_freq is None:
                indexer_types = ["full" if i < 3 or i % 4 == 2 else "shared" for i in range(num_hidden_layers)]
            else:
                if index_topk_freq < 1:
                    raise ValueError("index_topk_freq must be positive")
                indexer_types = [
                    "full" if max(i - index_skip_topk_offset + 1, 0) % index_topk_freq == 0 else "shared"
                    for i in range(num_hidden_layers)
                ]
        if layer_types is None:
            layer_types = ["indexed_attention"] * num_hidden_layers
        if len(layer_types) != num_hidden_layers or set(layer_types) != {"indexed_attention"}:
            raise ValueError("layer_types must specify indexed_attention for every physical GLM-5.4 layer")

        rope = {
            "rope_type": "default",
            "rope_theta": 8_000_000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": [8, 12, 12],
        }
        rope.update(rope_parameters or {})
        if rope["rope_type"] != "default" or rope["partial_rotary_factor"] != 1.0:
            raise ValueError("GLM-5.4 requires default RoPE on the full qk_rope_head_dim")
        kwargs.setdefault("max_position_embeddings", 1_048_576)
        kwargs.setdefault("pad_token_id", 154820)
        kwargs.setdefault("bos_token_id", None)
        kwargs.setdefault("eos_token_id", [154820, 154827, 154829])
        super().__init__(
            num_hidden_layers=num_hidden_layers,
            mlp_layer_types=mlp_layer_types,
            indexer_types=indexer_types,
            index_topk_pattern=index_topk_pattern,
            index_topk_freq=index_topk_freq or 1,
            indexer_rope_interleave=indexer_rope_interleave,
            rope_parameters=rope,
            layer_types=layer_types,
            **kwargs,
        )
        if len(self.mlp_layer_types) != num_hidden_layers or set(self.mlp_layer_types) - {"dense", "sparse"}:
            raise ValueError("mlp_layer_types must give a dense/sparse value for each physical layer")
        if (
            len(self.indexer_types) != num_hidden_layers
            or set(self.indexer_types) - {"full", "shared"}
            or self.indexer_types[0] != "full"
        ):
            raise ValueError("indexer_types must begin with full and specify full/shared for every physical layer")
        sections = rope["mrope_section"]
        if (
            not isinstance(sections, list)
            or len(sections) != 3
            or not all(type(s) is int and s > 0 for s in sections)
            or 2 * sum(sections) != self.qk_rope_head_dim
        ):
            raise ValueError("mrope_section needs three positive widths summing to half qk_rope_head_dim")
        if self.index_head_dim < self.qk_rope_head_dim or self.index_head_dim & (self.index_head_dim - 1):
            raise ValueError("index_head_dim must be a power of two covering qk_rope_head_dim")
        if self.attention_bias or self.attention_dropout != 0:
            raise ValueError("GLM-5.4 supports unbiased attention with zero attention_dropout")
        if self.hidden_act != "silu":
            raise ValueError("GLM-5.4 requires SiLU gated MLPs")
        if self.num_attention_heads != self.num_key_value_heads or self.q_lora_rank is None:
            raise ValueError("GLM-5.4 requires equal Q/KV head counts and q_lora_rank")
        self.head_dim = self.qk_rope_head_dim

    @property
    def loop_config(self) -> _LoopConfig:
        """Expose the loop schedule for routing replay while keeping the original checkpoint fields."""
        return {
            "core_start": self.loop_prelude_layers,
            "core_end": self.loop_prelude_layers + self.loop_layers,
            "num_passes": self.loop_cycles,
        }

    @property
    def loop_core_layers(self) -> range:
        """Physical decoder layers executed on every loop pass."""
        loop = self.loop_config
        return range(loop["core_start"], loop["core_end"])

    @property
    def effective_num_hidden_layers(self) -> int:
        """Number of decoder block invocations per forward pass."""
        return self.num_hidden_layers + (self.loop_config["num_passes"] - 1) * len(self.loop_core_layers)


class GlmLoopVisionConfig(Glm5NextVisionConfig):
    """GLM vision encoder with an unclamped SwiGLU and 6144-wide merger output by default."""

    model_type = "glm_loop_vision"
    base_config_key = "vision_config"

    def __init__(
        self,
        out_hidden_size: int = 6144,
        swiglu_limit: float | None = None,
        hidden_act: str = "silu",
        attention_bias: bool = True,
        rope_parameters: dict[str, _ConfigValue] | None = None,
        **kwargs: _ConfigValue,
    ) -> None:
        rope = {"rope_type": "axial", "rope_theta": 10_000.0}
        if rope_parameters is not None and (rope | rope_parameters) != rope:
            raise ValueError("GLM-5.4 vision requires axial RoPE with rope_theta=10000")
        if not attention_bias:
            raise ValueError("GLM-5.4 vision requires attention_bias=True for its biased MLP projections")
        if hidden_act != "silu":
            raise ValueError("GLM-5.4 vision requires a SiLU MLP")
        super().__init__(out_hidden_size=out_hidden_size, swiglu_limit=swiglu_limit, hidden_act=hidden_act, **kwargs)
        self.rope_parameters = rope


class GlmLoopConfig(Glm5NextConfig):
    """Released image-text configuration, including the physical decoder schedule."""

    model_type = "glm_loop"
    flops_formula = staticmethod(model_flops)
    sub_configs = {"text_config": GlmLoopTextConfig, "vision_config": GlmLoopVisionConfig}

    def __init__(
        self,
        text_config: dict[str, _ConfigValue] | GlmLoopTextConfig | None = None,
        vision_config: dict[str, _ConfigValue] | GlmLoopVisionConfig | None = None,
        **kwargs: _ConfigValue,
    ) -> None:
        if kwargs.get("quantization_config"):
            raise ValueError(
                "GLM-5.4 training supports zai-org/GLM-5.4-BF16. The MXFP8 checkpoint requires 1x32 UE8M0 dequantization."
            )
        if not isinstance(text_config, GlmLoopTextConfig):
            text_config = GlmLoopTextConfig(**(text_config or {}))
        if not isinstance(vision_config, GlmLoopVisionConfig):
            vision_config = GlmLoopVisionConfig(**(vision_config or {}))
        kwargs.setdefault("dtype", text_config.dtype)
        kwargs.setdefault("eos_token_id", text_config.eos_token_id)
        super().__init__(text_config=text_config, vision_config=vision_config, **kwargs)

    def get_text_config(self, decoder: bool | None = None, encoder: bool | None = None) -> GlmLoopTextConfig:
        """Return the text decoder for multimodal Transformers consumers."""
        return self.text_config
