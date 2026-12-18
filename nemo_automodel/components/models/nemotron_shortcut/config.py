# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Provenance: follows the model's reference implementation by its authors (Apache License 2.0, Copyright NVIDIA
# Corporation and the HuggingFace Inc. team), not published yet; the URL and revision are added when it is.

"""Configuration of Nemotron Shortcut: a vision-language checkpoint config that nests the text decoder config."""

from __future__ import annotations

from typing import Literal, TypedDict, Unpack

import torch
from huggingface_hub.dataclasses import strict
from transformers import PretrainedConfig

from nemo_automodel.components.models.nemotron_shortcut.flops import checkpoint_flops, model_flops
from nemo_automodel.components.moe.config import MoEConfig

LayerType = Literal["linear_attention", "full_attention", "mlp", "shortcut_moe_attn", "shortcut_moe_gdp"]
RouterBiasSpace = Literal["score", "logit"]

LAYER_TYPES: tuple[LayerType, ...] = (
    "linear_attention",
    "full_attention",
    "mlp",
    "shortcut_moe_attn",
    "shortcut_moe_gdp",
)
SHORTCUT_LAYER_TYPES: tuple[LayerType, ...] = ("shortcut_moe_attn", "shortcut_moe_gdp")


class Nemotron4BaseConfigOptions(TypedDict, total=False):
    """Keys of ``config.json`` and of the Hugging Face loader that the base ``PretrainedConfig`` consumes."""

    architectures: list[str]
    dtype: str
    torch_dtype: str
    transformers_version: str
    model_type: str
    use_cache: bool
    name_or_path: str
    attn_implementation: str
    pad_token_id: int | None
    bos_token_id: int | None
    eos_token_id: int | None
    _name_or_path: str
    output_attentions: bool


class Nemotron4RopeParameters(TypedDict):
    """Rotary settings of the Pixtral vision tower."""

    rope_type: str
    rope_theta: float


class Nemotron4VisionConfigDict(TypedDict, total=False):
    """The ``vision_config`` block of a Nemotron Shortcut ``config.json`` (a Pixtral vision tower)."""

    model_type: str
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    head_dim: int
    num_channels: int
    image_size: int
    patch_size: int
    hidden_act: str
    attention_dropout: float
    initializer_range: float
    rope_parameters: Nemotron4RopeParameters


class Nemotron4TextConfigDict(TypedDict, total=False):
    """The ``text_config`` block of a Nemotron Shortcut ``config.json``."""

    model_type: str
    use_cache: bool
    vocab_size: int
    hidden_size: int
    layer_types: list[LayerType]
    max_position_embeddings: int
    tie_word_embeddings: bool
    initializer_range: float
    rms_norm_eps: float
    residual_in_fp32: bool
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    attention_dropout: float
    index_topk: int | None
    index_head_dim: int
    index_num_heads: int | None
    index_norm_eps: float
    intermediate_size: int
    mlp_hidden_act: str
    activation_clamp_value: float | None
    gdp_num_heads: int
    gdp_head_dim: int
    gdp_key_head_dim: int
    gdp_num_groups: int
    gdp_num_householder: int
    gdp_conv_kernel: int
    gdp_norm_eps: float
    gdp_g_clamp_value: float | None
    gdp_fp32_update_gate: bool
    gdp_time_step_min: float
    gdp_time_step_max: float
    gdp_time_step_floor: float
    gdp_a_init_range: list[float]
    n_routed_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    moe_shared_expert_intermediate_size: int | None
    moe_latent_size: int
    moe_use_norm_before_up_proj: bool
    routed_scaling_factor: float
    moe_shortcut_post_norm: bool
    moe_router_bias_space: RouterBiasSpace
    moe_shortcut_disable_mtp: bool
    wide_residual_num_streams: int
    wide_residual_learned_retention: bool
    wide_residual_retention_init: float
    wide_residual_retention_max_forget: float
    wide_residual_streamwise_sigmoid_init_scale: float
    num_nextn_predict_layers: int
    mtp_use_repeated_layer: bool


@strict
class Nemotron4TextConfig(PretrainedConfig):
    """Text decoder of Nemotron Shortcut: gated-delta-product, MLP and shortcut-MoE blocks on wide residual streams.

    Field names, defaults and meanings are those of the checkpoint's ``text_config`` block. A field that a
    checkpoint omits takes the default of the reference implementation, which is the value the checkpoint was
    exported with: ``moe_router_bias_space="score"``, no ``gdp_g_clamp_value`` and no multi-token prediction.
    ``layer_types`` and ``index_topk`` have no default; ``require_supported`` rejects a config without them.

    Attention is sparse: every attention keeps, for each query, the ``index_topk`` visible keys that a one-head
    indexer of width ``index_head_dim`` scores highest; see ``Nemotron4Indexer``. ``attn='fa4'`` is the training
    path and ``attn='sdpa'`` the CPU and FP32 reference.
    """

    model_type = "nemotron4_text"
    base_config_key = "text_config"
    flops_formula = staticmethod(model_flops)

    vocab_size: int = 262272
    hidden_size: int = 512
    layer_types: list[LayerType] | None = None
    max_position_embeddings: int = 8192
    tie_word_embeddings: bool = False
    use_cache: bool = False
    initializer_range: float = 0.0162
    rms_norm_eps: float = 1e-5
    residual_in_fp32: bool = False

    num_attention_heads: int = 4
    num_key_value_heads: int = 1
    head_dim: int = 128
    attention_dropout: float = 0.0
    index_topk: int | None = None
    index_head_dim: int = 128
    # Query heads of the multi-head indexer (``Nemotron4MultiHeadIndexer``); None selects the single-head one.
    index_num_heads: int | None = None
    index_norm_eps: float = 1e-6

    intermediate_size: int = 2048
    mlp_hidden_act: str = "relu2"
    activation_clamp_value: float | None = 16.0

    gdp_num_heads: int = 8
    gdp_head_dim: int = 64
    gdp_key_head_dim: int = 128
    gdp_num_groups: int = 8
    gdp_num_householder: int = 3
    gdp_conv_kernel: int = 4
    gdp_norm_eps: float = 1e-5
    gdp_g_clamp_value: float | None = None
    # The GDP kernel gets the update gates in FP32 instead of rounded to the compute dtype.
    gdp_fp32_update_gate: bool = False
    gdp_time_step_min: float = 0.001
    gdp_time_step_max: float = 0.1
    gdp_time_step_floor: float = 1e-4
    gdp_a_init_range: list[float] | tuple[float, float] = (0.0, 16.0)

    n_routed_experts: int = 16
    num_experts_per_tok: int = 4
    moe_intermediate_size: int = 512
    moe_shared_expert_intermediate_size: int | None = 512
    moe_latent_size: int = 128
    moe_use_norm_before_up_proj: bool = True
    routed_scaling_factor: float = 3.16
    moe_shortcut_post_norm: bool = False
    moe_router_bias_space: RouterBiasSpace = "score"
    moe_shortcut_disable_mtp: bool = False

    wide_residual_num_streams: int = 3
    wide_residual_learned_retention: bool = True
    wide_residual_retention_init: float = 0.999
    wide_residual_retention_max_forget: float = 0.10
    wide_residual_streamwise_sigmoid_init_scale: float = 0.01

    num_nextn_predict_layers: int = 0
    mtp_use_repeated_layer: bool = True

    def __post_init__(self, **kwargs: Unpack[Nemotron4BaseConfigOptions]) -> None:
        """Reject a key that is neither a field of this config nor consumed by ``PretrainedConfig``.

        ``PretrainedConfig`` stores any other key as an attribute, so a misspelt field would silently keep its
        default.

        Args:
            **kwargs: Keys of the ``text_config`` block that are not fields of this class.

        Raises:
            ValueError: If a key is unknown.
        """
        unknown = sorted(set(kwargs) - set(Nemotron4BaseConfigOptions.__annotations__))
        if unknown:
            raise ValueError(f"Unknown Nemotron Shortcut text_config keys {unknown}")
        super().__post_init__(**kwargs)

    @property
    def num_hidden_layers(self) -> int:
        """Number of decoder blocks; a shortcut-MoE block (mixer plus MoE) counts once."""
        return len(self.layer_types or ())

    @property
    def num_residual_layers(self) -> int:
        """Residual depth used to scale output-projection initialization: a shortcut-MoE block counts twice."""
        return sum(2 if layer_type in SHORTCUT_LAYER_TYPES else 1 for layer_type in self.layer_types or ())

    def validate_layer_type(self) -> None:
        """Validate ``layer_types`` against the block names of Nemotron Shortcut.

        Recent Transformers versions call every ``validate_*`` method when a config is constructed; the base
        method only knows the generic layer vocabulary.

        Raises:
            ValueError: If an entry is not a block name of the checkpoints.
        """
        unknown = sorted(set(self.layer_types or ()) - set(LAYER_TYPES))
        if unknown:
            raise ValueError(
                f"Nemotron Shortcut layer_types {unknown} are not implemented; expected entries of {list(LAYER_TYPES)}"
            )

    def validate_architecture(self) -> None:
        """Validate value ranges; recent Transformers versions also call this when a config is constructed.

        Raises:
            ValueError: If a head count does not divide, or a routing, clamp, stream or sparse-attention option
                is out of range.
        """
        self.validate_layer_type()
        if self.activation_clamp_value is not None and self.activation_clamp_value <= 0:
            raise ValueError("activation_clamp_value must be positive when set")
        if self.wide_residual_num_streams < 2:
            raise ValueError("wide_residual_num_streams must be at least 2")
        if self.num_key_value_heads <= 0 or self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_key_value_heads must be positive and divide num_attention_heads")
        if self.gdp_num_groups <= 0 or self.gdp_num_heads % self.gdp_num_groups:
            raise ValueError("gdp_num_groups must be positive and divide gdp_num_heads")
        if not 0 < self.num_experts_per_tok <= self.n_routed_experts:
            raise ValueError("num_experts_per_tok must be between 1 and n_routed_experts")
        if self.moe_router_bias_space not in ("score", "logit"):
            raise ValueError("moe_router_bias_space must be 'score' or 'logit'")
        if self.gdp_g_clamp_value is not None and not self.gdp_g_clamp_value > 0:
            raise ValueError("gdp_g_clamp_value must be positive when set")
        if self.index_topk is not None and (self.index_topk <= 0 or self.index_head_dim <= 0):
            raise ValueError("index_topk and index_head_dim must be positive")
        if self.index_num_heads is not None and self.index_num_heads <= 0:
            raise ValueError("index_num_heads must be positive when set")

    def require_supported(self) -> None:
        """Reject what this implementation does not run; the model constructor calls it.

        Raises:
            ValueError: If the config has no ``layer_types`` or no ``index_topk``.
            NotImplementedError: If the config asks for a non-default MoE, activation or residual variant.
        """
        if not self.layer_types:
            raise ValueError(
                "Nemotron Shortcut needs layer_types from the checkpoint config; there is no default layout"
            )
        if self.index_topk is None:
            raise ValueError(
                "Nemotron Shortcut needs index_topk from the checkpoint config: every model of the family runs sparse "
                "attention, and a config without it is not supported"
            )
        if self.moe_shortcut_post_norm:
            raise NotImplementedError("Nemotron Shortcut moe_shortcut_post_norm=True is not implemented")
        if not self.moe_use_norm_before_up_proj:
            raise NotImplementedError("Nemotron Shortcut moe_use_norm_before_up_proj=False is not implemented")
        if not self.wide_residual_learned_retention:
            raise NotImplementedError("Nemotron Shortcut wide_residual_learned_retention=False is not implemented")
        if self.moe_shared_expert_intermediate_size is None:
            raise NotImplementedError("Nemotron Shortcut without a shared expert is not implemented")
        if self.mlp_hidden_act != "relu2" or self.activation_clamp_value is None:
            raise NotImplementedError(
                "Nemotron Shortcut supports mlp_hidden_act='relu2' with an activation_clamp_value only, got "
                f"{self.mlp_hidden_act!r} and {self.activation_clamp_value!r}"
            )
        if self.attention_dropout != 0.0:
            raise NotImplementedError("Nemotron Shortcut attention_dropout is not implemented")

    def build_moe_config(self, dtype: torch.dtype) -> MoEConfig:
        """Describe the routed and shared experts for the shared MoE components.

        Args:
            dtype: Storage and compute dtype of the expert, router and latent-projection weights.

        Returns:
            MoE configuration with FP32 routing: experts are chosen by the sigmoid scores plus the correction
            bias and weighted by the uncorrected scores, normalized over the chosen experts and scaled.
        """
        return MoEConfig(
            dim=self.hidden_size,
            inter_dim=self.intermediate_size,
            moe_inter_dim=self.moe_intermediate_size,
            n_routed_experts=self.n_routed_experts,
            # The shared expert has its own input and is built by Nemotron4MoE.
            n_shared_experts=0,
            n_activated_experts=self.num_experts_per_tok,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=True,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="sigmoid_with_bias",
            route_scale=self.routed_scaling_factor,
            norm_topk_prob=True,
            expert_activation="relu2",
            moe_latent_size=self.moe_latent_size,
            router_weights_fp32=True,
            force_e_score_correction_bias=True,
            dtype=dtype,
        )


@strict
class Nemotron4Config(PretrainedConfig):
    """Checkpoint configuration of Nemotron Shortcut (``model_type: nemotron4``).

    The checkpoint is a vision-language model. Only the text decoder is implemented, so ``vision_config`` and
    the projector settings are kept as read and written back unchanged.
    """

    model_type = "nemotron4"
    flops_formula = staticmethod(checkpoint_flops)
    sub_configs = {"text_config": Nemotron4TextConfig}

    text_config: Nemotron4TextConfigDict | Nemotron4TextConfig | None = None
    vision_config: Nemotron4VisionConfigDict | None = None
    image_token_id: int = 18
    projector_hidden_act: str = "gelu_fast"
    projector_norm_eps: float = 1e-5
    vision_feature_layer: int = -1
    multimodal_projector_bias: bool = False
    spatial_merge_size: int = 2
    tie_word_embeddings: bool = False
    video_temporal_patch_size: int = 1
    separate_video_embedder: bool = True

    def __post_init__(self, **kwargs: Unpack[Nemotron4BaseConfigOptions]) -> None:
        """Materialize the ``text_config`` block as a ``Nemotron4TextConfig``.

        Args:
            **kwargs: Remaining ``config.json`` keys, forwarded unchanged to ``PretrainedConfig.__post_init__``.

        Raises:
            ValueError: If the block names another ``model_type``.
        """
        if isinstance(self.text_config, dict):
            text_config = dict(self.text_config)
            if text_config.pop("model_type", "nemotron4_text") != "nemotron4_text":
                raise ValueError("text_config must describe a nemotron4_text model")
            self.text_config = Nemotron4TextConfig(**text_config)
        elif self.text_config is None:
            self.text_config = Nemotron4TextConfig()
        super().__post_init__(**kwargs)

    def validate_architecture(self) -> None:
        """Validate the text config and the agreement of the two weight-tying flags.

        Raises:
            ValueError: If the outer and text ``tie_word_embeddings`` disagree, or the text config is invalid.
        """
        if self.tie_word_embeddings != self.text_config.tie_word_embeddings:
            raise ValueError("The Nemotron Shortcut config and its text_config must agree on tie_word_embeddings")
        self.text_config.validate_architecture()

    def require_supported(self) -> None:
        """Reject what this implementation does not run; the model constructor calls it.

        Raises:
            NotImplementedError: If the config asks for video tubelets (``video_temporal_patch_size`` above 1) or
                for a text feature that is not implemented.
        """
        if self.video_temporal_patch_size != 1:
            raise NotImplementedError(
                "Nemotron Shortcut video tubelets (video_temporal_patch_size > 1) are not implemented"
            )
        self.text_config.require_supported()
