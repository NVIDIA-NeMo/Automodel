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
# Provenance: the field names, defaults and accepted values are adapted from large-flow-lms
# (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0:
#   src/lafa/configuration_lafa.py (LafaConfig fields and checks)
#   src/lafa/flow_model.py (FlowModelWrapper.__init__ settings, defaults and checks, lines 23-142; the logit_shift
#     targets, lines 683 and 1291; the self-conditioning modes, lines 197-220 and 906-917)
#   src/lafa/modeling_lafa.py (backbone_config and flow_config checks, lines 37-47)
#   src/lafa/attention.py (the block_causal and noisy_causal mask variants, lines 33 and 63)
#   scripts/export_hf.py (exported checkpoints use residual self-conditioning or none, lines 51-56)

"""Local configuration for Lafa checkpoints.

The Transformers release has no ``lafa`` model type, and Lafa checkpoints name their configuration through
remote code (``auto_map``). Registering this class in ``_CUSTOM_CONFIG_REGISTRATIONS`` lets Automodel parse their
``config.json`` without remote code.
"""

# No `from __future__ import annotations` here: `@strict` validates field types only from evaluated annotations.
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Literal, TypeAlias, TypedDict

from huggingface_hub.dataclasses import strict
from transformers import AutoConfig
from transformers.configuration_utils import PreTrainedConfig

# A JSON value, as `config.json` holds it. Extra entries that Transformers forwards to `__post_init__` take this type.
_JsonValue: TypeAlias = str | int | float | bool | None | list["_JsonValue"] | dict[str, "_JsonValue"]

# Backbone families that Lafa wraps.
LAFA_BACKBONE_MODEL_TYPES = frozenset({"qwen2", "qwen3"})


@dataclass(frozen=True)
class LafaFlowSettings:
    """The flow settings, each with the original FlowModelWrapper's default.

    The fields are the keyword arguments of FlowModelWrapper (flow_model.py lines 26-57) except ``backbone``, and
    except ``noise_sigma``, which ``LafaConfig`` holds at the top level. A setting that ``flow_config`` leaves out
    takes the default here.
    """

    bd_size: int = 8
    noise_scale_mult: float = 4.0
    adaln_init_scale: float = 1e-3
    adaln_no_shift: bool = True
    adaln_gate_init: float = 0.0
    adaln_share_layers: bool = False
    two_time: bool = False
    distill_two_time_mode: str = "shared_embedding"
    distill_second_time_input: str | None = "target"
    distill_second_time_bias: bool = True
    enable_self_cond: bool = True
    sc_mode: str = "residual"
    sc_drop_rate: float = 0.5
    freeze_embed: bool = True
    freeze_lm_head: bool = True
    embed_norm_project: bool = False
    block_causal: bool = False
    noisy_causal: bool = False
    logit_shift: bool = False
    ar_loss: bool = False
    ar_loss_weight: float = 1.0
    flow_ce_weight: float = 1.0
    denoise_mse_weight: float = 0.0
    ema_decay: float = 0.0
    time_warp_num_bins: int = 100
    time_warp_per_position: bool = True
    time_warp_init_path: str | None = None
    flow_ce_enable: bool = True
    time_warp_start_step: int = 0
    warp_uniform_est: bool = False
    warp_est_every: int = 4
    warp_est_samples: int = 4


# Settings that `flow_config` may hold.
LAFA_FLOW_SETTINGS = frozenset(field.name for field in fields(LafaFlowSettings))

_DISTILL_TWO_TIME_MODES = ("shared_embedding", "source_only")


class LafaFlowConfig(TypedDict, total=False):
    """The settings a ``flow_config`` may hold, each optional; one for every field of ``LafaFlowSettings``.

    Type checkers use this to reject a misspelled setting or a value of the wrong type in a ``flow_config`` literal.
    ``LafaConfig`` validates the values at run time, and ``LafaFlowSettings`` holds the defaults.
    """

    bd_size: int
    noise_scale_mult: float
    adaln_init_scale: float
    adaln_no_shift: bool
    adaln_gate_init: float
    adaln_share_layers: bool
    two_time: bool
    distill_two_time_mode: Literal["shared_embedding", "source_only"]
    distill_second_time_input: Literal["target"] | None
    distill_second_time_bias: bool
    enable_self_cond: bool
    sc_mode: Literal["residual", "concat", "simple", "mlp", "scale"]
    sc_drop_rate: float
    freeze_embed: bool
    freeze_lm_head: bool
    embed_norm_project: bool
    block_causal: bool
    noisy_causal: bool
    logit_shift: bool
    ar_loss: bool
    ar_loss_weight: float
    flow_ce_weight: float
    denoise_mse_weight: float
    ema_decay: float
    time_warp_num_bins: int
    time_warp_per_position: bool
    time_warp_init_path: str | None
    flow_ce_enable: bool
    time_warp_start_step: int
    warp_uniform_est: bool
    warp_est_every: int
    warp_est_samples: int


# `@strict` cannot validate a TypedDict, so it sees a plain mapping of JSON values; type checkers see the schema.
if TYPE_CHECKING:
    _FlowConfigField: TypeAlias = LafaFlowConfig
else:
    _FlowConfigField = dict[str, _JsonValue]


@strict
class LafaConfig(PreTrainedConfig):
    """Configure Lafa: a Qwen2 or Qwen3 causal LM extended for block-wise flow matching in embedding space.

    ``backbone_config`` is the wrapped causal LM's configuration. A ``dict`` is resolved to the Transformers config
    class of its ``model_type``. ``flow_config`` holds the flow settings by name (see ``LAFA_FLOW_SETTINGS``); a
    setting it leaves out takes the original FlowModelWrapper default. ``noise_sigma`` is the standard deviation of
    the embedding table, which scales the flow noise. ``weight_variant`` says whether the saved weights are the raw
    training weights or their EMA. ``provenance`` is free-form export metadata. ``rotary_buffer_dtype`` is the
    original's choice between rotary frequencies rounded to the model's dtype (``"model"``, as the
    released checkpoints set it) and left in float32. The cos/sin tables are float32 either way.

    ``rotary_rounding_dtype`` is the dtype ``"model"`` rounds to. Left out, it is the dtype the backbone config
    declares, so loading the weights in another dtype does not change the frequencies. It stays None under
    ``"float32"``, and for a backbone config without a dtype, where the embedding weight's dtype decides.

    ``tie_word_embeddings`` defaults to the backbone's value and must agree with it.
    """

    model_type = "lafa"

    backbone_config: dict[str, _JsonValue] | PreTrainedConfig | None = None
    flow_config: _FlowConfigField | None = None
    noise_sigma: float | int = 0.02
    weight_variant: Literal["raw", "ema"] = "raw"
    provenance: dict[str, str | None] | None = None
    rotary_buffer_dtype: Literal["model", "float32"] = "model"
    rotary_rounding_dtype: Literal["float16", "bfloat16", "float32"] | None = None
    tie_word_embeddings: bool | None = None

    def __post_init__(self, **kwargs: _JsonValue) -> None:
        """Resolve the backbone configuration, then validate the settings.

        Raises:
            ValueError: If the settings are invalid; see ``validate_architecture``.
        """
        if self.backbone_config is None:
            raise ValueError("Lafa needs a `backbone_config`.")
        if isinstance(self.backbone_config, dict):
            backbone = dict(self.backbone_config)
            backbone_type = backbone.pop("model_type", None)
            if backbone_type not in LAFA_BACKBONE_MODEL_TYPES:
                raise ValueError(
                    f"Lafa `backbone_config` must have `model_type` in {sorted(LAFA_BACKBONE_MODEL_TYPES)}, "
                    f"got {backbone_type!r}."
                )
            self.backbone_config = AutoConfig.for_model(str(backbone_type), **backbone)
        # A load option replaces `dtype`, and NeMo's loader also writes it onto the backbone config. Record the declared
        # dtype here, while both still hold what the checkpoint says, so it is saved with the config.
        declared = self.backbone_config.dtype
        if self.rotary_buffer_dtype == "model" and self.rotary_rounding_dtype is None and declared is not None:
            self.rotary_rounding_dtype = str(declared).removeprefix("torch.")
        self.flow_config = {} if self.flow_config is None else self.flow_config.copy()
        self.provenance = {} if self.provenance is None else self.provenance.copy()
        if self.tie_word_embeddings is None:
            self.tie_word_embeddings = self.backbone_config.tie_word_embeddings
        super().__post_init__(**kwargs)
        self.validate_architecture()

    @property
    def flow_settings(self) -> LafaFlowSettings:
        """The flow settings of ``flow_config``, with the original default for each one it leaves out."""
        return LafaFlowSettings(**(self.flow_config or {}))

    def validate_architecture(self) -> None:
        """Reject settings the original Lafa rejects, and combinations it cannot run.

        The config runs this on construction. Transformers runs it again before saving, which catches settings
        changed after construction.

        Raises:
            ValueError: If the backbone is not Qwen2 or Qwen3; ``tie_word_embeddings`` disagrees with the backbone;
                ``noise_sigma`` is not positive; ``flow_config`` names an unknown setting; ``bd_size`` is not an
                integer of at least 1; ``distill_two_time_mode`` or ``distill_second_time_input`` is not supported;
                ``two_time`` is set without ``distill_second_time_bias``; or an option NeMo does not build is set
                (``block_causal``, ``noisy_causal``, ``logit_shift``, or an ``sc_mode`` other than ``"residual"``
                with self-conditioning on).
        """
        super().validate_architecture()
        if self.backbone_config.model_type not in LAFA_BACKBONE_MODEL_TYPES:
            raise ValueError(
                f"Lafa `backbone_config` must have `model_type` in {sorted(LAFA_BACKBONE_MODEL_TYPES)}, "
                f"got {self.backbone_config.model_type!r}."
            )
        if self.tie_word_embeddings != self.backbone_config.tie_word_embeddings:
            raise ValueError(
                f"Lafa `tie_word_embeddings` ({self.tie_word_embeddings}) must match the backbone's "
                f"({self.backbone_config.tie_word_embeddings})."
            )
        if not self.noise_sigma > 0:
            raise ValueError(f"Lafa `noise_sigma` must be positive, got {self.noise_sigma}.")

        if unknown := sorted((self.flow_config or {}).keys() - LAFA_FLOW_SETTINGS):
            raise ValueError(f"Lafa `flow_config` has unknown settings: {unknown}.")
        flow = self.flow_settings
        if not isinstance(flow.bd_size, int) or isinstance(flow.bd_size, bool) or flow.bd_size < 1:
            raise ValueError(f"Lafa `flow_config.bd_size` must be an integer of at least 1, got {flow.bd_size!r}.")
        if flow.distill_two_time_mode not in _DISTILL_TWO_TIME_MODES:
            raise ValueError(
                f"Lafa `flow_config.distill_two_time_mode` must be one of {list(_DISTILL_TWO_TIME_MODES)}, "
                f"got {flow.distill_two_time_mode!r}."
            )
        if flow.distill_second_time_input not in ("target", None):
            raise ValueError(
                f"Lafa `flow_config.distill_second_time_input` must be 'target', got {flow.distill_second_time_input!r}."
            )
        if flow.two_time and not flow.distill_second_time_bias:
            raise ValueError("Lafa `flow_config.two_time` needs `distill_second_time_bias`.")
        # The original also supports a block-causal clean half (`block_causal`), a causal noisy
        # block (`noisy_causal`), a denoising target shifted by one (`logit_shift`) and the self-conditioning modes
        # concat, simple, mlp and scale. No preset at that commit turns them on, and scripts/export_hf.py exports
        # only residual self-conditioning. Reject them until the large-flow-lms authors confirm whether NeMo has to
        # support them, so a checkpoint never silently gets the default behaviour instead.
        for name, value in (("block_causal", flow.block_causal), ("noisy_causal", flow.noisy_causal)):
            if value is not False:
                raise ValueError(
                    f"Lafa `flow_config.{name}` is not supported, got {value!r}; NeMo builds only the default "
                    "attention mask (causal clean half, bidirectional noisy blocks)."
                )
        if flow.logit_shift is not False:
            raise ValueError(
                f"Lafa `flow_config.logit_shift` is not supported, got {flow.logit_shift!r}; NeMo trains the noisy "
                "half on the unshifted tokens."
            )
        if flow.enable_self_cond and flow.sc_mode != "residual":
            raise ValueError(
                f"Lafa `flow_config.sc_mode` must be 'residual' when self-conditioning is on, got {flow.sc_mode!r}."
            )
