# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Typed optimizer + LR scheduler configs (TorchTitan-style).

Each optimizer config is a plain dataclass exposing the full parameter surface
as named fields (no opaque ``**kwargs``).  Reading the dataclass tells you
exactly what you can configure.

Every config owns its own construction via ``config.build(model, ...)``, which
loops over ``model.parts`` and applies the per-part concerns (TP ``foreach``,
Megatron-FSDP sharding).  Subclasses only implement the small
``_build_optimizer(params)`` hook; configs with bespoke construction needs
(e.g. :class:`MuonConfig`'s Dion parameter grouping) override ``build`` directly.

:func:`build_optimizer` is a thin dispatcher: it normalizes its
``optimizer_config`` argument to an :class:`OptimizerConfig` and returns
``config.build(model, ...)``.  The argument is either:

- a typed :class:`OptimizerConfig` instance — the Automodel-native path; or
- a ``(name_or_path, kwargs)`` tuple, where ``name_or_path`` is a short registry
  name (``"adam"``, ``"adamw"``, ``"muon"``, ...) or a dotted import path
  (``"torch.optim.AdamW"``).  It is resolved and constructed with ``kwargs``: a
  typed config from its fields, or — for any other callable — the escape hatch
  for external integrations (e.g. veRL) via :class:`OptimizerFromFactoryConfig`.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import logging
import math
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Required, TypedDict, cast

import torch
from torch.distributed.tensor import DTensor, Shard
from torch.nn.parallel import DistributedDataParallel

from nemo_automodel.components.optim.dion import build_dion_optimizer, get_dion_mesh, is_dion_optimizer
from nemo_automodel.components.optim.hypersphere import UnitHypersphereWeights, register_hypersphere_projection
from nemo_automodel.components.optim.precision_warnings import warn_if_torch_adam_with_bf16_params
from nemo_automodel.components.optim.scheduler import OptimizerParamScheduler
from nemo_automodel.shared.parameter_names import canonical_parameter_fqn
from nemo_automodel.shared.te_patches import apply_fused_adam_empty_shard_patch
from nemo_automodel.shared.utils import dtype_from_str

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh

    from nemo_automodel.components.optim.gradient_sketch import SketchSettings
    from nemo_automodel.components.training.step_scheduler import StepScheduler

logger = logging.getLogger(__name__)

_DTYPE_FIELDS = ("master_weight_dtype", "exp_avg_dtype", "exp_avg_sq_dtype")


# ---------------------------------------------------------------------------
# Typed optimizer configs
# ---------------------------------------------------------------------------


@dataclass
class ParamGroupOverride:
    """Per-parameter-group learning-rate and weight-decay override.

    Parameters whose (module-qualified) name matches :attr:`pattern` are placed
    in their own optimizer parameter group carrying :attr:`lr_mult` /
    :attr:`wd_mult`, which the LR scheduler multiplies into the group's learning
    rate and weight decay every step (see
    :meth:`OptimizerParamScheduler.step`). This mirrors Megatron-LM's per-group
    ``lr_mult`` scaling of ``max_lr`` / ``min_lr``.

    Attributes:
        pattern: Python regular expression matched against each parameter name
            with :func:`re.search` (so a plain substring like ``"router"`` also
            works).
        lr_mult: Multiplier applied to this group's learning rate.
        wd_mult: Multiplier applied to this group's weight decay.
    """

    pattern: str
    lr_mult: float = 1.0
    wd_mult: float = 1.0

    def __post_init__(self) -> None:
        if any(not math.isfinite(value) or value < 0 for value in (self.lr_mult, self.wd_mult)):
            raise ValueError("param_group_overrides LR/WD multipliers must be finite and nonnegative.")


class _ParamGroupOverrideValues(TypedDict, total=False):
    """YAML fields accepted when constructing a parameter-group override."""

    pattern: Required[str]
    lr_mult: float
    wd_mult: float


# Torch optimizers consume mutable dictionaries and add their own defaults.
# Before construction these groups contain only parameters and LR/WD multipliers.
_InitialParamGroup = dict[str, list[torch.nn.Parameter] | float]


def _coerce_param_group_overrides(
    overrides: Sequence[ParamGroupOverride | _ParamGroupOverrideValues],
) -> list[ParamGroupOverride]:
    """Coerce a list of dicts (as delivered by YAML) or objects into ``ParamGroupOverride``."""
    coerced: list[ParamGroupOverride] = []
    for override in overrides:
        if isinstance(override, ParamGroupOverride):
            coerced.append(override)
        elif isinstance(override, dict):
            coerced.append(ParamGroupOverride(**override))
        else:
            raise TypeError(f"param_group_overrides entries must be dict or ParamGroupOverride, got {override!r}")
    return coerced


def _build_param_groups(
    named_params: list[tuple[str, torch.nn.Parameter]],
    overrides: list[ParamGroupOverride],
) -> list[_InitialParamGroup]:
    """Partition ``named_params`` into optimizer groups by name-pattern ``overrides``.

    Each parameter joins the group of the first override whose ``pattern`` matches
    its name; unmatched parameters form the default group. Override groups carry
    only ``lr_mult`` / ``wd_mult`` (read by :meth:`OptimizerParamScheduler.step`),
    not a pre-scaled ``lr`` / ``weight_decay``: every group therefore inherits the
    optimizer's base ``lr`` / ``weight_decay`` at construction, and the scheduler
    (which calls ``step(0)`` on init) applies the multipliers. Keeping the stored
    ``lr`` unscaled is what lets ``LRSchedulerConfig.build`` read an accurate base
    LR from ``param_groups[0]`` even when the default group is empty. Empty groups
    (a pattern matching nothing) are dropped with a warning.

    Args:
        named_params: ``(name, parameter)`` pairs for the trainable params of one
            model part.
        overrides: The per-group overrides to apply, in priority order.

    Returns:
        A list of parameter-group dicts suitable for a torch optimizer, default
        (unmatched) group first.
    """
    compiled = [re.compile(override.pattern) for override in overrides]
    default_params: list[torch.nn.Parameter] = []
    matched_params: list[list[torch.nn.Parameter]] = [[] for _ in overrides]
    for raw_name, param in named_params:
        name = canonical_parameter_fqn(raw_name)
        for idx, regex in enumerate(compiled):
            if regex.search(name):
                matched_params[idx].append(param)
                break
        else:
            default_params.append(param)

    groups: list[_InitialParamGroup] = []
    if default_params:
        groups.append({"params": default_params})
    for idx, override in enumerate(overrides):
        if not matched_params[idx]:
            logger.warning("param_group_overrides pattern %r matched no parameters; skipping", override.pattern)
            continue
        groups.append({"params": matched_params[idx], "lr_mult": override.lr_mult, "wd_mult": override.wd_mult})
    return groups


def _trainable_params_or_groups(
    part: torch.nn.Module, overrides: list[ParamGroupOverride]
) -> list[torch.Tensor] | list[_InitialParamGroup]:
    """Return one model part's trainable params, grouped by ``overrides`` when set.

    Without overrides this is the flat trainable-parameter list (unchanged
    behavior); with overrides it is the list of parameter-group dicts from
    :func:`_build_param_groups`.
    """
    named_params = [(name, p) for name, p in part.named_parameters() if p.requires_grad]
    if not named_params:
        raise ValueError("optimizer received no trainable parameters")
    if overrides:
        return _build_param_groups(named_params, overrides)
    params: list[torch.Tensor] = [p for _, p in named_params]
    return params


def _with_hypersphere_projection(part: torch.nn.Module, optimizer: torch.optim.Optimizer) -> torch.optim.Optimizer:
    """Register the unit-hypersphere projection of a model part on its optimizer, if the part needs it.

    Args:
        part: The model part ``optimizer`` updates (possibly DDP-wrapped).
        optimizer: The part's optimizer.

    Returns:
        ``optimizer``. When the part (the module DDP wraps) is a :class:`UnitHypersphereWeights` model, every
        ``step()`` now ends by projecting its weights back onto the hypersphere (see
        :func:`~nemo_automodel.components.optim.hypersphere.register_hypersphere_projection`).
    """
    module = part.module if isinstance(part, DistributedDataParallel) else part
    if isinstance(module, UnitHypersphereWeights):
        register_hypersphere_projection(optimizer, module)
    return optimizer


@dataclass
class OptimizerConfig:
    """Base optimizer config.

    Subclasses expose their full field surface and implement
    :meth:`_build_optimizer`, the per-part hook that constructs a single
    optimizer from a list of parameters.  :meth:`build` owns the shared
    orchestration (per-part loop, TP ``foreach``, per-group LR overrides) and is
    rarely overridden — only by configs whose construction does not fit the
    ``parameters -> optimizer`` shape (e.g. :class:`MuonConfig`).  Megatron-FSDP
    optimizer sharding is no longer applied here; the recipe layer re-applies it
    via ``shard_optimizers_for_megatron_fsdp(...)``.
    """

    # Whether this optimizer can be sharded for Megatron-FSDP. The recipe layer
    # reads this to decide whether to shard the built optimizers.
    supports_megatron_fsdp_sharding: ClassVar[bool] = True

    # Per-group LR/WD overrides matched by parameter name. Empty = single group
    # (unchanged behavior). Honored by the standard torch optimizers (typed configs
    # and the factory path). Dion-family configs preserve their layout groups.
    param_group_overrides: list[ParamGroupOverride] = field(default_factory=list)

    def __post_init__(self) -> None:
        # YAML delivers overrides as plain dicts; coerce them to the typed form.
        self.param_group_overrides = _coerce_param_group_overrides(self.param_group_overrides)

    def build(
        self,
        model: torch.nn.Module,
        *,
        device_mesh: DeviceMesh | None = None,
        is_peft: bool = False,
    ) -> list[torch.optim.Optimizer]:
        """Build one optimizer per ``model.parts`` (or ``[model]``).

        Applies the shared per-part concerns (TP ``foreach`` disabling, per-group
        LR/WD overrides, the unit-hypersphere projection of
        :class:`~nemo_automodel.components.optim.hypersphere.UnitHypersphereWeights`
        parts) and delegates the actual optimizer instantiation to
        :meth:`_build_optimizer`. Megatron-FSDP optimizer sharding is applied by
        the recipe layer, not here.

        Args:
            model: Model (or model with ``.parts``) to optimize.
            device_mesh: Device mesh used for tensor/data parallelism.
            is_peft: Whether the model is being trained with PEFT (suppresses the
                bf16 torch-Adam precision warning).

        Returns:
            One optimizer per model part.
        """
        foreach = _foreach_for_mesh(device_mesh)
        optimizers: list[torch.optim.Optimizer] = []
        for part in getattr(model, "parts", [model]):
            params = _trainable_params_or_groups(part, self.param_group_overrides)
            optimizers.append(_with_hypersphere_projection(part, self._build_optimizer(params, foreach=foreach)))
        warn_if_torch_adam_with_bf16_params(optimizer=optimizers, is_peft=is_peft, context="optim", logger=logger)
        return optimizers

    def _build_optimizer(
        self, params: list[torch.Tensor] | list[dict[str, Any]], *, foreach: bool | None = None
    ) -> torch.optim.Optimizer:
        """Construct a single optimizer for ``params`` (one model part)."""
        raise NotImplementedError(f"{type(self).__name__} must implement _build_optimizer()")

    def build_from_param_groups(
        self,
        param_groups: list[dict[str, Any]],
        *,
        device_mesh: DeviceMesh | None = None,
    ) -> torch.optim.Optimizer:
        """Build one optimizer from caller-defined parameter groups."""
        foreach = _foreach_for_mesh(device_mesh)
        return self._build_optimizer(param_groups, foreach=foreach)


@dataclass
class AdamConfig(OptimizerConfig):
    """``torch.optim.Adam``."""

    lr: float = 1e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    amsgrad: bool = False

    def _build_optimizer(
        self, params: list[torch.Tensor] | list[dict[str, Any]], *, foreach: bool | None = None
    ) -> torch.optim.Optimizer:
        return torch.optim.Adam(
            params,
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=self.betas,
            eps=self.eps,
            amsgrad=self.amsgrad,
            foreach=foreach,
        )


@dataclass
class AdamWConfig(OptimizerConfig):
    """``torch.optim.AdamW``."""

    lr: float = 1e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    amsgrad: bool = False
    fused: bool = False

    def _build_optimizer(
        self, params: list[torch.Tensor] | list[dict[str, Any]], *, foreach: bool | None = None
    ) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            params,
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=self.betas,
            eps=self.eps,
            amsgrad=self.amsgrad,
            fused=self.fused,
            # foreach and fused are mutually exclusive; only pass foreach when not fused.
            foreach=foreach and not self.fused,
        )


@dataclass
class FusedAdamConfig(OptimizerConfig):
    """``transformer_engine.pytorch.optimizers.FusedAdam``."""

    lr: float = 1e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    adam_w_mode: bool = True
    bias_correction: bool = True
    master_weights: bool = True
    master_weight_dtype: str = "torch.float32"

    def _build_optimizer(
        self, params: list[torch.Tensor] | list[dict[str, Any]], *, foreach: bool | None = None
    ) -> torch.optim.Optimizer:
        """Build TE FusedAdam over every given parameter.

        Args:
            params: Flat list of parameters, or list of param-group dicts with a
                ``"params"`` list. Each parameter is a tensor of arbitrary shape or
                a ``DTensor`` with an arbitrary global shape; its local shard may
                have zero elements on this rank and is handed to TE unchanged.
            foreach: Unused; TE FusedAdam takes no ``foreach`` argument.

        Returns:
            TE FusedAdam holding ``params`` in the given order and groups.
        """
        from transformer_engine.pytorch.optimizers import FusedAdam

        master_weight_dtype = dtype_from_str(self.master_weight_dtype)
        # Parameters whose local FSDP2 shard is empty stay in the optimizer, so every rank holds the
        # same parameter list. ``state_dict()`` keys optimizer state by parameter position, and a
        # checkpoint saved from those keys (PEFT with expert parallelism or quantized parameters)
        # merges position ``i`` across ranks. The patch keeps empty shards out of TE's native
        # multi-tensor kernel, which must not receive them.
        apply_fused_adam_empty_shard_patch()
        return FusedAdam(
            params,
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=self.betas,
            eps=self.eps,
            adam_w_mode=self.adam_w_mode,
            bias_correction=self.bias_correction,
            master_weights=self.master_weights,
            master_weight_dtype=master_weight_dtype,
        )


@dataclass
class FlashAdamWConfig(OptimizerConfig):
    """``flashoptim.FlashAdamW``."""

    lr: float = 1e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    master_weight_bits: Literal[24, 32] | None = 24

    def _build_optimizer(
        self, params: list[torch.Tensor] | list[dict[str, Any]], *, foreach: bool | None = None
    ) -> torch.optim.Optimizer:
        from flashoptim import FlashAdamW

        # FlashAdamW forwards params unchanged to torch's Optimizer, including
        # parameter-group dicts, but its upstream annotation only names tensors.
        return FlashAdamW(
            cast(list[torch.Tensor], params),
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=self.betas,
            eps=self.eps,
            master_weight_bits=self.master_weight_bits,
        )


@dataclass
class GradientSketchConfig(OptimizerConfig):
    """LoGRA-style gradient sketching: rank-``r`` sketches for selected linear weights.

    ``native`` configures the optimizer for every parameter that is not a sketch
    target. Sketch targets never hold a dense gradient or Adam moments; see
    :mod:`nemo_automodel.components.optim.gradient_sketch`.
    """

    supports_megatron_fsdp_sharding: ClassVar[bool] = False

    native: OptimizerConfig | dict[str, Any] = field(default_factory=AdamWConfig)
    rank: int = 256
    seed: int = 42
    distribution: str = "rademacher"
    refresh: bool = True
    optimizer: str = "row_adam"
    beta2: float = 0.95
    epsilon: float = 1e-8
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    target_parameters: list[str] = field(default_factory=list)
    target_prefixes: list[str] = field(default_factory=list)
    freeze_non_target: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.param_group_overrides:
            raise ValueError("gradient_sketch does not support param_group_overrides")
        if isinstance(self.native, dict):
            native = dict(self.native)
            target = native.pop("_target_", "adamw")
            self.native = build_optimizer_config(target, native)
        if self.native.param_group_overrides:
            raise ValueError("gradient_sketch does not support param_group_overrides on the native optimizer")
        self.settings()  # validate eagerly so YAML mistakes fail at config time

    def settings(self) -> SketchSettings:
        """Return the validated :class:`SketchSettings` for this config."""
        # Local import keeps optimizer.py importable without the sketch package's dependencies at module load.
        from nemo_automodel.components.optim.gradient_sketch import SketchSettings

        return SketchSettings(
            rank=self.rank,
            seed=self.seed,
            distribution=self.distribution,
            refresh=self.refresh,
            optimizer=self.optimizer,
            beta2=self.beta2,
            epsilon=self.epsilon,
            target_modules=tuple(self.target_modules),
            target_parameters=tuple(self.target_parameters),
            target_prefixes=tuple(self.target_prefixes),
            freeze_non_target=self.freeze_non_target,
        )

    def build(
        self,
        model: torch.nn.Module,
        *,
        device_mesh: DeviceMesh | None = None,
        is_peft: bool = False,
    ) -> list[torch.optim.Optimizer]:
        """Build a :class:`GradientSketchOptimizer` wrapping the native optimizer.

        Args:
            model: Model to optimize (a single part; pipeline parallelism is unsupported).
            device_mesh: Device mesh used for tensor/data parallelism.
            is_peft: Must be ``False``; gradient sketching cannot be combined with PEFT.

        Returns:
            A one-element list holding the sketch optimizer.

        Raises:
            NotImplementedError: If ``model`` has several pipeline-parallel parts.
            ValueError: If PEFT is enabled, or ``device_mesh`` uses HSDP or tensor parallelism.
        """
        # Local import keeps optimizer.py importable without the sketch package's dependencies at module load.
        from nemo_automodel.components.optim.gradient_sketch import GradientSketchOptimizer

        if len(getattr(model, "parts", [model])) != 1:
            raise NotImplementedError("gradient_sketch does not support pipeline-parallel model parts")
        if is_peft:
            raise ValueError("gradient_sketch cannot be combined with PEFT adapters")
        if device_mesh is not None:
            # Context parallelism is supported. Expert parallelism lives on the separate MoE mesh,
            # which this config never sees; ``clip_grads_for_optimizers`` rejects it at the first step.
            mesh_names = device_mesh.mesh_dim_names or ()
            if "dp_replicate" in mesh_names and device_mesh["dp_replicate"].size() > 1:
                raise ValueError("gradient sketch does not support HSDP")
            if "tp" in mesh_names and device_mesh["tp"].size() > 1:
                raise ValueError("gradient sketch does not support tensor parallelism")
        (native,) = cast(OptimizerConfig, self.native).build(model, device_mesh=device_mesh, is_peft=False)
        return [GradientSketchOptimizer(model, native, self.settings())]

    def _build_optimizer(
        self, params: list[torch.Tensor] | list[dict[str, Any]], *, foreach: bool | None = None
    ) -> torch.optim.Optimizer:  # pragma: no cover - build() is overridden
        raise NotImplementedError("GradientSketchConfig builds from the model, not from a parameter list")


@dataclass
class _DionConfigBase(OptimizerConfig):
    """Shared base for the dion-family typed configs (Muon / Muown / NorMuon / Dion2 / Dion).

    Dion optimizers need Dion's parameter grouping (built from the model) and the
    device mesh rather than a flat parameter list, so :meth:`build` runs grouping
    per model part. Grouping-only fields (``scalar_*`` / ``*_lr`` and
    ``adamw_param_patterns``) shape the parameter groups; each subclass's
    :meth:`_make_optimizer` passes its constructor fields by name.
    ``adamw_param_patterns`` selects trainable parameters for auxiliary AdamW
    by regex on canonical parameter names; an empty list keeps default routing.
    LR/WD overrides apply after this selection.
    Dion is incompatible with Megatron-FSDP optimizer sharding; this is
    enforced at the recipe layer (``supports_megatron_fsdp_sharding = False``
    drives an ``allow=False`` sharding call that asserts rather than silently
    returning an unsharded optimizer).
    """

    # Dion optimizers are incompatible with Megatron-FSDP optimizer sharding.
    supports_megatron_fsdp_sharding: ClassVar[bool] = False
    use_matrix_layout: ClassVar[bool] = False

    @property
    def supports_batched_matrices(self) -> bool:
        """Whether 3D+ weights go to the matrix optimizer; Dion treats them as scalars."""
        return False

    lr: float = 5e-4
    weight_decay: float = 0.0
    scalar_opt: str = "adamw"
    scalar_betas: tuple[float, float] = (0.9, 0.999)
    scalar_eps: float = 1e-8
    scalar_lr: float | None = None
    embed_lr: float | None = None
    lm_head_lr: float | None = None
    adamw_param_patterns: list[str] = field(default_factory=list)

    def _make_optimizer(self, param_groups: Any, mesh: DeviceMesh | None) -> torch.optim.Optimizer:
        """Instantiate the concrete dion optimizer over ``param_groups``, communicating over ``mesh``.

        ``mesh`` is the resolved 1-D data-parallel mesh from :func:`get_dion_mesh`, or ``None`` for a
        single-process run.
        """
        raise NotImplementedError

    def build(
        self,
        model: torch.nn.Module,
        *,
        device_mesh: DeviceMesh | None = None,
        is_peft: bool = False,
    ) -> list[torch.optim.Optimizer]:
        optimizers: list[torch.optim.Optimizer] = []
        for part in getattr(model, "parts", [model]):
            layout_groups, mesh = build_dion_optimizer(self, part, device_mesh=device_mesh)
            # The Dion grouping API types its dictionaries generically; its layout
            # groups supply the required params and the optional keys below.
            param_groups = self._layout_param_groups(part, cast(list[_DionParamGroup], layout_groups))
            if self.adamw_param_patterns:
                param_groups = self._apply_adamw_param_patterns(part, param_groups)
            # An auxiliary group can come first after routing. Preserve its ratio to the matrix base even
            # without name overrides, since the scheduler otherwise infers multipliers relative to group 0.
            auxiliary_first = bool(param_groups) and "algorithm" in param_groups[0]
            if self.param_group_overrides or self.adamw_param_patterns or auxiliary_first:
                param_groups = self._apply_param_group_overrides(part, param_groups)
            opt = self._make_optimizer(param_groups, mesh)
            optimizers.append(_with_hypersphere_projection(part, opt))
        return optimizers

    def _layout_param_groups(self, model: torch.nn.Module, groups: list[_DionParamGroup]) -> list[_DionParamGroup]:
        """Regroup Dion's layout groups by what the model's modules declare; the base config keeps them as built."""
        return groups

    def _apply_adamw_param_patterns(
        self, model: torch.nn.Module, groups: list[_DionParamGroup]
    ) -> list[_DionParamGroup]:
        """Route matching trainable parameters to Dion's auxiliary AdamW.

        Args:
            model: Model whose canonical parameter names are matched by regex.
            groups: Dion parameter-group dictionaries. Each ``params`` list
                contains parameters of arbitrary shape, including DTensors whose
                global shapes and placements are preserved.

        Returns:
            Split parameter-group dictionaries containing the original parameters,
            without copying or modifying their tensors. Existing auxiliary LR/WD
            settings are preserved; newly selected matrices use ``scalar_lr``.
        """
        patterns = [re.compile(pattern) for pattern in self.adamw_param_patterns]
        selected: set[int] = set()
        matched: set[int] = set()
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            name = canonical_parameter_fqn(name)
            for index, pattern in enumerate(patterns):
                if pattern.search(name):
                    selected.add(id(param))
                    matched.add(index)
        for index, pattern in enumerate(self.adamw_param_patterns):
            if index not in matched:
                logger.warning("adamw_param_patterns pattern %r matched no parameters; skipping", pattern)
        return self._route_to_adamw(groups, selected)

    def _route_to_adamw(self, groups: list[_DionParamGroup], selected: set[int]) -> list[_DionParamGroup]:
        """Move the parameters whose ``id`` is in ``selected`` from each group to an auxiliary AdamW copy of it.

        Args:
            groups: Dion parameter-group dictionaries; ``params`` holds parameters of arbitrary shape.
            selected: ``id`` of every parameter to route to auxiliary AdamW.

        Returns:
            The groups with each source group split in two. Groups that are already auxiliary keep their LR/WD;
            parameters taken from a matrix group use ``scalar_lr``.
        """
        result: list[_DionParamGroup] = []
        for source in groups:
            remaining, adamw_params = [], []
            for param in source["params"]:
                (adamw_params if id(param) in selected else remaining).append(param)
            if remaining:
                matrix_group = source.copy()
                matrix_group["params"] = remaining
                result.append(matrix_group)
            if adamw_params:
                group = source.copy()
                group.update(
                    params=adamw_params,
                    algorithm="adamw",
                    beta1=self.scalar_betas[0],
                    beta2=self.scalar_betas[1],
                    epsilon=self.scalar_eps,
                )
                if "algorithm" not in source:
                    group["lr"] = self.scalar_lr if self.scalar_lr is not None else self.lr
                group.pop("matrix_transposed", None)
                result.append(group)
        return result

    def _apply_param_group_overrides(
        self, model: torch.nn.Module, groups: list[_DionParamGroup]
    ) -> list[_DionParamGroup]:
        """Split Dion's layout groups by the first matching parameter-name rule.

        Multipliers apply to the selected algorithm's base LR/WD, including
        without a scheduler. Store their ratio to the matrix base for the
        shared scheduler, which otherwise overwrites auxiliary learning rates.
        Empty groups are omitted so flattened DCP loads never need to index
        a missing first parameter. Scheduler construction uses optimizer defaults
        for the matrix base LR/WD even when all matrices are overridden.
        """
        patterns = [re.compile(override.pattern) for override in self.param_group_overrides]
        matched: dict[int, int] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                for index, pattern in enumerate(patterns):
                    if pattern.search(canonical_parameter_fqn(name)):
                        matched[id(param)] = index
                        break
        for index, override in enumerate(self.param_group_overrides):
            if index not in matched.values():
                logger.warning("param_group_overrides pattern %r matched no parameters; skipping", override.pattern)

        result, overridden = [], []
        for source in groups:
            buckets: dict[int | None, list[torch.Tensor]] = {None: []}
            for param in source["params"]:
                buckets.setdefault(matched.get(id(param)), []).append(param)
            for index, params in buckets.items():
                if not params:
                    continue
                group = source.copy()
                group["params"] = params
                lr = source.get("lr", self.lr)
                wd = source.get("weight_decay", self.weight_decay)
                lr_mult = wd_mult = 1.0
                if index is not None:
                    override = self.param_group_overrides[index]
                    lr_mult, wd_mult = override.lr_mult, override.wd_mult
                if self.lr == 0 and lr * lr_mult != 0:
                    raise ValueError("Dion param_group_overrides requires positive base lr for nonzero auxiliary LR.")
                group.update(
                    lr=lr * lr_mult,
                    weight_decay=wd * wd_mult,
                    lr_mult=(lr / self.lr if self.lr else 1.0) * lr_mult,
                    wd_mult=(wd / self.weight_decay if self.weight_decay else float(wd != 0)) * wd_mult,
                )
                (result if index is None else overridden).append(group)
        if not result and not overridden:
            raise ValueError("optimizer received no trainable parameters")
        return result + overridden


OptimizerParamGroup = dict[str, list[torch.Tensor] | float | bool | str]


class _DionParamGroup(TypedDict, total=False):
    """Parameter group handed to a Dion-family optimizer.

    ``params`` is always present. Layout groups built by
    :func:`~nemo_automodel.components.optim.dion._separate_param_groups` carry ``matrix_transposed``; scalar groups
    carry ``algorithm`` with their own ``lr``, ``weight_decay`` and Adam/Lion hyperparameters.
    :meth:`_DionConfigBase._apply_param_group_overrides` adds ``lr_mult`` / ``wd_mult`` and
    :meth:`MuonConfig._spectral_norm_groups` sets ``adjust_lr``.
    :meth:`MuonHConfig._layout_param_groups` sets ``packed_matrices``.
    """

    params: Required[list[torch.Tensor]]
    algorithm: str
    lr: float
    weight_decay: float
    beta1: float
    beta2: float
    epsilon: float
    matrix_transposed: bool
    adjust_lr: str | None
    lr_mult: float
    wd_mult: float
    packed_matrices: int


@dataclass
class MuonConfig(_DionConfigBase):
    """``dion.Muon`` — matrix-aware update for 2D+ params, scalar fallback for 1D.

    Grouped MoE experts are trained as batches of matrices. Their ``[expert, in, out]``
    storage is orthogonalized as is (Newton–Schulz is transpose-equivariant), but
    dion.Muon's spectral-norm LR scale reads the last two dims as ``[out, in]``, so
    :meth:`_make_optimizer` folds the correct per-shape scale into those groups.
    ``adjust_lr="track3"`` uses the Track 3 scale of ``sqrt(max(1, out/in))``.
    ``ns_variant="hyperball_12"`` selects the published BF16 twelve-step polynomial
    with fixed normalization epsilon 1e-7. The default ``"dion"`` retains Dion's
    five-step implementation and its optional Triton backend.
    """

    use_matrix_layout: ClassVar[bool] = True

    mu: float = 0.95
    betas: tuple[float, float] = (0.9, 0.95)
    epsilon: float = 1e-8
    adjust_lr: str | None = "spectral_norm"
    nesterov: bool = False
    flatten: bool = False
    use_triton: bool = False
    ns_variant: Literal["dion", "hyperball_12"] = "dion"

    def _ns_function(self) -> Callable[[torch.Tensor, torch.Tensor | float], torch.Tensor] | None:
        if self.ns_variant == "dion":
            return None
        if self.ns_variant == "hyperball_12":
            from nemo_automodel.components.optim.hyperball import track3_newton_schulz

            return track3_newton_schulz
        raise ValueError(f"Unsupported Muon ns_variant: {self.ns_variant!r}.")

    @property
    def supports_batched_matrices(self) -> bool:
        """Route 3D+ weights to Muon unless ``flatten`` would merge their batch axis into each matrix."""
        return not self.flatten

    def build(
        self,
        model: torch.nn.Module,
        *,
        device_mesh: DeviceMesh | None = None,
        is_peft: bool = False,
    ) -> list[torch.optim.Optimizer]:
        """Build dion.Muon per model part and reject batched matrices it cannot update.

        dion.Muon gathers sharded matrix axes only over its own data-parallel mesh. A 3D+ weight (for example grouped
        experts with ``1 < ep_size < dp_size``) whose matrix axis is sharded over another mesh fails at the first
        step, so this raises at build time instead.

        Raises:
            ValueError: If a Muon-updated 3D+ DTensor has a matrix axis sharded over a mesh other than Muon's.
        """
        optimizers = super().build(model, device_mesh=device_mesh, is_peft=is_peft)
        dion_mesh = get_dion_mesh(device_mesh)
        process_group = dion_mesh.get_group() if dion_mesh is not None else None
        names = {id(p): n for part in getattr(model, "parts", [model]) for n, p in part.named_parameters()}
        muon_params = [
            param
            for optimizer in optimizers
            for group in optimizer.param_groups
            if group["algorithm"] == "muon"
            for param in group["params"]
            if param.ndim > 2 and isinstance(param, DTensor)
        ]
        for param in muon_params:
            foreign_matrix_shards = [
                placement.dim
                for i, placement in enumerate(param.placements)
                if isinstance(placement, Shard)
                and placement.dim % param.ndim >= param.ndim - 2
                and param.device_mesh.size(i) > 1
                and param.device_mesh.get_group(i) != process_group
            ]
            if foreign_matrix_shards:
                raise ValueError(
                    f"MuonConfig cannot update {names.get(id(param), 'a 3D parameter')}: its matrix axis "
                    f"{foreign_matrix_shards[0]} is sharded over mesh {param.device_mesh} (placements "
                    f"{param.placements}), not dion.Muon's data-parallel mesh. For grouped experts use ep_size equal "
                    "to the data-parallel size, ep_size 1, or MuownConfig, which handles per-parameter meshes."
                )
        return optimizers

    def _make_optimizer(self, param_groups: list[_DionParamGroup], mesh: DeviceMesh | None) -> torch.optim.Optimizer:
        from dion import Muon

        groups = param_groups
        if self.adjust_lr in ("spectral_norm", "track3"):
            # torch's ParamsT takes plain dicts, so the typed groups are copied at this boundary.
            groups = [dict(split) for group in param_groups for split in self._spectral_norm_groups(group)]
        return Muon(
            groups,
            distributed_mesh=mesh,
            lr=self.lr,
            weight_decay=self.weight_decay,
            mu=self.mu,
            betas=self.betas,
            epsilon=self.epsilon,
            adjust_lr=None if self.adjust_lr == "track3" else self.adjust_lr,
            nesterov=self.nesterov,
            flatten=self.flatten,
            use_triton=self.use_triton,
            newton_schulz_func=self._ns_function(),
        )

    def _spectral_norm_groups(self, group: _DionParamGroup) -> list[_DionParamGroup]:
        """Select per-shape LR adjustment for spectral scaling or the Track 3 tall-matrix rule.

        dion.Muon would scale by ``sqrt(shape[-2] / shape[-1])``, the inverse of the correct ``sqrt(out / in)`` for
        this layout. Each shape gets ``adjust_lr=None`` with ``lr`` (and any ``lr_mult``) multiplied by the correct
        scale; ``weight_decay`` (and any ``wd_mult``) is divided by it because Muon decays with ``lr * weight_decay``.

        Args:
            group: Dion param group. When ``matrix_transposed`` is set, ``params`` are tensors of shape
                ``[..., in, out]`` with arbitrary leading batch (expert) dimensions; DTensor shapes are global.

        Returns:
            Groups of the original parameters with the requested shape-specific update scale.
        """
        if self.adjust_lr == "track3" and not group.get("matrix_transposed"):
            if group.get("algorithm", "muon") != "muon":
                return [group]
            # The paper scales tall matrices only. Dion applies group adjust_lr to the
            # update alone, preserving the base LR for decoupled weight decay.
            by_scale: dict[bool, list[torch.Tensor]] = {}
            for param in group["params"]:
                rows = param.shape[0] if self.flatten else param.shape[-2]
                cols = param.numel() // rows if self.flatten else param.shape[-1]
                by_scale.setdefault(rows > cols, []).append(param)
            return [
                {**group, "params": params, "adjust_lr": "spectral_norm" if tall else None}
                for tall, params in by_scale.items()
            ]
        if not group.get("matrix_transposed"):
            return [group]
        by_shape: dict[tuple[int, int], list[torch.Tensor]] = {}
        for param in group["params"]:
            fan_in, fan_out = param.shape[-2:]
            by_shape.setdefault((fan_in, fan_out), []).append(param)
        lr = group.get("lr", self.lr)
        weight_decay = group.get("weight_decay", self.weight_decay)
        splits: list[_DionParamGroup] = []
        for (fan_in, fan_out), params in by_shape.items():
            scale = math.sqrt(fan_out / fan_in)
            if self.adjust_lr == "track3":
                scale = max(1.0, scale)
            split = group.copy()
            split.update(params=params, adjust_lr=None, lr=lr * scale, weight_decay=weight_decay / scale)
            if "lr_mult" in group:
                split["lr_mult"] = group["lr_mult"] * scale
            if "wd_mult" in group:
                split["wd_mult"] = group["wd_mult"] / scale
            splits.append(split)
        return splits


@dataclass
class MuownConfig(_DionConfigBase):
    """Muown: per-neuron Adam magnitudes and Dion Muon directions, including MoE."""

    use_matrix_layout: ClassVar[bool] = True

    @property
    def supports_batched_matrices(self) -> bool:
        """Muown updates every expert of a grouped weight as its own matrix."""
        return True

    lr: float = 3e-4
    mu: float = 0.95
    betas: tuple[float, float] = (0.9, 0.95)
    epsilon: float = 1e-8
    nesterov: bool = True
    ns_steps: int = 5
    ns_epsilon: float = 1e-7
    muon_update_scale: float = 1.0
    use_triton: bool = False

    def _make_optimizer(self, param_groups: list[dict[str, Any]], mesh: DeviceMesh | None) -> torch.optim.Optimizer:
        """Construct Muown using the tensor-layout contract documented on Muown."""
        from nemo_automodel.components.optim.muown import Muown

        return Muown(
            param_groups,
            distributed_mesh=mesh,
            lr=self.lr,
            weight_decay=self.weight_decay,
            mu=self.mu,
            betas=self.betas,
            epsilon=self.epsilon,
            nesterov=self.nesterov,
            ns_steps=self.ns_steps,
            ns_epsilon=self.ns_epsilon,
            muon_update_scale=self.muon_update_scale,
            use_triton=self.use_triton,
        )


@dataclass
class MuonHConfig(MuonConfig):
    """MuonH on constrained matrices, with configured decay on auxiliary groups.

    Attention, MLP and grouped-expert matrices stay on their initial Frobenius sphere. MoE routing matrices
    (:class:`~nemo_automodel.shared.matrix_layout.RoutingMatrixModule`) join the auxiliary optimizer at
    ``scalar_lr``, next to the normalization gains, the embedding and the head. Each matrix of a packed parameter
    (:class:`~nemo_automodel.shared.matrix_layout.PackedMatrixModule`, the fused expert gate and up projections) is
    orthogonalized and constrained on its own.
    """

    adjust_lr: str | None = None
    weight_decay: float = 0.0

    def _layout_param_groups(self, model: torch.nn.Module, groups: list[_DionParamGroup]) -> list[_DionParamGroup]:
        """Route routing matrices to auxiliary AdamW and give packed matrices their own groups.

        Args:
            model: Model part that owns the parameters in ``groups``.
            groups: Dion parameter-group dictionaries; ``params`` holds parameters of arbitrary shape.

        Returns:
            The groups without routing matrices in a Muon group, and with every packed parameter in a Muon group
            that carries its ``packed_matrices`` count.
        """
        from nemo_automodel.components.optim.hyperball import hyperball_layout

        layout = hyperball_layout(model)
        result: list[_DionParamGroup] = []
        for source in self._route_to_adamw(groups, layout.routing):
            if "algorithm" in source:
                result.append(source)
                continue
            by_count: dict[int, list[torch.Tensor]] = {}
            for param in source["params"]:
                by_count.setdefault(layout.packed.get(id(param), 1), []).append(param)
            for count in sorted(by_count):
                group = source.copy()
                group["params"] = by_count[count]
                if count > 1:
                    group["packed_matrices"] = count
                result.append(group)
        return result

    def _make_optimizer(self, param_groups: list[_DionParamGroup], mesh: DeviceMesh | None) -> torch.optim.Optimizer:
        from nemo_automodel.components.optim.hyperball import MuonH, materialize_hyperball_radii

        if self.flatten or self.adjust_lr is not None:
            raise ValueError("MuonH requires per-matrix updates with flatten=False and adjust_lr=None.")
        groups = [group for group in param_groups if group["params"]]
        optimizer = MuonH(
            groups,
            distributed_mesh=mesh,
            lr=self.lr,
            weight_decay=self.weight_decay,
            mu=self.mu,
            betas=self.betas,
            epsilon=self.epsilon,
            adjust_lr=self.adjust_lr,
            nesterov=self.nesterov,
            flatten=self.flatten,
            use_triton=self.use_triton,
            newton_schulz_func=self._ns_function(),
        )
        optimizer.register_state_dict_pre_hook(materialize_hyperball_radii)
        return optimizer


@dataclass
class AdamHConfig(AdamWConfig):
    """Apply AdamH to hidden matrices and each individual grouped expert.

    Attention, MLP and grouped-expert matrices stay on their initial Frobenius sphere; each matrix of a packed
    parameter (:class:`~nemo_automodel.shared.matrix_layout.PackedMatrixModule`, the fused expert gate and up
    projections) has its own sphere. Vectors, biases, the embedding, the head and MoE routing matrices
    (:class:`~nemo_automodel.shared.matrix_layout.RoutingMatrixModule`) are auxiliary AdamW parameters with the
    LR and weight decay of their ``param_group_overrides`` group.
    """

    supports_megatron_fsdp_sharding: ClassVar[bool] = False

    def build(
        self, model: torch.nn.Module, *, device_mesh: DeviceMesh | None = None, is_peft: bool = False
    ) -> list[torch.optim.Optimizer]:
        """Preserve existing LR/WD overrides and isolate embedding, head, bias and routing groups."""
        from nemo_automodel.components.optim.hyperball import hyperball_layout

        optimizers = super().build(model, device_mesh=device_mesh, is_peft=is_peft)
        for part, optimizer in zip(getattr(model, "parts", [model]), optimizers, strict=True):
            excluded = {
                id(p)
                for module in part.modules()
                if isinstance(module, torch.nn.Embedding)
                for p in module.parameters()
            }
            layout = hyperball_layout(part)
            excluded |= layout.routing
            # Number of matrices in each constrained parameter; auxiliary parameters are absent.
            matrices = {
                id(p): layout.packed.get(id(p), 1)
                for name, p in part.named_parameters()
                if p.ndim >= 2 and id(p) not in excluded and "lm_head" not in name and not name.endswith("bias")
            }
            expanded = []
            for group in optimizer.param_groups:
                by_count: dict[int, list[torch.Tensor]] = {}
                for p in group["params"]:
                    by_count.setdefault(matrices.get(id(p), 0), []).append(p)
                for count in sorted(by_count, key=lambda count: (count == 0, count)):
                    split = dict(group, params=by_count[count], hyperball=count > 0)
                    if count > 0:
                        # Constrained matrices never decay. A zero multiplier makes the LR scheduler report that;
                        # ``weight_decay`` itself stays, because the scheduler reads its base decay from group 0.
                        split["wd_mult"] = 0.0
                    if count > 1:
                        split["packed_matrices"] = count
                    expanded.append(split)
            optimizer.param_groups[:] = expanded
        return optimizers

    def _build_optimizer(
        self, params: list[torch.Tensor] | list[OptimizerParamGroup], *, foreach: bool | None = None
    ) -> torch.optim.Optimizer:
        from nemo_automodel.components.optim.hyperball import AdamH, materialize_hyperball_radii

        optimizer = AdamH(
            params,
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=self.betas,
            eps=self.eps,
            amsgrad=self.amsgrad,
            fused=self.fused,
            foreach=foreach and not self.fused,
        )
        optimizer.register_state_dict_pre_hook(materialize_hyperball_radii)
        return optimizer


@dataclass
class NorMuonConfig(_DionConfigBase):
    """``dion.NorMuon`` — Muon variant with neuron-wise normalization."""

    mu: float = 0.95
    muon_beta2: float = 0.95
    betas: tuple[float, float] = (0.9, 0.95)
    epsilon: float = 1e-8
    adjust_lr: str = "spectral_norm"

    def _make_optimizer(self, param_groups: list[dict[str, Any]], mesh: DeviceMesh | None) -> torch.optim.Optimizer:
        from dion import NorMuon

        return NorMuon(
            param_groups,
            distributed_mesh=mesh,
            lr=self.lr,
            weight_decay=self.weight_decay,
            mu=self.mu,
            muon_beta2=self.muon_beta2,
            betas=self.betas,
            epsilon=self.epsilon,
            adjust_lr=self.adjust_lr,
        )


@dataclass
class Dion2Config(_DionConfigBase):
    """``dion.Dion2`` — recommended successor to the legacy Dion optimizer."""

    fraction: float = 0.25
    ef_decay: float = 0.95
    betas: tuple[float, float] = (0.9, 0.95)
    epsilon: float = 1e-8
    adjust_lr: str = "spectral_norm"

    def _make_optimizer(self, param_groups: list[dict[str, Any]], mesh: DeviceMesh | None) -> torch.optim.Optimizer:
        from dion import Dion2

        return Dion2(
            param_groups,
            distributed_mesh=mesh,
            lr=self.lr,
            weight_decay=self.weight_decay,
            fraction=self.fraction,
            ef_decay=self.ef_decay,
            betas=self.betas,
            epsilon=self.epsilon,
            adjust_lr=self.adjust_lr,
        )


@dataclass
class DionConfig(_DionConfigBase):
    """``dion.Dion`` — legacy low-rank optimizer (prefer :class:`Dion2Config`).

    Legacy Dion takes separate replicate/outer/inner shard meshes; for FSDP2 the
    resolved 1-D shard submesh maps to ``outer_shard_mesh``.
    """

    mu: float = 0.95
    betas: tuple[float, float] = (0.9, 0.95)
    epsilon: float = 1e-8
    rank_fraction: float = 1.0
    rank_multiple_of: int = 1
    power_iters: int = 1
    qr_method: str = "rcqr"

    def _make_optimizer(self, param_groups: list[dict[str, Any]], mesh: DeviceMesh | None) -> torch.optim.Optimizer:
        from dion import Dion

        return Dion(
            param_groups,
            outer_shard_mesh=mesh,
            lr=self.lr,
            weight_decay=self.weight_decay,
            mu=self.mu,
            betas=self.betas,
            epsilon=self.epsilon,
            rank_fraction=self.rank_fraction,
            rank_multiple_of=self.rank_multiple_of,
            power_iters=self.power_iters,
            qr_method=self.qr_method,
        )


# ---------------------------------------------------------------------------
# Escape hatch: build from an arbitrary factory callable
# ---------------------------------------------------------------------------


@dataclass
class OptimizerFromFactoryConfig(OptimizerConfig):
    """Build an optimizer from an arbitrary factory callable plus kwargs.

    The integration escape hatch (e.g. veRL): rather than exposing typed fields,
    it wraps an optimizer class/callable and the ``**kwargs`` to construct it.
    This keeps the factory path on the same ``config.build(model, ...)`` contract
    as the typed configs, so :func:`build_optimizer` never has to special-case it.

    Hyperparameters live in :attr:`kwargs`; the inherited ``lr``/``weight_decay``
    fields are unused.  The factory is called as ``factory(params=..., **kwargs)``;
    Dion-family optimizers (which need parameter grouping) should use the typed
    :class:`MuonConfig` instead.  A ``param_group_overrides`` entry in
    :attr:`kwargs` is consumed here (not forwarded to the factory) to drive
    per-group LR/WD, matching the typed-config behavior.
    """

    factory: Callable[..., torch.optim.Optimizer] | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)

    def build(
        self,
        model: torch.nn.Module,
        *,
        device_mesh: DeviceMesh | None = None,
        is_peft: bool = False,
    ) -> list[torch.optim.Optimizer]:
        assert callable(self.factory), "OptimizerFromFactoryConfig.factory must be a callable"
        foreach = _foreach_for_mesh(device_mesh)

        kwargs = dict(self.kwargs)
        # For the factory path, per-group overrides normally arrive inside ``kwargs``
        # (like every other hyperparameter, since the typed ``lr``/``weight_decay``
        # fields are unused here); pop them so they drive grouping rather than being
        # forwarded to the optimizer constructor. Fall back to the inherited field
        # so an override set either way is honored.
        kwargs_overrides = kwargs.pop("param_group_overrides", [])
        overrides = self.param_group_overrides or _coerce_param_group_overrides(kwargs_overrides)
        for attr in _DTYPE_FIELDS:
            val = kwargs.get(attr, None)
            if isinstance(val, str):
                kwargs[attr] = dtype_from_str(val)
        # Only inject ``foreach`` for factories that actually accept it. The TP>1 path sets
        # ``foreach=False`` via ``_foreach_for_mesh``; passing it to a factory that does not take
        # ``foreach`` (e.g. TE ``FusedAdam``) would raise.  Honour an explicit user-provided value.
        if foreach is not None and "foreach" not in kwargs and _factory_accepts_foreach(self.factory):
            kwargs["foreach"] = foreach

        optimizers: list[torch.optim.Optimizer] = []
        for part in getattr(model, "parts", [model]):
            # ``_trainable_params_or_groups`` already raises when a part has no
            # trainable parameters, and returns either a flat param list or the
            # per-group dicts.
            params = _trainable_params_or_groups(part, overrides)
            # Same as FusedAdamConfig, for the YAML ``_target_: transformer_engine...FusedAdam``
            # escape hatch: empty local shards stay in the parameter list and the patch keeps
            # them out of TE's native multi-tensor kernel.
            if _is_te_fused_adam(self.factory):
                apply_fused_adam_empty_shard_patch()
            optimizers.append(_with_hypersphere_projection(part, self.factory(params=params, **kwargs)))
        warn_if_torch_adam_with_bf16_params(optimizer=optimizers, is_peft=is_peft, context="optim", logger=logger)
        return optimizers

    def build_from_param_groups(
        self,
        param_groups: list[dict[str, Any]],
        *,
        device_mesh: DeviceMesh | None = None,
    ) -> torch.optim.Optimizer:
        """Build the factory's optimizer over prebuilt parameter groups.

        Args:
            param_groups: Param-group dicts with a ``"params"`` list and optional
                per-group options. Each parameter is a tensor of arbitrary shape or
                a ``DTensor`` with an arbitrary global shape; its local shard may
                have zero elements on this rank. The groups are handed to the
                factory unchanged, also when the factory is TE FusedAdam.
            device_mesh: Mesh of the model; only selects ``foreach`` for factories
                that accept it.

        Returns:
            The optimizer the factory builds over ``param_groups``.
        """
        assert callable(self.factory), "OptimizerFromFactoryConfig.factory must be a callable"
        foreach = _foreach_for_mesh(device_mesh)

        kwargs = dict(self.kwargs)
        for attr in _DTYPE_FIELDS:
            val = kwargs.get(attr, None)
            if isinstance(val, str):
                kwargs[attr] = dtype_from_str(val)
        if foreach is not None and "foreach" not in kwargs and _factory_accepts_foreach(self.factory):
            kwargs["foreach"] = foreach

        if _is_te_fused_adam(self.factory):
            apply_fused_adam_empty_shard_patch()
        return self.factory(params=param_groups, **kwargs)


# ---------------------------------------------------------------------------
# LR scheduler config
# ---------------------------------------------------------------------------


@dataclass
class LRSchedulerConfig:
    """LR scheduler configuration.  ``None`` fields are computed by
    :meth:`build` from the training schedule (total steps, optimizer base LR/WD)."""

    lr_warmup_steps: int | None = None
    lr_decay_steps: int | None = None
    lr_decay_style: str = "cosine"
    init_lr: float | None = None
    max_lr: float | None = None
    min_lr: float | None = None
    start_wd: float | None = None
    end_wd: float | None = None
    wd_incr_steps: int | None = None
    wd_incr_style: str = "constant"
    use_checkpoint_opt_param_scheduler: bool = True
    override_opt_param_scheduler: bool = False
    wsd_decay_steps: int | None = None
    lr_wsd_decay_style: str | None = None

    def build(
        self,
        optimizer: list[torch.optim.Optimizer] | torch.optim.Optimizer,
        step_scheduler: StepScheduler,
    ) -> list[OptimizerParamScheduler]:
        """Build one LR scheduler per optimizer.

        ``None`` fields are filled from the training schedule and each
        optimizer's base LR/WD.

        Args:
            optimizer: The optimizer(s) to schedule.
            step_scheduler: The step scheduler, used to derive total steps.

        Returns:
            One :class:`OptimizerParamScheduler` per optimizer.
        """
        # The removed diffusion-only LR builder accepted a float in (0, 1) as a
        # fraction of total steps; here it would silently disable warmup (warmup
        # ends before step 1), so reject it explicitly.
        if self.lr_warmup_steps is not None and 0 < self.lr_warmup_steps < 1:
            raise ValueError(
                f"lr_warmup_steps must be an integer step count, got {self.lr_warmup_steps!r}. "
                "Fractional warmup is not supported; set the number of warmup steps directly."
            )
        # ``epoch_len`` is already expressed in optimizer steps (StepScheduler computes it as
        # ``ceil(len(dataloader) / grad_acc_steps)``) and is ``None`` for iterable/streaming
        # dataloaders, where ``len()`` is undefined.  Never call ``len(dataloader)`` here.
        if step_scheduler.epoch_len is not None:
            total_steps = step_scheduler.num_epochs * step_scheduler.epoch_len
            if step_scheduler.max_steps is not None:
                total_steps = min(total_steps, step_scheduler.max_steps)
        elif step_scheduler.max_steps is not None:
            total_steps = step_scheduler.max_steps
        else:
            raise ValueError(
                "Cannot infer total steps for an iterable/streaming dataset; set step_scheduler.max_steps."
            )
        lr_decay_steps = self.lr_decay_steps if self.lr_decay_steps is not None else total_steps
        wd_incr_steps = self.wd_incr_steps if self.wd_incr_steps is not None else total_steps
        if isinstance(optimizer, torch.optim.Optimizer):
            optimizers = [optimizer]
        else:
            optimizers = list(optimizer)
        schedulers = []
        for opt in optimizers:
            # Dion's first nonempty group can be an auxiliary group after name
            # overrides. Its LR/WD already includes the selected algorithm's
            # settings; scheduling must start from the matrix base instead.
            base_group = opt.defaults if is_dion_optimizer(type(opt)) else opt.param_groups[0]
            base_lr = base_group["lr"]
            base_wd = base_group.get("weight_decay", 0.0)
            schedulers.append(
                OptimizerParamScheduler(
                    optimizer=opt,
                    init_lr=self.init_lr if self.init_lr is not None else base_lr * 0.1,
                    max_lr=self.max_lr if self.max_lr is not None else base_lr,
                    min_lr=self.min_lr if self.min_lr is not None else base_lr * 0.01,
                    lr_warmup_steps=self.lr_warmup_steps
                    if self.lr_warmup_steps is not None
                    else min(1000, total_steps // 10),
                    lr_decay_steps=lr_decay_steps,
                    lr_decay_style=self.lr_decay_style,
                    start_wd=self.start_wd if self.start_wd is not None else base_wd,
                    end_wd=self.end_wd if self.end_wd is not None else base_wd,
                    wd_incr_steps=wd_incr_steps,
                    wd_incr_style=self.wd_incr_style,
                    use_checkpoint_opt_param_scheduler=self.use_checkpoint_opt_param_scheduler,
                    override_opt_param_scheduler=self.override_opt_param_scheduler,
                    wsd_decay_steps=self.wsd_decay_steps,
                    lr_wsd_decay_style=self.lr_wsd_decay_style,
                )
            )

        logger.info(
            f"Building LR scheduler with total_steps={total_steps}, "
            f"warmup_steps={schedulers[0].lr_warmup_steps}, "
            f"decay_style={self.lr_decay_style}"
        )
        return schedulers


# ---------------------------------------------------------------------------
# Shared per-part construction concerns
# ---------------------------------------------------------------------------


def _foreach_for_mesh(device_mesh: DeviceMesh | None) -> bool | None:
    """Return ``False`` when TP > 1 (foreach is unsupported), else ``None``."""
    if (
        device_mesh is not None
        and device_mesh.mesh_dim_names is not None
        and "tp" in device_mesh.mesh_dim_names
        and device_mesh["tp"].size() > 1
    ):
        return False
    return None


def _is_te_fused_adam(factory: Callable[..., Any]) -> bool:
    """Return ``True`` if ``factory`` is TransformerEngine's ``FusedAdam`` (or a subclass).

    ``functools.partial`` wrappers are unwrapped (iteratively, for nested
    partials) before the identity check, so ``partial(FusedAdam, ...)``
    factories are recognized.  Other wrapper callables (closures, custom
    factory functions) are opaque and are NOT recognized; the empty-shard
    patch is not applied on their behalf.

    Identity-based and import-free: TE is an optional dependency, so this never
    imports it.  If TE has not been imported yet, ``factory`` cannot be TE's
    ``FusedAdam`` class and the check is trivially ``False``.
    """
    while isinstance(factory, functools.partial):
        factory = factory.func
    te_optimizers = sys.modules.get("transformer_engine.pytorch.optimizers")
    if te_optimizers is None:
        return False
    te_fused_adam = getattr(te_optimizers, "FusedAdam", None)
    return isinstance(te_fused_adam, type) and isinstance(factory, type) and issubclass(factory, te_fused_adam)


def _factory_accepts_foreach(factory: Callable[..., Any]) -> bool:
    """Return ``True`` if ``factory`` accepts a ``foreach`` kwarg.

    ``torch.optim`` optimizers take ``foreach``; external factories such as TE
    ``FusedAdam`` do not, so passing it would raise ``TypeError``.
    """
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if "foreach" in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

# Short names accepted by :func:`build_optimizer`, mapped to their typed configs.
OPTIMIZER_CONFIG_REGISTRY: dict[str, type[OptimizerConfig]] = {
    "adam": AdamConfig,
    "adamh": AdamHConfig,
    "muonh": MuonHConfig,
    "adamw": AdamWConfig,
    "fused_adam": FusedAdamConfig,
    "flash_adamw": FlashAdamWConfig,
    "gradient_sketch": GradientSketchConfig,
    "muon": MuonConfig,
    "muown": MuownConfig,
    "normuon": NorMuonConfig,
    "dion": DionConfig,
    "dion2": Dion2Config,
}

# Maps a resolved dion optimizer class name (e.g. from YAML ``_target_: dion.Muon``) to the
# typed config that performs Dion's parameter grouping.  Keyed by ``cls.__name__``.
_DION_CONFIG_FOR: dict[str, type[OptimizerConfig]] = {
    "Muon": MuonConfig,
    "MuonH": MuonHConfig,
    "Muown": MuownConfig,
    "NorMuon": NorMuonConfig,
    "Dion2": Dion2Config,
    "Dion": DionConfig,
}


def _import_from_path(path: str) -> Any:
    """Import an object from a dotted path, e.g. ``"torch.optim.AdamW"``."""
    module_name, _, attr = path.rpartition(".")
    if not module_name:
        raise ValueError(f"Expected a dotted import path like 'torch.optim.AdamW', got {path!r}.")
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        raise ImportError(f"Could not import module {module_name!r} from optimizer path {path!r}.") from e
    try:
        return getattr(module, attr)
    except AttributeError as e:
        raise ImportError(f"Module {module_name!r} has no attribute {attr!r} (from optimizer path {path!r}).") from e


def dion_config_class(target: Callable[..., torch.optim.Optimizer]) -> type[OptimizerConfig] | None:
    """Return the typed config that performs Dion's parameter grouping for ``target``.

    Args:
        target: A resolved optimizer class or callable (e.g. YAML ``_target_: dion.Muon``).

    Returns:
        The config class for a Dion-family ``target``, or ``None`` when ``target`` is not one.

    Raises:
        TypeError: If ``target`` is a Dion-family optimizer without a typed config.
    """
    if not is_dion_optimizer(target):
        return None
    dion_config = _DION_CONFIG_FOR.get(getattr(target, "__name__", ""))
    if dion_config is None:
        raise TypeError(
            f"Unsupported dion optimizer {getattr(target, '__name__', target)!r}; supported: {sorted(_DION_CONFIG_FOR)}."
        )
    return dion_config


def build_optimizer_config(
    target: OptimizerConfig | str | type[OptimizerConfig] | Callable[..., torch.optim.Optimizer],
    kwargs: dict[str, Any] | None = None,
) -> OptimizerConfig:
    """Normalize an optimizer ``target`` plus ``kwargs`` into an :class:`OptimizerConfig`.

    This is the single normalization entry point shared by the recipe layer
    (which resolves a YAML ``_target_`` to a Python object) and
    :func:`build_optimizer` (which accepts ``(name_or_path, kwargs)`` tuples).

    ``target`` is one of:

    - an :class:`OptimizerConfig` instance — returned as-is (``kwargs`` ignored,
      since the instance already carries its typed fields).
    - an :class:`OptimizerConfig` subclass — instantiated from its typed fields
      with ``**kwargs``.
    - a string — a registry short name (see :data:`OPTIMIZER_CONFIG_REGISTRY`,
      e.g. ``"adamw"``) or a dotted import path (e.g. ``"torch.optim.AdamW"``);
      it is resolved and then handled as a subclass or callable.
    - any other optimizer callable/class — wrapped in an
      :class:`OptimizerFromFactoryConfig` (the escape hatch for external
      integrations, e.g. veRL).

    Args:
        target: The optimizer config instance/subclass, registry name or import
            path, or optimizer callable to normalize.
        kwargs: Constructor arguments for the resolved config/callable.

    Returns:
        An :class:`OptimizerConfig` ready to ``build(...)``.
    """
    if isinstance(target, OptimizerConfig):
        return target

    if isinstance(target, str):
        resolved = OPTIMIZER_CONFIG_REGISTRY.get(target.lower())
        if resolved is None:
            resolved = _import_from_path(target)
        target = resolved

    kwargs = dict(kwargs or {})
    if isinstance(target, type) and issubclass(target, OptimizerConfig):
        return target(**kwargs)
    # Dion-family optimizers need parameter grouping; route a resolved dion class
    # (e.g. YAML ``_target_: dion.Muon``) to its typed config rather than the flat-params
    # factory escape hatch, which would lose grouping and leak grouping-only kwargs.
    dion_config = dion_config_class(target)
    if dion_config is not None:
        return dion_config(**kwargs)
    if callable(target):
        # Only the stock TE class uses AutoModel's checkpoint serializer. Custom
        # subclasses and factories retain their own serialization behavior.
        te_optimizers = sys.modules.get("transformer_engine.pytorch.optimizers")
        if target is getattr(te_optimizers, "FusedAdam", None):
            from nemo_automodel.components.optim.fused_adam import FusedAdam

            target = FusedAdam
        return OptimizerFromFactoryConfig(factory=target, kwargs=kwargs)
    raise TypeError(
        f"Optimizer target resolved to {target!r}, which is not an OptimizerConfig instance/subclass or a callable."
    )


def build_optimizer(
    model: torch.nn.Module,
    config: OptimizerConfig | tuple[str, dict[str, Any]],
    *,
    device_mesh: DeviceMesh | None = None,
) -> list[torch.optim.Optimizer]:
    """Build one optimizer per ``model.parts`` (or ``[model]``).

    Thin dispatcher: it normalizes ``config`` to an :class:`OptimizerConfig` and
    returns ``config.build(model, ...)``.  Per-part concerns (TP ``foreach``,
    Dion param grouping) live on the config.  Megatron-FSDP optimizer sharding is
    re-applied separately by the recipe layer.

    ``config`` is one of:

    - a typed :class:`OptimizerConfig` instance — the Automodel-native path.
    - a ``(name_or_path, kwargs)`` tuple, where ``name_or_path`` is a short
      registry name (see :data:`OPTIMIZER_CONFIG_REGISTRY`, e.g. ``"adamw"``) or a
      dotted import path (e.g. ``"torch.optim.AdamW"``), and ``kwargs`` are the
      constructor arguments.  A registry/import-path that resolves to an
      :class:`OptimizerConfig` subclass is built from its typed fields; any other
      callable is wrapped in an :class:`OptimizerFromFactoryConfig` (the escape
      hatch for external integrations, e.g. veRL).

    Args:
        model: Model (or model with ``.parts``) to optimize.
        config: An :class:`OptimizerConfig` instance or a ``(name_or_path,
            kwargs)`` tuple.
        device_mesh: Device mesh used for tensor/data parallelism.

    Returns:
        One optimizer per model part.
    """
    if isinstance(config, OptimizerConfig):
        optimizer_config = config
    elif isinstance(config, tuple):
        if len(config) != 2:
            raise TypeError(f"Expected a (name_or_path, kwargs) tuple of length 2, got length {len(config)}.")
        name, kwargs = config
        if not isinstance(name, str):
            raise TypeError(
                f"The first tuple element must be a registry name or import-path string, got {type(name).__name__}."
            )
        if kwargs is not None and not isinstance(kwargs, dict):
            raise TypeError(f"The second tuple element must be a dict of kwargs, got {type(kwargs).__name__}.")
        optimizer_config = build_optimizer_config(name, kwargs)
    else:
        raise TypeError(
            "build_optimizer expects an OptimizerConfig instance or a (name_or_path, kwargs) tuple, "
            f"got {type(config).__name__}."
        )
    return optimizer_config.build(model, device_mesh=device_mesh)


__all__ = [
    "OPTIMIZER_CONFIG_REGISTRY",
    "AdamConfig",
    "AdamWConfig",
    "AdamHConfig",
    "Dion2Config",
    "DionConfig",
    "FlashAdamWConfig",
    "FusedAdamConfig",
    "GradientSketchConfig",
    "LRSchedulerConfig",
    "MuonConfig",
    "MuonHConfig",
    "MuownConfig",
    "NorMuonConfig",
    "OptimizerConfig",
    "OptimizerFromFactoryConfig",
    "build_optimizer",
    "build_optimizer_config",
]
