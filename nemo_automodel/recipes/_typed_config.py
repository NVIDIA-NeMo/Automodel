# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

"""Typed view over the recipe's YAML ``ConfigNode``.

The YAML→typed coercion happens **here**, at the recipe input boundary
(``recipe.__init__`` wraps the raw ``ConfigNode`` in ``RecipeConfig``), so the
recipe body only ever sees typed component configs and calls
``self.cfg.<section>.build(...)`` directly.

Known sections are exposed as cached, typed attributes that own a ``build()`` or
``apply()``: ``wandb``/``trackio``/``mlflow``/``step_scheduler``/``lr_scheduler``/``prewarm``/
``embedding_row_repair``/``domain_mixture``/``benchmark_summary`` map to component config
dataclasses; the ``optimizer`` and ``loss_fn`` blocks resolve to a component
:class:`~nemo_automodel.components.optim.optimizer.OptimizerConfig` /
:class:`~nemo_automodel.components.loss.loss.LossConfig` via
``build_optimizer_config`` / ``build_loss_config`` (which own a ``build()``),
while the ``checkpoint`` block is coerced directly into a component
:class:`~nemo_automodel.components.checkpoint.config.CheckpointingConfig` (the
model-derived ``model_repo_id`` / ``model_cache_dir`` / ``is_peft`` are filled
in here from the surrounding YAML).  Sections with no typed view (e.g.
``model``, ``comet``) fall through to the raw ``ConfigNode`` via
``__getattr__``.

This is the recipe layer, so it is allowed to know the YAML schema (which keys
are runtime args, ``_target_`` resolution, etc.); the components themselves stay
YAML-free.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, TypeAlias, TypedDict, TypeVar, cast

import torch

from nemo_automodel.components.loggers.loggers import CometConfig, MLflowConfig, TrackioConfig, WandbConfig
from nemo_automodel.components.optim.optimizer import LRSchedulerConfig
from nemo_automodel.components.training.step_scheduler import StepSchedulerConfig

if TYPE_CHECKING:
    from nemo_automodel.components.checkpoint.config import CheckpointingConfig
    from nemo_automodel.components.config.loader import ConfigNode
    from nemo_automodel.components.datasets.diffusion.loader import DiffusionDataloaderConfig
    from nemo_automodel.components.datasets.loader import DataloaderConfig, DatasetConfig
    from nemo_automodel.components.datasets.multimodal.loader import BagelDataloaderConfig
    from nemo_automodel.components.datasets.vlm.loader import VlmDataloaderConfig, VlmProcessorConfig
    from nemo_automodel.components.loss.loss import LossConfig
    from nemo_automodel.components.loss.mtp import MTPLossConfig
    from nemo_automodel.components.moe.router_metrics import MoEMetricsConfig
    from nemo_automodel.components.optim.optimizer import OptimizerConfig
    from nemo_automodel.components.training.benchmark_summary import BenchmarkSummaryConfig
    from nemo_automodel.components.training.domain_mixture import DomainMixtureConfig
    from nemo_automodel.components.training.embedding_row_repair import EmbeddingRowRepairConfig
    from nemo_automodel.components.training.prewarm import PrewarmConfig
    from nemo_automodel.components.utils.model_utils import FreezeConfig

# Keys present in the YAML ``step_scheduler:`` block that are runtime args passed
# to ``StepSchedulerConfig.build(...)`` separately (not config fields).
_STEP_SCHEDULER_RUNTIME_KEYS = ("local_batch_size", "dp_size", "dataloader")
_LoaderConfig = TypeVar("_LoaderConfig")


def _loader_config_class(
    target: str | type[_LoaderConfig] | None, base: type[_LoaderConfig], *, dataset_config: DatasetConfig
) -> type[_LoaderConfig]:
    """Resolve an explicit loader target or its dataset-owned default."""
    from nemo_automodel.components.config.loader import ConfigNode
    from nemo_automodel.components.datasets.loader import StreamDatasetConfig

    if target is None:
        if not isinstance(dataset_config, StreamDatasetConfig):
            return base
        target = dataset_config.dataloader_config_type
        if target is None:
            return base

    # ConfigNode restores dotted targets serialized by to_dict() using the same
    # resolution rules as the recipe's other _target_ sections.
    resolved = ConfigNode({"_target_": target})._target_
    if not isinstance(resolved, type) or not issubclass(resolved, base):
        raise ValueError(f"Unsupported dataloader _target_ {target!r}; expected a {base.__name__} subclass")
    return resolved


def _section_kwargs(node: Any) -> dict[str, Any]:
    """``**kwargs`` for a typed config from a ConfigNode section (drops ``_target_``)."""
    d = node.to_dict() if hasattr(node, "to_dict") else dict(node)
    d.pop("_target_", None)
    return d


def _as_dict(cfg: Any | None) -> dict[str, Any]:
    if cfg is None:
        return {}
    if hasattr(cfg, "to_dict"):
        return cfg.to_dict()
    if isinstance(cfg, Mapping):
        return dict(cfg)
    raise TypeError(f"Expected a mapping-like config, got {type(cfg).__name__}")


def _callable_and_kwargs(cfg: Any) -> tuple[Callable[..., Any], dict[str, Any]]:
    """Resolve a ``_target_``-style section to its factory callable plus kwargs."""
    if hasattr(cfg, "to_dict") or isinstance(cfg, Mapping):
        cfg_dict = _as_dict(cfg)
        target = cfg_dict.pop("_target_", None)
        if target is not None:
            return target, cfg_dict
    target = getattr(cfg, "_target_", None)
    if target is not None:
        return target, {}
    if callable(cfg):
        return cfg, {}
    if hasattr(cfg, "instantiate"):
        return cfg.instantiate, {}
    raise AttributeError("Config must provide _target_, be callable, or provide instantiate()")


def _target_kwargs(node: Any) -> tuple[Any, dict[str, Any]]:
    """``(target, kwargs)`` for a loader ``make_*`` resolver from a config node.

    ``None`` → ``(None, {})``; a bare string (a ``make_*`` registry key or dotted path) → ``(node, {})``;
    otherwise a ``_target_`` section resolved via :func:`_callable_and_kwargs`.
    """
    if node is None:
        return None, {}
    if isinstance(node, str):
        return node, {}
    return _callable_and_kwargs(node)


def _model_name_from_cfg(cfg_model: Any) -> str | None:
    pretrained = cfg_model.get("pretrained_model_name_or_path", None)
    if pretrained is not None:
        return pretrained
    model_config = cfg_model.get("config", None)
    if model_config is not None:
        if isinstance(model_config, str):
            return model_config
        return model_config.get("pretrained_model_name_or_path", None)
    return None


class SwanLabOptions(TypedDict, total=False):
    """The ``wandb.swanlab:`` sub-block (see ``SwanLabConfig``)."""

    mode: str
    workspace: str
    log_dir: str
    upload_to_wandb: bool


class WandbInitKwargs(TypedDict, total=False):
    """Keyword set of ``wandb.init`` that a ``wandb:`` block can carry.

    A TypedDict does not reject other keys at run time: every key of the block except ``enable`` is
    forwarded to ``wandb.init`` as written.
    """

    project: str
    entity: str
    name: str
    group: str
    job_type: str
    tags: list[str]
    notes: str
    mode: str
    dir: str
    id: str
    resume: str | bool
    swanlab: SwanLabOptions


@dataclass(frozen=True)
class DraftWandbSettings:
    """Typed ``wandb:`` block of the speculative-decoding recipes.

    Attributes:
        init_kwargs: Keywords for ``wandb.init`` (the block without ``enable``).
        run_config: The full resolved config recorded as the run's ``config``.
    """

    init_kwargs: WandbInitKwargs
    run_config: dict[str, Any]

    @classmethod
    def from_config(cls, raw: "ConfigNode") -> "DraftWandbSettings | None":
        """Parse the top-level ``wandb:`` block of ``raw``; ``None`` when it is absent or ``enable: false``.

        ``enable`` is the examples' opt-in flag, not a ``wandb.init`` keyword, so it is dropped.
        """
        node = raw.get("wandb", None)
        if node is None:
            return None
        kwargs = _as_dict(node)
        if kwargs.pop("enable", True) is False:
            return None
        return cls(init_kwargs=cast(WandbInitKwargs, kwargs), run_config=raw.to_dict())


@dataclass(frozen=True)
class DraftCheckpointDefaults:
    """Runtime values the draft recipes derive for the checkpointer; the YAML ``checkpoint:`` block overrides them.

    Attributes:
        checkpoint_dir: Directory the checkpoints go to.
        model_repo_id: Repo id or path of the target the draft belongs to.
        model_cache_dir: Hugging Face hub cache directory.
        save_consolidated: Whether to export a consolidated HF checkpoint (``False`` for LoRA drafts).
        is_peft: Whether the draft is trained with LoRA.
        model_state_dict_keys: State-dict keys of the draft, used to diff the consolidated export.
    """

    checkpoint_dir: str
    model_repo_id: str
    model_cache_dir: str
    save_consolidated: bool
    is_peft: bool
    model_state_dict_keys: list[str]

    def resolve(self, node: "ConfigNode | None") -> "CheckpointingConfig":
        """Build the :class:`CheckpointingConfig`: these defaults, then the user's block over them.

        ``restore_from`` is read separately at load time, so it is not a config field. A key that
        ``CheckpointingConfig`` does not have raises ``TypeError``. A ``model_state_dict_keys: null`` in
        the block falls back to the draft's keys.
        """
        from nemo_automodel.components.checkpoint.config import CheckpointingConfig

        kwargs = {
            "enabled": True,
            "checkpoint_dir": self.checkpoint_dir,
            "model_save_format": "safetensors",
            "model_repo_id": self.model_repo_id,
            "model_cache_dir": self.model_cache_dir,
            "save_consolidated": self.save_consolidated,
            "is_peft": self.is_peft,
            "model_state_dict_keys": self.model_state_dict_keys,
        }
        if node is not None:
            user = _as_dict(node)
            user.pop("restore_from", None)
            kwargs.update(user)
        if kwargs["model_state_dict_keys"] is None:
            kwargs["model_state_dict_keys"] = self.model_state_dict_keys
        return CheckpointingConfig(**kwargs)


OptimizerOption: TypeAlias = (
    float | int | bool | str | torch.dtype | list[float] | tuple[float, ...] | list[dict[str, str | float]] | None
)

# Optimizer options YAML writes as dtype names (``torch.float32``); the factory route needs real dtypes.
_OPTIMIZER_DTYPE_KEYS = ("master_weight_dtype", "exp_avg_dtype", "exp_avg_sq_dtype")


@dataclass(frozen=True)
class DraftOptimizerSettings:
    """Typed ``optimizer:`` block of the speculative-decoding recipes.

    The draft recipes keep the LR-schedule keys in the same block as the optimizer, so the block is split
    here: ``optimizer`` owns construction, and the schedule values go to the recipe's warmup + cosine
    schedule.

    Attributes:
        optimizer: The constructed optimizer config; build it with ``.build(model, device_mesh=...)``.
        peak_lr: The block's ``lr``, the peak of the schedule.
        warmup_ratio: Fraction of the optimizer steps used for LR warmup.
        min_lr_ratio: Final LR as a fraction of ``peak_lr``.
    """

    optimizer: "OptimizerConfig"
    peak_lr: float
    warmup_ratio: float
    min_lr_ratio: float

    @classmethod
    def from_config(cls, node: "ConfigNode") -> "DraftOptimizerSettings":
        """Parse an ``optimizer:`` block without modifying it.

        The target and its options are resolved here: an ``OptimizerConfig`` subclass or a Dion class
        is constructed from the options, and any other optimizer callable (``torch.optim.*``,
        Transformer Engine ``FusedAdam``) becomes an ``OptimizerFromFactoryConfig`` that holds the
        class itself and its options, with dtype names already turned into dtypes.

        Without a ``_target_`` the optimizer is ``torch.optim.AdamW`` with ``betas=(0.9, 0.95)`` and
        ``weight_decay=0.0`` unless the block sets them; with one, no AdamW defaults are added.

        ``param_group_overrides`` is a no-op when empty. The draft recipes schedule with a warmup + cosine
        ``LambdaLR``, which does not apply ``lr_mult`` / ``wd_mult``; only the Dion-family configs bake the
        multipliers into the group's LR and weight decay, so a non-empty list with any other optimizer
        raises ``ValueError``.
        """
        from nemo_automodel.components.optim.optimizer import (
            Dion2Config,
            DionConfig,
            MuonConfig,
            MuownConfig,
            NorMuonConfig,
            OptimizerConfig,
            OptimizerFromFactoryConfig,
            dion_config_class,
        )
        from nemo_automodel.shared.utils import dtype_from_str

        options = _as_dict(node)
        target = options.pop("_target_", None)
        warmup_ratio = float(options.pop("warmup_ratio", 0.05))
        min_lr_ratio = float(options.pop("min_lr_ratio", 0.1))
        options["lr"] = float(options["lr"])
        overrides = options.get("param_group_overrides")
        if not overrides:
            options.pop("param_group_overrides", None)
        if target is None:
            target = torch.optim.AdamW
            options.setdefault("betas", (0.9, 0.95))
            options.setdefault("weight_decay", 0.0)

        if isinstance(target, type) and issubclass(target, OptimizerConfig):
            optimizer = target(**options)
        elif (dion_config := dion_config_class(target)) is not None:
            optimizer = dion_config(**options)
        else:
            for key in _OPTIMIZER_DTYPE_KEYS:
                if isinstance(options.get(key), str):
                    options[key] = dtype_from_str(options[key])
            optimizer = OptimizerFromFactoryConfig(factory=target, kwargs=options)

        if overrides and not isinstance(optimizer, (DionConfig, Dion2Config, MuonConfig, MuownConfig, NorMuonConfig)):
            raise ValueError(
                "optimizer.param_group_overrides is not supported by the speculative-decoding recipes with this "
                "optimizer: their warmup + cosine LambdaLR does not apply lr_mult / wd_mult (only the Dion-family "
                "optimizers bake the multipliers into the group's LR and weight decay)."
            )
        return cls(
            optimizer=optimizer,
            peak_lr=options["lr"],
            warmup_ratio=warmup_ratio,
            min_lr_ratio=min_lr_ratio,
        )


class RecipeConfig:
    """Typed view over the YAML config consumed by recipes.

    ``wandb``, ``trackio``, ``mlflow``, ``step_scheduler``, ``lr_scheduler``, ``optimizer``,
    ``loss_fn``, ``domain_mixture``, ``benchmark_summary``, ``moe_metrics`` and ``checkpoint`` are exposed as typed objects
    (``optimizer`` is an
    :class:`~nemo_automodel.components.optim.optimizer.OptimizerConfig`,
    ``checkpoint`` a
    :class:`~nemo_automodel.components.checkpoint.config.CheckpointingConfig`);
    all other attributes delegate to the underlying ``ConfigNode``.
    """

    def __init__(self, raw: "ConfigNode"):
        self._raw = raw
        if "mfu" in raw:
            warnings.warn(
                "The YAML mfu section is deprecated and ignored. MFU uses the detected device and training precision.",
                FutureWarning,
                stacklevel=2,
            )

    @cached_property
    def freeze_config(self) -> FreezeConfig | None:
        """Return the validated parameter-freezing policy from the YAML boundary."""
        from nemo_automodel.components.utils.model_utils import parse_freeze_config

        node = self._raw.get("freeze_config", None)
        return parse_freeze_config(_as_dict(node)) if node is not None else None

    @cached_property
    def wandb(self) -> WandbConfig | None:
        node = self._raw.get("wandb", None)
        return WandbConfig.from_kwargs(**_section_kwargs(node)) if node else None

    @cached_property
    def trackio(self) -> TrackioConfig | None:
        node = self._raw.get("trackio", None)
        return TrackioConfig.from_kwargs(**_section_kwargs(node)) if node else None

    @cached_property
    def mlflow(self) -> MLflowConfig | None:
        node = self._raw.get("mlflow", None)
        return MLflowConfig(**_section_kwargs(node)) if node else None

    @cached_property
    def comet(self) -> CometConfig | None:
        node = self._raw.get("comet", None)
        return CometConfig(**_section_kwargs(node)) if node else None

    @cached_property
    def step_scheduler(self) -> StepSchedulerConfig:
        node = self._raw.get("step_scheduler", None)
        if node is None:
            return StepSchedulerConfig()
        kwargs = {k: v for k, v in _section_kwargs(node).items() if k not in _STEP_SCHEDULER_RUNTIME_KEYS}
        return StepSchedulerConfig(**kwargs)

    @cached_property
    def lr_scheduler(self) -> LRSchedulerConfig | None:
        node = self._raw.get("lr_scheduler", None)
        return LRSchedulerConfig(**_section_kwargs(node)) if node else None

    def _optimizer_config(self, section: str) -> "OptimizerConfig" | None:
        """Resolve one optimizer section through the shared typed boundary."""
        from nemo_automodel.components.optim.optimizer import build_optimizer_config

        node = self._raw.get(section, None)
        if node is None:
            return None
        factory, kwargs = _callable_and_kwargs(node)
        return build_optimizer_config(factory, kwargs)

    @cached_property
    def optimizer(self) -> "OptimizerConfig" | None:
        """Return the primary model's configured optimizer policy."""
        return self._optimizer_config("optimizer")

    @cached_property
    def head_optimizer(self) -> "OptimizerConfig" | None:
        """Return the separately configured replicated decision-head optimizer."""
        return self._optimizer_config("head_optimizer")

    @cached_property
    def dataloader(self) -> "DataloaderConfig" | None:
        dataset_node, dataloader_node = self._dataset_and_dataloader_nodes()
        if dataset_node is None:
            return None
        return self._resolve_dataloader(dataset_node, dataloader_node)

    def _dataset_and_dataloader_nodes(
        self,
        *,
        dataset_key: str = "dataset",
        dataloader_key: str = "dataloader",
    ) -> tuple[Any | None, dict[str, Any]]:
        """Return separate dataset and dataloader nodes, accepting the legacy nested dataset form."""
        dataset_node = self._raw.get(dataset_key, None)
        dataloader_node = _as_dict(self._raw.get(dataloader_key, None))
        nested_dataset_node = dataloader_node.pop("dataset", None)
        if nested_dataset_node is not None:
            warnings.warn(
                f"`{dataloader_key}.dataset` is deprecated; move it to the top-level `{dataset_key}` field.",
                FutureWarning,
                stacklevel=3,
            )
            if dataset_node is None:
                dataset_node = nested_dataset_node
        return dataset_node, dataloader_node

    def _packing_config(self):
        """Resolve the recipe's optional sequence-packing strategy config."""
        from nemo_automodel.components.datasets.loader import make_packing_config

        ps = _as_dict(self._raw.get("packed_sequence", None))
        if ps.get("packed_sequence_size", 0) > 0:
            return make_packing_config(ps.pop("packing_strategy", "thd"), ps)
        return None

    def _resolve_dataloader(self, dataset_node: Any, dataloader_node: Any) -> "DataloaderConfig":
        """Resolve YAML dataset/loader blocks into one typed dataloader config."""
        from torch.utils.data import DataLoader
        from torchdata.stateful_dataloader import StatefulDataLoader

        from nemo_automodel.components.datasets.llm.megatron.sampler import MegatronSamplerConfig
        from nemo_automodel.components.datasets.loader import (
            DataloaderConfig,
            DatasetBuildSchedule,
            ScheduledDatasetConfig,
            StreamDatasetConfig,
            make_collate_fn,
            make_dataset_config,
        )
        from nemo_automodel.components.datasets.mockable import MockableDatasetConfig

        target, dataset_kwargs = _callable_and_kwargs(dataset_node)
        dataset_kwargs.pop("tokenizer", None)
        dataset_config = make_dataset_config(target, dataset_kwargs)
        # Domain mixtures need real dataset IDs; other benchmark datasets mock unless explicitly configured.
        if (
            self._is_benchmark_run
            and self._raw.get("domain_mixture", None) is None
            and "mock" not in dataset_kwargs
            and isinstance(dataset_config, MockableDatasetConfig)
        ):
            dataset_config = replace(dataset_config, mock=True)
        loader_kwargs = _as_dict(dataloader_node)
        loader_target = loader_kwargs.pop("_target_", None)
        supported_loader_targets = {
            "torch.utils.data.DataLoader",
            "torchdata.stateful_dataloader.StatefulDataLoader",
            DataLoader,
            StatefulDataLoader,
        }
        config_class = (
            DataloaderConfig
            if loader_target in supported_loader_targets
            else _loader_config_class(loader_target, DataloaderConfig, dataset_config=dataset_config)
        )
        dataset_config = config_class.adapt_dataset_config(dataset_config)
        # Validate the adapted config too: selecting a stream backend cannot
        # silently replace native packing, even when it was explicitly disabled.
        if isinstance(dataset_config, StreamDatasetConfig) and self._raw.get("packed_sequence", None) is not None:
            raise ValueError("Stream datasets own packing; remove native packed_sequence configuration")
        collate = make_collate_fn(*_target_kwargs(loader_kwargs.pop("collate_fn", None)))

        schedule = DatasetBuildSchedule(
            local_batch_size=self._raw.get("step_scheduler.local_batch_size", 1),
            global_batch_size=self._raw.get("step_scheduler.global_batch_size", 1),
            max_steps=self._raw.get("step_scheduler.max_steps", None),
            val_check_interval=self._raw.get("step_scheduler.val_every_steps", None),
        )
        dataloader_type = loader_kwargs.pop("dataloader_type", None)
        batch_sampler_config = None
        if isinstance(dataset_config, ScheduledDatasetConfig):
            if dataloader_type not in (None, "single", "cyclic"):
                raise ValueError(
                    f"Unsupported Megatron dataloader_type {dataloader_type!r}; expected 'single' or 'cyclic'"
                )
            batch_sampler_config = MegatronSamplerConfig(
                micro_batch_size=schedule.local_batch_size,
                global_batch_size=schedule.global_batch_size,
                dataloader_type=dataloader_type or "single",
            )
        elif dataloader_type is not None:
            raise ValueError("dataloader_type is only supported by Megatron dataset configs")

        config_fields = {
            "shuffle",
            "group_by_length",
            "shuffle_buffer_size",
            "batch_size",
            "num_workers",
            "pin_memory",
            "persistent_workers",
            "prefetch_factor",
            "drop_last",
        }
        unknown = sorted(set(loader_kwargs) - config_fields)
        if unknown:
            raise TypeError(f"Unexpected dataloader config field(s): {', '.join(unknown)}")

        return config_class(
            dataset_config=dataset_config,
            packing=self._packing_config(),
            batch_sampler_config=batch_sampler_config,
            dataset_build_schedule=schedule if isinstance(dataset_config, ScheduledDatasetConfig) else None,
            shuffle=loader_kwargs.pop("shuffle", None),
            group_by_length=loader_kwargs.pop("group_by_length", False),
            shuffle_buffer_size=loader_kwargs.pop("shuffle_buffer_size", 10000),
            batch_size=loader_kwargs.pop("batch_size", schedule.local_batch_size),
            seed=self._raw.get("seed", 42),
            collate_fn=collate,
            num_workers=loader_kwargs.pop("num_workers", 0),
            pin_memory=loader_kwargs.pop("pin_memory", False),
            persistent_workers=loader_kwargs.pop("persistent_workers", False),
            prefetch_factor=loader_kwargs.pop("prefetch_factor", None),
            drop_last=loader_kwargs.pop("drop_last", False),
        )

    @cached_property
    def validation_dataloaders(self) -> dict[str, "DataloaderConfig"]:
        """One :class:`DataloaderConfig` per ``validation_dataset*`` block (mirrors :meth:`dataloader`)."""

        def _name(key: str) -> str:
            key = key.replace("validation_dataset", "")
            if len(key) > 1 and key[0] in ("_", "-", "."):
                key = key[1:]
            return key or "default"

        default_node, val_dl_node = self._dataset_and_dataloader_nodes(
            dataset_key="validation_dataset",
            dataloader_key="validation_dataloader",
        )
        dataset_nodes = {"default": default_node} if default_node is not None else {}
        for key in filter(lambda k: k.startswith("validation_dataset"), self._raw.to_dict().keys()):
            node = self._raw.get(key, None)
            if node is None:
                continue
            dataset_nodes[_name(key)] = node
        return {name: self._resolve_dataloader(node, val_dl_node) for name, node in dataset_nodes.items()}

    @staticmethod
    def _resolve_vlm_processor(node: Any) -> "VlmProcessorConfig":
        """Resolve an optional processor section into its typed component config."""
        from nemo_automodel.components.datasets.vlm.loader import VlmProcessorConfig, VlmVideoProcessorConfig

        if node is None:
            return VlmProcessorConfig()
        kwargs = _as_dict(node)
        video_processor_node = kwargs.pop("video_processor", None)
        video_processor = None
        if video_processor_node is not None:
            video_factory, video_kwargs = _callable_and_kwargs(video_processor_node)
            if not callable(video_factory):
                raise TypeError(f"VLM video processor _target_ must resolve to a callable, got {video_factory!r}")
            video_processor = VlmVideoProcessorConfig(factory=video_factory, kwargs=video_kwargs)

        target = kwargs.pop("_target_", None)
        if target is None:
            return VlmProcessorConfig(kwargs=kwargs, video_processor=video_processor)
        if not callable(target):
            raise TypeError(f"VLM processor _target_ must resolve to a callable, got {target!r}")
        return VlmProcessorConfig(factory=target, kwargs=kwargs, video_processor=video_processor)

    @classmethod
    def resolve_vlm_dataloader(
        cls,
        dataset_node: Any,
        dataloader_node: Any,
        *,
        processor_node: Any = None,
        packed_sequence_node: Any = None,
    ) -> "VlmDataloaderConfig":
        """Resolve VLM YAML sections into one typed input-pipeline config.

        Args:
            dataset_node: Dataset config node containing its ``_target_`` and declarative fields.
            dataloader_node: StatefulDataLoader config node.
            processor_node: Optional processor factory or AutoProcessor keyword config.
            packed_sequence_node: Optional top-level VLM neat-packing config.

        Returns:
            Typed VLM input-pipeline config ready for runtime ``build`` arguments.
        """
        from torchdata.stateful_dataloader import StatefulDataLoader

        from nemo_automodel.components.datasets.loader import make_dataset_config
        from nemo_automodel.components.datasets.vlm.datasets import PreTokenizedDatasetWrapperConfig
        from nemo_automodel.components.datasets.vlm.loader import VlmCollatorConfig, VlmDataloaderConfig
        from nemo_automodel.components.datasets.vlm.neat_packing_vlm import NeatPackConfig

        target, dataset_kwargs = _callable_and_kwargs(dataset_node)
        # `tokenizer`/`processor` are runtime build args, not declarative dataset fields.
        # Drop them here as the LLM path (`_resolve_dataloader`) does, so a `dataset.tokenizer`
        # block (valid on the LLM path) does not reach the dataset config, which rejects unknown fields.
        dataset_kwargs.pop("tokenizer", None)
        chat_template = dataset_kwargs.pop("chat_template", None)
        legacy_packing = dataset_kwargs.pop("packing", None)
        dataset_pretokenize = dataset_kwargs.pop("pretokenize", None)
        dataset_max_length = dataset_kwargs.get("max_length", None)
        truncate = dataset_kwargs.pop("truncate", dataset_max_length is not None)
        inject_fake_images = dataset_kwargs.pop("inject_fake_images", True)
        dataset_config = make_dataset_config(target, dataset_kwargs)

        packed = _as_dict(packed_sequence_node)
        if packed_sequence_node is not None:
            packing_enabled = packed.get("pack_size", 0) > 0
            packing_node = packed if packing_enabled else None
            pretokenize = packed.get("pretokenize", packing_enabled)
            max_length = packed.get("max_length", dataset_max_length)
        else:
            legacy = _as_dict(legacy_packing)
            packing_enabled = bool(legacy.get("enabled", False))
            packing_node = legacy if packing_enabled else None
            pretokenize = dataset_pretokenize if dataset_pretokenize is not None else dataset_max_length is not None
            max_length = dataset_max_length

        pretokenization = None
        if pretokenize:
            post_tokenize_hook = packing_node.get("post_tokenize_hook_fn", None) if packing_node else None
            if post_tokenize_hook is not None and not callable(post_tokenize_hook):
                raise TypeError("packed_sequence.post_tokenize_hook_fn must resolve to a callable")
            pretokenization = PreTokenizedDatasetWrapperConfig(
                max_length=max_length,
                truncate=truncate,
                inject_fake_images=inject_fake_images,
                post_tokenize_hook=post_tokenize_hook,
            )

        packing = None
        if packing_node is not None:
            packing_fields = {
                "pack_size",
                "drop_long_samples",
                "max_packs",
                "packing_ratio",
                "balance_media_tokens",
                "collate_max_length",
                "attn_implementation",
                "packing_format",
                "enabled",
                "pretokenize",
                "max_length",
                "post_tokenize_hook_fn",
            }
            unknown = sorted(set(packing_node) - packing_fields)
            if unknown:
                raise TypeError(f"Unexpected VLM packing config field(s): {', '.join(unknown)}")
            if packing_node.get("attn_implementation", None) is not None:
                warnings.warn(
                    "packed_sequence.attn_implementation is deprecated and ignored; "
                    "the built model now supplies a structural packing contract",
                    FutureWarning,
                    stacklevel=2,
                )
            packing = NeatPackConfig(
                pack_size=packing_node.get("pack_size", max_length or 2048),
                drop_long_samples=packing_node.get("drop_long_samples", False),
                max_packs=packing_node.get("max_packs", None),
                packing_ratio=packing_node.get("packing_ratio", 1.0),
                balance_media_tokens=packing_node.get("balance_media_tokens", True),
                collate_max_length=packing_node.get("collate_max_length", None),
                packing_format=packing_node.get("packing_format", "neat"),
            )

        loader_kwargs = _as_dict(dataloader_node)
        loader_target = loader_kwargs.pop("_target_", None)
        if loader_target not in (None, "torchdata.stateful_dataloader.StatefulDataLoader", StatefulDataLoader):
            raise ValueError(f"Unsupported VLM dataloader _target_ {loader_target!r}; expected StatefulDataLoader")
        collate_node = loader_kwargs.pop("collate_fn", None)
        collator = None
        if collate_node is not None:
            factory, collate_kwargs = _target_kwargs(collate_node)
            if not callable(factory):
                raise TypeError(f"VLM collate_fn must resolve to a callable, got {factory!r}")
            collator = VlmCollatorConfig(factory=factory, kwargs=collate_kwargs)

        loader_fields = {
            "shuffle",
            "num_workers",
            "pin_memory",
            "persistent_workers",
            "prefetch_factor",
            "drop_last",
        }
        unknown = sorted(set(loader_kwargs) - loader_fields)
        if unknown:
            raise TypeError(f"Unexpected VLM dataloader config field(s): {', '.join(unknown)}")

        return VlmDataloaderConfig(
            dataset_config=dataset_config,
            processor_config=cls._resolve_vlm_processor(processor_node),
            pretokenization=pretokenization,
            packing=packing,
            collator=collator,
            chat_template=chat_template,
            shuffle=loader_kwargs.pop("shuffle", True),
            num_workers=loader_kwargs.pop("num_workers", 0),
            pin_memory=loader_kwargs.pop("pin_memory", False),
            persistent_workers=loader_kwargs.pop("persistent_workers", False),
            prefetch_factor=loader_kwargs.pop("prefetch_factor", None),
            drop_last=loader_kwargs.pop("drop_last", False),
        )

    @cached_property
    def vlm_dataloader(self) -> "VlmDataloaderConfig" | None:
        """Typed VLM training input-pipeline config."""
        dataset_node = self._raw.get("dataset", None)
        if dataset_node is None:
            return None
        return self.resolve_vlm_dataloader(
            dataset_node,
            self._raw.get("dataloader", None),
            processor_node=self._raw.get("processor", None),
            packed_sequence_node=self._raw.get("packed_sequence", None),
        )

    @cached_property
    def vlm_validation_dataloader(self) -> "VlmDataloaderConfig" | None:
        """Typed VLM validation input-pipeline config."""
        dataset_node = self._raw.get("validation_dataset", None)
        if dataset_node is None:
            return None
        return self.resolve_vlm_dataloader(
            dataset_node,
            self._raw.get("validation_dataloader", None),
            processor_node=self._raw.get("processor", None),
        )

    @staticmethod
    def resolve_diffusion_dataloader(
        node: Any, *, default_drop_last: bool | None = None
    ) -> "DiffusionDataloaderConfig":
        """Resolve a diffusion dataloader YAML target to its typed config.

        Args:
            node: Training or validation config node containing a supported dataloader target.
            default_drop_last: Override the loader default when the node omits ``drop_last``.

        Returns:
            Typed dataloader config whose ``build`` accepts runtime rank and batch-size values.
        """
        from nemo_automodel.components.datasets.diffusion.collate_fns import (
            TextToImageDataloaderConfig,
            TextToVideoDataloaderConfig,
        )
        from nemo_automodel.components.datasets.diffusion.meta_files_dataset import MetaFilesDataloaderConfig
        from nemo_automodel.components.datasets.diffusion.mock_dataloader import MockWanDataloaderConfig

        target, kwargs = _callable_and_kwargs(node)
        module = getattr(target, "__module__", None)
        name = getattr(target, "__qualname__", getattr(target, "__name__", None))
        target_path = f"{module}.{name}" if module and name else target
        config_types = {
            "nemo_automodel.components.datasets.diffusion.collate_fns.build_text_to_image_multiresolution_dataloader": (
                TextToImageDataloaderConfig
            ),
            "nemo_automodel.components.datasets.diffusion.collate_fns.build_video_multiresolution_dataloader": (
                TextToVideoDataloaderConfig
            ),
            "nemo_automodel.components.datasets.diffusion.meta_files_dataset.build_dataloader": (
                MetaFilesDataloaderConfig
            ),
            "nemo_automodel.components.datasets.diffusion.mock_dataloader.build_mock_dataloader": (
                MockWanDataloaderConfig
            ),
        }
        config_type = config_types.get(target_path, target)
        if not is_dataclass(config_type) or not hasattr(config_type, "build"):
            raise ValueError(f"Unsupported diffusion dataloader _target_ {target_path!r}")
        valid = {field.name for field in fields(config_type)}
        unknown = sorted(set(kwargs) - valid)
        if unknown:
            raise TypeError(f"Unexpected diffusion dataloader config field(s): {', '.join(unknown)}")
        if default_drop_last is not None and "drop_last" in valid:
            kwargs.setdefault("drop_last", default_drop_last)
        if "base_resolution" in kwargs:
            kwargs["base_resolution"] = tuple(kwargs["base_resolution"])
        return config_type(**kwargs)

    @cached_property
    def diffusion_dataloader(self) -> "DiffusionDataloaderConfig" | None:
        """Typed diffusion dataloader config resolved from ``data.dataloader``."""
        node = self._raw.get("data.dataloader", None)
        return self.resolve_diffusion_dataloader(node) if node is not None else None

    @cached_property
    def diffusion_validation_dataloader(self) -> "DiffusionDataloaderConfig" | None:
        """Typed diffusion validation dataloader config resolved from ``data.validation_dataloader``."""
        node = self._raw.get("data.validation_dataloader", None)
        # Validation retains bucket tails without changing existing training/component defaults.
        return self.resolve_diffusion_dataloader(node, default_drop_last=False) if node is not None else None

    @cached_property
    def bagel_dataloader(self) -> "BagelDataloaderConfig" | None:
        """Typed packed-dataset and dataloader config for BAGEL recipes."""
        from nemo_automodel.components.datasets.multimodal.datasets import BagelDatasetConfig
        from nemo_automodel.components.datasets.multimodal.loader import BagelDataloaderConfig

        dataset_node = self._raw.get("dataset", None)
        if dataset_node is None:
            return None
        dataset_kwargs = _as_dict(dataset_node)
        dataset_target = dataset_kwargs.pop("_target_", None)
        if dataset_target is not None:
            raise ValueError("BAGEL dataset config does not support _target_; use its typed dataset fields")
        valid_dataset_fields = {field.name for field in fields(BagelDatasetConfig)}
        unknown = sorted(set(dataset_kwargs) - valid_dataset_fields)
        if unknown:
            raise TypeError(f"Unexpected BAGEL dataset config field(s): {', '.join(unknown)}")
        dataset_config = BagelDatasetConfig(**dataset_kwargs)

        loader_kwargs = _as_dict(self._raw.get("dataloader", None))
        loader_target = loader_kwargs.pop("_target_", None)
        if loader_target is not None:
            raise ValueError("BAGEL dataloader config does not support _target_; use its typed loader fields")
        valid_loader_fields = {"num_workers", "pin_memory", "prefetch_factor"}
        unknown = sorted(set(loader_kwargs) - valid_loader_fields)
        if unknown:
            raise TypeError(f"Unexpected BAGEL dataloader config field(s): {', '.join(unknown)}")
        return BagelDataloaderConfig(
            dataset_config=dataset_config,
            num_workers=loader_kwargs.pop("num_workers", 1),
            pin_memory=loader_kwargs.pop("pin_memory", True),
            prefetch_factor=loader_kwargs.pop("prefetch_factor", 2),
        )

    @cached_property
    def loss_fn(self) -> "LossConfig" | None:
        from nemo_automodel.components.loss import build_loss_config

        node = self._raw.get("loss_fn", None)
        if node is None:
            return None
        factory, kwargs = _callable_and_kwargs(node)
        return build_loss_config(factory, **kwargs)

    @cached_property
    def mtp(self) -> "MTPLossConfig":
        # MTP loss params are model-driven (scaling_factor comes from the model
        # output / get_mtp_loss_scaling_factor; ignore_index comes from the loss)
        # and are not exposed via YAML. This typed accessor lets recipes build MTP through
        # the typed-config boundary like the other sections.
        # distillation_mode is the one experimental exception: an opt-in YAML
        # `mtp:` block lets a test config select the soft-distillation prototype
        # without touching the model-driven fields.
        from nemo_automodel.components.loss.mtp import MTPLossConfig

        node = self._raw.get("mtp", None)
        distillation_mode = _section_kwargs(node).get("distillation_mode", "hard") if node is not None else "hard"
        return MTPLossConfig(distillation_mode=distillation_mode)

    @cached_property
    def prewarm(self) -> "PrewarmConfig | None":
        from nemo_automodel.components.training.prewarm import PrewarmConfig

        node = self._raw.get("prewarm", None)
        return PrewarmConfig(**_section_kwargs(node)) if node else None

    @cached_property
    def embedding_row_repair(self) -> "EmbeddingRowRepairConfig | None":
        from nemo_automodel.components.training.embedding_row_repair import EmbeddingRowRepairConfig

        node = self._raw.get("embedding_row_repair", None)
        return EmbeddingRowRepairConfig(**_section_kwargs(node)) if node else None

    @cached_property
    def domain_mixture(self) -> "DomainMixtureConfig | None":
        """Resolve the optional named-domain objective configuration."""
        from nemo_automodel.components.training.domain_mixture import DomainMixtureConfig, DomainWeightConfig

        node = self._raw.get("domain_mixture", None)
        if node is None:
            return None
        kwargs = _section_kwargs(node)
        domains = kwargs.pop("domains", None)
        if domains is None:
            raise ValueError("domain_mixture.domains is required")
        return DomainMixtureConfig(
            domains=tuple(DomainWeightConfig(**_as_dict(domain)) for domain in domains),
            **kwargs,
        )

    @cached_property
    def checkpoint(self) -> "CheckpointingConfig":
        from nemo_automodel.components.checkpoint.config import CheckpointingConfig

        node = self._raw.get("checkpoint", None)
        kwargs = _as_dict(node) if node is not None else {}
        kwargs.pop("restore_from", None)  # consumed separately at load time, not a config field
        model = self._raw.get("model", None)
        # Model-derived values; YAML overrides win if explicitly set.
        kwargs |= {
            "model_repo_id": _model_name_from_cfg(model) if model is not None else None,
            "model_cache_dir": self._raw.get("model.cache_dir", None),
            "is_peft": bool(self._raw.get("peft", None)),
        }
        return CheckpointingConfig(**kwargs)

    @property
    def _is_benchmark_run(self) -> bool:
        """Whether ``benchmark: true`` (or ``--benchmark``) runs the recipe as its performance benchmark."""
        return self._raw.get("benchmark") is True

    @cached_property
    def benchmark_summary(self) -> "BenchmarkSummaryConfig | None":
        """The end-of-run summary of a benchmark run, or None for an ordinary run.

        The config parser leaves ``benchmark: true`` in the config of a benchmark run (``--benchmark`` sets the same
        key); a mapping under ``benchmark`` is the deprecated benchmarking recipe's own section. The window and the
        JSON path come from ``ci.perf_testing``, and the batch sizes that the summary reports from ``step_scheduler``.
        """
        from nemo_automodel.components.training.benchmark_summary import BenchmarkSummaryConfig

        if not self._is_benchmark_run:
            return None
        perf_testing = _as_dict(self._raw.get("ci.perf_testing"))
        return BenchmarkSummaryConfig(
            **{key: value for key, value in perf_testing.items() if key in ("warmup_steps", "json_output_path")},
            global_batch_size=self._raw.get("step_scheduler.global_batch_size"),
            local_batch_size=self._raw.get("step_scheduler.local_batch_size"),
        )

    @cached_property
    def moe_metrics(self) -> "MoEMetricsConfig":
        """MoE router metrics, expert-load dumps and routing traces; disabled without a ``moe_metrics`` section."""
        from nemo_automodel.components.moe.router_metrics import (
            MoEMetricsConfig,
            RoutingTraceConfig,
            TokensPerExpertDumpConfig,
        )

        kwargs = _as_dict(self._raw.get("moe_metrics", None))
        if "top_k_experts" in kwargs:
            del kwargs["top_k_experts"]
            warnings.warn(
                "moe_metrics.top_k_experts is deprecated and ignored; detailed steps log every expert's load "
                "as the moe/expert_load heatmap.",
                FutureWarning,
                stacklevel=2,
            )
        families = tuple(kwargs.pop("router_diagnostics", None) or ())
        tokens_per_expert = TokensPerExpertDumpConfig(**_as_dict(kwargs.pop("tokens_per_expert", None)))
        trace_kwargs = _as_dict(kwargs.pop("routing_trace", None))
        if trace_kwargs.get("layers") is not None:
            trace_kwargs["layers"] = tuple(trace_kwargs["layers"])
        return MoEMetricsConfig(
            **kwargs,
            router_diagnostics=families,
            tokens_per_expert=tokens_per_expert,
            routing_trace=RoutingTraceConfig(**trace_kwargs),
        )

    # everything else delegates to the raw ConfigNode
    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._raw, name)

    def __contains__(self, key: object) -> bool:
        return key in self._raw

    def get(self, key: str, default: Any = None) -> Any:
        return self._raw.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        return self._raw.to_dict()

    def to_yaml_dict(self, **kwargs: Any) -> dict[str, Any]:
        if hasattr(self._raw, "to_yaml_dict"):
            return self._raw.to_yaml_dict(**kwargs)
        return self.to_dict()
