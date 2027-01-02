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

"""Typed, data-parallel-aware dataloader construction.

- :class:`ParallelAwareDataloader` is a stateful, data-parallel-aware ``DataLoader``: it shards an
  ``IterableDataset`` (or attaches a distributed / length-grouped sampler to a map-style dataset)
  for ``(dp_rank, dp_world_size)`` and inherits ``StatefulDataLoader`` for per-rank checkpoint resume.
- :class:`DataloaderConfig` owns dataset, sampler, packing, and dataloader construction. Runtime-only objects
  such as tokenizers and the rank-ordering context are explicit :meth:`DataloaderConfig.build` arguments.
"""

from __future__ import annotations

import inspect
import logging
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sized
from contextlib import AbstractContextManager, nullcontext
from copy import copy
from dataclasses import dataclass, field, fields, is_dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Protocol, TypedDict, TypeVar, cast, runtime_checkable

from torch.utils.data import Dataset, IterableDataset
from torch.utils.data.sampler import Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

from nemo_automodel.components.datasets.packing import (
    DEFAULT_PACKED_SEQUENCE_CONTRACT,
    BatchOutputFormat,
    PackedSequenceContract,
    resolve_packing_contract,
)
from nemo_automodel.shared.rng import ScopedRNG

if TYPE_CHECKING:
    from datasets import Dataset as HFDataset
    from datasets import DatasetDict
    from transformers import PreTrainedTokenizerBase, ProcessorMixin

    from nemo_automodel.components.datasets.llm.packed_cache import TokenizedSamples
    from nemo_automodel.components.datasets.vlm.loader import VlmDataloaderConfig

logger = logging.getLogger(__name__)


def close_dataloader(dataloader: object) -> None:
    """Release resources through a loader's public close method, when provided.

    Native PyTorch loaders retain their existing iterator-owned worker lifecycle.
    Stateful stream loaders can release resources without changing checkpoint routing.
    """
    close = getattr(dataloader, "close", None)
    if callable(close):
        close()


CollateFn = Callable[[list[object]], object]


class PlainDatasetConfig(Protocol):
    """Dataset config whose build contract has no runtime dependencies."""

    def build(self) -> object:
        """Build the configured dataset."""


@dataclass(frozen=True)
class DatasetBuildSchedule:
    """Training schedule values required while materializing schedule-aware datasets."""

    local_batch_size: int
    global_batch_size: int
    max_steps: int | None
    val_check_interval: int | None


@runtime_checkable
class TokenizerDatasetConfig(Protocol):
    """Dataset config whose build contract accepts a runtime tokenizer or processor."""

    accepts_tokenizer: bool

    def build(self, *, tokenizer: "PreTrainedTokenizerBase | ProcessorMixin | None") -> object:
        """Build the configured dataset with a runtime tokenizer or processor."""


@runtime_checkable
class ScheduledDatasetConfig(TokenizerDatasetConfig, Protocol):
    """Dataset config that additionally consumes the recipe training schedule."""

    requires_training_schedule: bool

    def build(
        self,
        *,
        tokenizer: "PreTrainedTokenizerBase | ProcessorMixin | None",
        training_schedule: DatasetBuildSchedule,
    ) -> object:
        """Build the configured dataset with tokenizer and schedule dependencies."""


@runtime_checkable
class AllRanksDatasetConfig(Protocol):
    """Dataset config whose build implementation performs collectives across all ranks."""

    builds_on_all_ranks: bool


class BatchSamplerConfig(Protocol):
    """Typed construction contract for a dataset-specific batch sampler."""

    def build(self, *, dataset_len: int, rank: int, world_size: int) -> Sampler[list[int]]:
        """Build a per-rank batch sampler for a materialized dataset."""


@dataclass(frozen=True, kw_only=True)
class StreamBuildContext:
    """Runtime values shared by complete text and image stream builders.

    The explicit seed is identical on TP/PP peers. It is independent of the
    rank-adjusted ScopedRNG protecting incidental construction randomness.
    """

    seed: int
    batch_size: int
    dp_rank: int
    dp_world_size: int
    cp_size: int = 1
    packing_contract: PackedSequenceContract = DEFAULT_PACKED_SEQUENCE_CONTRACT
    training_schedule: DatasetBuildSchedule | None = None
    domain_mixture: object | None = None
    is_training: bool = True
    ignore_index: int = -100


@dataclass(frozen=True, kw_only=True)
class TextStreamBuildContext(StreamBuildContext):
    """Resolved tokenizer for a text stream; never stored on its config."""

    tokenizer: PreTrainedTokenizerBase | ProcessorMixin | None
    supports_seq_lens: bool = True


_StreamContext = TypeVar("_StreamContext", bound=StreamBuildContext)
_StreamResult = TypeVar("_StreamResult")


class StreamDatasetConfig(Generic[_StreamContext, _StreamResult], ABC):
    """Dataset config constructing a complete loader instead of individual samples.

    Common loader configs delegate before native sampling, packing or collation.
    Capabilities are available before construction so recipes can prepare models.
    Text and image contexts describe their distinct runtime dependencies.
    """

    builds_on_all_ranks: ClassVar[bool] = True
    is_packed: ClassVar[bool] = False
    output_format: BatchOutputFormat = "batched"

    @property
    def dataloader_config_type(self) -> type[DataloaderConfig] | type[VlmDataloaderConfig] | None:
        """Compatible loader config when YAML omits ``dataloader._target_``.

        ``None`` retains the recipe's native default. A stream that requires a
        specialized loader config can declare it without coupling recipes to
        its implementation.
        """
        return None

    @property
    def packed_sequence_length(self) -> int:
        """Explicit packed input limit, or zero when no limit is configured."""
        return 0

    @abstractmethod
    def build(self, *, context: _StreamContext) -> _StreamResult:
        """Construct a complete stream from declarative fields and runtime inputs."""


DatasetConfig = (
    PlainDatasetConfig
    | TokenizerDatasetConfig
    | ScheduledDatasetConfig
    | StreamDatasetConfig[TextStreamBuildContext, Iterable[object]]
)


def _set_spawn_start_method() -> None:
    """Set the multiprocessing start method to ``spawn`` if not already set."""
    try:
        import torch.multiprocessing as mp

        if mp.get_start_method(allow_none=True) is None:
            mp.set_start_method("spawn", force=True)
    except RuntimeError as exc:
        logger.debug("Multiprocessing start method is already fixed: %s", exc)


def _shard_iterable_dataset(dataset: Any, *, dp_rank: int, dp_world_size: int) -> Any:
    """Shard an ``IterableDataset`` across data-parallel ranks for unique samples.

    Calls the dataset's own ``shard`` or HuggingFace ``split_dataset_by_node``.
    """
    if callable(getattr(dataset, "shard", None)):
        dataset = dataset.shard(dp_world_size, dp_rank)
        logger.info(f"Sharded IterableDataset via dataset.shard: world_size={dp_world_size}, rank={dp_rank}")
    elif hasattr(dataset, "dataset"):
        from datasets.distributed import split_dataset_by_node

        dataset = copy(dataset)
        dataset.dataset = split_dataset_by_node(dataset.dataset, world_size=dp_world_size, rank=dp_rank)
        logger.info(f"Sharded dataset via split_dataset_by_node: world_size={dp_world_size}")
    else:
        logger.warning("IterableDataset does not support sharding; Data may be duplicated across ranks.")
    return dataset


@dataclass
class PackingConfig:
    """Base config for sequence packing; ``None`` (no config) means no packing.

    Subclasses (:class:`ThdPackingConfig` / :class:`NeatPackingConfig`) pick the packing strategy, and
    ``output_format`` picks the batch layout their packs are collated to. :meth:`build` returns
    ``(dataset, collate_fn)`` — the packed dataset and the packing-specific collater. Construction-time
    knobs are the fields; runtime / model-derived values (``split`` / ``seed`` / ``supports_seq_lens`` /
    ``pad_token_id`` / ``cp_size`` / ``packing_contract``) are :meth:`build` args.
    """

    packed_sequence_size: int
    max_packs: int | None = None
    prepacked: bool = False
    """Whether the dataset already contains packed samples and must not be repacked."""
    num_proc: int | None = None
    """Processes that tokenize an indexable dataset before packing; 1 tokenizes serially.

    Unset, :meth:`DataloaderConfig.build` uses two per local GPU, and a direct :meth:`build` uses 1.
    """
    cache_dir: str | None = field(default=None, kw_only=True)
    """Directory that keeps packed datasets for later runs; unset packs on every run.

    Entries are keyed by the packing settings, sampled tokenized samples and the dataset code. A direct
    :meth:`build` keeps them in this directory, so give each dataset configuration its own.
    :meth:`DataloaderConfig.build` does that with a subdirectory per configuration, and packs inside its
    rank-ordering build context: the first rank publishes an entry that the waiting ranks load memory-mapped.
    Caching needs a map-style dataset; a streaming one raises ``TypeError``. THD with ``max_packs`` bypasses the cache.
    """
    output_format: BatchOutputFormat = field(default="batched", kw_only=True)
    """Batch layout of the packs: ``thd`` (``seq_lens`` per pack) or ``batched`` (per-token document IDs).

    Either strategy emits either layout; unset, THD packs are emitted as ``thd`` and NEAT packs as ``batched``.
    ``thd`` requires a model whose forward accepts ``seq_lens``.
    """

    def __post_init__(self) -> None:
        """Reject an output format that no collater emits, or one set for data that is not packed here."""
        if self.output_format not in ("batched", "thd"):
            raise ValueError("output_format must be batched or thd")
        if self.prepacked and self.output_format != type(self).output_format:
            raise ValueError("output_format does not apply to prepacked data: its rows are collated by collate_fn")

    @property
    def _effective_cache_dir(self) -> str | None:
        """Directory used to cache the packs, if this strategy can cache them."""
        return self.cache_dir

    @property
    def _num_proc(self) -> int:
        """``num_proc``, with an unset value read as 1 (serial)."""
        return 1 if self.num_proc is None else self.num_proc

    def _can_tokenize_in_parallel(self, dataset: object) -> bool:
        """Whether ``num_proc`` worker processes can tokenize ``dataset``: they index it, so it must be map-style."""
        return self._num_proc > 1 and isinstance(dataset, Dataset) and not isinstance(dataset, IterableDataset)

    def _load_or_pack(
        self,
        dataset: object,
        pack: Callable[[], HFDataset],
        build_args: Mapping[str, str | int | bool | list[str] | None],
        *,
        split: str | list[str] | None,
    ) -> HFDataset:
        """Return ``pack()``, reusing the packed dataset saved under ``cache_dir`` for the same inputs when set.

        The key covers this config and ``build_args``. It leaves out ``num_proc``, ``cache_dir`` and
        ``output_format``, which do not change the packs.

        Args:
            dataset: The map-style dataset that ``pack`` packs, after any shuffle; its sampled rows key the entry.
            pack: Packs ``dataset``.
            build_args: The :meth:`build` arguments that reach the packer.
            split: The split used by the packer, when the dataset contains named splits.

        Returns:
            The packed dataset.
        """
        cache_dir = self._effective_cache_dir
        if cache_dir is None:
            return pack()
        from nemo_automodel.components.datasets.llm.packed_cache import load_or_pack, packed_dataset_key

        keyed = replace(self, num_proc=None, cache_dir=None, output_format="batched")
        settings = {"packing": repr(keyed), "split": split, **build_args}
        samples = cast("TokenizedSamples | DatasetDict", dataset)
        return load_or_pack(cache_dir, packed_dataset_key(samples, settings, split=split), pack)

    def _pretokenize(self, dataset: object) -> object:
        """Materialize lazy tokenization in parallel when packing can consume the full dataset."""
        can_pretokenize = self._can_tokenize_in_parallel(dataset) and self.max_packs is None
        if can_pretokenize:
            from nemo_automodel.components.datasets.llm.packed_sequence import tokenize_dataset_parallel

            logger.info("Pre-tokenizing dataset with num_proc=%s before packing", self._num_proc)
            return tokenize_dataset_parallel(dataset, num_proc=self._num_proc)
        if self._num_proc > 1:
            logger.info(
                "num_proc=%s set but skipping parallel pre-tokenization: it requires an indexable "
                "map-style dataset and an unset max_packs; falling back to serial packing.",
                self.num_proc,
            )
        return dataset

    def build(
        self,
        dataset: object,
        *,
        split: str | list[str] | None = None,
        seed: int = 42,
        supports_seq_lens: bool = True,
        pad_token_id: int = 0,
        cp_size: int = 1,
        attn_implementation: str | None = None,
        packing_contract: PackedSequenceContract = DEFAULT_PACKED_SEQUENCE_CONTRACT,
    ) -> tuple[object, CollateFn | None]:
        """Pack ``dataset`` and return ``(dataset, collate_fn)``."""
        raise NotImplementedError


@dataclass
class ThdPackingConfig(PackingConfig):
    """THD packing: documents concatenated in order, with their lengths kept for each pack.

    ``output_format: thd`` (the default) pairs with ``packed_sequence_thd_collater`` and
    ``output_format: batched`` with ``thd_packs_batched_collater``.
    """

    pad_to_multiple_of: int = 1
    """Align each document's physical span, counting padding within the pack budget."""
    output_format: BatchOutputFormat = field(default="thd", kw_only=True)

    @property
    def _effective_cache_dir(self) -> str | None:
        """Bypass the cache when THD can stop before reading the full dataset."""
        return self.cache_dir if self.max_packs is None else None

    def build(
        self,
        dataset: object,
        *,
        split: str | list[str] | None = None,
        seed: int = 42,
        supports_seq_lens: bool = True,
        pad_token_id: int = 0,
        cp_size: int = 1,
        attn_implementation: str | None = None,
        packing_contract: PackedSequenceContract = DEFAULT_PACKED_SEQUENCE_CONTRACT,
    ) -> tuple[object, CollateFn | None]:
        """Pack with THD; the THD output format rejects models that cannot consume sequence lengths."""
        packing_contract = resolve_packing_contract(packing_contract, attn_implementation)
        if self.output_format == "thd" and not supports_seq_lens:
            raise ValueError("THD packing requires a model that consumes seq_lens; choose a supported input format")
        from nemo_automodel.components.datasets.llm.packed_sequence import pack_dataset
        from nemo_automodel.components.datasets.utils import packed_sequence_thd_collater, thd_packs_batched_collater

        logger.info(f"THD-packing dataset with size: {self.packed_sequence_size}")
        if hasattr(dataset, "shuffle"):
            dataset = dataset.shuffle(seed)
        packed = self._load_or_pack(
            dataset,
            lambda: pack_dataset(
                self._pretokenize(dataset),
                split=split,
                packed_sequence_size=self.packed_sequence_size,
                pad_to_multiple_of=self.pad_to_multiple_of,
                max_packs=self.max_packs,
                padding_idx=pad_token_id,
                cp_size=cp_size,
            ),
            {"seed": seed, "pad_token_id": pad_token_id, "cp_size": cp_size},
            split=split,
        )
        if self.output_format == "batched":
            return packed, partial(thd_packs_batched_collater, packing=packing_contract)
        return packed, packed_sequence_thd_collater


@dataclass
class NeatPackingConfig(PackingConfig):
    """NEAT (bin-packed) packing.

    ``output_format: batched`` (the default) pairs with ``neat_packed_collater`` and ``output_format: thd``
    with ``neat_packs_thd_collater``. NEAT does not align documents for context parallelism, so the THD
    format is rejected with a packing ``cp_size`` above one.
    """

    drop_long_samples: bool = True

    def build(
        self,
        dataset: object,
        *,
        split: str | list[str] | None = None,
        seed: int = 42,
        supports_seq_lens: bool = True,
        pad_token_id: int = 0,
        cp_size: int = 1,
        attn_implementation: str | None = None,
        packing_contract: PackedSequenceContract = DEFAULT_PACKED_SEQUENCE_CONTRACT,
    ) -> tuple[object, CollateFn]:
        """Pack with NEAT; the THD output format rejects models that cannot consume sequence lengths."""
        packing_contract = resolve_packing_contract(packing_contract, attn_implementation)
        if self.output_format == "thd" and not supports_seq_lens:
            raise ValueError("THD packing requires a model that consumes seq_lens; choose a supported input format")
        if self.output_format == "thd" and cp_size > 1:
            raise ValueError(
                "NEAT packs are not aligned for context parallelism; with cp_size > 1 the THD output format "
                "needs packing_strategy: thd"
            )
        from nemo_automodel.components.datasets.llm.neat_packing import neat_pack_dataset
        from nemo_automodel.components.datasets.utils import neat_packed_collater, neat_packs_thd_collater

        logger.info(f"NEAT-packing dataset with size: {self.packed_sequence_size}")
        if hasattr(dataset, "shuffle"):
            dataset = dataset.shuffle(seed)
        num_proc = self._num_proc if self._can_tokenize_in_parallel(dataset) else 1
        if num_proc < self._num_proc:
            logger.info(
                "num_proc=%s set but the dataset is not an indexable map-style dataset; tokenizing it serially.",
                self._num_proc,
            )
        elif num_proc > 1:
            logger.info("Tokenizing dataset with num_proc=%s before packing", num_proc)
        packed = self._load_or_pack(
            dataset,
            lambda: neat_pack_dataset(
                dataset,
                split=split,
                pack_size=self.packed_sequence_size,
                max_packs=self.max_packs,
                padding_idx=pad_token_id,
                drop_long_samples=self.drop_long_samples,
                num_proc=num_proc,
            ),
            {"seed": seed, "pad_token_id": pad_token_id},
            split=split,
        )
        if self.output_format == "thd":
            return packed, neat_packs_thd_collater
        return packed, partial(neat_packed_collater, packing=packing_contract)


_PACKING_CONFIGS: dict[str, type[PackingConfig]] = {
    "thd": ThdPackingConfig,
    "neat": NeatPackingConfig,
}
_LEGACY_PACKING_FIELDS = {"split_across_pack"}


def _resolve_target(target: Any, registry: dict[str, Any]) -> Any:
    """Resolve ``target`` via ``registry``, a dotted import path, or pass it through unchanged.

    ``target`` may be a key in ``registry`` (whose value is the object itself or a dotted path to it), a
    dotted import path (``"pkg.mod.attr"``), or an already-resolved object (returned as-is). This backs the
    ``make_*`` resolvers below so packing configs, collate fns and sampler factories share one lookup.
    """
    if not isinstance(target, str):
        return target
    entry = registry.get(target, target)
    if not isinstance(entry, str):
        return entry
    if "." not in entry:
        raise ValueError(f"Unknown target {target!r}; expected one of {sorted(registry)} or a dotted path")
    import importlib

    module_path, _, attr = entry.rpartition(".")
    return getattr(importlib.import_module(module_path), attr)


def make_packing_config(target: str | None, kwargs: dict[str, object] | None = None) -> PackingConfig | None:
    """Resolve a packing-config ``target`` and construct it from ``kwargs`` (``target=None`` → no packing).

    ``target`` is either a built-in strategy key (``"thd"`` / ``"neat"``) or a dotted import path to
    a :class:`PackingConfig` subclass (e.g. ``"my_pkg.MyPackingConfig"``). Strategy-specific fields from the
    union-shaped ``packed_sequence`` YAML block are accepted and filtered for the selected strategy; unknown
    fields are rejected instead of silently disappearing.
    """
    if not target:
        return None
    cls = _resolve_target(target, _PACKING_CONFIGS)
    kwargs = kwargs or {}
    valid = {f.name for f in fields(cls)}
    union_fields = {f.name for config_cls in _PACKING_CONFIGS.values() for f in fields(config_cls)}
    unknown = sorted(set(kwargs) - valid - union_fields - _LEGACY_PACKING_FIELDS)
    if unknown:
        raise TypeError(f"{cls.__name__} got unexpected packing config field(s): {', '.join(unknown)}")
    legacy = sorted(set(kwargs) & _LEGACY_PACKING_FIELDS)
    if legacy:
        warnings.warn(
            f"Packing config field(s) {', '.join(legacy)} are no longer supported and have no effect",
            FutureWarning,
            stacklevel=2,
        )
    return cls(**{k: v for k, v in kwargs.items() if k in valid})


_COLLATE_FNS: dict[str, str] = {
    "default": "nemo_automodel.components.datasets.utils.default_collater",
}


@dataclass
class CollatorConfig:
    """Construction-time configuration for a tokenizer-aware collator class."""

    factory: Callable[..., CollateFn]
    kwargs: dict[str, object] = field(default_factory=dict)

    def build(self, *, tokenizer: "PreTrainedTokenizerBase | ProcessorMixin") -> CollateFn:
        """Instantiate the collator once with its runtime tokenizer or processor.

        Args:
            tokenizer: Runtime tokenizer or multimodal processor used by the collator.

        Returns:
            Callable collator passed to the dataloader.
        """
        collator = self.factory(tokenizer=tokenizer, **self.kwargs)
        if not callable(collator):
            raise TypeError(f"Collator factory {self.factory!r} returned non-callable {type(collator).__name__}")
        return collator


def make_collate_fn(target: object, kwargs: dict[str, object] | None = None) -> CollateFn | CollatorConfig | None:
    """Resolve a collate target into a batch callable or tokenizer-aware config.

    ``target`` is a built-in collator key (for example ``"default"``), a dotted import path, or an already
    resolved callable. Collator classes become :class:`CollatorConfig` so :meth:`DataloaderConfig.build`
    instantiates them once with the runtime tokenizer. Function kwargs remain partial-bound per batch.
    """
    if target is None:
        return None
    fn = _resolve_target(target, _COLLATE_FNS)
    if inspect.isclass(fn):
        return CollatorConfig(factory=fn, kwargs=kwargs or {})
    return partial(fn, **kwargs) if kwargs else fn


@dataclass
class _LegacyDatasetConfig:
    """Fallback shim for a dataset ``_target_`` that has no typed ``<Name>Config``.

    :func:`make_dataset_config` maps known datasets onto their typed config; the few
    targets with no config yet (a handful of VLM ``make_*`` factories) land here instead. Wraps the target so
    it satisfies the typed dataset build contract. Config resolution records whether the external target accepts
    a tokenizer, and :meth:`build` forwards only that explicit runtime dependency.

    For an importable factory, the repr includes its import path instead of its process-local address. Otherwise,
    it includes the factory's own repr when the packing cache needs to name the dataset directory.
    """

    target: str | Callable[..., object]
    factory: Callable[..., object] = field(repr=False)
    kwargs: dict[str, object]
    accepts_tokenizer: bool = False

    def build(self, *, tokenizer: "PreTrainedTokenizerBase | ProcessorMixin | None" = None) -> object:
        """Call the wrapped dataset target with its declared YAML arguments.

        Args:
            tokenizer: Runtime tokenizer or processor. It is forwarded only when the target explicitly declares
                a ``tokenizer`` parameter; that compatibility decision is recorded once at config resolution.

        Returns:
            Dataset object returned by the configured target.
        """
        kwargs = dict(self.kwargs)
        if self.accepts_tokenizer:
            kwargs["tokenizer"] = tokenizer
        return self.factory(**kwargs)


_DATASETS = "nemo_automodel.components.datasets"
_DATASET_CONFIGS: dict[str, str] = {
    # Exact legacy dataset targets -> typed config targets. Exact paths avoid class-name collisions while
    # preserving current YAMLs that still name the pre-config class or factory. Targets that already name a
    # config fall through to direct import; unknown external targets use the compatibility adapter below.
    f"{_DATASETS}.llm.megatron_dataset.MegatronPretraining": (
        f"{_DATASETS}.llm.megatron_dataset.MegatronPretrainingConfig"
    ),
    f"{_DATASETS}.llm.squad.make_squad_dataset": f"{_DATASETS}.llm.squad.SquadConfig",
    f"{_DATASETS}.llm.hellaswag.HellaSwag": f"{_DATASETS}.llm.hellaswag.HellaSwagConfig",
    f"{_DATASETS}.llm.chat_dataset.ChatDataset": f"{_DATASETS}.llm.chat_dataset.ChatDatasetConfig",
    f"{_DATASETS}.llm.column_mapped_text_instruction_dataset.ColumnMappedTextInstructionDataset": (
        f"{_DATASETS}.llm.column_mapped_text_instruction_dataset.ColumnMappedTextInstructionDatasetConfig"
    ),
    f"{_DATASETS}.llm.column_mapped_text_instruction_iterable_dataset.ColumnMappedTextInstructionIterableDataset": (
        f"{_DATASETS}.llm.column_mapped_text_instruction_iterable_dataset.ColumnMappedTextInstructionIterableDatasetConfig"
    ),
    f"{_DATASETS}.llm.delta_lake_dataset.DeltaLakeDataset": f"{_DATASETS}.llm.delta_lake_dataset.DeltaLakeDatasetConfig",
    f"{_DATASETS}.llm.mock_iterable_dataset.MockIterableDataset": (
        f"{_DATASETS}.llm.mock_iterable_dataset.MockIterableDatasetConfig"
    ),
    f"{_DATASETS}.llm.mock_seq_cls.MockSequenceClassificationDataset": (
        f"{_DATASETS}.llm.mock_seq_cls.MockSequenceClassificationDatasetConfig"
    ),
    f"{_DATASETS}.llm.nanogpt_dataset.NanogptDataset": f"{_DATASETS}.llm.nanogpt_dataset.NanogptDatasetConfig",
    f"{_DATASETS}.llm.agent_chat.make_agent_chat_dataset": f"{_DATASETS}.llm.agent_chat.AgentChatConfig",
    f"{_DATASETS}.llm.xlam.make_xlam_dataset": f"{_DATASETS}.llm.xlam.XlamConfig",
    f"{_DATASETS}.llm.seq_cls.GLUE_MRPC": f"{_DATASETS}.llm.seq_cls.GLUE_MRPCConfig",
    f"{_DATASETS}.llm.mock.build_unpacked_dataset": f"{_DATASETS}.llm.mock.MockUnpackedDatasetConfig",
    f"{_DATASETS}.llm.mock_packed.build_packed_dataset": f"{_DATASETS}.llm.mock_packed.MockPackedDatasetConfig",
    f"{_DATASETS}.llm.retrieval_dataset.make_retrieval_dataset": (
        f"{_DATASETS}.llm.retrieval_dataset.RetrievalDatasetConfig"
    ),
    f"{_DATASETS}.llm.retrieval_dataset_inline.make_retrieval_dataset": (
        f"{_DATASETS}.llm.retrieval_dataset_inline.InlineRetrievalDatasetConfig"
    ),
    f"{_DATASETS}.llm.retrieval_dataset_normalized.make_normalized_retrieval_dataset": (
        f"{_DATASETS}.llm.retrieval_dataset_normalized.NormalizedRetrievalDatasetConfig"
    ),
    f"{_DATASETS}.llm.make_normalized_retrieval_dataset": (
        f"{_DATASETS}.llm.retrieval_dataset_normalized.NormalizedRetrievalDatasetConfig"
    ),
    f"{_DATASETS}.vlm.datasets.make_rdr_dataset": f"{_DATASETS}.vlm.datasets.RdrDatasetConfig",
    f"{_DATASETS}.vlm.datasets.make_cord_v2_dataset": f"{_DATASETS}.vlm.datasets.CordV2DatasetConfig",
    f"{_DATASETS}.vlm.datasets.make_medpix_dataset": f"{_DATASETS}.vlm.datasets.MedPixDatasetConfig",
    f"{_DATASETS}.vlm.datasets.make_shopify_product_catalogue_dataset": (
        f"{_DATASETS}.vlm.datasets.ShopifyProductCatalogueDatasetConfig"
    ),
    f"{_DATASETS}.vlm.datasets.make_llava_onevision_dataset": (f"{_DATASETS}.vlm.datasets.LlavaOnevisionDatasetConfig"),
    f"{_DATASETS}.vlm.datasets.make_tulu3_magicoder_text_mix_dataset": (
        f"{_DATASETS}.vlm.datasets.Tulu3MagicoderTextMixDatasetConfig"
    ),
    f"{_DATASETS}.vlm.datasets.make_unimm_chat_dataset": f"{_DATASETS}.vlm.datasets.UnimmChatDatasetConfig",
    f"{_DATASETS}.vlm.datasets.make_meta_dataset": f"{_DATASETS}.vlm.datasets.MetaDatasetConfig",
    f"{_DATASETS}.vlm.mock.build_mock_vlm_dataset": f"{_DATASETS}.vlm.mock.MockVlmDatasetConfig",
    f"{_DATASETS}.audio.datasets.make_cv17_dataset": f"{_DATASETS}.audio.datasets.Cv17DatasetConfig",
}


def make_dataset_config(target: object, kwargs: dict[str, object] | None = None) -> DatasetConfig:
    """Resolve a dataset ``_target_`` to an object exposing a typed ``build`` method.

    Exact legacy registrations map a pre-config dataset class or ``make_*`` factory onto its typed
    ``<Name>Config`` without class-name dispatch. Misses fall back to the ``_target_`` itself, so a target that
    already names a config imports directly. Typed config fields are validated before construction; external
    factories use :class:`_LegacyDatasetConfig`.
    """
    kwargs = kwargs or {}
    if isinstance(target, str):
        target_path = target
    else:
        module = getattr(target, "__module__", None)
        name = getattr(target, "__qualname__", getattr(target, "__name__", None))
        target_path = f"{module}.{name}" if module and name else None
    config_target = _DATASET_CONFIGS.get(target_path, target)
    obj = _resolve_target(config_target, {})
    if is_dataclass(obj) and hasattr(obj, "build"):
        valid = {f.name for f in fields(obj)}
        unknown = sorted(set(kwargs) - valid)
        if unknown:
            raise TypeError(f"{obj.__name__} got unexpected dataset config field(s): {', '.join(unknown)}")
        return cast(DatasetConfig, obj(**kwargs))
    parameters = inspect.signature(obj).parameters
    accepts_tokenizer = "tokenizer" in parameters
    # Keep opaque factories usable when no cache needs their repr.
    return _LegacyDatasetConfig(
        target=target_path or obj, factory=obj, kwargs=kwargs, accepts_tokenizer=accepts_tokenizer
    )


def _make_sampler(
    dataset: Any,
    *,
    dp_rank: int,
    dp_world_size: int,
    seed: int,
    shuffle: bool,
    group_by_length: bool,
    batch_size: int,
    balance_packed_ranks: bool = False,
) -> Sampler:
    """Build the default map-style sampler (distributed, length-grouped, or packed-balanced)."""
    if group_by_length and balance_packed_ranks:
        raise ValueError("group_by_length and balance_packed_ranks are mutually exclusive")
    if group_by_length:
        from nemo_automodel.components.datasets.llm.length_grouped_sampler import LengthGroupedSampler

        return LengthGroupedSampler(
            dataset=dataset, batch_size=batch_size, seed=seed, num_replicas=dp_world_size, rank=dp_rank
        )
    if balance_packed_ranks:
        from nemo_automodel.components.datasets.llm.packed_balanced_sampler import PackedBalancedSampler

        return PackedBalancedSampler(
            dataset=dataset,
            batch_size=batch_size,
            seed=seed,
            num_replicas=dp_world_size,
            rank=dp_rank,
            shuffle=shuffle,
        )
    return StatefulDistributedSampler(
        dataset, seed=seed, drop_last=True, num_replicas=dp_world_size, rank=dp_rank, shuffle=shuffle
    )


class _DataloaderKwargs(TypedDict, total=False):
    """Options assembled for the stateful PyTorch dataloader constructor."""

    num_workers: int
    pin_memory: bool
    persistent_workers: bool
    prefetch_factor: int
    batch_size: int | None
    sampler: Sampler[int]
    batch_sampler: Sampler[list[int]]
    drop_last: bool


class ParallelAwareDataloader(StatefulDataLoader):
    """Stateful, data-parallel-aware ``DataLoader``.

    Routes a dataset to ``(dp_rank, dp_world_size)``: an ``IterableDataset`` is sharded (and optionally
    buffer-shuffled); a map-style dataset gets the default distributed (or length-grouped) sampler with
    ``batch_size`` and ``drop_last`` under PP. Inherits ``StatefulDataLoader`` for per-rank checkpoint resume.
    """

    def __init__(
        self,
        dataset: object,
        *,
        dp_rank: int,
        dp_world_size: int,
        batch_size: int | None = 1,
        collate_fn: CollateFn | None = None,
        batch_sampler: Sampler[list[int]] | None = None,
        seed: int = 42,
        shuffle: bool | None = None,
        group_by_length: bool = False,
        balance_packed_ranks: bool = False,
        pp_enabled: bool = False,
        shuffle_buffer_size: int = 10000,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
        prefetch_factor: int | None = None,
        drop_last: bool = False,
    ) -> None:
        """Shard / sample ``dataset`` for the given ranks, then construct the ``StatefulDataLoader``."""
        loader_kwargs: _DataloaderKwargs = {
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "persistent_workers": persistent_workers,
        }
        if prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = prefetch_factor

        if batch_sampler is not None:
            loader_kwargs["batch_sampler"] = batch_sampler
        elif isinstance(dataset, IterableDataset):
            dataset = _shard_iterable_dataset(dataset, dp_rank=dp_rank, dp_world_size=dp_world_size)
            if shuffle and hasattr(dataset, "shuffle"):
                dataset = dataset.shuffle(buffer_size=shuffle_buffer_size, seed=seed)
                logger.info("Shuffling IterableDataset with buffer_size=%s", shuffle_buffer_size)
            loader_kwargs["batch_size"] = batch_size
        else:
            if batch_size is None:
                raise ValueError("batch_size=None is only supported for iterable or explicitly batch-sampled datasets")
            loader_kwargs["sampler"] = _make_sampler(
                dataset,
                dp_rank=dp_rank,
                dp_world_size=dp_world_size,
                seed=seed,
                shuffle=True if shuffle is None else shuffle,
                group_by_length=group_by_length,
                batch_size=batch_size,
                balance_packed_ranks=balance_packed_ranks,
            )
            loader_kwargs["batch_size"] = batch_size
            loader_kwargs["drop_last"] = pp_enabled or drop_last

        _set_spawn_start_method()
        super().__init__(dataset, collate_fn=collate_fn, **loader_kwargs)
        self.dp_rank = dp_rank
        self.dp_world_size = dp_world_size


@dataclass
class DataloaderConfig:
    """A typed dataset config and settings for native or delegated stream construction.

    ``dataset_config`` is a typed per-dataset config (for example ``ChatDatasetConfig`` or
    ``GLUE_MRPCConfig``); the dataset's declarative arguments live there. Runtime dependencies are explicit
    :meth:`build` arguments, while native ``DataLoader`` settings are named fields on this config.
    A :class:`StreamDatasetConfig` owns its complete loader. Its compatible dataloader config subclass
    supplies the stream metadata; the shared build path rejects native-only settings.
    """

    dataset_config: DatasetConfig
    packing: PackingConfig | None = None
    batch_sampler_config: BatchSamplerConfig | None = None
    dataset_build_schedule: DatasetBuildSchedule | None = None
    shuffle: bool | None = None
    group_by_length: bool = False
    balance_packed_ranks: bool = False
    shuffle_buffer_size: int = 10000
    batch_size: int | None = 1
    seed: int = 42
    collate_fn: CollateFn | CollatorConfig | None = None
    num_workers: int = 0
    pin_memory: bool = False
    persistent_workers: bool = False
    prefetch_factor: int | None = None
    drop_last: bool = False

    @classmethod
    def adapt_dataset_config(cls, dataset_config: DatasetConfig) -> DatasetConfig:
        """Adapt a typed dataset for this loader at the recipe config boundary.

        Native loaders retain the supplied dataset. Specialized loaders may
        translate supported dataset descriptions into their own typed configs.
        No data is loaded or tokenized during adaptation.
        """
        return dataset_config

    def __post_init__(self) -> None:
        """Require a stream-specific metadata adapter for complete stream datasets."""
        if isinstance(self.dataset_config, StreamDatasetConfig):
            raise TypeError(
                "Stream datasets require a compatible DataloaderConfig subclass; select it with dataloader._target_"
            )

    @property
    def is_packed(self) -> bool:
        """Whether the loader emits packed inputs, including prepacked THD data."""
        return self.packing is not None or self.output_format == "thd"

    @property
    def packed_sequence_length(self) -> int:
        """Configured packed input length, or zero for ordinary examples."""
        return self.packing.packed_sequence_size if self.packing is not None else 0

    @property
    def dataset_builds_on_all_ranks(self) -> bool:
        """Whether dataset construction must bypass rank-zero-first ordering."""
        return isinstance(self.dataset_config, AllRanksDatasetConfig)

    @property
    def output_format(self) -> BatchOutputFormat:
        """Selected native packing/collator format; stream subclasses supply their own."""
        from nemo_automodel.components.datasets.utils import packed_sequence_thd_collater

        # Packing that runs here collates its own packs. Other rows are THD through the THD collater and
        # keep the format of their packing otherwise.
        if self.packing is not None and not self.packing.prepacked:
            return self.packing.output_format
        if self.collate_fn is packed_sequence_thd_collater:
            return "thd"
        return "batched" if self.packing is None else self.packing.output_format

    @property
    def emits_thd(self) -> bool:
        """Deprecated boolean spelling; use output_format instead."""
        warnings.warn("emits_thd is deprecated; use output_format", FutureWarning, stacklevel=2)
        return self.output_format == "thd"

    def _build_dataset(self, *, tokenizer: "PreTrainedTokenizerBase | ProcessorMixin | None") -> object:
        """Materialize the configured dataset."""
        if isinstance(self.dataset_config, ScheduledDatasetConfig):
            if self.dataset_build_schedule is None:
                raise ValueError(
                    f"{type(self.dataset_config).__name__} requires step-scheduler values to build the dataset"
                )
            return self.dataset_config.build(
                tokenizer=tokenizer,
                training_schedule=self.dataset_build_schedule,
            )
        if isinstance(self.dataset_config, TokenizerDatasetConfig):
            return self.dataset_config.build(tokenizer=tokenizer)
        return self.dataset_config.build()

    def _packing_for_build(self, local_gpus: int) -> PackingConfig | None:
        """Return the packing this loader runs, with its runtime defaults resolved; ``None`` packs nothing.

        An unset ``num_proc`` becomes two processes per local GPU.

        Args:
            local_gpus: GPUs on this node.

        Returns:
            The resolved packing config, or ``None`` without packing or for prepacked data.
        """
        packing = self.packing
        if packing is None:
            return None
        if packing.prepacked:
            logger.info(
                "Using prepacked sequence dataset with size %s; skipping loader-side packing",
                packing.packed_sequence_size,
            )
            return None
        if packing.num_proc is None:
            packing = replace(packing, num_proc=max(1, 2 * local_gpus))
            if packing.num_proc > 1:
                logger.info(
                    "packed_sequence.num_proc unset: tokenizing with %d processes, 2 per local GPU", packing.num_proc
                )
        return packing

    def _packing_cache_dir(self, cache_dir: str, tokenizer: "PreTrainedTokenizerBase | ProcessorMixin | None") -> str:
        """Name the cache subdirectory for the dataset configuration and effective tokenizer settings."""
        from nemo_automodel.components.datasets.llm.packed_cache import dataset_cache_dir, tokenizer_cache_key

        config_type = type(self.dataset_config)
        dataset_settings = f"{config_type.__module__}.{config_type.__qualname__}:{self.dataset_config!r}"
        return dataset_cache_dir(cache_dir, f"{dataset_settings}:{tokenizer_cache_key(tokenizer)}")

    def build(
        self,
        *,
        dp_rank: int,
        dp_world_size: int,
        pp_enabled: bool = False,
        tokenizer: "PreTrainedTokenizerBase | ProcessorMixin | None" = None,
        dataset_build_context: AbstractContextManager[object] | None = None,
        supports_seq_lens: bool = True,
        cp_size: int = 1,
        packing_cp_size: int | None = None,
        training_schedule: DatasetBuildSchedule | None = None,
        domain_mixture: object | None = None,
        is_training: bool = True,
        attn_implementation: str | None = None,
        packing_contract: PackedSequenceContract = DEFAULT_PACKED_SEQUENCE_CONTRACT,
        ignore_index: int = -100,
        local_gpus: int = 0,
    ) -> Iterable[object]:
        """Build the configured dataset, packing, sampler, collator, and stateful dataloader.

        Args:
            dp_rank: Rank within the data-parallel group.
            dp_world_size: Size of the data-parallel group.
            pp_enabled: Whether pipeline parallelism requires dropping incomplete batches.
            tokenizer: Runtime tokenizer or multimodal processor for tokenizer-aware datasets and collators.
            dataset_build_context: Optional caller-owned rank-ordering context entered once for dataset construction.
                When caching packs, it also covers packing, so one rank publishes the entry that the
                others load. Collective dataset builders should pass ``None``.
            supports_seq_lens: Whether the model forward contract accepts THD ``seq_lens`` metadata.
            cp_size: Actual context-parallel world size, including model-owned CP.
            packing_cp_size: Optional native packing alignment degree when a model owns CP dispatch.
                Stream builders always receive the actual cp_size.
            training_schedule: Runtime optimizer schedule for stream validation.
            domain_mixture: Optional runtime loss reweighting policy.
            is_training: Whether this is the training loader rather than validation.
            attn_implementation: Deprecated attention-backend name retained for
                Python-call compatibility during the packing-contract migration.
            packing_contract: Structural model contract used by NEAT packing.
                Native mask collation requires a model-derived attention conversion;
                recipes provide it automatically. Flash offsets are built at model entry.
            ignore_index: Stream-backend label exclusion value. Native collators retain
                their own configured supervision policy and do not consume this value.
            local_gpus: GPUs on this node. An unset ``packed_sequence.num_proc`` tokenizes with
                two processes per GPU, or serially without GPUs.

        Returns:
            Stateful, data-parallel-aware dataloader.
        """
        with ScopedRNG(seed=self.seed, ranked=True):
            packing_contract = resolve_packing_contract(packing_contract, attn_implementation)
            if isinstance(self.dataset_config, StreamDatasetConfig):
                if (
                    self.packing is not None
                    or self.batch_sampler_config is not None
                    or self.collate_fn is not None
                    or self.shuffle is not None
                    or self.group_by_length
                    or self.balance_packed_ranks
                    or self.shuffle_buffer_size != 10000
                    or self.num_workers != 0
                    or self.pin_memory
                    or self.persistent_workers
                    or self.prefetch_factor is not None
                    or self.drop_last
                ):
                    raise ValueError(
                        "A stream dataset owns packing, sampling, workers and collation; "
                        "remove native dataloader settings and packed_sequence"
                    )
                if self.batch_size is None:
                    raise ValueError("A stream loader requires a positive batch_size")
                return self.dataset_config.build(
                    context=TextStreamBuildContext(
                        tokenizer=tokenizer,
                        seed=self.seed,
                        batch_size=self.batch_size,
                        dp_rank=dp_rank,
                        dp_world_size=dp_world_size,
                        cp_size=cp_size,
                        packing_contract=packing_contract,
                        training_schedule=training_schedule,
                        domain_mixture=domain_mixture,
                        is_training=is_training,
                        supports_seq_lens=supports_seq_lens,
                        ignore_index=ignore_index,
                    )
                )
            packing = self._packing_for_build(local_gpus)

            def pack(dataset: object) -> tuple[object, CollateFn | None]:
                """Pack ``dataset``; without packing, return it with no collator override."""
                if packing is None:
                    return dataset, None
                return packing.build(
                    dataset,
                    split=getattr(self.dataset_config, "split", None),
                    seed=self.seed,
                    supports_seq_lens=supports_seq_lens,
                    pad_token_id=getattr(tokenizer, "pad_token_id", 0),
                    cp_size=cp_size if packing_cp_size is None else packing_cp_size,
                    packing_contract=packing_contract,
                )

            build_scope = dataset_build_context or nullcontext()
            if packing is not None and (cache_dir := packing._effective_cache_dir) is not None:
                # The first rank packs and publishes while the others wait, then they load its entry.
                with build_scope:
                    dataset = self._build_dataset(tokenizer=tokenizer)
                    # Dataset construction may apply a chat-template override to the tokenizer.
                    packing = replace(packing, cache_dir=self._packing_cache_dir(cache_dir, tokenizer))
                    dataset, collate_override = pack(dataset)
            else:
                # Every rank packs for itself, so only dataset construction is ordered.
                with build_scope:
                    dataset = self._build_dataset(tokenizer=tokenizer)
                dataset, collate_override = pack(dataset)

            # Collate: packing override -> custom collate_fn -> shared default.
            collate_fn = collate_override or self.collate_fn
            if isinstance(collate_fn, CollatorConfig):
                if tokenizer is None:
                    raise ValueError("A tokenizer or processor is required to build the configured collator")
                collate_fn = collate_fn.build(tokenizer=tokenizer)
            if collate_fn is None:
                if self.batch_size is None:
                    from torch.utils.data import default_convert

                    collate_fn = default_convert
                else:
                    from nemo_automodel.components.datasets.utils import default_collater

                    collate_fn = default_collater

            batch_sampler = None
            if self.batch_sampler_config is not None:
                if not isinstance(dataset, Sized):
                    raise TypeError(
                        f"{type(self.batch_sampler_config).__name__} requires a sized dataset, got {type(dataset).__name__}"
                    )
                batch_sampler = self.batch_sampler_config.build(
                    dataset_len=len(dataset), rank=dp_rank, world_size=dp_world_size
                )

            return ParallelAwareDataloader(
                dataset,
                dp_rank=dp_rank,
                dp_world_size=dp_world_size,
                batch_size=self.batch_size,
                collate_fn=collate_fn,
                batch_sampler=batch_sampler,
                seed=self.seed,
                shuffle=self.shuffle,
                group_by_length=self.group_by_length,
                balance_packed_ranks=self.balance_packed_ranks,
                pp_enabled=pp_enabled,
                shuffle_buffer_size=self.shuffle_buffer_size,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                persistent_workers=self.persistent_workers,
                prefetch_factor=self.prefetch_factor,
                drop_last=self.drop_last,
            )


__all__ = [
    "StreamDatasetConfig",
    "StreamBuildContext",
    "TextStreamBuildContext",
    "close_dataloader",
    "CollatorConfig",
    "DatasetBuildSchedule",
    "DataloaderConfig",
    "NeatPackingConfig",
    "PackingConfig",
    "ParallelAwareDataloader",
    "ThdPackingConfig",
    "make_collate_fn",
    "make_dataset_config",
    "make_packing_config",
]
