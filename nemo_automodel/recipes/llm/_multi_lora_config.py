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

"""Typed configuration and batch assembly of the multi-LoRA recipe.

The recipe trains several adapters in one run. Every adapter brings its own dataset; a training
batch holds the same number of sequences of every adapter, ordered by adapter, so the rows of one
adapter are consecutive and the model can route them to that adapter's slot.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING

import torch

from nemo_automodel.components.datasets.loader import (
    DEFAULT_PACKED_SEQUENCE_CONTRACT,
    BatchOutputFormat,
    DataloaderConfig,
    DatasetBuildSchedule,
    PackedSequenceContract,
    close_dataloader,
)
from nemo_automodel.recipes._typed_config import RecipeConfig

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase, ProcessorMixin

    from nemo_automodel.components.config.loader import ConfigNode

# Batch field with the number of rows of every adapter, shape [num_adapters].
ADAPTER_ROWS_KEY = "adapter_rows"

# Fill value of the batch fields that are padded when adapters' sequences differ in length; ``None``
# marks the fields whose fill value depends on the run (the pad token and the loss's ignore index).
_PADDED_FIELDS: dict[str, int | bool | None] = {
    "input_ids": None,
    "labels": None,
    "attention_mask": 0,
    "loss_mask": 0,
    "padding_mask": True,
}


@dataclass(frozen=True)
class AdapterConfig:
    """One adapter of a multi-LoRA run; adapter ``i`` of the YAML list trains in slot ``i``.

    Attributes:
        name: Name of the adapter: the key of its metrics and the directory of its checkpoint.
        rank: LoRA rank.
        alpha: LoRA alpha; the update is scaled by ``alpha / rank``.
        lr: Learning rate of the adapter's optimizer.
        dataloader: Training data of the adapter.
        validation_dataloader: Held-out data of the adapter, or ``None`` to skip its validation.
        weight_decay: Weight decay of the adapter's optimizer; ``None`` keeps the ``optimizer``
            section's value.
        seed: Seed of the adapter's initial weights; ``None`` uses the run's seed plus the slot index.
    """

    name: str
    rank: int
    alpha: int
    lr: float
    dataloader: DataloaderConfig
    validation_dataloader: DataloaderConfig | None = None
    weight_decay: float | None = None
    seed: int | None = None


def merge_adapter_batches(
    batches: Mapping[int, Mapping[str, torch.Tensor]],
    num_adapters: int,
    *,
    pad_token_id: int,
    ignore_index: int,
) -> dict[str, torch.Tensor]:
    """Concatenate the batches of several adapters into one batch ordered by adapter.

    Args:
        batches: Collated batch of each adapter, keyed by slot index. Every field is a tensor of
            shape [rows, sequence]; adapters may differ in rows and in sequence length. A field
            that not every adapter has is left out of the merged batch.
        num_adapters: Number of adapters of the run.
        pad_token_id: Fill value of ``input_ids`` where an adapter's sequences are shorter.
        ignore_index: Fill value of ``labels`` there, so the padding is not supervised.

    Returns:
        The fields of the input batches with shape [total rows, longest sequence], the rows of the
        adapters in slot order and right-padded, plus ``adapter_rows`` of shape [num_adapters]: the
        number of rows of every slot, zero for a slot without a batch.

    Raises:
        ValueError: If an adapter's batch lacks ``input_ids`` or ``labels``, or a shared field is
            not a [rows, sequence] tensor the recipe knows how to pad.
    """
    slots = sorted(batches)
    # A field only some datasets emit (HellaSwag's ``loss_mask``) cannot be given to one forward.
    fields = set.intersection(*(set(batches[slot]) for slot in slots))
    if not {"input_ids", "labels"} <= fields:
        raise ValueError(f"Every adapter's batch needs input_ids and labels; the adapters share {sorted(fields)}.")
    fill_values = {**_PADDED_FIELDS, "input_ids": pad_token_id, "labels": ignore_index}
    merged: dict[str, torch.Tensor] = {}
    for name in sorted(fields):
        parts = [batches[slot][name] for slot in slots]
        if name not in fill_values or any(part.ndim != 2 for part in parts):
            raise ValueError(
                f"Multi-LoRA batches support the [rows, sequence] fields {sorted(fill_values)}; got field "
                f"{name!r} with shapes {[tuple(part.shape) for part in parts]}."
            )
        length = max(part.shape[1] for part in parts)
        merged[name] = torch.cat(
            [torch.nn.functional.pad(part, (0, length - part.shape[1]), value=fill_values[name]) for part in parts]
        )
    rows = torch.zeros(num_adapters, dtype=torch.long)
    for slot in slots:
        rows[slot] = batches[slot]["input_ids"].shape[0]
    merged[ADAPTER_ROWS_KEY] = rows
    return merged


class AdapterBatchLoader:
    """Iterate several adapters' loaders in step and yield one merged batch per step.

    An epoch ends when the adapter with the fewest batches is exhausted; every loader then starts
    over in the next epoch.
    """

    def __init__(
        self,
        loaders: Mapping[int, Iterable[Mapping[str, torch.Tensor]]],
        *,
        num_adapters: int,
        rows_per_adapter: int | None,
        pad_token_id: int,
        ignore_index: int,
    ) -> None:
        """Wrap the adapters' loaders.

        Args:
            loaders: Loader of each adapter, keyed by slot index; each yields collated batches
                whose fields have shape [rows, sequence].
            num_adapters: Number of adapters of the run.
            rows_per_adapter: Rows every adapter must contribute to every batch, or ``None`` to
                accept any number (validation).
            pad_token_id: Fill value of ``input_ids`` when sequences are padded to a common length.
            ignore_index: Fill value of ``labels`` there.
        """
        self._loaders = dict(loaders)
        self._num_adapters = num_adapters
        self._rows_per_adapter = rows_per_adapter
        self._pad_token_id = pad_token_id
        self._ignore_index = ignore_index

    @property
    def sampler(self) -> AdapterBatchLoader:
        """This loader: ``StepScheduler.set_epoch`` sets the epoch through ``dataloader.sampler.set_epoch``."""
        return self

    def set_epoch(self, epoch: int) -> None:
        """Give every adapter's sampler the epoch, so that each epoch draws a new order of every dataset."""
        for loader in self._loaders.values():
            loader.sampler.set_epoch(epoch)  # type: ignore[attr-defined]

    def __len__(self) -> int:
        """Number of merged batches of one epoch."""
        return min(len(loader) for loader in self._loaders.values())  # type: ignore[arg-type]

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        """Yield merged batches (see :func:`merge_adapter_batches`).

        Raises:
            ValueError: If an adapter's batch does not have ``rows_per_adapter`` rows.
        """
        slots = list(self._loaders)
        for parts in zip(*self._loaders.values()):
            batches = dict(zip(slots, parts))
            if self._rows_per_adapter is not None:
                for slot, batch in batches.items():
                    if batch["input_ids"].shape[0] != self._rows_per_adapter:
                        raise ValueError(
                            f"Adapter slot {slot} produced {batch['input_ids'].shape[0]} rows; every adapter "
                            f"must contribute {self._rows_per_adapter} rows to every batch."
                        )
            yield merge_adapter_batches(
                batches, self._num_adapters, pad_token_id=self._pad_token_id, ignore_index=self._ignore_index
            )

    def close(self) -> None:
        """Release the adapters' loaders."""
        for loader in self._loaders.values():
            close_dataloader(loader)


@dataclass
class AdapterDataloaderConfig:
    """Loader of merged adapter batches, built in place of a single ``DataloaderConfig``.

    The recipe reads the same attributes as on a ``DataloaderConfig``; sequence packing is not
    supported, so the packing attributes report an unpacked loader.

    Attributes:
        dataloaders: Loader config of each adapter that contributes rows, keyed by slot index.
        num_adapters: Number of adapters of the run.
        rows_per_adapter: Rows every adapter contributes to every batch, or ``None`` to accept
            any number (validation).
        packing: Always ``None``; present because the recipe replaces it on validation configs.
    """

    dataloaders: dict[int, DataloaderConfig]
    num_adapters: int
    rows_per_adapter: int | None
    packing: None = None

    def __post_init__(self) -> None:
        """Reject adapter loaders the merged batch cannot hold."""
        for slot, config in self.dataloaders.items():
            if config.is_packed:
                raise NotImplementedError(
                    f"Multi-LoRA does not support packed sequences (adapter slot {slot}); remove packed_sequence "
                    "and use a collator that pads each sequence."
                )
        if len({config.dataset_builds_on_all_ranks for config in self.dataloaders.values()}) > 1:
            raise ValueError("Adapter datasets must all be built on every rank or all on the first rank per node.")

    @property
    def is_packed(self) -> bool:
        """Merged adapter batches are never packed."""
        return False

    @property
    def packed_sequence_length(self) -> int:
        """Zero: merged adapter batches are never packed."""
        return 0

    @property
    def output_format(self) -> BatchOutputFormat:
        """Merged adapter batches are batch-major."""
        return "batched"

    @property
    def dataset_builds_on_all_ranks(self) -> bool:
        """Whether the adapters' datasets bypass rank-zero-first construction."""
        return all(config.dataset_builds_on_all_ranks for config in self.dataloaders.values())

    def build(
        self,
        *,
        dp_rank: int,
        dp_world_size: int,
        pp_enabled: bool = False,
        tokenizer: PreTrainedTokenizerBase | ProcessorMixin | None = None,
        dataset_build_context: AbstractContextManager[bool | None] | None = None,
        supports_seq_lens: bool = True,
        cp_size: int = 1,
        packing_cp_size: int | None = None,
        training_schedule: DatasetBuildSchedule | None = None,
        domain_mixture: None = None,
        is_training: bool = True,
        packing_contract: PackedSequenceContract = DEFAULT_PACKED_SEQUENCE_CONTRACT,
        ignore_index: int = -100,
        local_gpus: int = 0,
    ) -> AdapterBatchLoader:
        """Build every adapter's loader and wrap them into one loader of merged batches.

        The arguments are those of ``DataloaderConfig.build`` and are passed to every adapter's
        loader unchanged; ``tokenizer`` also supplies the pad token of the merged batches and
        ``ignore_index`` the label padding. ``domain_mixture`` is always ``None``: the recipe
        rejects a domain mixture.

        Returns:
            Loader of merged batches ordered by adapter.

        Raises:
            ValueError: If no tokenizer is given: the merged batch needs its pad token.
        """
        if tokenizer is None:
            raise ValueError("Multi-LoRA needs a tokenizer to pad the adapters' sequences to a common length.")
        loaders = {
            slot: config.build(
                dp_rank=dp_rank,
                dp_world_size=dp_world_size,
                pp_enabled=pp_enabled,
                tokenizer=tokenizer,
                dataset_build_context=dataset_build_context,
                supports_seq_lens=supports_seq_lens,
                cp_size=cp_size,
                packing_cp_size=packing_cp_size,
                training_schedule=training_schedule,
                domain_mixture=domain_mixture,
                is_training=is_training,
                packing_contract=packing_contract,
                ignore_index=ignore_index,
                local_gpus=local_gpus,
            )
            for slot, config in self.dataloaders.items()
        }
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        return AdapterBatchLoader(
            loaders,
            num_adapters=self.num_adapters,
            rows_per_adapter=self.rows_per_adapter,
            pad_token_id=0 if pad_token_id is None else pad_token_id,
            ignore_index=ignore_index,
        )


class MultiLoRAConfigView(RecipeConfig):
    """``RecipeConfig`` of a multi-LoRA run: the ``adapters`` list replaces the ``dataset`` sections.

    Every entry of ``adapters`` has ``name``, ``rank``, ``alpha``, ``lr`` and ``dataset``, and
    optionally ``validation_dataset``, ``weight_decay`` and ``seed``. The top-level ``dataloader``
    and ``validation_dataloader`` sections apply to every adapter.
    """

    @cached_property
    def adapters(self) -> list[AdapterConfig]:
        """The adapters in slot order.

        Raises:
            ValueError: If the list is missing or empty, names repeat, an entry lacks a required
                field, or the local batch cannot be split equally between the adapters.
        """
        nodes: list[ConfigNode] = self._raw.get("adapters", None) or []
        if not nodes:
            raise ValueError("The multi-LoRA recipe needs a non-empty `adapters` list.")
        local_batch_size = self._raw.get("step_scheduler.local_batch_size", 1)
        if local_batch_size % len(nodes) != 0:
            raise ValueError(
                f"step_scheduler.local_batch_size={local_batch_size} cannot be split equally between "
                f"{len(nodes)} adapters; use a multiple of {len(nodes)}."
            )
        _, train_loader_node = self._dataset_and_dataloader_nodes()
        _, val_loader_node = self._dataset_and_dataloader_nodes(
            dataset_key="validation_dataset", dataloader_key="validation_dataloader"
        )
        adapters = []
        for index, node in enumerate(nodes):
            missing = [key for key in ("name", "rank", "alpha", "lr", "dataset") if node.get(key, None) is None]
            if missing:
                raise ValueError(f"adapters[{index}] is missing {missing}.")
            # Every adapter contributes the same number of whole rows to every batch.
            dataloader = replace(
                self._resolve_dataloader(node.dataset, train_loader_node),
                batch_size=local_batch_size // len(nodes),
                drop_last=True,
            )
            validation_node = node.get("validation_dataset", None)
            adapters.append(
                AdapterConfig(
                    name=str(node.name),
                    rank=int(node.rank),
                    alpha=int(node.alpha),
                    lr=float(node.lr),
                    dataloader=dataloader,
                    validation_dataloader=(
                        None if validation_node is None else self._resolve_dataloader(validation_node, val_loader_node)
                    ),
                    weight_decay=None if node.get("weight_decay", None) is None else float(node.weight_decay),
                    seed=None if node.get("seed", None) is None else int(node.seed),
                )
            )
        names = [adapter.name for adapter in adapters]
        if len(set(names)) != len(names):
            raise ValueError(f"Adapter names must be distinct, got {names}.")
        return adapters

    @property
    def dataset(self) -> ConfigNode:
        """Dataset section of the first adapter, from which the recipe builds the run's tokenizer."""
        return self._raw.get("adapters")[0].dataset

    @cached_property
    def dataloader(self) -> AdapterDataloaderConfig:  # type: ignore[override]
        """Training loader: every batch holds the same number of rows of every adapter."""
        adapters = self.adapters
        return AdapterDataloaderConfig(
            dataloaders={slot: adapter.dataloader for slot, adapter in enumerate(adapters)},
            num_adapters=len(adapters),
            rows_per_adapter=self._raw.get("step_scheduler.local_batch_size", 1) // len(adapters),
        )

    @cached_property
    def validation_dataloaders(self) -> dict[str, AdapterDataloaderConfig]:  # type: ignore[override]
        """One validation loader per adapter that has a validation dataset, keyed by adapter name."""
        adapters = self.adapters
        return {
            adapter.name: AdapterDataloaderConfig(
                dataloaders={slot: adapter.validation_dataloader},
                num_adapters=len(adapters),
                rows_per_adapter=None,
            )
            for slot, adapter in enumerate(adapters)
            if adapter.validation_dataloader is not None
        }
