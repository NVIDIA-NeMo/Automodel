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
#
# Includes Apache-2.0 code adapted from ByteDance-Seed/Bagel. Upstream references:
#   https://github.com/bytedance-seed/BAGEL
#   data/distributed_iterable_dataset.py
# Upstream copyright: Copyright 2025 Bytedance Ltd. and/or its affiliates.
# Class name and attributes match the data-status round-trip contract.

"""DistributedIterableDataset base for BAGEL-style data pipelines."""

from __future__ import annotations

import copy
import logging
import random
from collections.abc import Iterator, Mapping
from typing import Any, NotRequired, TypedDict

import torch

logger = logging.getLogger(__name__)

WorkerStatus = int | list[int]


class _PlanItem(TypedDict):
    type: str
    enable_cfg: int
    loss: int
    special_token_loss: int
    special_token_label: int | None
    split_start: NotRequired[bool]
    split_end: NotRequired[bool]
    frame_delta: NotRequired[int]


class _DataIndexes(TypedDict):
    data_indexes: WorkerStatus
    worker_id: int
    dataset_name: str


class _Sample(TypedDict):
    image_tensor_list: list[torch.Tensor]
    text_ids_list: list[list[int]]
    sequence_plan: list[_PlanItem]
    num_tokens: int
    data_indexes: _DataIndexes


class DistributedIterableDataset(torch.utils.data.IterableDataset):
    """Base class for rank/worker-aware iterable datasets.

    Owns a private ``rng`` used only to shuffle file paths deterministically
    in :meth:`set_epoch` — NOT used for per-sample randomness. Per-sample
    randomness still goes through the Python global ``random`` module (see
    :mod:`packing` for the reseed hook).
    """

    def __init__(self, dataset_name: str, local_rank: int = 0, world_size: int = 1, num_workers: int = 8) -> None:
        self.dataset_name = dataset_name
        self.local_rank = local_rank
        self.world_size = world_size
        self.num_workers = num_workers
        self.rng = random.Random()
        self.data_paths: list[str] | list[tuple[str, str]] | list[tuple[str, int]] | None = None
        self.data_status: list[WorkerStatus | None] | None = None
        self._resume_data_status: list[WorkerStatus | None] | None = None
        self.num_files_per_rank = 0
        self.data_paths_per_rank: list[str | tuple[str, str] | tuple[str, int]] = []
        self._drop_counters: dict[str, int] = {}

    def _log_drop(self, reason: str, message: str, *args: Any, every: int = 100, exc_info: bool = False) -> None:
        count = self._drop_counters.get(reason, 0) + 1
        self._drop_counters[reason] = count
        if count <= 3 or count % every == 0:
            module_logger = logging.getLogger(type(self).__module__)
            module_logger.warning(
                "%s drop[%s]=%d: " + message,
                self.dataset_name,
                reason,
                count,
                *args,
                exc_info=exc_info,
            )

    def set_data_status(self, data_status: list[WorkerStatus | None] | None) -> None:
        self.data_status = copy.deepcopy(data_status)
        self._resume_data_status = copy.deepcopy(data_status)

    def _get_worker_data_status(self, worker_id: int) -> WorkerStatus | None:
        if self.data_status is None:
            return None
        return self.data_status[worker_id]

    def _set_worker_resume_data_status(self, worker_id: int, status: WorkerStatus) -> None:
        if self._resume_data_status is None:
            self._resume_data_status = [None] * max(int(self.num_workers), worker_id + 1)
        while len(self._resume_data_status) <= worker_id:
            self._resume_data_status.append(None)
        self._resume_data_status[worker_id] = copy.deepcopy(status)

    def state_dict(self) -> dict[str, list[WorkerStatus | None] | None]:
        return {"data_status": copy.deepcopy(self._resume_data_status)}

    def load_state_dict(self, state_dict: Mapping[str, list[WorkerStatus | None] | None] | None) -> None:
        if state_dict is None:
            self.set_data_status(None)
            return
        self.set_data_status(state_dict.get("data_status"))

    def get_data_paths(self, *args: Any, **kwargs: Any) -> list[str] | list[tuple[str, str]] | list[tuple[str, int]]:
        raise NotImplementedError

    def set_epoch(self, seed: int = 42) -> None:
        if self.data_paths is None:
            return
        if len(self.data_paths) == 0:
            raise ValueError(f"Dataset {self.dataset_name} has no data paths to shard.")

        if isinstance(self.data_paths[0], tuple):
            data_paths = sorted(self.data_paths, key=lambda x: (x[0], x[1]))
        elif isinstance(self.data_paths[0], str):
            data_paths = sorted(self.data_paths)
        else:
            raise ValueError(f"Unknown data_paths type: {type(self.data_paths[0])}")

        self.rng.seed(seed)
        self.rng.shuffle(data_paths)

        num_files_per_rank = len(data_paths) // self.world_size
        if num_files_per_rank == 0:
            raise ValueError(
                f"Dataset {self.dataset_name} has {len(data_paths)} data path(s), fewer than world_size="
                f"{self.world_size}; at least one rank would receive no data."
            )
        dropped_tail = len(data_paths) % self.world_size
        if dropped_tail:
            logger.warning(
                "Dataset %s is dropping %d tail data path(s) during rank sharding (num_paths=%d, world_size=%d).",
                self.dataset_name,
                dropped_tail,
                len(data_paths),
                self.world_size,
            )
        local_start = self.local_rank * num_files_per_rank
        local_end = (self.local_rank + 1) * num_files_per_rank
        self.num_files_per_rank = num_files_per_rank
        self.data_paths_per_rank = data_paths[local_start:local_end]
        if len(self.data_paths_per_rank) == 0:
            raise ValueError(f"Dataset {self.dataset_name} assigned no data paths to rank {self.local_rank}.")

    def get_data_paths_per_worker(self) -> tuple[list[str | tuple[str, str] | tuple[str, int]], int] | None:
        if self.data_paths is None:
            return None

        info = torch.utils.data.get_worker_info()
        if info is None:
            # Single worker: Use all files assigned to the rank
            return self.data_paths_per_rank, 0

        worker_id = info.id
        num_files_per_worker = self.num_files_per_rank // info.num_workers
        if num_files_per_worker == 0:
            raise ValueError(
                f"Dataset {self.dataset_name} rank {self.local_rank} has {self.num_files_per_rank} data path(s) "
                f"for {info.num_workers} worker(s); at least one worker would receive no data."
            )
        dropped_tail = self.num_files_per_rank % info.num_workers
        if dropped_tail and worker_id == 0:
            logger.warning(
                "Dataset %s rank %s is dropping %d tail data path(s) during worker sharding "
                "(paths_per_rank=%d, num_workers=%d).",
                self.dataset_name,
                self.local_rank,
                dropped_tail,
                self.num_files_per_rank,
                info.num_workers,
            )
        start = num_files_per_worker * worker_id
        end = num_files_per_worker * (worker_id + 1)
        data_paths_per_worker = self.data_paths_per_rank[start:end]
        if len(data_paths_per_worker) == 0:
            raise ValueError(
                f"Dataset {self.dataset_name} assigned no data paths to rank {self.local_rank} worker {worker_id}."
            )

        return data_paths_per_worker[::-1], worker_id

    def __iter__(self) -> Iterator[_Sample]:
        raise NotImplementedError
