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

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar

from torch.utils.data import Dataset

if TYPE_CHECKING:
    # typeshed names for what ``lru_cache`` returns and what ``cache_info()`` reports.
    from functools import _CacheInfo, _lru_cache_wrapper

logger = logging.getLogger(__name__)

InT = TypeVar("InT")
OutT = TypeVar("OutT")
_ItemT_co = TypeVar("_ItemT_co", covariant=True)


class _IndexedSource(Protocol[_ItemT_co]):
    """Map-style source with a length and integer indexing, e.g. a Hugging Face ``datasets.Dataset``."""

    def __len__(self) -> int: ...

    def __getitem__(self, index: int, /) -> _ItemT_co: ...


@dataclass
class LazyMappedDatasetConfig:
    """Construction-time configuration for :class:`LazyMappedDataset`.

    ``dataset`` and ``map_fn`` are runtime objects rather than serializable
    config, so they are explicit :meth:`build` arguments.
    """

    cache_size: int | None = 10000
    """Number of processed items to cache (``0`` disables caching, ``None`` caches all)."""

    def build(self, *, dataset: _IndexedSource[InT], map_fn: Callable[[InT], OutT]) -> LazyMappedDataset[InT, OutT]:
        """Build a lazy mapping wrapper around a runtime dataset and transform.

        Args:
            dataset: Map-style dataset whose samples are transformed lazily.
            map_fn: Callable that converts one source sample into one output sample.

        Returns:
            Lazy mapped dataset with the configured cache size.
        """
        return LazyMappedDataset(dataset=dataset, map_fn=map_fn, cache_size=self.cache_size)


class LazyMappedDataset(Dataset[OutT], Generic[InT, OutT]):
    """
    Dataset wrapper that applies a transform function on-the-fly instead of
    preprocessing the whole dataset upfront with .map(fn).

    Args:
        dataset: Any object that supports ``__len__`` and ``__getitem__``
            (e.g. a Hugging Face ``datasets.Dataset``).
        map_fn: A callable that accepts a single example and returns the
            transformed example.
        cache_size: Number of processed items to cache. Defaults to the 10k
            dataset samples. Set to 0 to disable caching or None to cache all.

    Returns:
        A map-style dataset that applies map_fn lazily on each item access.
    """

    _get_item: Callable[[int], OutT]
    _cache: _lru_cache_wrapper[OutT] | None

    def __init__(
        self, dataset: _IndexedSource[InT], map_fn: Callable[[InT], OutT], cache_size: int | None = 10000
    ) -> None:
        self._dataset = dataset
        self._map_fn = map_fn

        if cache_size is None:
            cache_size = len(dataset)

        self._cache_size = cache_size
        self._build_get_item()

    def _build_get_item(self) -> None:
        """Build the internal item accessor, with or without LRU caching"""
        if self._cache_size > 0:

            @lru_cache(maxsize=self._cache_size)
            def _cached_transform(idx: int) -> OutT:
                return self._map_fn(self._dataset[idx])

            self._cache = _cached_transform
            self._get_item = _cached_transform
            logger.debug("LazyMappedDataset: LRU cache enabled (maxsize=%d)", self._cache_size)
        else:
            self._cache = None
            self._get_item = lambda idx: self._map_fn(self._dataset[idx])
            logger.debug("LazyMappedDataset: caching disabled")

    def __getstate__(self) -> dict:
        """Returns pickable state by dropping the unpicklable _get_item and _cache functions"""
        state = self.__dict__.copy()
        state["_get_item"] = None
        state["_cache"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        """Restores state and rebuild _get_item after unpickling"""
        self.__dict__.update(state)
        self._build_get_item()

    def __len__(self) -> int:
        """Returns the number of items in the dataset"""
        return len(self._dataset)

    def __getitem__(self, index: int) -> OutT:
        """Returns the transformed item at the given index"""
        return self._get_item(index)

    @property
    def cache_info(self) -> _CacheInfo | None:
        """Return LRU cache statistics, or ``None`` if caching is disabled."""
        if self._cache is not None:
            return self._cache.cache_info()
        return None

    def __repr__(self) -> str:
        """returns a string representation of the dataset"""
        cache = f", cache_size={self._cache.cache_info().maxsize}" if self._cache is not None else ", cache_size=0"

        return f"{self.__class__.__name__}(dataset={self._dataset!r}, map_fn={self._map_fn!r}{cache})"
