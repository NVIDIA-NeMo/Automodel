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

"""Datasets, and their configs, that can serve mock token ids in place of their data."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Self, TypeVar

import numpy as np
from torch.utils.data import Dataset
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

_SampleT = TypeVar("_SampleT")


class MockSamples:
    """The token ids of the samples of a mock :class:`MockableDataset`, which walk a vocabulary in order.

    The walk is ``k, k + 1, k + 2, ...`` over the vocabulary, wrapping around at its end. ``samples[i]`` is the
    ``length`` ids that follow the first ``i * length`` ids of the walk, so reading a sample costs one slice and no
    random numbers. ``len(samples)`` is the number of samples of a map-style dataset.
    """

    def __init__(
        self, vocab_size: int, length: int, excluded_ids: Iterable[int] = (), num_samples: int | None = None
    ) -> None:
        """Lay out the walk.

        Args:
            vocab_size: Token ids are below this.
            length: Token ids per sample.
            excluded_ids: Ids the walk skips. Ids outside the vocabulary are ignored.
            num_samples: Number of samples, the length of a map-style mock dataset; None for an endless stream.

        Raises:
            ValueError: If the walk has no id left.
        """
        ids = np.setdiff1d(np.arange(vocab_size), np.fromiter(excluded_ids, dtype=np.int64))
        if ids.size == 0:
            raise ValueError(f"no token id is left to walk in a vocabulary of {vocab_size}")
        self.length = length
        self.num_samples = num_samples
        self._period = ids.size
        # One lap of the walk plus a sample, so that every sample is one slice.
        self._walk = np.resize(ids, ids.size + length - 1)
        self._walk.flags.writeable = False

    def __len__(self) -> int:
        if self.num_samples is None:
            raise TypeError("an endless stream of mock samples has no length")
        return self.num_samples

    def __getitem__(self, index: int) -> np.ndarray:
        """Return the int64 token ids of sample ``index``, as a read-only view.

        Raises:
            IndexError: If ``index`` is outside a map-style dataset's ``num_samples`` (counted from the end when
                negative), so that iterating the dataset ends.
        """
        if self.num_samples is not None:
            index = range(self.num_samples)[index]
        start = index * self.length % self._period
        return self._walk[start : start + self.length]


# The data methods of a dataset and the mock methods that stand in for them.
_MOCK_METHODS = {"__getitem__": "mock_getitem", "__iter__": "mock_iter", "__len__": "mock_len"}


def _skipped_by_mock(init: Callable[..., None]) -> Callable[..., None]:
    """Wrap a :class:`MockableDataset` subclass's ``__init__`` so that its ``mock`` knob skips it."""

    @functools.wraps(init)
    def __init__(self: MockableDataset, *args: Any, mock: MockSamples | None = None, **kwargs: Any) -> None:
        if mock is not None and type(self).can_mock():
            # The subclass's __init__ only prepares the data, which a mock never reads.
            self.is_mock = True
            self.mock_samples = mock
            return
        if mock is not None:
            logger.warning("%s cannot serve mock data, so it loads its data", type(self).__name__)
        init(self, *args, **kwargs)

    return __init__


def _replaced_by_mock(method: Callable[..., Any], mock_name: str) -> Callable[..., Any]:
    """Wrap a data method of a :class:`MockableDataset` subclass so that a mock runs ``mock_name`` instead."""

    @functools.wraps(method)
    def data_method(self: MockableDataset, *args: Any, **kwargs: Any) -> Any:
        if self.is_mock:
            return getattr(self, mock_name)(*args, **kwargs)
        return method(self, *args, **kwargs)

    return data_method


class MockableDataset(Dataset[_SampleT]):
    """Base of datasets that can serve mock token ids instead of reading their data.

    Every subclass's constructor takes a ``mock`` knob, and :meth:`mocked` is its typed form. Given
    :class:`MockSamples`, the subclass's own ``__init__`` does not run, and its ``__getitem__``, ``__iter__`` and
    ``__len__`` run :meth:`mock_getitem`, :meth:`mock_iter` and :meth:`mock_len` instead, which make the dataset's
    samples from :attr:`mock_samples`. A subclass implements the mock methods its data methods need. One that
    implements none of them loads its data even when ``mock`` is given, and warns that it does.
    """

    is_mock: bool = False
    """Whether the dataset serves :attr:`mock_samples` instead of its data."""
    mock_samples: MockSamples
    """The token ids of the mock samples, set when the dataset is built with ``mock``."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Make the ``mock`` knob skip the subclass's ``__init__`` and replace its data methods."""
        super().__init_subclass__(**kwargs)
        methods = vars(cls)
        if "__init__" in methods:
            setattr(cls, "__init__", _skipped_by_mock(methods["__init__"]))
        for name, mock_name in _MOCK_METHODS.items():
            if name in methods:
                setattr(cls, name, _replaced_by_mock(methods[name], mock_name))

    @classmethod
    def mocked(cls, samples: MockSamples) -> Self:
        """Return a mock of this dataset that serves ``samples``; its ``__init__``, which prepares data, does not run.

        Raises:
            TypeError: If this dataset has no mock methods.
        """
        if not cls.can_mock():
            raise TypeError(f"{cls.__name__} cannot serve mock data")
        dataset = cls.__new__(cls)
        dataset.is_mock = True
        dataset.mock_samples = samples
        return dataset

    @classmethod
    def can_mock(cls) -> bool:
        """Whether this dataset makes mock samples, that is, implements :meth:`mock_getitem` or :meth:`mock_iter`."""
        return cls.mock_getitem is not MockableDataset.mock_getitem or cls.mock_iter is not MockableDataset.mock_iter

    def mock_getitem(self, idx: int) -> _SampleT:
        """Return mock sample ``idx``, made of ``self.mock_samples[idx]``, in place of ``__getitem__``."""
        raise NotImplementedError(f"{type(self).__name__} has no mock_getitem")

    def mock_iter(self) -> Iterator[_SampleT]:
        """Yield the mock samples in place of ``__iter__``."""
        raise NotImplementedError(f"{type(self).__name__} has no mock_iter")

    def mock_len(self) -> int:
        """Return the number of mock samples in place of ``__len__``."""
        raise NotImplementedError(f"{type(self).__name__} has no mock_len")


@dataclass(kw_only=True)
class MockableDatasetConfig:
    """Base of dataset configs whose dataset can serve mock token ids instead of reading its data.

    Subclassing it gives a dataset config the ``mock`` switch. With ``mock: true`` the dataset keeps what its config
    describes (sequence length, sample fields and dtypes, number of samples, ...) but takes its token ids from
    :class:`MockSamples` instead of its files, so a recipe runs without its data and without preprocessing, for
    example to benchmark it. With ``mock`` set, each subclass's ``build`` returns its dataset's
    :meth:`MockableDataset.mocked` of :meth:`mock_samples`.
    """

    mock: bool = False
    """Serve mock token ids instead of reading the dataset's files."""
    mock_vocab_size: int | None = None
    """Mock token ids are below this; defaults to the tokenizer's vocabulary size."""

    def mock_samples(
        self, tokenizer: PreTrainedTokenizerBase | None, length: int, num_samples: int | None = None
    ) -> MockSamples:
        """Return the samples a mock of this dataset serves.

        Their token ids walk the vocabulary without its special tokens, which keeps padding and document boundaries
        out of the mock samples, so every position is trained on.

        Args:
            tokenizer: Runtime tokenizer of the recipe, or None when the recipe has none.
            length: Token ids per sample.
            num_samples: Number of samples of a map-style dataset; None for an endless stream.

        Raises:
            ValueError: If neither ``mock_vocab_size`` nor ``tokenizer`` gives the vocabulary size.
        """
        if tokenizer is None:
            if self.mock_vocab_size is None:
                raise ValueError(
                    "mock data needs a vocabulary size: set the dataset's mock_vocab_size or give the recipe a tokenizer"
                )
            return MockSamples(self.mock_vocab_size, length, num_samples=num_samples)
        vocab_size = tokenizer.vocab_size if self.mock_vocab_size is None else self.mock_vocab_size
        return MockSamples(vocab_size, length, tokenizer.all_special_ids, num_samples)
