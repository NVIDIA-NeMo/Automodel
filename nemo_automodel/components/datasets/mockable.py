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

import logging
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from torch.utils.data import Dataset
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


class MockTokens:
    """Token ids of mock samples, which walk a vocabulary in order: ``k, k + 1, k + 2, ...``, wrapping around.

    Sample ``i`` is the ``length`` ids that follow the first ``i * length`` ids of the walk, so reading a sample
    costs one slice and no random numbers.
    """

    def __init__(self, vocab_size: int, length: int, excluded_ids: Iterable[int] = ()) -> None:
        """Lay out the walk.

        Args:
            vocab_size: Token ids are below this.
            length: Token ids per sample.
            excluded_ids: Ids the walk skips. Ids outside the vocabulary are ignored.

        Raises:
            ValueError: If the walk has no id left.
        """
        ids = np.setdiff1d(np.arange(vocab_size), np.fromiter(excluded_ids, dtype=np.int64))
        if ids.size == 0:
            raise ValueError(f"no token id is left to walk in a vocabulary of {vocab_size}")
        self.length = length
        self._period = ids.size
        # One lap of the walk plus a sample, so that every sample is one slice.
        self._walk = np.resize(ids, ids.size + length - 1)
        self._walk.flags.writeable = False

    def sample(self, index: int) -> np.ndarray:
        """Return the int64 ids of sample ``index``, as a read-only view."""
        start = index * self.length % self._period
        return self._walk[start : start + self.length]


class MockableDataset(Dataset):
    """Base of datasets that can serve mock token ids instead of reading their data.

    Building a subclass with ``mock_tokens`` asks for a mock. A subclass that can serve one overrides
    :meth:`sample_from_tokens`: it then keeps the tokens as :attr:`mock_tokens`, reads no data while they are set,
    and makes sample ``i`` from ``mock_tokens.sample(i)``. A subclass that does not override it loads its data even
    when a mock is asked for, and warns that it does.
    """

    mock_tokens: MockTokens | None = None
    """Token ids served instead of the data; None while the dataset serves its data."""

    def __init__(self, mock_tokens: MockTokens | None = None) -> None:
        """Keep ``mock_tokens`` if this dataset can serve them; otherwise warn that it loads its data instead."""
        super().__init__()
        if mock_tokens is not None and type(self).sample_from_tokens is MockableDataset.sample_from_tokens:
            logger.warning("%s cannot serve mock data, so it loads its data", type(self).__name__)
            mock_tokens = None
        self.mock_tokens = mock_tokens

    def sample_from_tokens(self, ids: np.ndarray) -> object:
        """Return the sample made of the token ids ``ids``; a dataset that can serve mock data overrides this."""
        raise NotImplementedError(f"{type(self).__name__} cannot make samples from token ids")


@dataclass(kw_only=True)
class MockableDatasetConfig:
    """Base of dataset configs whose dataset can serve mock token ids instead of reading its data.

    Subclassing it gives a dataset config the ``mock`` switch. With ``mock: true`` the dataset keeps what its config
    describes (sequence length, sample fields and dtypes, number of samples, ...) but takes its token ids from
    :class:`MockTokens` instead of its files, so a recipe runs without its data and without preprocessing, for
    example to benchmark it. Each subclass's ``build`` hands :meth:`mock_tokens` to its :class:`MockableDataset`.
    """

    mock: bool = False
    """Serve mock token ids instead of reading the dataset's files."""
    mock_vocab_size: int | None = None
    """Mock token ids are below this; defaults to the tokenizer's vocabulary size."""

    def mock_tokens(self, tokenizer: PreTrainedTokenizerBase | None, length: int) -> MockTokens | None:
        """Return the token ids of the mock samples when ``mock`` is set, and None otherwise.

        They walk the vocabulary without its special tokens, which keeps padding and document boundaries out of the
        mock samples, so every position is trained on.

        Args:
            tokenizer: Runtime tokenizer of the recipe, or None when the recipe has none.
            length: Token ids per sample.

        Raises:
            ValueError: If neither ``mock_vocab_size`` nor ``tokenizer`` gives the vocabulary size.
        """
        if not self.mock:
            return None
        if tokenizer is None:
            if self.mock_vocab_size is None:
                raise ValueError(
                    "mock data needs a vocabulary size: set the dataset's mock_vocab_size or give the recipe a tokenizer"
                )
            return MockTokens(self.mock_vocab_size, length)
        vocab_size = tokenizer.vocab_size if self.mock_vocab_size is None else self.mock_vocab_size
        return MockTokens(vocab_size, length, tokenizer.all_special_ids)
