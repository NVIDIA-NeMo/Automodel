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

"""Dataset configs whose dataset can serve random token ids in place of its data."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from transformers.tokenization_utils_base import PreTrainedTokenizerBase


class MockTokens:
    """Draws token ids uniformly from a vocabulary, leaving out a set of ids."""

    def __init__(self, vocab_size: int, excluded_ids: Iterable[int] = ()) -> None:
        """Set up the ids to draw from.

        Args:
            vocab_size: Token ids are drawn below this.
            excluded_ids: Ids never drawn. Ids outside the vocabulary are ignored.

        Raises:
            ValueError: If no id is left to draw.
        """
        self.allowed_ids = np.setdiff1d(np.arange(vocab_size), np.fromiter(excluded_ids, dtype=np.int64))
        if self.allowed_ids.size == 0:
            raise ValueError(f"no token id is left to draw from a vocabulary of {vocab_size}")

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """Return ``size`` int64 token ids drawn with ``rng``."""
        return self.allowed_ids[rng.integers(0, self.allowed_ids.size, size=size)]


@dataclass(kw_only=True)
class MockableDatasetConfig:
    """Base of dataset configs whose dataset can serve random token ids instead of reading its data.

    Subclassing it gives a dataset the ``mock`` switch. With ``mock: true`` the dataset keeps what its config
    describes (sequence length, sample fields and dtypes, number of samples, ...) and draws its token ids at
    random instead of reading its files, so a recipe runs without its data and without preprocessing, for
    example to benchmark it. Each subclass's ``build`` returns its mock dataset when ``mock`` is set.
    """

    mock: bool = False
    """Serve random token ids instead of reading the dataset's files."""
    mock_vocab_size: int | None = None
    """Mock token ids are drawn below this; defaults to the tokenizer's vocabulary size."""

    def mock_tokens(self, tokenizer: PreTrainedTokenizerBase | None) -> MockTokens:
        """Return the token sampler of the mock data: the vocabulary without the tokenizer's special tokens.

        Leaving out the special tokens keeps padding and document boundaries out of the mock samples, so every
        position is trained on.

        Args:
            tokenizer: Runtime tokenizer of the recipe, or None when the recipe has none.

        Raises:
            ValueError: If neither ``mock_vocab_size`` nor ``tokenizer`` gives the vocabulary size.
        """
        if tokenizer is None:
            if self.mock_vocab_size is None:
                raise ValueError(
                    "mock data needs a vocabulary size: set the dataset's mock_vocab_size or give the recipe a tokenizer"
                )
            return MockTokens(self.mock_vocab_size)
        vocab_size = tokenizer.vocab_size if self.mock_vocab_size is None else self.mock_vocab_size
        return MockTokens(vocab_size, tokenizer.all_special_ids)
