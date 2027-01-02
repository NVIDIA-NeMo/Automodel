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

"""Tests for the random state used by the mock LLM datasets."""

import random
from collections.abc import Callable

import pytest

from nemo_automodel.components.datasets.llm.mock import build_unpacked_dataset
from nemo_automodel.components.datasets.llm.mock_packed import build_packed_dataset
from nemo_automodel.components.datasets.llm.mock_seq_cls import MockSequenceClassificationDataset


@pytest.mark.parametrize(
    "build", [build_unpacked_dataset, build_packed_dataset, MockSequenceClassificationDataset], ids=lambda f: f.__name__
)
def test_mock_dataset_keeps_global_random_state(build: Callable[..., object]) -> None:
    """Building a dataset must not rewind the RNG that the recipe seeded for the rest of the process."""
    random.seed(1234)
    state = random.getstate()

    rows = [build(seed=0)[i]["input_ids"] for i in range(3)]

    assert random.getstate() == state
    random.seed(99)
    assert [build(seed=0)[i]["input_ids"] for i in range(3)] == rows
    assert [build(seed=1)[i]["input_ids"] for i in range(3)] != rows
