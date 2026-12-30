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

"""Track 3 sharding, lookahead, and validation invariants."""

from pathlib import Path

import numpy as np
import pytest
import torch

from nemo_automodel.components.datasets.llm.track3 import Track3Loader

pytestmark = pytest.mark.cpu_only

_CHUNK = 64 * 1024
_GLOBAL = 8 * _CHUNK


def _write_shard(path: Path, count: int, start: int) -> None:
    header = np.zeros(256, dtype="<i4")
    header[:3] = [20240520, 1, count]
    with path.open("wb") as output:
        header.tofile(output)
        for i in range(0, count, _CHUNK):
            ((np.arange(start + i, start + min(count, i + _CHUNK)) % 50257).astype("<u2")).tofile(output)


def _check(batch: dict[str, torch.Tensor], offset: int) -> None:
    expected = torch.arange(offset, offset + _CHUNK + 1) % 50257
    torch.testing.assert_close(batch["input_ids"], expected[:-1].int().view(64, 1024))
    torch.testing.assert_close(batch["labels"], expected[1:].view(64, 1024))


@pytest.mark.parametrize("world_size,rank", [(8, 0), (8, 7), (4, 2), (2, 1)])
def test_training_partitions_each_batch_then_skips_tail(tmp_path: Path, world_size: int, rank: int) -> None:
    # Exactly one extra token is deliberately insufficient for the next window.
    _write_shard(tmp_path / "fineweb_train_000002.bin", _GLOBAL + 2, 777)
    _write_shard(tmp_path / "fineweb_train_000001.bin", 3 * _GLOBAL + 1, 0)
    loader = Track3Loader(data_dir=str(tmp_path), split="train", rank=rank, world_size=world_size, steps=3)
    microbatches = 8 // world_size
    assert len(loader) == 3 * microbatches
    batches = list(loader)
    assert len(batches) == len(loader)
    for i, batch in enumerate(batches):
        step, mb = divmod(i, microbatches)
        offset = (0, _GLOBAL, 777)[step] + (rank * microbatches + mb) * _CHUNK
        _check(batch, offset)


def test_validation_partitions_one_contiguous_window_and_restarts(tmp_path: Path) -> None:
    _write_shard(tmp_path / "fineweb_val_000000.bin", 20 * _GLOBAL + 2, 19)
    loader = Track3Loader(data_dir=str(tmp_path), split="val", rank=6, world_size=8, steps=20)
    assert len(loader) == 20
    batches = list(loader)
    assert len(batches) == 20
    for index in (0, 1, 19):
        _check(batches[index], 19 + _CHUNK * (6 * 20 + index))
    _check(next(iter(loader)), 19 + _CHUNK * 6 * 20)


def test_insufficient_data_is_not_silently_repeated(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="rank"):
        Track3Loader(data_dir=str(tmp_path), split="train", rank=0, world_size=3, steps=2)
    _write_shard(tmp_path / "fineweb_train_000001.bin", _GLOBAL + 2, 0)
    loader = Track3Loader(data_dir=str(tmp_path), split="train", rank=0, world_size=8, steps=2)
    with pytest.raises(RuntimeError, match="Missing FineWeb"):
        list(loader)
