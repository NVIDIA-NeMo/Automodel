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

"""Neat packing plans the same packs however many processes estimate the lengths."""

import multiprocessing
import os
import random
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace

import pytest

from nemo_automodel.components.datasets.vlm.neat_packing_vlm import NeatPackConfig

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="needs process forking"),
]


def _raw(count: int) -> list[dict]:
    rng = random.Random(0)
    return [
        {
            "conversation": [{"role": "user", "content": "x" * rng.randint(1, 90)}],
            "chat_template_kwargs": {"extra": index % 3},
        }
        for index in range(count)
    ]


class _Counter:
    """Processor stub that counts characters, plus each sample's own option."""

    def __init__(self) -> None:
        self.parent = os.getpid()
        self.calls_here = 0

    def estimate_packed_tokens(self, conversation, extra):
        self.calls_here += 1
        text = conversation[0]["content"]
        if text == "bad":
            raise ValueError("bad sample")
        if text == "die" and os.getpid() != self.parent:
            os._exit(1)
        return len(text) + extra, len(text) % 4


def _bins(raw: list[dict], processor: object, workers: int, **options) -> list[list[int]]:
    config = NeatPackConfig(pack_size=80, drop_long_samples=True, length_workers=workers, **options)
    inner = SimpleNamespace(inject_fake_images=False)
    return config.build(dataset=inner, padding_idx=0, ds_raw=raw, processor=processor).bins


@pytest.mark.parametrize("count", [1, 5, 1000])
@pytest.mark.parametrize("exact", [True, False])
def test_packs_do_not_depend_on_the_number_of_workers(count: int, exact: bool) -> None:
    raw = _raw(count)
    serial, parallel = (_Counter(), _Counter()) if exact else (None, None)
    expected = _bins(raw, serial, 0)
    assert _bins(raw, parallel, 3) == expected
    if exact:
        assert serial.calls_here == count
        # One sample is not worth a process; otherwise the parent counts nothing itself.
        assert parallel.calls_here == (1 if count == 1 else 0)


def test_a_failing_sample_raises_as_in_one_process() -> None:
    raw = _raw(50)
    raw[20]["conversation"][0]["content"] = "bad"
    for workers in (0, 2):
        with pytest.raises(ValueError, match="bad sample"):
            _bins(raw, _Counter(), workers)


def test_a_killed_worker_raises_instead_of_hanging() -> None:
    raw = _raw(50)
    raw[20]["conversation"][0]["content"] = "die"
    with pytest.raises(BrokenProcessPool):
        _bins(raw, _Counter(), 2)


def test_negative_workers_are_rejected() -> None:
    with pytest.raises(ValueError, match="length_workers must not be negative"):
        NeatPackConfig(length_workers=-1)
