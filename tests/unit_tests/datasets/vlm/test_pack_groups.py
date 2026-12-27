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

"""Pack groups keep the copies of a record in different packs."""

import random
from types import SimpleNamespace

import pytest

from nemo_automodel.components.datasets.vlm.neat_packing_vlm import NeatPackConfig

pytestmark = pytest.mark.cpu_only
COPIES = 5


class _Counter:
    """Processor stub that counts characters; a third of the records have media tokens."""

    def estimate_packed_tokens(self, conversation):
        length = len(conversation[0]["content"])
        return length, length // 2 if length % 3 == 0 else 0


def _raw(records: int) -> list[dict]:
    """Records of up to 200 characters, each with its copies next to it, as a meta dataset orders them."""
    rng = random.Random(0)
    lines = [{"conversation": [{"role": "user", "content": "x" * rng.randint(2, 200)}]} for _ in range(records)]
    return [line for line in lines for _ in range(COPIES)]


def _bins(raw: list[dict], groups: int) -> list[list[int]]:
    config = NeatPackConfig(pack_size=160, drop_long_samples=True, pack_groups=groups)
    inner = SimpleNamespace(inject_fake_images=False)
    return config.build(dataset=inner, padding_idx=0, ds_raw=raw, processor=_Counter()).bins


def _packs_with_repeats(bins: list[list[int]]) -> int:
    return sum(len({i // COPIES for i in pack}) < len(pack) for pack in bins)


@pytest.mark.parametrize("groups", [COPIES, 16])
def test_copies_of_a_record_go_to_different_packs(groups: int) -> None:
    raw = _raw(400)
    one, grouped = _bins(raw, 1), _bins(raw, groups)
    assert _packs_with_repeats(one) > 0
    assert _packs_with_repeats(grouped) == 0
    # The same samples are packed, once each, within the pack size, and in few more packs.
    assert sorted(i for pack in grouped for i in pack) == sorted(i for pack in one for i in pack)
    lengths = [len(sample["conversation"][0]["content"]) - 1 for sample in raw]
    assert max(sum(lengths[i] for i in pack) for pack in grouped) <= 160
    assert len(grouped) <= 1.05 * len(one)
    # Packs stay in order of their media tokens, so that ranks get similar visual work.
    media = [sum(_Counter().estimate_packed_tokens(raw[i]["conversation"])[1] for i in pack) for pack in grouped]
    assert media == sorted(media)


def test_more_groups_than_samples() -> None:
    assert sorted(i for pack in _bins(_raw(1), 64) for i in pack) == list(range(COPIES))


def test_pack_groups_must_be_positive() -> None:
    with pytest.raises(ValueError, match="pack_groups"):
        NeatPackConfig(pack_groups=0)
