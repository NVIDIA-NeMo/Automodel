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

"""Pack groups keep the copies of a record in different packs, and packs can be ordered by their cost."""

import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from nemo_automodel.components.datasets.vlm.datasets import MetaDatasetConfig, MetaSamples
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


def _bins(raw: list[dict], groups: int, **options: int) -> list[list[int]]:
    config = NeatPackConfig(pack_size=160, drop_long_samples=True, pack_groups=groups, **options)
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


@pytest.mark.parametrize("groups", [1, 16])
@pytest.mark.parametrize("balance_media_tokens", [True, False])
def test_packs_can_be_ordered_by_attention_work(groups: int, balance_media_tokens: bool) -> None:
    raw = _raw(400)
    bins = _bins(raw, groups, match_attention_work=True, balance_media_tokens=balance_media_tokens)
    work = [sum((len(raw[i]["conversation"][0]["content"]) - 1) ** 2 for i in pack) for pack in bins]
    assert work == sorted(work) and work[0] < work[-1]
    # Only the order changes, not what is packed together.
    assert sorted(map(sorted, bins)) == sorted(map(sorted, _bins(raw, groups)))


@pytest.mark.parametrize("groups", [1, 16])
def test_a_cap_keeps_the_same_packs_in_either_order(groups: int) -> None:
    raw = _raw(400)
    capped = _bins(raw, groups, max_packs=50)
    by_work = _bins(raw, groups, max_packs=50, match_attention_work=True)
    assert len(capped) == 50 and by_work != capped
    assert sorted(map(sorted, by_work)) == sorted(map(sorted, capped))


def _meta_bins(meta: MetaSamples, groups: int) -> list[list[int]]:
    config = NeatPackConfig(pack_size=400, drop_long_samples=True, pack_groups=groups)
    inner = SimpleNamespace(inject_fake_images=False)
    packs = config.build(
        dataset=inner, padding_idx=0, ds_raw=meta.samples, processor=_MetaCounter(), record_ids=meta.record_ids
    )
    return packs.bins


class _MetaCounter:
    """Counts the characters of a meta dataset's text items."""

    def estimate_packed_tokens(self, conversation):
        return sum(len(item["text"]) for message in conversation for item in message["content"]), 0


@pytest.mark.parametrize("ratio", [2, 2.5, 5])
@pytest.mark.parametrize("suffix", ["jsonl", "json"])
@pytest.mark.parametrize("ranks", [1, 3])
@pytest.mark.parametrize("shard_data", [False, True])
def test_directly_loaded_copies_go_to_different_packs(
    tmp_path: Path, ratio: float, suffix: str, ranks: int, shard_data: bool
) -> None:
    """Direct loading repeats whole files, or neighboring lines, depending on the format and the ranks."""
    rng = random.Random(1)
    entries = {}
    for name in ("a", "b"):
        rows = [
            {
                "conversation": [
                    {"role": "user", "content": [{"type": "text", "text": f"{name}{i} " + "x" * rng.randint(1, 60)}]},
                    {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
                ]
            }
            for i in range(60)
        ]
        text = json.dumps(rows) if suffix == "json" else "".join(json.dumps(row) + "\n" for row in rows)
        (tmp_path / f"{name}.{suffix}").write_text(text)
        entries[name] = {"file_name": f"{name}.{suffix}", "sample_ratio": ratio}
    (tmp_path / "meta.json").write_text(json.dumps(entries))
    config = MetaDatasetConfig(str(tmp_path / "meta.json"), shard_data=shard_data)
    seen = 0
    for rank in range(ranks):
        meta = config.build_samples(rank=rank, world_size=ranks)
        texts = [sample["conversation"][0]["content"][0]["text"] for sample in meta.samples]
        # A record's number is shared by its copies and nothing else.
        assert len(set(zip(meta.record_ids, texts))) == len(set(texts)) == len(set(meta.record_ids))
        bins = _meta_bins(meta, math.ceil(ratio))
        assert sorted(i for pack in bins for i in pack) == list(range(len(texts)))
        assert all(len({texts[i] for i in pack}) == len(pack) for pack in bins)
        seen += len(texts)
    assert seen >= 100 * ratio


def test_record_ids_must_match_the_samples() -> None:
    config = NeatPackConfig(pack_size=160, pack_groups=2)
    inner = SimpleNamespace(inject_fake_images=False)
    with pytest.raises(ValueError, match="one number for each of its samples"):
        config.build(dataset=inner, padding_idx=0, ds_raw=_raw(2), processor=_Counter(), record_ids=[0])


def test_more_groups_than_samples() -> None:
    assert sorted(i for pack in _bins(_raw(1), 64) for i in pack) == list(range(COPIES))


def test_pack_groups_must_be_positive() -> None:
    with pytest.raises(ValueError, match="pack_groups"):
        NeatPackConfig(pack_groups=0)
