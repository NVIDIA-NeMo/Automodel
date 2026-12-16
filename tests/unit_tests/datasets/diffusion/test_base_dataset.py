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

import json
from pathlib import Path
from typing import Any

import pytest

from nemo_automodel.components.datasets.diffusion.base_dataset import BaseMultiresolutionDataset
from nemo_automodel.components.datasets.diffusion.sampler import SequentialBucketSampler

pytestmark = pytest.mark.cpu_only


class _TestDataset(BaseMultiresolutionDataset):
    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.metadata[idx]


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize(
    ("manifest", "shard", "match"),
    [
        ({"shards": None}, [], r"metadata\.json.*shards"),
        ({"shards": [5]}, [], r"metadata\.json.*shards.*string"),
        ({"shards": []}, [], r"No metadata records.*metadata\.json"),
        ({"shards": ["shard.json"]}, [], r"No metadata records.*metadata\.json"),
        ({"shards": ["shard.json"]}, {"sample": {}}, r"shard\.json.*list"),
        ({"shards": ["shard.json"]}, [[]], r"record 0.*shard\.json.*dict"),
        ({"shards": ["shard.json"]}, [{}], r"record 0.*shard\.json.*crop_resolution"),
        (
            {"shards": ["shard.json"]},
            [{"bucket_resolution": [64, 64]}, {"crop_resolution": [64, 64]}],
            r"record 1.*shard\.json.*bucket_resolution",
        ),
        ({"shards": ["shard.json"]}, [{"crop_resolution": [64]}], r"record 0.*shard\.json.*crop_resolution"),
    ],
)
def test_invalid_metadata_raises_value_error(tmp_path: Path, manifest: object, shard: object, match: str) -> None:
    _write_json(tmp_path / "metadata.json", manifest)
    _write_json(tmp_path / "shard.json", shard)

    with pytest.raises(ValueError, match=match):
        _TestDataset(str(tmp_path))


def test_bucket_grouping_order_and_info(tmp_path: Path) -> None:
    first_row = {"crop_resolution": [128, 128], "cache_file": "sample_0.pt"}
    _write_json(tmp_path / "metadata.json", {"shards": ["shard_0.json", "shard_1.json"]})
    _write_json(tmp_path / "shard_0.json", [first_row, {"crop_resolution": [32, 64], "aspect_ratio": 0.5}])
    _write_json(
        tmp_path / "shard_1.json",
        [{"crop_resolution": [64, 32], "aspect_ratio": 2.0}, {"crop_resolution": [128, 128]}],
    )

    dataset = _TestDataset(str(tmp_path))

    assert len(dataset) == 4
    assert dataset[0] == first_row
    assert dataset.sorted_bucket_keys == [("tall", (32, 64)), ("wide", (64, 32)), ("square", (128, 128))]
    assert dataset.bucket_groups[("square", (128, 128))]["indices"] == [0, 3]
    assert dataset.bucket_groups[("square", (128, 128))]["resolution"] == (128, 128)
    assert dataset.get_bucket_info() == {
        "total_buckets": 3,
        "buckets": {"square/128x128": 2, "tall/32x64": 1, "wide/64x32": 1},
    }


def test_legacy_resolution_tail_keeps_separate_buckets(tmp_path: Path) -> None:
    _write_json(tmp_path / "metadata.json", {"shards": ["shard.json"]})
    _write_json(
        tmp_path / "shard.json",
        [
            {"bucket_resolution": [64, 64, "legacy_a"]},
            {"bucket_resolution": [64, 64, "legacy_b"]},
        ],
    )

    dataset = _TestDataset(str(tmp_path))
    first_key = ("square", (64, 64, "legacy_a"))
    second_key = ("square", (64, 64, "legacy_b"))

    assert dataset.sorted_bucket_keys == [first_key, second_key]
    assert dataset.bucket_groups[first_key]["indices"] == [0]
    assert dataset.bucket_groups[first_key]["resolution"] == (64, 64)
    assert dataset.bucket_groups[second_key]["indices"] == [1]
    assert dataset.bucket_groups[second_key]["resolution"] == (64, 64)

    sampler = SequentialBucketSampler(
        dataset,
        base_batch_size=2,
        drop_last=False,
        shuffle_buckets=False,
        shuffle_within_bucket=False,
        num_replicas=1,
        rank=0,
    )

    assert list(sampler) == [[0], [1]]
    assert sampler.get_batch_info(0) == {
        "bucket_key": first_key,
        "resolution": (64, 64),
        "batch_size": 2,
        "aspect_name": "square",
    }
    assert sampler.get_batch_info(1) == {
        "bucket_key": second_key,
        "resolution": (64, 64),
        "batch_size": 2,
        "aspect_name": "square",
    }
