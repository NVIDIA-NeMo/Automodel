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

from nemo_automodel.components.datasets.multimodal.distributed_iterable import DistributedIterableDataset


def test_resume_state_round_trips_without_aliasing():
    saved = DistributedIterableDataset("demo", num_workers=2)
    status = [3, 1, 7]
    saved._set_worker_resume_data_status(1, status)
    status[0] = 99

    restored = DistributedIterableDataset("demo", num_workers=2)
    restored.load_state_dict(saved.state_dict())

    assert restored.state_dict() == {"data_status": [None, [3, 1, 7]]}
    assert restored._get_worker_data_status(0) is None
    assert restored._get_worker_data_status(1) == [3, 1, 7]


def test_set_epoch_shards_path_pairs_without_overlap():
    paths = [(f"{i}.jsonl", "images") for i in range(5)]
    shards = []
    for rank in range(2):
        dataset = DistributedIterableDataset("demo", local_rank=rank, world_size=2)
        dataset.data_paths = list(paths)
        dataset.set_epoch(0)
        shards.append(dataset.data_paths_per_rank)

    assert [len(shard) for shard in shards] == [2, 2]
    assert len(set(shards[0] + shards[1])) == 4
