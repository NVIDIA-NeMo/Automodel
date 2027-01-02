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

"""Tests for resuming BAGEL interleaved parquet datasets."""

from itertools import islice

import pyarrow as pa
import pyarrow.parquet as pq

from nemo_automodel.components.datasets.multimodal.interleave import ParquetStandardIterableDataset


class _RowDataset(ParquetStandardIterableDataset):
    def parse_row(self, row):
        return {"value": int(row["value"])}


def test_resume_reads_whole_row_group_after_an_unreadable_one(tmp_path, monkeypatch):
    path = str(tmp_path / "data.parquet")
    pq.write_table(pa.table({"value": list(range(8))}), path, row_group_size=4)
    # Resume after row 1 of the first row group in this rank's order.
    dataset = _RowDataset(
        dataset_name="edit",
        transform=None,
        tokenizer=None,
        vit_transform=None,
        data_dir_list=[str(tmp_path)],
        num_used_data=[1],
        parquet_info={path: {"num_row_groups": 2}},
        data_status=[[0, 1]],
    )
    unreadable = dataset.data_paths_per_rank[0][1]
    read_row_group = pq.ParquetFile.read_row_group

    def fail_on_unreadable(self, index, *args, **kwargs):
        if index == unreadable:
            raise OSError("corrupt row group")
        return read_row_group(self, index, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", fail_on_unreadable)

    indexes = [sample["data_indexes"]["data_indexes"] for sample in islice(dataset, 4)]

    assert indexes == [[1, 0], [1, 1], [1, 2], [1, 3]]
