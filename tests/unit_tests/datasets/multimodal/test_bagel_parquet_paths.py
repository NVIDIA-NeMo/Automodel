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

"""Tests for BAGEL parquet shard discovery."""

import os
import re
from pathlib import Path

import pytest

from nemo_automodel.components.datasets.multimodal.parquet_utils import get_parquet_data_paths


@pytest.mark.parametrize("num_paths", [2, 6])
def test_selected_files_do_not_depend_on_listing_order(tmp_path, monkeypatch, num_paths):
    names = [f"part-{i}.parquet" for i in range(4)]
    selected = []
    for listing in (names, names[::-1]):
        monkeypatch.setattr(os, "listdir", lambda _, listing=listing: [*listing, "_SUCCESS"])
        selected.append(get_parquet_data_paths([str(tmp_path)], [num_paths]))

    assert selected[0] == selected[1]
    assert len(selected[0]) == num_paths
    assert set(selected[0]) == {str(tmp_path / name) for name in names[:num_paths]}


def test_folder_without_parquet_files_is_named_in_the_error(tmp_path: Path) -> None:
    (tmp_path / "part-0.parquet.tmp").touch()

    with pytest.raises(FileNotFoundError, match=re.escape(f"No .parquet files found in {tmp_path}")):
        get_parquet_data_paths([str(tmp_path)], [2])
