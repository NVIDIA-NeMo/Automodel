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

"""Tests for ``limit_dataset_samples`` on splits that already have a slice."""

import json
from pathlib import Path

import pytest
from datasets import Dataset, load_dataset

from nemo_automodel.components.datasets.llm import hellaswag, seq_cls
from nemo_automodel.components.datasets.vlm import datasets as vlm_datasets


@pytest.mark.parametrize("split, expected_rows", [("train", 2), ("train[:3]", 3), ("train[50%:]", 5)])
@pytest.mark.parametrize("name", ["hellaswag", "glue_mrpc", "cord_v2", "spider"])
def test_limit_with_sliced_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, split: str, expected_rows: int
) -> None:
    """The real ``datasets`` split parser accepts the split, and an explicit slice wins over the limit."""
    data_file = tmp_path / "data.jsonl"
    data_file.write_text("".join(json.dumps({"id": i}) + "\n" for i in range(10)))

    class Loaded(Exception):
        """Carries the loaded rows out, since the preprocessing after the load is not under test."""

    def load(*args: str, split: str, **kwargs: object) -> Dataset:
        raise Loaded(len(load_dataset("json", data_files=str(data_file), split=split, cache_dir=str(tmp_path))))

    for module in (hellaswag, seq_cls, vlm_datasets):
        monkeypatch.setattr(module, "load_dataset", load)
    build = {
        "hellaswag": lambda **kwargs: hellaswag.HellaSwag("ignored", None, **kwargs),
        "glue_mrpc": lambda **kwargs: seq_cls.GLUE_MRPC(None, **kwargs),
        "cord_v2": vlm_datasets.make_cord_v2_dataset,
        "spider": vlm_datasets.make_spider_dataset,
    }[name]

    with pytest.raises(Loaded) as loaded:
        build(split=split, limit_dataset_samples=2)

    assert loaded.value.args == (expected_rows,)
