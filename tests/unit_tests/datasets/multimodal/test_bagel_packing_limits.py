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

"""Regression tests for BAGEL sample length limits."""

from unittest.mock import patch

from nemo_automodel.components.datasets.multimodal.packing import BagelDatasetConfig, PackedDataset


def _text_sample(size: int) -> dict:
    return {
        "data_indexes": size,
        "num_tokens": size,
        "sequence_plan": [{"type": "text", "enable_cfg": 0, "loss": 0, "special_token_loss": 0}],
        "text_ids_list": [list(range(size))],
        "image_tensor_list": [],
    }


def test_mandatory_group_accepts_exact_limit() -> None:
    # Each text segment adds two special tokens, bringing the lengths to 7, 6, 3 and 3.
    # A finite stream exposes a skipped boundary sample without waiting for a timeout.
    samples = [_text_sample(size) for size in (5, 4, 1, 1)]
    with patch.object(PackedDataset, "build_datasets", return_value=([samples], [True], [1])):
        dataset = PackedDataset(
            data_config=BagelDatasetConfig(),
            tokenizer=None,
            special_tokens={"bos_token_id": 10, "eos_token_id": 11},
            local_rank=0,
            world_size=1,
            num_workers=1,
            expected_num_tokens=6,
            max_num_tokens_per_sample=6,
            max_num_tokens=12,
            dataset_info={},
        )

    rng = dataset._rng_state_dict()
    try:
        batch = next(iter(dataset))
    finally:
        dataset._load_rng_state_dict(rng)

    assert batch["sample_lens"] == [6, 3]
    assert batch["batch_data_indexes"] == [4, 1]
