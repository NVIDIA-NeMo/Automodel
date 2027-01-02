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

"""The data settings Lafa training refuses."""

import pytest

from nemo_automodel.components.models.lafa.data_checks import check_lafa_data_settings

pytestmark = pytest.mark.cpu_only

GOOD = {
    "block_size": 4,
    "pad_block_size": None,
    "supervise_padding": False,
    "pad_seq_len_divisible": 8,
    "seq_length": 512,
    "packed_loaders": [],
    "header_supervising_datasets": [],
}


def test_good_settings_pass():
    check_lafa_data_settings(**GOOD)
    check_lafa_data_settings(**{**GOOD, "seq_length": None})


@pytest.mark.parametrize(
    "change, match",
    [
        ({"header_supervising_datasets": ["training"]}, "mask_generation_prompt: true` on the training"),
        ({"pad_block_size": 4}, "dllm.pad_block_size"),
        ({"supervise_padding": True}, "dllm.supervise_padding: false"),
        ({"pad_seq_len_divisible": None}, "dllm.pad_seq_len_divisible"),
        ({"pad_seq_len_divisible": 6}, "got 6"),
        ({"seq_length": 510}, "got 510"),
        ({"packed_loaders": ["validation 'default'"]}, "sequence packing off for the validation 'default'"),
    ],
)
def test_each_bad_setting_is_refused(change, match):
    with pytest.raises(ValueError, match=match):
        check_lafa_data_settings(**{**GOOD, **change})


def test_every_problem_is_listed_at_once():
    with pytest.raises(ValueError) as error:
        check_lafa_data_settings(**{**GOOD, "pad_block_size": 4, "supervise_padding": True})

    assert "pad_block_size" in str(error.value) and "supervise_padding" in str(error.value)
