# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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


"""Regression test: corrupt_mix leaves already-masked clean tokens out of noise_mask."""

import torch

from nemo_automodel.components.datasets.dllm.corruption import corrupt_mix


def test_corrupt_mix_excludes_clean_mask_tokens_from_noise_mask():
    """Absorbing an already-masked token leaves it unchanged and must keep noise_mask False."""
    mask_token_id = 99
    input_ids = torch.full((1, 16), mask_token_id, dtype=torch.long)
    loss_mask = torch.ones_like(input_ids)

    noisy, noise_mask = corrupt_mix(
        input_ids=input_ids,
        loss_mask=loss_mask,
        mask_prob=torch.tensor([1.0]),
        uniform_prob=torch.tensor([0.0]),
        mask_token_id=mask_token_id,
        vocab_size=128,
    )
    assert torch.equal(noisy, input_ids)
    assert not noise_mask.any()
    assert torch.equal(noise_mask, noisy != input_ids)
