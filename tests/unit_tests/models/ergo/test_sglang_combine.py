# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cancellation-sensitive check of DeepEP's native last-slot rank deduplication."""

import importlib.util

import pytest
import torch

from nemo_automodel.components.models.ergo.sglang_combine import DeepEPCombine


@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("deep_ep") is None,
    reason="Requires pinned DeepEP on SM100",
)
def test_native_combine_retains_last_route_slot() -> None:
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("SM100 reference only")
    with torch.no_grad():
        # Three distinct owners, then duplicates of owner 0: the retained
        # order is 1,2,0. Rank-order reduction loses the unit before cancellation.
        ids = torch.tensor([[0, 16, 32, 0, 0, 0, 0, 0]], device="cuda")
        partials = torch.zeros(16, 1, 512, dtype=torch.bfloat16, device="cuda")
        partials[0] = 2**24
        partials[1] = 1
        partials[2] = -(2**24)
        actual = DeepEPCombine()(partials, ids, 256)
        expected = (partials[1].float() + partials[2].float() + partials[0].float()).bfloat16()
        wrong = (partials[0].float() + partials[1].float() + partials[2].float()).bfloat16()
        assert torch.equal(actual, expected)
        assert not torch.equal(actual, wrong)


@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("deep_ep") is None,
    reason="Requires pinned DeepEP on SM100",
)
def test_native_combine_one_and_two_owner_bypass() -> None:
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("SM100 reference only")
    with torch.no_grad():
        torch.manual_seed(13)
        partials = torch.randn(16, 2, 512, device="cuda", dtype=torch.bfloat16)
        ids = torch.tensor([[0] * 8, [0, 16] * 4], device="cuda")
        actual = DeepEPCombine()(partials, ids, 256)
        expected = torch.stack([partials[0, 0], (partials[0, 1].float() + partials[1, 1].float()).bfloat16()])
        assert torch.equal(actual, expected)
        with pytest.raises(ValueError, match="valid integer"):
            DeepEPCombine()(partials, ids - 1, 256)
