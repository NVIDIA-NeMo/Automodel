# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures of the Ergo unit tests."""

import pytest
import torch

from tests.unit_tests._peft.test_lora_expert_post_transform import _cpu_grouped_mm


@pytest.fixture(autouse=True)
def cpu_grouped_mm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the grouped GEMM expert path on CPU; ``torch._grouped_mm`` rejects these small CPU operands."""
    monkeypatch.setattr(torch, "_grouped_mm", _cpu_grouped_mm)
