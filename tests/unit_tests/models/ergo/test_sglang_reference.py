# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Selection and unsupported-path checks; numerical proof uses the GPU oracle."""

import pytest
import torch

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.ergo import sglang_kernels
from nemo_automodel.components.models.ergo.config import ErgoConfig
from nemo_automodel.components.models.ergo.model import ErgoForCausalLM


def _config(enabled: bool = False) -> ErgoConfig:
    return ErgoConfig(
        hidden_size=512,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=128,
        num_hidden_layers=4,
        vocab_size=128,
        num_experts=256,
        first_dense_intermediate_size=512,
        moe_intermediate_size=128,
        shared_intermediate_size=512,
        max_position_embeddings=1024,
        compute_dtype="bfloat16",
        sglang_reference=enabled,
    )


def _backend() -> BackendConfig:
    return BackendConfig(attn="sdpa", linear="torch", experts="torch_mm", dispatcher="torch", rope_fusion=False)


def test_default_does_not_load_sglang(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_selected() -> None:
        pytest.fail("Default model tried to load SGLang")

    monkeypatch.setattr(sglang_kernels, "validate_sglang_source", fail_if_selected)
    with torch.device("meta"):
        model = ErgoForCausalLM(_config(), _backend())
    assert model.model.sglang_reference is None
    assert not model.config.sglang_reference


def test_selected_path_keeps_parameter_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    # Mock only installation discovery for this CPU construction test; no
    # numerical result or execution claim is made here.
    monkeypatch.setattr(sglang_kernels, "validate_sglang_source", lambda: None)
    with torch.device("meta"):
        normal = ErgoForCausalLM(_config(), _backend())
        selected = ErgoForCausalLM(_config(True), _backend())
    assert selected.model.sglang_reference is not None
    assert {k: (v.shape, v.dtype) for k, v in normal.state_dict().items()} == {
        k: (v.shape, v.dtype) for k, v in selected.state_dict().items()
    }


def test_selected_path_requires_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing() -> None:
        raise ImportError("pinned SGLang missing")

    monkeypatch.setattr(sglang_kernels, "validate_sglang_source", missing)
    with pytest.raises(ImportError, match="pinned SGLang missing"), torch.device("meta"):
        ErgoForCausalLM(_config(True), _backend())


def test_rejects_non_boolean_selector() -> None:
    with pytest.raises(ValueError, match="boolean"):
        ErgoConfig(sglang_reference="false")


def test_rejects_wrong_logits_dtype() -> None:
    with pytest.raises(ValueError, match="FP32 logits"):
        ErgoForCausalLM(_config(True), _backend(), logits_dtype=torch.bfloat16)


def test_rejects_unsupported_input_before_kernel_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sglang_kernels, "validate_sglang_source", lambda: None)
    with torch.device("meta"):
        model = ErgoForCausalLM(_config(True), _backend())
    with torch.no_grad(), pytest.raises(ValueError, match="4-divisible"):
        model(torch.zeros(1, 5, dtype=torch.long))
    with pytest.raises(ValueError, match="without training labels"):
        model(torch.zeros(1, 20, dtype=torch.long), labels=torch.zeros(1, 20, dtype=torch.long))
    with pytest.raises(ValueError, match="without attention metadata"):
        model(torch.zeros(1, 20, dtype=torch.long), attention_mask=torch.ones(1, 20))
    with pytest.raises(RuntimeError, match="forward-only"):
        model(torch.zeros(1, 20, dtype=torch.long))


def test_selected_scratch_is_discarded_when_owner_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sglang_kernels, "validate_sglang_source", lambda: None)
    with torch.device("meta"):
        model = ErgoForCausalLM(_config(True), _backend())
    engine = model.model.sglang_reference
    engine._workspace = torch.zeros(8, dtype=torch.uint8)
    engine._table = torch.ones(8, dtype=torch.float32)
    model.to("meta")
    assert engine._workspace is None
    assert engine._table is None
