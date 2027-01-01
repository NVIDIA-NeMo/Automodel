# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""River-1 checkpoint geometry, precision, and native training outputs."""

from pathlib import Path

import pytest
import torch

from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.model import River1ForCausalLM
from tests.unit_tests.models.river1.test_engram import _asset

pytestmark = pytest.mark.cpu_only


def test_released_checkpoint_layout_on_meta() -> None:
    """Guard the shapes and precision of the complete released model without allocating its tables."""
    config = River1Config(
        dtype="bfloat16",
        engram_config={
            "layers": [1, 30],
            "dim": 160,
            "heads": 8,
            "max_ngram": 4,
            "table_rows": {"1": 733337300, "30": 733351712},
        },
    )
    with torch.device("meta"):
        model = River1ForCausalLM(config)
    state = model.state_dict_adapter.to_hf(model.state_dict())
    assert len(state) == 2949
    assert all(weight.is_meta for weight in state.values())
    assert state["layers.1.engram.table"].shape == (733337300, 160)
    assert state["layers.30.engram.table"].shape == (733351712, 160)
    assert state["layers.0.mlp.expert_mlp.w_gate"].shape == (1536, 4096, 2048)
    assert state["layers.0.mlp.router"].dtype == torch.float32
    assert state["layers.1.mlp.router"].dtype == torch.bfloat16
    assert state["layers.30.mlp.router_bias"].dtype == torch.float32
    assert state["layers.61.attn.mhc.projection"].dtype == torch.float32
    assert sum(t.numel() for t in state.values() if t.dtype == torch.float32) == 110330137
    assert sum(t.numel() for t in state.values() if t.dtype == torch.bfloat16) == 2661390325888


def test_meta_initialization_and_training_outputs(tmp_path: Path, tiny_config: River1Config) -> None:
    torch.manual_seed(41)
    _asset(tmp_path / "engram.json")
    tiny_config.name_or_path = str(tmp_path)
    tiny_config.dtype = torch.float32
    with torch.device("meta"):
        model = River1ForCausalLM(tiny_config)
    model.to_empty(device="cpu")
    model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.float32)
    tokens = torch.tensor([[1, 7, 6, 3, 9, 2]])
    out = model(tokens, output_hidden_states=True)
    assert out.hidden_states.shape == (1, 6, tiny_config.hidden_size)
    assert out.logits.shape == (1, 6, tiny_config.vocab_size)
    torch.testing.assert_close(model(tokens, logits_to_keep=2), out.logits[:, -2:])
    torch.testing.assert_close(model(tokens, logits_to_keep=torch.tensor([1, 4])), out.logits[:, [1, 4]])
    assert torch.isfinite(out.logits).all()
    out.logits.square().mean().backward()
    for param in (
        model.get_input_embeddings().weight,
        model.model.layers["1"].engram.table.weight,
        model.get_output_embeddings().weight,
    ):
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0


def test_unsupported_weight_tying(tiny_config: River1Config) -> None:
    tiny_config.tie_word_embeddings = True
    with pytest.raises(NotImplementedError, match="tie_word_embeddings=True"):
        River1ForCausalLM(tiny_config)
