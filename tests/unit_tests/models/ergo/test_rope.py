# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RoPE cache lifecycle checks."""

from copy import deepcopy

import torch

from nemo_automodel.components.models.ergo.model import ErgoForCausalLM
from tests.unit_tests.models.ergo.test_model import backend, tiny_config


def test_model_shares_one_rope_cache_without_checkpoint_changes() -> None:
    model = ErgoForCausalLM(tiny_config(), backend=backend())
    model.initialize_weights(torch.device("cpu"), torch.float32)
    caches = [layer.attention.rotary_frequencies for layer in model.model.layers.values()]
    assert all(cache is caches[0] for cache in caches)
    keys = set(model.state_dict())
    model(torch.tensor([[2, 3, 5]]))
    assert set(model.state_dict()) == keys
    assert not any("rotary" in key for key in keys)
    # Pipeline stage copies share within the copy, never across model instances.
    copied = deepcopy(model)
    copied_caches = [layer.attention.rotary_frequencies for layer in copied.model.layers.values()]
    assert all(cache is copied_caches[0] for cache in copied_caches)
    assert copied_caches[0] is not caches[0]
    restored = ErgoForCausalLM(tiny_config(), backend=backend())
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(
        restored(torch.tensor([[2, 3, 5]])).logits, model(torch.tensor([[2, 3, 5]])).logits, rtol=0, atol=0
    )


def test_long_positions_use_execution_device_fp32_table() -> None:
    """SGLang's FP32 angles intentionally differ from the old FP64 CPU table."""
    from nemo_automodel.components.models.ergo.rope import ErgoRotaryFrequencies

    config = tiny_config(hidden_size=64, head_dim=16, max_position_embeddings=1_000_010)
    cache = ErgoRotaryFrequencies(config)
    positions = torch.tensor([[0, 519, 130_000, 1_000_000]])
    actual = cache(positions)
    inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, 16, 2).float() / 16))
    angles = torch.einsum("i,j->ij", torch.arange(config.max_position_embeddings).float(), inv_freq)
    expected = torch.complex(angles.cos(), angles.sin())[positions]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    old_angles = positions.double().unsqueeze(-1) * inv_freq.double()
    old = torch.polar(torch.ones_like(old_angles), old_angles).to(torch.complex64)
    assert not torch.equal(actual, old)
    cache.to(dtype=torch.bfloat16)
    assert cache._device_frequencies is None
    assert cache(positions).dtype == torch.complex64
