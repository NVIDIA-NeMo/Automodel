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


def test_logits_do_not_depend_on_absolute_position() -> None:
    """Local layers see relative positions and global layers none, so a common offset must not change the output."""
    config = tiny_config(hidden_size=64, head_dim=16, max_position_embeddings=1_048_576)
    model = ErgoForCausalLM(config, backend=backend())
    model.initialize_weights(torch.device("cpu"), torch.float32)
    ids = torch.tensor([[2, 3, 5, 7, 11, 13, 17, 19]])
    positions = torch.arange(ids.shape[1]).unsqueeze(0)
    reference = model(ids, position_ids=positions).logits
    for offset in (130_000, 1_000_000):
        shifted = model(ids, position_ids=positions + offset).logits
        torch.testing.assert_close(shifted, reference, rtol=1e-4, atol=1e-5)
