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
