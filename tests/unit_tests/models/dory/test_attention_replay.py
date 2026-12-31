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

"""Gradient and lifetime tests for packed full-attention checkpoint replay."""

import weakref
from collections import Counter
from typing import cast

import pytest
import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.dory.attention_replay import AttentionReplay
from nemo_automodel.components.models.dory.model import DoryAttention, DoryBlock, DoryForCausalLM
from tests.unit_tests.models.dory.test_dory_model import tiny_config


@pytest.mark.cpu_only
def test_replay_releases_projected_inputs_and_can_repeat_backward() -> None:
    """Use operations that save input aliases and auxiliary tensors for backward."""
    torch.manual_seed(19)
    x = torch.randn(5, 3, 4, requires_grad=True)
    baseline = x.detach().clone().requires_grad_()
    upstream = torch.randn_like(x)
    projections = []
    calls = []

    def block(h: Tensor, replay: AttentionReplay | None) -> Tensor:
        q, k, v = h * 2, h + 1, -h
        projections.append([weakref.ref(t.untyped_storage()) for t in (q, k, v)])

        def attend() -> Tensor:
            calls.append(1)
            return (q * k).softmax(-1) * v

        output = attend() if replay is None else replay(q, k, v, attend)
        return output.sin()

    expected = block(baseline, None)
    expected.backward(upstream)
    calls.clear()
    projections.clear()
    actual = checkpoint(block, x, AttentionReplay(), use_reentrant=False)
    torch.testing.assert_close(actual, expected)
    assert all(ref() is None for ref in projections[0])
    for retain in (True, False):
        actual.backward(upstream, retain_graph=retain)
        torch.testing.assert_close(x.grad, baseline.grad)
        x.grad = None
    assert len(calls) == 1
    assert len(projections) == 3
    assert all(ref() is None for triplet in projections for ref in triplet)


@pytest.mark.cpu_only
def test_full_attention_cache_requires_grouped_te_attention() -> None:
    """A cache without a grouped checkpoint and a TE backend cannot save attention work."""
    with pytest.raises(ValueError, match="checkpoint_group_size"):
        DoryForCausalLM(tiny_config(), cache_full_attention=True)
    with pytest.raises(ValueError, match="backend.attn"):
        DoryForCausalLM(tiny_config(), checkpoint_group_size=2, cache_full_attention=True)


@pytest.mark.run_only_on("GPU")
@pytest.mark.parametrize("free_layers", [0, 2])
def test_packed_te_replay_matches_grouped_checkpoint_gradients(free_layers: int) -> None:
    """Compare three recurrent visits to uncached TE with a nonuniform upstream gradient."""
    pytest.importorskip("transformer_engine.pytorch")
    torch.manual_seed(349)
    config = tiny_config(n_recurrent_loops=3, hidden_size=256, intermediate_size=512, head_dim=64)
    backend = BackendConfig(attn="te", linear="te", rope_fusion=False)
    model = DoryForCausalLM(
        config,
        backend=backend,
        checkpoint_group_size=2,
        checkpoint_free_layers=free_layers,
        cache_full_attention=True,
    )
    cast(torch.nn.Module, model).to(device="cuda", dtype=torch.bfloat16)
    model.train()
    ids = torch.randint(0, config.vocab_size, (256,), device="cuda")
    positions = torch.cat([torch.arange(n, device="cuda") for n in (64, 192)])
    offsets = torch.tensor([0, 64, 256], device="cuda", dtype=torch.int32)
    upstream = torch.randn(1, 256, config.vocab_size, device="cuda", dtype=torch.bfloat16)
    calls: Counter[int] = Counter()

    def record(index: int) -> None:
        calls[index] += 1

    for layer in model.backbone.layers:
        assert isinstance(layer, DoryBlock)
        if isinstance(layer.mixer, DoryAttention):
            assert isinstance(layer.mixer.te_attn, torch.nn.Module)
            layer.mixer.te_attn.register_forward_pre_hook(lambda module, args, i=layer.layer_idx: record(i))

    def run() -> tuple[Tensor, dict[str, Tensor]]:
        model.zero_grad(set_to_none=True)
        logits = model(
            input_ids=ids, position_ids=positions, cu_seqlens=offsets, max_seqlen=192, qkv_format="thd"
        ).logits
        logits.backward(upstream)
        grads = {}
        for name, param in model.named_parameters():
            assert param.grad is not None
            grads[name] = param.grad
        return logits.detach(), grads

    actual, grads = run()
    assert calls == {0: 2, 2: 3, 4: 6, 6: 1}
    calls.clear()
    model.backbone.cache_full_attention = False
    expected, ref_grads = run()
    assert calls == {0: 2, 2: 6, 4: 6, 6: 1 if free_layers else 2}
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for name, grad in grads.items():
        torch.testing.assert_close(grad, ref_grads[name])
